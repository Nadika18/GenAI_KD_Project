"""Run the experiment grid on 4 GPUs, starting jobs only when they fit in GPU memory.

- A job is skipped if its run folder already exists (finished, running or crashed -> inspect by hand).
- ResNet101-teacher jobs wait until ckpt/teachers/resnet101_cifar100.pth exists; this script copies it from
  the 300-epoch fine-tune once that run has finished all epochs.
- Memory accounting per GPU: every training process on it counts as max(its current usage, its budget),
  so a job that is still loading is not mistaken for free memory. Processes not started by this script
  (e.g. the teacher fine-tune) count with their current usage.
Usage: nohup .venv/bin/python scripts/run_queue.py > logs/queue.log 2>&1 &
"""
import os
import re
import shutil
import subprocess
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
# PCI order: 0,1 = H200 (141 GB, torch 2.5 cu124); 2,3 = RTX PRO 6000 Blackwell (96 GB, needs torch 2.7 cu128)
GPUS = {
    0: dict(bus='00000000:01:00.0', cap=135, python=os.path.join(ROOT, '.venv/bin/python')),
    1: dict(bus='00000000:21:00.0', cap=135, python=os.path.join(ROOT, '.venv/bin/python')),
    2: dict(bus='00000000:C1:00.0', cap=92, python=os.path.join(ROOT, '.venv-cu128/bin/python')),
    3: dict(bus='00000000:E1:00.0', cap=92, python=os.path.join(ROOT, '.venv-cu128/bin/python')),
}
MAX_JOBS = 3
# GB budgets at batch 1024 (measured peak x ~1.5-2.5 for allocator overhead seen in real runs)
BUDGET = {('resnet18', 'vanilla'): 25, ('resnet18', 'kd'): 60, ('resnet18', 'ofa'): 60,
          ('deit_tiny_patch16_224', 'vanilla'): 45, ('deit_tiny_patch16_224', 'kd'): 55,
          ('deit_tiny_patch16_224', 'ofa'): 55,
          ('resnet50', 'vanilla'): 80, ('resnet50', 'kd'): 85, ('resnet50', 'ofa'): 88}
T_R101 = 'resnet101'
T_VIT = 'vit_small_patch16_224'
T_SWIN = 'swin_tiny_patch4_window7_224'
STUDENTS = ['resnet18', 'resnet50', 'deit_tiny_patch16_224']
TEACHERS = [T_R101, T_VIT, T_SWIN]
TEACHER_RUN = os.path.join(ROOT, 'runs', 'teacher_resnet101_e300')
TEACHER_CKPT = os.path.join(ROOT, 'ckpt', 'teachers', 'resnet101_cifar100.pth')


def build_jobs():
    jobs = []
    # seed 0: scratch baselines and OFA for all 9 pairs, then vanilla KD for all 9 pairs
    jobs += [(s, 'none', 'vanilla', 0) for s in STUDENTS]
    jobs += [(s, t, 'ofa', 0) for t in [T_VIT, T_SWIN, T_R101] for s in STUDENTS]
    jobs += [(s, t, 'kd', 0) for t in [T_VIT, T_SWIN, T_R101] for s in STUDENTS]
    # seeds 1, 2: scratch and OFA (needed for the noise criterion in the hypothesis test)
    for seed in (1, 2):
        jobs += [(s, 'none', 'vanilla', seed) for s in STUDENTS]
        jobs += [(s, t, 'ofa', seed) for t in TEACHERS for s in STUDENTS]
    return jobs


def name_of(job):
    s, t, m, seed = job
    return f'{s}__{t}__{m}__s{seed}'


def budget_of(exp_name):
    if exp_name.startswith('teacher_resnet101'):
        return 95  # 300-ep ResNet101 fine-tune grows to ~89 GB
    m = re.match(r'(\w+?)__\w+?__(vanilla|kd|ofa)__s\d+$', exp_name)
    return BUDGET.get((m.group(1), m.group(2)), 0) if m else 0


def gpu_reserved():
    """GB reserved per GPU: sum over training processes of max(current usage, budget)."""
    out = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_bus_id,used_memory',
                                   '--format=csv,noheader,nounits']).decode()
    bus2gpu = {v['bus']: g for g, v in GPUS.items()}
    reserved = {g: 0.0 for g in GPUS}
    seen = set()
    for line in out.strip().splitlines():
        pid, bus, used = [x.strip() for x in line.split(',')]
        try:
            args = open(f'/proc/{pid}/cmdline').read().replace('\0', ' ')
        except OSError:
            args = ''
        exp = re.search(r'--experiment (\S+)', args)
        exp = exp.group(1) if exp else ''
        seen.add(exp)
        if bus in bus2gpu:
            reserved[bus2gpu[bus]] += max(int(used) / 1024, budget_of(exp))
    return reserved, seen


def maybe_install_teacher():
    if os.path.exists(TEACHER_CKPT):
        return
    summary = os.path.join(TEACHER_RUN, 'summary.csv')
    last = os.path.join(TEACHER_RUN, 'checkpoint', 'last.pth.tar')
    if os.path.exists(summary) and sum(1 for _ in open(summary)) >= 300 and os.path.exists(last):
        shutil.copy(last, TEACHER_CKPT)
        print(time.strftime('%H:%M:%S'), 'installed ResNet101 teacher ->', TEACHER_CKPT, flush=True)


def main():
    pending = [j for j in build_jobs() if not os.path.exists(os.path.join(ROOT, 'runs', name_of(j)))]
    print(time.strftime('%H:%M:%S'), f'{len(pending)} jobs pending', flush=True)
    procs = []  # (gpu, job_name, Popen)
    reported = set()
    while pending or any(p.poll() is None for _, _, p in procs):
        maybe_install_teacher()
        reserved, on_gpu = gpu_reserved()
        # jobs we started that are still loading (alive, not yet on nvidia-smi) count with their budget
        for gpu, name, p in procs:
            if p.poll() is None and name not in on_gpu:
                reserved[gpu] += budget_of(name)
        for gpu, info in GPUS.items():
            n_jobs = sum(1 for g, _, p in procs if g == gpu and p.poll() is None)
            if n_jobs >= MAX_JOBS:
                continue
            for job in pending:
                if job[1] == T_R101 and not os.path.exists(TEACHER_CKPT):
                    continue
                name = name_of(job)
                if reserved[gpu] + budget_of(name) > info['cap']:
                    continue
                pending.remove(job)
                log = open(os.path.join(ROOT, 'logs', name + '.log'), 'w')
                p = subprocess.Popen(['bash', os.path.join(ROOT, 'scripts', 'train_student.sh'),
                                      *map(str, job), str(gpu)], stdout=log, stderr=subprocess.STDOUT,
                                     env=dict(os.environ, PYTHON=info['python']))
                procs.append((gpu, name, p))
                reserved[gpu] += budget_of(name)
                print(time.strftime('%H:%M:%S'), f'GPU{gpu} start {name} ({len(pending)} left)', flush=True)
                break
        for gpu, name, p in procs:
            if name in reported or p.poll() is None:
                continue
            reported.add(name)
            status = 'finished' if p.returncode == 0 else f'FAILED (exit {p.returncode})'
            print(time.strftime('%H:%M:%S'), f'GPU{gpu} {status} {name}', flush=True)
            log = os.path.join(ROOT, 'logs', name + '.log')
            if p.returncode != 0 and 'OutOfMemoryError' in open(log).read():
                # out of GPU memory at start-up -> wipe and retry later
                shutil.rmtree(os.path.join(ROOT, 'runs', name), ignore_errors=True)
                pending.insert(0, tuple(name.rsplit('__s', 1)[0].split('__')) + (int(name.rsplit('__s', 1)[1]),))
                print(time.strftime('%H:%M:%S'), f'requeued {name} after OOM', flush=True)
        time.sleep(30)
    print(time.strftime('%H:%M:%S'), 'all jobs finished', flush=True)


if __name__ == '__main__':
    main()
