"""Schedule the two main ablations on the 4 GPUs (reuses GPU/memory logic from run_queue.py).

A. Teacher-strength ladder: ResNet101 checkpoints from epochs 50/100/200 -> ResNet18, OFA
   (the epoch-300 teacher is the existing run resnet18__resnet101__ofa__s0).
B. Temperature: plain KD (kd_loss already scales by T^2) -> ResNet18
   ViT-S at T = 2, 4, 8 and ResNet101 at T = 4 (T = 1 runs already exist).
All seed 0, same recipe as the main grid. A job is skipped if its run folder exists.
Usage: nohup .venv/bin/python scripts/run_ablations.py > logs/ablation_queue.log 2>&1 &
"""
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import run_queue as rq  # noqa: E402

ROOT = rq.ROOT
LADDER_CKPT = 'runs/teacher_resnet101_e300/checkpoint/checkpoint-{}.pth.tar'
VIT_CKPT = 'ckpt/teachers/vit_small_patch16_224_cifar100.pth'
R101_CKPT = 'ckpt/teachers/resnet101_cifar100.pth'
OFA = ['--distiller', 'ofa', '--ofa-eps', '1.0', '--ofa-loss-weight', '0.1']


def kd(t):
    return ['--distiller', 'kd', '--kd-temperature', str(t), '--kd-loss-weight', '1']


# (experiment name, student, teacher model, teacher checkpoint, seed, distiller args)
JOBS = [(f'resnet18__resnet101-e{e}__ofa__s0', 'resnet18', 'resnet101', LADDER_CKPT.format(e), 0, OFA)
        for e in (50, 100, 200)]
JOBS += [(f'resnet18__vit_small_patch16_224__kd-T{t}__s0', 'resnet18', 'vit_small_patch16_224', VIT_CKPT, 0, kd(t))
         for t in (4, 2, 8)]
JOBS += [('resnet18__resnet101__kd-T4__s0', 'resnet18', 'resnet101', R101_CKPT, 0, kd(4))]
NAMES = {j[0] for j in JOBS}
BUDGET_GB = 60  # same budget run_queue.py uses for ResNet18 kd/ofa


_orig_budget = rq.budget_of
rq.budget_of = lambda name: BUDGET_GB if name in NAMES else _orig_budget(name)


def main(jobs=JOBS):
    NAMES.update(j[0] for j in jobs)
    pending = [j for j in jobs if not os.path.exists(os.path.join(ROOT, 'runs', j[0]))]
    print(time.strftime('%m-%d %H:%M:%S'), f'{len(pending)} ablation jobs pending', flush=True)
    procs = []
    reported = set()
    while pending or any(p.poll() is None for _, _, p in procs):
        reserved, on_gpu = rq.gpu_reserved()
        for gpu, name, p in procs:
            if p.poll() is None and name not in on_gpu:
                reserved[gpu] += BUDGET_GB
        for gpu, info in rq.GPUS.items():
            if not pending:
                break
            if sum(1 for g, _, p in procs if g == gpu and p.poll() is None) >= rq.MAX_JOBS:
                continue
            if reserved[gpu] + BUDGET_GB > info['cap']:
                continue
            exp, student, teacher, ckpt, seed, args = pending.pop(0)
            log = open(os.path.join(ROOT, 'logs', exp + '.log'), 'w')
            p = subprocess.Popen(['bash', os.path.join(ROOT, 'scripts', 'train_ablation.sh'),
                                  exp, student, teacher, ckpt, str(seed), str(gpu), *args],
                                 stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHON=info['python']))
            procs.append((gpu, exp, p))
            reserved[gpu] += BUDGET_GB
            print(time.strftime('%m-%d %H:%M:%S'), f'GPU{gpu} start {exp} ({len(pending)} left)', flush=True)
        for gpu, name, p in procs:
            if name in reported or p.poll() is None:
                continue
            reported.add(name)
            status = 'finished' if p.returncode == 0 else f'FAILED (exit {p.returncode})'
            print(time.strftime('%m-%d %H:%M:%S'), f'GPU{gpu} {status} {name}', flush=True)
        time.sleep(30)
    print(time.strftime('%m-%d %H:%M:%S'), 'all ablation jobs finished', flush=True)


if __name__ == '__main__':
    main()
