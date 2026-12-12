"""Evaluate every finished run and write results/all_runs.csv.

For each model (teachers and finished students) computes logits on the CIFAR-100 test set and on a fixed
10k subset of the training set, with the exact eval preprocessing used during training (CIFAR-100 mean/std,
raw non-EMA weights). Logits are cached in results/logits/ so re-running only evaluates new runs.

Per student run it reports: top-1 (last epoch, from summary.csv, and recomputed), gain over the scratch
student with the same seed, teacher->student KL(p_t || p_s) and top-1 agreement on test and train-subset,
and per-class / per-superclass accuracy (saved as .npy).
Usage: python analysis/eval_pairs.py [--gpu 0]
"""
import argparse
import glob
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision
from torchvision import transforms

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'OFAKD'))
from timm.models import create_model, load_checkpoint  # noqa: E402

DATA = os.path.join(ROOT, 'data', 'cifar100')
LOGITS = os.path.join(ROOT, 'results', 'logits')
TEACHER_CKPTS = {
    'resnet101': os.path.join(ROOT, 'ckpt', 'teachers', 'resnet101_cifar100.pth'),
    'vit_small_patch16_224': os.path.join(ROOT, 'ckpt', 'teachers', 'vit_small_patch16_224_cifar100.pth'),
    'swin_tiny_patch4_window7_224': os.path.join(ROOT, 'ckpt', 'teachers', 'swin_tiny_patch4_window7_224_cifar100.pth'),
}
RUN_RE = re.compile(r'(\w+?)__(\w+?)__(vanilla|kd|ofa)__s(\d+)$')
N_EPOCHS = 300
TRAIN_SUBSET = 10000


def loaders():
    tf = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    ])
    test = torchvision.datasets.CIFAR100(DATA, train=False, transform=tf)
    train = torchvision.datasets.CIFAR100(DATA, train=True, transform=tf)
    idx = np.random.RandomState(0).permutation(len(train))[:TRAIN_SUBSET]
    train_sub = torch.utils.data.Subset(train, idx)
    mk = lambda ds: torch.utils.data.DataLoader(ds, batch_size=500, num_workers=16, pin_memory=True)
    return {'test': mk(test), 'train': mk(train_sub)}, np.array(test.targets), np.array(train.targets)[idx]


@torch.no_grad()
def get_logits(key, model_name, ckpt, loaders_):
    out = {}
    paths = {split: os.path.join(LOGITS, f'{key}__{split}.npy') for split in loaders_}
    if all(os.path.exists(p) for p in paths.values()):
        return {split: np.load(p) for split, p in paths.items()}
    model = create_model(model_name, num_classes=100)
    load_checkpoint(model, ckpt, use_ema=False)
    model = model.cuda().eval()
    for split, loader in loaders_.items():
        chunks = []
        for x, _ in loader:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                chunks.append(model(x.cuda(non_blocking=True)).float().cpu())
        out[split] = torch.cat(chunks).numpy()
        np.save(paths[split], out[split])
    return out


def kl_and_agreement(t_logits, s_logits):
    t, s = torch.from_numpy(t_logits), torch.from_numpy(s_logits)
    kl = F.kl_div(F.log_softmax(s, 1), F.log_softmax(t, 1), log_target=True, reduction='batchmean').item()
    agree = (t.argmax(1) == s.argmax(1)).float().mean().item()
    return kl, agree


def per_class_acc(logits, labels, n=100):
    pred = logits.argmax(1)
    return np.array([(pred[labels == c] == c).mean() for c in range(n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', default='0')
    a = ap.parse_args()
    os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', a.gpu)
    os.makedirs(LOGITS, exist_ok=True)
    loaders_, y_test, y_train = loaders()
    with open(os.path.join(DATA, 'cifar-100-python', 'test'), 'rb') as f:
        coarse = np.array(pickle.load(f, encoding='latin1')['coarse_labels'])
    np.save(os.path.join(LOGITS, 'test_labels.npy'), y_test)
    np.save(os.path.join(LOGITS, 'test_coarse_labels.npy'), coarse)

    teachers = {}
    for name, ckpt in TEACHER_CKPTS.items():
        if os.path.exists(ckpt):
            teachers[name] = get_logits(f'teacher__{name}', name, ckpt, loaders_)

    rows = []
    for run in sorted(glob.glob(os.path.join(ROOT, 'runs', '*__s[0-9]*'))):
        m = RUN_RE.match(os.path.basename(run))
        summary = os.path.join(run, 'summary.csv')
        ckpt = os.path.join(run, 'checkpoint', 'last.pth.tar')
        if not m or not os.path.exists(summary) or not os.path.exists(ckpt):
            continue
        hist = pd.read_csv(summary, header=None, names=['epoch', 'train_loss', 'eval_loss', 'top1', 'top5'])
        if len(hist) < N_EPOCHS:
            continue
        student, teacher, method, seed = m.group(1), m.group(2), m.group(3), int(m.group(4))
        lg = get_logits(os.path.basename(run), student, ckpt, loaders_)
        pc = per_class_acc(lg['test'], y_test)
        np.save(os.path.join(LOGITS, f'{os.path.basename(run)}__per_class.npy'), pc)
        row = dict(run=os.path.basename(run), student=student, teacher=teacher, method=method, seed=seed,
                   top1_last=hist.top1.iloc[-1], top1_best=hist.top1.max(),
                   top1_recomputed=100 * (lg['test'].argmax(1) == y_test).mean(),
                   superclass_acc=100 * np.mean([(lg['test'].argmax(1)[coarse == k] == y_test[coarse == k]).mean()
                                                 for k in range(20)]))
        if teacher in teachers:
            for split in ('test', 'train'):
                kl, agree = kl_and_agreement(teachers[teacher][split], lg[split])
                row[f'kl_t_s_{split}'], row[f'agree_{split}'] = kl, agree
            row['teacher_top1'] = 100 * (teachers[teacher]['test'].argmax(1) == y_test).mean()
        rows.append(row)
        print(f'{row["run"]:60s} top1={row["top1_last"]:.2f}', flush=True)

    df = pd.DataFrame(rows)
    if df.empty:
        print('no finished runs yet')
        return
    scratch = df[df.method == 'vanilla'].set_index(['student', 'seed']).top1_last
    df['gain_vs_scratch'] = [r.top1_last - scratch.get((r.student, r.seed), np.nan) for r in df.itertuples()]
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    df.to_csv(os.path.join(ROOT, 'results', 'all_runs.csv'), index=False)
    agg = df.groupby(['student', 'teacher', 'method']).agg(
        n_seeds=('seed', 'count'), top1_mean=('top1_last', 'mean'), top1_std=('top1_last', 'std'),
        gain_mean=('gain_vs_scratch', 'mean'), teacher_top1=('teacher_top1', 'first'),
        kl_test=('kl_t_s_test', 'mean'), agree_test=('agree_test', 'mean')).reset_index()
    agg.to_csv(os.path.join(ROOT, 'results', 'summary_by_pair.csv'), index=False)
    print(agg.to_string(index=False))


if __name__ == '__main__':
    main()
