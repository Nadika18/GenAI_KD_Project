"""RQ2/RQ3 analysis on cached logits from eval_pairs.py.

1. Teacher output statistics on the train subset (what the student actually learns from) and on test:
   accuracy, mean prob of true class, entropy, top-5 mass outside the true class.
2. Per-class transfer for each finished KD/OFA run vs the mean of the scratch seeds of the same student:
   number of classes with gain / loss beyond a noise floor. The floor is calibrated from scratch seed-vs-seed
   differences (how many classes 'drop' by >= THR points between two scratch seeds purely by chance).
3. Superclass (20 coarse classes) gains, and correlation of per-class gain with teacher per-class accuracy.
Writes results/teacher_stats.csv, results/class_level.csv, results/superclass_gain.csv.
"""
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
LG = os.path.join(ROOT, 'results', 'logits')
RUN_RE = re.compile(r'(\w+?)__(\w+?)__(vanilla|kd|ofa)__s(\d+)$')
THR = 5.0  # points = 5 of the 100 test images of a class


def per_class(pred, y, n=100):
    return np.array([(pred[y == c] == c).mean() * 100 for c in range(n)])


def teacher_stats(name, logits, y):
    p = softmax(logits.astype(np.float64), 1)
    pt = p[np.arange(len(y)), y]
    ent = -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)
    top = np.sort(p, 1)[:, ::-1]
    return dict(acc=100 * (p.argmax(1) == y).mean(), mean_p_true=pt.mean(), entropy=ent.mean(),
                non_target_mass=(1 - pt).mean(), top2_prob=top[:, 1].mean())


def main():
    y_test = np.load(os.path.join(LG, 'test_labels.npy'))
    coarse = np.load(os.path.join(LG, 'test_coarse_labels.npy'))
    # train-subset labels: rebuild the same subset as eval_pairs.py
    import torchvision
    tr = torchvision.datasets.CIFAR100(os.path.join(ROOT, 'data', 'cifar100'), train=True)
    idx = np.random.RandomState(0).permutation(len(tr))[:10000]
    y_train = np.array(tr.targets)[idx]

    rows = []
    teachers = {}
    for f in sorted(glob.glob(os.path.join(LG, 'teacher__*__test.npy'))):
        t = os.path.basename(f)[len('teacher__'):-len('__test.npy')]
        te, trn = np.load(f), np.load(f.replace('__test.npy', '__train.npy'))
        teachers[t] = te
        for split, lg, y in (('train', trn, y_train), ('test', te, y_test)):
            rows.append(dict(teacher=t, split=split, **teacher_stats(t, lg, y)))
    ts = pd.DataFrame(rows)
    ts.to_csv(os.path.join(ROOT, 'results', 'teacher_stats.csv'), index=False)
    print('== teacher output statistics\n', ts.round(3).to_string(index=False))

    runs = {}
    for f in glob.glob(os.path.join(LG, '*__test.npy')):
        name = os.path.basename(f)[:-len('__test.npy')]
        m = RUN_RE.match(name)
        if m:
            runs[name] = (m.groups(), np.load(f).argmax(1))

    # noise floor from scratch seed pairs
    print(f'\n== noise floor: classes changing by >= {THR} pts between two scratch seeds')
    noise = {}
    for s in {g[0] for g, _ in runs.values()}:
        preds = [p for (g, p) in runs.values() if g[0] == s and g[2] == 'vanilla']
        if len(preds) < 2:
            continue
        cnt = []
        for i in range(len(preds)):
            for j in range(i + 1, len(preds)):
                d = per_class(preds[i], y_test) - per_class(preds[j], y_test)
                cnt.append(((d <= -THR).sum() + (d >= THR).sum()) / 2)
        noise[s] = np.mean(cnt)
        print(f'  {s:24s} {noise[s]:.1f} classes per direction (avg over {len(cnt)} seed pairs)')

    out, sup = [], []
    for name, ((s, t, meth, seed), pred) in sorted(runs.items()):
        if meth == 'vanilla':
            continue
        scratch = [per_class(p, y_test) for (g, p) in runs.values() if g[0] == s and g[2] == 'vanilla']
        if not scratch:
            continue
        base = np.mean(scratch, 0)
        pc = per_class(pred, y_test)
        gain = pc - base
        t_pc = per_class(teachers[t].argmax(1), y_test) if t in teachers else None
        out.append(dict(run=name, student=s, teacher=t, method=meth, seed=seed,
                        mean_gain=gain.mean(), n_gain=(gain >= THR).sum(), n_loss=(gain <= -THR).sum(),
                        worst_class_gain=gain.min(), best_class_gain=gain.max(),
                        noise_floor=noise.get(s, np.nan),
                        rho_gain_vs_teacher_class_acc=spearmanr(gain, t_pc)[0] if t_pc is not None else np.nan))
        base_s = np.array([(np.isin(np.arange(100), np.unique(y_test[coarse == k]))) for k in range(20)])
        for k in range(20):
            sup.append(dict(student=s, teacher=t, method=meth, seed=seed, superclass=k,
                            gain=gain[base_s[k]].mean()))
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(ROOT, 'results', 'class_level.csv'), index=False)
    pd.DataFrame(sup).to_csv(os.path.join(ROOT, 'results', 'superclass_gain.csv'), index=False)
    print(f'\n== per-class transfer vs mean of scratch seeds (classes with change >= {THR} pts)')
    print(df.drop(columns='run').round(2).to_string(index=False))


if __name__ == '__main__':
    main()
