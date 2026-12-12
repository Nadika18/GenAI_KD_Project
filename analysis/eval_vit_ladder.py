"""Evaluate the ViT-S teacher ladder (scripts/run_vit_ladder.py) and make its figure.

Students: ResNet18, OFA, seed 0, taught by our own ViT-S at different amounts of memorization
(snapshots of the 300-epoch fine-tune, and complete 30/60/100-epoch fine-tunes). Reference points: the
authors' ViT-S and our ResNet101 ladder (main grid + ablation A).
Needs results/ablations/vit_ladder_teachers.csv (analysis/vit_ladder_teacher_stats.py) and, for the ResNet101
reference, results/ablations/ladder.csv (analysis/eval_ablations.py).
Writes results/ablations/vit_ladder.csv and results/figures/ablation_vit_ladder.png.
Usage: python analysis/eval_vit_ladder.py [--gpu 0]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(__file__))
import eval_pairs as ep  # noqa: E402
import eval_ablations as ea  # noqa: E402

ROOT = ep.ROOT
RUNS = [('resnet18__vits-ours-e300-ep10__ofa__s0', 'vits-ours-e300-ep10', 'snapshot', 'ep 10'),
        ('resnet18__vits-ours-e300-ep30__ofa__s0', 'vits-ours-e300-ep30', 'snapshot', 'ep 30'),
        ('resnet18__vits-ours-e300-ep100__ofa__s0', 'vits-ours-e300-ep100', 'snapshot', 'ep 100'),
        ('resnet18__vits-ours-e300-ep299__ofa__s0', 'vits-ours-e300-ep299', 'snapshot', 'ep 299'),
        ('resnet18__vits-ours-e30__ofa__s0', 'vits-ours-e30', 'full run', '30-ep run'),
        ('resnet18__vits-ours-e60__ofa__s0', 'vits-ours-e60', 'full run', '60-ep run'),
        ('resnet18__vits-ours-e100__ofa__s0', 'vits-ours-e100', 'full run', '100-ep run'),
        ('resnet18__vit_small_patch16_224__ofa__s0', ea.VIT, 'authors', 'authors ViT-S')]
GREEN = '#1baf7a'  # categorical slot 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', default='0')
    a = ap.parse_args()
    os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', a.gpu)
    loaders_, y_test, y_train = ep.loaders()
    tstats = pd.read_csv(os.path.join(ea.OUT, 'vit_ladder_teachers.csv')).set_index('key')

    rows = []
    for run, tkey, kind, label in RUNS:
        tlg = np.load(os.path.join(ep.LOGITS, f'teacher__{tkey}__test.npy')), \
            np.load(os.path.join(ep.LOGITS, f'teacher__{tkey}__train.npy'))
        row = ea.run_row(run, {'test': tlg[0], 'train': tlg[1]}, loaders_, y_test)
        t = tstats.loc[tkey]
        rows.append(dict(kind=kind, label=label, teacher_test_acc=t.test_acc, teacher_train_acc=t.train_acc,
                         teacher_gap=t.gap, teacher_other_mass_train=t.other_mass_train,
                         teacher_dk_cos=t.dk_train_test_cos, **row))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ea.OUT, 'vit_ladder.csv'), index=False)

    r_gap = spearmanr(df.teacher_gap, df.top1_last)
    r_acc = spearmanr(df.teacher_test_acc, df.top1_last)
    pd.set_option('display.width', 200)
    print(df[['label', 'teacher_test_acc', 'teacher_train_acc', 'teacher_gap', 'teacher_dk_cos', 'top1_last',
              'kl_t_s_test', 'agree_test', 'kl_t_s_train']].round(3).to_string(index=False))
    print(f'\nSpearman(student acc, teacher train-test gap) = {r_gap[0]:.2f} (p={r_gap[1]:.3f}, n={len(df)})')
    print(f'Spearman(student acc, teacher test acc)       = {r_acc[0]:.2f} (p={r_acc[1]:.3f}, n={len(df)})')

    # ---- figure: student accuracy vs teacher memorization gap
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lad = pd.read_csv(os.path.join(ea.OUT, 'ladder.csv'))
    lad['gap'] = lad.teacher_train_acc - lad.teacher_acc
    scratch = [pd.read_csv(os.path.join(ROOT, 'runs', r, 'summary.csv'), header=None).iloc[-1, 3] for r in ea.SCRATCH]
    sm, ss = np.mean(scratch), np.std(scratch, ddof=1)

    fig, ax = plt.subplots(figsize=(6.6, 4.4), dpi=200)
    fig.patch.set_facecolor(ea.SURFACE)
    ea.style(ax)
    ax.axhspan(sm - ss, sm + ss, color=ea.GRID, alpha=0.6, lw=0)
    ax.axhline(sm, color=ea.INK2, lw=1, ls='--')
    ax.text(8.6, sm + 0.1, 'no teacher (3 seeds)', ha='right', va='bottom', fontsize=8.5, color=ea.INK2)
    kw = dict(edgecolor=ea.SURFACE, linewidth=2, zorder=3)
    snap = df[df.kind == 'snapshot'].sort_values('teacher_gap')
    ax.plot(snap.teacher_gap, snap.top1_last, color=ea.BLUE, lw=2, zorder=2)
    ax.scatter(snap.teacher_gap, snap.top1_last, s=55, color=ea.BLUE, label='our ViT-S: snapshots of one 300-ep run', **kw)
    full = df[df.kind == 'full run'].sort_values('teacher_gap')
    ax.scatter(full.teacher_gap, full.top1_last, s=60, marker='s', color=GREEN,
               label='our ViT-S: complete 30/60/100-ep runs', **kw)
    auth = df[df.kind == 'authors']
    ax.scatter(auth.teacher_gap, auth.top1_last, s=80, marker='D', color=ea.ORANGE,
               label="authors' ViT-S (main grid)", **kw)
    r101 = lad[lad.epoch == 300].top1_last.iloc[0]
    ax.axhline(r101, color=ea.INK2, lw=1, ls=':')
    ax.text(8.6, r101 + 0.08, f'ResNet101 teacher (81.8%): {r101:.2f}', ha='right', va='bottom', fontsize=8.5,
            color=ea.INK2)
    offs = {'ep 10': (0, 9), 'ep 30': (0, 9), 'ep 100': (0, 9), 'ep 299': (0, 9), '30-ep run': (0, -15),
            '60-ep run': (0, -15), '100-ep run': (0, -15), 'authors ViT-S': (0, -16)}
    for r in df.itertuples():
        ax.annotate(f'{r.label}\n({r.teacher_test_acc:.1f}%)' if r.kind == 'authors' else r.label,
                    (r.teacher_gap, r.top1_last), textcoords='offset points', xytext=offs[r.label],
                    ha='center', va='center', fontsize=8, color=ea.INK2)
    ax.set_xlabel('Teacher memorization: train accuracy − test accuracy (points)')
    ax.set_ylabel('ResNet18 student test accuracy (%)')
    ax.set_title('ViT-S teachers: the more they memorize, the worse the student\n'
                 '(all ViT-S teachers here are 89.7–92.2% accurate on test)', fontsize=10, loc='left')
    ax.set_xlim(-0.6, 8.8)
    ax.set_ylim(sm - 1, 81.9)
    ax.legend(frameon=False, fontsize=8, loc='lower left', bbox_to_anchor=(0.0, 0.16))
    fig.tight_layout()
    fig.savefig(os.path.join(ea.FIG, 'ablation_vit_ladder.png'), facecolor=ea.SURFACE)
    plt.close(fig)
    print('figure ->', os.path.join(ea.FIG, 'ablation_vit_ladder.png'))


if __name__ == '__main__':
    main()
