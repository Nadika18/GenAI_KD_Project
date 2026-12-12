"""Evaluate the two main ablations (scripts/run_ablations.py) and make their figures.

A. Teacher-strength ladder: ResNet101 checkpoints (epoch 50/100/200/300) -> ResNet18, OFA.
B. Temperature: plain KD -> ResNet18; ViT-S at T = 1/2/4/8, ResNet101 at T = 1/4.
The T = 1 and epoch-300 points are the existing main-grid runs (read from the same cached logits).

Reuses loaders / logit caching / KL from eval_pairs.py (same eval preprocessing, same 10k train subset),
so every number is directly comparable to results/all_runs.csv. KL(teacher || student) and agreement are
always measured at T = 1 against the teacher the student was actually trained with.

Teacher statistics (per teacher, on train subset and test):
  acc, mean_p_true, entropy, non_target_mass   - as in class_level.py ("softness")
  dk_train_test_cos   - exploratory probe of the "memorization" hypothesis: for each class, average the
                        teacher's renormalized non-target distribution (dark knowledge) over train images and
                        over test images of that class, take the cosine similarity, average over classes.
                        High = the teacher's dark knowledge on training images looks like what it does on
                        unseen images; low = training-image outputs are idiosyncratic (memorized).
For ViT-S / ResNet101 the stats are also given at the distillation temperatures (logits / T).

Writes results/ablations/{ladder,temperature,teacher_stats}.csv and results/figures/ablation_*.png.
Usage: python analysis/eval_ablations.py [--gpu 0]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import eval_pairs as ep  # noqa: E402

ROOT = ep.ROOT
OUT = os.path.join(ROOT, 'results', 'ablations')
FIG = os.path.join(ROOT, 'results', 'figures')
LADDER_CKPT = os.path.join(ROOT, 'runs', 'teacher_resnet101_e300', 'checkpoint', 'checkpoint-{}.pth.tar')
R101, VIT = 'resnet101', 'vit_small_patch16_224'
SCRATCH = ['resnet18__none__vanilla__s0', 'resnet18__none__vanilla__s1', 'resnet18__none__vanilla__s2']

# (run name, teacher key in logits cache, teacher model, epoch or None, method, temperature)
LADDER = [(f'resnet18__resnet101-e{e}__ofa__s0', f'resnet101-e{e}', e) for e in (50, 100, 200)]
LADDER += [('resnet18__resnet101__ofa__s0', 'resnet101', 300)]
TEMP = [('resnet18__vit_small_patch16_224__kd__s0', VIT, 1)]
TEMP += [(f'resnet18__vit_small_patch16_224__kd-T{t}__s0', VIT, t) for t in (2, 4, 8)]
TEMP += [('resnet18__resnet101__kd__s0', R101, 1), ('resnet18__resnet101__kd-T4__s0', R101, 4)]

BLUE, ORANGE = '#2a78d6', '#eb6834'  # categorical slots 1-2 (validated default palette)
INK, INK2, GRID, SURFACE = '#2b2b29', '#6b6a63', '#e4e3dd', '#fcfcfb'


def softmax(z):
    z = z.astype(np.float64)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def teacher_stats(logits, y, T=1.0):
    p = softmax(logits / T)
    pt = p[np.arange(len(y)), y]
    ent = -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)
    return dict(acc=100 * (p.argmax(1) == y).mean(), mean_p_true=pt.mean(), entropy=ent.mean(),
                non_target_mass=(1 - pt).mean())


def dark_knowledge_profile(logits, y, T=1.0):
    """Per class: mean renormalized non-target distribution (100-dim, true class zeroed)."""
    p = softmax(logits / T)
    p[np.arange(len(y)), y] = 0
    p /= p.sum(1, keepdims=True)
    return np.stack([p[y == c].mean(0) for c in range(100)])


def dk_train_test_cos(lg, y_train, y_test, T=1.0):
    a, b = dark_knowledge_profile(lg['train'], y_train, T), dark_knowledge_profile(lg['test'], y_test, T)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return cos.mean()


def run_row(run, teacher_lg, loaders_, y_test):
    rdir = os.path.join(ROOT, 'runs', run)
    hist = pd.read_csv(os.path.join(rdir, 'summary.csv'), header=None,
                       names=['epoch', 'train_loss', 'eval_loss', 'top1', 'top5'])
    assert len(hist) >= ep.N_EPOCHS, f'{run} not finished'
    lg = ep.get_logits(run, 'resnet18', os.path.join(rdir, 'checkpoint', 'last.pth.tar'), loaders_)
    row = dict(run=run, top1_last=hist.top1.iloc[-1], top1_best=hist.top1.max(),
               top1_recomputed=100 * (lg['test'].argmax(1) == y_test).mean())
    for split in ('test', 'train'):
        row[f'kl_t_s_{split}'], row[f'agree_{split}'] = ep.kl_and_agreement(teacher_lg[split], lg[split])
    return row


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def figures(ladder, temp, scratch_mean, scratch_std, ref):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK})

    def noise_band(ax, x0, x1):
        ax.axhspan(scratch_mean - scratch_std, scratch_mean + scratch_std, color=GRID, alpha=0.6, lw=0)
        ax.axhline(scratch_mean, color=INK2, lw=1, ls='--')
        ax.text(x1, scratch_mean + 0.12, 'no teacher (3 seeds)', ha='right', va='bottom', fontsize=8.5, color=INK2)

    # --- Figure 1: ladder (teacher accuracy -> student accuracy), with the transformer teachers for context
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    noise_band(ax, 66, 94)
    ax.plot(ladder.teacher_acc, ladder.top1_last, color=BLUE, lw=2, marker='o', ms=7,
            markeredgecolor=SURFACE, markeredgewidth=2, zorder=3, label='ResNet101 checkpoints (same architecture)')
    offsets = {200: (10, -14)}  # ep 200 and ep 300 are close; put ep 200 below-right of its marker
    for r in ladder.itertuples():
        ax.annotate(f'ep {r.epoch}', (r.teacher_acc, r.top1_last), textcoords='offset points',
                    xytext=offsets.get(r.epoch, (0, 9)), ha='center', fontsize=8.5, color=INK2)
    ax.scatter(ref.teacher_acc, ref.top1_last, s=55, color=ORANGE, edgecolor=SURFACE, linewidth=2, zorder=3,
               label='Transformer teachers (main grid)')
    for r in ref.itertuples():
        ax.annotate(r.label, (r.teacher_acc, r.top1_last), textcoords='offset points', xytext=(0, 9),
                    ha='center', fontsize=8.5, color=INK2)
    ax.set_xlabel('Teacher test accuracy (%)')
    ax.set_ylabel('ResNet18 student test accuracy (%)')
    ax.set_title('Ablation A: stronger ResNet101 checkpoints make better students', fontsize=10.5, loc='left')
    ax.set_xlim(66, 94)
    ax.set_ylim(scratch_mean - 1, 81.8)
    ax.legend(frameon=False, fontsize=8.5, loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'ablation_ladder.png'), facecolor=SURFACE)
    plt.close(fig)

    # --- Figure 2: temperature (plain KD)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    noise_band(ax, 0.8, 9.5)
    for teacher, color, name in ((VIT, BLUE, 'ViT-S teacher (92.2%)'), (R101, ORANGE, 'ResNet101 teacher (81.8%)')):
        d = temp[temp.teacher == teacher].sort_values('T')
        ax.plot(d['T'], d.top1_last, color=color, lw=2, marker='o', ms=7, markeredgecolor=SURFACE,
                markeredgewidth=2, zorder=3)
        last = d.iloc[-1]
        ax.annotate(name, (last['T'], last.top1_last), textcoords='offset points', xytext=(8, 0),
                    va='center', fontsize=8.5, color=INK)
    ax.set_xscale('log', base=2)
    ax.set_xticks([1, 2, 4, 8])
    ax.set_xticklabels(['1', '2', '4', '8'])
    ax.set_xlim(0.8, 22)
    ax.set_xlabel('Distillation temperature T (plain KD, log scale)')
    ax.set_ylabel('ResNet18 student test accuracy (%)')
    ax.set_title('Ablation B: softening the teacher with temperature does not help', fontsize=10.5, loc='left')
    ax.set_ylim(scratch_mean - 1, 81.8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'ablation_temperature.png'), facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', default='0')
    a = ap.parse_args()
    os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', a.gpu)
    os.makedirs(OUT, exist_ok=True)
    loaders_, y_test, y_train = ep.loaders()

    # teacher logits (test + train subset), cached in results/logits/
    teachers = {R101: ep.get_logits(f'teacher__{R101}', R101, ep.TEACHER_CKPTS[R101], loaders_),
                VIT: ep.get_logits(f'teacher__{VIT}', VIT, ep.TEACHER_CKPTS[VIT], loaders_),
                'swin_tiny_patch4_window7_224': ep.get_logits('teacher__swin_tiny_patch4_window7_224',
                                                              'swin_tiny_patch4_window7_224',
                                                              ep.TEACHER_CKPTS['swin_tiny_patch4_window7_224'],
                                                              loaders_)}
    for e in (50, 100, 200):
        teachers[f'resnet101-e{e}'] = ep.get_logits(f'teacher__resnet101-e{e}', R101, LADDER_CKPT.format(e), loaders_)

    # teacher statistics
    rows = []
    temps = {VIT: (1, 2, 4, 8), R101: (1, 4)}
    for key, lg in teachers.items():
        for T in temps.get(key, (1,)):
            r = dict(teacher=key, T=T, dk_train_test_cos=dk_train_test_cos(lg, y_train, y_test, T))
            for split, y in (('train', y_train), ('test', y_test)):
                r.update({f'{k}_{split}': v for k, v in teacher_stats(lg[split], y, T).items()})
            rows.append(r)
    ts = pd.DataFrame(rows)
    ts.to_csv(os.path.join(OUT, 'teacher_stats.csv'), index=False)

    scratch = np.array([pd.read_csv(os.path.join(ROOT, 'runs', r, 'summary.csv'), header=None).iloc[-1, 3]
                        for r in SCRATCH])
    s_mean, s_std, s0 = scratch.mean(), scratch.std(ddof=1), scratch[0]

    # A. ladder
    lad = []
    for run, tkey, epoch in LADDER:
        row = run_row(run, teachers[tkey], loaders_, y_test)
        st = ts[(ts.teacher == tkey) & (ts['T'] == 1)].iloc[0]
        lad.append(dict(epoch=epoch, teacher_acc=st.acc_test, teacher_train_acc=st.acc_train,
                        teacher_non_target_mass_train=st.non_target_mass_train,
                        teacher_dk_train_test_cos=st.dk_train_test_cos, **row,
                        gain_vs_scratch_s0=row['top1_last'] - s0))
    lad = pd.DataFrame(lad)
    lad.to_csv(os.path.join(OUT, 'ladder.csv'), index=False)

    # B. temperature
    tmp = []
    for run, tkey, T in TEMP:
        row = run_row(run, teachers[tkey], loaders_, y_test)
        st = ts[(ts.teacher == tkey) & (ts['T'] == T)].iloc[0]
        tmp.append(dict(teacher=tkey, T=T, teacher_non_target_mass_train_at_T=st.non_target_mass_train,
                        teacher_entropy_train_at_T=st.entropy_train, **row,
                        gain_vs_scratch_s0=row['top1_last'] - s0))
    tmp = pd.DataFrame(tmp)
    tmp.to_csv(os.path.join(OUT, 'temperature.csv'), index=False)

    # transformer teachers for context in the ladder figure (main-grid OFA runs)
    ref = []
    for tkey, label in ((VIT, 'ViT-S'), ('swin_tiny_patch4_window7_224', 'Swin-T')):
        run = f'resnet18__{tkey}__ofa__s0'
        hist = pd.read_csv(os.path.join(ROOT, 'runs', run, 'summary.csv'), header=None)
        ref.append(dict(label=label, teacher_acc=100 * (teachers[tkey]['test'].argmax(1) == y_test).mean(),
                        top1_last=hist.iloc[-1, 3]))
    ref = pd.DataFrame(ref)

    figures(lad, tmp, s_mean, s_std, ref)

    pd.set_option('display.width', 200)
    print(f'ResNet18 no teacher: seeds {np.round(scratch, 2)}  mean {s_mean:.2f} +- {s_std:.2f}\n')
    print('== A. ladder (OFA -> ResNet18)')
    print(lad[['epoch', 'teacher_acc', 'teacher_train_acc', 'teacher_non_target_mass_train',
               'teacher_dk_train_test_cos', 'top1_last', 'gain_vs_scratch_s0', 'kl_t_s_test', 'agree_test',
               'kl_t_s_train', 'agree_train']].round(3).to_string(index=False))
    print('\n== B. temperature (plain KD -> ResNet18)')
    print(tmp[['teacher', 'T', 'teacher_non_target_mass_train_at_T', 'teacher_entropy_train_at_T', 'top1_last',
               'gain_vs_scratch_s0', 'kl_t_s_test', 'agree_test']].round(3).to_string(index=False))
    print('\n== teacher stats')
    print(ts.round(3).to_string(index=False))
    print(f'\nfigures -> {FIG}')


if __name__ == '__main__':
    main()
