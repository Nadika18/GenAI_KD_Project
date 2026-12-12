"""Teacher statistics for our own ViT-S fine-tunes (snapshot ladder + training-length ladder).

For selected snapshots of runs/teacher_vit_small_e300 and the final model of the 30/60/100-epoch runs,
computes clean test and train-subset accuracy, the train-test gap, mean prob of true class, probability on
other classes, and the dark-knowledge train/test similarity used in analysis/eval_ablations.py.
The authors' released ViT-S and our ResNet101 are included as reference rows.
Logits are cached in results/logits/ (keys teacher__vits-ours-*). Writes results/ablations/vit_ladder_teachers.csv.
Usage: python analysis/vit_ladder_teacher_stats.py [--gpu 0]
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import eval_pairs as ep  # noqa: E402
import eval_ablations as ea  # noqa: E402

ROOT = ep.ROOT
SNAP = os.path.join(ROOT, 'runs', 'teacher_vit_small_e300', 'checkpoint', 'checkpoint-{}.pth.tar')
LAST = os.path.join(ROOT, 'runs', 'teacher_vit_small_e{}', 'checkpoint', 'last.pth.tar')
SNAP_EPOCHS = (2, 5, 10, 20, 30, 50, 100, 150, 200, 250, 299)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', default='0')
    a = ap.parse_args()
    os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', a.gpu)
    loaders_, y_test, y_train = ep.loaders()

    models = [(f'snapshot ep{e} (of 300)', f'vits-ours-e300-ep{e}', SNAP.format(e)) for e in SNAP_EPOCHS]
    models += [(f'full run {n} ep', f'vits-ours-e{n}', LAST.format(n)) for n in (30, 60, 100)]
    models += [('authors ViT-S (main grid)', ea.VIT, ep.TEACHER_CKPTS[ea.VIT]),
               ('our ResNet101 (main grid)', ea.R101, ep.TEACHER_CKPTS[ea.R101])]
    rows = []
    for label, key, ckpt in models:
        name = ea.R101 if key == ea.R101 else ea.VIT
        lg = ep.get_logits(f'teacher__{key}', name, ckpt, loaders_)
        tr, te = ea.teacher_stats(lg['train'], y_train), ea.teacher_stats(lg['test'], y_test)
        rows.append(dict(teacher=label, key=key, test_acc=te['acc'], train_acc=tr['acc'],
                         gap=tr['acc'] - te['acc'], p_true_train=tr['mean_p_true'],
                         other_mass_train=tr['non_target_mass'],
                         dk_train_test_cos=ea.dk_train_test_cos(lg, y_train, y_test)))
        print(f'{label:28s} test {te["acc"]:.2f} train {tr["acc"]:.2f}', flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(ea.OUT, exist_ok=True)
    df.to_csv(os.path.join(ea.OUT, 'vit_ladder_teachers.csv'), index=False)
    print(df.drop(columns='key').round(3).to_string(index=False))


if __name__ == '__main__':
    main()
