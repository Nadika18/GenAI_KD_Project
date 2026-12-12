"""Teacher ladders -> DeiT-Tiny (ViT-Tiny) students with OFA (seed 0, same recipe as the main grid).

Repeats the two ResNet18 ladder ablations with DeiT-Tiny as the student:
  ResNet101 ladder: checkpoints from epochs 50 / 100 / 200 of runs/teacher_resnet101_e300
                    (epoch 300 = existing main-grid run deit_tiny_patch16_224__resnet101__ofa__s0)
  ViT-S ladder:     snapshots 10 / 30 / 100 / 299 of runs/teacher_vit_small_e300 and the final model of
                    complete 30 / 60 / 100-epoch runs (authors' ViT-S = existing main-grid run)
Uses the scheduler in run_ablations.py; jobs whose run folder exists are skipped.
Usage: nohup .venv/bin/python scripts/run_deit_ladder.py > logs/deit_ladder_queue.log 2>&1 &
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import run_ablations as ra  # noqa: E402
import run_vit_ladder as rv  # noqa: E402

S = 'deit_tiny_patch16_224'
JOBS = [(f'{S}__resnet101-e{e}__ofa__s0', S, 'resnet101', ra.LADDER_CKPT.format(e), 0, ra.OFA)
        for e in (50, 100, 200)]
JOBS += [(f'{S}__vits-ours-e300-ep{e}__ofa__s0', S, rv.VIT, rv.SNAP.format(e), 0, ra.OFA) for e in (10, 30, 100, 299)]
JOBS += [(f'{S}__vits-ours-e{n}__ofa__s0', S, rv.VIT, rv.LAST.format(n), 0, ra.OFA) for n in (30, 60, 100)]

if __name__ == '__main__':
    ra.main(JOBS)
