"""ViT-S teacher ladder -> ResNet18 students with OFA (seed 0, same recipe as the main grid).

Teachers are our own ViT-S fine-tunes (scripts/finetune_vit_small_teacher.sh):
  snapshot ladder:        epochs 10 / 30 / 100 / 299 of the 300-epoch run (same run, saved along the way)
  training-length ladder: final model of complete 30 / 60 / 100-epoch runs (Cho & Hariharan-style early stopping)
Teacher stats: results/ablations/vit_ladder_teachers.csv. Uses the scheduler in run_ablations.py.
Usage: nohup .venv/bin/python scripts/run_vit_ladder.py > logs/vit_ladder_queue.log 2>&1 &
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import run_ablations as ra  # noqa: E402

SNAP = 'runs/teacher_vit_small_e300/checkpoint/checkpoint-{}.pth.tar'
LAST = 'runs/teacher_vit_small_e{}/checkpoint/last.pth.tar'
VIT = 'vit_small_patch16_224'

JOBS = [(f'resnet18__vits-ours-e300-ep{e}__ofa__s0', 'resnet18', VIT, SNAP.format(e), 0, ra.OFA)
        for e in (10, 30, 100, 299)]
JOBS += [(f'resnet18__vits-ours-e{n}__ofa__s0', 'resnet18', VIT, LAST.format(n), 0, ra.OFA) for n in (30, 60, 100)]

if __name__ == '__main__':
    ra.main(JOBS)
