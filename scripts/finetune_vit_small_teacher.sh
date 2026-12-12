#!/usr/bin/env bash
# Fine-tune our own ViT-S teacher on CIFAR-100 from ImageNet weights (timm default: augreg in21k -> in1k).
# Same recipe as scripts/finetune_resnet101_teacher.sh, which was copied from the args stored inside the
# authors' released ViT-S / Swin-T teacher checkpoints (300 ep, SGD lr 0.01, cosine, 5 warmup, wd 1e-4,
# label smoothing 0.1, mixup 0.8, cutmix 1.0, RandAugment, color jitter 0.4).
# Used for the ViT-S teacher ladder (snapshots of the 300-ep run) and the training-length ladder
# (separate complete runs of 30/60/100 epochs, each with its own full cosine schedule; Cho & Hariharan 2019).
# The authors' released ViT-S (ckpt/teachers/vit_small_patch16_224_cifar100.pth) is NOT modified or replaced.
# Usage: bash scripts/finetune_vit_small_teacher.sh EPOCHS GPU HIST
#   HIST = number of checkpoints to keep (EPOCHS = keep every epoch; 1 = only last/best)
# PYTHON env var selects the interpreter (.venv-cu128 for the Blackwell GPUs 2,3).
set -euo pipefail
cd "$(dirname "$0")/../OFAKD"
EPOCHS=${1:-300}
GPU=${2:-0}
HIST=${3:-$EPOCHS}

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU ${PYTHON:-../.venv/bin/python} train.py ../data/cifar100 \
  --dataset cifar100 --num-classes 100 \
  --model vit_small_patch16_224 --pretrained --teacher '' --distiller vanilla \
  --epochs "$EPOCHS" --batch-size 1024 --opt sgd --momentum 0.9 --lr 0.01 --min-lr 1e-6 \
  --warmup-lr 1e-6 --warmup-epochs 5 --sched cosine --weight-decay 1e-4 \
  --smoothing 0.1 --mixup 0.8 --cutmix 1.0 --aa rand-m9-mstd0.5-inc1 --color-jitter 0.4 --reprob 0.0 \
  --amp -j 24 --pin-mem \
  --checkpoint-hist "$HIST" --seed 0 \
  --output ../runs --experiment teacher_vit_small_e"$EPOCHS"
