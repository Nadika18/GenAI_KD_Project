#!/usr/bin/env bash
# Fine-tune ImageNet-pretrained ResNet101 (timm resnet101_a1h) on CIFAR-100 at 224x224 to serve as the CNN teacher.
# Recipe copied from the args stored in the released ViT-S / Swin-T CIFAR-100 teacher checkpoints:
#   300 ep, SGD lr 0.01, global batch 1024 (8x128), wd 1e-4, cosine, 5 warmup ep, smoothing 0.1,
#   mixup 0.8 / cutmix 1.0, RandAugment rand-m9-mstd0.5-inc1, color jitter 0.4, no random erasing.
# Keeps a checkpoint every epoch so early checkpoints can be used as weaker teachers (teacher-strength ladder).
# Usage: bash scripts/finetune_resnet101_teacher.sh [EPOCHS] [GPU]
set -euo pipefail
cd "$(dirname "$0")/../OFAKD"
EPOCHS=${1:-300}
GPU=${2:-0}

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU ../.venv/bin/python train.py ../data/cifar100 \
  --dataset cifar100 --num-classes 100 \
  --model resnet101 --pretrained --teacher '' --distiller vanilla \
  --epochs "$EPOCHS" --batch-size 1024 --opt sgd --momentum 0.9 --lr 0.01 --min-lr 1e-6 \
  --warmup-lr 1e-6 --warmup-epochs 5 --sched cosine --weight-decay 1e-4 \
  --smoothing 0.1 --mixup 0.8 --cutmix 1.0 --aa rand-m9-mstd0.5-inc1 --color-jitter 0.4 --reprob 0.0 \
  --amp -j 24 --pin-mem \
  --checkpoint-hist "$EPOCHS" --seed 0 \
  --output ../runs --experiment teacher_resnet101_e"$EPOCHS"
