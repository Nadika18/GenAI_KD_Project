#!/usr/bin/env bash
# Train one CIFAR-100 student from scratch for 300 epochs (OFA-KD paper protocol).
# Usage: bash scripts/train_student.sh STUDENT TEACHER METHOD SEED GPU
#   STUDENT: resnet18 | resnet50 | deit_tiny_patch16_224
#   TEACHER: resnet101 | vit_small_patch16_224 | swin_tiny_patch4_window7_224 | none
#   METHOD:  vanilla (no KD; use TEACHER=none) | kd | ofa
# PYTHON env var selects the interpreter (.venv-cu128 for the Blackwell GPUs 2,3).
# Global batch is 1024 on a single GPU, matching the paper's 8 GPUs x 128.
# The same recipe is used for every method of a given student so comparisons are fair.
set -euo pipefail
cd "$(dirname "$0")/../OFAKD"
STUDENT=$1; TEACHER=$2; METHOD=$3; SEED=$4; GPU=$5
EPOCHS=${EPOCHS:-300}
CKPT=../ckpt/teachers

if [[ $STUDENT == deit_tiny_patch16_224 ]]; then
  # configs/cifar/vit_mlp.yaml: AdamW lr 5e-4, wd 0.05, 20 warmup ep, RandAug, mixup/cutmix, reprob, clip 5
  RECIPE=(--config configs/cifar/vit_mlp.yaml)
else
  # configs/cifar/cnn.yaml + overrides the OFA author used to reproduce Swin-T->ResNet18 (GitHub issue #14)
  RECIPE=(--config configs/cifar/cnn.yaml --lr 0.1 --min-lr 1e-3 --weight-decay 5e-3)
fi

if [[ $TEACHER == none ]]; then
  TEACHER_ARGS=(--teacher '')
else
  TEACHER_ARGS=(--teacher "$TEACHER" --teacher-pretrained "$CKPT/${TEACHER}_cifar100.pth")
fi

case $METHOD in
  vanilla) METHOD_ARGS=(--distiller vanilla) ;;
  kd)      METHOD_ARGS=(--distiller kd --kd-temperature 1 --kd-loss-weight 1) ;;
  ofa)     METHOD_ARGS=(--distiller ofa --ofa-eps 1.0 --ofa-loss-weight 0.1) ;;
  *) echo "unknown method $METHOD"; exit 1 ;;
esac

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}  # limit intra-op CPU threads; data loading is the CPU bottleneck
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # less allocator fragmentation when GPUs are shared
EXP=${STUDENT}__${TEACHER}__${METHOD}__s${SEED}
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU ${PYTHON:-../.venv/bin/python} train.py ../data/cifar100 \
  --dataset cifar100 --num-classes 100 --model "$STUDENT" \
  "${RECIPE[@]}" "${TEACHER_ARGS[@]}" "${METHOD_ARGS[@]}" \
  --epochs "$EPOCHS" --batch-size 1024 --amp -j 16 --pin-mem \
  --checkpoint-hist 1 --seed "$SEED" \
  --output ../runs --experiment "$EXP"
