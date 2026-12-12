#!/usr/bin/env bash
# Train one ablation student run. Same recipe as scripts/train_student.sh (which is left unchanged),
# but the teacher checkpoint and distiller arguments are passed explicitly.
# Usage: bash scripts/train_ablation.sh EXP STUDENT TEACHER TEACHER_CKPT SEED GPU [distiller args...]
#   e.g. bash scripts/train_ablation.sh resnet18__resnet101-e50__ofa__s0 resnet18 resnet101 \
#          runs/teacher_resnet101_e300/checkpoint/checkpoint-50.pth.tar 0 0 \
#          --distiller ofa --ofa-eps 1.0 --ofa-loss-weight 0.1
# Run names contain '-' in the teacher or method field so analysis/eval_pairs.py (main grid) ignores them.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/OFAKD"
EXP=$1; STUDENT=$2; TEACHER=$3; TEACHER_CKPT=$4; SEED=$5; GPU=$6; shift 6
EPOCHS=${EPOCHS:-300}
[[ $TEACHER_CKPT = /* ]] || TEACHER_CKPT="$ROOT/$TEACHER_CKPT"

if [[ $STUDENT == deit_tiny_patch16_224 ]]; then
  RECIPE=(--config configs/cifar/vit_mlp.yaml)
else
  RECIPE=(--config configs/cifar/cnn.yaml --lr 0.1 --min-lr 1e-3 --weight-decay 5e-3)
fi

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU ${PYTHON:-../.venv/bin/python} train.py ../data/cifar100 \
  --dataset cifar100 --num-classes 100 --model "$STUDENT" \
  "${RECIPE[@]}" --teacher "$TEACHER" --teacher-pretrained "$TEACHER_CKPT" "$@" \
  --epochs "$EPOCHS" --batch-size 1024 --amp -j 16 --pin-mem \
  --checkpoint-hist 1 --seed "$SEED" \
  --output ../runs --experiment "$EXP"
