# Are Stronger Teachers Always Better?
Cross-architecture knowledge distillation (KD) on CIFAR-100 with OFA-KD.
Nadika Poudel · CIS 6930 Generative AI · Fall 2026

We test whether a more accurate teacher always gives a better student when the teacher and student
have different architectures (CNN ↔ ViT). Teachers: ResNet101, ViT-S, Swin-T. Students: ResNet18,
ResNet50, ViT-Tiny (DeiT-Tiny). Methods: no teacher, vanilla KD, OFA-KD. Then we run ablations
(teacher-checkpoint ladders, teacher training length, KD temperature) and relate student accuracy
to how much the teacher memorized its training set (train − test accuracy gap).

---

## 1. What is in this folder

```
OFAKD/          official OFA-KD code (github.com/Hao840/OFAKD, commit f7bb896) with one small patch (see §3)
scripts/        how every model was trained
  finetune_resnet101_teacher.sh   fine-tune ResNet101 teacher on CIFAR-100
  finetune_vit_small_teacher.sh   fine-tune our own ViT-S teachers (ladder / training-length runs)
  train_student.sh                one student run (main grid)
  train_ablation.sh               one student run with an explicit teacher checkpoint (ablations)
  run_queue.py                    main grid scheduler (3 students × 3 teachers × {KD, OFA} + no-teacher, seeds 0–2)
  run_ablations.py                ResNet101 ladder + KD-temperature ablation (ResNet18 student)
  run_vit_ladder.py               ViT-S ladder + training-length ablation (ResNet18 student)
  run_deit_ladder.py              the same ladders with ViT-Tiny students
analysis/       evaluation of trained models → results/
report/         project report (PDF + LaTeX source)
results/        all numbers (CSV), figures, teacher statistics
runs/           one folder per training run: args.yaml (exact settings), summary.csv (per-epoch metrics), train.log
logs/           scheduler and training logs
patches/        the local code patches as .patch files
```

**Not included (too large, all can be regenerated):** the CIFAR-100 data, Python environments,
model checkpoints (teachers in `ckpt/teachers/`, students in `runs/*/checkpoint/`, ~170 GB in total),
and the cached logits in `results/logits/` (~210 MB, recreated by `analysis/eval_pairs.py`).

---

## 2. Environment

Python 3.12. Key versions used:

| package | version |
|---|---|
| torch / torchvision | 2.5.1+cu124 / 0.20.1 (H200 GPUs); torch 2.7.1+cu128 on Blackwell GPUs |
| timm | **0.6.5** (required by OFA-KD) |
| numpy, pandas, scipy | 2.5.4, 3.1.0, 1.18.1 |
| Pillow | 13.0.0 |
| matplotlib | 3.11.2 (figures) |

```bash
python3.12 -m venv .venv
.venv/bin/pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
.venv/bin/pip install timm==0.6.5 numpy pandas scipy matplotlib pyyaml
```

The scripts expect the environment at `.venv/` in the project root (they call `../.venv/bin/python`
from inside `OFAKD/`). Set `PYTHON=/path/to/python` to use another interpreter.

---

## 3. Patches (apply before training)

1. **OFA-KD** (`patches/ofakd_ofa_num_prefix_tokens.patch`, already applied in `OFAKD/`):
   timm 0.6.5 renamed `num_tokens` to `num_prefix_tokens`; without this, OFA branches on ViT-Tiny
   students crash with "input feature has wrong size".
2. **timm RandAugment** (`patches/timm_0.6.5_posterize.patch`): in
   `.venv/lib/python3.12/site-packages/timm/data/auto_augment.py`, `posterize()` must clamp bits to ≥ 1
   (Pillow ≥ 10 rejects 0 bits). Affects runs that use RandAugment (teacher fine-tunes, ViT-Tiny students).
3. **Only with torch ≥ 2.6** (`patches/timm_0.6.5_torch_load.patch`): add `weights_only=False` to the two
   `torch.load` calls in `timm/models/helpers.py`.

None of these change the method; they only make the 2022 code run on current libraries.

---

## 4. Data and teachers

```bash
mkdir -p data/cifar100
.venv/bin/python -c "import torchvision; torchvision.datasets.CIFAR100('data/cifar100', download=True)"
```
Images are upsampled from 32×32 to 224×224 by the training code (OFA-KD paper protocol).

Teachers go in `ckpt/teachers/`:
- `vit_small_patch16_224_cifar100.pth`, `swin_tiny_patch4_window7_224_cifar100.pth`: the authors' released
  CIFAR-100 teachers, from https://github.com/Hao840/OFAKD/releases/tag/checkpoint-cifar100
- `resnet101_cifar100.pth`: no released one, so we fine-tune it ourselves (next step).

---

## 5. Reproduce the experiments

All commands are run from the project root. Every run is 300 epochs, batch 1024 on one GPU
(48 steps/epoch → 14,400 steps), images at 224×224.

### 5.1 Teachers (full fine-tuning from ImageNet weights)
SGD lr 0.01, cosine, 5 warm-up epochs, wd 1e-4, label smoothing 0.1, mixup 0.8, cutmix 1.0,
RandAugment, color jitter 0.4. A checkpoint is kept every epoch (needed for the ladders).
```bash
bash scripts/finetune_resnet101_teacher.sh 300 0          # → runs/teacher_resnet101_e300
cp runs/teacher_resnet101_e300/checkpoint/last.pth.tar ckpt/teachers/resnet101_cifar100.pth

# our own ViT-S fine-tunes (used only in the ablations)
bash scripts/finetune_vit_small_teacher.sh 300 0 300      # snapshot ladder (keep every epoch)
for e in 30 60 100; do bash scripts/finetune_vit_small_teacher.sh $e 0 1; done   # training-length runs
```

### 5.2 Main grid (students trained from scratch)
- CNN students (ResNet18/50): `OFAKD/configs/cifar/cnn.yaml` with lr 0.1, min-lr 1e-3, wd 5e-3
  (authors' recommendation, OFAKD GitHub issue #14).
- ViT-Tiny: `OFAKD/configs/cifar/vit_mlp.yaml` (AdamW lr 5e-4, wd 0.05, 20 warm-up epochs, RandAugment,
  mixup/cutmix, random erasing 0.25, grad clip 5), batch overridden to 1024.
- KD: temperature T = 1. OFA: γ (`--ofa-eps`) = 1.0, branch loss weight 0.1.

One run:
```bash
bash scripts/train_student.sh resnet18 vit_small_patch16_224 ofa 0 0   # STUDENT TEACHER METHOD SEED GPU
bash scripts/train_student.sh resnet18 none vanilla 0 0                 # no-teacher baseline
```
Whole grid (seed 0: no-teacher, KD and OFA for all 9 pairs; seeds 1–2: no-teacher and OFA):
```bash
nohup .venv/bin/python scripts/run_queue.py > logs/queue.log 2>&1 &
```
`run_queue.py` is written for our 4-GPU machine (2× H200, 2× RTX PRO 6000); edit the `GPUS` dict at
the top for a different machine.

### 5.3 Ablations (seed 0, same recipe)
```bash
.venv/bin/python scripts/run_ablations.py    # ResNet101 checkpoints ep 50/100/200 → ResNet18 (OFA)
                                              # KD temperature T = 2/4/8 with ViT-S, T = 4 with ResNet101
.venv/bin/python scripts/run_vit_ladder.py   # ViT-S snapshots ep 10/30/100/299 + 30/60/100-epoch ViT-S → ResNet18
.venv/bin/python scripts/run_deit_ladder.py  # the same ladders with ViT-Tiny students
```

### 5.4 Evaluation
```bash
.venv/bin/python analysis/eval_pairs.py            # all runs → results/all_runs.csv, summary_by_pair.csv
.venv/bin/python analysis/class_level.py           # teacher_stats.csv, class_level.csv, superclass_gain.csv
.venv/bin/python analysis/eval_ablations.py        # results/ablations/{ladder,temperature,teacher_stats}.csv
.venv/bin/python analysis/vit_ladder_teacher_stats.py
.venv/bin/python analysis/eval_vit_ladder.py       # results/ablations/vit_ladder.csv
```
Metrics: top-1 accuracy, gain over the no-teacher student, teacher→student KL divergence and top-1
agreement (test and a fixed 10k train subset), teacher entropy / true-class probability, per-class and
per-superclass accuracy, and teacher memorization = train − test accuracy.

---

## 6. Main findings

- A more accurate teacher is **not** always better: the most accurate teacher (ViT-S) gives the weakest
  students for all three students, while the least accurate (ResNet101) gives the best ones.
- For ViT-S, earlier snapshots and shorter fine-tunes (slightly lower accuracy, much less memorization)
  teach better. For ResNet101, which memorizes little, more training keeps helping.
- Softening ViT-S with temperature (T = 2, 4, 8) does not help, so over-confidence alone is not the cause.
- Teacher memorization (train − test gap) predicts student accuracy well: Spearman ρ ≈ −0.83
  (ResNet18 students) and −0.86 (ViT-Tiny students).

Exact numbers are in `results/` and in the report (`report/poudel_report.pdf`).

## References
1. Hao et al., *One-for-All: Bridge the Gap Between Heterogeneous Architectures in Knowledge Distillation*, NeurIPS 2023.
2. Hinton, Vinyals, Dean, *Distilling the Knowledge in a Neural Network*, 2015.
3. Touvron et al., *Training data-efficient image transformers & distillation through attention* (DeiT), ICML 2021.
4. Cho & Hariharan, *On the Efficacy of Knowledge Distillation*, ICCV 2019.
5. Yang et al., *MedMNIST v2*, Scientific Data 2023 (not used in the experiments).
6. Romero et al., *FitNets: Hints for Thin Deep Nets*, ICLR 2015.
