# Contributions

| Component | Origin | What I changed |
|---|---|---|
| Training loop, KD and OFA losses (`OFAKD/`) | github.com/Hao840/OFAKD @ commit f7bb896 | Unmodified except one line in `distillers/ofa.py` (timm 0.6.5 renamed `num_tokens` to `num_prefix_tokens`); see `patches/` |
| timm 0.6.5 | pip | Two compatibility patches: RandAugment `posterize` (Pillow >= 10), `torch.load(weights_only=False)` (PyTorch >= 2.6); see `patches/` |
| ViT-S and Swin-T CIFAR-100 teachers | Authors' release (github.com/Hao840/OFAKD/releases/tag/checkpoint-cifar100) | Unmodified |
| ResNet101 teacher, own ViT-S teachers | Mine, trained with OFAKD `train.py` | `scripts/finetune_*_teacher.sh`; per-epoch checkpoints for the ladders |
| Experiment grid and ablations (ladders, temperature, training length) | Mine | `scripts/train_student.sh`, `scripts/train_ablation.sh`, `scripts/run_*.py` |
| Evaluation and analysis | Mine | `analysis/`: logit caching, agreement / KL, teacher statistics, memorization gap, class-level analysis |
| Figures, slides and report | Mine | `presentation/make_*.py`, `report/` |
