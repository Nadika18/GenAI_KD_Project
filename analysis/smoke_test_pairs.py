"""Check that all 9 teacher-student pairs build and train under OFA-KD.

For each pair: build the student, teacher and OFA distiller, then time a few
forward/backward steps on random 224x224 inputs (AMP, bf16) and record peak GPU memory.
The ResNet101 teacher here has a random 100-class head (code-path test only).
"""
import argparse
import os
import sys
import time
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'OFAKD'))
from timm.models import create_model, load_checkpoint  # noqa: E402
from custom_forward import register_new_forward  # noqa: E402
from distillers import get_distiller  # noqa: E402

CKPT = os.path.join(os.path.dirname(__file__), '..', 'ckpt', 'teachers')
TEACHERS = {
    'resnet101': os.path.join(CKPT, 'resnet101_cifar100.pth'),
    'vit_small_patch16_224': os.path.join(CKPT, 'vit_small_patch16_224_cifar100.pth'),
    'swin_tiny_patch4_window7_224': os.path.join(CKPT, 'swin_tiny_patch4_window7_224_cifar100.pth'),
}
STUDENTS = ['resnet18', 'resnet50', 'deit_tiny_patch16_224']


def build_teacher(name):
    teacher = create_model(name, num_classes=100)
    path = TEACHERS[name]
    if os.path.exists(path):
        load_checkpoint(teacher, path, use_ema=False)
        status = 'CIFAR-100 checkpoint loaded'
    else:
        status = 'NO CIFAR-100 checkpoint (random head)'
    register_new_forward(teacher)
    teacher.requires_grad_(False)
    return teacher.eval(), status


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--steps', type=int, default=10)
    a = p.parse_args()

    args = SimpleNamespace(ofa_eps=[1.0], ofa_stage=[1, 2, 3, 4], ofa_loss_weight=0.1, ofa_temperature=1.0,
                           gt_loss_weight=1.0, kd_loss_weight=1.0, num_classes=100)
    criterion = torch.nn.CrossEntropyLoss()
    print(f'{"teacher":30s} {"student":24s} {"status":40s} {"ms/step":>8s} {"img/s":>7s} {"peakGB":>7s} {"branch_params(M)":>16s}')
    for t_name in TEACHERS:
        teacher, status = build_teacher(t_name)
        for s_name in STUDENTS:
            student = create_model(s_name, num_classes=100)
            register_new_forward(student)
            args.ofa_eps = [1.0]
            distiller = get_distiller('ofa')(student, teacher, criterion, args).cuda()
            _, extra = distiller.get_learnable_parameters()
            opt = torch.optim.SGD([p for p in distiller.parameters() if p.requires_grad], lr=0.01)
            x = torch.randn(a.batch_size, 3, 224, 224, device='cuda')
            y = torch.randint(0, 100, (a.batch_size,), device='cuda')
            torch.cuda.reset_peak_memory_stats()
            for i in range(a.steps + 3):
                if i == 3:
                    torch.cuda.synchronize()
                    t0 = time.time()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    _, losses = distiller(x, y)
                    loss = sum(losses.values())
                opt.zero_grad()
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            ms = (time.time() - t0) / a.steps * 1000
            ok = torch.isfinite(loss).item()
            print(f'{t_name:30s} {s_name:24s} {status if ok else "NaN LOSS":40s} {ms:8.1f} '
                  f'{a.batch_size / ms * 1000:7.0f} {torch.cuda.max_memory_allocated() / 1e9:7.1f} {extra / 1e6:16.2f}',
                  flush=True)
            del distiller, opt, student
            torch.cuda.empty_cache()
        del teacher


if __name__ == '__main__':
    main()
