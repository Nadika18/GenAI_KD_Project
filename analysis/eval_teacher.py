"""Evaluate a CIFAR-100 teacher checkpoint on the 10k test set.

Tries both normalizations (CIFAR-100 stats used by the current OFAKD code, ImageNet stats used by
the older code that produced the released checkpoints) and both raw / EMA weights. Saves test
logits for the best setting plus summary stats of the teacher's predictions.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torchvision import transforms

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'OFAKD'))
from timm.models import create_model, load_checkpoint  # noqa: E402

NORMS = {
    'cifar': ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    'imagenet': ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


def make_loader(data_dir, norm, batch_size=500):
    mean, std = NORMS[norm]
    # matches timm's eval transform at 224 with crop_pct=0.875: resize 256 -> center crop 224
    tf = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    ds = torchvision.datasets.CIFAR100(data_dir, train=False, transform=tf)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, num_workers=16, pin_memory=True)


@torch.no_grad()
def predict(model, loader):
    logits, labels = [], []
    for x, y in loader:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(x.cuda(non_blocking=True))
        logits.append(out.float().cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def summarize(logits, labels):
    p = F.softmax(logits, dim=1)
    pred = p.argmax(1)
    correct = pred.eq(labels)
    conf = p.max(1).values
    bins = torch.linspace(0, 1, 16)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.float().mean().item() * abs(conf[m].mean().item() - correct[m].float().mean().item())
    per_class = torch.zeros(100)
    for c in range(100):
        per_class[c] = correct[labels == c].float().mean()
    return {
        'top1': correct.float().mean().item() * 100,
        'mean_p_true': p.gather(1, labels[:, None]).mean().item(),
        'mean_entropy': (-(p * p.clamp_min(1e-12).log()).sum(1)).mean().item(),
        'dark_knowledge_mass': (1 - p.gather(1, labels[:, None]).squeeze(1))[correct].mean().item(),
        'ece': ece,
        'per_class_min': per_class.min().item() * 100,
        'per_class_max': per_class.max().item() * 100,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data', default='data/cifar100')
    ap.add_argument('--out', default='results/teachers')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    has_ema = 'state_dict_ema' in torch.load(a.ckpt, map_location='cpu', weights_only=False)
    best = None
    for use_ema in ([False, True] if has_ema else [False]):
        model = create_model(a.model, num_classes=100)
        load_checkpoint(model, a.ckpt, use_ema=use_ema)
        model = model.cuda().eval()
        for norm in NORMS:
            logits, labels = predict(model, make_loader(a.data, norm))
            s = summarize(logits, labels)
            print(f'{a.model:30s} ema={use_ema!s:5s} norm={norm:8s} top1={s["top1"]:.2f}', flush=True)
            if best is None or s['top1'] > best[0]['top1']:
                best = (dict(s, ema=use_ema, norm=norm, model=a.model, ckpt=a.ckpt), logits, labels)

    stats, logits, labels = best
    np.save(os.path.join(a.out, f'{a.model}_test_logits.npy'), logits.numpy())
    np.save(os.path.join(a.out, 'test_labels.npy'), labels.numpy())
    with open(os.path.join(a.out, f'{a.model}_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)
    print('BEST', json.dumps(stats))


if __name__ == '__main__':
    main()
