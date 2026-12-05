"""Class-imbalance strategies + synthetic long-tail subsampling."""
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn

from .config import C, RT

STRATEGIES = ("ce", "wce", "cb", "sampler", "focal", "la")


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None, ls=0.0):
        super().__init__(); self.g, self.w, self.ls = gamma, weight, ls

    def forward(self, lg, y):
        ce = F.cross_entropy(lg, y, weight=self.w, reduction="none", label_smoothing=self.ls)
        pt = torch.exp(-F.cross_entropy(lg, y, reduction="none"))
        return ((1 - pt) ** self.g * ce).mean()


def build_loss(strategy, ytr, ls):
    """-> (loss_fn(logits, y), per-sample sampling weights or None)
    ce      plain cross-entropy (+label smoothing)
    wce     inverse-frequency weighted CE
    cb      class-balanced CE, effective number of samples (beta=0.999)
    focal   focal loss (gamma=2) with class-balanced alpha
    la      logit adjustment: CE on logits + log prior at train time, raw logits at test time
    sampler class-balanced oversampling (plain CE)"""
    cnt = torch.bincount(ytr, minlength=C).float().clamp(min=1); dev = RT.device
    w_inv = (cnt.sum() / (C * cnt)).to(dev)
    eff = (1 - 0.999) / (1 - 0.999 ** cnt); w_cb = (eff / eff.sum() * C).to(dev)
    logp = torch.log(cnt / cnt.sum()).to(dev)
    if strategy == "ce":      return (lambda lg, y: F.cross_entropy(lg, y, label_smoothing=ls)), None
    if strategy == "wce":     return (lambda lg, y: F.cross_entropy(lg, y, weight=w_inv, label_smoothing=ls)), None
    if strategy == "cb":      return (lambda lg, y: F.cross_entropy(lg, y, weight=w_cb, label_smoothing=ls)), None
    if strategy == "focal":   return FocalLoss(2.0, w_cb, ls), None
    if strategy == "la":      return (lambda lg, y: F.cross_entropy(lg + logp, y, label_smoothing=ls)), None
    if strategy == "sampler": return (lambda lg, y: F.cross_entropy(lg, y, label_smoothing=ls)), (1.0 / cnt)[ytr]
    raise ValueError(f"unknown strategy {strategy}; choose from {STRATEGIES}")


def subsample(y, frac, imb, seed):
    """Indices into y. imb>0 builds an exponential long-tail over the classes ordered by FIXED class index permutation
    (a seed-dependent random order, so the same classes are the tail for all methods within a seed); the smallest class has
    max_count / imb samples. frac<1 then keeps that fraction per class (stratified)."""
    rng = np.random.RandomState(seed); idx = np.arange(len(y)); keep = []
    cnt = np.bincount(y, minlength=C); order = list(np.random.RandomState(1000 + seed).permutation(C))
    top = cnt.max()
    for r, c in enumerate(order):
        n = cnt[c] if not imb else min(cnt[c], int(top * imb ** (-r / (C - 1))))
        n = max(2, int(n * frac)); keep.append(rng.choice(idx[y == c], n, replace=False))
    return np.sort(np.concatenate(keep))
