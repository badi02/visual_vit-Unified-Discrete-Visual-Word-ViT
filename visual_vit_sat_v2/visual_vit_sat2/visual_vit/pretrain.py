"""Self-supervised pre-training (labels are never used).

kind='mvwm'  Masked Visual Word Modelling (BEiT/BERT-style): the image is tokenised into visual-word ids, 40-50 % of the
             tokens are replaced by a learnable [MASK] embedding, and the Transformer predicts the ORIGINAL word id of every
             masked patch with plain cross-entropy.  Targets are discrete, so no capacity is spent on pixel-level texture.
kind='mae'   Masked-pixel baseline (SimMIM/MAE-style regression of per-patch-normalised pixels) on the same Encoder, used to test
             the claim that discrete targets beat raw-pixel targets.

Checkpoints  <out>/ckpt/<name>_s<seed>.pt  = dict(state, tok, kind, cfg).  The tokenizer is stored with the weights: word ids only keep
their meaning with the codebook they were pre-trained with, so fine-tuning (Runner.run(init_from=...)) re-uses it.

Pre-training pool: the labelled source TRAIN split WITHOUT labels (the test split is never touched). data='src+ext' additionally
uses the unlabeled external images (unsupervised domain adaptation; report it as such, it is NOT a clean external evaluation).
"""
import os
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

from .config import CFG, RT
from .augment import znorm, gpu_augment
from .engine import make_opt_sched, set_seed
from .models import VWNet, PixelViT
from .tokenizers import get_tokenizer, n_patches
from . import data as datamod


@torch.no_grad()
def _ssl_eval(model, kind, Xv, ratio, bs=128):
    model.eval(); torch.manual_seed(0); tot, n, hit = 0.0, 0, 0
    for i in range(0, len(Xv), bs):
        x = znorm(Xv[i:i + bs].to(RT.device).float().div(255))
        with torch.autocast(RT.dev_type, dtype=torch.float16, enabled=RT.amp):
            if kind == "mvwm":
                lg, tgt = model.mlm(x, ratio); lg = lg.float()
                tot += float(F.cross_entropy(lg, tgt, reduction="sum")); hit += int((lg.argmax(1) == tgt).sum()); n += len(tgt)
            else:
                pred, tgt = model.mae(x, ratio); tot += float(((pred.float() - tgt) ** 2).mean(-1).sum()); n += len(tgt)
    return dict(loss=tot / n, acc=hit / n if kind == "mvwm" else float("nan"))


def pretrain(runner, name, kind="mvwm", vw=None, seed=0, epochs=100, mask_ratio=0.5, lr=5e-4, wd=0.05, data="src", log_every=10, **ov):
    """-> checkpoint path (skips if it already exists).  vw is required for kind='mvwm' (tokenizer spec), ignored for 'mae'.
    ov: CFG overrides (patch, stride, aug, norm, prep, bs ...)."""
    cfg = CFG(**{**asdict(runner.base), **ov})
    path = f"{RT.out}/ckpt/{name}_s{seed}.pt"
    if os.path.exists(path):
        print("exists:", path); return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if RT.quick: epochs = 2
    D = datamod.get_data(cfg.prep, cfg.img); RT.norm = cfg.norm; RT.mean, RT.std = D["stats"]
    Xu = D["tr"][0]
    if data == "src+ext": Xu = torch.cat([Xu] + [X for X, _ in D["ext"].values()])
    set_seed(seed); perm = torch.randperm(len(Xu), generator=torch.Generator().manual_seed(seed))
    nv = max(64, int(0.05 * len(Xu))); Xv, Xt = Xu[perm[:nv]], Xu[perm[nv:]]
    P = n_patches(cfg.img, cfg.patch, cfg.stride); tok = None
    if kind == "mvwm":
        assert vw is not None, "mvwm needs a tokenizer spec, e.g. vw=dict(method='hybrid', K=256)"
        tok = get_tokenizer({**vw, "topk": 1}, cfg, Xt, seed); model = VWNet(tok, cfg, mlm=True)
    elif kind == "mae":
        model = PixelViT(P, cfg, rec=True)
    else:
        raise ValueError(kind)
    dev = RT.device; model.to(dev); Xg = Xt.to(dev); N = len(Xg); bs = cfg.bs; spe = max(1, N // bs)
    opt, sch = make_opt_sched(model, lr, wd, spe * epochs, spe * min(5, max(1, epochs // 10)))
    scaler = torch.amp.GradScaler("cuda", enabled=RT.amp); t0 = time.time(); hist = []
    for ep in range(epochs):
        model.train(); perm = torch.randperm(N, device=dev); run_loss = 0.0
        for i in range(0, N - bs + 1, bs):
            x = znorm(gpu_augment(Xg[perm[i:i + bs]].float().div(255), cfg.aug))
            with torch.autocast(RT.dev_type, dtype=torch.float16, enabled=RT.amp):
                if kind == "mvwm":
                    lg, tgt = model.mlm(x, mask_ratio); loss = F.cross_entropy(lg.float(), tgt)
                else:
                    pred, tgt = model.mae(x, mask_ratio); loss = ((pred.float() - tgt) ** 2).mean()
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(opt); scaler.update(); sch.step(); run_loss += float(loss)
        if (ep + 1) % log_every == 0 or ep == epochs - 1:
            m = _ssl_eval(model, kind, Xv, mask_ratio); hist.append((ep + 1, run_loss / spe, m["loss"], m["acc"]))
            print(f"[{name} s{seed}] ep {ep + 1:3d} train_loss={run_loss / spe:.4f} val_loss={m['loss']:.4f}" + (f" masked-word acc={m['acc']:.3f}" if kind == "mvwm" else ""))
    if tok is not None: tok.to("cpu")
    torch.save(dict(state={k: v.detach().cpu() for k, v in model.state_dict().items()}, tok=tok, kind=kind, cfg=asdict(cfg), hist=hist), path)
    if tok is not None: tok.to(dev)
    print(f"saved {path}  ({(time.time() - t0) / 60:.1f} min)")
    return path
