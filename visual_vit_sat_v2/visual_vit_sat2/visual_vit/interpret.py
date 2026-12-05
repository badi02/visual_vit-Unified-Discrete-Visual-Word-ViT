"""Interpretability of discrete visual words: WHAT concept (which word) the model relies on, not only WHERE it looks.

  word_maps / show_word_maps        image next to its patch->word-id map
  attention_rollout                 CLS->patch attention rollout (needs a model trained with cfg.transformer='own')
  occlusion_importance              model-agnostic importance of every patch (drop of the true-class probability when the patch is
                                    occluded; for visual-word models the patch token is replaced by [MASK] in word space)
  word_importance / show_top_words  aggregate importance per (class, visual word) -> most decisive words, with RGB prototypes
  class_word_histograms             class-conditional word usage (entropy, log-odds): which words are class-specific
  alignment_matrix                  SharedVocabViT: cosine similarity between class TEXT tokens and class-averaged visual-word rows
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from .config import CLASSES, C, RT
from .augment import znorm
from .tokenizers import patchify


def _batch(X, n, device=None):
    return znorm(X[:n].to(device or RT.device).float().div(255))


def _core(model):
    return getattr(model, "core", None)


@torch.no_grad()
def word_maps(model, X, n=16):
    """-> ids (n,g,g) of the top-1 visual word of every patch."""
    model.eval(); idx, _ = model.tokenize(_batch(X, n)) if hasattr(model, "tokenize") else model.tokenizer(_batch(X, n))
    ids = idx[..., 0]; g = int(round(ids.shape[1] ** 0.5)); return ids.view(-1, g, g).cpu()


@torch.no_grad()
def attention_rollout(model, X, n=16, discard=0.0):
    """CLS-to-patch attention rollout (Abnar & Zuidema). Returns (n,g,g). Requires the local transformer (cfg.transformer='own')."""
    core = _core(model) or model; model.eval(); x = _batch(X, n)
    if hasattr(model, "tokenize"):
        idx, w = model.tokenize(x); e = core.embed(idx, w, None)
    else:
        e = model.pix(patchify(x, model.p, model.st))
    z, attns = core.enc(e, return_attn=True)
    A = torch.stack([a.mean(1) for a in attns])                           # (L,B,N,N) head-averaged
    N = A.shape[-1]; I = torch.eye(N, device=A.device)
    R = torch.eye(N, device=A.device).expand(A.shape[1], N, N)
    for a in A:
        a = 0.5 * a + 0.5 * I; a = a / a.sum(-1, keepdim=True); R = a @ R
    cls = R[:, 0, 1:]; g = int(round(cls.shape[1] ** 0.5))
    return (cls / cls.amax(1, keepdim=True)).view(-1, g, g).cpu()


@torch.no_grad()
def occlusion_importance(model, X, y, n=128, chunk=64):
    """-> (importance (n,P), word_ids (n,P) or None, true-class prob (n,)).  importance = p_true(clean) - p_true(patch removed)."""
    model.eval(); core = _core(model); imps, wids, p0s = [], [], []
    for i in range(min(n, len(X))):
        x = _batch(X[i:i + 1], 1); yi = int(y[i])
        if core is not None and hasattr(model, "tokenize") and core.fuse == "words":
            idx, w = model.tokenize(x); P = idx.shape[1]
            base = F.softmax(core(idx, w), 1)[0, yi]
            masks = torch.eye(P, dtype=torch.bool, device=x.device); ps = []
            for j in range(0, P, chunk):
                m = masks[j:j + chunk]; k = len(m)
                ps.append(F.softmax(core(idx.expand(k, -1, -1), w.expand(k, -1, -1), None, mask=m), 1)[:, yi])
            wids.append(idx[0, :, 0].cpu()); ps = torch.cat(ps)
        else:                                                              # generic pixel-level occlusion (value 0 = dataset mean colour)
            p_, st = getattr(model, "p", None), getattr(model, "st", None)
            if p_ is None:
                p_ = st = int(round(x.shape[-1] / 8))
            g = (x.shape[-1] - p_) // st + 1; P = g * g; base = F.softmax(model(x), 1)[0, yi]; ps = []
            for j in range(0, P, chunk):
                ks = range(j, min(P, j + chunk)); xs = x.repeat(len(ks), 1, 1, 1)
                for r, k in enumerate(ks):
                    a, b = divmod(k, g); xs[r, :, a * st:a * st + p_, b * st:b * st + p_] = 0
                ps.append(F.softmax(model(xs), 1)[:, yi])
            ps = torch.cat(ps)
        imps.append((base - ps).cpu()); p0s.append(float(base))
    return torch.stack(imps), (torch.stack(wids) if wids else None), np.array(p0s)


def word_importance(model, X, y, n=256):
    """DataFrame(class, word, count, mean_drop) of occlusion importance aggregated per (class, word); visual-word models only."""
    imp, wid, _ = occlusion_importance(model, X, y, n)
    assert wid is not None, "word-level analysis needs a visual-word model (VWNet) with fuse='words'"
    rows = []
    for c in range(C):
        sel = (y[:len(imp)] == c).nonzero().flatten()
        if len(sel) == 0: continue
        w = wid[sel].flatten().numpy(); v = imp[sel].flatten().numpy()
        df = pd.DataFrame(dict(word=w, drop=v)).groupby("word")["drop"].agg(["count", "mean"]).reset_index()
        df["class"] = CLASSES[c]; rows.append(df.rename(columns={"mean": "mean_drop"}))
    return pd.concat(rows, ignore_index=True)[["class", "word", "count", "mean_drop"]]


@torch.no_grad()
def class_word_histograms(model, X, y, n=2000):
    """-> (hist (C,K) class-conditional word frequencies, entropy per class, log-odds (C,K) vs the other classes)."""
    model.eval(); tok = model.tokenizer; K = tok.K; H = torch.zeros(C, K)
    for i in range(0, min(n, len(X)), 128):
        idx = model.tokenize(_batch(X[i:i + 128], 128))[0][..., 0].cpu() if hasattr(model, "tokenize") else tok(_batch(X[i:i + 128], 128))[0][..., 0].cpu()
        for c in range(C):
            m = (y[i:i + 128] == c)
            if m.any(): H[c] += torch.bincount(idx[m.cpu()].flatten(), minlength=K).float()
    P = (H + 1) / (H + 1).sum(1, keepdim=True); ent = -(P * P.log()).sum(1)
    rest = (H.sum(0, keepdim=True) - H + 1); rest = rest / rest.sum(1, keepdim=True)
    return P, ent, (P / rest).log()


def show_word_maps(model, X, y=None, n=6):
    ids = word_maps(model, X, n); K = model.tokenizer.K
    fig, ax = plt.subplots(2, n, figsize=(2.2 * n, 4.6))
    for i in range(n):
        ax[0, i].imshow(X[i].permute(1, 2, 0).numpy()); ax[0, i].axis("off")
        if y is not None: ax[0, i].set_title(CLASSES[int(y[i])], fontsize=7)
        ax[1, i].imshow(ids[i].numpy(), cmap="nipy_spectral", vmin=0, vmax=max(1, K - 1), interpolation="nearest"); ax[1, i].axis("off")
    plt.suptitle("image / visual-word map (colour = word id)"); plt.tight_layout(); plt.show()


def show_attention(model, X, y=None, n=6):
    """image, word map and attention-rollout overlay side by side (model trained with transformer='own')."""
    R = attention_rollout(model, X, n); ids = word_maps(model, X, n) if hasattr(model, "tokenize") else None
    rows = 3 if ids is not None else 2; fig, ax = plt.subplots(rows, n, figsize=(2.2 * n, 2.3 * rows))
    for i in range(n):
        img = X[i].permute(1, 2, 0).numpy(); ax[0, i].imshow(img); ax[0, i].axis("off")
        if y is not None: ax[0, i].set_title(CLASSES[int(y[i])], fontsize=7)
        heat = F.interpolate(R[i][None, None], size=img.shape[:2], mode="bilinear")[0, 0].numpy()
        ax[1, i].imshow(img); ax[1, i].imshow(heat, cmap="jet", alpha=0.45); ax[1, i].axis("off")
        if ids is not None: ax[2, i].imshow(ids[i].numpy(), cmap="nipy_spectral", interpolation="nearest"); ax[2, i].axis("off")
    plt.tight_layout(); plt.show()


@torch.no_grad()
def show_top_words(model, X, y, n=256, per_class=4, min_count=5, cfg=None):
    """For each class: the visual words whose occlusion hurts the true-class probability most, drawn as mean RGB prototype patches."""
    from .config import CFG
    cfg = cfg or CFG(); df = word_importance(model, X, y, n); df = df[df["count"] >= min_count]
    xb = X[:n].to(RT.device).float().div(255); ids = model.tokenize(znorm(xb))[0][..., 0].cpu()
    pt = patchify(xb, cfg.patch, cfg.stride).cpu(); K = model.tokenizer.K
    S = torch.zeros(K, pt.shape[-1]).index_add_(0, ids.flatten(), pt.reshape(-1, pt.shape[-1])); cnt = torch.bincount(ids.flatten(), minlength=K).float()
    proto = (S / cnt.clamp(min=1)[:, None]).view(K, 3, cfg.patch, cfg.patch).permute(0, 2, 3, 1).clamp(0, 1).numpy()
    fig, ax = plt.subplots(C, per_class, figsize=(1.6 * per_class, 1.5 * C))
    for c in range(C):
        top = df[df["class"] == CLASSES[c]].sort_values("mean_drop", ascending=False).head(per_class)
        for j in range(per_class):
            a = ax[c, j]; a.axis("off")
            if j < len(top):
                w = int(top.iloc[j]["word"]); a.imshow(proto[w], interpolation="nearest"); a.set_title(f"w{w} Δp={top.iloc[j]['mean_drop']:.2f}", fontsize=6)
        ax[c, 0].text(-0.1, 0.5, CLASSES[c], transform=ax[c, 0].transAxes, ha="right", va="center", fontsize=7)
    plt.tight_layout(); plt.show(); return df


@torch.no_grad()
def alignment_matrix(model, X, y, n=2000, plot=True):
    """SharedVocabViT: row c = cosine between the class-c TEXT token and the class-weighted mean of the visual-word rows that occur in
    class-c images. A strong diagonal means image and text tokens were pulled into the same space. Returns (C,C) numpy."""
    model.eval(); E = model.emb.weight[:model.K]; T = model.text_embeddings(); M = torch.zeros(C, model.emb.weight.shape[1], device=E.device)
    for c in range(C):
        sel = (y[:n] == c).nonzero().flatten()
        if len(sel) == 0: continue
        ids = model.tokenizer(znorm(X[sel[:200]].to(RT.device).float().div(255)))[0][..., 0].flatten()
        M[c] = model.ln_e(E[ids]).mean(0)
    A = (F.normalize(T, dim=-1) @ F.normalize(M, dim=-1).t()).cpu().numpy()
    if plot:
        plt.figure(figsize=(5, 4.5)); plt.imshow(A, cmap="viridis"); plt.xticks(range(C), CLASSES, rotation=90, fontsize=6); plt.yticks(range(C), CLASSES, fontsize=6)
        plt.colorbar(); plt.title("text-token vs class visual-word embedding (cosine)"); plt.tight_layout(); plt.show()
    return A
