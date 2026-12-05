"""Summaries, paired statistical tests and visual-word diagnostics."""
import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy import stats
from sklearn import metrics as skm

from .config import CFG, RT
from .augment import znorm
from .tokenizers import patchify
from . import data as datamod

KEY = ["val_f1", "test_f1", "test_bacc", "test_mcc", "test_auc"]


def summarize(runner, pattern=None, cols=None):
    """mean/std over seeds per experiment (all test + external + robustness columns by default)."""
    r = runner.res
    d = r if pattern is None else r[r.exp.str.contains(pattern)]
    ext = [c for c in r.columns if c.startswith("ext_") and (c.endswith("_f1") or c.endswith("_bacc") or c.endswith("_open_acc"))]
    cols = cols or [c for c in KEY + ext + ["rob_mean"] if c in r.columns]
    return d.groupby("exp")[cols].agg(["mean", "std"]).round(4)


def compare(runner, a, b, base=None, boot=2000, seed=0):
    """Paired McNemar + paired bootstrap of macro-F1 difference (a - b) on the source test set, per seed."""
    base = base or CFG()
    y = datamod.get_data(base.prep, base.img)["te"][1].numpy()
    rng = np.random.RandomState(seed); res = runner.res; rows = []
    for sd in sorted(set(res[res.exp == a].seed) & set(res[res.exp == b].seed)):
        fa, fb = f"{RT.out}/preds/{a}_s{sd}.npy", f"{RT.out}/preds/{b}_s{sd}.npy"
        if not (os.path.exists(fa) and os.path.exists(fb)): continue
        pa, pb = np.load(fa).argmax(1), np.load(fb).argmax(1); ca, cb = pa == y, pb == y
        n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
        pm = stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
        d = [skm.f1_score(y[i], pa[i], average="macro") - skm.f1_score(y[i], pb[i], average="macro")
             for i in (rng.randint(0, len(y), len(y)) for _ in range(boot))]
        rows.append(dict(seed=sd, f1_diff=np.mean(d), ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5),
                         mcnemar_p=pm, a_only=n10, b_only=n01))
    return pd.DataFrame(rows)


def bar(runner, pattern, metric="test_f1", figsize=(10, 3.5)):
    g = runner.res[runner.res.exp.str.contains(pattern)].groupby("exp")[metric].agg(["mean", "std"]).fillna(0)
    ax = g["mean"].plot.bar(yerr=g["std"], figsize=figsize, capsize=3)
    ax.set_ylabel(metric); ax.set_ylim(max(0, g["mean"].min() - 0.05), 1.0)
    plt.tight_layout(); plt.show()


@torch.no_grad()
def show_codebook(tok, X, cfg=None, n_img=300, n_words=24):
    """Prototype RGB patches (mean of all patches assigned to a word) of the most frequent words + vocabulary usage."""
    cfg = cfg or CFG()
    xb = X[:n_img].to(RT.device).float().div(255)
    idx = tok(znorm(xb))[0][..., 0].cpu()
    pt = patchify(xb, cfg.patch, cfg.stride).cpu(); K = tok.K
    cnt = torch.bincount(idx.flatten(), minlength=K).float()
    mean_p = torch.zeros(K, pt.shape[-1]).index_add_(0, idx.flatten(), pt.reshape(-1, pt.shape[-1])) / cnt.clamp(min=1)[:, None]
    pr = cnt / cnt.sum(); perp = float(torch.exp(-(pr[pr > 0] * pr[pr > 0].log()).sum()))
    print(f"K={K}  used={(cnt > 0).sum().item()}  perplexity={perp:.1f}")
    fig, ax = plt.subplots(3, 8, figsize=(12, 5))
    for a, w in zip(ax.flat, cnt.argsort(descending=True)[:n_words]):
        a.imshow(mean_p[w].view(3, cfg.patch, cfg.patch).permute(1, 2, 0).clamp(0, 1).numpy(), interpolation="nearest")
        a.set_title(f"w{int(w)} ({int(cnt[w])})", fontsize=7); a.axis("off")
    plt.show()
    plt.figure(figsize=(6, 2.5)); plt.plot(cnt.sort(descending=True).values.numpy()); plt.yscale("log"); plt.title("word usage (sorted)"); plt.show()
    return dict(K=K, used=int((cnt > 0).sum()), perplexity=perp)


def codebook_table(runner, pattern=None):
    """Quality + cost of every vocabulary: fit time, quantisation error, Davies-Bouldin (lower = better separated), perplexity /
    utilisation of word usage (collapse diagnostic), metaheuristic gain over its own start."""
    r = runner.res; d = r if pattern is None else r[r.exp.str.contains(pattern)]
    cols = [c for c in ["tok_fit_time", "tok_sse", "tok_db", "tok_perplexity", "tok_use_perplexity", "tok_use_util", "tok_mh_gain"] if c in d.columns]
    return d.groupby("exp")[["val_f1", "test_f1"] + cols].mean().round(4)


def plot_lowdata(runner, groups, metric="test_f1"):
    """groups: {label: [exp names]} (names of all fractions of one method) -> learning curve vs training fraction."""
    plt.figure(figsize=(5.5, 3.8)); r = runner.res
    for lab, names in groups.items():
        g = r[r.exp.isin(names)].groupby("train_frac")[metric].agg(["mean", "std"]).fillna(0).sort_index()
        plt.errorbar(g.index, g["mean"], yerr=g["std"], marker="o", capsize=2, label=lab)
    plt.xscale("log"); plt.xlabel("fraction of labelled training data"); plt.ylabel(metric); plt.legend(fontsize=7); plt.grid(alpha=.3)
    plt.tight_layout(); plt.show()


def vs_reference(runner, ref, others, base=None, metric="test_f1"):
    """mean seed-paired macro-F1 difference of every experiment in `others` against `ref` (+ McNemar significance count)."""
    rows = []
    for o in others:
        c = compare(runner, o, ref, base=base)
        if len(c): rows.append(dict(exp=o, ref=ref, seeds=len(c), f1_diff=c.f1_diff.mean(), n_sig_p05=int((c.mcnemar_p < 0.05).sum())))
    return pd.DataFrame(rows).round(4)
