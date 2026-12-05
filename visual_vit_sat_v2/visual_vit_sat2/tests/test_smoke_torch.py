"""Torch smoke test on synthetic RGB data (no datasets needed). Run on Kaggle / any machine with torch + vit-pytorch:
    !python tests/test_smoke_torch.py
Covers: every descriptor x clustering algorithm (k-means, k-means++, PSO, GWO, ACO) with codebook-quality checks, VQ-VAE / dVAE /
end-to-end VQ-ViT / shared visual-text vocabulary, centroid init, sin-cos 2-D positions, MVWM + masked-pixel pre-training and
fine-tune / linear probe from the checkpoints, interpretability tools, imbalance strategies, the Runner end-to-end and statistics."""
import os, sys, tempfile
import matplotlib; matplotlib.use("Agg")
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from visual_vit import data, analysis, interpret
from visual_vit.config import CFG, init_runtime, RT, C
from visual_vit.models import build_model, check_vit_pytorch, VWNet, VQViT, PixelViT, SharedVocabViT
from visual_vit.tokenizers import get_tokenizer, n_patches, DESCRIPTORS
from visual_vit.codebooks import build_codebook, quality, pso, gwo, aco
from visual_vit.engine import Runner
from visual_vit.pretrain import pretrain
from visual_vit.experiments import ckpt, stages, ssl_plan
from visual_vit.augment import gpu_augment, znorm, CORRUPTIONS
from visual_vit.imbalance import build_loss, subsample, STRATEGIES

init_runtime(out=tempfile.mkdtemp(), quick=True); check_vit_pytorch()
S = 32; g = torch.Generator().manual_seed(0)
def synth(n, classes=range(C)):
    cl = list(classes); y = torch.tensor([cl[i % len(cl)] for i in range(n)])
    X = (torch.rand(n, 3, S, S, generator=g) * 90).to(torch.uint8)
    for i in range(n):
        c = int(y[i]); X[i, c % 3, 4 + 2 * (c // 3): 14 + 2 * (c // 3), 6:22] += 120
    return X, y
Xtr, ytr = synth(300); Xte, yte = synth(100); Xa, ya_ = synth(60, [1, 0, 7]); Xb, yb_ = synth(60, range(9))
mean = Xtr.float().div(255).mean((0, 2, 3)).view(1, 3, 1, 1); std = Xtr.float().div(255).std((0, 2, 3)).view(1, 3, 1, 1)
data._DATA[("raw", S)] = dict(tr=(Xtr, ytr), te=(Xte, yte), ext={"ucmerced": (Xa, ya_), "resisc45": (Xb, yb_)}, stats=(mean, std), report={})
base = CFG(img=S, patch=8, stride=8, dim=64, depth=2, heads=4, mlp=128, bs=32, epochs=2, seeds=(0,), warmup=1)
RT.mean, RT.std, RT.norm = mean, std, "dataset"
x = torch.rand(8, 3, S, S, device=RT.device); xn = znorm(x); P = n_patches(S, 8, 8)

# ---- augmentation / normalisation / corruptions
for aug in ["overhead", "upright"]:
    a = gpu_augment(x, aug); assert a.shape == x.shape and a.min() >= 0 and a.max() <= 1
for nm in ["dataset", "image"]:
    RT.norm = nm; assert torch.isfinite(znorm(x)).all()
RT.norm = "dataset"
for n, fn in CORRUPTIONS.items(): assert fn(x).shape == x.shape, n

# ---- descriptors x classical clustering, soft assignment
for m in DESCRIPTORS:
    for k in (1, 3):
        tok = get_tokenizer(dict(method=m, K=32, topk=k), base, Xtr, 0); ids, w = tok(xn)
        assert ids.shape == (8, P, k) and w.shape == ids.shape and int(ids.max()) < 32, (m, k)
        assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-4)
        assert {"sse", "db", "perplexity", "use_util", "fit_time"} <= set(tok.info), tok.info
# ---- bio-inspired codebooks: monotone non-increasing best fitness, quality metrics, same interface
Pd = torch.randn(4000, 16, device=RT.device) + torch.randint(0, 4, (4000, 1), device=RT.device).float() * 3
for name, fn in [("pso", pso), ("gwo", gwo), ("aco", aco)]:
    Cb, hist = fn(Pd, 8, seed=0, pop=4, mh_iters=3, M=1500)
    assert Cb.shape == (8, 16) and all(hist[i + 1] <= hist[i] + 1e-6 for i in range(len(hist) - 1)), (name, hist)
    C2, info = build_codebook(Pd, 8, name, 0, 5, pop=4, mh_iters=3, refine=2, M=1500); q = quality(Pd, C2)
    assert C2.shape == (8, 16) and info["fit_time"] > 0 and q["perplexity"] >= 1 and 0 < q["util"] <= 1, (name, q)
for cl in ["kmeanspp", "pso", "gwo", "aco"]:
    tok = get_tokenizer(dict(method="hybrid", K=32, cluster=cl, cluster_kw=dict(pop=4, mh_iters=3, M=2000, refine=2)), base, Xtr, 0)
    assert tok(xn)[0].shape == (8, P, 1) and "mh_gain" in tok.info or cl == "kmeanspp"
# ---- neural tokenizers
for m in ["vqvae", "dvae"]:
    tok = get_tokenizer(dict(method=m, K=32), base, Xtr, 0); ids, w = tok(xn); assert ids.shape == (8, P, 1) and tok.centroids.shape[0] == 32, m
# ---- models: every variant forward, centroid init, positional encodings, own transformer
variants = [dict(method="hybrid", K=32), dict(method="sift_color", K=32, topk=3), dict(method="pixelvit"), dict(method="vqvit", K=32),
            dict(method="vqvit", K=32, residual=True), dict(method="hybrid", K=32, shared=True), dict(method="vqvae", K=32)]
for vwd in variants:
    for ov in [dict(), dict(pos="sincos2d", init="centroid", transformer="own")]:
        cfg = CFG(**{**base.__dict__, **ov}); net = build_model(cfg, vwd, Xtr, 0).to(RT.device).train()
        assert net(xn).shape == (8, C), (vwd, ov)
        if isinstance(net, VQViT): assert net.aux_loss is not None and net.last_perplexity >= 1
for fuse, init, wd in [("add", "centroid", 0.1), ("words", "random", 0.0)]:
    cfg = CFG(**{**base.__dict__, "fuse": fuse, "init": init, "word_drop": wd}); net = build_model(cfg, dict(method="hybrid", K=32), Xtr, 0).to(RT.device).train(); assert net(xn).shape == (8, C)
cfg = CFG(**{**base.__dict__, "stride": 4}); assert build_model(cfg, dict(method="hog", K=32), Xtr, 0).to(RT.device)(xn).shape == (8, C)
# ---- masked modelling heads
net = VWNet(get_tokenizer(dict(method="hybrid", K=32), base, Xtr, 0), base, mlm=True).to(RT.device).train()
lg, tg = net.mlm(xn, 0.5); assert lg.shape[0] == tg.shape[0] > 0 and lg.shape[1] == 32 and torch.isfinite(torch.nn.functional.cross_entropy(lg, tg))
pv = PixelViT(P, base, rec=True).to(RT.device).train(); pr, tgt = pv.mae(xn, 0.5); assert pr.shape == tgt.shape
# ---- imbalance
for s in STRATEGIES:
    lf, sw = build_loss(s, ytr, 0.1); assert float(lf(torch.randn(8, C, device=RT.device), ytr[:8].to(RT.device))) > 0
sel = subsample(ytr.numpy(), 1.0, 10, 0); cnt = np.bincount(ytr.numpy()[sel], minlength=C); assert cnt.max() / cnt.min() >= 8

# ---- runner end-to-end (supervised)
R = Runner(base)
R.run("ViT_base", robust=True); R.run("VW_hybrid", vw=dict(method="hybrid", K=32), robust=True)
R.run("TOK_pso", vw=dict(method="hybrid", K=32, cluster="pso", cluster_kw=dict(pop=4, mh_iters=3, M=2000, refine=2)))
R.run("TOK_vqvit", vw=dict(method="vqvit", K=32)); R.run("TOK_dvae", vw=dict(method="dvae", K=32)); R.run("SHARED", vw=dict(method="hybrid", K=32, shared=True))
R.run("VW_soft", vw=dict(method="hog", K=32, topk=3), strategy="la", aug="upright", norm="image")
R.run("cv_probe", fold=0, vw=dict(method="pixel", K=32), seeds=(0,))
assert "ext_ucmerced_f1" in R.res.columns and "tok_sse" in R.res.columns and "tok_perplexity" in R.res.columns
# ---- self-supervised pre-training -> fine-tune / linear probe
pretrain(R, "T_mvwm", kind="mvwm", vw=dict(method="hybrid", K=32), epochs=2); pretrain(R, "T_mae", kind="mae", epochs=2)
R.run("FT_mvwm", vw=dict(method="hybrid", K=32), init_from=ckpt("T_mvwm"), train_frac=0.5)
R.run("FT_mae", vw=dict(method="pixelvit"), init_from=ckpt("T_mae"), train_frac=0.5)
R.run("LP_mvwm", vw=dict(method="hybrid", K=32), init_from=ckpt("T_mvwm"), probe="linear")
assert R.res[R.res.exp == "FT_mvwm"].pretrained.iloc[0]
# ---- interpretability
cfg = CFG(**{**base.__dict__, "transformer": "own"}); own = build_model(cfg, dict(method="hybrid", K=32), Xtr, 0).to(RT.device)
assert interpret.attention_rollout(own, Xte, 4).shape == (4, 4, 4)
imp, wid, p0 = interpret.occlusion_importance(own, Xte, yte, n=3); assert imp.shape == (3, P) and wid.shape == (3, P)
df = interpret.word_importance(own, Xte, yte, n=20); assert {"class", "word", "count", "mean_drop"} <= set(df.columns)
pv = PixelViT(P, cfg).to(RT.device); assert interpret.occlusion_importance(pv, Xte, yte, n=2)[0].shape == (2, P)
Hh, ent, lo = interpret.class_word_histograms(own, Xte, yte, n=100); assert Hh.shape == (C, 32)
sh = build_model(base, dict(method="hybrid", K=32, shared=True), Xtr, 0).to(RT.device); assert interpret.alignment_matrix(sh, Xte, yte, plot=False).shape == (C, C)
interpret.show_word_maps(own, Xte, yte, 3)
# ---- plan objects + statistics
plan = ssl_plan("hybrid", 32); assert plan["pretrain"] and plan["finetune"] and plan["probe"]; assert all(len(v) for v in stages("hybrid", 32).values())
print(analysis.summarize(R).T.head(10)); print(analysis.codebook_table(R)); print(analysis.compare(R, "VW_hybrid", "ViT_base", base=base, boot=50))
print("SMOKE TEST PASSED")
