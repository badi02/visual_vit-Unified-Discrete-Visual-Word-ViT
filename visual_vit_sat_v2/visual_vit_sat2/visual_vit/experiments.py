"""Staged experiment grid for EuroSAT -> UC Merced / RESISC45 / AID.  Phases follow the research roadmap:

Phase 1 (supervised, small-data):  S1 methods, S2 vocabulary size V, S3 patch, S4 soft words, S5 fusion/init/mask, S6-S9 imbalance /
                                   low-data / preprocessing, S10 TOKENIZER FAMILIES (classical vs bio-inspired vs neural vs end-to-end),
                                   S11 metaheuristic hyper-parameters, S12 positional encoding, S13 shared visual/text vocabulary,
                                   S14 local-transformer variants (attention rollout).
Phase 2 (self-supervised):         ssl_plan(): Masked Visual Word Modelling vs masked-pixel baseline, fine-tuned at several label fractions
                                   + linear probing.
Protocol: explore with 1 seed -> choose by VALIDATION macro-F1 -> confirm with 5 seeds.
"""
import os

from .config import RT

CLASSICAL = ("pixel", "hog", "stats", "hybrid", "sift", "sift_color")


def S(name, vw=None, **ov):
    """Experiment spec: name, vw (None = baseline ViT), CFG overrides (+ run() options init_from / probe)."""
    return dict(name=name, vw=vw, ov=ov)


def pick_best(runner, suffix="_K256", among=CLASSICAL):
    """Best CLASSICAL descriptor by mean VALIDATION macro-F1 among the S1 runs (never uses test/external data)."""
    r = runner.res
    d = r[r.exp.str.startswith("VW_") & r.exp.str.endswith(suffix) & r.method.isin(among)]
    return d.groupby("method").val_f1.mean().idxmax()


def pick_best_bio(runner, best, among=("pso", "gwo", "aco"), prefix="TOK_"):
    """Best metaheuristic clustering algorithm for descriptor `best` by mean validation F1 (S10 runs)."""
    r = runner.res
    d = r[r.exp.str.startswith(prefix) & (r.method == best) & r.cluster.isin(list(among))]
    return d.groupby("cluster").val_f1.mean().idxmax()


def stages(best="hybrid", K=256):
    b = lambda **k: {"method": best, "K": K, **k}
    return {
        # ---------------- Phase 1 ----------------
        "S1_methods": [S("ViT_base", robust=True)] +
                      [S(f"VW_{m}_K{K}", vw=dict(method=m, K=K), robust=True) for m in list(CLASSICAL) + ["vqvae", "dvae"]],
        "S2_K": [S(f"VW_{best}_K{k}", vw=b(K=k)) for k in [64, 128, 512, 1024, 4096]],
        "S3_patch": [S("ViT_base_p4", patch=4, stride=4, bs=64), S(f"VWp4_{best}", vw=b(), patch=4, stride=4, bs=64),
                     S("ViT_base_p16", patch=16, stride=16), S(f"VWp16_{best}", vw=b(), patch=16, stride=16),
                     S(f"VWp8s4_{best}", vw=b(), patch=8, stride=4, bs=64)],
        "S4_soft": [S(f"VWsoft{k}_{best}", vw=b(topk=k)) for k in [3, 5]] + [S(f"VWsoft3t1_{best}", vw=b(topk=3, tau=1.0))],
        "S5_fusion": [S(f"VWadd_{best}", vw=b(), fuse="add"), S(f"VWcinit_{best}", vw=b(), init="centroid"),
                      S(f"VWdrop10_{best}", vw=b(), word_drop=0.10), S(f"VWadd_cinit_{best}", vw=b(), fuse="add", init="centroid")],
        "S6_imb_natural": [S(f"ViT_base_{st}", strategy=st) for st in ["wce", "cb", "sampler", "focal", "la"]] +
                          [S(f"VW_{best}_{st}", vw=b(), strategy=st) for st in ["wce", "cb", "sampler", "focal", "la"]],
        "S7_longtail": [S(f"ViT_base_IF{f}_{st}", imb=f, strategy=st) for f in [10, 50] for st in ["ce", "wce", "la", "sampler"]] +
                       [S(f"VW_{best}_IF{f}_{st}", vw=b(), imb=f, strategy=st) for f in [10, 50] for st in ["ce", "wce", "la", "sampler"]],
        "S8_lowdata": [S(f"ViT_base_frac{fr}", train_frac=fr) for fr in [0.02, 0.05, 0.1, 0.25]] +
                      [S(f"VW_{best}_frac{fr}", vw=b(), train_frac=fr) for fr in [0.02, 0.05, 0.1, 0.25]],
        "S9_prep": [S(f"ViT_base_{pp}", prep=pp) for pp in ["stretch", "clahe"]] + [S(f"VW_{best}_{pp}", vw=b(), prep=pp) for pp in ["stretch", "clahe"]] +
                   [S("ViT_base_norm-image", norm="image"), S(f"VW_{best}_norm-image", vw=b(), norm="image"),
                    S("ViT_base_aug-upright", aug="upright"), S(f"VW_{best}_aug-upright", vw=b(), aug="upright")],
        # tokenizer families (Phase-1 ablation 2): standard ViT (ViT_base, S1) vs classical vs bio-inspired vs neural vs end-to-end
        "S10_tokenizers": [S("TOK_pixelvit_scratch", vw=dict(method="pixelvit"))] +
                          [S(f"TOK_km_{d}", vw=dict(method=d, K=K, cluster="kmeans")) for d in sorted({best, "sift", "sift_color"})] +
                          [S(f"TOK_kmpp_{best}", vw=b(cluster="kmeanspp"))] +
                          [S(f"TOK_{c}_{best}", vw=b(cluster=c)) for c in ["pso", "gwo", "aco"]] +
                          [S("TOK_vqvae", vw=dict(method="vqvae", K=K)), S("TOK_dvae", vw=dict(method="dvae", K=K)),
                           S("TOK_vqvit_e2e", vw=dict(method="vqvit", K=K)), S("TOK_vqvit_e2e_res", vw=dict(method="vqvit", K=K, residual=True))],
        # metaheuristic hyper-parameters: population size x iterations
        "S11_bio": [S(f"BIO_{a}_p{p}_i{i}", vw=b(cluster=a, cluster_kw=dict(pop=p, mh_iters=i))) for a in ["pso", "gwo", "aco"] for p, i in [(10, 20), (40, 80)]],
        # 2-D positional encoding
        "S12_pos": [S("PixelViT_learned", vw=dict(method="pixelvit")), S("PixelViT_sincos", vw=dict(method="pixelvit"), pos="sincos2d"),
                    S(f"VW_{best}_sincos", vw=b(), pos="sincos2d")],
        # shared visual / text vocabulary (cross-modal alignment demonstrator)
        "S13_shared": [S(f"SHARED_{best}", vw=b(shared=True)), S(f"SHARED_{best}_cinit", vw=b(shared=True), init="centroid")],
        # local transformer (fairness check + needed for attention rollout)
        "S14_own": [S("PixelViT_own", vw=dict(method="pixelvit"), transformer="own"), S(f"VW_{best}_own", vw=b(), transformer="own")],
    }


def ckpt(name):
    """checkpoint path template (the {seed} placeholder is filled by Runner.run)."""
    return f"{RT.out}/ckpt/{name}_s" + "{seed}.pt"


def ssl_plan(best="hybrid", K=256, fracs=(0.02, 0.05, 0.1, 0.25, 1.0), pre_epochs=100, mask_ratio=0.5):
    """Phase 2.  plan['pretrain'] -> kwargs for pretrain.pretrain(runner, ...);  plan['finetune'] / plan['probe'] -> Runner.run_stage specs."""
    vw = dict(method=best, K=K); mv, mae = f"MVWM_{best}", "MAE_pixel"
    ft = dict(lr=2e-4, epochs=40, patience=10, warmup=3)
    plan = dict(
        pretrain=[dict(name=mv, kind="mvwm", vw=vw, epochs=pre_epochs, mask_ratio=mask_ratio),
                  dict(name=mae, kind="mae", epochs=pre_epochs, mask_ratio=mask_ratio)],
        finetune=[S(f"FT_scratch_PixelViT_frac{f}", vw=dict(method="pixelvit"), train_frac=f) for f in fracs] +
                 [S(f"FT_{mae}_frac{f}", vw=dict(method="pixelvit"), train_frac=f, init_from=ckpt(mae), **ft) for f in fracs] +
                 [S(f"FT_{mv}_frac{f}", vw=vw, train_frac=f, init_from=ckpt(mv), **ft) for f in fracs],
        probe=[S(f"LP_{n}_frac{f}", vw=v, train_frac=f, init_from=ckpt(n), probe="linear", lr=1e-3, epochs=30, patience=8)
               for n, v in [(mv, vw), (mae, dict(method="pixelvit"))] for f in (0.1, 1.0)],
    )
    return plan
