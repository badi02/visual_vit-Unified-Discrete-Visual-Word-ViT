"""Visual-vocabulary construction on descriptor space (N,d): K-means(++) and bio-inspired metaheuristics.

Metaheuristics (PSO, GWO, ACO_R) optimise a whole codebook (K x d matrix) against the quantisation error
(mean squared distance to the nearest centroid, measured on a fixed subsample), then the best codebook is refined with a
few Lloyd iterations ("metaheuristic + K-means" hybrid).

Centroid index correspondence between candidate codebooks is arbitrary, so every candidate is generated around ONE shared
base solution (short K-means++ run): a spread of Gaussian jitters + random "re-seeding" moves (a few centroids replaced by
random data points - the discrete move that lets the search leave a K-means local optimum).  Whether this beats plain
K-means is an empirical question: `quality()` and the logged fit time let you test it instead of assuming it.
"""
import math
import time
import torch


# ----------------------------------------------------------------------------- basic ops
@torch.no_grad()
def assign(X, C, chunk=32768):
    return torch.cat([torch.cdist(X[i:i + chunk], C).argmin(1) for i in range(0, len(X), chunk)])


@torch.no_grad()
def sse(X, C, chunk=32768):
    """mean squared distance to the nearest centroid (the K-means objective, per point)."""
    t = 0.0
    for i in range(0, len(X), chunk):
        t += float(torch.cdist(X[i:i + chunk], C).min(1).values.pow(2).sum())
    return t / len(X)


@torch.no_grad()
def kmeanspp(X, K, seed=0, max_pts=50000):
    g = torch.Generator(device=X.device).manual_seed(seed)
    if len(X) > max_pts:
        X = X[torch.randperm(len(X), generator=g, device=X.device)[:max_pts]]
    i0 = int(torch.randint(len(X), (1,), generator=g, device=X.device))
    Cn = [X[i0]]; d2 = (X - X[i0]).pow(2).sum(1)
    for _ in range(K - 1):
        pr = d2.clamp(min=1e-12); i = int(torch.multinomial(pr / pr.sum(), 1, generator=g))
        Cn.append(X[i]); d2 = torch.minimum(d2, (X - X[i]).pow(2).sum(1))
    return torch.stack(Cn)


@torch.no_grad()
def kmeans(X, K, iters=25, seed=0, init=None, chunk=32768):
    """init: None (random points) | 'kmeanspp' | tensor (K,d)."""
    g = torch.Generator(device=X.device).manual_seed(seed)
    if init is None:
        Cn = X[torch.randperm(len(X), generator=g, device=X.device)[:K]].clone()
    elif isinstance(init, str):
        assert init == "kmeanspp"; Cn = kmeanspp(X, K, seed)
    else:
        Cn = init.clone()
    for _ in range(iters):
        a = assign(X, Cn, chunk)
        cnt = torch.bincount(a, minlength=K).float()
        S_ = torch.zeros_like(Cn).index_add_(0, a, X)
        rnd = X[torch.randint(len(X), (K,), device=X.device, generator=g)]       # re-seed empty clusters
        Cn = torch.where((cnt == 0)[:, None], rnd, S_ / cnt.clamp(min=1)[:, None])
    return Cn


def _spacing(C):
    D = torch.cdist(C, C); D.fill_diagonal_(float("inf"))
    return float(D.min(1).values.mean())


# ----------------------------------------------------------------------------- shared population machinery
@torch.no_grad()
def _init_population(Xs, K, n, seed, base_iters=5, jitter=(0.02, 0.5), reseed=0.02):
    """n candidate codebooks (n,K,d) around a shared short K-means++ solution; candidate 0 is the base itself."""
    g = torch.Generator(device=Xs.device).manual_seed(seed + 17)
    base = kmeans(Xs, K, iters=base_iters, seed=seed, init="kmeanspp"); d = base.shape[1]; s = _spacing(base)
    pop = [base]
    for i in range(1, n):
        sig = jitter[0] + (jitter[1] - jitter[0]) * (i / max(1, n - 1))
        P = base + (sig * s / math.sqrt(d)) * torch.randn(base.shape, device=base.device, generator=g)
        m = torch.rand(K, device=base.device, generator=g) < reseed
        if m.any():
            P[m] = Xs[torch.randint(len(Xs), (int(m.sum()),), device=base.device, generator=g)]
        pop.append(P)
    return torch.stack(pop), s


@torch.no_grad()
def _fitness(Xs, pop):
    return torch.stack([torch.tensor(sse(Xs, p), device=pop.device) for p in pop])


def _subsample(X, M, seed):
    g = torch.Generator(device=X.device).manual_seed(seed + 5)
    return X[torch.randperm(len(X), generator=g, device=X.device)[:M]] if len(X) > M else X


# ----------------------------------------------------------------------------- PSO
@torch.no_grad()
def pso(X, K, seed=0, pop=20, mh_iters=40, M=20000, w=(0.9, 0.4), c1=1.5, c2=1.5):
    Xs = _subsample(X, M, seed); g = torch.Generator(device=X.device).manual_seed(seed + 1)
    Pos, s = _init_population(Xs, K, pop, seed); d = Pos.shape[-1]
    Vel = torch.zeros_like(Pos); vmax = 2.0 * s / math.sqrt(d)
    fit = _fitness(Xs, Pos); pbest, pfit = Pos.clone(), fit.clone()
    gi = int(fit.argmin()); gbest, gfit = Pos[gi].clone(), float(fit[gi]); hist = [gfit]
    for t in range(mh_iters):
        wt = w[0] - (w[0] - w[1]) * t / max(1, mh_iters - 1)
        r1 = torch.rand(Pos.shape, device=X.device, generator=g); r2 = torch.rand(Pos.shape, device=X.device, generator=g)
        Vel = (wt * Vel + c1 * r1 * (pbest - Pos) + c2 * r2 * (gbest[None] - Pos)).clamp(-vmax, vmax)
        Pos = Pos + Vel; fit = _fitness(Xs, Pos)
        better = fit < pfit; pbest[better] = Pos[better]; pfit[better] = fit[better]
        gi = int(pfit.argmin())
        if float(pfit[gi]) < gfit: gbest, gfit = pbest[gi].clone(), float(pfit[gi])
        hist.append(gfit)
    return gbest, hist


# ----------------------------------------------------------------------------- GWO
@torch.no_grad()
def gwo(X, K, seed=0, pop=20, mh_iters=40, M=20000):
    Xs = _subsample(X, M, seed); g = torch.Generator(device=X.device).manual_seed(seed + 2)
    Pos, _ = _init_population(Xs, K, pop, seed); fit = _fitness(Xs, Pos)
    order = fit.argsort(); lead = Pos[order[:3]].clone(); lfit = fit[order[:3]].clone(); hist = [float(lfit[0])]
    for t in range(mh_iters):
        a = 2.0 * (1.0 - t / max(1, mh_iters))
        new = torch.zeros_like(Pos)
        for L in lead:                                                   # alpha, beta, delta
            A = 2 * a * torch.rand(Pos.shape, device=X.device, generator=g) - a
            Cc = 2 * torch.rand(Pos.shape, device=X.device, generator=g)
            new += L[None] - A * (Cc * L[None] - Pos).abs()
        Pos = new / 3.0; fit = _fitness(Xs, Pos)
        allp = torch.cat([lead, Pos]); allf = torch.cat([lfit, fit]); o = allf.argsort()[:3]      # elitist leaders
        lead, lfit = allp[o].clone(), allf[o].clone(); hist.append(float(lfit[0]))
    return lead[0], hist


# ----------------------------------------------------------------------------- ACO_R (continuous ant colony, Socha & Dorigo)
@torch.no_grad()
def aco(X, K, seed=0, pop=20, mh_iters=40, M=20000, q=0.5, xi=0.85):
    Xs = _subsample(X, M, seed); g = torch.Generator(device=X.device).manual_seed(seed + 3)
    A = pop; arch, _ = _init_population(Xs, K, A, seed); fit = _fitness(Xs, arch)
    o = fit.argsort(); arch, fit = arch[o], fit[o]; hist = [float(fit[0])]
    ranks = torch.arange(A, device=X.device, dtype=torch.float32)
    wts = torch.exp(-ranks ** 2 / (2 * (q * A) ** 2)); wts = wts / wts.sum()
    for t in range(mh_iters):
        sigma = xi * (arch[None] - arch[:, None]).abs().sum(1) / max(1, A - 1)          # (A,K,d) per-solution, per-dim spread
        guide = torch.multinomial(wts, A, replacement=True, generator=g)                  # one guiding archive member per ant
        ants = arch[guide] + sigma[guide] * torch.randn(arch.shape, device=X.device, generator=g)
        afit = _fitness(Xs, ants)
        allp = torch.cat([arch, ants]); allf = torch.cat([fit, afit]); o = allf.argsort()[:A]
        arch, fit = allp[o], allf[o]; hist.append(float(fit[0]))
    return arch[0], hist


METAHEURISTICS = {"pso": pso, "gwo": gwo, "aco": aco}
CLUSTERERS = ("kmeans", "kmeanspp") + tuple(METAHEURISTICS)


def build_codebook(P, K, cluster="kmeans", seed=0, iters=25, pop=20, mh_iters=40, refine=10, M=20000):
    """-> (centroids (K,d), info dict).  cluster: kmeans | kmeanspp | pso | gwo | aco."""
    assert cluster in CLUSTERERS, f"cluster must be one of {CLUSTERERS}"
    t0 = time.time(); info = dict(cluster_id=float(CLUSTERERS.index(cluster)))
    if cluster == "kmeans":
        C = kmeans(P, K, iters, seed)
    elif cluster == "kmeanspp":
        C = kmeans(P, K, iters, seed, init="kmeanspp")
    else:
        C, hist = METAHEURISTICS[cluster](P, K, seed=seed, pop=pop, mh_iters=mh_iters, M=M)
        Ps = _subsample(P, M, seed); info.update(sse_mh=hist[-1], sse_mh_start=hist[0], mh_gain=1 - hist[-1] / max(hist[0], 1e-12))
        C = kmeans(P, K, iters=refine, seed=seed, init=C)
    info["fit_time"] = time.time() - t0
    return C, info


# ----------------------------------------------------------------------------- codebook quality
@torch.no_grad()
def quality(P, C, n=30000, seed=0):
    """quantisation error, Davies-Bouldin index (lower = better separated clusters), utilisation, perplexity of word usage."""
    Ps = _subsample(P, n, seed); d = torch.cdist(Ps, C); dist, a = d.min(1)
    K = C.shape[0]; cnt = torch.bincount(a, minlength=K).float(); pr = cnt / cnt.sum()
    perp = float(torch.exp(-(pr[pr > 0] * pr[pr > 0].log()).sum()))
    S = torch.zeros(K, device=C.device).index_add_(0, a, dist) / cnt.clamp(min=1)
    M = torch.cdist(C, C).clamp(min=1e-8); R = (S[:, None] + S[None, :]) / M; R.fill_diagonal_(0)
    valid = cnt > 0; db = float(R[valid][:, valid].max(1).values.mean()) if int(valid.sum()) > 1 else float("nan")
    return dict(sse=float(dist.pow(2).mean()), db=db, util=float(valid.float().mean()), perplexity=perp)


def usage_stats(ids, K):
    """ids: any-shape LongTensor of word ids -> utilisation and perplexity (codebook-collapse diagnostic)."""
    cnt = torch.bincount(ids.flatten().cpu(), minlength=K).float(); pr = cnt / cnt.sum()
    return dict(util=float((cnt > 0).float().mean()), perplexity=float(torch.exp(-(pr[pr > 0] * pr[pr > 0].log()).sum())))
