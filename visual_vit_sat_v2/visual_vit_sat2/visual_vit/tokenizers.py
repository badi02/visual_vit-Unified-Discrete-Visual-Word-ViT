"""Unified visual-word tokenizer interface for RGB satellite patches.

Contract (what the Transformer backbone sees; every tokenizer is swappable without touching the backbone):
    tok.K            vocabulary size V
    tok.centroids    (K, d) geometry of the vocabulary (used for centroid-initialised embeddings)
    tok.topk         1 = hard word ids, >1 = soft assignment over the top-k words
    tok.fit(X)       X uint8 (N,3,S,S) training images (labels never used)
    tok(x)       ->  (ids (B,P,k) long, weights (B,P,k) float, rows sum to 1);  x = normalised images (B,3,S,S)
    tok.info         dict of floats: codebook quality (sse, db, perplexity, util) and fit_time

Families (selected by vw['method'] / vw['cluster'] in get_tokenizer):
    classical      method in {pixel, hog, stats, hybrid, sift, sift_color, color} + cluster='kmeans'|'kmeanspp'
    bio-inspired   same descriptors + cluster in {pso, gwo, aco}  (metaheuristic-optimised codebook, K-means refined)
    neural         method='vqvae' (VQ-VAE, STE, EMA codebook) | 'dvae' (Gumbel-softmax dVAE)
    end-to-end     method='vqvit' is a MODEL (models.VQViT): the vocabulary is learned jointly with the classifier.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import RT
from .augment import znorm, gpu_augment
from .codebooks import build_codebook, quality, usage_stats


# ----------------------------------------------------------------------------- patch helpers
def patchify(x, p, s):
    """(B,Ch,S,S) -> (B,P,Ch*p*p)  (stride s; s == p gives non-overlapping patches; channel-major layout)."""
    return F.unfold(x, p, stride=s).transpose(1, 2)


def n_patches(S, p, s):
    return ((S - p) // s + 1) ** 2


def gray(x):
    return x.mean(1, keepdim=True)


# ----------------------------------------------------------------------------- descriptors (all GPU, batched)
def _hog_maps(x, nb=9, signed=False):
    """soft-binned gradient-orientation maps (B,nb,S,S) of a 1-channel image + gradient magnitude."""
    k = torch.tensor([[-1., 0., 1.]], device=x.device, dtype=x.dtype).view(1, 1, 1, 3)
    gx = F.conv2d(F.pad(x, (1, 1, 0, 0), mode="replicate"), k)
    gy = F.conv2d(F.pad(x, (0, 0, 1, 1), mode="replicate"), k.transpose(2, 3))
    mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
    period = 2 * math.pi if signed else math.pi
    ori = torch.atan2(gy, gx) % period
    pos = ori / period * nb; lo = pos.floor(); fr = pos - lo
    lo = lo.long() % nb; hi = (lo + 1) % nb
    m = torch.zeros(x.size(0), nb, *x.shape[2:], device=x.device, dtype=x.dtype)
    m.scatter_add_(1, lo, mag * (1 - fr)); m.scatter_add_(1, hi, mag * fr)
    return m, mag


def desc_pixel(x, p, s):
    return patchify(x, p, s)


def desc_hog(x, p, s, nb=9):
    """9-bin orientation histograms of the luminance on 2x2 sub-cells (36-d, L2-normalised) + log-energy (1-d)."""
    m, _ = _hog_maps(gray(x), nb)
    u = F.unfold(m, p, stride=s); B, _, P = u.shape
    d = u.view(B, nb, 2, p // 2, 2, p // 2, P).mean((3, 5)).permute(0, 4, 1, 2, 3).reshape(B, P, nb * 4)
    n = d.norm(dim=-1, keepdim=True)
    return torch.cat([d / (n + 1e-3), torch.log1p(n)], -1)


def desc_sift(x, p, s, nb=8, rootsift=True):
    """Dense (upright) SIFT on the luminance: signed gradient orientations in nb=8 bins, Gaussian-weighted window,
    4x4 spatial cells -> 128-d. rootsift: L1-normalise then sqrt (Arandjelovic & Zisserman); else L2/clip 0.2/L2. Needs p % 4 == 0."""
    assert p % 4 == 0, "dense SIFT needs patch % 4 == 0"
    m, _ = _hog_maps(gray(x), nb, signed=True)
    u = F.unfold(m, p, stride=s); B, _, P = u.shape
    u = u.view(B, nb, p, p, P)
    ax = torch.arange(p, device=x.device, dtype=x.dtype) - (p - 1) / 2
    w1 = torch.exp(-ax ** 2 / (2 * (p / 2) ** 2)); w2 = w1[:, None] * w1[None, :]
    u = u * w2.view(1, 1, p, p, 1)
    q = p // 4
    d = u.reshape(B, nb, 4, q, 4, q, P).sum((3, 5)).permute(0, 4, 2, 3, 1).reshape(B, P, 16 * nb)
    if rootsift:
        return (d / (d.sum(-1, keepdim=True) + 1e-6)).sqrt()
    d = d / (d.norm(dim=-1, keepdim=True) + 1e-6); d = d.clamp(max=0.2)
    return d / (d.norm(dim=-1, keepdim=True) + 1e-6)


def desc_colorhist(x, p, s):
    """per-channel patch mean/std + 4-bin per-channel histogram (18-d for RGB): the colour information SIFT discards."""
    ch = patchify(x, p, s); B, P, _ = ch.shape; ch = ch.reshape(B, P, x.size(1), p * p)
    e = [-0.7, 0.0, 0.7]
    bins = ([(ch < e[0]).float().mean(-1)] + [((ch >= e[i - 1]) & (ch < e[i])).float().mean(-1) for i in (1, 2)]
            + [(ch >= e[-1]).float().mean(-1)])
    return torch.cat([ch.mean(-1), ch.std(-1)] + bins, -1)


def desc_stats(x, p, s):
    """luminance mean/std + 8-bin luminance histogram + mean gradient magnitude (11-d) + per-channel mean/std (6-d)."""
    g = gray(x); pt = patchify(g, p, s); _, mag = _hog_maps(g)
    gm = patchify(mag, p, s).mean(-1, keepdim=True)
    e = [-0.6, -0.2, 0.2, 0.6, 1.0, 1.5, 2.0]
    bins = ([(pt < e[0]).float().mean(-1, keepdim=True)]
            + [((pt >= e[i - 1]) & (pt < e[i])).float().mean(-1, keepdim=True) for i in range(1, 7)]
            + [(pt >= e[-1]).float().mean(-1, keepdim=True)])
    ch = patchify(x, p, s); B, P, _ = ch.shape; ch = ch.reshape(B, P, x.size(1), p * p)
    return torch.cat([pt.mean(-1, keepdim=True), pt.std(-1, keepdim=True), gm] + bins + [ch.mean(-1), ch.std(-1)], -1)


DESCRIPTORS = {"pixel": [desc_pixel], "hog": [desc_hog], "stats": [desc_stats], "color": [desc_colorhist],
               "hybrid": [desc_pixel, desc_hog, desc_stats],
               "sift": [desc_sift], "sift_color": [desc_sift, desc_colorhist]}


# ----------------------------------------------------------------------------- base class
class BaseTokenizer:
    K = 0; topk = 1; method = ""; centroids = None

    def __init__(self):
        self.info = {}

    def to(self, dev):
        """move every tensor / module attribute (after torch.load(map_location='cpu'))."""
        for k, v in list(vars(self).items()):
            if torch.is_tensor(v): setattr(self, k, v.to(dev))
            elif isinstance(v, nn.Module): v.to(dev)
        return self

    def fit(self, X, seed=0, **kw):
        raise NotImplementedError

    def __call__(self, x):
        raise NotImplementedError

    @torch.no_grad()
    def _usage(self, X, n=400):
        xb = znorm(X[:n].to(RT.device).float().div(255)); ids = self(xb)[0][..., 0]
        return usage_stats(ids, self.K)


# ----------------------------------------------------------------------------- descriptor + clustering visual words
class VWTokenizer(BaseTokenizer):
    def __init__(self, method, patch, stride, K, pca_dim=64, topk=1, tau_scale=0.5, cluster="kmeans", cluster_kw=None):
        super().__init__()
        assert method in DESCRIPTORS, f"method must be one of {list(DESCRIPTORS)}"
        self.method, self.p, self.s, self.K = method, patch, stride, K
        self.pca_dim, self.topk, self.tau_scale = pca_dim, topk, tau_scale
        self.cluster, self.cluster_kw = cluster, dict(cluster_kw or {})

    def raw_desc(self, x):
        return torch.cat([f(x, self.p, self.s) for f in DESCRIPTORS[self.method]], -1)

    def _proj(self, d):
        return ((d - self.mu) / self.sd * self.wv - self.pm) @ self.W

    @torch.no_grad()
    def fit(self, X, n_img=3000, iters=25, seed=0, **kw):
        dev = RT.device
        idx = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))[:n_img]
        ds = []
        for i in range(0, len(idx), 64):
            xb = znorm(X[idx[i:i + 64]].to(dev).float().div(255))
            if i == 0:
                self.dims = [f(xb[:2], self.p, self.s).shape[-1] for f in DESCRIPTORS[self.method]]
            d = self.raw_desc(xb).reshape(-1, sum(self.dims))
            ds.append(d[torch.rand(len(d), device=dev) < 0.5])
        Dm = torch.cat(ds)
        self.mu, self.sd = Dm.mean(0), Dm.std(0) + 1e-6
        if len(self.dims) > 1:   # multi-block descriptor: each block contributes equal total variance
            self.wv = torch.cat([torch.full((d,), 1 / math.sqrt(d), device=dev) for d in self.dims])
        else:
            self.wv = torch.ones(Dm.shape[1], device=dev)
        Z = (Dm - self.mu) / self.sd * self.wv
        self.pm = Z.mean(0); Zc = Z - self.pm
        if Z.shape[1] > self.pca_dim:
            _, evec = torch.linalg.eigh(Zc.T @ Zc / (len(Zc) - 1))
            self.W = evec[:, -self.pca_dim:].flip(1)
        else:
            self.W = torch.eye(Z.shape[1], device=dev)
        P = Zc @ self.W
        self.C, info = build_codebook(P, self.K, self.cluster, seed, iters, **self.cluster_kw)
        self.centroids = self.C
        nn_d = torch.cat([torch.cdist(P[i:i + 32768], self.C).min(1).values for i in range(0, len(P), 32768)])
        self.tau = float(nn_d.mean()) * self.tau_scale
        info.update(quality(P, self.C, seed=seed)); info.update({f"use_{k}": v for k, v in self._usage(X).items()})
        self.info = info
        return self

    @torch.no_grad()
    def __call__(self, x, chunk=65536):
        d = self.raw_desc(x); B, P, Dm = d.shape
        z = self._proj(d.reshape(-1, Dm)); I, W = [], []
        for i in range(0, len(z), chunk):
            dist = torch.cdist(z[i:i + chunk], self.C)
            if self.topk == 1:
                I.append(dist.argmin(1, keepdim=True)); W.append(torch.ones(len(dist), 1, device=z.device))
            else:
                dv, iv = dist.topk(self.topk, largest=False)
                I.append(iv); W.append(F.softmax(-dv / self.tau, 1))
        return torch.cat(I).view(B, P, -1), torch.cat(W).view(B, P, -1)


# ----------------------------------------------------------------------------- neural tokenizers
class VQ(nn.Module):
    """Vector quantiser with EMA codebook updates, straight-through estimator and dead-code restart (anti-collapse)."""
    def __init__(self, K, d, decay=0.99, beta=0.25):
        super().__init__()
        self.K, self.d, self.decay, self.beta = K, d, decay, beta
        self.register_buffer("embed", torch.randn(K, d)); self.register_buffer("cs", torch.ones(K))
        self.register_buffer("ea", self.embed.clone()); self.register_buffer("inited", torch.tensor(0))

    def forward(self, z):
        B, d, h, w = z.shape
        zf = z.permute(0, 2, 3, 1).reshape(-1, d)
        if self.training and int(self.inited) == 0:
            self.embed.copy_(zf[torch.randint(len(zf), (self.K,), device=z.device)].detach())
            self.ea.copy_(self.embed); self.inited.fill_(1)
        dist = zf.pow(2).sum(1, keepdim=True) - 2 * zf @ self.embed.t() + self.embed.pow(2).sum(1)[None]
        idx = dist.argmin(1); zq = self.embed[idx]
        if self.training:
            with torch.no_grad():
                oh = F.one_hot(idx, self.K).float()
                self.cs.mul_(self.decay).add_(oh.sum(0), alpha=1 - self.decay)
                self.ea.mul_(self.decay).add_(oh.t() @ zf.detach(), alpha=1 - self.decay)
                n = self.cs.sum(); cs = (self.cs + 1e-5) / (n + self.K * 1e-5) * n
                self.embed.copy_(self.ea / cs[:, None])
                dead = self.cs < 0.05
                if dead.any():
                    r = zf[torch.randint(len(zf), (int(dead.sum()),), device=z.device)].detach()
                    self.embed[dead] = r; self.ea[dead] = r; self.cs[dead] = 1.0
        loss = self.beta * F.mse_loss(zf, zq.detach())
        zq = zf + (zq - zf).detach()                                     # straight-through estimator
        return zq.view(B, h, w, d).permute(0, 3, 1, 2), idx.view(B, h * w), loss


def _conv_stack(in_ch, patch):
    n = int(math.log2(patch)); ch = [in_ch] + [min(32 * 2 ** i, 128) for i in range(n)]
    enc = []
    for i in range(n): enc += [nn.Conv2d(ch[i], ch[i + 1], 4, 2, 1), nn.GELU()]
    return enc, ch, n


def _deconv_stack(ch, n, first_in):
    dec = [nn.Conv2d(first_in, ch[-1], 3, 1, 1), nn.GELU()]
    for i in reversed(range(n)): dec += [nn.ConvTranspose2d(ch[i + 1], ch[i], 4, 2, 1)] + ([nn.GELU()] if i > 0 else [])
    return dec


class VQVAE(nn.Module):
    def __init__(self, K, patch, d=64, in_ch=3):
        super().__init__()
        enc, ch, n = _conv_stack(in_ch, patch)
        self.enc = nn.Sequential(*enc, nn.Conv2d(ch[-1], d, 3, 1, 1)); self.dec = nn.Sequential(*_deconv_stack(ch, n, d)); self.vq = VQ(K, d)

    def forward(self, x):
        zq, idx, l = self.vq(self.enc(x)); return self.dec(zq), l, idx


class DVAE(nn.Module):
    """Discrete VAE with Gumbel-softmax relaxation (BEiT-style tokenizer): encoder -> K logits per patch; the decoder's first
    1x1 conv IS the codebook (K -> d)."""
    def __init__(self, K, patch, d=64, in_ch=3):
        super().__init__()
        enc, ch, n = _conv_stack(in_ch, patch); self.K = K
        self.enc = nn.Sequential(*enc, nn.Conv2d(ch[-1], K, 1)); self.book = nn.Conv2d(K, d, 1, bias=False)
        self.dec = nn.Sequential(*_deconv_stack(ch, n, d))

    def forward(self, x, tau=1.0):
        lg = self.enc(x)
        soft = F.gumbel_softmax(lg, tau=tau, hard=False, dim=1)
        q = F.softmax(lg, 1); kl = (q * (torch.log(q + 1e-9) + math.log(self.K))).sum(1).mean()      # KL(q || uniform)
        return self.dec(self.book(soft)), kl, lg.argmax(1).flatten(1)


class _NeuralTokenizer(BaseTokenizer):
    def __init__(self, K, patch, stride, d=64, epochs=12):
        super().__init__()
        assert stride == patch, "neural tokenizers need non-overlapping patches (stride == patch)"
        self.K, self.p, self.d, self.epochs, self.topk = K, patch, d, epochs, 1

    def _train(self, net, X, seed, aug, step):
        dev = RT.device; Xg = X.to(dev); N = len(Xg); bs = min(128, N)
        opt = torch.optim.Adam(net.parameters(), 2e-3); E = 2 if RT.quick else self.epochs
        for ep in range(E):
            net.train(); perm = torch.randperm(N, device=dev)
            for i in range(0, N - bs + 1, bs):
                x = znorm(gpu_augment(Xg[perm[i:i + bs]].float().div(255), aug))
                loss = step(net, x, ep / max(1, E - 1))
                opt.zero_grad(); loss.backward(); opt.step()
        return net.eval()

    @torch.no_grad()
    def __call__(self, x):
        idx = self._ids(x)
        return idx.unsqueeze(-1), torch.ones(*idx.shape, 1, device=x.device)


class VQTokenizer(_NeuralTokenizer):
    method = "vqvae"

    def fit(self, X, seed=0, aug="overhead", **kw):
        torch.manual_seed(seed); net = VQVAE(self.K, self.p, self.d, X.shape[1]).to(RT.device)
        def step(n, x, frac):
            rec, vql, _ = n(x); return F.mse_loss(rec, x) + vql
        self.net = self._train(net, X, seed, aug, step); self.centroids = self.net.vq.embed.clone()
        self.info = {f"use_{k}": v for k, v in self._usage(X).items()}
        return self

    def _ids(self, x):
        return self.net.vq(self.net.enc(x))[1]


class DVAETokenizer(_NeuralTokenizer):
    method = "dvae"

    def fit(self, X, seed=0, aug="overhead", **kw):
        torch.manual_seed(seed); net = DVAE(self.K, self.p, self.d, X.shape[1]).to(RT.device)
        def step(n, x, frac):
            rec, kl, _ = n(x, tau=max(0.1, 1.0 - 0.9 * frac))            # temperature annealing 1.0 -> 0.1
            return F.mse_loss(rec, x) + 0.01 * kl
        self.net = self._train(net, X, seed, aug, step)
        self.centroids = self.net.book.weight.detach().squeeze(-1).squeeze(-1).t().clone()      # (K,d)
        self.info = {f"use_{k}": v for k, v in self._usage(X).items()}
        return self

    def _ids(self, x):
        return self.net.enc(x).argmax(1).flatten(1)


# ----------------------------------------------------------------------------- factory with cache
_TOK = {}
NEURAL = {"vqvae": VQTokenizer, "dvae": DVAETokenizer}


def make_tokenizer(vw, cfg):
    m = vw["method"]
    if m in NEURAL:
        return NEURAL[m](vw["K"], cfg.patch, cfg.stride)
    return VWTokenizer(m, cfg.patch, cfg.stride, vw["K"], vw.get("pca", 64), 1, vw.get("tau", 0.5),
                       vw.get("cluster", "kmeans"), vw.get("cluster_kw"))


def get_tokenizer(vw, cfg, Xtr, seed):
    """vw = dict(method, K, [topk, pca, tau, cluster, cluster_kw]). Fitted on the TRAINING split of the run only; cached."""
    key = (vw["method"], cfg.patch, cfg.stride, vw["K"], vw.get("pca", 64), vw.get("tau", 0.5), vw.get("cluster", "kmeans"),
           tuple(sorted((vw.get("cluster_kw") or {}).items())), seed, len(Xtr), cfg.prep, cfg.norm, cfg.train_frac, cfg.imb)
    if key not in _TOK:
        _TOK[key] = make_tokenizer(vw, cfg).fit(Xtr, seed=seed, aug=cfg.aug)
    t = _TOK[key]; t.topk = vw.get("topk", 1)
    return t
