"""Backbones. All Transformer-based models share ONE encoder (`Encoder`) so that only the token source differs:

    vit_pytorch.ViT   baseline, continuous patch projection (library implementation)
    PixelViT          same pipeline as the baseline but built from the shared Encoder (needed for pixel-MAE pre-training)
    VWNet/VisualViT   frozen tokenizer (k-means / SIFT / PSO / GWO / ACO / VQ-VAE / dVAE) -> nn.Embedding(V, D) -> Encoder
    VQViT             END-TO-END vocabulary: patch projection -> VQ layer (straight-through estimator) -> Encoder
    SharedVocabViT    visual words and class-name TEXT tokens live in one embedding table; the label is predicted by
                      cosine similarity with the text-token rows (cross-modal alignment demonstrator)

Depends on the vit_pytorch API confirmed from the repo: ViT(image_size, patch_size, num_classes, dim, depth, heads, mlp_dim,
pool, channels, dim_head, dropout, emb_dropout) and vit_pytorch.vit.Transformer(dim, depth, heads, dim_head, mlp_dim, dropout).
If signatures differ, make_transformer() falls back to the local transformer (check_vit_pytorch() reports which is used).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import C, CHANNELS, RT
from .tokenizers import get_tokenizer, n_patches, patchify
from .tokenizers import VQ

try:
    from vit_pytorch import ViT as _ViT
    from vit_pytorch.vit import Transformer as _Transformer
    HAVE_VIT_PYTORCH = True
except Exception:  # pragma: no cover
    _ViT = _Transformer = None
    HAVE_VIT_PYTORCH = False


# ----------------------------------------------------------------------------- transformer
class _Block(nn.Module):
    def __init__(self, dim, heads, dim_head, mlp_dim, dropout):
        super().__init__()
        inner = heads * dim_head
        self.h, self.dh, self.p = heads, dim_head, dropout
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, inner * 3, bias=False); self.out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))
        self.ff = nn.Sequential(nn.Linear(dim, mlp_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(mlp_dim, dim), nn.Dropout(dropout))

    def forward(self, x, return_attn=False):
        B, N, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        if return_attn:
            attn = ((q @ k.transpose(-2, -1)) * self.dh ** -0.5).softmax(-1); a = attn @ v
        else:
            attn = None; a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.p if self.training else 0.0)
        x = x + self.out(a.transpose(1, 2).reshape(B, N, -1))
        x = x + self.ff(self.n2(x))
        return (x, attn) if return_attn else x


class _FallbackTransformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([_Block(dim, heads, dim_head, mlp_dim, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, return_attn=False):
        attns = []
        for b in self.layers:
            if return_attn:
                x, a = b(x, True); attns.append(a)
            else:
                x = b(x)
        x = self.norm(x)
        return (x, attns) if return_attn else x


def make_transformer(cfg):
    kw = dict(dim=cfg.dim, depth=cfg.depth, heads=cfg.heads, dim_head=cfg.dim // cfg.heads, mlp_dim=cfg.mlp, dropout=cfg.drop)
    if cfg.transformer == "vitp" and _Transformer is not None:
        try:
            return _Transformer(**kw)
        except TypeError:
            print("[visual_vit] vit_pytorch.vit.Transformer signature differs -> using local fallback transformer")
    return _FallbackTransformer(**kw)


def check_vit_pytorch():
    """Print which vit_pytorch pieces are importable and their signatures."""
    import inspect
    print("vit_pytorch importable:", HAVE_VIT_PYTORCH)
    if HAVE_VIT_PYTORCH:
        print("ViT        :", inspect.signature(_ViT.__init__))
        print("Transformer:", inspect.signature(_Transformer.__init__))


def sincos2d(h, w, dim):
    """fixed 2-D sine-cosine positional embedding (h*w, dim); dim % 4 == 0."""
    assert dim % 4 == 0
    gy, gx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    om = 1.0 / (10000 ** (torch.arange(dim // 4, dtype=torch.float32) / (dim // 4)))
    x = gx.flatten()[:, None] * om[None]; y = gy.flatten()[:, None] * om[None]
    return torch.cat([x.sin(), x.cos(), y.sin(), y.cos()], 1)


class Encoder(nn.Module):
    """[CLS] + tokens + positional embedding -> Transformer -> LayerNorm. Input (B,P,dim) -> output (B,1+P,dim)."""
    def __init__(self, P, cfg):
        super().__init__()
        dim = cfg.dim
        self.cls = nn.Parameter(torch.randn(1, 1, dim))
        if cfg.pos == "sincos2d":
            g = int(round(math.sqrt(P))); assert g * g == P
            self.register_buffer("pos", torch.cat([torch.zeros(1, dim), sincos2d(g, g, dim)], 0)[None])
        else:
            self.pos = nn.Parameter(torch.randn(1, P + 1, dim))
        self.drop = nn.Dropout(cfg.drop); self.tr = make_transformer(cfg); self.norm = nn.LayerNorm(dim)

    def forward(self, e, cls=None, return_attn=False):
        c = self.cls if cls is None else cls
        z = torch.cat([c.expand(len(e), -1, -1), e], 1) + self.pos
        z = self.drop(z)
        if return_attn:
            z, attns = self.tr(z, return_attn=True)
            return self.norm(z), attns
        return self.norm(self.tr(z))


def centroid_init(centroids, dim):
    """Embedding rows from codebook geometry: L2-normalise the centroids, then map R^d -> R^dim with an ORTHONORMAL
    (isometric) projection so pairwise angles/distances between visual words are preserved; unit global scale."""
    Cn = centroids.detach().cpu().float(); Cn = Cn / (Cn.norm(dim=1, keepdim=True) + 1e-8); d = Cn.shape[1]
    if d <= dim:
        Q, _ = torch.linalg.qr(torch.randn(dim, d)); E = Cn @ Q.T
    else:
        E = Cn @ (torch.randn(d, dim) / math.sqrt(dim))
    return E / (E.std() + 1e-8)


# ----------------------------------------------------------------------------- visual-word ViT
class VisualViT(nn.Module):
    """token_i = LayerNorm( sum_j w_ij * E[id_ij] )          (hard word: k=1,w=1 ; soft: top-k softmax weights)
    fuse='add'     : + continuous pixel-patch residual branch (mitigates quantisation information loss)
    init='centroid': E initialised from the L2-normalised codebook centroids (geometry-preserving projection)
    word_drop      : replace a random fraction of tokens by a learned [MASK] embedding during training
    mlm=True       : adds a masked-visual-word-modelling head (V-way classifier per patch)."""
    def __init__(self, K, P, cfg, centroids=None, fuse="words", init="random", word_drop=0.0, mlm=False):
        super().__init__()
        dim = cfg.dim
        self.fuse, self.word_drop, self.p, self.st = fuse, word_drop, cfg.patch, cfg.stride
        self.emb = nn.Embedding(K, dim)
        if init == "centroid" and centroids is not None:
            self.emb.weight.data.copy_(centroid_init(centroids, dim))
        self.ln_e = nn.LayerNorm(dim)
        if fuse == "add":
            pd = CHANNELS * cfg.patch ** 2
            self.pix = nn.Sequential(nn.LayerNorm(pd), nn.Linear(pd, dim), nn.LayerNorm(dim))
        self.mask_tok = nn.Parameter(torch.zeros(1, 1, dim))
        self.enc = Encoder(P, cfg)
        self.head = nn.Linear(dim, C)
        self.mlm_head = nn.Linear(dim, K) if mlm else None

    def embed(self, idx, w, x=None, mask=None):
        e = self.ln_e((self.emb(idx) * w.unsqueeze(-1)).sum(2))
        if mask is None and self.training and self.word_drop > 0:
            mask = torch.rand(e.shape[0], e.shape[1], device=e.device) < self.word_drop
        if mask is not None:
            e = torch.where(mask.unsqueeze(-1), self.mask_tok.expand_as(e), e)
        if self.fuse == "add":
            e = e + self.pix(patchify(x, self.p, self.st))
        return e

    def forward(self, idx, w, x=None, mask=None, mlm=False):
        z = self.enc(self.embed(idx, w, x, mask))
        return self.mlm_head(z[:, 1:]) if mlm else self.head(z[:, 0])


class VWNet(nn.Module):
    """image (B,3,S,S, normalised) -> logits. The tokenizer is frozen, lives outside state_dict and runs in fp32."""
    def __init__(self, tok, cfg, mlm=False):
        super().__init__()
        self._tok = [tok]
        self.core = VisualViT(tok.K, n_patches(cfg.img, cfg.patch, cfg.stride), cfg, tok.centroids,
                              cfg.fuse, cfg.init, cfg.word_drop, mlm)

    @property
    def tokenizer(self):
        return self._tok[0]

    def tokenize(self, x):
        with torch.no_grad(), torch.autocast(RT.dev_type, enabled=False):
            return self._tok[0](x.float())

    def forward(self, x):
        idx, w = self.tokenize(x)
        return self.core(idx, w, x if self.core.fuse == "add" else None)

    def mlm(self, x, ratio=0.5):
        """Masked Visual Word Modelling: mask `ratio` of the tokens, predict their original word ids (cross-entropy targets)."""
        assert self.core.fuse == "words", "the pixel residual branch would leak the masked content"
        idx, w = self.tokenize(x)
        B, P = idx.shape[:2]
        mask = torch.rand(B, P, device=idx.device) < ratio
        mask[:, 0] |= ~mask.any(1)                                       # at least one masked token per image
        logits = self.core(idx, w, None, mask=mask, mlm=True)            # (B,P,K)
        return logits[mask], idx[..., 0][mask]


# ----------------------------------------------------------------------------- pixel ViT (shared encoder) with masked-pixel SSL
class PixelViT(nn.Module):
    """Continuous pixel-patch tokens (same as the baseline) on the shared Encoder; optional masked-patch regression (SimMIM/MAE-style)."""
    def __init__(self, P, cfg, rec=False):
        super().__init__()
        dim, pd = cfg.dim, CHANNELS * cfg.patch ** 2; self.p, self.st = cfg.patch, cfg.stride
        self.pix = nn.Sequential(nn.LayerNorm(pd), nn.Linear(pd, dim), nn.LayerNorm(dim))
        self.mask_tok = nn.Parameter(torch.zeros(1, 1, dim))
        self.enc = Encoder(P, cfg); self.head = nn.Linear(dim, C)
        self.rec_head = nn.Linear(dim, pd) if rec else None

    def forward(self, x):
        return self.head(self.enc(self.pix(patchify(x, self.p, self.st)))[:, 0])

    def mae(self, x, ratio=0.5):
        pt = patchify(x, self.p, self.st); e = self.pix(pt)
        B, P = e.shape[:2]
        mask = torch.rand(B, P, device=e.device) < ratio; mask[:, 0] |= ~mask.any(1)
        e = torch.where(mask.unsqueeze(-1), self.mask_tok.expand_as(e), e)
        pred = self.rec_head(self.enc(e)[:, 1:])
        tgt = (pt - pt.mean(-1, keepdim=True)) / (pt.std(-1, keepdim=True) + 1e-6)     # per-patch normalised pixels
        return pred[mask], tgt[mask]


# ----------------------------------------------------------------------------- end-to-end vocabulary
class VQViT(nn.Module):
    """Vocabulary learned jointly with the classifier: patch projection -> VQ (EMA codebook + STE + dead-code restart) -> Encoder.
    residual=True adds a gated continuous branch (initialised closed) as the 'lightweight continuous residual'."""
    def __init__(self, K, P, cfg, residual=False):
        super().__init__()
        dim, pd = cfg.dim, CHANNELS * cfg.patch ** 2; self.p, self.st, self.g, self.dim = cfg.patch, cfg.stride, int(round(math.sqrt(P))), dim
        self.pix = nn.Sequential(nn.LayerNorm(pd), nn.Linear(pd, dim), nn.LayerNorm(dim))
        self.vq = VQ(K, dim); self.K = K
        self.res = nn.Sequential(nn.LayerNorm(pd), nn.Linear(pd, dim)) if residual else None
        self.gate = nn.Parameter(torch.zeros(1)) if residual else None
        self.enc = Encoder(P, cfg); self.head = nn.Linear(dim, C)
        self.aux_loss = None; self.last_perplexity = float("nan")

    def forward(self, x):
        pt = patchify(x, self.p, self.st); e = self.pix(pt); B, P, D = e.shape
        with torch.autocast(RT.dev_type, enabled=False):
            zq, idx, l = self.vq(e.float().transpose(1, 2).reshape(B, D, self.g, self.g))
        e = zq.reshape(B, D, P).transpose(1, 2)
        if self.res is not None:
            e = e + self.gate * self.res(pt)
        self.aux_loss = l
        if self.training:
            with torch.no_grad():
                pr = torch.bincount(idx.flatten(), minlength=self.K).float(); pr = pr / pr.sum()
                self.last_perplexity = float(torch.exp(-(pr[pr > 0] * pr[pr > 0].log()).sum()))
        return self.head(self.enc(e)[:, 0])


# ----------------------------------------------------------------------------- shared visual/text vocabulary
class SharedVocabViT(nn.Module):
    """One embedding table  [ K visual words | C class-name text tokens | [CLS] | [MASK] ].  The image is a sequence of visual-word
    rows, [CLS] is a vocabulary token, and the label is predicted by cosine similarity between the [CLS] output and the TEXT-token
    rows (tied output embedding) -> image and text live in one space; see interpret.alignment_matrix()."""
    def __init__(self, tok, cfg):
        super().__init__()
        self._tok = [tok]; self.K = tok.K; dim = cfg.dim
        self.emb = nn.Embedding(self.K + C + 2, dim); self.cls_id = self.K + C
        if cfg.init == "centroid" and tok.centroids is not None:
            self.emb.weight.data[:self.K] = centroid_init(tok.centroids, dim)
        self.ln_e = nn.LayerNorm(dim); self.enc = Encoder(n_patches(cfg.img, cfg.patch, cfg.stride), cfg)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    @property
    def tokenizer(self):
        return self._tok[0]

    def text_embeddings(self):
        return self.ln_e(self.emb.weight[self.K:self.K + C])

    def forward(self, x):
        with torch.no_grad(), torch.autocast(RT.dev_type, enabled=False):
            idx, w = self._tok[0](x.float())
        e = self.ln_e((self.emb(idx) * w.unsqueeze(-1)).sum(2))
        cls = self.ln_e(self.emb.weight[self.cls_id])[None, None]
        h = self.enc(e, cls=cls)[:, 0]
        return F.normalize(h, dim=-1) @ F.normalize(self.text_embeddings(), dim=-1).t() * self.logit_scale.exp()


# ----------------------------------------------------------------------------- factory / checkpoints
def build_model(cfg, vw, Xtr, seed, tok=None):
    """vw=None -> baseline vit_pytorch.ViT.  vw=dict(method=...):
         pixelvit | vqvit (end-to-end, K) | any tokenizer method (+ cluster/cluster_kw) ; shared=True -> SharedVocabViT."""
    P = n_patches(cfg.img, cfg.patch, cfg.stride)
    if vw is None:
        assert HAVE_VIT_PYTORCH, "pip install vit-pytorch (or add the cloned repo to sys.path)"
        return _ViT(image_size=cfg.img, patch_size=cfg.patch, num_classes=C, dim=cfg.dim, depth=cfg.depth, heads=cfg.heads,
                    mlp_dim=cfg.mlp, pool="cls", channels=CHANNELS, dim_head=cfg.dim // cfg.heads, dropout=cfg.drop, emb_dropout=cfg.drop)
    m = vw["method"]
    if m == "pixelvit": return PixelViT(P, cfg)
    if m == "vqvit": return VQViT(vw["K"], P, cfg, residual=vw.get("residual", False))
    tok = tok or get_tokenizer(vw, cfg, Xtr, seed)
    return SharedVocabViT(tok, cfg) if vw.get("shared") else VWNet(tok, cfg)


def load_pretrained(model, state):
    """copy matching tensors (embeddings + encoder); every *head (head / mlm_head / rec_head) is left freshly initialised."""
    own = model.state_dict()
    ok = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape and not any(p.endswith("head") for p in k.split(".")[:-1])}
    model.load_state_dict(ok, strict=False)
    return len(ok) / max(1, len(own))
