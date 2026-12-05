"""Training, prediction, metrics (10-class + shared-class external) and the resumable experiment Runner."""
import math
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import asdict
from sklearn import metrics as skm
from sklearn.model_selection import train_test_split, StratifiedKFold

from .config import CFG, CLASSES, C, RT
from .augment import znorm, gpu_augment, CORRUPTIONS
from .imbalance import build_loss, subsample
from .models import build_model, load_pretrained
from . import data as datamod


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ----------------------------------------------------------------------------- inference
@torch.no_grad()
def predict(model, X, bs=64, corrupt=None):
    """X uint8 (N,3,S,S) tensor -> softmax probabilities (N,C) as numpy."""
    model.eval(); out = []
    for i in range(0, len(X), bs):
        x = X[i:i + bs].to(RT.device).float().div(255)
        if corrupt is not None: x = corrupt(x)
        with torch.autocast(RT.dev_type, dtype=torch.float16, enabled=RT.amp):
            lg = model(znorm(x))
        out.append(F.softmax(lg.float(), 1).cpu())
    return torch.cat(out).numpy()


# ----------------------------------------------------------------------------- training
def make_opt_sched(model, lr, wd, steps, warm):
    """AdamW (no decay on norms/biases/embedding tables/pos/cls) + linear warm-up + cosine decay; only trainable params."""
    is_dec = lambda n, p: p.ndim >= 2 and not any(k in n for k in ("pos", "cls")) and not n.endswith("emb.weight")
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    dec = [p for n, p in named if is_dec(n, p)]; nod = [p for n, p in named if not is_dec(n, p)]
    opt = torch.optim.AdamW([{"params": dec, "weight_decay": wd}, {"params": nod, "weight_decay": 0.0}], lr=lr)
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: min(1.0, (t + 1) / max(1, warm)) * max(0.01, 0.5 * (1 + math.cos(math.pi * min(1.0, t / max(1, steps))))))
    return opt, sch


def train_model(model, Xtr, ytr, Xva, yva, cfg):
    dev = RT.device
    model.to(dev); Xg, yg = Xtr.to(dev), ytr.to(dev); N = len(Xg)
    loss_fn, sw = build_loss(cfg.strategy, ytr, cfg.ls); sw = None if sw is None else sw.to(dev)
    spe = max(1, N // cfg.bs)
    opt, sch = make_opt_sched(model, cfg.lr, cfg.wd, spe * cfg.epochs, spe * cfg.warmup)
    scaler = torch.amp.GradScaler("cuda", enabled=RT.amp)
    best, best_sd, bad, ep = -1.0, None, 0, 0
    for ep in range(cfg.epochs):
        model.train()
        idx = torch.multinomial(sw, N, replacement=True) if sw is not None else torch.randperm(N, device=dev)
        for i in range(0, N - cfg.bs + 1, cfg.bs):
            b = idx[i:i + cfg.bs]
            x = znorm(gpu_augment(Xg[b].float().div(255), cfg.aug))
            with torch.autocast(RT.dev_type, dtype=torch.float16, enabled=RT.amp):
                lg = model(x)
            loss = loss_fn(lg.float(), yg[b])
            aux = getattr(model, "aux_loss", None)                       # e.g. VQ commitment loss of VQViT
            if aux is not None: loss = loss + aux
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(opt); scaler.update(); sch.step()
        f1 = skm.f1_score(yva.numpy(), predict(model, Xva).argmax(1), average="macro")
        if f1 > best:
            best, bad = f1, 0; best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience: break
    model.load_state_dict(best_sd)
    return model, best, ep + 1


# ----------------------------------------------------------------------------- metrics
def m_multi(y, p):
    """y: class indices 0..K-1 ; p: (N,K) probabilities summing to 1."""
    pr = p.argmax(1); lab = np.unique(y)
    d = dict(acc=skm.accuracy_score(y, pr), bacc=skm.balanced_accuracy_score(y, pr),
             f1=skm.f1_score(y, pr, average="macro", labels=lab), mcc=skm.matthews_corrcoef(y, pr))
    try:
        d["auc"] = skm.roc_auc_score(y, p, multi_class="ovr", average="macro", labels=list(range(p.shape[1]))) if len(lab) == p.shape[1] else np.nan
    except Exception:
        d["auc"] = np.nan
    return d


def m_shared(y, p):
    """External set covering only some EuroSAT classes: restrict + renormalise the model's probabilities to the shared
    classes (closed-set evaluation) and also report the open-set accuracy over all 10 classes."""
    shared = np.unique(y); remap = {int(g): i for i, g in enumerate(shared)}
    ps = p[:, shared]; ps = ps / (ps.sum(1, keepdims=True) + 1e-12)
    yr = np.array([remap[int(v)] for v in y])
    d = m_multi(yr, ps); d["open_acc"] = skm.accuracy_score(y, p.argmax(1)); d["n"] = len(y); d["n_classes"] = len(shared)
    return d


def _add(row, prefix, d):
    row.update({f"{prefix}_{k}": float(v) for k, v in d.items()})


def evaluate_all(model, D, cfg, Xte, yte, row, ext=True):
    p = predict(model, Xte); y = yte.numpy()
    _add(row, "test", m_multi(y, p))
    for c, r in enumerate(skm.recall_score(y, p.argmax(1), average=None, labels=range(C))):
        row[f"rec_{CLASSES[c]}"] = float(r)
    if ext:
        for n, (X, yy) in D["ext"].items():
            _add(row, f"ext_{n}", m_shared(yy.numpy(), predict(model, X)))
    if cfg.robust:
        f1s = []
        for n, fn in CORRUPTIONS.items():
            torch.manual_seed(0)
            f = skm.f1_score(y, predict(model, Xte, corrupt=fn).argmax(1), average="macro")
            row[f"rob_{n}"] = f; f1s.append(f)
        row["rob_mean"] = float(np.mean(f1s)); row["rob_drop"] = row["test_f1"] - row["rob_mean"]
    return p


# ----------------------------------------------------------------------------- experiment runner
class Runner:
    """Resumable experiment runner. Results are appended to <out>/results.csv after every run;
    test probabilities of the source test set are saved to <out>/preds/ for paired statistical tests."""

    def __init__(self, base=None):
        self.base = base or CFG()
        self.csv = f"{RT.out}/results.csv"
        self.res = pd.read_csv(self.csv) if os.path.exists(self.csv) else pd.DataFrame()

    def _done(self, name, seed, fold):
        return len(self.res) > 0 and bool(((self.res.exp == name) & (self.res.seed == seed)
                                           & (self.res.fold == (-1 if fold is None else fold))).any())

    def _log(self, row):
        self.res = pd.concat([self.res, pd.DataFrame([row])], ignore_index=True)
        self.res.to_csv(self.csv, index=False)

    def run(self, name, vw=None, seeds=None, fold=None, ext=True, init_from=None, probe="finetune", **ov):
        """vw=None -> baseline ViT ; vw=dict(method=pixel|hog|stats|hybrid|vqvae, K=..., topk=..., pca=..., tau=...) -> Visual ViT.
        init_from: checkpoint path (may contain {seed}) written by pretrain.pretrain() -> fine-tune / linear-probe it
                   (the pre-training tokenizer is reused so that word ids keep their meaning); probe: finetune | linear.
        ov: any CFG field (strategy, patch, stride, prep, norm, aug, train_frac, imb, fuse, init, word_drop, robust, bs, ...)."""
        cfg = CFG(**{**asdict(self.base), **ov})
        if RT.quick: cfg.epochs = 2
        seeds = seeds if seeds is not None else ((0,) if RT.quick else cfg.seeds)
        D = datamod.get_data(cfg.prep, cfg.img); Xall, yall = D["tr"]; ya = yall.numpy()
        RT.norm = cfg.norm; RT.mean, RT.std = D["stats"]
        for seed in seeds:
            if self._done(name, seed, fold): continue
            set_seed(seed)
            if fold is None:
                itr, iva = train_test_split(np.arange(len(ya)), test_size=cfg.val_frac, stratify=ya, random_state=seed)
                Xte, yte = D["te"]
            else:
                pool, hold = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(ya)), ya))[fold]
                itr, iva = train_test_split(pool, test_size=0.1, stratify=ya[pool], random_state=seed)
                Xte, yte = Xall[hold], yall[hold]
            itr = itr[subsample(ya[itr], cfg.train_frac, cfg.imb, seed)]
            Xtr, ytr, Xva, yva = Xall[itr], yall[itr], Xall[iva], yall[iva]
            t0 = time.time()
            blob = torch.load(init_from.format(seed=seed), map_location="cpu", weights_only=False) if init_from else None
            tok = blob.get("tok") if blob else None
            if tok is not None:
                tok.to(RT.device); tok.topk = (vw or {}).get("topk", 1)
            model = build_model(cfg, vw, Xtr, seed, tok=tok)
            if blob:
                print(f"  loaded {load_pretrained(model, blob['state']):.0%} of the parameters from {init_from.format(seed=seed)}")
                if probe == "linear":
                    for n, p in model.named_parameters(): p.requires_grad = "head" in n.split(".")[:-1]
            model, bf1, ep = train_model(model, Xtr, ytr, Xva, yva, cfg)
            vwd = vw or {}
            row = dict(exp=name, seed=seed, fold=-1 if fold is None else fold, val_f1=bf1, epochs=ep, n_train=len(itr),
                       params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                       model="ViT" if vw is None else "VisualViT", method=vwd.get("method", "pixel_patch"), cluster=vwd.get("cluster", "kmeans") if vw else "", shared=bool(vwd.get("shared", False)),
                       K=vwd.get("K", 0), topk=vwd.get("topk", 1), pca=vwd.get("pca", 64),
                       **{k: v for k, v in asdict(cfg).items() if k in
                          ("patch", "stride", "img", "strategy", "prep", "norm", "aug", "train_frac", "imb", "fuse", "init", "word_drop", "dim", "depth", "pos", "transformer")})
            p = evaluate_all(model, D, cfg, Xte, yte, row, ext=ext and fold is None)
            tk = getattr(model, "tokenizer", None)
            if tk is not None: row.update({f"tok_{k}": float(v) for k, v in tk.info.items()})
            if hasattr(model, "last_perplexity"): row["tok_perplexity"] = model.last_perplexity
            row["pretrained"] = bool(init_from); row["probe"] = probe if init_from else ""
            row["time_s"] = time.time() - t0
            self._log(row)
            if fold is None: np.save(f"{RT.out}/preds/{name}_s{seed}.npy", p)
            print(f"[{name} s{seed}] val_f1={bf1:.4f} test_f1={row['test_f1']:.4f} ep={ep} {row['time_s'] / 60:.1f}min")
            del model; torch.cuda.empty_cache()

    def train_one(self, vw=None, seed=0, init_from=None, **ov):
        """Train a single model and RETURN it (no logging) -> (model.eval(), cfg, D). Used by the interpretability cells."""
        cfg = CFG(**{**asdict(self.base), **ov})
        if RT.quick: cfg.epochs = 2
        D = datamod.get_data(cfg.prep, cfg.img); Xall, yall = D["tr"]; ya = yall.numpy()
        RT.norm = cfg.norm; RT.mean, RT.std = D["stats"]; set_seed(seed)
        itr, iva = train_test_split(np.arange(len(ya)), test_size=cfg.val_frac, stratify=ya, random_state=seed)
        itr = itr[subsample(ya[itr], cfg.train_frac, cfg.imb, seed)]
        blob = torch.load(init_from.format(seed=seed), map_location="cpu", weights_only=False) if init_from else None
        tok = blob.get("tok") if blob else None
        if tok is not None: tok.to(RT.device); tok.topk = (vw or {}).get("topk", 1)
        model = build_model(cfg, vw, Xall[itr], seed, tok=tok)
        if blob: load_pretrained(model, blob["state"])
        model, bf1, ep = train_model(model, Xall[itr], yall[itr], Xall[iva], yall[iva], cfg)
        print(f"train_one: val_f1={bf1:.4f} epochs={ep}")
        return model.eval(), cfg, D

    def run_stage(self, specs, seeds=None, fold=None):
        for sp in specs:
            self.run(sp["name"], vw=sp["vw"], seeds=seeds, fold=fold, **sp["ov"])
