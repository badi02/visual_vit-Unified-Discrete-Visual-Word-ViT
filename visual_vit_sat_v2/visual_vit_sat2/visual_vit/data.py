"""Dataset discovery (by folder-name content), RGB loading, preprocessing, class-aware near-duplicate removal, caching.

Source  : EuroSAT RGB, merged from whatever split folders the Kaggle copy has, then ONE fixed stratified 80/20
          train/test split (random_state=0) so every copy of the dataset gives the same protocol.
External: UC Merced / NWPU-RESISC45 / AID, restricted to folders that map onto EuroSAT classes (config.*_MAP),
          resized to the same S x S. Resolution/sensor gap (64 px @10 m vs 256 px @0.2-0.3 m) is the point of the test.
Leakage : EuroSAT patches are cut from larger scenes, so neighbouring patches can be near-identical. Test images whose
          dHash is within HAM_T of a SAME-CLASS training image are removed (class-aware, so smooth sea/lake patches do not
          collide with unrelated classes).
"""
import glob
import os
import numpy as np
import pandas as pd
import cv2
from joblib import Parallel, delayed
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split

from . import config as cfgmod
from .config import CLASSES, RT, norm_key

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
DEDUP, HAM_T = True, 2
DEDUP_EXTERNAL = False        # different sensors/resolution: duplicates against EuroSAT are not expected


# ----------------------------------------------------------------------------- discovery
_INDEX = {}


def _dir_index(base="/kaggle/input"):
    """{dataset_dir: set(normalised folder names inside it)} for every dataset attached to the notebook."""
    if not _INDEX:
        for d in sorted(glob.glob(base + "/*")):
            if not os.path.isdir(d): continue
            names = set()
            for dp, dn, _ in os.walk(d):
                if dp[len(d):].count(os.sep) > 5:
                    dn[:] = []; continue
                names.add(norm_key(os.path.basename(dp)))
            _INDEX[d] = names
    return _INDEX


def find_root(spec, base="/kaggle/input"):
    """Dataset dir whose folder names contain the spec's signature + mapped class folders (highest score wins)."""
    if spec.get("path"): return spec["path"]
    best = None
    for d, names in _dir_index(base).items():
        sig, hits = len(set(spec["signature"]) & names), len(set(spec["keymap"]) & names)
        if sig >= spec["min_sig"] and hits >= spec["min_hits"] and (best is None or (sig, hits) > best[0]):
            best = ((sig, hits), d)
    return best[1] if best else None


def scan(root, keymap):
    """-> (DataFrame(path,label,folder), sorted list of ignored folder names that contain images)."""
    rows, ignored = [], set()
    for dp, _, fs in os.walk(root):
        imgs = [f for f in fs if f.lower().endswith(IMG_EXT)]
        if not imgs: continue
        folder = os.path.basename(dp); lab = keymap.get(norm_key(folder))
        if lab is None:
            ignored.add(folder); continue
        rows += [(os.path.join(dp, f), lab, folder) for f in imgs]
    return pd.DataFrame(rows, columns=["path", "label", "folder"]), sorted(ignored)


def describe_inputs():
    """Print what was found for the source and each external dataset (call this first)."""
    for spec in [cfgmod.SOURCE] + cfgmod.EXTERNALS:
        r = find_root(spec)
        print(f"== {spec['name']}: {r}")
        if r is None: continue
        df, ign = scan(r, spec["keymap"])
        print(df.groupby("label").size().to_string())
        print(f"   total mapped images: {len(df)} | folders ignored (not mapped): {ign[:40]}{' ...' if len(ign) > 40 else ''}")


# ----------------------------------------------------------------------------- loading / preprocessing
def _dhash(gray64):
    sm = cv2.resize(gray64, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    return np.uint64(int.from_bytes(np.packbits((sm[:, 1:] > sm[:, :-1]).flatten()).tobytes(), "big"))


def load_one(path, S, prep):
    """-> (S,S,3) uint8 RGB, uint64 hash.  prep: raw | stretch | clahe"""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None: return np.zeros((S, S, 3), np.uint8), np.uint64(0)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h = _dhash(cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (64, 64), interpolation=cv2.INTER_AREA))
    interp = cv2.INTER_AREA if max(rgb.shape[:2]) >= S else cv2.INTER_CUBIC
    im = cv2.resize(rgb, (S, S), interpolation=interp)
    if prep == "stretch":     # joint percentile stretch: keeps inter-channel ratios
        lo, hi = np.percentile(im, (1, 99))
        im = (np.clip((im.astype(np.float32) - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)
    elif prep == "clahe":     # local contrast on luminance only
        lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB); lab[..., 0] = cv2.createCLAHE(2.0, (4, 4)).apply(lab[..., 0])
        im = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return im, h


def load_set(paths, S, prep, tag):
    """-> X uint8 (N,3,S,S), H uint64 (N,).  Cached in <out>/cache."""
    f = f"{RT.out}/cache/{tag}_{len(paths)}_{S}_{prep}.npz"
    if os.path.exists(f):
        z = np.load(f); return z["X"], z["H"]
    out = Parallel(n_jobs=-1)(delayed(load_one)(p, S, prep) for p in tqdm(paths, desc=tag))
    X = np.ascontiguousarray(np.stack([o[0] for o in out]).transpose(0, 3, 1, 2)); H = np.array([o[1] for o in out], dtype=np.uint64)
    os.makedirs(os.path.dirname(f), exist_ok=True); np.savez(f, X=X, H=H)
    return X, H


# ----------------------------------------------------------------------------- near-duplicate detection
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def min_hamming(a, b, chunk=256):
    """For every hash in a: minimum Hamming distance to any hash in b (inf-like 64 if b is empty)."""
    out = np.full(len(a), 64, np.int32)
    if len(b) == 0: return out
    for i in range(0, len(a), chunk):
        x = np.ascontiguousarray(np.bitwise_xor(a[i:i + chunk, None], b[None, :]))
        out[i:i + chunk] = _POP[x.view(np.uint8)].reshape(x.shape + (8,)).sum(-1).min(1)
    return out


def min_hamming_same_class(Ha, ya, Hb, yb):
    out = np.full(len(Ha), 64, np.int32)
    for c in np.unique(ya):
        ia = np.where(ya == c)[0]; out[ia] = min_hamming(Ha[ia], Hb[yb == c])
    return out


# ----------------------------------------------------------------------------- assembling the benchmark
_DATA = {}


def _channel_stats(X, chunk=4096):
    s = np.zeros(3); s2 = np.zeros(3); n = 0
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk].astype(np.float64) / 255.0
        s += x.sum((0, 2, 3)); s2 += (x ** 2).sum((0, 2, 3)); n += x.shape[0] * x.shape[2] * x.shape[3]
    m = s / n; sd = np.sqrt(np.maximum(s2 / n - m ** 2, 1e-12)); return m, sd


def get_data(prep, S):
    """-> dict(tr=(X,y), te=(X,y), ext={name:(X,y)}, stats=(mean,std) as (1,3,1,1) tensors, report={...}).
    X uint8 torch (N,3,S,S); y int64 indices into config.CLASSES (external y also index EuroSAT classes)."""
    import torch
    key = (prep, S)
    if key in _DATA: return _DATA[key]
    root = find_root(cfgmod.SOURCE)
    assert root, "EuroSAT not found: attach a EuroSAT RGB dataset (Add Data) or set config.SOURCE['path']"
    df, _ = scan(root, cfgmod.SOURCE["keymap"])
    tr, te = train_test_split(df, test_size=0.2, stratify=df.label, random_state=0)
    Xtr, Htr = load_set(tr.path.tolist(), S, prep, "src_tr"); Xte, Hte = load_set(te.path.tolist(), S, prep, "src_te")
    ytr, yte = tr.label.map(CLASSES.index).values, te.label.map(CLASSES.index).values
    rep = {"source_total": len(df)}
    if DEDUP:
        k = min_hamming_same_class(Hte, yte, Htr, ytr) > HAM_T
        rep["src_test_removed"] = int((~k).sum()); Xte, yte, Hte = Xte[k], yte[k], Hte[k]
    allH, ally = np.concatenate([Htr, Hte]), np.concatenate([ytr, yte]); ext = {}
    for spec in cfgmod.EXTERNALS:
        r = find_root(spec)
        if r is None:
            print("skip (not attached):", spec["name"]); continue
        edf, _ = scan(r, spec["keymap"]); y = edf.label.map(CLASSES.index).values
        X, H = load_set(edf.path.tolist(), S, prep, spec["name"])
        k = np.ones(len(H), bool)
        if DEDUP_EXTERNAL: k = min_hamming_same_class(H, y, allH, ally) > HAM_T
        rep[spec["name"] + "_n"] = int(k.sum()); rep[spec["name"] + "_classes"] = int(len(np.unique(y[k])))
        ext[spec["name"]] = (torch.from_numpy(X[k]), torch.from_numpy(y[k]))
    m, sd = _channel_stats(Xtr)
    stats = (torch.tensor(m, dtype=torch.float32).view(1, 3, 1, 1), torch.tensor(sd, dtype=torch.float32).view(1, 3, 1, 1))
    D = dict(tr=(torch.from_numpy(Xtr), torch.from_numpy(ytr)), te=(torch.from_numpy(Xte), torch.from_numpy(yte)),
             ext=ext, stats=stats, report=rep)
    print("data report:", rep); _DATA[key] = D
    return D
