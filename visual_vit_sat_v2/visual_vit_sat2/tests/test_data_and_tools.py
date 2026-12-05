"""No-torch tests: content-based discovery, class mapping, RGB preprocessing, class-aware dedup, stats, repo explorer.
Run: python tests/test_data_and_tools.py"""
import os, sys, tempfile, types
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
try:
    import tqdm.auto
except ImportError:
    t = types.ModuleType("tqdm"); ta = types.ModuleType("tqdm.auto"); ta.tqdm = lambda it, **k: it; t.auto = ta
    sys.modules["tqdm"] = t; sys.modules["tqdm.auto"] = ta

class A(np.ndarray):                      # tiny stand-in for torch tensors (only what data.py touches)
    def view(self, *s): return np.asarray(self).reshape(*s)
fake = types.ModuleType("torch"); fake.__spec__ = None; fake.Tensor = type("Tensor", (), {})
fake.from_numpy = lambda a: a; fake.tensor = lambda a, dtype=None: np.asarray(a, dtype=np.float32).view(A); fake.float32 = np.float32
sys.modules.setdefault("torch", fake)
from visual_vit import data, config
from visual_vit.config import RT, CLASSES, norm_key

tmp = tempfile.mkdtemp(); RT.out = os.path.join(tmp, "out"); os.makedirs(RT.out + "/cache")
inp = os.path.join(tmp, "input"); rng = np.random.RandomState(0)

def put(root, folder, n, color, size=64, off=0):
    d = os.path.join(root, folder); os.makedirs(d, exist_ok=True)
    for i in range(n):
        im = np.clip(np.array(color, np.float32)[None, None] + rng.randn(size, size, 3) * 25 + rng.randn(1, 1, 3) * 15, 0, 255).astype(np.uint8)
        cv2.circle(im, tuple(int(v) for v in rng.randint(8, size - 8, 2)), int(rng.randint(4, 14)), tuple(int(v) for v in rng.randint(0, 255, 3)), -1)
        cv2.imwrite(os.path.join(d, f"{folder}_{i}.png"), im)

cols = dict(zip(CLASSES, [(150, 140, 60), (30, 90, 30), (110, 150, 70), (120, 120, 120), (170, 160, 150), (90, 160, 80), (100, 110, 40), (160, 130, 120), (40, 70, 140), (20, 50, 110)]))
src = os.path.join(inp, "eurosat-rgb", "EuroSAT_RGB")
for c in CLASSES: put(src, c, 20, cols[c])
ucm = os.path.join(inp, "uc-merced", "Images")
for f in ["agricultural", "buildings", "storagetanks", "tenniscourt", "golfcourse", "forest", "freeway", "river", "chaparral",
          "denseresidential", "mediumresidential", "sparseresidential", "mobilehomepark", "airplane"]:
    put(ucm, f, 5, (100, 120, 90), size=256)
res = os.path.join(inp, "resisc", "NWPU-RESISC45")
for f in ["circular_farmland", "rectangular_farmland", "industrial_area", "thermal_power_station", "forest", "meadow", "river", "lake",
          "freeway", "dense_residential", "medium_residential", "chaparral", "airplane"]:
    put(res, f, 4, (100, 120, 90), size=256)
put(os.path.join(inp, "unrelated", "cats"), "cat", 3, (10, 10, 10))

orig = data.find_root; data._INDEX.clear()
data.find_root = lambda spec, base=inp: orig(spec, base)

assert norm_key("Sea/Lake") == "sealake" and norm_key("dense_residential") == "denseresidential"
assert data.find_root(config.SOURCE).endswith("eurosat-rgb")
assert data.find_root(config.EXTERNALS[0]).endswith("uc-merced"), data.find_root(config.EXTERNALS[0])
assert data.find_root(config.EXTERNALS[1]).endswith("resisc"), data.find_root(config.EXTERNALS[1])
assert data.find_root(config.EXTERNALS[2]) is None                      # AID not attached -> skipped, no false match
df, ign = data.scan(ucm, config.UCM_MAP)
assert set(df.label) == {"AnnualCrop", "HerbaceousVegetation", "Forest", "Highway", "Residential", "River"}
assert (df.label == "Residential").sum() == 20 and "buildings" in ign and "airplane" in ign
df2, _ = data.scan(res, config.RESISC_MAP); assert (df2.label == "AnnualCrop").sum() == 8 and "SeaLake" in set(df2.label)

for prep in ["raw", "stretch", "clahe"]:
    im, h = data.load_one(os.path.join(src, "Forest", "Forest_0.png"), 64, prep)
    assert im.shape == (64, 64, 3) and im.dtype == np.uint8, prep
im, _ = data.load_one(df.path.iloc[0], 64, "raw"); assert im.shape == (64, 64, 3)       # 256 -> 64 downsample path
im, _ = data.load_one(os.path.join(src, "Forest", "Forest_0.png"), 96, "raw"); assert im.shape == (96, 96, 3)   # upsample path

# class-aware dedup: identical hash in SAME class removed, in a DIFFERENT class kept
Hb = np.array([5, 7], np.uint64); yb = np.array([0, 1])
Ha = np.array([5, 5, 200], np.uint64); ya = np.array([0, 1, 0])
d = data.min_hamming_same_class(Ha, ya, Hb, yb)
assert d[0] == 0 and d[1] > 0 and d[2] > 0, d       # a[1] equals b[0] but is class 1 -> not a duplicate
assert list(data.min_hamming(np.array([0, 1, 3], np.uint64), np.array([0, 2**63], np.uint64))) == [0, 1, 2]

config.EXTERNALS[2]["path"] = None
D = data.get_data("raw", 64)
X, y = D["tr"]; assert X.shape[1:] == (3, 64, 64) and X.dtype == np.uint8 and len(X) == 160 and len(D["te"][0]) <= 40
assert set(D["ext"]) == {"ucmerced", "resisc45"} and D["ext"]["ucmerced"][0].shape[1:] == (3, 64, 64)
assert len(np.unique(D["ext"]["ucmerced"][1])) == 6 and len(np.unique(D["ext"]["resisc45"][1])) == 9, D["report"]
m, sd = D["stats"]; assert np.asarray(m).shape == (1, 3, 1, 1) and 0 < float(np.asarray(m).mean()) < 1 and (np.asarray(sd) > 0).all()
print("data tests OK", D["report"])

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools")); import inspect_repo
repo = os.path.join(tmp, "repo"); os.makedirs(repo + "/vit_pytorch")
open(repo + "/vit_pytorch/vit.py", "w").write('"""ViT."""\nclass Transformer(Module):\n    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):\n        pass\n')
inspect_repo.main(repo, os.path.join(tmp, "map.md")); assert "dropout=0.0" in open(os.path.join(tmp, "map.md")).read()
print("repo explorer OK")
