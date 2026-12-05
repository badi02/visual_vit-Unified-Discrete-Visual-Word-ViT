"""Global configuration for the satellite-scene benchmark (EuroSAT source -> UC Merced / RESISC45 / AID external).

Datasets are located by CONTENT (class-folder names), not by Kaggle slug, because the same dataset is published
under many slugs. A dataset is accepted when its folder tree contains >= `min_sig` of the `signature` folder
names AND >= `min_hits` of the mapped class folders. Set `path=` to override discovery.
"""
import os
import re
from dataclasses import dataclass


def norm_key(s):
    """folder name -> lowercase alphanumerics ('Sea/Lake', 'sea_lake', 'SeaLake' -> 'sealake')."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]
C = len(CLASSES)
CHANNELS = 3

# ---- source: EuroSAT RGB (Sentinel-2, 64x64 px, 10 m/px, 27k images) ----
SOURCE_KEYMAP = {norm_key(c): c for c in CLASSES}
SOURCE_KEYMAP.update({"industrialbuildings": "Industrial", "residentialbuildings": "Residential"})
SOURCE = dict(name="eurosat", keymap=SOURCE_KEYMAP, min_hits=8,
              signature=["annualcrop", "herbaceousvegetation", "permanentcrop", "sealake"], min_sig=3, path=None)

# ---- external validation: folder-key -> EuroSAT class (semantic approximation; state this in the paper) ----
UCM_MAP = {"agricultural": "AnnualCrop", "chaparral": "HerbaceousVegetation", "forest": "Forest", "freeway": "Highway",
           "denseresidential": "Residential", "mediumresidential": "Residential", "sparseresidential": "Residential",
           "mobilehomepark": "Residential", "river": "River"}
RESISC_MAP = {"circularfarmland": "AnnualCrop", "rectangularfarmland": "AnnualCrop", "forest": "Forest",
              "meadow": "Pasture", "chaparral": "HerbaceousVegetation", "freeway": "Highway", "industrialarea": "Industrial",
              "denseresidential": "Residential", "mediumresidential": "Residential", "sparseresidential": "Residential",
              "mobilehomepark": "Residential", "river": "River", "lake": "SeaLake"}
AID_MAP = {"farmland": "AnnualCrop", "forest": "Forest", "meadow": "Pasture", "industrial": "Industrial",
           "denseresidential": "Residential", "mediumresidential": "Residential", "sparseresidential": "Residential",
           "river": "River", "pond": "SeaLake"}
EXTERNALS = [
    dict(name="ucmerced", keymap=UCM_MAP, min_hits=6, path=None,    # 21 classes, 256x256, 0.3 m/px, 100 img/class
         signature=["agricultural", "buildings", "storagetanks", "tenniscourt", "golfcourse"], min_sig=3),
    dict(name="resisc45", keymap=RESISC_MAP, min_hits=8, path=None,  # 45 classes, 256x256, 0.2-30 m/px, 700 img/class
         signature=["circularfarmland", "rectangularfarmland", "industrialarea", "thermalpowerstation"], min_sig=3),
    dict(name="aid", keymap=AID_MAP, min_hits=6, path=None,          # 30 classes, 600x600, 0.5-8 m/px
         signature=["bareland", "playground", "viaduct", "resort"], min_sig=3),
]


@dataclass
class CFG:
    # geometry (EuroSAT native 64x64; 8x8 patches -> 64 tokens)
    img: int = 64
    patch: int = 8
    stride: int = 8
    # transformer (identical for baseline and Visual ViT)
    dim: int = 256
    depth: int = 6
    heads: int = 8
    mlp: int = 512
    drop: float = 0.1
    # optimisation
    epochs: int = 60
    bs: int = 128
    lr: float = 5e-4
    wd: float = 0.05
    warmup: int = 5
    patience: int = 12
    ls: float = 0.1
    val_frac: float = 0.15
    seeds: tuple = (0, 1, 2)
    # data / imbalance / ablations
    prep: str = "raw"             # raw | stretch (joint 1-99 percentile stretch) | clahe (LAB-L CLAHE)
    norm: str = "dataset"         # dataset (fixed per-channel mean/std of source train) | image (global per-image z-score)
    aug: str = "overhead"         # overhead (rot90 + h/v flips + small scale/shift + photometric) | upright (h-flip only)
    strategy: str = "ce"          # ce | wce | cb | sampler | focal | la
    train_frac: float = 1.0       # data-efficiency experiments
    imb: float = 0.0              # synthetic long-tail factor (0 = natural distribution)
    fuse: str = "words"           # words | add  (words + pixel-patch embedding)
    init: str = "random"          # random | centroid
    word_drop: float = 0.0        # random visual-word masking during training
    robust: bool = False          # run the corruption benchmark
    pos: str = "learned"          # learned | sincos2d   (Visual/Pixel ViT only; vit_pytorch.ViT always uses learned 1-D)
    transformer: str = "vitp"     # vitp (vit_pytorch.vit.Transformer) | own (local pre-norm block; needed for attention rollout)


class Runtime:
    device = "cpu"
    dev_type = "cpu"
    amp = False
    quick = False
    out = "./outputs"
    norm = "dataset"      # set per run by the Runner
    mean = None           # (1,3,1,1) tensors, set per run from the source training set
    std = None


RT = Runtime()


def init_runtime(out=None, quick=False):
    """Call once at the start of a notebook. Picks GPU if present and creates output folders."""
    import torch
    RT.device = "cuda" if torch.cuda.is_available() else "cpu"
    RT.dev_type = RT.device
    RT.amp = RT.device == "cuda"
    RT.quick = quick
    RT.out = out or ("/kaggle/working" if os.path.isdir("/kaggle/working") else "./outputs")
    os.makedirs(f"{RT.out}/preds", exist_ok=True)
    os.makedirs(f"{RT.out}/cache", exist_ok=True)
    return RT
