"""GPU-side normalisation, augmentation and the corruption (robustness) benchmark. Images are (B,3,S,S) floats in [0,1]."""
import math
import torch
import torch.nn.functional as F

from .config import RT


def znorm(x):
    """norm='dataset': fixed per-channel mean/std of the source training set (preserves absolute colour/brightness).
       norm='image'  : one scalar mean/std per image over all channels (removes brightness/contrast, keeps channel ratios)."""
    if RT.norm == "dataset" and RT.mean is not None:
        return (x - RT.mean.to(x.device)) / RT.std.to(x.device)
    return (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 1e-6)


def gpu_augment(x, mode="overhead"):
    """overhead: random rot90 (k=0..3) + horizontal/vertical flips (exact, no padding artefacts) + small scale/shift
                 (reflection padding) + gamma / contrast / per-channel gain.  Overhead imagery has no canonical orientation.
       upright : horizontal flip only + the same small scale/shift and photometric jitter."""
    B, dev = x.size(0), x.device
    if mode == "overhead":
        k = torch.randint(0, 4, (B,), device=dev); out = x.clone()
        for r in (1, 2, 3):
            m = k == r
            if m.any(): out[m] = torch.rot90(x[m], r, (2, 3))
        x = out
        fv = (torch.rand(B, device=dev) < 0.5).view(-1, 1, 1, 1); x = torch.where(fv, x.flip(2), x)
    fh = (torch.rand(B, device=dev) < 0.5).view(-1, 1, 1, 1); x = torch.where(fh, x.flip(3), x)
    sc = 1 + (torch.rand(B, device=dev) * 2 - 1) * 0.10
    tx, ty = (torch.rand(2, B, device=dev) * 2 - 1) * 0.08
    z = torch.zeros_like(sc)
    theta = torch.stack([torch.stack([1 / sc, z, tx], 1), torch.stack([z, 1 / sc, ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="reflection", align_corners=False)
    x = x.clamp(0, 1) ** torch.exp((torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.20)
    x = x * (1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.10) * (1 + (torch.rand(B, x.size(1), 1, 1, device=dev) * 2 - 1) * 0.05)
    return x.clamp(0, 1)


def _gblur(x, sig):
    B, Ch, H, W = x.shape; x = x.reshape(B * Ch, 1, H, W)
    k = int(2 * math.ceil(3 * sig) + 1); ax = torch.arange(k, device=x.device) - k // 2
    g = torch.exp(-ax.float() ** 2 / (2 * sig ** 2)); g = g / g.sum()
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k))
    x = F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1))
    return x.reshape(B, Ch, H, W)


def _bias(x):
    S = x.shape[-1]; l = torch.linspace(-1, 1, S, device=x.device)
    return (x * (1 + 0.4 * (0.7 * l[None, :] + 0.3 * l[:, None]))).clamp(0, 1)


def _rot(x, deg):
    a = math.radians(deg)
    th = torch.tensor([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0]], device=x.device).float()
    return F.grid_sample(x, F.affine_grid(th[None].repeat(len(x), 1, 1), x.shape, align_corners=False), padding_mode="reflection", align_corners=False)


# Applied to test images in [0,1] BEFORE znorm.
CORRUPTIONS = {
    "gauss_0.05": lambda x: (x + 0.05 * torch.randn_like(x)).clamp(0, 1),
    "gauss_0.10": lambda x: (x + 0.10 * torch.randn_like(x)).clamp(0, 1),
    "blur_s1": lambda x: _gblur(x, 1.0),
    "gamma_0.6": lambda x: x.clamp(0, 1) ** 0.6,
    "gamma_1.6": lambda x: x.clamp(0, 1) ** 1.6,
    "lowcontrast": lambda x: (0.5 + 0.6 * (x - 0.5)).clamp(0, 1),
    "haze": lambda x: (0.7 * x + 0.3 * 0.8).clamp(0, 1),
    "color_cast": lambda x: (x * torch.tensor([1.12, 0.96, 0.88], device=x.device).view(1, 3, 1, 1)).clamp(0, 1),
    "bias_field": _bias,
    "lowres_x2": lambda x: F.interpolate(F.interpolate(x, scale_factor=0.5, mode="bilinear"), size=x.shape[-2:], mode="bilinear"),
    "rot_20": lambda x: _rot(x, 20),
}
