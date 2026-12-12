"""Fisheye 180-deg all-sky geometry, lossless D4 symmetry, sky-physics features, and DINOv2 radial pooling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

IMAGENET_MEAN_U8 = np.array([124, 116, 104], dtype=np.uint8)


@dataclass(frozen=True)
class FisheyeCircle:
    cx: float
    cy: float
    radius: float


def detect_fisheye_circle(
    image_paths: list[Path],
    sample_size: int = 200,
    threshold: int = 12,
) -> FisheyeCircle:
    """Estimate active circular FOV (cx, cy, R) from pixel-wise 99th percentile across images."""
    rng = np.random.default_rng(42)
    chosen = image_paths if len(image_paths) <= sample_size else list(rng.choice(image_paths, sample_size, replace=False))

    stack = []
    for p in chosen:
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        stack.append(arr.max(axis=2))
    p99 = np.percentile(np.stack(stack, axis=0), 99, axis=0)
    mask = p99 > threshold

    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        h, w = p99.shape
        return FisheyeCircle(cx=w / 2.0, cy=h / 2.0, radius=min(h, w) / 2.0)

    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    radius = 0.5 * min(x_max - x_min, y_max - y_min)
    return FisheyeCircle(cx=cx, cy=cy, radius=max(radius, 1.0))


def crop_and_mask_fisheye(
    img: Image.Image,
    circle: FisheyeCircle,
    out_size: int,
    radius_scale: float = 1.0,
    fill_mode: str = "mean",
) -> Image.Image:
    """Tight-crop circular FOV to square and fill pixels outside r > R*radius_scale."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h, w, _ = arr.shape
    r = int(round(circle.radius))
    cx, cy = int(round(circle.cx)), int(round(circle.cy))

    x0, x1 = cx - r, cx + r
    y0, y1 = cy - r, cy + r

    # Pad if circle extends slightly beyond sensor bounds
    pad_l, pad_r = max(0, -x0), max(0, x1 - w)
    pad_t, pad_b = max(0, -y0), max(0, y1 - h)
    fill_val = IMAGENET_MEAN_U8 if fill_mode == "mean" else np.zeros(3, dtype=np.uint8)

    if any((pad_l, pad_r, pad_t, pad_b)):
        padded = np.empty((h + pad_t + pad_b, w + pad_l + pad_r, 3), dtype=np.uint8)
        padded[:, :] = fill_val
        padded[pad_t : pad_t + h, pad_l : pad_l + w] = arr
        crop = padded[y0 + pad_t : y1 + pad_t, x0 + pad_l : x1 + pad_l]
    else:
        crop = arr[y0:y1, x0:x1]

    pil_crop = Image.fromarray(crop).resize((out_size, out_size), Image.Resampling.BICUBIC)
    out = np.asarray(pil_crop, dtype=np.uint8).copy()

    coords = (np.arange(out_size, dtype=np.float32) + 0.5) / (out_size / 2.0) - 1.0
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    rr = np.hypot(xx, yy)
    out[rr > radius_scale] = fill_val
    return Image.fromarray(out)


def apply_d4_view(x: torch.Tensor, view_idx: int) -> torch.Tensor:
    """Lossless D4 dihedral transform on BCHW or CHW tensor (view_idx in 0..7)."""
    k = view_idx % 4
    flip = view_idx >= 4
    spatial_dims = (-2, -1)
    if k:
        x = torch.rot90(x, k=k, dims=spatial_dims)
    if flip:
        x = torch.flip(x, dims=(-1,))
    return x


def extract_sky_physics_features(img: Image.Image) -> np.ndarray:
    """Extract concentric-ring atmospheric optics features (NRBR, luminance, saturation, texture, sun glare)."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    coords_y = (np.arange(h, dtype=np.float32) + 0.5) / (h / 2.0) - 1.0
    coords_x = (np.arange(w, dtype=np.float32) + 0.5) / (w / 2.0) - 1.0
    yy, xx = np.meshgrid(coords_y, coords_x, indexing="ij")
    rr = np.hypot(xx, yy)

    r_ch, g_ch, b_ch = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    nrbr = (r_ch - b_ch) / (r_ch + b_ch + 1e-6)
    lum = 0.2126 * r_ch + 0.7152 * g_ch + 0.0722 * b_ch
    cmax = np.maximum(np.maximum(r_ch, g_ch), b_ch)
    cmin = np.minimum(np.minimum(r_ch, g_ch), b_ch)
    sat = (cmax - cmin) / (cmax + 1e-6)

    # Discrete Laplacian texture energy on luminance
    lap = np.abs(
        -4.0 * lum
        + np.roll(lum, 1, axis=0)
        + np.roll(lum, -1, axis=0)
        + np.roll(lum, 1, axis=1)
        + np.roll(lum, -1, axis=1)
    )

    rings = [(0.0, 0.35), (0.35, 0.65), (0.65, 0.95)]
    feats: list[float] = []
    for r_lo, r_hi in rings:
        m = (rr >= r_lo) & (rr < r_hi)
        if not np.any(m):
            feats.extend([0.0] * 10)
            continue
        feats.extend([
            float(nrbr[m].mean()),
            float(nrbr[m].std()),
            float(np.percentile(nrbr[m], 90)),
            float(lum[m].mean()),
            float(lum[m].std()),
            float(np.percentile(lum[m], 95)),
            float(sat[m].mean()),
            float(sat[m].std()),
            float(lap[m].mean()),
            float(np.percentile(lap[m], 90)),
        ])

    # Global sun-saturated pixel fraction & zenith-to-horizon NRBR gradient
    disk = rr <= 0.95
    sun_frac = float(np.mean(lum[disk] > 0.95)) if np.any(disk) else 0.0
    zenith_horizon_nrbr_diff = feats[0] - feats[20]
    feats.extend([sun_frac, zenith_horizon_nrbr_diff])
    return np.array(feats, dtype=np.float32)


@torch.inference_mode()
def extract_vit_radial_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Extract [CLS, Zenith(r<0.55), Horizon(0.55<=r<0.95)] from a timm ViT/DINOv2 model."""
    tokens = model.forward_features(x)
    if tokens.ndim != 3:
        # Non-ViT fallback (CNN feature map): Concat(GAP, GMP)
        gap = tokens.mean(dim=(-2, -1))
        gmp = tokens.amax(dim=(-2, -1))
        return torch.cat([gap, gmp], dim=1)

    num_prefix = getattr(model, "num_prefix_tokens", 1)
    cls_tok = tokens[:, 0]
    patches = tokens[:, num_prefix:]
    n_patches = patches.shape[1]
    side = int(round(n_patches**0.5))
    if side * side != n_patches:
        return torch.cat([cls_tok, patches.mean(dim=1)], dim=1)

    a = (torch.arange(side, device=x.device, dtype=torch.float32) + 0.5) / (side / 2.0) - 1.0
    yy, xx = torch.meshgrid(a, a, indexing="ij")
    r = torch.hypot(xx, yy).flatten()

    zenith_mask = r < 0.55
    horizon_mask = (r >= 0.55) & (r < 0.95)
    zenith = patches[:, zenith_mask].mean(dim=1)
    horizon = patches[:, horizon_mask].mean(dim=1)
    return torch.cat([cls_tok, zenith, horizon], dim=1)
