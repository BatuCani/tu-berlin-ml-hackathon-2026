"""Hand-crafted sky-camera features (computed only inside the fisheye mask).

Colour: RGB/HSV stats, normalised blue-red ratio (classic cloud indicator) histogram.
Texture: GLCM, LBP, gradient magnitude, local variance.
Geometry: radial (zenith -> horizon) ring profiles.
"""
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from skimage.color import rgb2hsv, rgb2gray
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.filters import sobel
from scipy.ndimage import uniform_filter

ROOT = Path(__file__).resolve().parent
PCTS = [5, 25, 50, 75, 95]


def stats(v):
    if v.size == 0:
        return [0.0] * (2 + len(PCTS))
    return [v.mean(), v.std(), *np.percentile(v, PCTS)]


def image_features(args):
    rgb, mask = args
    f = []
    x = rgb.astype(np.float32) / 255.0
    m = mask
    r, g, b = x[..., 0], x[..., 1], x[..., 2]

    # --- colour
    for ch in (r, g, b):
        f += stats(ch[m])
    hsv = rgb2hsv(x)
    for i in range(3):
        f += stats(hsv[..., i][m])
    nbr = (b - r) / (b + r + 1e-4)             # normalised blue-red ratio
    f += stats(nbr[m])
    f += list(np.histogram(nbr[m], bins=12, range=(-0.3, 0.9))[0] / m.sum())
    rb = r / (b + 1e-3)
    f += stats(np.clip(rb[m], 0, 3))
    for t in (0.6, 0.7, 0.8, 0.9):             # cloud-cover style fractions
        f.append((rb[m] > t).mean())

    gray = rgb2gray(x)
    f += stats(gray[m])
    f.append((gray[m] > 0.95).mean())          # saturated / sun pixels

    # --- texture
    grad = sobel(gray)
    inner = m & np.roll(m, 2, 0) & np.roll(m, -2, 0) & np.roll(m, 2, 1) & np.roll(m, -2, 1)
    f += stats(grad[inner])
    for t in (0.02, 0.05, 0.1):
        f.append((grad[inner] > t).mean())
    for k in (5, 15, 31):
        mu = uniform_filter(gray, k)
        var = np.clip(uniform_filter(gray ** 2, k) - mu ** 2, 0, None)
        f += stats(np.sqrt(var)[inner])
    for k in (5, 15):                          # local variance of blue-red ratio
        mu = uniform_filter(nbr, k)
        var = np.clip(uniform_filter(nbr ** 2, k) - mu ** 2, 0, None)
        f += stats(np.sqrt(var)[inner])

    q = (gray * 31).astype(np.uint8)
    q[~m] = 0
    glcm = graycomatrix(q, distances=[1, 3, 7], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=False).astype(np.float64)
    glcm[0, :, :, :] = 0                        # drop masked background
    glcm[:, 0, :, :] = 0
    glcm /= glcm.sum(axis=(0, 1), keepdims=True) + 1e-9
    for prop in ("contrast", "homogeneity", "energy", "correlation", "dissimilarity"):
        f += list(graycoprops(glcm, prop).mean(axis=1))   # per distance, angle-averaged

    for P, R in ((8, 1), (16, 3)):
        lbp = local_binary_pattern((gray * 255).astype(np.uint8), P, R, method="uniform")
        f += list(np.bincount(lbp[inner].astype(int), minlength=P + 2) / inner.sum())

    # --- radial profile (zenith to horizon)
    h, w = m.shape
    yy, xx = np.mgrid[:h, :w]
    rad = np.hypot(yy - h / 2, xx - w / 2) / (h / 2)
    for lo, hi in ((0, .25), (.25, .5), (.5, .75), (.75, 1.0)):
        ring = m & (rad >= lo) & (rad < hi)
        f += [gray[ring].mean(), nbr[ring].mean(), grad[ring & inner].mean(), hsv[..., 1][ring].mean()]

    return np.asarray(f, dtype=np.float32)


def compute(size=256):
    d = np.load(ROOT / f"cache_{size}.npz")
    rgb, mask = d["rgb"], d["mask"]
    with ProcessPoolExecutor() as ex:
        feats = list(ex.map(image_features, zip(rgb, mask), chunksize=8))
    X = np.stack(feats)
    np.save(ROOT / f"features_{size}.npy", X)
    return X


if __name__ == "__main__":
    X = compute()
    print("features:", X.shape, "nan:", np.isnan(X).sum())
