"""Downscale all images once and cache them as a compact .npz.

Stores RGB (alpha applied: outside the fisheye circle -> 0) plus the mask,
at SIZE x SIZE, so the full set fits in a few hundred MB of RAM.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from PIL import Image
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "skyclass-dataset"
SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 256


def load(path):
    with Image.open(DATA / path) as im:
        im = im.convert("RGBA").resize((SIZE, SIZE), Image.BILINEAR)
        a = np.asarray(im)
    rgb = a[..., :3].copy()
    mask = a[..., 3] > 127
    rgb[~mask] = 0
    return rgb, mask


def main():
    manifest = pd.read_csv(DATA / "manifest.csv")
    with ProcessPoolExecutor() as ex:
        out = list(ex.map(load, manifest.path, chunksize=16))
    rgb = np.stack([o[0] for o in out])
    mask = np.stack([o[1] for o in out])
    dst = ROOT / f"cache_{SIZE}.npz"
    np.savez(dst, rgb=rgb, mask=mask, image_id=manifest.image_id.to_numpy())
    print(f"saved {dst.name}: {rgb.shape}, mask coverage {mask.mean():.3f}")


if __name__ == "__main__":
    main()
