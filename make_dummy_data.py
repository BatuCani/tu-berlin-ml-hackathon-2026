"""Generate a synthetic 180-deg fisheye all-sky cloud dataset for local end-to-end smoke testing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def render_synthetic_sky(cls_name: str, rng: np.random.Generator, size: int = 160) -> Image.Image:
    """Render a circular 180-deg fisheye sky dome with black sensor corners and distinct class physics."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy, radius = size * 0.52, size * 0.49, size * 0.42
    rr = np.hypot(xx - cx, yy - cy) / radius
    inside = rr <= 1.0

    # Base sky dome: Rayleigh blue gradient + subtle sun aureole
    sun_angle = rng.uniform(0, 2 * np.pi)
    sun_r = rng.uniform(0.25, 0.7)
    sun_x = cx + sun_r * radius * np.cos(sun_angle)
    sun_y = cy + sun_r * radius * np.sin(sun_angle)
    sun_dist = np.hypot(xx - sun_x, yy - sun_y) / radius

    img = np.zeros((size, size, 3), dtype=np.float32)
    noise = rng.normal(0.0, 0.03, size=(size, size))

    if cls_name == "Clear":
        img[:, :, 0] = 0.20 + 0.15 * rr + 0.75 * np.exp(-sun_dist * 8.0)
        img[:, :, 1] = 0.45 + 0.15 * rr + 0.65 * np.exp(-sun_dist * 8.0)
        img[:, :, 2] = 0.85 - 0.10 * rr + 0.40 * np.exp(-sun_dist * 8.0)
    elif cls_name == "Cirrus":
        streaks = 0.22 * np.sin((xx * np.cos(sun_angle) + yy * np.sin(sun_angle)) * 0.25) ** 2
        img[:, :, 0] = 0.35 + streaks + 0.55 * np.exp(-sun_dist * 4.0)
        img[:, :, 1] = 0.52 + streaks + 0.50 * np.exp(-sun_dist * 4.0)
        img[:, :, 2] = 0.80 + 0.6 * streaks + 0.30 * np.exp(-sun_dist * 4.0)
    elif cls_name == "Cumulus":
        puffs = ((np.sin(xx * 0.12 + rng.uniform(0, 6)) * np.cos(yy * 0.12 + rng.uniform(0, 6))) > 0.15).astype(np.float32)
        img[:, :, 0] = 0.25 + 0.62 * puffs
        img[:, :, 1] = 0.45 + 0.42 * puffs
        img[:, :, 2] = 0.80 + 0.10 * puffs
    else:  # Stratus
        img[:, :, 0] = 0.52 - 0.08 * rr + noise
        img[:, :, 1] = 0.54 - 0.08 * rr + noise
        img[:, :, 2] = 0.58 - 0.08 * rr + noise

    img = np.clip(img + noise[:, :, None], 0.0, 1.0)
    img[~inside] = 0.0  # black fisheye corners
    return Image.fromarray((img * 255).astype(np.uint8))


def main() -> None:
    root = Path("data_dummy")
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    classes = ["Clear", "Cirrus", "Cumulus", "Stratus"]

    train_rows = []
    for day in range(1, 11):
        date_str = f"2026-06-{day:02d}"
        for k in range(8):
            cls_name = classes[(day + k) % len(classes)]
            img_id = f"tr_{day:02d}_{k:02d}"
            fname = f"{img_id}.png"
            render_synthetic_sky(cls_name, rng).save(img_dir / fname)
            train_rows.append({"image_id": img_id, "filepath": fname, "label": cls_name, "date": date_str})

    test_rows = []
    for k in range(20):
        cls_name = classes[k % len(classes)]
        img_id = f"te_{k:03d}"
        fname = f"{img_id}.png"
        render_synthetic_sky(cls_name, rng).save(img_dir / fname)
        test_rows.append({"image_id": img_id, "filepath": fname, "date": "2026-06-20"})

    pd.DataFrame(train_rows).to_csv(root / "train.csv", index=False)
    pd.DataFrame(test_rows).to_csv(root / "test.csv", index=False)
    print(f"[make_dummy_data] wrote {len(train_rows)} train and {len(test_rows)} test synthetic fisheye images to {root}")


if __name__ == "__main__":
    main()
