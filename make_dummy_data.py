"""Generate a synthetic 180-deg fisheye all-sky cloud dataset for local end-to-end smoke testing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def render_synthetic_sky(label: int, rng: np.random.Generator, size: int = 160) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy, radius = size * 0.52, size * 0.49, size * 0.42
    rr = np.hypot(xx - cx, yy - cy) / radius
    inside = rr <= 1.0

    sun_angle = rng.uniform(0, 2 * np.pi)
    sun_r = rng.uniform(0.25, 0.7)
    sun_x = cx + sun_r * radius * np.cos(sun_angle)
    sun_y = cy + sun_r * radius * np.sin(sun_angle)
    sun_dist = np.hypot(xx - sun_x, yy - sun_y) / radius

    phase_x, phase_y = rng.uniform(0, 2 * np.pi, size=2)
    broad = np.sin(xx * 0.055 + phase_x) * np.cos(yy * 0.065 + phase_y)
    patches = np.sin(xx * 0.12 + phase_y) * np.cos(yy * 0.14 + phase_x)
    ripples = np.sin(xx * 0.30 + yy * 0.13 + broad) * np.cos(yy * 0.28 + phase_y)
    streaks = np.sin((xx * np.cos(sun_angle) + yy * np.sin(sun_angle)) * 0.23 + broad) ** 2

    # Vary cloud cover and optical depth so adjacent classes can overlap.
    if label == 0:  # Clear sky
        opacity, brightness = rng.uniform(0, 0.16) * rr**2, 0.85
    elif label == 1:  # Cumulonimbus / Nimbostratus
        opacity, brightness = 0.85 + 0.18 * broad + 0.08 * patches, rng.uniform(0.32, 0.59)
    elif label == 2:  # Cumulus
        opacity, brightness = 1.7 * patches + 0.45 * broad + rng.uniform(-0.2, 0.4), 0.91
    elif label == 3:  # Stratocumulus / Altostratus
        opacity, brightness = rng.uniform(0.45, 0.90) + 0.28 * broad + 0.18 * patches, 0.72
    elif label == 4:  # Stratus
        opacity, brightness = 0.93 + 0.05 * broad, rng.uniform(0.48, 0.73)
    elif label == 5:  # Cirrostratus / Cirrus
        opacity, brightness = rng.uniform(0.08, 0.50) * streaks + 0.07 * rr, 0.87
    else:  # Altocumulus / Cirrocumulus
        opacity, brightness = 0.60 * ripples + 0.32 * patches + rng.uniform(0.12, 0.62), 0.85

    sky = np.stack((0.20 + 0.15 * rr, 0.45 + 0.15 * rr, 0.85 - 0.10 * rr), axis=-1)
    sky += np.exp(-sun_dist[..., None] * 8.0) * (0.75, 0.65, 0.40)
    cloud = (brightness + 0.08 * broad)[..., None] * np.array([0.96, 0.98, 1.0])
    opacity = np.clip(opacity, 0.0, 1.0)[..., None]
    exposure = rng.uniform(0.89, 1.11)
    noise = rng.normal(0.0, 0.02, size=(size, size, 1))
    img = np.clip(exposure * (sky * (1 - opacity) + cloud * opacity) + noise, 0.0, 1.0)
    img[~inside] = 0.0  # black fisheye corners
    return Image.fromarray((img * 255).astype(np.uint8))


def main() -> None:
    root = Path("data_dummy")
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    splits = (
        ("train", pd.date_range("2026-06-01", periods=10), 2),
        ("test", pd.date_range("2026-06-20", periods=1), 5),
    )
    for split, days, frames_per_class in splits:
        rows = []
        for day in days:
            labels = np.repeat(rng.permutation(7), frames_per_class)
            for k, label in enumerate(labels):
                block, frame = divmod(k, frames_per_class)
                timestamp = day + pd.Timedelta(hours=8 + block, minutes=3 * frame)
                img_id = f"tr_{day.day:02d}_{k:02d}" if split == "train" else f"te_{k:03d}"
                fname = f"{img_id}.png"
                render_synthetic_sky(label, rng).save(img_dir / fname)
                row = {"image_id": img_id, "filepath": fname}
                if split == "train":
                    row["label"] = int(label)
                row["date"] = day.date().isoformat()
                row["timestamp"] = timestamp.isoformat()
                rows.append(row)
        pd.DataFrame(rows).to_csv(root / f"{split}.csv", index=False)
        print(f"[make_dummy_data] wrote {len(rows)} {split} synthetic fisheye images to {root}")


if __name__ == "__main__":
    main()
