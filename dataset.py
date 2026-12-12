"""Dataset loader, day-grouped StratifiedGroupKFold builder, and physics-safe sky augmentations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from fisheye import FisheyeCircle, apply_d4_view, crop_and_mask_fisheye, detect_fisheye_circle

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def make_grouped_folds(
    df: pd.DataFrame,
    label_col: str | list[str],
    group_col: str,
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign leak-free StratifiedGroupKFold folds grouped by calendar date or time block."""
    df = df.copy().reset_index(drop=True)
    groups = df[group_col].astype(str).values
    if isinstance(label_col, list):
        # Multi-label: stratify on dominant / rarest active label signature
        y_strat = df[label_col].values.argmax(axis=1)
    else:
        y_strat = df[label_col].values

    n_unique_groups = len(np.unique(groups))
    actual_splits = min(n_splits, n_unique_groups)
    sgkf = StratifiedGroupKFold(n_splits=actual_splits, shuffle=True, random_state=seed)
    df["fold"] = -1
    for fold, (_, val_idx) in enumerate(sgkf.split(df, y_strat, groups=groups)):
        df.loc[val_idx, "fold"] = fold
    return df


def prepare_cropped_cache(
    image_paths: list[Path],
    cache_dir: Path,
    img_size: int,
    circle: FisheyeCircle | None = None,
    radius_scale: float = 1.0,
    fill_mode: str = "mean",
) -> tuple[list[Path], FisheyeCircle]:
    """Crop and mask all fisheye images once into cache_dir to eliminate training IO stalls."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    if circle is None:
        circle = detect_fisheye_circle(image_paths)

    cached_paths: list[Path] = []
    for p in image_paths:
        out_p = cache_dir / f"{p.stem}_{img_size}.png"
        if not out_p.exists():
            with Image.open(p) as im:
                cropped = crop_and_mask_fisheye(im, circle, img_size, radius_scale=radius_scale, fill_mode=fill_mode)
                cropped.save(out_p)
        cached_paths.append(out_p)
    return cached_paths, circle


class SkyCloudDataset(Dataset):
    """All-sky fisheye dataset with physics-safe D4 symmetry and micro exposure jitter."""

    def __init__(
        self,
        image_paths: list[Path],
        labels: np.ndarray | None,
        img_size: int,
        task: str = "multiclass",
        is_train: bool = True,
        use_d4_aug: bool = True,
        exposure_jitter: float = 0.06,
    ) -> None:
        self.image_paths = image_paths
        self.labels = labels
        self.img_size = img_size
        self.task = task
        self.is_train = is_train
        self.use_d4_aug = use_d4_aug
        self.exposure_jitter = exposure_jitter

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.image_paths[idx]) as im:
            img = im.convert("RGB")
            if img.size != (self.img_size, self.img_size):
                img = img.resize((self.img_size, self.img_size), Image.Resampling.BICUBIC)

        if self.is_train and self.exposure_jitter > 0 and np.random.rand() < 0.35:
            b_fac = 1.0 + np.random.uniform(-self.exposure_jitter, self.exposure_jitter)
            c_fac = 1.0 + np.random.uniform(-self.exposure_jitter, self.exposure_jitter)
            img = ImageEnhance.Brightness(img).enhance(b_fac)
            img = ImageEnhance.Contrast(img).enhance(c_fac)

        x = TF.to_tensor(img)
        if self.is_train and self.use_d4_aug:
            view_idx = int(np.random.randint(0, 8))
            x = apply_d4_view(x, view_idx)
        x = TF.normalize(x, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        if self.labels is None:
            return x, torch.tensor(-1, dtype=torch.long)
        if self.task == "multilabel":
            return x, torch.tensor(self.labels[idx], dtype=torch.float32)
        return x, torch.tensor(int(self.labels[idx]), dtype=torch.long)
