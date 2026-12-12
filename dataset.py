"""Dataset loader, day-grouped StratifiedGroupKFold builder, and physics-safe sky augmentations."""

from __future__ import annotations

from hashlib import blake2b
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from fisheye import FisheyeCircle, apply_d4_view, crop_and_mask_fisheye, detect_fisheye_circle, global_hdr_p99, sky_rgb

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def read_manifest(path: Path | str, data: dict) -> pd.DataFrame:
    return pd.read_csv(path, dtype={data["id_col"]: str}, keep_default_na=False)


def write_submission(sub: pd.DataFrame, test: pd.DataFrame, cfg: dict, path: Path) -> None:
    data = cfg["data"]
    ids = sub[data["id_col"]]
    if not ids.equals(test[data["id_col"]]) or ids.eq("").any() or not ids.is_unique or sub.isna().any().any():
        raise ValueError("Invalid submission IDs, order or missing values")
    if cfg["metric"] == "macro_f1":
        label = data["label_col"]
        labels = sub[label]
        if not labels.astype(str).isin([str(i) for i in range(7)]).all():
            raise ValueError("Portal labels must be integers 0..6")
        sub = sub[[data["id_col"], label]].astype({label: int})
        sub = sub.rename(columns={label: data.get("prediction_col", label)})
    csv = sub.to_csv(index=False).encode("utf-8")
    if len(csv) >= 48 * 1024:
        raise ValueError("Submission must be smaller than 48 KiB")
    path.write_bytes(csv)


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


def load_labeled_folds(cfg: dict) -> tuple[pd.DataFrame, list[str], np.ndarray]:
    data = cfg["data"]
    df = read_manifest(data["train_csv"], data)
    label = data["label_col"]
    if cfg["task"] == "multilabel":
        classes = label if isinstance(label, list) else [c.strip() for c in label.split(",")]
        y = df[classes].to_numpy(dtype=np.float32)
        label = classes
    else:
        classes = sorted(df[label].astype(str).unique())
        y = pd.Index(classes).get_indexer(df[label].astype(str))

    path = Path(cfg["output_dir"]) / "folds.csv"
    if "folds_csv" in data:
        source = Path(data["folds_csv"])
        if path.exists() and path.read_bytes() != source.read_bytes():
            raise ValueError(f"{path} differs from {source}. Run prepare_real_data.py.")
        if not path.exists():
            path.write_bytes(source.read_bytes())
    if path.exists():
        locked = read_manifest(path, data)
        if not df.equals(locked[df.columns]):
            raise ValueError(f"{path} does not match data.train_csv. Check the split before continuing.")
        df["fold"] = locked["fold"]
    else:
        df = make_grouped_folds(df, label, data["group_col"], data["n_splits"], cfg["seed"])
        df.to_csv(path, index=False)
    return df, classes, y


def prepare_cropped_cache(
    image_paths: list[Path],
    cache_dir: Path,
    img_size: int,
    circle: FisheyeCircle | None = None,
    radius_scale: float = 1.0,
    fill_mode: str = "mean",
    circle_paths: list[Path] | None = None,
) -> tuple[list[Path], FisheyeCircle]:
    """Crop and mask all fisheye images once into cache_dir to eliminate training IO stalls."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    hdr_p99 = global_hdr_p99(image_paths)
    if circle is None:
        circle = detect_fisheye_circle(circle_paths or image_paths, hdr_p99=hdr_p99)
    settings = (circle, img_size, radius_scale, fill_mode, hdr_p99)

    cached_paths: list[Path] = []
    for p in image_paths:
        key = f"{p.resolve()}:{p.stat().st_mtime_ns}:{settings}"
        out_p = cache_dir / (blake2b(key.encode(), digest_size=12).hexdigest() + ".png")
        if not out_p.exists():
            with Image.open(p) as im:
                cropped = crop_and_mask_fisheye(im, circle, img_size, radius_scale, fill_mode, hdr_p99)
                cropped.save(out_p)
        cached_paths.append(out_p)
    return cached_paths, circle


def prepare_sky_images(
    cfg: dict, train_df: pd.DataFrame, test_df: pd.DataFrame, img_size: int
) -> tuple[list[Path], list[Path]]:
    data = cfg["data"]
    root = Path(data["image_dir"])
    train = [root / p for p in train_df[data["path_col"]]]
    test = [root / p for p in test_df[data["path_col"]]]
    with Image.open(train[0]) as im:
        if im.mode == "RGBA" and cfg["fisheye"]["fov_radius_scale"] == 1:
            return train, test
    paths, _ = prepare_cropped_cache(
        train + test, Path(data["cache_dir"]), img_size,
        radius_scale=cfg["fisheye"]["fov_radius_scale"],
        fill_mode=cfg["fisheye"]["fill_mode"],
        circle_paths=train,
    )
    return paths[:len(train)], paths[len(train):]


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
        weights: np.ndarray | None = None,
        mean: tuple[float, ...] = IMAGENET_MEAN,
        std: tuple[float, ...] = IMAGENET_STD,
    ) -> None:
        self.image_paths = image_paths
        self.labels = labels
        self.weights = weights
        self.mean = mean
        self.std = std
        self.img_size = img_size
        self.task = task
        self.is_train = is_train
        self.use_d4_aug = use_d4_aug
        self.exposure_jitter = exposure_jitter

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        with Image.open(self.image_paths[idx]) as im:
            img = sky_rgb(im, None)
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
        x = TF.normalize(x, mean=self.mean, std=self.std)

        if self.labels is None:
            return x, torch.tensor(-1, dtype=torch.long)
        dtype = torch.float32 if self.task == "multilabel" else torch.long
        y = torch.tensor(self.labels[idx], dtype=dtype)
        if self.weights is not None:
            return x, y, torch.tensor(self.weights[idx])
        return x, y
