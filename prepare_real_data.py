"""Build the portal manifests and lock grouped folds using visual episode proxies."""

from pathlib import Path

import numpy as np
import pandas as pd
import timm
import yaml
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler, normalize

from baseline_dinov2 import extract_features, select_device
from dataset import make_grouped_folds, read_manifest
from fisheye import sky_physics_matrix


def read_splits(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = pd.read_csv(root / "manifest.csv", dtype={"image_id": str}).rename(columns={"path": "filepath"})
    sample = pd.read_csv(root / "sample_submission.csv", dtype={"image_id": str})
    train = manifest.loc[manifest.split == "train", ["image_id", "filepath", "label"]].copy()
    hidden = manifest.loc[manifest.split.isin(["validation", "test"])].set_index("image_id")
    if (
        not manifest.image_id.is_unique or not sample.image_id.is_unique
        or set(hidden.index) != set(sample.image_id) or len(train) + len(hidden) != len(manifest)
    ):
        raise ValueError("Manifest and submission IDs disagree")
    if not train.label.isin(range(7)).all():
        raise ValueError("Expected integer training labels 0..6")
    train["label"] = train.label.astype(int)
    return train.reset_index(drop=True), hidden.loc[sample.image_id, ["filepath"]].reset_index()


def episode_features(paths: list[Path]) -> np.ndarray:
    device = select_device()
    model = timm.create_model("vit_small_patch14_reg4_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
    vision = extract_features(model.to(device).eval(), paths, 224, 32, device)
    physics = sky_physics_matrix(paths)
    return np.column_stack([normalize(vision), 0.25 * normalize(StandardScaler().fit_transform(physics))])


def balanced_folds(train: pd.DataFrame, n_splits: int, seed: int) -> pd.DataFrame:
    # Select by label coverage and balance alone, before fitting any probes.
    best, loss = None, np.inf
    for state in range(seed, seed + 256):
        folds = make_grouped_folds(train, "label", "day_cluster", n_splits, state)
        counts = np.zeros((n_splits, 7), dtype=int)
        np.add.at(counts, (folds.fold, folds.label), 1)
        if counts.min() == 0:
            continue
        imbalance = np.square(counts / counts.mean(axis=0) - 1).mean()
        if imbalance < loss:
            best, loss = folds, imbalance
    if best is None:
        raise ValueError("No grouped split covers every class in every fold")
    return best


def main() -> None:
    cfg = yaml.safe_load(Path("config.yaml").read_text())
    data = cfg["data"]
    root = Path(data["image_dir"])
    train, test = read_splits(root)
    locked = Path(data["folds_csv"])
    if locked.exists():
        folds = read_manifest(locked, data)
        if not train.equals(folds[train.columns]):
            raise ValueError("Locked folds disagree with training manifest")
    else:
        features = episode_features([root / path for path in train.filepath])
        train["day_cluster"] = AgglomerativeClustering(n_clusters=40).fit_predict(features)
        folds = balanced_folds(train, data["n_splits"], cfg["seed"])
        folds.to_csv(locked, index=False)

    counts = pd.crosstab(folds.fold, folds.label)
    if (
        set(counts.index) != set(range(data["n_splits"])) or set(counts.columns) != set(range(7))
        or counts.min().min() == 0 or folds.isna().any().any()
        or folds.groupby("day_cluster").fold.nunique().max() != 1
    ):
        raise ValueError("Invalid fold coverage or group overlap")
    output = Path(cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    test.to_csv(data["test_csv"], index=False)
    folds.drop(columns="fold").to_csv(data["train_csv"], index=False)
    (output / "folds.csv").write_bytes(locked.read_bytes())
    print(counts)


if __name__ == "__main__":
    main()
