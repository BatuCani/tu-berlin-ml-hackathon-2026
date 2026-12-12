"""Fast <30-min first submission: frozen DINOv2 (Radial Pooling) + concentric sky-physics features -> LogReg."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import yaml
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from dataset import SkyCloudDataset, make_grouped_folds, prepare_cropped_cache
from fisheye import extract_sky_physics_features, extract_vit_radial_features
from metrics import compute_metric


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def extract_features(
    model: torch.nn.Module,
    paths: list[Path],
    img_size: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    ds = SkyCloudDataset(paths, labels=None, img_size=img_size, is_train=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    vis_feats = []
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.inference_mode():
        for xb, _ in dl:
            xb = xb.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                f = extract_vit_radial_features(model, xb)
            vis_feats.append(f.float().cpu().numpy())
    vis = np.concatenate(vis_feats, axis=0)

    phys = np.stack([extract_sky_physics_features(Image.open(p)) for p in paths], axis=0)
    return np.concatenate([vis, phys], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--backbone", type=str, default="vit_small_patch14_reg4_dinov2.lvd142m")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--no-pretrained", action="store_true", help="Offline dummy smoke-test mode")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    data_cfg = cfg["data"]
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(data_cfg["train_csv"])
    test_df = pd.read_csv(data_cfg["test_csv"])
    img_root = Path(data_cfg["image_dir"])

    label_col = data_cfg["label_col"]
    if cfg["task"] == "multilabel":
        label_cols = label_col if isinstance(label_col, list) else [c.strip() for c in label_col.split(",")]
        classes = label_cols
        y = train_df[label_cols].values.astype(int)
    else:
        classes = sorted(train_df[label_col].astype(str).unique().tolist())
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        y = train_df[label_col].astype(str).map(cls_to_idx).values

    folds_path = out_dir / "folds.csv"
    if folds_path.exists():
        train_df = pd.read_csv(folds_path)
    else:
        train_df = make_grouped_folds(
            train_df,
            label_col=classes if cfg["task"] == "multilabel" else label_col,
            group_col=data_cfg["group_col"],
            n_splits=data_cfg["n_splits"],
            seed=cfg["seed"],
        )
        train_df.to_csv(folds_path, index=False)

    train_raw = [img_root / p for p in train_df[data_cfg["path_col"]]]
    test_raw = [img_root / p for p in test_df[data_cfg["path_col"]]]

    cache_dir = Path(data_cfg["cache_dir"])
    train_paths, circle = prepare_cropped_cache(
        train_raw,
        cache_dir,
        img_size=args.img_size,
        radius_scale=cfg["fisheye"]["fov_radius_scale"],
        fill_mode=cfg["fisheye"]["fill_mode"],
    )
    test_paths, _ = prepare_cropped_cache(
        test_raw,
        cache_dir,
        img_size=args.img_size,
        circle=circle,
        radius_scale=cfg["fisheye"]["fov_radius_scale"],
        fill_mode=cfg["fisheye"]["fill_mode"],
    )

    device = select_device()
    model_kwargs = {"pretrained": not args.no_pretrained, "num_classes": 0}
    try:
        model = timm.create_model(args.backbone, img_size=args.img_size, **model_kwargs)
    except TypeError:
        model = timm.create_model(args.backbone, **model_kwargs)
    model.to(device).eval()

    x_train = extract_features(model, train_paths, args.img_size, cfg["train"]["batch_size"], device)
    x_test = extract_features(model, test_paths, args.img_size, cfg["train"]["batch_size"], device)

    n_classes = len(classes)
    oof_logits = np.zeros((len(train_df), n_classes), dtype=np.float32)
    test_logits = np.zeros((len(test_df), n_classes), dtype=np.float32)

    folds = sorted(train_df["fold"].unique().tolist())
    for fold in folds:
        tr_idx = train_df["fold"].values != fold
        va_idx = train_df["fold"].values == fold

        base_clf = LogisticRegression(C=0.5, max_iter=1000)
        clf = make_pipeline(StandardScaler(), OneVsRestClassifier(base_clf) if cfg["task"] == "multilabel" else base_clf)
        clf.fit(x_train[tr_idx], y[tr_idx])

        oof_logits[va_idx] = clf.decision_function(x_train[va_idx]).astype(np.float32)
        test_logits += clf.decision_function(x_test).astype(np.float32) / len(folds)

    score = compute_metric(y, oof_logits, cfg["metric"])
    print(f"[baseline_dinov2] backbone={args.backbone} grouped_OOF_{cfg['metric']}={score:.4f}")

    np.save(out_dir / "oof_baseline_dinov2.npy", oof_logits)
    np.save(out_dir / "test_baseline_dinov2.npy", test_logits)
    (out_dir / "classes.json").write_text(json.dumps(classes, indent=2))

    # Write instant first submission
    sub = pd.DataFrame({data_cfg["id_col"]: test_df[data_cfg["id_col"]]})
    if cfg["task"] == "multilabel":
        probs = 1.0 / (1.0 + np.exp(-test_logits))
        for i, c in enumerate(classes):
            sub[c] = (probs[:, i] >= 0.5).astype(int)
    else:
        sub[data_cfg["label_col"]] = [classes[i] for i in np.argmax(test_logits, axis=1)]
    sub_path = out_dir / "submission_baseline.csv"
    sub.to_csv(sub_path, index=False)
    print(f"[baseline_dinov2] saved {sub_path} ({len(sub)} rows)")


if __name__ == "__main__":
    main()
