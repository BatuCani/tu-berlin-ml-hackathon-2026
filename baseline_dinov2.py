"""Fast <30-min first submission: frozen DINOv2 (Radial Pooling) + concentric sky-physics features -> LogReg."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from dataset import SkyCloudDataset, load_labeled_folds, prepare_sky_images, read_manifest, write_submission
from fisheye import extract_vit_radial_features, sky_physics_matrix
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
    cfg = model.pretrained_cfg
    ds = SkyCloudDataset(paths, labels=None, img_size=img_size, is_train=False, mean=cfg["mean"], std=cfg["std"])
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    vis_feats = []
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.inference_mode():
        for batch, (xb, _) in enumerate(dl):
            if batch % 10 == 0:
                print(f"[{device}] batch {batch + 1}/{len(dl)}", flush=True)
            xb = xb.to(device=device, dtype=next(model.parameters()).dtype)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                f = extract_vit_radial_features(model, xb)
            vis_feats.append(f.float().cpu().numpy())
    return np.concatenate(vis_feats, axis=0)


def fit_probe(x: np.ndarray, y: np.ndarray):
    regularization = {"alpha": 2.0} if "alpha" in LogisticRegression().get_params() else {"C": 0.5}
    base = LogisticRegression(max_iter=1000, **regularization)
    return make_pipeline(StandardScaler(), OneVsRestClassifier(base) if y.ndim == 2 else base).fit(x, y)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--backbone", type=str, default="vit_small_patch14_reg4_dinov2.lvd142m")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--run-name", default="baseline_dinov2")
    parser.add_argument("--no-pretrained", action="store_true", help="Offline dummy smoke-test mode")
    args = parser.parse_args()
    name = args.run_name

    cfg = yaml.safe_load(args.config.read_text())
    data_cfg = cfg["data"]
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, classes, y = load_labeled_folds(cfg)
    test_df = read_manifest(data_cfg["test_csv"], data_cfg)
    train_paths, test_paths = prepare_sky_images(cfg, train_df, test_df, args.img_size)

    device = select_device()
    model_kwargs = {"pretrained": not args.no_pretrained, "num_classes": 0}
    if args.backbone.startswith("vit_"):
        model_kwargs["img_size"] = args.img_size
    model = timm.create_model(args.backbone, **model_kwargs).to(device).eval()
    paths = train_paths + test_paths
    batch_size = cfg["train"]["batch_size"]
    if device.type == "mps":
        model.half()
        batch_size = min(batch_size, 8)
    with ThreadPoolExecutor(max_workers=1) as pool:
        physics = pool.submit(sky_physics_matrix, paths)
        vision = extract_features(model, paths, args.img_size, batch_size, device)
    if not np.isfinite(vision).all():
        raise ValueError(f"Non-finite features for {name}")
    features = np.column_stack([vision, physics.result()])
    x_train, x_test = np.split(features, [len(train_df)])
    np.save(out_dir / f"features_{name}.npy", x_train)

    n_classes = len(classes)
    oof_logits = np.zeros((len(train_df), n_classes), dtype=np.float32)
    test_logits = np.zeros((len(test_df), n_classes), dtype=np.float32)

    folds = sorted(train_df["fold"].unique().tolist())
    for fold in folds:
        tr_idx = train_df["fold"].values != fold
        va_idx = train_df["fold"].values == fold

        clf = fit_probe(x_train[tr_idx], y[tr_idx])
        oof_logits[va_idx] = clf.decision_function(x_train[va_idx]).astype(np.float32)
        test_logits += clf.decision_function(x_test).astype(np.float32) / len(folds)

    score = compute_metric(y, oof_logits, cfg["metric"])
    print(f"[baseline_dinov2] backbone={args.backbone} grouped_OOF_{cfg['metric']}={score:.8f}")

    np.save(out_dir / f"oof_{name}.npy", oof_logits)
    np.save(out_dir / f"test_{name}.npy", test_logits)
    (out_dir / "classes.json").write_text(json.dumps(classes, indent=2))

    # Write instant first submission
    sub = pd.DataFrame({data_cfg["id_col"]: test_df[data_cfg["id_col"]]})
    if cfg["task"] == "multilabel":
        probs = 1.0 / (1.0 + np.exp(-test_logits))
        for i, c in enumerate(classes):
            sub[c] = (probs[:, i] >= 0.5).astype(int)
    else:
        sub[data_cfg["label_col"]] = [classes[i] for i in np.argmax(test_logits, axis=1)]
    suffix = "baseline" if name == "baseline_dinov2" else name
    sub_path = out_dir / f"submission_{suffix}.csv"
    write_submission(sub, test_df, cfg, sub_path)
    print(f"[baseline_dinov2] saved {sub_path} ({len(sub)} rows)")


if __name__ == "__main__":
    main()
