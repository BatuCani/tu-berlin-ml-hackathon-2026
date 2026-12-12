"""13:35 Rapid EDA & Leakage Diagnostic: circle FOV, bit-depth, class balance, adversarial shift, and Random vs Day CV."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import make_grouped_folds
from fisheye import detect_fisheye_circle, extract_sky_physics_features
from metrics import compute_metric


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    dcfg = cfg["data"]
    out_dir = Path(cfg["output_dir"])
    fig_dir = out_dir / "pitch_figs"
    fig_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(dcfg["train_csv"])
    test_df = pd.read_csv(dcfg["test_csv"])
    img_root = Path(dcfg["image_dir"])

    train_paths = [img_root / p for p in train_df[dcfg["path_col"]]]
    test_paths = [img_root / p for p in test_df[dcfg["path_col"]]]

    # 1. Image format, resolution, bit-depth, and corrupt check
    modes, sizes, corrupt = set(), set(), 0
    for p in train_paths[:200]:
        try:
            with Image.open(p) as im:
                modes.add(im.mode)
                sizes.add(im.size)
        except Exception:
            corrupt += 1

    print(f"[eda] train={len(train_df)} test={len(test_df)} modes={sorted(modes)} sizes={sorted(sizes)[:5]} corrupt_in_200={corrupt}")
    if any(m in ("I;16", "I", "F") for m in modes):
        print("[eda] WARNING: 16-bit/float HDR images detected! Apply ONE global monotone log/gamma curve, never per-image min-max.")

    # 2. Fisheye circle detection + diagnostic overlay
    circle = detect_fisheye_circle(train_paths, sample_size=min(200, len(train_paths)))
    print(f"[eda] detected fisheye circle: cx={circle.cx:.1f} cy={circle.cy:.1f} R={circle.radius:.1f}")

    sample_im = np.asarray(Image.open(train_paths[0]).convert("RGB"))
    fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=200)
    ax.imshow(sample_im)
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(circle.cx + circle.radius * np.cos(theta), circle.cy + circle.radius * np.sin(theta), "r--", lw=1.5, label="1.0 R")
    ax.plot(circle.cx + 0.55 * circle.radius * np.cos(theta), circle.cy + 0.55 * circle.radius * np.sin(theta), "c:", lw=1.5, label="0.55 R (Zenith)")
    ax.legend(loc="upper right", fontsize=8)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_circle_check.png")
    plt.close(fig)

    # 3. Class distribution & group counts
    label_col = dcfg["label_col"]
    group_col = dcfg["group_col"]
    if cfg["task"] == "multiclass":
        print("[eda] class distribution:")
        print(train_df[label_col].value_counts().to_string())
    if group_col in train_df.columns:
        print(f"[eda] unique '{group_col}' groups: train={train_df[group_col].nunique()}", end="")
        if group_col in test_df.columns:
            overlap = set(train_df[group_col].astype(str)) & set(test_df[group_col].astype(str))
            print(f" test={test_df[group_col].nunique()} overlap={len(overlap)}")
        else:
            print("")

    # 4. Fast sky-physics features for adversarial train-vs-test shift + Honesty Gap check
    n_tr_sub = min(len(train_paths), 400)
    n_te_sub = min(len(test_paths), 400)
    x_tr = np.stack([extract_sky_physics_features(Image.open(p)) for p in train_paths[:n_tr_sub]], axis=0)
    x_te = np.stack([extract_sky_physics_features(Image.open(p)) for p in test_paths[:n_te_sub]], axis=0)

    x_adv = np.vstack([x_tr, x_te])
    y_adv = np.array([0] * len(x_tr) + [1] * len(x_te))
    skf_adv = StratifiedKFold(n_splits=min(5, len(x_te)), shuffle=True, random_state=42)
    adv_preds = np.zeros(len(y_adv))
    for tr_i, va_i in skf_adv.split(x_adv, y_adv):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        clf.fit(x_adv[tr_i], y_adv[tr_i])
        adv_preds[va_i] = clf.predict_proba(x_adv[va_i])[:, 1]
    adv_auc = roc_auc_score(y_adv, adv_preds)
    print(f"[eda] adversarial train-vs-test AUC (sky physics) = {adv_auc:.3f} (>0.80 = strong regime/season shift)")

    # 5. Lock day-grouped folds.csv & measure Honesty Gap (Random CV vs Day-Grouped CV) on multiclass
    folds_df = make_grouped_folds(
        train_df,
        label_col=label_col if cfg["task"] == "multiclass" else [c.strip() for c in label_col.split(",")],
        group_col=group_col,
        n_splits=int(dcfg["n_splits"]),
        seed=int(cfg["seed"]),
    )
    folds_df.to_csv(out_dir / "folds.csv", index=False)
    print(f"[eda] locked {out_dir / 'folds.csv'} ({folds_df['fold'].nunique()} folds)")

    if cfg["task"] == "multiclass" and len(train_df) == n_tr_sub:
        classes = sorted(train_df[label_col].astype(str).unique().tolist())
        y = train_df[label_col].astype(str).map({c: i for i, c in enumerate(classes)}).values
        n_cls = len(classes)

        # Random CV
        oof_rand = np.zeros((len(y), n_cls))
        for tr_i, va_i in StratifiedKFold(n_splits=min(5, len(y) // n_cls), shuffle=True, random_state=42).split(x_tr, y):
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
            clf.fit(x_tr[tr_i], y[tr_i])
            oof_rand[va_i] = clf.decision_function(x_tr[va_i])

        # Day-grouped CV
        oof_grp = np.zeros((len(y), n_cls))
        for f in sorted(folds_df["fold"].unique()):
            tr_i = folds_df["fold"].values != f
            va_i = folds_df["fold"].values == f
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
            clf.fit(x_tr[tr_i], y[tr_i])
            oof_grp[va_i] = clf.decision_function(x_tr[va_i])

        s_rand = compute_metric(y, oof_rand, cfg["metric"])
        s_grp = compute_metric(y, oof_grp, cfg["metric"])
        print(f"[eda] HONESTY GAP ({cfg['metric']}): random_CV={s_rand:.4f} vs day_grouped_CV={s_grp:.4f}")

        fig, ax = plt.subplots(figsize=(5.0, 3.6), dpi=300)
        bars = ax.bar(["Random Split\n(Temporal Leakage)", "Day-Grouped CV\n(Unseen Days)"], [s_rand, s_grp], color=["#d9534f", "#1f6feb"], width=0.5)
        for b, val in zip(bars, [s_rand, s_grp]):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", fontweight="bold", fontsize=11)
        ax.set_ylim(0, min(1.12, max(s_rand, s_grp) + 0.14))
        ax.set_ylabel(cfg["metric"])
        ax.set_title("The Honesty Gap: Random vs Day-Grouped Validation")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(fig_dir / "cv_honesty_gap.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
