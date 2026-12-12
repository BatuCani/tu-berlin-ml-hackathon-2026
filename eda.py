"""13:35 Rapid EDA & Leakage Diagnostic: circle FOV, bit-depth, class balance, adversarial shift, and Random vs Day CV."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import load_labeled_folds, read_manifest
from fisheye import detect_fisheye_circle, global_hdr_p99, sky_physics_matrix, sky_rgb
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

    train_df, classes, y = load_labeled_folds(cfg)
    test_df = read_manifest(dcfg["test_csv"], dcfg)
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
    hdr_p99 = global_hdr_p99(train_paths + test_paths)
    if hdr_p99 is not None:
        print(f"[eda] HDR log tone mapping with global p99={hdr_p99:.4g}")

    # 2. Fisheye circle detection + diagnostic overlay
    circle = detect_fisheye_circle(train_paths, hdr_p99=hdr_p99)
    print(f"[eda] detected fisheye circle: cx={circle.cx:.1f} cy={circle.cy:.1f} R={circle.radius:.1f}")

    with Image.open(train_paths[0]) as im:
        sample_im = sky_rgb(im, hdr_p99)
    fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=200)
    ax.imshow(sample_im)
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(circle.cx + circle.radius * np.cos(theta), circle.cy + circle.radius * np.sin(theta), "r--", lw=1.5, label="Sky boundary")
    ax.plot(circle.cx + 0.55 * circle.radius * np.cos(theta), circle.cy + 0.55 * circle.radius * np.sin(theta), "c:", lw=1.5, label="Zenith (0.55 R)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncol=2, frameon=False, fontsize=8)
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
    x_tr = sky_physics_matrix(train_paths, hdr_p99)
    x_te = sky_physics_matrix(test_paths, hdr_p99)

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

    if cfg["task"] == "multiclass":
        n_cls = len(classes)

        # Random CV
        oof_rand = np.zeros((len(y), n_cls))
        for tr_i, va_i in StratifiedKFold(n_splits=train_df["fold"].nunique(), shuffle=True, random_state=42).split(x_tr, y):
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
            clf.fit(x_tr[tr_i], y[tr_i])
            oof_rand[va_i] = clf.decision_function(x_tr[va_i])

        # Day-grouped CV
        oof_grp = np.zeros((len(y), n_cls))
        for f in sorted(train_df["fold"].unique()):
            tr_i = train_df["fold"].values != f
            va_i = train_df["fold"].values == f
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
            clf.fit(x_tr[tr_i], y[tr_i])
            oof_grp[va_i] = clf.decision_function(x_tr[va_i])

        s_rand = compute_metric(y, oof_rand, cfg["metric"])
        s_grp = compute_metric(y, oof_grp, cfg["metric"])
        print(f"[eda] HONESTY GAP ({cfg['metric']}): random_CV={s_rand:.4f} vs grouped_CV={s_grp:.4f}")

        fig, ax = plt.subplots(figsize=(5.8, 3.6), dpi=300)
        bars = ax.bar(["Random split", "Held-out episodes"], [s_rand, s_grp], color=["#d9534f", "#1f6feb"], width=0.5)
        for b, val in zip(bars, [s_rand, s_grp]):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", fontweight="bold", fontsize=11)
        ax.set_ylim(0, min(1.12, max(s_rand, s_grp) + 0.14))
        ax.set_ylabel("Macro-F1" if cfg["metric"] == "macro_f1" else cfg["metric"])
        ax.set_title(f"Sky physics probe · {train_df.fold.nunique()}-fold validation", pad=12)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(fig_dir / "cv_honesty_gap.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
