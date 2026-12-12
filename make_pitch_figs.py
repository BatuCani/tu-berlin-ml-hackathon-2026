"""Auto-generate 300-DPI scientific pitch figures from saved OOF predictions and sky images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image
from scipy.special import softmax
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from dataset import prepare_sky_images, read_manifest
from metrics import compute_metric, fit_temperature


def plot_nrbr_vs_zenith(paths: list[Path], y: np.ndarray, classes: list[str], out_path: Path) -> None:
    """Plot mean Normalized Red-Blue Ratio (NRBR) vs normalized zenith radius r/R per cloud class."""
    bins = np.linspace(0.0, 0.95, 16)
    centers = 0.5 * (bins[:-1] + bins[1:])
    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=300)

    for i, cls in enumerate(classes):
        curves = []
        for idx in np.flatnonzero(y == i)[:80]:
            with Image.open(paths[idx]) as image:
                arr = np.asarray(image, dtype=np.float32) / 255.0
            h, w, _ = arr.shape
            cy = (np.arange(h) + 0.5) / (h / 2.0) - 1.0
            cx = (np.arange(w) + 0.5) / (w / 2.0) - 1.0
            yy, xx = np.meshgrid(cy, cx, indexing="ij")
            rr = np.hypot(xx, yy)
            nrbr = (arr[:, :, 0] - arr[:, :, 2]) / (arr[:, :, 0] + arr[:, :, 2] + 1e-6)
            ring_means = [float(nrbr[(rr >= bins[i]) & (rr < bins[i + 1])].mean()) for i in range(len(centers))]
            curves.append(ring_means)
        if curves:
            mean_curve = np.mean(curves, axis=0)
            ax.plot(centers * 90.0, mean_curve, linewidth=2.2, label=cls)

    ax.set_xlabel("Zenith Angle (deg)")
    ax.set_ylabel("Mean NRBR = (R - B) / (R + B)")
    ax.set_title("Radial Atmospheric Optics Signature by Cloud Class")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_confusion_matrix(y_true: np.ndarray, preds: np.ndarray, classes: list[str], out_path: Path) -> None:
    cm = confusion_matrix(y_true, preds, normalize="true")
    fig, ax = plt.subplots(figsize=(5.5, 5.0), dpi=300)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
    ax.set_title("Normalized Confusion Matrix (Day-Grouped OOF)")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_reliability(y_true: np.ndarray, raw_logits: np.ndarray, out_path: Path) -> None:
    temp = fit_temperature(y_true, raw_logits)
    fig, ax = plt.subplots(figsize=(5.0, 4.5), dpi=300)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")

    for label, logits in [("Before Temp Scaling", raw_logits), (f"After Temp Scaling (T={temp:.2f})", raw_logits / temp)]:
        probs = softmax(logits, axis=1)
        conf = probs.max(axis=1)
        acc = (probs.argmax(axis=1) == y_true).astype(float)
        bins = np.linspace(0.0, 1.0, 9)
        xs, ys = [], []
        for i in range(len(bins) - 1):
            m = (conf >= bins[i]) & (conf < bins[i + 1])
            if m.sum() > 0:
                xs.append(conf[m].mean())
                ys.append(acc[m].mean())
        ax.plot(xs, ys, marker="o", linewidth=2.0, label=label)

    ax.set_xlabel("Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Reliability Diagram (Day-Grouped OOF)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_failures(
    paths: list[Path], y: np.ndarray, logits: np.ndarray, classes: list[str], out_path: Path
) -> None:
    preds = logits.argmax(axis=1)
    confidence = softmax(logits, axis=1).max(axis=1)
    wrong = np.flatnonzero(preds != y)
    top = wrong[np.argsort(-confidence[wrong])[:9]]
    cols = min(3, max(1, len(top)))
    rows = max(1, (len(top) + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.8 * rows), dpi=300, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, top):
        with Image.open(paths[i]) as im:
            sky = ax.imshow(im)
        sky.set_clip_path(plt.Circle((0.5, 0.5), 0.5, transform=ax.transAxes))
        ax.set_title(f"True {classes[y[i]]}    Pred {classes[preds[i]]}    {confidence[i]:.1%}", fontsize=10)
    if not len(top):
        fig.text(0.5, 0.5, "No OOF errors", ha="center", va="center")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--oof", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    dcfg = cfg["data"]
    out_dir = Path(cfg["output_dir"])
    fig_dir = out_dir / "pitch_figs"
    fig_dir.mkdir(parents=True, exist_ok=True)

    folds_df = read_manifest(out_dir / "folds.csv", dcfg)
    classes = json.loads((out_dir / "classes.json").read_text())
    oof_path = args.oof or (out_dir / "oof_ensemble.npy")
    oof_logits = np.load(oof_path)

    if cfg["task"] == "multiclass":
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        y = folds_df[dcfg["label_col"]].astype(str).map(cls_to_idx).values
        preds = np.argmax(oof_logits, axis=1)
        score = compute_metric(y, oof_logits, cfg["metric"])
        print(f"[pitch_figs] OOF {cfg['metric']}={score:.4f}")
        plot_confusion_matrix(y, preds, classes, fig_dir / "confusion_matrix.png")
        plot_reliability(y, oof_logits, fig_dir / "reliability_diagram.png")
        test_df = read_manifest(dcfg["test_csv"], dcfg)
        paths, _ = prepare_sky_images(cfg, folds_df, test_df, cfg["train"]["img_size"])
        plot_nrbr_vs_zenith(paths, y, classes, fig_dir / "nrbr_vs_zenith.png")
        plot_failures(paths, y, oof_logits, classes, fig_dir / "failure_gallery.png")
        print(f"[pitch_figs] saved 300-DPI figures in {fig_dir}")


if __name__ == "__main__":
    main()
