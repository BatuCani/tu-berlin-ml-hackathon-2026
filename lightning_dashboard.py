"""LightningChart Python GPU-accelerated telemetry dashboard for TU Berlin All-Sky Cloud Classification.

Usage:
    export LIGHTNINGCHART_KEY="<your-hackathon-license-key>"
    python lightning_dashboard.py --save work/runs/pitch_figs/lightning_telemetry_dashboard.png
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import lightningchart as lc
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score


def compute_radial_nrbr_curves(
    folds_df: pd.DataFrame,
    img_dir: Path,
    n_classes: int,
    max_per_class: int = 80,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Compute mean Normalized Red-Blue Ratio (NRBR) vs. zenith angle (0-90 deg) per cloud class."""
    bins = np.linspace(0.0, 0.95, 19)
    angles_deg = 0.5 * (bins[:-1] + bins[1:]) * 90.0
    curves: dict[int, np.ndarray] = {}

    for c in range(n_classes):
        sub = folds_df[folds_df["label"].astype(int) == c].head(max_per_class)
        rows = []
        for rel in sub["filepath"]:
            with Image.open(img_dir / rel) as im:
                rgba = np.asarray(im.convert("RGBA"), dtype=np.float32)
            rgb = rgba[:, :, :3] / 255.0
            alpha_ok = rgba[:, :, 3] > 0
            h, w, _ = rgb.shape
            cy = (np.arange(h, dtype=np.float32) + 0.5) / (h / 2.0) - 1.0
            cx = (np.arange(w, dtype=np.float32) + 0.5) / (w / 2.0) - 1.0
            yy, xx = np.meshgrid(cy, cx, indexing="ij")
            rr = np.hypot(xx, yy)
            nrbr = (rgb[:, :, 0] - rgb[:, :, 2]) / (rgb[:, :, 0] + rgb[:, :, 2] + 1e-6)
            ring_vals = []
            for i in range(len(angles_deg)):
                m = alpha_ok & (rr >= bins[i]) & (rr < bins[i + 1])
                ring_vals.append(float(nrbr[m].mean()) if np.any(m) else 0.0)
            rows.append(ring_vals)
        if rows:
            curves[c] = np.mean(rows, axis=0)
    return angles_deg, curves


def build_dashboard(repo_root: Path, save_path: Path | None, live: bool) -> None:
    license_key = os.environ.get("LIGHTNINGCHART_KEY", "").strip()
    if not license_key:
        raise SystemExit(
            "Set LIGHTNINGCHART_KEY in your environment first (from the hackathon Coupons tab); never hardcode keys."
        )
    lc.set_license(license_key)

    classes = json.loads((repo_root / "data/classes.json").read_text())
    folds_df = pd.read_csv(repo_root / "work/runs/folds.csv")
    y_true = folds_df["label"].astype(int).values

    # Load best available OOF logits (prefer H100 ensemble -> ConvNeXt-L -> Frozen Trio)
    oof_candidates = [
        ("H100 Ensemble", repo_root / "work/runs/oof_ensemble.npy"),
        ("H100 ConvNeXt-L", repo_root / "work/runs/oof_h100_convnext_large.npy"),
        ("Frozen Trio", repo_root / "work/runs/oof_frozen_ensemble.npy"),
    ]
    best_name, best_oof = next(((n, np.load(p)) for n, p in oof_candidates if p.exists()), (None, None))
    if best_oof is None:
        raise SystemExit("No OOF predictions found in work/runs/. Run baseline_dinov2.py or train.py first.")

    y_pred = np.argmax(best_oof, axis=1)
    per_class_f1 = f1_score(y_true, y_pred, labels=list(range(len(classes))), average=None, zero_division=0)
    macro_f1 = float(np.mean(per_class_f1))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))), normalize="true")

    angles_deg, nrbr_curves = compute_radial_nrbr_curves(folds_df, repo_root / "data", len(classes))

    dashboard = lc.Dashboard(columns=2, rows=2, theme=lc.Themes.White)

    # Panel 1 (0, 0): Radial Atmospheric Optics — NRBR vs. Zenith Angle
    xy = dashboard.ChartXY(column_index=0, row_index=0, title="Radial Atmospheric Optics: NRBR vs. Zenith Angle (TU Berlin)")
    xy.get_default_x_axis().set_title("Zenith Angle (deg)")
    xy.get_default_y_axis().set_title("Mean NRBR = (R - B) / (R + B)")
    legend = xy.add_legend()
    for c, curve in nrbr_curves.items():
        series = xy.add_line_series().set_name(f"{c}: {classes[c]}")
        series.add(angles_deg.tolist(), curve.tolist())
        legend.add(series)

    # Panel 2 (1, 0): Per-Class F1 Bar Chart
    bar = dashboard.BarChart(
        column_index=1,
        row_index=0,
        title=f"Per-Class OOF F1 ({best_name}: Macro-F1 = {macro_f1:.2%})",
    )
    bar.set_data([{"category": f"{i}: {classes[i][:14]}", "value": round(float(per_class_f1[i]) * 100.0, 2)} for i in range(len(classes))])

    # Panel 3 (0..1, 1): Normalized 7x7 Confusion Matrix Heatmap
    hm_chart = dashboard.ChartXY(
        column_index=0,
        row_index=1,
        column_span=2,
        title="Normalized 7-Class OOF Confusion Matrix (40 Visual Weather Episodes)",
    )
    hm_chart.get_default_x_axis().set_title("Predicted Class (0-6)")
    hm_chart.get_default_y_axis().set_title("True Class (0-6)")
    heatmap = hm_chart.add_heatmap_grid_series(columns=len(classes), rows=len(classes))
    heatmap.set_start(x=0, y=0).set_step(x=1, y=1)
    heatmap.invalidate_intensity_values(cm.tolist())
    heatmap.set_palette_colors(
        steps=[
            {"value": 0.0, "color": lc.Color(248, 250, 252)},
            {"value": 0.5, "color": lc.Color(56, 189, 248)},
            {"value": 1.0, "color": lc.Color(2, 132, 199)},
        ],
        look_up_property="value",
        percentage_values=False,
    )

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        dashboard.save_to_file(str(save_path))
        print(f"[lightning_dashboard] saved GPU-rendered dashboard to {save_path}")
    if live or save_path is None:
        dashboard.open(live=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", type=Path, default=None, help="Optional PNG output path")
    parser.add_argument("--live", action="store_true", help="Open interactive LightningChart window")
    args = parser.parse_args()
    build_dashboard(Path(__file__).resolve().parent, args.save, args.live)


if __name__ == "__main__":
    main()
