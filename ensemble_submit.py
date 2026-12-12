"""OOF-validated ensembling, temperature scaling, metric post-processing, and submission generator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import expit, softmax

from metrics import (
    compute_metric,
    fit_balanced_acc_tau,
    fit_macro_f1_biases,
    fit_multilabel_thresholds,
    fit_temperature,
    is_higher_better,
    optimize_ensemble_weights,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--runs", type=str, required=True, help="Comma-separated run names, e.g. baseline_dinov2,convnext_small")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    dcfg = cfg["data"]
    out_dir = Path(cfg["output_dir"])

    folds_df = pd.read_csv(out_dir / "folds.csv")
    test_df = pd.read_csv(dcfg["test_csv"])
    classes = json.loads((out_dir / "classes.json").read_text())
    metric = cfg["metric"]
    task = cfg["task"]

    if task == "multilabel":
        y = folds_df[classes].values.astype(int)
    else:
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        y = folds_df[dcfg["label_col"]].astype(str).map(cls_to_idx).values

    run_names = [r.strip() for r in args.runs.split(",") if r.strip()]
    oofs, tests = [], []
    for name in run_names:
        oof = np.load(out_dir / f"oof_{name}.npy")
        tst = np.load(out_dir / f"test_{name}.npy")
        raw_s = compute_metric(y, oof, metric)
        if task == "multiclass":
            temp = fit_temperature(y, oof)
            oof = oof / temp
            tst = tst / temp
            print(f"[ensemble] {name}: raw_{metric}={raw_s:.4f} (T={temp:.3f})")
        else:
            print(f"[ensemble] {name}: raw_{metric}={raw_s:.4f}")
        oofs.append(oof)
        tests.append(tst)

    weights = optimize_ensemble_weights(y, oofs, metric)
    blend_oof = sum(w * arr for w, arr in zip(weights, oofs))
    blend_test = sum(w * arr for w, arr in zip(weights, tests))
    blend_score = compute_metric(y, blend_oof, metric)
    print(f"[ensemble] weights={dict(zip(run_names, [round(float(w), 3) for w in weights]))} blend_{metric}={blend_score:.4f}")

    # Nested-OOF validation of metric-specific post-processing
    folds = sorted(folds_df["fold"].unique().tolist())
    nested_preds_oof = np.zeros_like(blend_oof)
    higher = is_higher_better(metric)

    final_test_logits = blend_test.copy()
    thresholds = None

    if metric == "macro_f1" and task == "multiclass":
        for f in folds:
            tr = folds_df["fold"].values != f
            va = folds_df["fold"].values == f
            b = fit_macro_f1_biases(y[tr], blend_oof[tr])
            nested_preds_oof[va] = blend_oof[va] + b[None, :]
        nested_score = compute_metric(y, nested_preds_oof, metric)
        print(f"[postproc] macro_f1 nested_OOF={nested_score:.4f} vs raw_blend={blend_score:.4f}")
        if nested_score > blend_score + 1e-4:
            biases = fit_macro_f1_biases(y, blend_oof)
            final_test_logits = blend_test + biases[None, :]
            print(f"[postproc] KEPT macro_f1 biases={np.round(biases, 3).tolist()}")
        else:
            print("[postproc] SKIPPED macro_f1 biases (did not beat nested OOF)")

    elif metric == "balanced_acc" and task == "multiclass":
        for f in folds:
            tr = folds_df["fold"].values != f
            va = folds_df["fold"].values == f
            tau, log_prior = fit_balanced_acc_tau(y[tr], blend_oof[tr])
            nested_preds_oof[va] = blend_oof[va] - tau * log_prior[None, :]
        nested_score = compute_metric(y, nested_preds_oof, metric)
        print(f"[postproc] balanced_acc nested_OOF={nested_score:.4f} vs raw_blend={blend_score:.4f}")
        if nested_score > blend_score + 1e-4:
            tau, log_prior = fit_balanced_acc_tau(y, blend_oof)
            final_test_logits = blend_test - tau * log_prior[None, :]
            print(f"[postproc] KEPT Menon prior adjustment tau={tau:.2f}")

    elif metric == "multilabel_f1":
        thresholds = fit_multilabel_thresholds(y, blend_oof)
        print(f"[postproc] multilabel thresholds={np.round(thresholds, 3).tolist()}")

    # Save blended OOF for pitch figures
    np.save(out_dir / "oof_ensemble.npy", blend_oof)
    np.save(out_dir / "test_ensemble.npy", final_test_logits)

    # Build submission with strict sanity checks
    sub = pd.DataFrame({dcfg["id_col"]: test_df[dcfg["id_col"]]})
    if task == "multilabel":
        probs = expit(final_test_logits)
        thr = thresholds if thresholds is not None else np.full(len(classes), 0.5)
        for i, c in enumerate(classes):
            sub[c] = (probs[:, i] >= thr[i]).astype(int)
    elif metric == "logloss":
        probs = softmax(final_test_logits, axis=1)
        probs = np.clip(probs, 1e-5, 1.0 - 1e-5)
        probs = probs / probs.sum(axis=1, keepdims=True)
        for i, c in enumerate(classes):
            sub[c] = probs[:, i]
    else:
        sub[dcfg["label_col"]] = [classes[i] for i in np.argmax(final_test_logits, axis=1)]

    assert len(sub) == len(test_df), "Row count mismatch!"
    assert not sub.isna().any().any(), "NaNs found in submission!"
    assert (sub[dcfg["id_col"]].values == test_df[dcfg["id_col"]].values).all(), "ID order mismatch!"

    sub_path = args.out or (out_dir / "submission_ensemble.csv")
    sub.to_csv(sub_path, index=False)
    print(f"[ensemble] wrote verified submission: {sub_path} ({len(sub)} rows)")
    if task == "multiclass" and metric != "logloss":
        print("[ensemble] predicted class distribution:")
        print(sub[dcfg["label_col"]].value_counts().to_string())


if __name__ == "__main__":
    main()
