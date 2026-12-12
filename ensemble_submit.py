"""OOF-validated ensembling, temperature scaling, metric post-processing, and submission generator."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from baseline_dinov2 import fit_probe
from dataset import prepare_sky_images, read_manifest, write_submission
from fisheye import sky_physics_matrix
from metrics import (
    compute_metric,
    fit_balanced_acc_tau,
    fit_macro_f1_biases,
    fit_multilabel_thresholds,
    fit_temperature,
    is_higher_better,
    optimize_ensemble_weights,
)


def cross_fit_pairs(
    fold_ids: np.ndarray, n_classes: int, predict: Callable[[np.ndarray, np.ndarray], np.ndarray]
) -> dict[int, np.ndarray]:
    """Cross-fit each outer training set, sharing fits that exclude the same pair of folds."""
    folds = np.unique(fold_ids)
    logits = {f: np.empty((len(fold_ids), n_classes), dtype=np.float32) for f in folds}
    for a, b in combinations(folds, 2):
        va, vb = fold_ids == a, fold_ids == b
        held = va | vb
        scores = predict(~held, held)
        logits[a][vb] = scores[vb[held]]
        logits[b][va] = scores[va[held]]
    return {f: logits[f][fold_ids != f] for f in folds}


def inner_probe_logits(features: np.ndarray, y: np.ndarray, fold_ids: np.ndarray) -> dict[int, np.ndarray]:
    def predict(train, held):
        return fit_probe(features[train], y[train]).decision_function(features[held])

    return cross_fit_pairs(fold_ids, len(np.unique(y)), predict)


def calibrated_blend(logits: list[np.ndarray], weights: np.ndarray, temps: list[float]) -> np.ndarray:
    return sum(w * (x / t) for w, x, t in zip(weights, logits, temps))


def fit_level2(
    y: np.ndarray,
    oofs: list[np.ndarray],
    targets: list[np.ndarray],
    metric: str,
    physics: tuple[np.ndarray, np.ndarray] | None = None,
    equal_logits: bool = False,
    equal_weights: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, list[float]]:
    if equal_logits:
        n = len(oofs)
        return np.mean(targets, axis=0), None, np.full(n, 1 / n), [1.0] * n
    temps = [fit_temperature(y, x) if y.ndim == 1 else 1.0 for x in oofs]
    train = [x / t for x, t in zip(oofs, temps)]
    weights = np.full(len(oofs), 1 / len(oofs)) if equal_weights else optimize_ensemble_weights(y, train, metric)
    blend = calibrated_blend(targets, weights, temps)
    stacked = None
    if physics is not None:
        train_phys, predict_phys = physics
        predict = [x / t for x, t in zip(targets, temps)]
        scaler = StandardScaler().fit(train_phys)
        x = np.column_stack([*train, scaler.transform(train_phys)])
        xt = np.column_stack([*predict, scaler.transform(predict_phys)])
        clf = LogisticRegression(max_iter=1000).fit(x, y)
        probs = np.zeros_like(blend)
        probs[:, clf.classes_] = clf.predict_proba(xt)
        stacked = np.log(probs.clip(min=1e-12))
    return blend, stacked, weights, temps


def smooth_logits(logits: np.ndarray, df: pd.DataFrame, column: str, sigma: float, group: str) -> np.ndarray:
    times = df[column]
    if pd.api.types.is_numeric_dtype(times):
        minutes = times.to_numpy(dtype=float)
        days = np.floor(minutes / 1440)
    else:
        dates = pd.to_datetime(times, format="mixed", utc=True)
        minutes = (dates - dates.min()).dt.total_seconds().to_numpy() / 60
        days = dates.dt.normalize()
    if not np.isfinite(minutes).all():
        raise ValueError(f"Invalid timestamps in {column}")
    groups = [df[group] if group in df else days]
    if "fold" in df:
        groups.append(df["fold"])
    smoothed = np.empty(logits.shape, dtype=float)
    for idx in df.groupby(groups, dropna=False).indices.values():
        delta = np.subtract.outer(minutes[idx], minutes[idx]) / sigma
        weights = np.exp(-0.5 * delta**2)
        weights[np.abs(delta) > 3] = 0
        smoothed[idx] = (weights @ logits[idx]) / weights.sum(axis=1, keepdims=True)
    return smoothed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--runs", type=str, required=True, help="Comma-separated run names, e.g. baseline_dinov2,convnext_small")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--save-pseudo", type=Path)
    parser.add_argument("--pseudo-conf", type=float, default=0.95)
    parser.add_argument("--stacker-physics", action="store_true")
    parser.add_argument(
        "--nested-probes", nargs="?", const="calibrated", choices=["calibrated", "mean"],
        help="Refit frozen probes within each fold. Use mean for equal weights on raw logits.",
    )
    parser.add_argument("--equal-weights", action="store_true", help="Average temperature-calibrated logits equally")
    parser.add_argument("--temporal-col", help="ISO timestamp or numeric minutes in both manifests")
    parser.add_argument("--temporal-sigma-min", type=float, help="OOF candidate in minutes (default: try 2, 5, 10, 20)")
    args = parser.parse_args()
    if not 0 <= args.pseudo_conf <= 1:
        parser.error("--pseudo-conf must be between 0 and 1")
    if args.temporal_sigma_min is not None:
        if not args.temporal_col or not 0 < args.temporal_sigma_min < np.inf:
            parser.error("--temporal-sigma-min requires --temporal-col and a positive finite width")

    cfg = yaml.safe_load(args.config.read_text())
    dcfg = cfg["data"]
    out_dir = Path(cfg["output_dir"])

    folds_df = read_manifest(out_dir / "folds.csv", dcfg)
    test_df = read_manifest(dcfg["test_csv"], dcfg)
    classes = json.loads((out_dir / "classes.json").read_text())
    metric = cfg["metric"]
    task = cfg["task"]

    if task == "multilabel":
        if args.save_pseudo or args.stacker_physics:
            parser.error("Pseudo-labels and the physics stacker require a multiclass task")
        y = folds_df[classes].values.astype(int)
    else:
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        y = folds_df[dcfg["label_col"]].astype(str).map(cls_to_idx).values

    if args.temporal_col and (args.temporal_col not in folds_df or args.temporal_col not in test_df):
        parser.error("--temporal-col must exist in both the locked folds and test CSV")

    run_names = [r.strip() for r in args.runs.split(",") if r.strip()]
    oofs, tests = [], []
    for name in run_names:
        oof = np.load(out_dir / f"oof_{name}.npy")
        tst = np.load(out_dir / f"test_{name}.npy")
        if oof.shape != (len(y), len(classes)) or tst.shape != (len(test_df), len(classes)):
            raise ValueError(f"Unexpected logit dimensions for {name}")
        if not np.isfinite(oof).all() or not np.isfinite(tst).all():
            raise ValueError(f"Non-finite logits for {name}")
        print(f"[ensemble] {name}: raw_{metric}={compute_metric(y, oof, metric):.4f}")
        oofs.append(oof)
        tests.append(tst)

    fold_ids = folds_df["fold"].to_numpy()
    folds = np.unique(fold_ids)
    direction = 1 if is_higher_better(metric) else -1
    inner = []
    bias_train = {}
    if args.nested_probes:
        if metric != "macro_f1" or task != "multiclass" or args.stacker_physics or args.temporal_col:
            parser.error("--nested-probes requires a plain multiclass Macro-F1 blend")
        for name in run_names:
            features = np.load(out_dir / f"features_{name}.npy")
            inner.append(inner_probe_logits(features, y, fold_ids))
    if args.stacker_physics:
        train_paths, test_paths = prepare_sky_images(cfg, folds_df, test_df, cfg["train"]["img_size"])
        physics = sky_physics_matrix(train_paths)
        stacked_oof = np.empty(oofs[0].shape, dtype=float)

    # Fit every supervised level-2 transformation without the held-out days.
    blend_oof = np.empty(oofs[0].shape, dtype=float)
    for f in folds:
        tr, va = fold_ids != f, fold_ids == f
        train = [x[f] for x in inner] if inner else [x[tr] for x in oofs]
        blend_oof[va], stacked, weights, temps = fit_level2(
            y[tr], train, [x[va] for x in oofs], metric,
            (physics[tr], physics[va]) if args.stacker_physics else None,
            equal_logits=args.nested_probes == "mean", equal_weights=args.equal_weights,
        )
        if inner:
            bias_train[f] = calibrated_blend(train, weights, temps)
        if args.stacker_physics:
            stacked_oof[va] = stacked

    blend_score = compute_metric(y, blend_oof, metric)
    print(f"[ensemble] nested OOF blend_{metric}={blend_score:.4f}")
    use_stacker = False
    if args.stacker_physics:
        score = compute_metric(y, stacked_oof, metric)
        use_stacker = direction * (score - blend_score) > 1e-4
        print(f"[stacker] nested OOF {metric}={score:.4f} kept={use_stacker}")
        if use_stacker:
            blend_oof, blend_score = stacked_oof, score

    blend_test, stacked, weights, temps = fit_level2(
        y, oofs, tests, metric, (physics, sky_physics_matrix(test_paths)) if use_stacker else None,
        equal_logits=args.nested_probes == "mean", equal_weights=args.equal_weights,
    )
    if use_stacker:
        blend_test = stacked
    print(f"[ensemble] temperatures={np.round(temps, 3)} weights={np.round(weights, 3)}")

    if args.temporal_col:
        group = dcfg["group_col"]
        candidates = [args.temporal_sigma_min] if args.temporal_sigma_min else [2, 5, 10, 20]
        best_sigma = None
        original = blend_oof
        for sigma in candidates:
            smoothed = smooth_logits(original, folds_df, args.temporal_col, sigma, group)
            score = compute_metric(y, smoothed, metric)
            if direction * (score - blend_score) > 1e-4:
                blend_oof, blend_score, best_sigma = smoothed, score, sigma
        print(f"[temporal] OOF {metric}={blend_score:.4f} sigma_min={best_sigma}")
        if best_sigma:
            blend_test = smooth_logits(blend_test, test_df, args.temporal_col, best_sigma, group)

    nested_preds_oof = np.zeros_like(blend_oof)
    final_test_logits = blend_test
    thresholds = None

    if metric == "macro_f1" and task == "multiclass":
        if args.stacker_physics and not args.temporal_col:
            # Ordinary OOF blends on other folds have already seen the outer labels.
            def predict_inner(train, held):
                blend, stack, _, _ = fit_level2(
                    y[train], [x[train] for x in oofs], [x[held] for x in oofs], metric,
                    (physics[train], physics[held]) if use_stacker else None,
                )
                return stack if use_stacker else blend

            bias_train = cross_fit_pairs(fold_ids, len(classes), predict_inner)
        for f in folds:
            tr, va = fold_ids != f, fold_ids == f
            b = fit_macro_f1_biases(y[tr], bias_train[f] if bias_train else blend_oof[tr])
            nested_preds_oof[va] = blend_oof[va] + b[None, :]
        nested_score = compute_metric(y, nested_preds_oof, metric)
        print(f"[postproc] macro_f1 nested_OOF={nested_score:.12f} vs raw_blend={blend_score:.12f}")
        if nested_score > blend_score + 1e-4:
            full = calibrated_blend(oofs, weights, temps) if inner else blend_oof
            biases = fit_macro_f1_biases(y, full)
            final_test_logits = blend_test + biases[None, :]
            blend_oof = nested_preds_oof
            print(f"[postproc] KEPT macro_f1 biases={np.round(biases, 3).tolist()}")
        else:
            print("[postproc] SKIPPED macro_f1 biases (did not beat nested OOF)")

    elif metric == "balanced_acc" and task == "multiclass":
        for f in folds:
            tr, va = fold_ids != f, fold_ids == f
            tau, log_prior = fit_balanced_acc_tau(y[tr], blend_oof[tr])
            nested_preds_oof[va] = blend_oof[va] - tau * log_prior[None, :]
        nested_score = compute_metric(y, nested_preds_oof, metric)
        print(f"[postproc] balanced_acc nested_OOF={nested_score:.12f} vs raw_blend={blend_score:.12f}")
        if nested_score > blend_score + 1e-4:
            tau, log_prior = fit_balanced_acc_tau(y, blend_oof)
            final_test_logits = blend_test - tau * log_prior[None, :]
            blend_oof = nested_preds_oof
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

    sub_path = args.out or (out_dir / "submission_ensemble.csv")
    if args.save_pseudo and args.save_pseudo.resolve() == sub_path.resolve():
        parser.error("Use separate paths for the submission and pseudo-labels")
    write_submission(sub, test_df, cfg, sub_path)
    if final_test_logits is not blend_test and task == "multiclass" and metric != "logloss":
        # A one-image bias flip can swing the small public split, so keep the plain blend testable too.
        unbiased = sub.copy()
        unbiased[dcfg["label_col"]] = [classes[i] for i in np.argmax(blend_test, axis=1)]
        unbiased_path = sub_path.with_name(f"{sub_path.stem}_unbiased.csv")
        write_submission(unbiased, test_df, cfg, unbiased_path)
        print(f"[ensemble] wrote unbiased blend: {unbiased_path}")
    if args.save_pseudo:
        pseudo = test_df[[dcfg["id_col"], dcfg["path_col"]]].copy()
        pseudo[dcfg["label_col"]] = np.asarray(classes)[final_test_logits.argmax(axis=1)]
        pseudo["confidence"] = softmax(final_test_logits, axis=1).max(axis=1)
        pseudo = pseudo[pseudo["confidence"] >= args.pseudo_conf]
        pseudo.to_csv(args.save_pseudo, index=False)
        print(f"[ensemble] saved {len(pseudo)} pseudo-labels to {args.save_pseudo}")
    print(f"[ensemble] wrote verified submission: {sub_path} ({len(sub)} rows)")
    if task == "multiclass" and metric != "logloss":
        print("[ensemble] predicted class distribution:")
        print(sub[dcfg["label_col"]].value_counts().to_string())


if __name__ == "__main__":
    main()
