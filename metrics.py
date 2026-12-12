"""Exact local metrics, temperature scaling, ensemble weight optimization, and OOF post-processing."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss


def compute_metric(y_true: np.ndarray, logits_or_probs: np.ndarray, metric: str, is_probs: bool = False) -> float:
    """Compute exact competition metric (higher is always better, except logloss returned positive)."""
    if metric == "multilabel_f1":
        probs = logits_or_probs if is_probs else expit(logits_or_probs)
        preds = (probs >= 0.5).astype(int)
        return float(f1_score(y_true, preds, average="macro", zero_division=0))

    probs = logits_or_probs if is_probs else softmax(logits_or_probs, axis=1)
    preds = np.argmax(probs, axis=1)
    if metric == "macro_f1":
        return float(f1_score(y_true, preds, labels=range(probs.shape[1]), average="macro", zero_division=0))
    if metric == "balanced_acc":
        return float(balanced_accuracy_score(y_true, preds))
    if metric == "accuracy":
        return float(accuracy_score(y_true, preds))
    if metric == "logloss":
        clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
        clipped = clipped / clipped.sum(axis=1, keepdims=True)
        return float(log_loss(y_true, clipped, labels=list(range(probs.shape[1]))))
    raise ValueError(f"Unsupported metric: {metric}")


def is_higher_better(metric: str) -> bool:
    return metric != "logloss"


def fit_temperature(y_true: np.ndarray, logits: np.ndarray) -> float:
    """Fit scalar temperature T minimizing multiclass NLL on OOF logits."""
    def nll(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        probs = softmax(logits / t, axis=1)
        probs = np.clip(probs, 1e-7, 1.0)
        return float(-np.mean(np.log(probs[np.arange(len(y_true)), y_true])))

    res = minimize(nll, x0=np.array([0.0]), method="Nelder-Mead")
    return float(np.clip(np.exp(res.x[0]), 0.2, 10.0))


def optimize_ensemble_weights(
    y_true: np.ndarray,
    oof_list: list[np.ndarray],
    metric: str,
) -> np.ndarray:
    """Find convex blend weights on OOF logits via Nelder-Mead in softmax-simplex space."""
    n = len(oof_list)
    if n == 1:
        return np.array([1.0], dtype=np.float64)

    higher = is_higher_better(metric)

    def obj(raw_w: np.ndarray) -> float:
        w = softmax(raw_w)
        blended = sum(wi * arr for wi, arr in zip(w, oof_list))
        score = compute_metric(y_true, blended, metric)
        return -score if higher else score

    best_w = np.ones(n, dtype=np.float64) / n
    best_val = obj(np.zeros(n))
    for init in [np.zeros(n)] + [np.eye(n)[i] * 2.0 for i in range(n)]:
        res = minimize(obj, x0=init, method="Nelder-Mead", options={"maxiter": 400})
        if res.fun < best_val:
            best_val = res.fun
            best_w = softmax(res.x)
    return best_w


def fit_macro_f1_biases(
    y_true: np.ndarray,
    logits: np.ndarray,
    shrinkage: float = 0.7,
    n_passes: int = 2,
) -> np.ndarray:
    """Coordinate ascent on per-class additive logit biases for Macro-F1, shrunk toward 0."""
    n_classes = logits.shape[1]
    biases = np.zeros(n_classes, dtype=np.float64)
    grid = np.linspace(-1.0, 1.0, 21)

    best_score = f1_score(y_true, np.argmax(logits, axis=1), labels=range(n_classes), average="macro", zero_division=0)
    for _ in range(n_passes):
        for c in range(n_classes):
            base_b = biases[c]
            best_b = base_b
            for cand in grid:
                biases[c] = cand
                preds = np.argmax(logits + biases[None, :], axis=1)
                score = f1_score(y_true, preds, labels=range(n_classes), average="macro", zero_division=0)
                if score > best_score + 1e-6:
                    best_score = score
                    best_b = cand
            biases[c] = best_b
    return biases * shrinkage


def fit_balanced_acc_tau(y_true: np.ndarray, logits: np.ndarray) -> tuple[float, np.ndarray]:
    """Menon et al. logit adjustment: logits - tau * log(prior), tuned on OOF."""
    counts = np.bincount(y_true, minlength=logits.shape[1]).astype(np.float64)
    prior = np.clip(counts / counts.sum(), 1e-6, 1.0)
    log_prior = np.log(prior)

    best_tau = 0.0
    best_score = balanced_accuracy_score(y_true, np.argmax(logits, axis=1))
    for tau in np.linspace(0.0, 1.2, 25):
        preds = np.argmax(logits - tau * log_prior[None, :], axis=1)
        score = balanced_accuracy_score(y_true, preds)
        if score > best_score + 1e-6:
            best_score = score
            best_tau = float(tau)
    return best_tau, log_prior


def fit_multilabel_thresholds(
    y_true: np.ndarray,
    logits: np.ndarray,
    shrinkage: float = 0.7,
) -> np.ndarray:
    """Tune per-class probability thresholds on OOF, shrunk toward global optimum."""
    probs = expit(logits)
    grid = np.linspace(0.1, 0.9, 33)

    best_g, best_g_score = 0.5, -1.0
    for t in grid:
        s = f1_score(y_true, (probs >= t).astype(int), average="macro", zero_division=0)
        if s > best_g_score:
            best_g_score, best_g = s, float(t)

    thresholds = np.full(probs.shape[1], best_g, dtype=np.float64)
    for c in range(probs.shape[1]):
        best_t, best_s = best_g, -1.0
        for t in grid:
            s = f1_score(y_true[:, c], (probs[:, c] >= t).astype(int), zero_division=0)
            if s > best_s:
                best_s, best_t = s, float(t)
        thresholds[c] = shrinkage * best_t + (1.0 - shrinkage) * best_g
    return thresholds
