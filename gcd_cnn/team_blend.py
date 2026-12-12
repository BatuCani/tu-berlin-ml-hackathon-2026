"""Blend teammate's models (pretrained, logits) with ours (GCD-pretrained from scratch, probabilities).

Both use the same locked day-grouped folds, so out-of-fold scores are directly comparable.
Every model is converted to calibrated log-probabilities with one temperature fitted on OOF
log-loss; blends are averages of log-probabilities with fixed, simple weights.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent
R = ROOT / "teammate_repo" / "work" / "runs"
m = pd.read_csv(ROOT / "skyclass-dataset" / "manifest.csv")
tr = m[m.split == "train"]
y = tr.label.astype(int).to_numpy()
fo = pd.read_csv(ROOT / "folds_teammate.csv").set_index("image_id").fold.loc[tr.image_id].to_numpy()
P = ROOT / "preds"
f1 = lambda lp: f1_score(y, lp.argmax(1), labels=range(7), average="macro", zero_division=0)


def ours(v):
    oof = np.zeros((len(y), 7))
    for s in (1, 2):
        for k in range(5):
            oof[fo == k] += np.load(P / f"val_{v}_s{s}_f{k}.npy") / 2
    folds = [np.load(P / f"hid_{v}_s{s}_f{k}.npy") for s in (1, 2) for k in range(5)]
    full = [np.load(f) for f in sorted(P.glob(f"hid_{v}_full_s*_f-1.npy"))]
    hid = np.mean([np.mean(folds, 0), np.mean(full, 0)], 0)
    return np.log(oof + 1e-6), np.log(hid + 1e-6)


def calibrate(oof_logit, hid_logit):
    nll = lambda t: -log_softmax(oof_logit / t, 1)[np.arange(len(y)), y].mean()
    t = minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x
    return log_softmax(oof_logit / t, 1), log_softmax(hid_logit / t, 1), t


models = {}
for name in ("h100_convnext_large", "h100_dinov2_large", "frozen_ensemble"):
    models["tm_" + name] = calibrate(np.load(R / f"oof_{name}.npy"), np.load(R / f"test_{name}.npy"))
our_parts = [calibrate(*ours(v)) for v in ("Y_e60", "Y_e120", "Y_r384e100", "Z_bb03")]
models["ours"] = (np.mean([p[0] for p in our_parts], 0), np.mean([p[1] for p in our_parts], 0), None)
tm_ens = np.load(R / "oof_ensemble.npy")

print("single models (OOF macro-F1, teammate day-grouped folds):")
for k, (o, _, t) in models.items():
    print(f"  {k:26s} {f1(o):.4f}" + (f"   T={t:.2f}" if t else ""))
print(f"  {'tm_ensemble (their sub3)':26s} {f1(tm_ens):.4f}   (includes nested bias tuning)")

tm3 = [models[k] for k in ("tm_h100_convnext_large", "tm_h100_dinov2_large", "tm_frozen_ensemble")]
blends = {
    "teammate 3 families (equal)": (tm3, None),
    "teammate 3 + ours (equal 4)": (tm3 + [models["ours"]], None),
    "teammate 2 fine-tunes + ours (equal 3)": (tm3[:2] + [models["ours"]], None),
    "teammate 3 (1/2) + ours (1/2)": (tm3 + [models["ours"]], [1/6, 1/6, 1/6, 1/2]),
}
print("\nblends (average of calibrated log-probabilities):")
out = {}
for name, (parts, w) in blends.items():
    w = np.full(len(parts), 1 / len(parts)) if w is None else np.asarray(w)
    o = sum(wi * p[0] for wi, p in zip(w, parts))
    h = sum(wi * p[1] for wi, p in zip(w, parts))
    out[name] = h
    per = [f1_score(y[fo == k], o[fo == k].argmax(1), labels=range(7), average="macro", zero_division=0) for k in range(5)]
    print(f"  {name:40s} {f1(o):.4f}   per fold {np.round(per, 3)}")
np.save(ROOT / "team_blend_hidden_equal4.npy", out["teammate 3 + ours (equal 4)"])
