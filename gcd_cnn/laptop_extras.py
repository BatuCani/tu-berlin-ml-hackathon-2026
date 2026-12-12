"""agy ideas #1 and #2 on the teammate's locked day-grouped folds, laptop only.

(a) LightGBM features on teammate folds, blended into our CNN ensemble at small weights.
(b) Nested-CV per-class log-odds bias, shrunk 50% toward 0: for each outer fold the bias is
    fitted on the other 4 folds only, then applied to the held-out fold.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
m = pd.read_csv(ROOT / "skyclass-dataset" / "manifest.csv")
is_tr = (m.split == "train").to_numpy()
tr = m[is_tr]
y = tr.label.astype(int).to_numpy()
fo = pd.read_csv(ROOT / "folds_teammate.csv").set_index("image_id").fold.loc[tr.image_id].to_numpy()
f1 = lambda yt, lp: f1_score(yt, lp.argmax(1), labels=range(7), average="macro", zero_division=0)

# our CNN ensemble OOF (log-probs) on teammate folds, 3 variants x 2 seeds
ours = np.zeros((len(y), 7))
for v in ("Y_e60", "Y_e120", "Y_r384e100"):
    for s in (1, 2):
        for k in range(5):
            ours[fo == k] += np.load(ROOT / "preds" / f"val_{v}_s{s}_f{k}.npy") / 6
lo = np.log(ours + 1e-6)

# (a) LightGBM on teammate folds
X = np.load(ROOT / "features_256.npy")
Xt, Xh = X[is_tr], X[~is_tr]
lg_oof, lg_hid = np.zeros((len(y), 7)), np.zeros((int((~is_tr).sum()), 7))
for k in range(5):
    mdl = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=8,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                             class_weight="balanced", verbose=-1, n_jobs=12).fit(Xt[fo != k], y[fo != k])
    lg_oof[fo == k] = mdl.predict_proba(Xt[fo == k])
    lg_hid += mdl.predict_proba(Xh) / 5
np.save(ROOT / "oof_lgbm_tmfolds.npy", lg_oof)
np.save(ROOT / "hid_lgbm_tmfolds.npy", lg_hid)
print(f"LightGBM on teammate folds: {f1(y, lg_oof):.4f}   ours: {f1(y, lo):.4f}")
for w in (0.1, 0.15, 0.25):
    print(f"  ours + LightGBM at {w:.2f}: {f1(y, (1 - w) * lo + w * np.log(lg_oof + 1e-6)):.4f}")


# (b) nested per-class bias
def fit_bias(lp, yt, iters=3, grid=np.linspace(-1.5, 1.5, 31)):
    b = np.zeros(7)
    for _ in range(iters):
        for c in range(7):
            best = (f1(yt, lp + b), b[c])
            for g in grid:
                bb = b.copy(); bb[c] = g
                s = f1(yt, lp + bb)
                if s > best[0] + 1e-9:
                    best = (s, g)
            b[c] = best[1]
    return b


nested = np.zeros_like(lo)
for k in range(5):
    b = fit_bias(lo[fo != k], y[fo != k]) * 0.5
    nested[fo == k] = lo[fo == k] + b
print(f"\nours, nested 50%-shrunk class bias: {f1(y, nested):.4f}  (vs {f1(y, lo):.4f} without)")
print("bias fitted on all folds (x0.5):", np.round(fit_bias(lo, y) * 0.5, 2))
