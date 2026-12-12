"""Score CNN configs per fold and as out-of-fold sets, and blends with LightGBM."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "colab_out"
K = 7
m = pd.read_csv(ROOT / "skyclass-dataset" / "manifest.csv")
y = m.label[m.split == "train"].astype(int).to_numpy()
folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(y, y))
f1 = lambda yt, p: f1_score(yt, p.argmax(1), labels=range(K), average="macro", zero_division=0)

oof = {"lgbm": np.load(ROOT / "oof_lgbm.npy"), "logreg": np.load(ROOT / "oof_logreg.npy")}
cover = {"lgbm": np.ones(len(y), bool), "logreg": np.ones(len(y), bool)}
for cfg in ("r160_w32", "r224_w48"):
    o, c = np.zeros((len(y), K)), np.zeros(len(y), bool)
    for i, (_, va) in enumerate(folds):
        f = OUT / f"val_cnn_{cfg}_f{i}.npy"
        if f.exists():
            o[va], c[va] = np.load(f), True
    if c.any():
        oof[cfg], cover[cfg] = o, c

common = np.logical_and.reduce(list(cover.values()))
print(f"scored on {common.sum()} of {len(y)} training images (folds finished by every model)\n")
for k, o in oof.items():
    per = [f1(y[va], o[va]) for _, va in folds if cover[k][va].all()]
    print(f"{k:9s} macro-F1 {f1(y[common], o[common]):.4f}   per fold {np.round(per, 3)}")

print("\nblends (weights: lgbm / cnn160 / cnn224):")
cands = [k for k in ("r160_w32", "r224_w48") if k in oof]
best = None
for wl in np.arange(0, 1.01, 0.1):
    for wa in np.arange(0, 1.01 - wl, 0.1):
        wb = 1 - wl - wa
        if "r224_w48" not in oof and wb > 1e-9:
            continue
        p = wl * oof["lgbm"] + wa * oof.get("r160_w32", 0) + wb * oof.get("r224_w48", 0)
        s = f1(y[common], p[common])
        if best is None or s > best[0]:
            best = (s, wl, wa, wb)
for name, w in (("equal", (1/3, 1/3, 1/3)), ("best", best[1:])):
    p = w[0] * oof["lgbm"] + w[1] * oof.get("r160_w32", 0) + w[2] * oof.get("r224_w48", 0)
    print(f"  {name:5s} {np.round(w, 2)} -> {f1(y[common], p[common]):.4f}")
