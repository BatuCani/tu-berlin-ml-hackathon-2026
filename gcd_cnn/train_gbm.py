"""5-fold stratified CV of feature models; saves out-of-fold + hidden-set probabilities."""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "skyclass-dataset"
K = 7

manifest = pd.read_csv(DATA / "manifest.csv")
classes = json.loads((DATA / "classes.json").read_text())
X_all = np.load(ROOT / "features_256.npy")
is_train = (manifest.split == "train").to_numpy()
X, y = X_all[is_train], manifest.label[is_train].astype(int).to_numpy()
X_hid = X_all[~is_train]


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=range(K), average="macro", zero_division=0)


models = {
    "lgbm": lambda: lgb.LGBMClassifier(
        n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=8,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
        class_weight="balanced", verbose=-1, n_jobs=12),
    "logreg": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(C=0.3, max_iter=4000, class_weight="balanced")),
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
results = {}
for name, make in models.items():
    oof = np.zeros((len(y), K))
    hid = np.zeros((len(X_hid), K))
    for tr, va in skf.split(X, y):
        m = make().fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])
        hid += m.predict_proba(X_hid) / skf.n_splits
    results[name] = (oof, hid)
    np.save(ROOT / f"oof_{name}.npy", oof)
    np.save(ROOT / f"hid_{name}.npy", hid)
    print(f"{name:7s} CV macro-F1 = {macro_f1(y, oof.argmax(1)):.4f}  acc = {(oof.argmax(1) == y).mean():.4f}")

blend = sum(r[0] for r in results.values()) / len(results)
pred = blend.argmax(1)
print(f"blend   CV macro-F1 = {macro_f1(y, pred):.4f}")
print("\nper-class F1:")
for c, s in zip(classes, f1_score(y, pred, labels=range(K), average=None, zero_division=0)):
    print(f"  {s:.3f}  {c}")
print("\nconfusion (rows = true):\n", confusion_matrix(y, pred, labels=range(K)))
