"""(1) Adversarial validation: can a model tell train from hidden (val+test) images?
(2) Pseudo-day groups: cluster near-duplicate images, compare random vs grouped CV for LightGBM.
Saves the group ids to pseudo_groups.npy for later grouped CV.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
m = pd.read_csv(ROOT / "skyclass-dataset" / "manifest.csv")
X = np.load(ROOT / "features_256.npy")
is_tr = (m.split == "train").to_numpy()

# --- 1. adversarial validation
adv = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, verbose=-1, n_jobs=12)
p = cross_val_predict(adv, X, (~is_tr).astype(int), cv=StratifiedKFold(5, shuffle=True, random_state=0),
                      method="predict_proba")[:, 1]
print(f"adversarial AUC train vs hidden: {roc_auc_score(~is_tr, p):.3f}  (0.5 = indistinguishable)")
adv.fit(X, (~is_tr).astype(int))
top = np.argsort(adv.feature_importances_)[::-1][:5]
print("  most shifted feature indices:", top.tolist())

# --- 2. pseudo-day groups from standardised features (train images only)
Xt = StandardScaler().fit_transform(X[is_tr])
y = m.label[is_tr].astype(int).to_numpy()
f1 = lambda yt, pp: f1_score(yt, pp, labels=range(7), average="macro", zero_division=0)
make = lambda: lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=8,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                                  class_weight="balanced", verbose=-1, n_jobs=12)
pr = cross_val_predict(make(), X[is_tr], y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
print(f"\nLightGBM random 5-fold macro-F1:  {f1(y, pr):.4f}")
for n_groups in (40, 80, 150):
    g = AgglomerativeClustering(n_clusters=n_groups, linkage="ward").fit_predict(Xt)
    pg = cross_val_predict(make(), X[is_tr], y, groups=g,
                           cv=StratifiedGroupKFold(5, shuffle=True, random_state=0))
    sizes = np.bincount(g)
    print(f"LightGBM grouped ({n_groups:3d} clusters, median size {int(np.median(sizes))}) macro-F1: {f1(y, pg):.4f}")
    if n_groups == 80:
        np.save(ROOT / "pseudo_groups.npy", g)
