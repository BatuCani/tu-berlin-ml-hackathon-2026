"""Equal-weight blend of LightGBM + CNN configs (each averaged over its 5 fold models).

Usage: python make_submission.py [out.csv]
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "colab_out"
m = pd.read_csv(ROOT / "skyclass-dataset" / "manifest.csv")
hidden = m[m.split != "train"]

parts = {"lgbm": np.load(ROOT / "hid_lgbm.npy")}
for cfg in ("r160_w32", "r224_w48"):
    files = [OUT / f"hid_cnn_{cfg}_f{i}.npy" for i in range(5)]
    if all(f.exists() for f in files):
        parts[cfg] = np.mean([np.load(f) for f in files], axis=0)
    else:
        print(f"skipping {cfg}: missing folds {[f.name for f in files if not f.exists()]}")

probs = np.mean(list(parts.values()), axis=0)
sub = pd.DataFrame({"image_id": hidden.image_id.values, "prediction": probs.argmax(1).astype(int)})
ref = pd.read_csv(ROOT / "sample_submission.csv")
assert len(sub) == len(ref) and set(sub.image_id) == set(ref.image_id)
assert sub.prediction.between(0, 6).all()

dst = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "submission_blend.csv")
sub.to_csv(dst, index=False)
print(f"blend of {list(parts)} -> {dst.name} ({len(sub)} rows)")
print("predicted class counts:", sub.prediction.value_counts().sort_index().to_dict())
lg = parts["lgbm"].argmax(1)
print(f"agreement with LightGBM-only submission: {(lg == sub.prediction.values).mean():.1%}")
