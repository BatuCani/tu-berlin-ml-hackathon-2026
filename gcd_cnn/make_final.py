"""Final submission: equal-weight average of GCD-pretrained CNN variants.

Per variant: mean of its 5-fold x 2-seed models (teammate day-grouped folds) and, if present,
its 3 full-data models (fold models and full models get equal say). Then the 3 variants are
averaged with equal weights. No LightGBM, no tuned weights, no post-processing.
python make_final.py [out.csv]
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
P = ROOT / "preds"
VARIANTS = ["Y_e60", "Y_e120", "Y_r384e100", "Z_bb03"]
m = pd.read_csv(ROOT / "skyclass-dataset" / "manifest.csv")
hidden = m[m.split != "train"]

per_variant = []
for v in VARIANTS:
    folds = [np.load(P / f"hid_{v}_s{s}_f{k}.npy") for s in (1, 2) for k in range(5)]
    full = [np.load(f) for f in sorted(P.glob(f"hid_{v}_full_s*_f-1.npy"))]
    part = [np.mean(folds, 0)] + ([np.mean(full, 0)] if full else [])
    per_variant.append(np.mean(part, 0))
    print(f"{v:11s} fold models {len(folds)}  full-data models {len(full)}")
probs = np.mean(per_variant, 0)

sub = pd.DataFrame({"image_id": hidden.image_id.values, "prediction": probs.argmax(1).astype(int)})
ref = pd.read_csv(ROOT / "sample_submission.csv")
assert len(sub) == len(ref) and set(sub.image_id) == set(ref.image_id) and sub.prediction.between(0, 6).all()
dst = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "submission_final.csv")
sub.to_csv(dst, index=False)
prev = pd.read_csv(ROOT / "submission_gcd.csv").set_index("image_id").prediction
print(f"-> {dst.name}: {len(sub)} rows, class counts {sub.prediction.value_counts().sort_index().to_dict()}")
print(f"agreement with submission_gcd.csv (0.9297 on validation): {(sub.set_index('image_id').prediction == prev).mean():.1%}")
