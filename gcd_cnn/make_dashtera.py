"""Export tidy (long-format) CSV tables for Dashtera dashboards, covering both team approaches:
ours (from-scratch CNN pretrained on GCD) and the teammate's (pretrained foundation models),
plus the team blend. All OOF numbers are on the teammate's locked day-grouped folds unless noted.

python make_dashtera.py  ->  dashtera/*.csv
"""
from pathlib import Path
import io, re, contextlib, importlib.util
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "dashtera"
OUT.mkdir(exist_ok=True)
RAW = ROOT / "dashtera_raw"
CLASSES = ["Clear sky", "Cumulonimbus / Nimbostratus", "Cumulus", "Stratocumulus / Altostratus",
           "Stratus", "Cirrostratus / Cirrus", "Altocumulus / Cirrocumulus"]
SHORT = ["Clear", "Cb/Ns", "Cu", "Sc/As", "St", "Ci/Cs", "Ac/Cc"]

spec = importlib.util.spec_from_file_location("tb", ROOT / "team_blend.py")
tb = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(tb)
y, fo = tb.y, tb.fo
M = tb.models
tm3 = [M["tm_h100_convnext_large"], M["tm_h100_dinov2_large"], M["tm_frozen_ensemble"]]
blend_oof = np.mean([p[0] for p in tm3] + [M["ours"][0]], 0)
blend_hid = np.mean([p[1] for p in tm3] + [M["ours"][1]], 0)
tm3_oof = np.mean([p[0] for p in tm3], 0)
tm3_hid = np.mean([p[1] for p in tm3], 0)
models_oof = {
    ("Ours: GCD-pretrained CNN (from scratch)", "ours"): M["ours"][0],
    ("Teammate: ConvNeXt-L CLIP fine-tune", "teammate"): M["tm_h100_convnext_large"][0],
    ("Teammate: DINOv2-L fine-tune", "teammate"): M["tm_h100_dinov2_large"][0],
    ("Teammate: frozen probes ensemble", "teammate"): M["tm_frozen_ensemble"][0],
    ("Teammate: 3 families blend", "teammate"): tm3_oof,
    ("Teammate: sub3 (nested biases)", "teammate"): tb.tm_ens,
    ("Team blend: teammate 3 + ours", "team"): blend_oof,
}
mf1 = lambda yt, p: f1_score(yt, p.argmax(1), labels=range(7), average="macro", zero_division=0)

# 1. model leaderboard (OOF, day-grouped)
rows = [{"model": n, "approach": a, "oof_macro_f1": round(mf1(y, o), 4),
         "oof_accuracy": round(float((o.argmax(1) == y).mean()), 4)} for (n, a), o in models_oof.items()]
pd.DataFrame(rows).sort_values("oof_macro_f1", ascending=False).to_csv(OUT / "01_model_leaderboard.csv", index=False)

# 2. per-class F1 (long)
rows = []
for (n, a), o in models_oof.items():
    for c, s in enumerate(f1_score(y, o.argmax(1), labels=range(7), average=None, zero_division=0)):
        rows.append({"model": n, "approach": a, "class_id": c, "class": CLASSES[c], "class_short": SHORT[c], "f1": round(s, 4)})
pd.DataFrame(rows).to_csv(OUT / "02_per_class_f1.csv", index=False)

# 3. per-fold macro-F1 (long): shows the team blend rescuing the teammate's worst fold
rows = []
for (n, a), o in models_oof.items():
    for k in range(5):
        rows.append({"model": n, "approach": a, "fold": k, "macro_f1": round(mf1(y[fo == k], o[fo == k]), 4),
                     "n_images": int((fo == k).sum())})
pd.DataFrame(rows).to_csv(OUT / "03_per_fold_f1.csv", index=False)

# 4. confusion matrices (long)
rows = []
for (n, a), o in models_oof.items():
    if n.startswith("Teammate: frozen") or n.startswith("Teammate: DINOv2"):
        continue
    cm = confusion_matrix(y, o.argmax(1), labels=range(7))
    for t in range(7):
        for p in range(7):
            rows.append({"model": n, "approach": a, "true_class": SHORT[t], "predicted_class": SHORT[p],
                         "count": int(cm[t, p]), "row_share": round(cm[t, p] / cm[t].sum(), 4), "correct": t == p})
pd.DataFrame(rows).to_csv(OUT / "04_confusion_long.csv", index=False)

# 5. score progression (our journey + teammate's), by evaluation type
prog = [
    (1, "ours", "Hand-crafted features + LightGBM", "random 5-fold CV", 0.844),
    (2, "ours", "+ CNN from scratch, equal blend", "random 5-fold CV", 0.863),
    (2, "ours", "+ CNN from scratch, equal blend", "public leaderboard (175 img)", 0.8787),
    (3, "ours", "+ GCD pretraining (external 18k cloud images)", "random 5-fold CV", 0.903),
    (3, "ours", "+ GCD pretraining (external 18k cloud images)", "public leaderboard (175 img)", 0.9297),
    (4, "ours", "Longer pretraining + 384px variants, 39 models", "day-grouped OOF", 0.905),
    (4, "ours", "Longer pretraining + 384px variants, 39 models", "public leaderboard (175 img)", 0.9532),
    (5, "ours", "+ low backbone LR variant, 52 models (final_v2)", "day-grouped OOF", round(mf1(y, M["ours"][0]), 4)),
    (1, "teammate", "Frozen pretrained probes (DINOv2 etc.)", "day-grouped OOF", round(mf1(y, M["tm_frozen_ensemble"][0]), 4)),
    (2, "teammate", "+ ConvNeXt-L CLIP fine-tune @512", "day-grouped OOF", 0.9216),
    (3, "teammate", "+ DINOv2-L fine-tune @518, nested biases (sub3)", "day-grouped OOF", round(mf1(y, tb.tm_ens), 4)),
    (3, "teammate", "+ DINOv2-L fine-tune @518, nested biases (sub3)", "public leaderboard (175 img)", 0.9773),
    (6, "team", "Team blend: teammate 3 families + ours", "day-grouped OOF", round(mf1(y, blend_oof), 4)),
]
pd.DataFrame(prog, columns=["step", "approach", "description", "evaluation", "macro_f1"]).to_csv(OUT / "05_score_progression.csv", index=False)

# 6. experiments log (ours): what we tried, kept or rejected, on day-grouped folds
exp = [
    ("Scratch CNN (no external data)", "baseline", 0.824, None, "random CV", "superseded", "GCD pretraining is +0.07"),
    ("GCD pretrain 30 ep -> fine-tune", "external data", 0.876, 0.872, "day-grouped OOF", "kept (v1)", "big jump; Cb/Ns 0.72 -> 0.89"),
    ("GCD pretrain, gentle fine-tune lr 1e-3", "fine-tuning", 0.886, 0.884, "day-grouped OOF", "kept", "+0.01 vs normal lr"),
    ("EMA of weights (0.998)", "regularisation", 0.870, 0.870, "day-grouped OOF", "rejected", "-0.015, lags with few steps"),
    ("GCD pretrain 60 ep", "external data", 0.900, 0.898, "day-grouped OOF", "kept", "+0.015"),
    ("Wider network (w64)", "capacity", 0.877, 0.887, "day-grouped OOF", "rejected", "no gain"),
    ("384px pretrain + fine-tune", "resolution", 0.897, 0.900, "day-grouped OOF", "kept", "adds diversity"),
    ("GCD pretrain 120 ep", "external data", 0.898, 0.897, "day-grouped OOF", "kept", "GCD acc 90% but task plateaus"),
    ("Backbone LR x0.3", "fine-tuning", 0.902, 0.899, "day-grouped OOF", "kept (v2)", "+0.003 ensemble, Stratus 0.91 -> 0.93"),
    ("Long fine-tune (100 ep)", "fine-tuning", 0.901, 0.898, "day-grouped OOF", "rejected", "no gain"),
    ("Joint GCD + ours fine-tune", "external data", 0.814, 0.821, "day-grouped OOF", "rejected", "Stratus collapses to 0.77 (GCD merges Sc/St/As)"),
    ("Fisheye-warped + colour-matched GCD", "domain adaptation", 0.887, 0.890, "day-grouped OOF", "rejected", "warp distorts cloud scale"),
    ("LightGBM features in blend", "ensembling", 0.743, None, "day-grouped OOF", "rejected", "features memorise days (0.84 random CV)"),
    ("Nested per-class bias (50% shrink)", "post-processing", 0.904, None, "day-grouped OOF", "rejected", "-0.003 vs 0.908"),
]
pd.DataFrame(exp, columns=["experiment", "category", "seed1_macro_f1", "seed2_macro_f1", "evaluation", "verdict", "note"]).to_csv(OUT / "06_experiments.csv", index=False)

# 7. generalisation gap: random vs pseudo-day grouped CV (same seed)
gap = [("LightGBM features", 0.841, 0.813), ("CNN from scratch", 0.819, 0.789), ("CNN pretrained on GCD", 0.896, 0.897)]
pd.DataFrame([{"model": n, "random_cv": r, "grouped_cv": g, "drop": round(r - g, 3)} for n, r, g in gap]).to_csv(OUT / "07_generalisation_gap.csv", index=False)

# 8. GCD pretraining curves (from logs)
rows = []
for f, label in (("log_pretrain.txt", "224px 30 ep"), ("log_pre_e60.txt", "224px 60 ep"), ("log_pre_e120.txt", "224px 120 ep"),
                 ("log_pre_w64.txt", "224px w64 60 ep"), ("log_pre_r384_e100.txt", "384px 100 ep"), ("log_pre_fish2.txt", "fisheye-warped 80 ep")):
    p = RAW / f
    if not p.exists():
        continue
    for line in p.read_text().splitlines():
        mm = re.match(r"ep\s+(\d+)/(\d+) loss ([\d.]+) .*acc ([\d.]+)", line)
        if mm:
            rows.append({"variant": label, "epoch": int(mm[1]), "epochs_total": int(mm[2]),
                         "loss": float(mm[3]), "gcd_holdout_acc": float(mm[4])})
pd.DataFrame(rows).to_csv(OUT / "08_gcd_pretraining_curves.csv", index=False)

# 9. fine-tuning curves (loss per epoch, mean over folds/seeds per variant)
rows, cur = [], None
lp = RAW / "finetune_logs.txt"
if lp.exists():
    for line in lp.read_text().splitlines():
        if line.startswith("###"):
            cur = re.sub(r"_s\d+$", "", line.split()[2])
        else:
            mm = re.match(r"ep\s+(\d+)/(\d+) loss ([\d.]+)", line)
            if mm and cur:
                rows.append({"variant": cur, "epoch": int(mm[1]), "loss": float(mm[3])})
    ft = pd.DataFrame(rows).groupby(["variant", "epoch"], as_index=False).loss.mean().round(4)
    ft.to_csv(OUT / "09_finetune_loss_curves.csv", index=False)

# 10. class distribution: training labels vs predictions on the 352 hidden images
hid_ours, hid_tm, hid_blend = M["ours"][1].argmax(1), tm3_hid.argmax(1), blend_hid.argmax(1)
rows = []
for c in range(7):
    rows += [{"class": SHORT[c], "source": "training labels (share)", "share": round(float((y == c).mean()), 4)},
             {"class": SHORT[c], "source": "ours on hidden", "share": round(float((hid_ours == c).mean()), 4)},
             {"class": SHORT[c], "source": "teammate on hidden", "share": round(float((hid_tm == c).mean()), 4)},
             {"class": SHORT[c], "source": "team blend on hidden", "share": round(float((hid_blend == c).mean()), 4)}]
pd.DataFrame(rows).to_csv(OUT / "10_class_distribution.csv", index=False)

# 11. per-image OOF table (drill-down): true label, each approach's prediction and confidence
mtr = tb.tr.reset_index(drop=True)
dc = pd.read_csv(ROOT / "folds_teammate.csv").set_index("image_id").day_cluster.loc[mtr.image_id].to_numpy()
po, pt, pb = np.exp(M["ours"][0]), np.exp(tm3_oof - tm3_oof.max(1, keepdims=True)), np.exp(blend_oof - blend_oof.max(1, keepdims=True))
pt /= pt.sum(1, keepdims=True); pb /= pb.sum(1, keepdims=True)
img = pd.DataFrame({"image_id": mtr.image_id, "fold": fo, "day_cluster": dc, "true_class": [SHORT[i] for i in y],
                    "ours_pred": [SHORT[i] for i in po.argmax(1)], "ours_conf": po.max(1).round(3),
                    "teammate_pred": [SHORT[i] for i in pt.argmax(1)], "teammate_conf": pt.max(1).round(3),
                    "blend_pred": [SHORT[i] for i in pb.argmax(1)], "blend_conf": pb.max(1).round(3)})
img["ours_correct"] = img.ours_pred == img.true_class
img["teammate_correct"] = img.teammate_pred == img.true_class
img["blend_correct"] = img.blend_pred == img.true_class
img["who_is_right"] = np.select([img.ours_correct & img.teammate_correct, img.ours_correct, img.teammate_correct],
                                ["both", "only ours", "only teammate"], "neither")
img.to_csv(OUT / "11_per_image_oof.csv", index=False)
img.groupby(["true_class", "who_is_right"]).size().reset_index(name="images").to_csv(OUT / "12_complementarity.csv", index=False)

# 13. LLM baseline: zero-shot Haiku vs our CNN on the same 70 labelled images
S = Path("/tmp/claude-1000/s/527877244466/scratchpad")
if (S / "llm_key.csv").exists():
    key = pd.read_csv(S / "llm_key.csv").merge(pd.read_csv(S / "llm_label" / "haiku_predictions.csv"), on="file")
    pos = mtr.reset_index().set_index("image_id").loc[key.image_id, "index"].to_numpy()
    rows = []
    for name, p in (("Claude Haiku 5.5 zero-shot", key.prediction.to_numpy()), ("Ours: GCD-pretrained CNN", po[pos].argmax(1)),
                    ("Teammate: 3 families", pt[pos].argmax(1))):
        per = f1_score(key.label, p, labels=range(7), average=None, zero_division=0)
        rows.append({"model": name, "class": "MACRO-F1", "f1": round(float(per.mean()), 4)})
        rows += [{"model": name, "class": SHORT[c], "f1": round(float(per[c]), 4)} for c in range(7)]
    pd.DataFrame(rows).to_csv(OUT / "13_llm_vs_cnn_70_images.csv", index=False)

# 14. submissions on the public leaderboard
subs = [("submission_blend.csv", "ours", "LightGBM + scratch CNN", 0.8787),
        ("submission_gcd.csv", "ours", "GCD CNN + LightGBM", 0.9297),
        ("submission_final.csv", "ours", "39 GCD CNNs", 0.9532),
        ("sub3_h100_ensemble.csv", "teammate", "ConvNeXt-L + DINOv2-L + probes, nested biases", 0.9773)]
pd.DataFrame(subs, columns=["file", "approach", "description", "public_val_macro_f1"]).to_csv(OUT / "14_public_submissions.csv", index=False)

for f in sorted(OUT.glob("*.csv")):
    print(f"{f.name:34s} {sum(1 for _ in open(f)) - 1:5d} rows")
