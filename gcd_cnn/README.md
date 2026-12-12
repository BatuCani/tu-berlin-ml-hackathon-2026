# Our approach: a from-scratch CNN pretrained on external cloud data (GCD)

No ImageNet / foundation-model weights anywhere. Every network here starts from random
initialisation. The extra knowledge comes from the **TJNU Ground-based Cloud Dataset (GCD)**:
19,000 labelled sky images from 9 Chinese provinces (external data was confirmed allowed).

## Results (Macro-F1)

| Step | Local CV | Server validation |
|---|---|---|
| 184 hand-crafted sky features + LightGBM | 0.844 (random 5-fold) | |
| + small CNN from scratch, equal blend | 0.863 (random 5-fold) | 0.8787 |
| + **CNN pretrained on GCD, fine-tuned** (+ LightGBM) | 0.903 (random 5-fold) | 0.9297 |
| **Final: 39 GCD-pretrained CNNs** (`submissions/submission_final.csv`) | **0.905 on your locked day-grouped folds** | **0.9532** |
| Team blend: your 3 families + ours, equal (`submissions/submission_team_equal4.csv`) | **0.927 on your folds** | not submitted |
| Team blend: your 2 fine-tunes + ours, equal (`submissions/submission_team_ft2_ours.csv`) | 0.930 on your folds | not submitted |

For reference, on the same folds your models score: ConvNeXt-L FT 0.912, DINOv2-L FT 0.912,
frozen ensemble 0.897, your 3 families equal 0.920, sub3 with nested biases 0.924.
Adding ours mainly fixes your weakest fold (fold 3: 0.793 -> 0.88).

**Use our model in `ensemble_submit.py`:** `work/runs/oof_ours_gcd_cnn.npy` and
`work/runs/test_ours_gcd_cnn.npy` are in your format (calibrated log-probabilities, rows in
train-manifest / hidden-manifest order, OOF on your `folds_locked.csv`), so `--runs ...,ours_gcd_cnn` should work.

### Update v2 (17:40)
- Added a 4th variant: fine-tune with **backbone LR x0.3** (`Z_bb03`): ours 0.908 -> **0.909 OOF**
  (`submissions/submission_final_v2.csv`, 52 models). `work/runs/*_ours_gcd_cnn.npy` updated to v2.
- Team blends with v2: `submission_team_equal4_v2.csv` (0.928 OOF), `submission_team_ft2_ours_v2.csv` (0.928).
- Rejected on day-grouped folds: joint GCD+ours fine-tune (0.83, Stratus collapses to 0.77 because GCD merges
  Sc/St/As), fisheye-warped + colour-matched GCD (0.893), 100-epoch fine-tune (no gain), LightGBM in blend
  (LightGBM alone is 0.74 on your folds: its features memorise days), nested class bias (-0.003).
- Dashtera data pack for both approaches: `../dashtera/` (see its README for suggested panels).

## Pipeline

1. **`pretrain_gcd.py`**: train our CNN from scratch on GCD, 6 classes ("mixed" dropped).
   GCD images are square narrow-field photos, so we apply an inscribed circular mask, and use
   **strong colour jitter only during GCD pretraining** so the net learns cloud texture, not GCD colours.
   Three variants: 60 and 120 epochs at 224 px, 100 epochs at 384 px (GCD holdout acc 87-90%).
2. **`train_cnn2.py`**: fine-tune on our 1,381 images (lr 1e-3, 60 epochs, OneCycle), 5 locked folds x 2 seeds,
   plus 3 full-data models per variant. Model/input in **`cnn_common.py`**:
   - 6 input channels: RGB, normalised blue-red ratio (B-R)/(B+R), radial distance from zenith, fisheye mask
   - masked avg+max+std pooling only inside the circle
   - augmentation: any rotation + flip, <=5% zoom, +-5% brightness/contrast (no strong colour jitter)
   - sqrt class-balanced sampling + label smoothing 0.05; 8-view D4 TTA
3. **`make_final.py`**: equal-weight average of the 3 variants (fold models and full-data models get equal say).
   No tuned weights, no post-processing.

Earlier/auxiliary: `prep_cache.py` (downscaled cache), `features.py` + `train_gbm.py` (hand-crafted
features + LightGBM), `train_cnn.py` (first scratch CNN), `validation_checks.py`, `team_blend.py`.
Paths assume our local layout (dataset in `skyclass-dataset/`, your runs in `teammate_repo/work/runs/`); adjust `ROOT` if you rerun.

## What we learned
- **GCD pretraining was the big win**: scratch CNN 0.824 -> 0.898 (random folds), Cumulonimbus F1 0.72 -> 0.89.
- **It generalises**: on pseudo-day grouped folds the GCD CNN lost ~0.00, while scratch CNN and LightGBM lost ~0.03.
- Longer pretraining raised GCD accuracy (83% -> 90%) but our task plateaued at ~0.90. GCD merges Sc/St/As,
  and its narrow-field, saturated-blue images differ from our fisheye domain.
- EMA hurt (-0.015), width 64 did not help, 384 px helped a little, mixing variants +0.006.
- Adversarial validation train vs hidden: AUC 0.59, so the hidden days look like the training days.
- Zero-shot Claude Haiku 5.5 labelling 70 training images: Macro-F1 0.55 (Cumulonimbus F1 = 0, called Stratus).

## GCD credit (required by its license)
The GCD data itself is **not** in this repo (its license forbids redistribution). Download it from
https://github.com/shuangliutjnu/TJNU-Ground-based-Cloud-Dataset after accepting its agreement, and cite:

> Liu, S., Duan, L., Zhang, Z., Cao, X., Durrani, T. S. "Ground-based Remote Sensing Cloud Classification via
> Context Graph Attention Network." IEEE TGRS 60 (2022).
