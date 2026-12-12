# TU Berlin ML Hackathon 2026 - All-Sky Cloud Classification

End-to-end, physics-aware PyTorch + `timm` pipeline for the **TU Berlin Machine Learning Hackathon** (180-degree all-sky fisheye cloud classification).

## Challenge Facts
- **Dataset:** 1,381 training images (labeled), 175 validation images (public leaderboard), 177 test images (final leaderboard).
- **Classes (integers `0` to `6`):**
  - `0`: Clear sky
  - `1`: Cumulonimbus / Nimbostratus
  - `2`: Cumulus
  - `3`: Stratocumulus / Altostratus
  - `4`: Stratus
  - `5`: Cirrostratus / Cirrus
  - `6`: Altocumulus / Cirrocumulus
- **Metric:** **Macro-F1** (all 7 classes weighted equally).
- **Submission:** One CSV (max 48 KiB) with 352 rows (all validation + test images), integer predictions `0..6`.
- **Leaderboard rule:** Best Macro-F1 among the **10 most recent valid submissions** (validation and final scored independently). Never upload unverified debug files near the deadline.
- **Win condition:** Top 5 teams give a 2-minute pitch at 18:45; teams placed #2-#5 on the leaderboard can win overall through their pitch.

---

## Our 5 Winning Techniques (Why This Beats Standard Pipelines)

### 1. Leak-Free Day-Grouped Validation (`eda.py`)
All-sky cameras capture consecutive frames minutes apart.
Random `StratifiedKFold` leaks near-identical clouds across train and val, producing a fake ~97% CV that collapses on unseen test days.
We run `eda.py` first to lock a **day/episode-grouped `StratifiedGroupKFold`** (`folds.csv`) and auto-generate `cv_honesty_gap.png` (Random CV vs. Day-Grouped CV) as our Pitch Slide 1 hook.

### 2. Physics-Safe 180-Degree Fisheye Preprocessing & Lossless D4 Symmetry (`fisheye.py`, `dataset.py`)
- **Optical circle crop:** `detect_fisheye_circle` estimates `(cx, cy, R)` from the 99th-percentile image, tight-crops the square, and fills pixels outside `r > R` with the **ImageNet normalization mean** (zero after normalization, not black).
- **Keep the sun aureole:** Sun disc crispness vs. soft veil vs. obscured disc is a primary optical-depth cue - do not mask it out.
- **Lossless 8-view D4 dihedral symmetry:** 4x `rot90` x 2 flips around the zenith is an exact physical symmetry with zero interpolation blur. It multiplies 1,381 training images into **11,048 exact views** and pairs 1:1 with **8x D4 TTA** at inference.
- **Banned ImageNet augmentations:** Never use `RandomResizedCrop`, `RandAugment`, hue/saturation jitter, grayscale, blur, or single-label CutMix - they destroy the Rayleigh Red-Blue Ratio `(R-B)/(R+B)` separating thin Cirrus from Clear Sky.
- **16-bit / HDR guard:** If `eda.py` detects 16-bit/float HDR luminance images, apply one fixed global monotone log/gamma curve (never per-image min-max or CLAHE).

### 3. Frozen DINO Radial Pooling + 32 Concentric Sky-Physics Features (`baseline_dinov2.py`)
With only 1,381 training images, frozen foundation features are a **Tier-1 model**, not just a quick baseline.
Instead of standard Global Average Pooling (which blurs zenith and horizon together), `extract_vit_radial_features` splits DINOv2/DINOv3 patch tokens radially:
- `[CLS]` token (whole dome)
- Mean of **Zenith patches** (`r < 0.55`)
- Mean of **Horizon ring patches** (`0.55 <= r < 0.95`)

We concatenate this with **32 explicit atmospheric optics features** (`extract_sky_physics_features`): Normalized Red-Blue Ratio `NRBR = (R-B)/(R+B)`, luminance, saturation, and Laplacian texture energy across 3 concentric zenith rings plus sun-saturation fraction.

### 4. Orthogonal 4-Family Ensemble at >=384-518px (`train.py`)
Thin Cirrus filaments vanish at 224px, so we train at **384-518px** in **`bfloat16`** (never `fp16` on ViT-Large) across genuinely different inductive biases:
- **Model A (Texture CNN):** `convnext_large_mlp.clip_laion2b_soup_ft_in12k_384` (or `convnextv2_base.fcmae_ft_in22k_in1k_384`) @ 512px with `Concat(GAP, GMP)` + EMA + 8x D4 TTA.
- **Model B (Global Sky ViT):** `vit_base_patch16_dinov3.lvd1689m` (if HF token accepted) or ungated Apache-2.0 `vit_base_patch14_reg4_dinov2.lvd142m` / `vit_large_patch14_reg4_dinov2.lvd142m` @ 512-518px (register tokens `reg4` prevent high-norm artifacts on uniform blue sky).
- **Model C (MIM ViT, optional):** `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` @ 448px.
- **Model D (Tabular/Probe):** Frozen DINO Radial Pooling + 32 NRBR physics features -> Logistic Regression / LightGBM.

### 5. Calibrated Blending & Nested-OOF Macro-F1 Post-Processing (`ensemble_submit.py`)
Every run saves `oof_<run>.npy` and `test_<run>.npy`.
`ensemble_submit.py` fits per-model **Temperature Scaling**, optimizes convex blend weights on OOF, and runs **per-class additive logit-bias coordinate ascent** (`argmax(logits + b)`) verified strictly via **nested OOF** (shrunk by 0.7 toward zero so rare classes never overfit).

---

## 2-Person Team Workflow (Shared Contract)

**Golden Rule:** Both teammates MUST use the exact same `folds.csv` (generated once by `eda.py`) and save `oof_<run_name>.npy` + `test_<run_name>.npy` with shape `(N, 7)`.
That lets us blend every model from both teammates in 5 seconds.

- **Person A (GPU & Vision Fine-Tuning):** Runs `eda.py`, uploads Submission #1 via `baseline_dinov2.py`, then trains 5-fold ConvNeXt + DINOv3/DINOv2-reg4 (+ EVA-02) via `train.py`.
- **Person B (Data Detective, Tabular/Physics, Error Analysis & Pitch):** Inspects 50 raw images (rooftops, HDR, timestamps, rare classes), builds a LightGBM/MLP model on frozen DINO + physics features (or a 4th vision backbone on the same `folds.csv`), checks top-15 OOF failures & temporal smoothing, and finalizes `pitch_deck.html` from 17:45 onward.

---

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# 1. Verify everything locally on synthetic 180-deg fisheye data (<45s)
python make_dummy_data.py
python eda.py
python baseline_dinov2.py --no-pretrained --backbone vit_tiny_patch16_224 --img-size 224
python train.py --no-pretrained --run-name cnn_fast --model-name resnet18 --img-size 128 --epochs 2
python ensemble_submit.py --runs baseline_dinov2,cnn_fast
python make_pitch_figs.py

# 2. Live hackathon workflow (after editing config.yaml for real paths)
python eda.py
python baseline_dinov2.py --backbone vit_base_patch14_reg4_dinov2.lvd142m --img-size 518
python train.py --run-name convnext_large --model-name convnext_large_mlp.clip_laion2b_soup_ft_in12k_384 --img-size 512 --epochs 10
python train.py --run-name dinov2_reg4 --model-name vit_base_patch14_reg4_dinov2.lvd142m --img-size 518 --epochs 8
python ensemble_submit.py --runs baseline_dinov2,convnext_large,dinov2_reg4
python make_pitch_figs.py
```

See [WIN_PLAN.md](WIN_PLAN.md) and [PLAYBOOK.md](PLAYBOOK.md) for the full hour-by-hour schedule, contingency matrix, and 2-minute pitch script (`pitch_deck.html`).
