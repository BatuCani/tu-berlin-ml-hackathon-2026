# TU Berlin ML Hackathon 2026 - All-Sky Cloud Classification (Team 38)

End-to-end, physics-aware 180-degree all-sky fisheye cloud classification pipeline built by **Team 38** for the TU Berlin Machine Learning Hackathon (December 12, 2026).

- **Portal Validation Macro-F1:** **97.73 %** (Top 3, pure temperature-calibrated unbiased blend - zero leaderboard hacks)
- **Strict 40-Episode Grouped OOF Macro-F1:** **93.65 %** across 6 orthogonal model families, with **every single one of the 7 cloud classes >= 90.0 % F1**
- **Pitch Deck:** [pitch_deck.html](pitch_deck.html) (animated) | [pitch_deck.pdf](pitch_deck.pdf) (16:9 export)
- **Sponsor Integrations:** **Nebius H100** (fine-tuning & pseudo-labeling), **LightningChart Dashtera** (live telemetry dashboard), **n8n** (real-time Solar PV Ramp Alert workflow, 39 ms/frame)

---

## Why We Made Every Key Engineering Decision

Every design choice in this repository came from measuring the real dataset first rather than applying generic ImageNet recipes.

### 1. Fixing the Invisible RGBA Corner Trap (`fisheye.py`, `dataset.py`)
Inspecting the raw `769x769` images revealed that they are **RGBA uint8** with `alpha == 0` covering the outer **21.5 %** corners outside the 180-degree fisheye lens circle.
Naive PIL RGB conversion drops alpha onto black or white RGB values stored in those transparent corners, which silently corrupts brightness and sun-glare features.
We composite every image over the exact **ImageNet normalization mean `(124, 116, 104)`** (so the exterior evaluates to exact `0.0` after normalization) and keep the full circular sky dome including the sun aureole intact.

### 2. Physics-Exact Dihedral D4 Symmetry - and Banned Augmentations (`dataset.py`)
A 180-degree zenith fisheye camera is invariant to `90-degree` rotations and mirror reflections around the zenith.
Using lossless 8-view **D4 dihedral symmetry** during training and **8x D4 Test-Time Augmentation (TTA)** multiplies 1,381 training images into **11,048 physically exact views** with zero interpolation blur.
We deliberately **banned** `RandomResizedCrop`, `RandAugment`, color/hue jitter, grayscale, and CutMix because they destroy the **Normalized Red-Blue Ratio** `NRBR = (R - B) / (R + B)` that physically separates thin Cirrus from Clear Sky.

### 3. Honest 40-Episode Grouped Validation (`eda.py`, `work/runs/folds.csv`)
All-sky rooftop cameras capture consecutive frames minutes apart, and the competition separates train, validation, and test by observation day with anonymized IDs.
Random `StratifiedKFold` leaks near-identical sky frames across folds and creates a massive false confidence gap: on our 32 sky-physics features alone, random CV reports `0.6491` while episode-grouped CV drops to `0.5598` (**+8.9 % Honesty Gap**).
We locked **40 visual weather-episode clusters** into 5 stratified group folds (`work/runs/folds.csv`) shared by every team member and every model.
We also ran an adversarial train-vs-test classifier (`AUC = 0.504`), proving there is **no domain shift** between labeled and unlabeled splits.

### 4. Why We Removed Class Biases and Chose Pure Calibrated Blending (`ensemble_submit.py`)
The 7 classes have an **8.2x class imbalance** (`0: 223`, `1: 64`, `2: 118`, `3: 491`, `4: 216`, `5: 209`, `6: 60`).
Early experiments showed that optimizing per-class additive logit biases on OOF improved local CV slightly, **but hurt Portal Validation by -1.77 %** (`95.96 %` with biases vs. **`97.73 %`** without biases) because rare Class 6 (`Altocumulus`, 60 images) only has ~6-7 samples in the 175-image validation split.
We therefore eliminated all per-class threshold/bias tuning and used **pure temperature-calibrated probability averaging** (temperatures fit strictly on OOF log-loss) to guarantee generalization to the hidden test set.
We likewise tested within-fold kNN/manifold smoothing on OOF, saw it degrade Macro-F1 by `-0.004` to `-0.049`, and discarded it immediately.

### 5. Genuine Multi-Family Architectural Diversity + Custom Cloud-Pretrained CNN
Instead of ensembling slightly different checkpoints of one architecture, we combined **six genuinely orthogonal model families** on the exact same 40-episode folds:

| Model Family | Inductive Bias / Pretraining | Strict 40-Episode OOF Macro-F1 |
|---|---|---|
| `vit_so400m_patch14_siglip_384` (Pseudo-Student) | Contrastive SigLIP Vision Transformer (`384px`) | **0.9286** |
| `convnextv2_large.fcmae_ft_in22k_in1k_384` (Pseudo-Student) | Masked-Autoencoder Modern ConvNet (`512px`) | **0.9280** |
| `convnext_large_mlp.clip_laion2b_soup_ft_in12k_384` (Pseudo-Student) | CLIP-Pretrained Pure ConvNet (`512px`, Nebius H100) | **0.9271** |
| `vit_large_patch14_reg4_dinov2.lvd142m` (Pseudo-Student) | Self-Supervised ViT with 4 Register Tokens (`518px`) | **0.9162** |
| `swin_large_patch4_window12_384` (Pseudo-Student) | Hierarchical Shifted-Window Transformer (`384px`, Nebius H100) | **0.9116** |
| **Custom From-Scratch Cloud CNN (`gcd_cnn/`)** | **Random-init CNN pretrained on external TJNU GCD cloud dataset** | **0.9053** |
| **ELITE-6 Unbiased Calibrated Ensemble** | **Equal temperature-scaled blend (all 7 classes >= 90.0 % F1)** | **0.9365** |

Per-class OOF Macro-F1 of the ELITE-6 ensemble:
`Clear sky: 96.5 %` | `Cumulonimbus: 91.6 %` | `Cumulus: 92.7 %` | `Stratocumulus: 96.2 %` | `Stratus: 94.2 %` | `Cirrostratus: 94.4 %` | `Altocumulus: 90.0 %`.

Across all 352 validation + test skies, our diverse model families agree on **99.1 %** of images (differing on only 3 borderline Stratocumulus/Altocumulus frames).

### 6. Final Full-Data Clean-Label Multi-Seed Ensemble (`sub7` / `sub8`)
Because 5-fold CV holds out 20 % of the dataset per fold, each fold sees only 48 `Altocumulus` and 51 `Cumulonimbus` examples.
For our final submission sprint, we reused the exact CV-validated hyperparameters, Mixup/EMA schedules, and 8x D4 TTA to train **100 % full-data** (all 1,381 clean human-labeled images, no pseudo-label noise) across **3 random seeds per architecture** on 4 parallel H100 GPUs.
This adds +25 % more rare-class examples per model without touching any validation or test labels.

---

## Real-World Deployment & Sponsor Integrations

### LightningChart Dashtera Telemetry Dashboard (`dashtera_sky_telemetry.csv`, `lightning_dashboard.py`)
We exported per-image sky optics (`mean_nrbr`, `sun_glare_frac`), ensemble `confidence`, `entropy`, and `solar_ramp_risk` for all **1,381 training skies** plus per-class Macro-F1 summaries (`dashtera_class_summary.csv`) into **LightningChart Dashtera 1.15.0** to build an interactive GPU-accelerated telemetry dashboard (and also provide a programmatic LightningChart Python SDK script in `lightning_dashboard.py`).

![LightningChart Dashtera 1.15.0 Telemetry Dashboard](docs/lightningchart_dashtera.png)

- **Left Panel (Bar Chart):** Per-class OOF Macro-F1 across all 7 cloud types.
- **Right Panel (GPU Scatter Plot):** 1,381 sky frames plotting `Mean NRBR` vs. `Ensemble Confidence`, color-mapped by cloud class to immediately spot low-confidence atmospheric boundary cases.

### n8n Solar PV Ramp-Alert Pipeline (`serve_api.py`, `n8n_sky_alert_workflow.json`)
Fast-moving `Cumulus` and `Cumulonimbus` clouds cause sudden solar photovoltaic power drops within seconds.
We turn our classifier into a real-time grid protection service:
1. **Webhook Trigger (`POST /sky-frame`):** Receives a rooftop 180-degree sky frame every 2 minutes.
2. **Inference Service (`serve_api.py`, `POST /classify`):** Classifies the frame in **~39 ms** and returns `class_name`, `confidence`, `solar_ramp_risk` (`LOW`/`MEDIUM`/`HIGH`/`CRITICAL`), and `recommended_action`.
3. **IF Node (`High / Critical Solar Ramp Risk?`):** Routes sudden-shading cloud detections directly to a **PV Battery / Grid Ramp Alert**, while steady sky conditions are logged to daylight telemetry.

### Nebius H100 Compute
All Nebius training runs (`h100_convnext_large`, `h100_dinov2_large`, `h100_convnext_large_pseudo`, `h100_swin_large_pseudo`) strictly respected the 1-MIG-GPU (`CUDA_VISIBLE_DEVICES=0`), `<= 4` dataloader workers, and `< 64 GB` RAM fair-use limits.

---

## Repository Structure

- `eda.py`, `fisheye.py`, `dataset.py`, `metrics.py` - Data audit, 40-episode grouped folds, RGBA mean-composite preprocessing, lossless D4 symmetry, Macro-F1 metrics.
- `baseline_dinov2.py`, `train.py`, `modal_train.py` - Frozen DINO radial pooling + 32 sky-physics probe, 5-fold H100 fine-tuning (EMA, Mixup, bf16, 8x D4 TTA).
- `gcd_cnn/` - Custom from-scratch CNN pretrained on external TJNU GCD cloud data and fine-tuned on our locked folds.
- `ensemble_submit.py` - Temperature-calibrated unbiased ensembling and strict submission verification (`352 rows`, `0..6`, `< 48 KiB`, `0 NaNs`).
- `serve_api.py`, `n8n_sky_alert_workflow.json` - Live HTTP inference endpoint + importable n8n Solar PV Ramp Alert workflow.
- `lightning_dashboard.py`, `dashtera_sky_telemetry.csv`, `dashtera_class_summary.csv`, `docs/lightningchart_dashtera.png` - LightningChart Dashtera & Python telemetry assets.
- `pitch_deck.html`, `pitch_deck.pdf`, `PITCH_SCRIPT.md` - 2-minute jury pitch deck and timed spoken script.
