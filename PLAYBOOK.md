# TU Berlin ML Hackathon (2026-12-12) - Starter Playbook

Event: TU Berlin Machine Learning Hackathon (Building MA, MA043, Str. des 17. Juni 136).
Organizers: TU Berlin Department of Artificial Intelligence and Land Use Change, with 180-degree all-sky camera data from the Chair of Lighting Technology (Fachgebiet Lichttechnik).
Format: 13:00 challenge announcement, 13:30-18:30 hacking (5 hours on Nebius GPU), 18:45 Top-5 leaderboard pitches (2 minutes each).
Key rule: teams in the Top 5 that do not place #1 on the leaderboard can still win overall through their 2-minute pitch.

---

## 1. The 5 High-Leverage Decisions (Synthesized from Fable 5.2, Codex gpt-6.3-astra, Gemini 4 Neon)

1. **Win on validation discipline, never random splits.**
   All-sky cameras capture consecutive frames seconds or minutes apart, so random `StratifiedKFold` leaks near-duplicate skies and fakes 97%+ CV while collapsing on unseen days.
   Lock a day-grouped `StratifiedGroupKFold` (`folds.csv`) in the first 15 minutes and never change it.
2. **Respect 180-degree fisheye geometry and atmospheric optics.**
   Auto-detect the active circular FOV `(cx, cy, R)` once from the 99th-percentile image, tight-crop the square, and fill outside `r > R` with the ImageNet normalization mean (zero after normalization), not black.
   Keep the sun and solar aureole intact because sun disc crispness versus veil is a first-order optical depth cue.
   Use lossless **D4 dihedral symmetry** (4x `rot90` x 2 flips = 8 exact views) for both training and 8x TTA, and ban `RandomResizedCrop`, `RandAugment`, hue/saturation jitter, blur, and single-label CutMix.
3. **Combine two orthogonal vision backbones plus radial/sky-physics diversity.**
   Never train below 384px because thin Cirrus filaments vanish at 224px.
   Pair a **CNN for fine cloud texture** (`convnext_small.fb_in22k_ft_in1k_384` fast baseline -> `convnext_large_mlp.clip_laion2b_soup_ft_in12k_384` or `convnextv2_base.fcmae_ft_in22k_in1k_384` or `convnext_base.dinov3_lvd1689m` at 384-512px) with a **self-supervised global ViT** (**DINOv3** `vit_base_patch16_dinov3.lvd1689m` / `vit_large_patch16_dinov3.lvd1689m` if HuggingFace token is accepted - CVPR 2026 LenghuSky-8 SOTA with Gram-anchoring for crisp high-res features - or ungated Apache-2.0 **DINOv2 `reg4`** `vit_base_patch14_reg4_dinov2.lvd142m` / `vit_large_patch14_reg4_dinov2.lvd142m` at 448-518px; DLR all-sky benchmarks confirm DINO beats ResNet and SigLIP on atmospheric textures).
   Use **DINOv2 Radial Pooling** (`[CLS, Zenith r<0.55, Horizon 0.55<=r<0.95]`) plus **concentric-ring sky-physics features** (`NRBR = (R-B)/(R+B)`, luminance, saturation, Laplacian texture across 3 zenith rings) for the <45-minute first submission and as a fast diversity member.
4. **Optimize the exact leaderboard metric strictly on OOF logits.**
   Save `oof_<run>.npy` and `test_<run>.npy` on every run so blending, temperature scaling, and post-processing take seconds on CPU without retraining.
   Validate every post-processing step (Macro-F1 logit biases, Balanced Accuracy Menon prior scaling, Multi-label thresholds, or sequential Gaussian time smoothing) via nested OOF before keeping it.
5. **Win the 2-minute pitch with "Same sky, different day" and direct TU Berlin science.**
   Frame the pitch around the temporal honesty gap (Random CV vs Day-Blocked CV), physics-faithful design (zenith-vs-horizon geometry and preserved Red-Blue Ratio), proof of zero rooftop shortcutting, and a concrete closing tie-in to TU Berlin's own **Tageslichtmessplatz / Sky Scanner** (which measures direct solar irradiance and 145 sky patches every 2 minutes) and satellite cloud-mask ground truth.

---

## 2. 13:00-13:30 Decision Tree (Lock Before Writing Code)

### A. Task & Loss Branch
- **Single-label multi-class** (most likely, e.g. WMO cloud genera / CIE sky types):
  - Set `task: multiclass` in `config.yaml`.
  - Use `CrossEntropyLoss` with `label_smoothing: 0.05` (set `0.0` if metric is `logloss`).
- **Multi-label** (co-occurring cloud layers):
  - Set `task: multilabel` in `config.yaml` and list label columns in `label_col`.
  - Use `BCEWithLogitsLoss`, tune per-class thresholds shrunk toward global optimum on OOF.
- **Ordinal / cloud cover (Okta 0-8)**:
  - Switch head to 1-output regression (`SmoothL1Loss` or MSE) and optimize rounding thresholds on OOF.

### B. Metric & Post-Processing Branch
| Announced Metric | Training Adjustment | OOF Post-Processing (`ensemble_submit.py`) |
| :--- | :--- | :--- |
| **Macro-F1** | Plain CE, `label_smoothing: 0.05` | Coordinate-ascent per-class logit biases shrunk by 0.7; keep only if nested OOF improves. |
| **Balanced Accuracy** | Plain CE (unweighted for clean posteriors) | Menon logit adjustment `logits - tau * log(prior)` with `tau in [0, 1.2]` on nested OOF. |
| **LogLoss** | Plain CE, `label_smoothing: 0.0`, no MixUp in last 20% | Per-model temperature scaling `softmax(z / T)`, simplex blend weights, clip `[1e-5, 1-1e-5]`. |
| **Accuracy / Weighted F1** | Plain CE | Temperature-scaled logit blend + argmax. |
| **Multi-label F1 / mAP** | `BCEWithLogitsLoss` | Per-class thresholds shrunk toward global optimum (F1); rank/logit average (mAP). |

### C. Temporal Split & Leakage Branch (Run at 13:35)
- **Timestamps available & test is future/separate days:** group `StratifiedGroupKFold` by `date` (or >=6h gaps); never feed raw calendar dates as features.
- **Timestamps stripped:** cluster sequential IDs or kNN cosine similarities of frozen DINOv2 embeddings into weather episodes, then apply `StratifiedGroupKFold`.
- **Test frames are sequential minutes apart:** test Gaussian time-window smoothing (`sigma = 1-5 min`) on OOF logits; keep only if OOF improves and disclose transparently in the pitch.
- **16-bit / HDR images:** apply one single fixed global log or gamma tone-map (`np.log1p` or `x**(1/2.2)`) across all images; never use per-image min-max normalization or CLAHE.

### D. Dataset Size & Compute Branch
- **< 2,500 images:** rely heavily on frozen DINOv2 Radial Pooling + LogReg/LightGBM, plus 5-fold `convnext_small` and `vit_base_patch14_reg4_dinov2` (freeze early blocks or use low backbone LR `2e-5`).
- **2,500 - 15,000 images (sweet spot on L40S/A100/H100):** full 5-fold `convnext_large_mlp` (or `convnextv2_base`) @ 512px + 5-fold `vit_large_patch14_reg4_dinov2` (or `vit_base`) @ 518px + optional `eva02_base_patch14_448` / `vit_so400m_patch14_siglip_384`.
- **> 20,000 images:** use `base`/`small` 5-fold models rather than 1-fold `large` models; measure throughput on the first 100 batches to budget exact fold count.

---

## 3. Exact 5-Hour Execution Schedule (13:00 - 18:30)

| Time | Block | Concrete Actions & Exit Gate |
| :--- | :--- | :--- |
| **13:00-13:30** | Briefing & Setup | Lock task, metric, submission format, pretrained/timestamp rules; spin up Nebius GPU; check `nvidia-smi`, `/dev/shm`, `timm` version; copy dataset to local NVMe / `/dev/shm`. |
| **13:30-13:50** | Fast EDA & Locked CV | Inspect 50-image grid, bit-depth, corrupt/night frames, class counts, timestamps, rooftop mask; auto-detect `(cx, cy, R)` and lock `work/runs/folds.csv`. |
| **13:50-14:15** | First Submission (<45 min) | Run `baseline_dinov2.py` (frozen DINOv2 Radial Pooling + concentric NRBR physics -> LogReg); **upload `submission_baseline.csv`** to verify IDs, format, and CV-vs-LB alignment. |
| **14:15-15:00** | Fold-0 Ablations & Fast CNN | Run Fold-0 quick checks (`fov_radius_scale` 1.0 vs 0.92, MixUp 0.0 vs 0.2); run 5-fold `convnext_small` @ 384px (`train.py`) and submit if CV improves. |
| **15:00-16:15** | Main Model A (CNN) | Train 5-fold `convnext_large_mlp.clip_laion2b_soup_ft_in12k_384` (or `convnextv2_base.fcmae_ft_in22k_in1k_384` / `convnext_base.dinov3_lvd1689m`) @ 512px with `bf16`, `channels_last`, EMA, 8x D4 TTA; save `oof_convnext.npy` & `test_convnext.npy`. |
| **16:15-17:20** | Main Model B (Global ViT) | Train 5-fold `vit_base_patch16_dinov3.lvd1689m` (if HF-ungated) or `vit_base_patch14_reg4_dinov2.lvd142m` (or `vit_large` if time allows) @ 448-518px with `bf16`, backbone LR `2e-5`, 8x D4 TTA; save `oof_dinov2.npy` & `test_dinov2.npy`. |
| **17:20-18:00** | Ensemble, Post-Proc & Final Sub | Run `ensemble_submit.py` across `baseline_dinov2`, `convnext`, `dinov2` (+ optional 3rd model if ahead of schedule); inspect top-15 OOF errors; upload best CV submission by 17:55. |
| **18:00-18:30** | **Hard Code Freeze & Pitch** | Stop all new training at 18:00; run `make_pitch_figs.py` (~30s); drop 300-DPI PNGs into 4 slides; verify final leaderboard selection; rehearse 2-minute pitch twice with a stopwatch (target 115s). |

---

## 4. Augmentation & Preprocessing Reference

| Transform | Policy | Reason |
| :--- | :--- | :--- |
| Tight square crop around `(cx, cy, R)` + ImageNet-mean outside fill | **USE** | Eliminates wasted ViT tokens on black corners without introducing edge contrast spikes. |
| Lossless D4 Dihedral (`4x rot90 x 2 flips`) | **USE (Train + 8x TTA)** | Exact rotational symmetry around zenith; zero interpolation blur of thin Cirrus. |
| Micro exposure jitter (`brightness/contrast +/- 6%`, `p=0.35`) | **USE** | Handles camera auto-exposure drift without breaking optical depth. |
| Light MixUp (`alpha=0.2`, off in final 20% epochs) | **TEST ON FOLD 0** | Optically plausible cloud superposition; cool-down preserves calibration. |
| `RandomResizedCrop` / `RandAugment` / `TrivialAugment` | **BAN** | Destroys whole-sky semantics and injects color/contrast ops that break physics. |
| Hue / Saturation jitter / Grayscale / CLAHE | **BAN** | Destroys Rayleigh vs Mie Red-Blue Ratio `(R-B)/(R+B)` separating Cirrus from Clear/Stratus. |
| Gaussian Blur / Single-label CutMix | **BAN** | Blurs Cirrus filaments into Stratus; CutMix creates invalid single-label mixes. |
| Polar Unwrap (`256x512`) | **LATE OPTIONAL ONLY** | Stretches zenith singularity and breaks pretrained ViT priors; only as late 3rd diversity run. |

---

## 5. Pre-Flight & Live Execution Checklist

- [ ] **No secrets in files:** never write Nebius keys, API keys, or passwords into scripts, configs, or git.
- [ ] **No unapproved repos:** do not create a new public/private GitHub repo without captain sign-off.
- [ ] **GPU sanity on Nebius:** run `nvidia-smi`, check `df -h /dev/shm`, install `requirements.txt`, verify `torch.cuda.is_bf16_supported()`.
- [ ] **Verify `timm` tags:** run `python -c "import timm; print(timm.list_models('*dinov2*reg4*'))"` before launching.
- [ ] **Always use `bfloat16` (never `fp16`)** on ViT-Large / DINOv2 / EVA-02 to prevent mid-fold NaN overflow.
- [ ] **Skip `torch.compile()`** until a verified submission exists; warmup overhead wastes precious minutes.
- [ ] **Run training inside `tmux`** so an SSH disconnect never kills a 30-minute fold.
- [ ] **Two final submissions:** select 1 safe best-CV ensemble and 1 aggressive post-processed/temporal variant if allowed.

### Quickstart Commands (Inside `data/tu-ml-hackathon-prep/`)
```bash
# 1. Instant local test on synthetic dummy data (runs in <30s on CPU/MPS)
python make_dummy_data.py
python baseline_dinov2.py --no-pretrained --backbone vit_tiny_patch16_224 --img-size 224
python train.py --no-pretrained --run-name cnn_fast --model-name resnet18 --img-size 128 --epochs 2
python ensemble_submit.py --runs baseline_dinov2,cnn_fast
python make_pitch_figs.py

# 2. Live hackathon run on Nebius GPU (after updating config.yaml at 13:30)
python baseline_dinov2.py --backbone vit_base_patch14_reg4_dinov2.lvd142m --img-size 518
python train.py --run-name convnext_large --model-name convnext_large_mlp.clip_laion2b_soup_ft_in12k_384 --img-size 512 --epochs 10
python train.py --run-name dinov2_reg4 --model-name vit_base_patch14_reg4_dinov2.lvd142m --img-size 518 --epochs 8
# Optional upgrade if HF DINOv3 access is active: --model-name vit_base_patch16_dinov3.lvd1689m --img-size 512
python ensemble_submit.py --runs baseline_dinov2,convnext_large,dinov2_reg4
python make_pitch_figs.py
```

---

## 6. Winning 2-Minute Pitch Script ("Same Sky, Different Day")

Target: 4 slides, 1 speaker, ~275 words, 115 seconds (rehearse twice with a timer at 18:10).
Claim only numbers actually measured on TU Berlin's data today.

- **Slide 1 (0:00-0:20) - The Honesty Gap:**
  Visual: Side-by-side bar chart (Random-Split CV vs Day-Grouped CV) + two consecutive sky frames with timestamps.
  Script: *"An all-sky camera shoots the same cloud minutes apart. Under a random split, standard deep learning scores [X]% by memorizing yesterday's sky. On days the model has never seen, accuracy drops to [Y]%. We built every decision around that second, honest number."*
- **Slide 2 (0:20-0:55) - Physics-Informed Geometry:**
  Visual: Cropped fisheye dome (Zenith vs Horizon rings) + `nrbr_vs_zenith.png` + 3-row CV ablation waterfall.
  Script: *"A 180-degree dome is not an ImageNet photo. Standard color jitter and random crops destroy the Rayleigh Red-Blue Ratio that separates thin cirrus from clear sky. Instead, we auto-cropped the optical circle, used lossless 8-view rotational symmetry, paired a texture-focused ConvNeXt with a register-token DINOv2 using radial zenith-and-horizon pooling, and fused explicit concentric Red-Blue-Ratio features."*
- **Slide 3 (0:55-1:30) - Scientific Proof & Honest Limits:**
  Visual: `confusion_matrix.png` + `reliability_diagram.png` + 3 borderline failure frames.
  Script: *"On held-out days, our day-grouped score rose from [Baseline] to [Final]. Our confusion matrix shows remaining errors occur almost exclusively on physically continuous transitions like [Class A] versus [Class B], and after temperature scaling, model uncertainty reliably flags those borderline skies."*
- **Slide 4 (1:30-1:55) - TU Berlin Impact & Next Experiment:**
  Visual: Clean 3-pillar strip (Daylighting / Solar PV / Satellite Cloud Masks) + final CV & FPS badge.
  Script: *"On the roof of TU Berlin's EN building sits one of only four spectral sky scanners in the world, measuring 145 sky patches and direct solar irradiance every two minutes since 2015 - and the Chair of Lighting Technology is actively building low-cost city-wide daylight sensors. Our fast, leak-free camera classifier is a direct software bridge: predicting intra-hour solar PV ramps, feeding affordable daylight sensing, and serving as bottom-up ground truth for satellite land-use cloud masks. Leak-free, physics-faithful, reproducible. Thank you."*
