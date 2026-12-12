# TU Berlin ML Hackathon (2026-12-12) - Winning Battle Plan

Objective: Win **Overall #1** today (Top-5 Leaderboard + Unbeatable 2-Minute Scientific Pitch).
Key game-theory fact from the official rules: **the Top 5 leaderboard teams pitch for 2 minutes, and teams placing #2-#5 on the leaderboard can win overall through their pitch.**
Therefore, our winning strategy is **NOT** chasing +0.0005 Public-LB noise at 18:15; it is locking a **rock-solid Top-3 Private-LB score by 17:55** AND delivering **the only genuinely scientific, physics-grounded, zero-leakage pitch in the room**.

---

## 1. Why We Can Beat 95% of Teams Today (Competitive Edge Analysis)

Most teams at a 5-hour ML hackathon will use ChatGPT/Claude live to hack together a PyTorch script from scratch and fall into **five predictable traps**:
1. **They waste 13:30-15:00 debugging data loaders, OOMs, and submission CSV bugs.**
   Our entire pipeline (`eda.py` -> `baseline_dinov2.py` -> `train.py` -> `ensemble_submit.py` -> `make_pitch_figs.py` -> `pitch_deck.html`) is already built and E2E-tested.
   We will have a verified submission on the leaderboard before 14:10.
2. **They split randomly (`StratifiedKFold`) and overfit the Public LB.**
   Consecutive all-sky frames are minutes apart, so random CV fakes 97%+.
   Our `eda.py` locks day-grouped `StratifiedGroupKFold` in 30 seconds and auto-plots the exact Honesty Gap for Slide 1.
3. **They apply default ImageNet augmentations (`RandomResizedCrop`, `RandAugment`, `ColorJitter`).**
   That destroys the Rayleigh Red-Blue Ratio `(R-B)/(R+B)` separating thin Cirrus from Clear Sky and destroys whole-sky coverage.
   We use tight circular optical-center cropping + ImageNet-mean outer fill + lossless **8-view D4 symmetry** (Train + 8x TTA).
4. **They stack 3 similar ImageNet CNNs at 224px.**
   Thin Cirrus vanishes at 224px.
   We combine **three truly orthogonal signal families** at 384-518px: (a) Texture CNN (**ConvNeXt CLIP / V2**), (b) Self-Supervised Global ViT (**DINOv3** or **DINOv2 `reg4`**), and (c) **DINO Radial Pooling (Zenith vs. Horizon) + 32 Concentric Sky-Physics Features**.
5. **They give a generic "we ensembled 4 models" Kaggle pitch at 18:45.**
   We walk up with a crisp 4-slide HTML deck (`pitch_deck.html`), 300-DPI plots straight from TU Berlin's data (`cv_honesty_gap.png`, `nrbr_vs_zenith.png`, `confusion_matrix.png`, `reliability_diagram.png`), and a closing line connecting directly to TU Berlin's **EN-building spectral sky scanner** (1 of 4 worldwide) and Dr. Martine Knoop's goal of low-cost city-wide daylight sensors.

---

## 2. Team Strategy (12:00 - 12:45 Teambuilding)

- **Ideal team size: 2 to 3 people** (solo is also fully executable with our pre-built scripts).
- **If teaming up with 1-2 people, assign crisp non-overlapping ownership at 12:45:**
  - **Owner A (GPU & Modeling Lead - you):** Runs `eda.py`, `baseline_dinov2.py`, 5-fold `train.py` (ConvNeXt + DINOv2/v3), and `ensemble_submit.py` on the Nebius GPU.
  - **Owner B (Data, Physics & Error Analysis):** Inspects 50 raw images, checks HDR/rooftop clutter/night frames, verifies exact competition metric & timestamp structure, checks top-15 OOF failure cases, and validates whether temporal smoothing or extra metadata features help.
  - **Owner C (Pitch & Visuals from 16:30):** Updates the 4 numbers in `pitch_deck.html`, prepares 2 consecutive-frame comparison images + 3 failure examples, and times the 115-second rehearsal.

---

## 3. The 13:00-13:15 Intelligence Checklist (Write Down Immediately)

Listen for (or ask mentors immediately after the 13:00 announcement):
1. **Exact task type:** Single-label multi-class, multi-label, or ordinal/regression (Okta)?
2. **Exact leaderboard metric:** Macro-F1, Balanced Accuracy, LogLoss, Weighted F1, Accuracy, or mAP?
3. **Submission schema:** Exact column names, ID format, class string vs integer index, or probability columns?
4. **Pretrained weights & external data:** Are `timm` pretrained weights allowed? (Almost always yes; verify!)
5. **Timestamps / metadata:** Are timestamps present in train AND test? Are we allowed to use temporal context across test images?
6. **Image bit-depth:** 8-bit JPEG/PNG or 16-bit/float HDR luminance files?
7. **Submission budget:** Daily/hourly limit and how many final submissions can be selected for Private LB (usually 2: pick 1 safe best-CV ensemble + 1 post-processed/aggressive variant).

---

## 4. Exact 4-Stage Escalation Ladder (13:30 - 18:30)

Every stage must beat the previous stage on **locked Day-Grouped OOF CV** before we keep it.

### Stage 0 (13:30 - 13:45): Fast Setup, RAM Copy & `eda.py`
- Copy dataset to local NVMe or `/dev/shm` so IO is never a bottleneck.
- Edit `config.yaml` (paths, `task`, `metric`, `label_col`, `group_col`).
- Run `python eda.py` -> inspect `eda_circle_check.png`, bit-depth, class balance, adversarial AUC, and locked `work/runs/folds.csv`.

### Stage 1 (13:45 - 14:10): First Verified Submission (<40 Min)
- Run `python baseline_dinov2.py --backbone vit_base_patch14_reg4_dinov2.lvd142m --img-size 518` (or `vit_base_patch16_dinov3.lvd1689m --img-size 512` if HF token is active).
- **Upload `work/runs/submission_baseline.csv` immediately.**
- Check that CV and Public LB move in the right ballpark and ID ordering is 100% clean.

### Stage 2 (14:10 - 15:00): Fold-0 Fast Ablations + Fast 5-Fold CNN
- On Fold 0 ONLY (`--folds 0 --epochs 5`): test `fov_radius_scale` (1.0 vs 0.92 if rooftops are heavy) and `mixup_alpha` (0.0 vs 0.2). Keep only wins > +0.003.
- Run 5-fold `convnext_small.fb_in22k_ft_in1k_384` @ 384px (`--epochs 8`).
- Measure exact seconds/epoch -> calculate exact time budget for Stage 3.

### Stage 3 (15:00 - 17:15): Heavyweight Orthogonal 5-Fold Duo (or Trio)
- **Model A (Texture CNN, ~45 min):** 5-fold `convnext_large_mlp.clip_laion2b_soup_ft_in12k_384` (or `convnextv2_base.fcmae_ft_in22k_in1k_384` if tight on time) @ 512px, `bf16`, `channels_last`, EMA, 8x D4 TTA.
- **Model B (Global Sky ViT, ~50 min):** 5-fold `vit_base_patch16_dinov3.lvd1689m` (if HF-ungated) or `vit_base_patch14_reg4_dinov2.lvd142m` (or `vit_large` if GPU is H100/A100 and dataset < 10k) @ 512-518px, `bf16`, backbone LR `2e-5`, 8x D4 TTA.
- **Optional Model C (only if finished before 16:45):** 5-fold `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` @ 448px (or `convnext_base.dinov3_lvd1689m`).

### Stage 4 (17:15 - 18:00): Calibrated Ensemble, Metric Postproc & Final Submissions
- Run `python ensemble_submit.py --runs baseline_dinov2,convnext_large,dinov2_reg4` (plus any Model C).
- Verify nested-OOF gain for Macro-F1 biases / Menon prior adjustment / Multi-label thresholds.
- Upload **Safe Final Sub #1** (best calibrated CV ensemble) and **Aggressive Sub #2** (with nested-OOF post-processing / temporal smoothing if applicable) by **17:55**.

### Stage 5 (18:00 - 18:30): HARD CODE FREEZE & Pitch Polish
- **No new training runs after 18:00.**
- Run `python make_pitch_figs.py` (<30s).
- Open `pitch_deck.html`, fill in the real measured numbers, open in Chrome fullscreen (or Cmd+P -> PDF).
- Rehearse the 115-second pitch **twice aloud with a stopwatch**.

---

## 5. Emergency Contingency Matrix (Zero-Panic Recovery)

| If This Happens Today | Immediate Fix |
| :--- | :--- |
| **CUDA OOM on 512/518px** | Halve `batch_size` (e.g. 32 -> 16) in `config.yaml`; never drop below 384px unless absolutely forced. |
| **DINOv3 weights are HF-gated** | Immediately use ungated Apache-2.0 `vit_base_patch14_reg4_dinov2.lvd142m` (zero time wasted). |
| **Dataset > 20k images (too slow for 5-fold Large)** | Drop to 5-fold `convnext_small`/`base` + `vit_base_patch14_reg4_dinov2` (full 5-fold diversity beats 1-fold Large). |
| **Timestamps stripped from CSV/EXIF** | Cluster frozen DINOv2 embeddings into connected kNN similarity groups (weather episodes) as `group_col` in `folds.csv`. |
| **16-bit / HDR images detected by `eda.py`** | Apply one fixed global `np.log1p(x) / np.log1p(global_p99)` tone-map before saving cropped cache; never per-image min-max. |
| **Severe class imbalance (rare class < 20 samples)** | Keep plain CE loss (for clean probabilities), rely on **DINOv2 Radial Pooling + LogReg** + **nested-OOF logit bias / Menon prior adjustment** (shrunk toward 0). |

---

## 6. Tough Jury Q&A Prep (Have These 3 Answers Ready)

- **Q: "Why didn't you just mask out the sun glare?"**
  A: *"The solar aureole is a primary physical signal: a crisp sun disc indicates clear sky, a wide soft halo indicates thin Cirrostratus/Altostratus, and an obscured disc indicates optically thick Stratus. Masking it throws away optical depth."*
- **Q: "Why did you not unwrap the fisheye into polar coordinates?"**
  A: *"Polar unwrapping stretches the 10-pixel zenith singularity, splits clouds at the 0/360-degree seam, and breaks pretrained ViT spatial priors. Instead, we preserved exact circular symmetry via lossless 8-view D4 transforms and encoded zenith-vs-horizon geometry explicitly through Radial Pooling and concentric NRBR rings."*
- **Q: "How do you know the model isn't cheating using Berlin rooftops or time of day?"**
  A: *"First, 8-view D4 rotation and flips randomize rooftop orientation and sun azimuth on every sample; second, we strictly held out entire unseen days in `StratifiedGroupKFold`; third, we verified on Fold 0 with and without horizon masking."*
