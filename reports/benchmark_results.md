# PHASENRAUM v0.1.0 Benchmark Report

End-to-end empirical evaluation of `phasenraum-inkling-2-mini-rl-v0.1.0`, trained with multi-turn reinforcement learning (`stable_reinforce`) on `thinkingmachines/Inkling-2-Mini` against a hardware WebGL2+Node DSP sandbox, fused DINOv3 + SigLIP2 + LAION-CLAP neural scorers on Modal GPUs, and a position-debiased native Audio+Vision pairwise judge (`thinkingmachines/Inkling-Small`).

## 1. Phase 2 Dataset and Centroid Separation Audit

Dataset built via `phasenraum.training.build_phase2_dataset` into `data/phase2_dataset/`:

- **Audio Bank**: 6 stereo club techno loops (permissive CC-BY-SA-3.0 Internet Archive Netlabels + deterministic DSP reference stems), partitioned into disjoint train vs eval audio splits. Non-commercial (`cc-by-nc`) and non-derivative (`cc-by-nd`) archive items were rejected automatically by the license gate.
- **Visual Style Bank**: 60 dark underground reference images across 10 styles (6 images per style: 8 train styles + 2 strict zero-shot holdout styles).
- **2176-d Fused Embedding Centroids (`DINOv3 ViT-L/16 FP32` + `SigLIP 2 SO400M BF16`)**:
  - Embedding dim: `2176` (L2-normalized per encoder, concatenated, re-normalized)
  - Mean off-diagonal pairwise cosine across all 10 styles: `0.7112`
  - Min off-diagonal cosine: `0.5700`
  - Max off-diagonal cosine: `0.8122`
  - Training runs load only the 8 `TRAIN_STYLE_IDS` centroids (`style_centroids_train.json`) and train reference pool (`reference_pool.json`) so holdout centroids never leak into training negatives.

## 2. Stage 0 Reasoning Effort Sweep (Base `thinkingmachines/Inkling-2-Mini`)

Evaluated on 8 prompts (`max_tokens=8192`, Modal EGL + Modal NeuralScorer) to pin reasoning effort before RL:

| Effort | Turn-1 Compile | Turn-2 Gate | Malformed Rate | Mean Reward | Style Contrast | AV Sync | Mean Tokens / Turn |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0.2` | `0.375` | `0.375` | `0.000` | `0.2363` | `0.3006` | `0.3111` | `2287.9` |
| **`0.7` (selected)** | `0.250` | **`0.625`** | `0.0625` | **`0.3141`** | **`0.3040`** | **`0.4972`** | `3822.2` |
| `0.9` | `0.000` | `0.500` | `0.375` | `0.2193` | `0.1474` | `0.4612` | `6508.3` |

At `effort=0.2`, the base model failed to self-repair on Turn 2 (0 percentage point Turn 1 -> Turn 2 gain). At `effort=0.9`, chain-of-thought exhausted the `8192` token budget (`37.5%` malformed truncations). `effort=0.7` delivered the highest Turn-2 gate pass rate (`62.5%`) and mean reward (`0.3141`) while averaging `3822` tokens per turn. All subsequent training and evaluations pin `effort=0.7`.

## 3. Stage 1 Negative Finding: Gate-Only Rejection-Sampled SFT Collapse

We synthesized 26 verified 2-turn multimodal trajectories across all 8 train styles using `thinkingmachines/Inkling-Small` (`mean_sync=0.673`, `mean_dsp=0.903`, `0` duplicates, `0` reference-pool shaders included) and trained a LoRA SFT warm-start (`rank=32`, `epochs=3`, `batch_size=4`, `lr=3.24e-4`, failed Turn 1 masked via `TrainOnWhat.CUSTOMIZED`, epoch mean NLL: `0.3377 -> 0.2572 -> 0.1953`, min step NLL `0.1233`).

Evaluating `phasenraum-mini-sft-v1` on strict zero-shot holdouts (`n=8`) exposed severe **visual minimalism collapse**:

- Mean reward dropped from `0.2631` (Base) to `0.0722` (SFT v1).
- Contrastive style margin dropped from `+0.0717` to `-0.0551`.
- Visual inspection of rendered contact sheets (`reports/assets/sft_collapse_ferrofluid.png`) confirmed the policy collapsed onto single-primitive white rings and flat monochrome horizontal bands.

**Root Cause**: Filtering teacher synthesis strictly on sandbox gate pass (`res2.ok`) without a style/aesthetic floor preferentially selects short, low-complexity shaders that avoid GLSL compiler errors. Fine-tuning at SFT learning rates (`3.24e-4`) on 26 such trajectories overwrote the base model's visual geometry prior.

**Architectural Decision**: Skip degraded gate-only SFT and run Stage 2 multi-turn RL (`stable_reinforce`) directly from base `thinkingmachines/Inkling-2-Mini`, optimizing the full composite reward stack on-policy.

## 4. Stage 2 Multi-Turn RL Training Dynamics

Run configuration (`phasenraum-mini-rl-v2`, session `79fe01c5-cc6d-5b69-ba47-3fbfdb37fa60`):

- Algorithm: `stable_reinforce`, `groups_per_batch=6`, `group_size=8` (48 multi-turn trajectories / step), `sampling_steps_ahead=1`, `remove_constant_reward_groups=True`
- LoRA rank: `32`, learning rate: `4.32e-5` (`0.08 * recommended_lr`), pinned `effort=0.7`
- Steps: `24` (`15,496,032` trained tokens, `10,089,795` sampled tokens)
- Stability: `0` rollout infra failures after client-side Modal/judge backpressure semaphores (`sandbox=16, scorer=8, judge=12`), `optim/kl_sample_train_v1` bounded within `[0.0030, 0.0075]` across all 24 steps
- Compute spend: `$17.77` total Tinker spend (`$0.28` discarded)
- Tracking: Logged to Trackio local SQLite (`project=phasenraum`). Remote Gradio Space auto-creation returned HTTP 402 on the free HF account tier and fell back cleanly to local Trackio persistence.

![RL Training Curve and Strict Zero-Shot Holdout Results](assets/rl_training_curve.png)

Peak training batch metrics observed during RL:

- Batch reward: `0.2465` (Step 0) -> `0.4053` (Step 7)
- Batch gate pass rate: `0.5625` (Step 0) -> `0.7917` (Step 5)
- Batch contrastive style score: `0.2498` (Step 0) -> `0.4798` (Step 7)
- Batch visual pairwise win rate vs gold references: `0.0463` (Step 0) -> `0.1979` (Step 14)

## 5. Headline Benchmark: Strict Zero-Shot Holdouts (`n=16`)

Evaluated on 16 prompts exclusively from the 2 unseen holdout styles (`ferrofluid_obsidian_spikes` and `infrared_bunker_lidar`, 8 `audio_to_visual` + 8 `coupled_av`, `effort=0.7`, `temperature=0.7`, identical seeds and audio conditioning, Modal EGL + DINOv3/SigLIP2/CLAP + AB/BA position-debiased `Inkling-Small` judge):

| Metric (`n=16` Zero-Shot Holdouts) | Base `Inkling-2-Mini` | RL Step 8 (`000008`) | **RL Final (`000024` / Release)** | Delta (Release vs Base) |
|---|---:|---:|---:|---:|
| Turn-2 Gate Pass Rate | `56.25%` (9/16) | `62.50%` (10/16) | **`68.75%` (11/16)** | `+12.50 pp` |
| `coupled_av` (Audio+Visual) Pass Rate | `25.00%` (2/8) | `25.00%` (2/8) | **`62.50%` (5/8)** | **`+37.50 pp` (2.5x)** |
| Malformed Termination Rate | `12.50%` | `3.12%` | **`3.12%`** | **`-9.38 pp` (-75% rel)** |
| Mean Total Reward | `0.3223` | `0.3273` | **`0.3668`** | `+13.8%` |
| DINOv3+SigLIP2 Contrastive Style (`r_style_contrast`) | `0.3549` | `0.3201` | **`0.4070`** | `+14.7%` |
| DINOv3+SigLIP2 Cosine Margin (`style_margin`) | `0.0988` | `0.0727` | `0.0902` | `-0.0086` |
| SigLIP2 Dark Techno Aesthetic (`r_aesthetic`) | `0.3092` | **`0.3487`** | `0.3357` | `+8.6%` |
| Cross-Modal AV Sync (`r_av_sync`) | `0.4758` | `0.5197` | **`0.5414`** | `+13.8%` |
| Audio DSP Math (`r_audio_math`, audio modes) | `0.1541` | `0.1660` | **`0.4240`** | **`+175.1%` (2.75x)** |
| LAION-CLAP Club Audio Score (`clap_score`) | `0.5115` | `0.7969` | **`0.8842`** | **`+72.9%`** |
| Native Audio Pairwise Judge Win Rate (`vlm_aud_win`) | `0.1250` | `0.1250` | **`0.2000`** | **`+60.0%`** |
| Judge AB/BA Position Order Agreement | `1.0000` | `0.9500` | **`1.0000`** | `100% consistent` |

## 6. Full Checkpoint Sweep (`n=8`, Holdout Eval and Train Splits)

### Strict Zero-Shot Holdouts (`eval`, `n=8`)

| Checkpoint | Turn-2 Gate | `coupled_av` Pass | Mean Reward | Style Contrast | Aesthetic | AV Sync | Audio Math | Audio Judge Win |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` | `0.500` (4/8) | `0.250` (1/4) | `0.2631` | `0.2539` | `0.2505` | `0.4134` | `0.1688` | `0.000` |
| Gate-Only SFT v1 (ablation) | `0.375` (3/8) | `0.000` (0/4) | `0.0722` | `0.0103` | `0.0373` | `0.2115` | `0.0000` | `0.000` |
| RL Step 8 (`000008`) | **`0.750`** (6/8) | `0.500` (2/4) | **`0.4093`** | **`0.4877`** | `0.2862` | `0.5751` | `0.3304` | `0.125` |
| RL Step 16 (`000016`) | **`0.750`** (6/8) | `0.500` (2/4) | `0.3633` | `0.3019` | `0.2747` | **`0.6390`** | `0.3021` | `0.000` |
| RL Final (`000024`) | **`0.750`** (6/8) | **`0.750`** (3/4) | `0.3984` | `0.4346` | **`0.3191`** | `0.5400` | **`0.4931`** | **`0.167`** |

Across all 24 strict zero-shot holdout evaluations (`n=8` + `n=16` combined), **RL Final (`000024`) passed `8/12` (`66.7%`) `coupled_av` tasks vs `3/12` (`25.0%`) for Base**, a **2.67x** increase in simultaneous zero-shot audio DSP + WebGL2 shader synthesis reliability.

### Train Split (`train`, `n=8`)

| Checkpoint | Turn-2 Gate | Malformed Rate | Mean Reward | Style Contrast | Style Margin | Visual Judge Win |
|---|---:|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` | `0.625` | `0.0625` | `0.2569` | `0.1874` | `+0.0157` | `0.000` |
| Gate-Only SFT v1 (ablation) | `0.250` | `0.0000` | `0.0667` | `0.0352` | `-0.0091` | `0.000` |
| RL Step 8 (`000008`) | `0.625` | `0.1250` | `0.2211` | `0.0907` | `-0.0131` | `0.000` |
| RL Step 16 (`000016`) | `0.625` | `0.0000` | `0.2606` | `0.1925` | `+0.0252` | **`0.050`** (`0.250` on 1/2 passing `industrial_slag_fracture` prompts, `order_agreement=0.5`) |
| RL Final (`000024`) | `0.500` | `0.0000` | `0.2310` | **`0.2216`** | **`+0.0482`** | `0.000` |

## 7. Visual Progression Gallery (Strict Zero-Shot Holdouts)

All contact sheets below are 2x2 keyframes sampled across 6 seconds from unseen holdout styles (`ferrofluid_obsidian_spikes` and `infrared_bunker_lidar`).

| Base `Inkling-2-Mini` (Holdout Ferrofluid) | Gate-Only SFT v1 (Collapse Ablation) | RL Final `coupled_av` (Zero-Shot Ferrofluid, `rew=0.630`) |
|---|---|---|
| ![Base Ferrofluid](assets/base_holdout_ferrofluid.png) | ![SFT Collapse](assets/sft_collapse_ferrofluid.png) | ![RL Final Ferrofluid](assets/rl_final_holdout_ferrofluid_coupled.png) |

| Base `Inkling-2-Mini` (Holdout LiDAR) | RL Step 8 `audio_to_visual` (Zero-Shot LiDAR, `aes=0.599`) | RL Final `coupled_av` (Zero-Shot LiDAR, `style=0.824`) |
|---|---|---|
| ![Base LiDAR](assets/base_holdout_lidar.png) | ![RL Step 8 LiDAR](assets/rl_step8_holdout_lidar.png) | ![RL Final LiDAR](assets/rl_final_holdout_lidar_coupled.png) |

Live playable versions of both RL Final zero-shot `coupled_av` artifacts (`reports/showcase/rl_final_ferrofluid_coupled.json` and `reports/showcase/rl_final_lidar_coupled.json`) are bundled directly in `player/presets.js`.
