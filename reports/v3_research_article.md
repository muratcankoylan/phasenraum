# PHASENRAUM v3: Multi-Style Two-Pass Audiovisual Shader Synthesis via Multi-Turn Multimodal RL

## Executive Summary

PHASENRAUM v3 trains a small reasoning model (`thinkingmachines/Inkling-2-Mini`, LoRA rank 32) via two-turn multimodal reinforcement learning (`stable_reinforce`) on Thinking Machines Tinker to author complete two-pass GLSL 330 / WebGL2 (`Buffer A` RGBA16F ping-pong simulation + `Image` compositing pass) music visualizers from scratch across 6 distinct visual styles (4 training styles and 2 strict zero-shot holdout styles) and 7 musical genres (`techno`, `ambient`, `idm`, `dnb`, `orchestral`, `jazz`, `hiphop`).

On a strict disjoint-artist holdout benchmark (`n=36` episodes: 24 seen-style + 12 zero-shot-style across 42 unseen artists and 7 genres, `seed=2026`), the final Stage-2 RL checkpoint (`rl_r2_step110`, 230 total optimizer steps, `$206.15` total policy training spend):

- Raises 2-pass GPU compilation and anti-hack pass rate from `77.8%` (`33.3%` Turn-1 first-shot) on base `Inkling-2-Mini` to `100.0%` (`88.9%` Turn-1 first-shot, `100.0%` Turn-1 on both zero-shot holdout styles).
- Raises overall composite reward from `0.327 [0.259, 0.391]` to `0.514 [0.477, 0.549]` at `K=1` (+57.2%) and `0.566 [0.530, 0.601]` under strict zero-oracle verifier-guided `Best-of-4`.
- Generalizes cleanly to the 2 strict zero-shot holdout styles (`lidar_topography_grid` and `analog_oscilloscope_crt`), reaching `0.536 [0.482, 0.594]` at `K=1` and `0.602 [0.558, 0.648]` at `Best-of-4` (`0.690` 15 FPS micro beat-sync, `0.512` clean CC0 visual craft).
- Wins `80.6% [68.1%, 91.7%]` head-to-head against base `Inkling-2-Mini` (`83.3%` seen, `75.0%` zero-shot), `66.7% [52.8%, 80.6%]` against untrained frontier `Inkling-2-Small` at matched effort (`75.0% [54.2%, 95.8%]` zero-shot), and `66.7% [52.8%, 79.2%]` at `K=1` against 4x test-time compute `Base Inkling-2-Mini (Best-of-4)` under a position-debiased native video+audio `Inkling-Small` judge.
- Surpasses hand-coded deterministic gold baselines on overall style specificity (`0.318` at `K=1`, `0.395` at `Best-of-4` vs `0.315` gold), on overall 15 FPS micro beat-sync at `Best-of-4` (`0.581` vs `0.558` gold), and achieves `50.0%` (`75.0%` at `Best-of-4`) blind judge win rate against gold on `brutalist_raymarch_arch` and `50.0%` (`58.3%` at `Best-of-4`) on `volumetric_laser_haze`.

**Primary Production Checkpoint URI**: `tinker://7a32d7ec-7b8d-55d0-8661-dcc59b04e0c2:train:0/sampler_weights/final` (`rl_r2_step110`, 230 cumulative steps).

---

## 1. Engineering Problems Solved From v2 to v3

PHASENRAUM v2 demonstrated full-song audiovisual RL on a single techno macro-fluid style, but exposed five structural weaknesses that v3 resolves at the architecture level:

1. **Circular Visual Anchors**: v2 anchored DINOv3/SigLIP2 aesthetic embeddings to copyrighted video screenshots and self-rendered shader baselines. v3 replaces the entire reference bank with 48 verified `CC0` / `Public Domain Mark (PDM)` positive photographs and scientific images (8 per style across 6 styles) plus 16 verified `CC0`/`PDM` anti-hacking negatives (neon stock, rainbow gradients, cluttered noise), with zero gold shader renders inside the reward target bank.
2. **Locked Fluid Prelude**: v2 constrained the policy to customize a single pre-built macro-fluid shader prelude. v3 replaces the locked engine with an open 2-pass renderer (`Buffer A` RGBA16F ping-pong state + `Image` compositing pass) backed only by a style-neutral `stdlib.glsl` math utility library (`sdBox`, `sdSphere`, `fbm`, `curl2D`, `acesToneMap`, `advectA`). The policy must write genuine SDF raymarching, reaction-diffusion PDEs, volumetric ray accumulation, LiDAR iso-contours, or CRT phosphor persistence from scratch.
3. **Additive Pareto Collapse**: In v2 Stage 2, additive reward weighting allowed aesthetic scores to rise while 15 FPS micro beat-sync collapsed (`0.508 -> 0.337`). v3 replaces additive terms with soft-floor multiplicative gating (`sync_gate`, `craft_gate`, `judge_gate`) so visual craft and judge scores are damped whenever beat-sync falls below floor, and vice versa.
4. **Still-Image Judge Blindness**: Judging only 6 still chapter frames misses flicker, dropped beats, and dead kinetics. v3 renders both a 6-chapter full-song arc contact sheet (`arc_sheet.png`) and an 8-frame beat-locked Drop motion strip (`motion_strip.png`, red frame borders on acoustic kick peaks) and feeds both alongside native drop/breakdown WAV clips to `thinkingmachines/Inkling-Small` with A/B position debiasing.
5. **Single-Genre Overfitting & Reasoning Truncation**: v3 expands to 154 permissive CC full-length tracks across 7 genres (0 artist overlap between train and holdout) and calibrates reasoning effort and token budget empirically (`effort=0.5, max_tokens=10240`) to eliminate Turn-1 completion truncation.

---

## 2. Dataset, Visual Bank, and System Architecture

### 2.1 Multi-Genre Disjoint-Artist Permissive CC Audio Corpus

Built via `phasenraum/v3/build_v3_dataset.py` from Internet Archive Netlabels with strict programmatic license enforcement (`CC0`, `CC-BY`, `CC-BY-SA` only; all `NC`/`ND` licenses rejected at ingest):

- **Total tracks**: `154` full-length tracks (`107` train from `86` unique artists; `47` holdout from `42` unique artists; **0 artist overlap**).
- **License breakdown**: `71` `CC-BY`, `46` `CC-BY-SA`, `37` `CC0`.
- **Genre balance (train / holdout)**: `techno` (16/6), `ambient` (16/6), `orchestral` (16/6), `dnb` (15/7), `hiphop` (15/7), `idm` (15/7), `jazz` (14/8).
- **Audio features (`phasenraum/v3/audio_analyzer.py`)**: Full-song 10 Hz normalized trajectories (`sub`, `low_mid`, `high_mid`, `high`, `energy`, `kick_env`, `onset`, `harmonic`, `percussive`, `centroid`, `section_energy`), structural chapter segmentation (`intro`, `groove`, `build`, `drop`, `breakdown`, `climax`, `outro`), 1024x512 3-panel visual score sheet (`Log-Mel`, `HPSS`, `chapter energy`), and per-section `laion/clap-htsat-unfused` musical timbre tags.

### 2.2 Clean Non-Circular CC0/PDM Visual Style Taxonomy

Six distinct generative visual styles separated into 4 training styles and 2 strict zero-shot holdout styles (`phasenraum/v3/styles.py`):

| Style ID | Split | Target Graphics Technique | Clean CC0/PDM Bank |
|---|---|---|---|
| `macro_fluid_mineral` | Train | Advected curl-noise liquid mineral reliefs in `Buffer A` | 7 PDM, 1 CC0 |
| `brutalist_raymarch_arch` | Train | 3D SDF raymarched concrete monoliths + volumetric light shafts | 6 CC0, 2 PDM |
| `volumetric_laser_haze` | Train | Atmospheric haze accumulation + collimated laser planes | 5 CC0, 3 PDM |
| `reaction_diffusion_bio` | Train | Two-chemical Gray-Scott / Turing PDE in `Buffer A` | 6 PDM, 2 CC0 |
| `lidar_topography_grid` | Zero-Shot Holdout | Topographic elevation iso-contours + LiDAR scan sweep | 6 PDM, 2 CC0 |
| `analog_oscilloscope_crt` | Zero-Shot Holdout | Phosphor persistence trails + beam waveform + CRT scanlines | 5 PDM, 3 CC0 |

Training loads strictly `data/v3_dataset/anchors_train.json` (4 train styles only) so holdout styles never leak into contrastive negatives or centroids during RL. Evaluation uses `data/v3_dataset/anchors_eval.json` across all 6 styles. Embeddings use FP32 `timm/vit_large_patch16_dinov3.lvd1689m` + BF16 `google/siglip2-so400m-patch14-384` (available both on Modal via `phasenraum-scorer` and locally via `phasenraum/v3/local_scorer.py`).

### 2.3 Two-Pass GPU Sandbox, Anti-Hack Telemetry, and Multiplicative Reward

Each candidate program (`V3VisualProgram`) outputs `buffer_a_glsl` (writing `vec4` to RGBA16F ping-pong `uBufferA`), `image_glsl` (compositing `vec3` final RGB), 3 to 7 C2 quintic-interpolated chapter states (`palette`, `gain`, `motion_scale`, `mood`), and 5 named live parameters (`uP0..uP4`).

1. **Static AST Gate (`phasenraum/v3/ast_gate.py`)**: Rejects disallowed syntax, missing signatures, excessive line counts, non-constant loop bounds, unused `uP0..uP4`, and uncoupled audio uniforms.
2. **Hardware ModernGL Verification (`phasenraum/v3/renderer.py`)**:
   - Compiles and executes both GLSL passes with `stdlib.glsl`.
   - Renders 6-chapter `arc_sheet.png` (measuring macro chapter contrast, chiaroscuro luminance balance, and palette progression).
   - Evaluates 15 FPS drop beat-sync (`micro_sync_score`) against three counterfactual controls: **silent audio**, **time-swapped audio** (wrong song envelope), and **frozen time** (rejecting `sin(uTime)` fake pulsing).
   - Evaluates temporal continuity (penalizing strobing frame-diff saturation) and live parameter perturbation (`param_edit_score` across `uP0..uP4`).
3. **Multiplicative Soft-Floor Reward (`phasenraum/v3/reward.py`)**:
   - **Stage 1 (`R1`, Steps 0-119)**: Balanced reliability and Pareto coupling (`sync_floor=0.40`, `craft_floor=0.40`, `judge_gate` threshold `0.18`).
   - **Stage 2 (`R2`, Steps 120-229)**: Judge-dominant curriculum with tighter floors (`sync_floor=0.48`, `craft_floor=0.48`, `judge_threshold=0.10`):
     `R = 0.46 * (r_judge * judge_gate) + 0.22 * (r_craft * sync_gate) + 0.20 * (r_micro * craft_gate) + 0.06 * r_macro + 0.04 * r_cont + 0.02 * r_param`
   - **Group Anti-Collapse Penalty**: Pairwise GLSL AST token Jaccard similarity across each `G=6` rollout group damps clones when max Jaccard exceeds threshold.
   - **Standardized Evaluation Scale**: Mid-training `eval_ds` and all `eval_v3.py` benchmarks score on the fixed Stage-1 scale so every checkpoint and baseline is strictly apples-to-apples.

---

## 3. Training Dynamics and Empirical Findings

### 3.1 Turn-1 Effort & Token Budget Calibration

Early pilot RL at `effort=0.7, max_tokens=8192` suffered `71%` Turn-1 truncation (`t1_pass_rate=5.6%`) because authoring two coupled GLSL passes plus chapter timelines and reasoning trace exceeded 8,192 tokens. Calibrating to `effort=0.5, max_tokens=10240` (and adding explicit GLSL 330 `texture()` and `uP0..uP4` syntax guidance in `phasenraum/v3/prompts.py`) produced an immediate 7x jump in Turn-1 first-shot pass rate on Step 0 (`5.6% -> 38.9%`), unlocked genuine Turn-2 visual self-refinement on rendered `arc_sheet.png` and `motion_strip.png` images, and cut per-step cost by ~25%.

### 3.2 Two-Stage RL Curriculum (`230` Optimizer Steps, `8,280` Trajectories)

| Stage | Steps | Trajectories | LR Mult | Sampled Tokens | Trained Tokens | Policy Cost (USD) | Final Group AST Jaccard |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stage 1 (`R1`, `v3_universal_rl_r1`) | 120 | 4,320 | `0.14` | 60.32M | 102.43M | `$113.64` | `0.059` |
| Stage 2 (`R2`, `v3_universal_rl_r2`) | 110 | 3,960 | `0.11` | 49.00M | 83.11M | `$92.51` | `0.070` |
| **Total** | **230** | **8,280** | - | **109.31M** | **185.54M** | **`$206.15`** | **`0.070`** |

Key training observations across the 230-step trajectory:

- **Zero Pareto Collapse**: Unlike v2, 15 FPS micro beat-sync, clean CC0 visual craft, and style specificity rose together across all 230 steps while multiplicative `sync_gate` stayed above `0.90`.
- **Zero Mode Collapse**: Group max AST Jaccard stayed tightly bounded at `0.05-0.07` throughout both stages, preserving structural shader diversity needed for test-time scaling.
- **Emergent Token Compression**: Average action tokens per turn decreased from `~7,200+` at initialization to `5,923` at Step 230 while Turn-1 first-shot pass rate climbed from `38.9%` to `77.8%` on train batches (`88.9%` on holdout).

![PHASENRAUM v3 RL Learning Curve](v3_plots/rl_learning_curve.png)

---

## 4. Holdout Benchmark Results (`n=36` Disjoint-Artist Episodes)

All models were evaluated on the identical 36-episode balanced holdout split (`24` seen-style episodes across 4 styles + `12` strict zero-shot episodes across 2 unseen styles, `seed=2026`, 7 genres, 0 train-artist overlap). Confidence intervals are 95% nonparametric bootstrap intervals (`2,000` resamples).

### 4.1 Main Progression & Zero-Oracle Test-Time Scaling

| Model / Setting | Pass (T1) | Overall Reward `[95% CI]` | Seen Rew | 0-Shot Rew | 15 FPS Sync | CC0 Craft | Style Spec | Blind Win vs Gold `[95% CI]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Inkling-Small + Native Audio` (untrained) | `25.0%` (`5.6%`) | `0.076 [0.034, 0.122]` | `0.034` | `0.160` | `0.203` | `0.058` | `0.037` | `0.0% [0.0%, 0.0%]` |
| `Base Inkling-2-Mini` (`e0.7/8k`, `K=1`) | `63.9%` (`25.0%`) | `0.228 [0.169, 0.290]` | `0.216` | `0.253` | `0.194` | `0.203` | `0.140` | `2.8% [0.0%, 8.3%]` |
| `Base Inkling-2-Mini` (`e0.5/10k`, `K=1`) | `77.8%` (`33.3%`) | `0.327 [0.259, 0.391]` | `0.311` | `0.360` | `0.287` | `0.294` | `0.234` | `6.9% [1.4%, 13.9%]` |
| `Base Inkling-2-Mini` (`e0.5/10k`, `BoK-4`) | `97.2%` (`-`) | `0.447 [0.409, 0.481]` | `0.441` | `0.460` | `0.427` | `0.378` | `0.234` | `9.7% [4.2%, 16.7%]` |
| `Frontier Inkling-2-Small` (`e0.5/10k`, `K=1`) | `86.1%` (`55.6%`) | `0.405 [0.343, 0.463]` | `0.414` | `0.387` | `0.398` | `0.363` | `0.250` | `12.5% [4.2%, 23.6%]` |
| `Frontier Inkling-2-Small` (`e0.7/8k`, `K=1`) | `88.9%` (`52.8%`) | `0.432 [0.370, 0.489]` | `0.408` | `0.481` | `0.395` | `0.406` | `0.279` | `19.4% [8.3%, 31.9%]` |
| `RL R1 Step 50` (`e0.5/10k`, `K=1`) | `97.2%` (`61.1%`) | `0.422 [0.378, 0.465]` | `0.420` | `0.426` | `0.390` | `0.352` | `0.215` | `11.1% [4.2%, 20.8%]` |
| `RL R1 Step 120` (`e0.5/10k`, `K=1`) | `97.2%` (`77.8%`) | `0.452 [0.407, 0.500]` | `0.478` | `0.400` | `0.415` | `0.390` | `0.282` | `20.8% [9.7%, 33.3%]` |
| `RL R2 Step 25` (total 145, `K=1`) | `94.4%` (`77.8%`) | `0.466 [0.409, 0.522]` | `0.464` | `0.471` | `0.427` | `0.406` | `0.345` | `27.8% [15.3%, 40.3%]` |
| `RL R2 Step 75` (total 195, `K=1`) | `97.2%` (`88.9%`) | `0.443 [0.402, 0.479]` | `0.427` | `0.474` | `0.400` | `0.375` | `0.274` | `13.9% [5.6%, 22.2%]` |
| **`RL R2 Step 110` (total 230, `K=1`)** | **`100.0%` (`88.9%`)** | **`0.514 [0.477, 0.549]`** | **`0.502`** | **`0.536`** | **`0.467`** | **`0.409`** | **`0.318`** | **`27.8% [15.3%, 40.3%]`** |
| **`RL R2 Step 110` (`BoK-4` Zero-Oracle)** | **`100.0%`** | **`0.566 [0.530, 0.601]`** | **`0.548`** | **`0.602`** | **`0.581`** | **`0.451`** | **`0.395`** | **`30.6% [18.1%, 43.1%]`** |
| `Gold Baselines` (hand-coded reference) | `100.0%` | `0.603 [0.574, 0.631]` | `0.570` | `0.669` | `0.558` | `0.463` | `0.315` | reference |

**Zero-Oracle Test-Time Scaling Note**: `BoK-4` (`--best-of-k 4`) samples 4 independent 2-turn rollouts in parallel, ranks candidates strictly using the judge-free deterministic verifier (`compute_v3_judge_free_quality`: GPU pass + counterfactual 15 FPS sync + clean CC0 craft + macro arc + continuity + param sensitivity), and calls the blind `Inkling-Small` judge exactly once on the selected winner. Single-rollout RL (`K=1`, `0.514`, `27.8%` win vs gold) beats 4x base test-time scaling (`0.447`, `9.7%` win vs gold) across every metric.

![PHASENRAUM v3 Holdout Benchmark Comparison](v3_plots/benchmark_comparison.png)

### 4.2 Direct Blind Video+Audio Head-to-Head (`n=36`, Position-Debiased)

Each pair is judged twice (A/B and B/A) with native drop/breakdown WAV clips by `thinkingmachines/Inkling-Small`:

| Matchup (Model A vs Model B) | Overall Win Rate `[95% CI]` | Seen Styles (`n=24`) `[95% CI]` | Zero-Shot Styles (`n=12`) `[95% CI]` |
|---|---:|---:|---:|
| **`v3 RL R2 (K=1)` vs `Base Inkling-2-Mini (e0.5, K=1)`** | **`80.6% [68.1%, 91.7%]`** | **`83.3% [66.7%, 95.8%]`** | **`75.0% [50.0%, 95.8%]`** |
| **`v3 RL R2 (K=1)` vs `Base Inkling-2-Mini (BoK-4)`** | **`66.7% [52.8%, 79.2%]`** | **`68.8% [50.0%, 85.4%]`** | **`62.5% [41.7%, 83.3%]`** |
| **`v3 RL R2 (K=1)` vs `Frontier Inkling-2-Small (e0.5, K=1)`** | **`66.7% [52.8%, 80.6%]`** | **`62.5% [43.8%, 79.2%]`** | **`75.0% [54.2%, 95.8%]`** |
| **`v3 RL R2 (BoK-4)` vs `Base Inkling-2-Mini (BoK-4)`** | **`62.5% [48.6%, 76.4%]`** | **`58.3% [39.6%, 77.1%]`** | **`70.8% [50.0%, 87.5%]`** |
| **`v3 RL R2 (K=1)` vs `Frontier Inkling-2-Small (e0.7, K=1)`** | **`59.7% [45.8%, 73.6%]`** | **`70.8% [54.2%, 87.5%]`** | `37.5% [16.7%, 58.3%]` |
| `v3 RL R2 (Step 230)` vs `v3 RL R1 (Step 120)` | `48.6% [34.7%, 62.5%]` | `45.8% [29.2%, 62.5%]` | `54.2% [29.2%, 79.2%]` |

![PHASENRAUM v3 Blind Video+Audio Head-to-Head](v3_plots/h2h_comparison.png)

### 4.3 Per-Style Breakdown (`n=6` Holdout Episodes per Style)

| Style (Split) | Base Mini `K=1` (Rew / Win) | Frontier Small `e0.7` (Rew / Win) | RL R2 `K=1` (Rew / Sync / Win) | RL R2 `BoK-4` (Rew / Sync / Win) | Gold Baseline (Rew / Sync) |
|---|---|---|---|---|---|
| `macro_fluid_mineral` (Seen) | `0.296` / `8.3%` | `0.519` / `16.7%` | `0.516` / `0.482` / `33.3%` | `0.526` / `0.591` / `8.3%` | `0.685` / `0.659` |
| `brutalist_raymarch_arch` (Seen) | `0.356` / `25.0%` | `0.345` / `33.3%` | **`0.525` / `0.422` / `50.0%`** | **`0.640` / `0.521` / `75.0%`** | `0.500` / `0.361` |
| `volumetric_laser_haze` (Seen) | `0.386` / `0.0%` | `0.409` / `25.0%` | **`0.590` / `0.448` / `50.0%`** | **`0.627` / `0.487` / `58.3%`** | `0.564` / `0.379` |
| `reaction_diffusion_bio` (Seen) | `0.207` / `8.3%` | `0.358` / `0.0%` | `0.378` / `0.478` / `0.0%` | `0.399` / `0.509` / `0.0%` | `0.531` / `0.521` |
| `lidar_topography_grid` (0-Shot) | `0.236` / `0.0%` | `0.446` / `16.7%` | **`0.519` / `0.432` / `25.0%`** | **`0.578` / `0.677` / `25.0%`** | `0.626` / `0.706` |
| `analog_oscilloscope_crt` (0-Shot) | `0.484` / `0.0%` | `0.515` / `25.0%` | `0.554` / `0.539` / `8.3%` | **`0.627` / `0.702` / `16.7%`** | `0.712` / `0.723` |

### 4.4 Per-Genre Generalization (`rl_r2_step110`, `K=1`, Disjoint Artists)

All 7 unseen-artist genres hit `100.0%` 2-pass GPU compilation and anti-hack pass rate:

| Genre | Episodes | Pass Rate | Composite Reward | 15 FPS Micro Sync | Clean CC0 Craft | Blind Win vs Gold |
|---|---:|---:|---:|---:|---:|---:|
| `idm` | 5 | `100.0%` | `0.603` | `0.582` | `0.422` | `50.0%` |
| `ambient` | 5 | `100.0%` | `0.539` | `0.444` | `0.348` | `40.0%` |
| `hiphop` | 6 | `100.0%` | `0.526` | `0.525` | `0.422` | `25.0%` |
| `techno` | 5 | `100.0%` | `0.516` | `0.515` | `0.413` | `20.0%` |
| `orchestral` | 5 | `100.0%` | `0.494` | `0.468` | `0.456` | `30.0%` |
| `dnb` | 4 | `100.0%` | `0.476` | `0.326` | `0.429` | `25.0%` |
| `jazz` | 6 | `100.0%` | `0.444` | `0.383` | `0.381` | `8.3%` |

### 4.5 Visual Verification (Before / Gold / RL Across All 6 Styles)

![PHASENRAUM v3 Six-Style Before/After Showcase](v3_plots/before_after_showcase.png)

Qualitative inspection across all 6 styles confirms that the trained policy authors distinct, style-appropriate 2-pass GLSL rather than a single generic shader:

- `brutalist_raymarch_arch`: True 3D SDF box/column raymarching with volumetric shafts and coherent corridor camera motion (`10` lines `Buffer A` + `66` lines `Image`).
- `volumetric_laser_haze`: Collimated laser planes cutting through dark advected fog with beat-locked beam width and chapter color arcs.
- `macro_fluid_mineral`: Sculpted obsidian-and-gold curl-advected fluid reliefs with specular highlights.
- `lidar_topography_grid` (Zero-Shot): Elevation iso-contour rings with rotating radial LiDAR scan sweep and elevation colormap transitions (`17` lines `Buffer A` + `33` lines `Image`), compared to base `Inkling-2-Mini` washing out to saturated white noise.
- `analog_oscilloscope_crt` (Zero-Shot): Green and amber phosphor persistence traces with scanline mask and bass-coupled beam amplitude (`17` lines `Buffer A` + `26` lines `Image`), compared to base `Inkling-2-Mini` clipping to blown-out white.

---

## 5. Honest Failure Modes and Architectural Trade-Offs

1. **`reaction_diffusion_bio` PDE Warmup Bottleneck**: Our sandbox warms up `Buffer A` for 18 frames before sampling each chapter frame. That budget is sufficient for fluid advection, raymarching, lasers, LiDAR sweeps, and CRT phosphor decay, but too short for Gray-Scott reaction-diffusion PDEs to nucleate sharp Turing labyrinths from a center seed. Combined with a SigLIP2 embedding gap between CC0 biological microscopy photographs and procedural PDE renders (even hand-coded gold achieves `style_spec=0.000` on this style), `reaction_diffusion_bio` remained the lowest-scoring style (`0.378` at `K=1`, `0.0%` win vs gold). Fix for v4: increase PDE warmup to 60-90 frames for iterative `Buffer A` styles or run multi-step sub-iteration per frame.
2. **Proxy-vs-Judge Divergence Under Judge-Free `BoK-4` on `macro_fluid_mineral`**: On `brutalist_raymarch_arch` (`50.0% -> 75.0%`), `volumetric_laser_haze` (`50.0% -> 58.3%`), and `analog_oscilloscope_crt` (`8.3% -> 16.7%`), zero-oracle `BoK-4` lifted both verifier scores and blind judge wins. On `macro_fluid_mineral`, however, optimizing purely for the judge-free verifier lifted `sync` (`0.482 -> 0.591`) and `style_spec` (`0.515 -> 0.569`) while dropping blind judge win rate vs gold (`33.3% -> 8.3%`). High-amplitude flicker or sharp specular contrast can maximize 15 FPS energy correlation while looking harsher to the video judge.
3. **Stage 2 vs Stage 1 Head-to-Head Trade-Off**: Stage 2 (`rl_r2_step110`) improved every deterministic verifier metric over Stage 1 (`rl_r1_step120`) (`reward 0.452 -> 0.514`, `pass 97.2% -> 100.0%`, `T1 77.8% -> 88.9%`, `zero-shot reward 0.400 -> 0.536`, `blind win vs gold 20.8% -> 27.8%`), yet direct R2-vs-R1 head-to-head was `48.6%` overall (`54.2%` zero-shot, `45.8%` seen). Stage 2 clearly improved reliability, beat-sync, and zero-shot transfer, while seen-style visual aesthetics plateaued near the Stage-1 peak.
4. **Native-Audio Policy vs Score-Sheet Reasoning Model**: Giving `Inkling-Small` raw WAV clips directly (`frontier_inkling_small_audio`) yielded `25.0%` compilation pass rate and `0.076` reward because `Inkling-Small` is a non-reasoning multimodal model that struggles to write bug-free 2-pass GLSL 330. Decoupling perception (deterministic audio analyzer + LAION-CLAP + visual score-sheet) from shader synthesis (`Inkling-2-Mini` reasoning policy) while reserving `Inkling-Small` for blind native-audio+video judging proved substantially stronger.
5. **Tinker Proprietary Checkpoint Export**: `thinkingmachines/Inkling-2-Mini` LoRA adapters reside on Tinker storage and are shared across Tinker organizations via `RestClient.publish_checkpoint_from_tinker_path` rather than raw `.safetensors` export (`get_external_weights_urls` only serves `/external_weights/` uploads). The open-source release bundle (`release_bundle/phasenraum_v3`) ships full `weights_manifest.json`, CC0/CC-BY manifests, Trackio training traces, evaluation reports, and the zero-Modal local scorer so any researcher can reproduce or evaluate the checkpoint directly.

---

## 6. Reproducibility & Live Studio

### Launch the v3 Two-Pass WebGL2 Live-Coding Studio

```bash
uv run python scripts/serve_v3_studio.py --host 127.0.0.1 --port 8083
# Open http://127.0.0.1:8083
```

The studio pins `tinker://7a32d7ec-7b8d-55d0-8661-dcc59b04e0c2:train:0/sampler_weights/final` (`effort=0.5`, `max_tokens=10240`), streams live Turn-1/Turn-2 reasoning and GPU verification over SSE, hot-loads `Buffer A` + `Image` into WebGL2 synchronized to WebAudio FFT and 10 Hz acoustic curves, and exports 1280x720@30fps H.264+AAC MP4s.

### Reproduce Training & Holdout Evaluation (Modal or Zero-Modal Local)

```bash
# Non-GPU unit suite + v3 local GPU/MP4/Studio pipeline tests
uv run pytest -v -m "not gpu"
uv run pytest -v tests/test_v3_pipeline.py

# Stage 1 (120 steps) -> Stage 2 (110 steps) multi-turn RL on Tinker
uv run python -m phasenraum.v3.train_rl --steps 120 --batch-groups 6 --group-size 6 --effort 0.5 --max-tokens 10240 --lr-mult 0.14 --reward-stage stage1 --log-dir artifacts/v3_universal_rl_r1
uv run python -m phasenraum.v3.train_rl --steps 110 --batch-groups 6 --group-size 6 --effort 0.5 --max-tokens 10240 --lr-mult 0.11 --reward-stage stage2 --resume-weights <R1_FINAL_WEIGHTS_URI> --log-dir artifacts/v3_universal_rl_r2

# Holdout evaluation (add --local for zero-Modal local DINOv3+SigLIP2 scoring; add --best-of-k 4 for test-time scaling)
uv run python -m phasenraum.v3.eval_v3 \
  --label rl_r2_step110 \
  --model thinkingmachines/Inkling-2-Mini \
  --checkpoint tinker://7a32d7ec-7b8d-55d0-8661-dcc59b04e0c2:train:0/sampler_weights/final \
  --effort 0.5 --max-tokens 10240 --seen-per-style 6 --holdout-per-style 6 --seed 2026 \
  --out-dir reports/v3_eval/rl_r2_step110

# Render 720p30 H.264+AAC showcase MP4s across all 6 styles
uv run python scripts/render_v3_showcase.py --eval-dir reports/v3_eval/rl_r2_step110 --out-dir reports/v3_showcase
```
