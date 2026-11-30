# Training PHASENRAUM v2: Two-Turn Multimodal RL for Full-Song Audio-to-GLSL Live-Coding

Muratcan Koylan | November 2026

## Abstract

PHASENRAUM v2 is a live-coding audiovisual policy trained to direct complete 3 to 6 minute electronic tracks as single uninterrupted GLSL ES 3.00 visual programs. Given a full track's visual-acoustic score sheet (Log-Mel spectrogram, harmonic/percussive energy curves, and structural chapter boundaries), a `thinkingmachines/Inkling-2-Mini` student policy (`26.4B` total / `5.4B` active parameters, LoRA `rank=32`, pinned `effort=0.7`) emits a structured `SongVisualProgram` JSON artifact containing per-chapter fluid choreography, interactive slider parameters, and custom GLSL code. In a two-turn execution loop, the policy inspects its own 6-chapter ModernGL renders and beat-sync diagnostics, then revises both palettes and shader math.

Across two asynchronous `stable_reinforce` RL rounds on Tinker (`50` optimizer steps, `34.76M` trained tokens, `15.1` minutes combined training wall-clock, USD `39.10` total Tinker spend) scored by headless Modal EGL containers, fused FP32 DINOv3 ViT-L/16 + BF16 SigLIP 2 SO400M embeddings, counterfactual beat-sync tests, and a position-debiased `thinkingmachines/Inkling-Small` native audio+vision pairwise judge, the production checkpoint (`R1 Step 20`) improves strict disjoint-artist holdout reward by `+30.4%` (`0.4449` -> `0.5801`), 15 FPS micro beat-sync by `+51.2%` (`0.3356` -> `0.5075`), macro chapter arc alignment by `+33.1%` (`0.6406` -> `0.8525`), and pairwise story win rate against hand-crafted gold shaders by `2.6x` (`7.1%` -> `18.8%`, reaching `25.0%` / `3.5x` in Round 2).

This report covers the system architecture, reward formulation, infrastructure failure modes, an empirical multi-objective Pareto trade-off between Round 1 and Round 2, and a post-training reward-hacking vulnerability caught during code review.

---

## 1. Problem Framing: Why Full-Song Audio-to-GLSL Needs Two Layers

PHASENRAUM v0.1.0 trained `Inkling-2-Mini` to synthesize coupled 6-second WebGL2 fragment shaders and Node DSP loops across 10 discrete underground techno visual styles. While v0.1.0 validated multi-turn RL over an execution sandbox (`+37.5 pp` coupled audio-visual pass rate on zero-shot holdout styles), it exposed two structural limits for full-length songs:

1. **Single-shot shader collapse on long timelines.** Asking a language model to write a raw 150-line fragment shader from scratch for a 5-minute track produces either static looping textures (ignoring intro, build, drop, breakdown, and outro structure) or hard conditional branches (`if (uSongTime > 60.0)`) that create jarring visual cuts.
2. **Gate-only rejection-sampled SFT destroys visual priors.** During v0.1.0 Stage 1, we synthesized 26 verified 2-turn trajectories with `Inkling-Small` filtered on sandbox pass (`res2.ok`) and fine-tuned a LoRA SFT warm-start (`lr=3.24e-4`, 3 epochs). Mean holdout reward dropped from `0.2631` (Base) to `0.0722` (SFT), and contrastive style margin inverted from `+0.0717` to `-0.0551`. Contact sheets showed visual minimalism collapse: short, compiler-safe single rings and flat monochrome bands survived the gate filter disproportionately and overwrote the base model's geometry prior.

PHASENRAUM v2 addresses both problems by skipping SFT warm-start completely (running RL directly from base `Inkling-2-Mini`) and splitting the rendering pipeline into a **locked physical optics prelude** plus **model-generated choreography and field kernels**:

- **Locked Prelude (`phasenraum/v2/macro_fluid_prelude.glsl`, 339 lines):** Runs identically under headless ModernGL `#version 330 core` (training and offline MP4 export) and browser WebGL2 `#version 300 es`. It implements 11 incompressible fluid and material primitives (`fbm`, `ridgedFbm`, `curlFlow`, `fluidWarp`, `dropletLens`, `filamentRidge`, `micaGlint`, `inkIrisField`, `prevAdvect`, `macroFluidBase`, `acesToneMap`), finite-difference 3D liquid heightfield normals, a dual-light studio specular rig, Fresnel sheen, obsidian cavity occlusion, and ACES filmic tone mapping.
- **Model Action Space (`SongVisualProgram` in `phasenraum/v2/schema.py`):** A single JSON object containing:
  - `params`: 3 to 5 live performance sliders mapped strictly to positional uniforms `uP0..uP4`.
  - `chapters`: 4 to 7 `VisualChapter` states aligned to the song's detected musical structure. Each chapter specifies a normalized 5-motif simplex (`dust_nebula`, `obsidian_spark`, `ink_iris`, `gold_mica`, `mercury_copper`), a 4-stop mineral RGB palette (`c_void`, `c_body`, `c_mica`, `c_highlight`), and 10 fluid physics coefficients (`viscosity`, `turbulence`, `flow_speed`, `fold_scale`, `gloss`, `mica_sparkle`, `iris_radius`, `relief`, `reactivity`, `void_mask`). At runtime, `SongVisualProgram.evaluate_chapter_state(t)` blends neighboring chapters with quintic Hermite splines (`6s^5 - 15s^4 + 10s^3`), eliminating hard cuts across the entire track.
  - `visual_glsl`: Custom GLSL ES 3.00 implementing `vec3 songField(vec2 p, float t)` (returning `(height, pigmentMix, ridgeMask)`) and `vec3 songGrade(vec3 litCol, vec3 normal, float height, float pigment, float ridge, vec2 uv, float t)` (post-lighting advection and mineral grading via `prevAdvect`).

**Architectural trade-off:** Locking the physical optics prelude restricts PHASENRAUM v2 to a continuous macro-fluid photographic aesthetic rather than arbitrary 3D SDF or wireframe scenes. In exchange, the RL policy spends its capacity on temporal narrative arcs, chapter palette contrast, and acoustic shockwave coupling instead of rediscovering lighting math and ACES tone mapping from scratch.

---

## 2. Dataset Hygiene and Full-Song Acoustic Conditioning

All training and evaluation tracks come from Internet Archive Creative Commons Netlabels (`collection:netlabels`) via `phasenraum/v2/build_v2_dataset.py`. The ingestion gate enforces permissive licensing programmatically (`CC-BY`, `CC-BY-SA`, or `CC0`), automatically rejecting any item marked NonCommercial (`NC`) or NoDerivatives (`ND`).

The v2 corpus contains 16 full-length electronic and techno tracks (165s to 360s, 99.4 to 143.6 BPM), partitioned with zero artist overlap:

- **Train split (`12` tracks):** `ia_mnf033_afm_sometimes_ep`, `ia_mnf022_dcm_elevacion`, `ia_mnf041_callejas_paramo`, `ia_mnf027_dsum_intimate`, `ia_em8`, `ia_gt233auxomaux_anthology2`, `ia_mns006_va_colores_parale`, `ia_er38prolific`, `ia_mnf036_insanity_circle_i`, `ia_mnf032_spirit_come_first`, `ia_mnf020_ruido_selecto_sec`, `ia_joat022`.
- **Strict disjoint-artist holdout split (`4` tracks):**
  - `ia_gt390fandorinprojet2` (`123.0 BPM`, `182s`, `6` chapters, `CC0`)
  - `ia_m3d049_baudofpassion_by_` (`143.6 BPM`, `312s`, `4` chapters, `CC-BY-SA 3.0`)
  - `ia_shoki005g` (`117.5 BPM`, `268s`, `6` chapters, `CC-BY 3.0`)
  - `ia_unfound88` (`99.4 BPM`, `281s`, `6` chapters, `CC-BY 4.0`)

### Visual-Acoustic Score Sheet Construction

`phasenraum/v2/audio_analyzer.py` decodes each track (native `soundfile.read` + `librosa.resample` fast path for uncompressed/lossless containers, `ffmpeg` fallback for MP3/AAC), runs HPSS harmonic/percussive decomposition, extracts 4-band log-mel energy (`sub`, `low_mid`, `high_mid`, `high`), `kick_env`, `onset`, and spectral `centroid` at 10 Hz, and computes a weighted multi-band novelty curve (`1.4 |dE| + 1.2 |dSub| + 0.7 |dHarm| + 0.6 |dCent|`). Local novelty peaks segment the song into 4 to 7 chapters labeled by musical role (`intro`, `groove`, `build`, `drop`, `breakdown`, `climax`, `outro`).

Note on short-clip edge cases: during PR review, automated analysis caught that the original minimum segment filter (`max(3.5, duration_sec * 0.05)`) collapsed uploaded clips between `2.5s` and `14s` down to 1 or 2 chapters, violating Pydantic's `min_length=3` schema constraint. `_segment_chapters` now scales `min_seg = max(0.4, min(3.5, duration_sec * 0.18))` below `24.0s` with an explicit 4-chapter fallback if `len(clean_bounds) < 4`.

For Turn 1 conditioning, the analyzer renders a `1024x512` Visual-Acoustic Score Sheet PNG (full-track Mel spectrogram overlaid with chapter boundaries, harmonic vs percussive envelopes, and BPM/role annotations) and exports representative 6-second WAV slices (`intro`, `drop`, `breakdown`) for the audio-native judge.

---

## 3. Two-Turn Execution Loop and Distributed GPU Infrastructure

### Episode Structure (`phasenraum/v2/env.py`)

Each RL episode runs 2 turns (`max_turns=2`, `max_tokens=8192`, `temperature=1.0` during training, pinned `effort=0.7`):

1. **Turn 1 (Design and Live-Code):** The policy receives `V2_SYSTEM_PROMPT`, the chapter summary table, the `1024x512` Visual-Acoustic Score Sheet PNG, and the bundled Macro-Fluid Reference Contact Sheet PNG (`phasenraum/v2/assets/macro_fluid_ref_sheet.png`). It outputs a complete `SongVisualProgram` JSON.
2. **Sandbox Execution:** The artifact is validated against the static AST gate and compiled on a headless ModernGL 330 GPU container. The sandbox renders:
   - 6 chronologically ordered chapter keyframes (each warmed for 6 ping-pong advection frames) composited into a `3x2` `arc_sheet.png` (`1152x432`).
   - A `48`-frame (`3.2s` at `15 FPS`) drop burst for frame-to-frame motion flux cross-correlation against audio envelopes.
   - Two `12`-frame counterfactual renders (silent audio and swapped audio) plus per-slider min/max perturbations.
   - A 2-panel `diagnostic.png` plotting macro chapter audio vs visual energy and drop-window kick envelope vs visual motion flux.
3. **Turn 2 (Visual Self-Critique and Repair):** If Turn 1 fails parsing, AST checks, or GLSL compilation, Turn 2 receives the exact compiler or gate diagnostic text and repairs the program. If Turn 1 passes, Turn 2 receives its own `arc_sheet.png`, `diagnostic.png`, and numeric telemetry line (`GATE=PASS | micro_sync=... | macro_arc=... | continuity=... | param_edit=...`), preserving the parsed Turn-1 `ThinkingPart` message for clean KV prefix extension under Tinker's `tml_v0` renderer.

The following verbatim Turn-2 trace from `R1 Step 20` on unseen holdout `ia_gt390fandorinprojet2` shows grounded multimodal self-critique after inspecting its Turn-1 contact sheet:

```text
Turn 1: GATE=PASS | aes=0.595 | macro_arc=0.780 (inter_ch_l1=0.1414) | param_edit=0.791
Turn 2 thought:
"Self-critique: arc evolves but CH3 build too washed/pale gold, CH4/CH5 look
washed-out beige rather than obsidian/copper molten. Tighten kick/sub coupling
(micro_sync 0.629). Increase contrast, darker voids, stronger kick response,
more ridges, more relief.
I'll revise:
- Palettes: darker, richer. CH3 build gold but keep obsidian depth - darken
  void, increase contrast. CH4/CH5 climax: darker body, more obsidian, stronger ridge.
- GLSL: increase kick ring amplitude, sub swell, ridge intensity, mica sparkle,
  sharper height contrast. Use pPulse more strongly on ring, pRelief on ridge."
Turn 2: GATE=PASS | aes=0.6118 | macro_arc=0.817 (inter_ch_l1=0.1529) | param_edit=0.807 | story_judge=1.00 (2-0 vs Gold)
```

### Modal Infrastructure Constraints and Fixes

Running `groups_per_batch=6`, `group_size=6` (36 concurrent 2-turn episodes = 72 GPU render + neural scoring passes per optimizer step) exposed three non-obvious GPU systems constraints:

1. **Single-input concurrency on EGL containers (`phasenraum/modal_apps/sandbox_app.py`):** ModernGL's headless EGL backend binds the OpenGL context to the `@modal.enter` thread via `eglMakeCurrent`. Enabling `@modal.concurrent` inside `SandboxWorker` causes cross-thread GL context corruption and segfaults. `SandboxWorker` must stay single-input concurrent per container (`gpu=["L4", "T4", "A10G"]`) and scale horizontally via `max_containers=32`.
2. **DINOv3 FP16 NaN overflow and `transformers>=5` CLAP breakage (`phasenraum/modal_apps/scorer_app.py`):** `timm/vit_large_patch16_dinov3.lvd1689m` overflows to `NaN` in FP16 on CUDA RoPE/LayerScale layers, so it is pinned strictly to FP32. `google/siglip2-so400m-patch14-384` runs in BF16 where supported (FP32 fallback), keeping total VRAM around `4.5 GB` (fitting T4/L4/A10G). `laion/clap-htsat-unfused` replaces `laion/larger_clap_music`, whose `enable_fusion: None` config fails under `transformers>=5`. Because `NeuralScorer` runs `@modal.concurrent(max_inputs=8)` across `max_containers=6`, all shared processor and GPU calls are serialized with a per-container `threading.Lock` and checked for finite outputs.
3. **Per-event-loop backpressure (`phasenraum/v2/env.py`):** Unbounded async fan-out from Tinker's RL driver triggers Modal container queue timeouts. `_V2_LOOP_SEMS` (keyed by event loop in a `WeakKeyDictionary`) bounds in-flight calls to `v2_sandbox=16`, `v2_scorer=8`, and `v2_judge=10`. Any transient RPC failure raises `V2SandboxInfraError` rather than assigning a false `0.0` reward.

---

## 4. Composite Reward Stack and Anti-Hacking Mechanisms

Every passing Turn-2 rollout is scored across six orthogonal axes (`phasenraum/v2/reward.py`):

\[
\text{core} = 0.24\,r_{\text{aes}} + 0.22\,r_{\text{micro}} + 0.18\,r_{\text{macro}} + 0.08\,r_{\text{cont}} + 0.24\,r_{\text{judge}} + 0.04\,r_{\text{param}}
\]

multiplied by a rolling 5-token GLSL AST-shingle Jaccard archive diversity factor (`div` in `[0.25, 1.0]`, preventing shader template collapse across groups) and a gentle compactness factor (`compact_mult = 1.0` up to 135 non-empty GLSL lines, decaying by `0.003` per extra line down to `0.85`).

### 1. Hard AST and Telemetry Gate (`ast_gate.py`, `renderer.py`)

Any failure yields `gate=0.0` and `total=0.0` (with `-0.1` terminal penalty on `ParseTermination.MALFORMED`):

- **AST gate:** Requires `songField` and `songGrade` signatures, `<=180` GLSL lines, constant `for`-loop bounds `<=48`, no `while`/`do`/`discard`/`#version`/`void main()`, array sizes `<=16`, usage of every declared positional slider `uP0..uP{k-1}`, `>=2` acoustic uniforms, `macroFluidBase()` or `>=2` prelude primitives, full timeline coverage (`t_start` near `0.0s`, `t_end >= 0.85 * duration`), and chapter motif/palette L1 delta `>=0.25`.
- **Telemetry gate:** Rejects blank/flat output (`spatial_var < 0.0018`), frozen frames (`mean_motion < 0.0012`), epileptic strobing (`strobe_ratio > 0.35`, fraction of frames with L1 delta `>0.24`), audio-ignorant shaders (`silent_l1 < 0.005`), and static non-evolving chapters (`mean_inter_chapter_l1 < 0.015`).

### 2. Fused 2176-d Macro-Fluid Aesthetic Score (`r_macro_aesthetic`)

`NeuralScorer.score_v2_macro_fluid` encodes the 6 rendered chapter keyframes with L2-normalized FP32 DINOv3 ViT-L/16 (`1024-d`) concatenated with L2-normalized BF16 SigLIP 2 SO400M (`1152-d`), re-normalized into a `2176-d` unit vector. Each chapter frame is compared against `24` positive macro-fluid photographic anchors (`top-3` cosine mean) and `12` anti-taste negative anchors (`max` cosine: neon grids, flat vector circles, washed-out glare, static noise).

In Round 2, we added explicit chromatic palette spread (`r_palette_arc`, measuring per-channel std of normalized chapter mean RGBs across the 6 chapters) alongside chiaroscuro dynamic range (`p95 - p10`, dark ground `p10 <= 0.14`, washed-out mean luma penalty above `0.46`) and inter-chapter DINOv3+SigLIP2 embedding spread (`ch_div`):

\[
r_{\text{aes}} = 0.28\,\text{abs\_bank} + 0.20\,\text{rel\_bank} + 0.12\,r_{\text{text}} + 0.18\,r_{\text{chiaroscuro}} + 0.12\,r_{\text{ch\_div}} + 0.10\,r_{\text{palette\_arc}}
\]

### 3. Counterfactual Beat-Sync (`r_micro_sync`) and Macro Arc (`r_macro_arc`)

A classic shader reward hack is writing `sin(uTime * 13.8)` tuned to `132 BPM` while ignoring audio uniforms completely. To close this loophole, `evaluate_v2_program_locally` computes the maximum lag-tolerant (`|lag| <= 3` frames) normalized cross-correlation `best_xcorr` between 15 FPS drop-window frame-to-frame L1 motion flux and 5 real acoustic envelopes (`kick_env`, `sub`, `percussive`, `onset`, `energy`), then re-renders a 12-frame slice twice:

- **Silent counterfactual (`silent_l1`):** All audio uniforms zeroed.
- **Swapped counterfactual (`swapped_l1`):** Audio envelope sequence reversed/mismatched.

If `silent_l1 < 0.006` or `swapped_l1 < 0.004`, `cf_mult` drops to `0.10` (`0.55` below `0.015` / `0.010`), crushing time-only hacks to near-zero `r_micro_sync`. All adversarial hacks in `tests/test_v2_pipeline.py` (audio-ignorant oscillators, blank frames, strobe flashes, frozen chapters) are verified to fail the gate or score `< 0.25`.

### 4. Position-Debiased Native Audio+Vision Judge (`r_story_judge`)

`phasenraum/v2/story_judge.py` invokes `thinkingmachines/Inkling-Small` (`276B` / `12B` active, `effort=0.2`, `temperature=0.0`) with:

- Image 1: Target Macro-Fluid Reference Contact Sheet.
- Images 2 and 3: Candidate 6-chapter `arc_sheet.png` vs the song's hand-crafted gold reference `arc_sheet.png`.
- Native WAV audio inputs: real 6-second `drop` and `breakdown`/`intro` WAV slices from the track.

Every evaluation runs concurrently in both `(Candidate, Gold)` and `(Gold, Candidate)` orderings, averaging win/tie/loss (`1.0 / 0.5 / 0.0`). Across all holdout evaluation checkpoints (`base_s0` through `r2_final`), `Inkling-Small` achieved `100.0%` AB/BA order agreement, confirming zero positional flip bias at `temperature=0.0`.

### 5. Post-Review Audit: Fixing a Turn-1 Sandbagging Loophole

During training Rounds 1 and 2, `compute_v2_reward` added a capped Turn-1-to-Turn-2 improvement bonus directly to `core`: `total = (core + r_refine) * div * compact_mult`, where `r_refine = min(0.08, max(0.0, core_no_judge - t1_q) * 0.25)`.

During PR #7 code review, Bugbot flagged a valid monotonicity flaw: because `t1_q` was not positively weighted in `total`, degrading Turn 1 to `t1_q = 0.0` strictly increased Turn-2 total reward by up to `+0.08` relative to producing a clean Turn 1. Tracing the caller path in `V2SongStoryEnv._build_repair_step` exposed a second subtle loophole: Turn-1 `MALFORMED` or JSON `parse_error` failures left `self.turn1_quality_no_judge = None`, which would bypass any `if turn1_quality_no_judge is not None` branch on Turn 2.

In commit `8e7876b`, we fixed both paths: `r_refine` is retained strictly as diagnostic telemetry, `_build_repair_step` explicitly sets `self.turn1_quality_no_judge = 0.0`, and Turn-2 reward uses a strictly monotonic blend for all `is_turn2=True` rollouts:

```python
if is_turn2:
    t1_q = _finite_01(turn1_quality_no_judge) if turn1_quality_no_judge is not None else 0.0
    delta = max(0.0, core_no_judge - t1_q)
    r_refine = min(0.08, delta * 0.25)
    blended = 0.10 * t1_q + 0.90 * core
else:
    blended = core
```

Unit tests now assert `r_clean.total > r_sandbag.total == r_none_t1.total`. The benchmark numbers below reflect the original R1/R2 checkpoints as trained; any future Round 3 run will optimize the tightened monotonic objective.

---

## 5. Training Dynamics, Benchmarks, and the R1/R2 Pareto Trade-Off

### Hyperparameters and Stability

Based on the Stage 0 effort sweep on base `Inkling-2-Mini` (`effort=0.2` produced `0 pp` Turn-1-to-Turn-2 self-repair gain; `effort=0.9` exhausted `max_tokens=8192` with `37.5%` malformed truncations), all runs pin `effort=0.7` and `max_tokens=8192`.

| Run (Trackio `project=phasenraum`) | Init | Steps | LR | Batch (`G_b x G`) | Wall Time | Trained Tokens | Spend (USD) | KL `[min, max]` | Entropy (Start -> End) |
|---|---|---:|---:|---|---:|---:|---:|---|---|
| **Round 1 (`v2_macro_fluid_rl`)** | Base `Inkling-2-Mini` | 30 | `6.48e-5` | `6 x 6` (36) | `8.9 min` | `21.07M` | `23.68` | `[0.0000, 0.00554]` | `0.2053 -> 0.2299` |
| **Round 2 (`v2_macro_fluid_rl_r2`)** | R1 Step 20 (`000020`) | 20 | `5.40e-5` | `6 x 6` (36) | `6.2 min` | `13.69M` | `15.42` | `[0.0000, 0.00549]` | `0.2187 -> 0.2055` |
| **Combined** | | **50** | | | **`15.1 min`** | **`34.76M`** | **`39.10`** | | |

Both runs used asynchronous `stable_reinforce` (`sampling_steps_ahead=1`, `inflight_weight_updates=True`, `remove_constant_reward_groups=True`, LoRA `rank=32`). Policy KL divergence (`optim/kl_sample_train_v1`) stayed below `0.0056` across all 50 steps with zero entropy collapse (`0.205 -> 0.230` in R1; `0.219 -> 0.206` in R2) and zero infrastructure rollbacks. Peak training batch reward reached `0.6200` in Round 1 (Step 23, `38.6%` judge win rate) and `0.6752` in Round 2 (Step 17; `48.6%` peak judge win rate at Step 6).

![PHASENRAUM v2 RL Training Curve and Strict Holdout Benchmarks](assets/v2_rl_training_curve.png)

### Strict Disjoint-Artist Holdout Results (`n=8` Episodes, 4 Unseen Artists)

Evaluated identically inside the RL harness on 2 episodes per unseen holdout song (`total_episodes=8`, `total_turns=16`, `effort=0.7`):

| Metric | Base `Inkling-2-Mini` (R1-S0) | R1 Step 15 | **R1 Step 20 (`000020`, Pin)** | R2 Step 10 (`000010`) | R2 Step 20 (`final`) |
|---|---:|---:|---:|---:|---:|
| **Mean Total Reward** | `0.4449` | `0.5215` | **`0.5801` (+30.4%)** | `0.5730` (+28.8%) | `0.5579` (+25.4%) |
| Turn-2 Gate Pass Rate | `87.5%` | `100.0%` | **`100.0%`** | `100.0%` | `100.0%` |
| Turn-1 First-Shot Pass Rate | `62.5%` | `37.5%` | `62.5%` | **`75.0%`** | **`75.0%`** |
| Malformed Truncation Rate | `6.25%` | `18.75%` | `12.50%` | **`0.00%`** | `6.25%` |
| **Micro Beat Sync (15 FPS)** | `0.3356` | `0.4398` | **`0.5075` (+51.2%)** | `0.3822` (+13.9%) | `0.3374` (+0.5%) |
| **Macro Chapter Arc** | `0.6406` | `0.7497` | `0.8525` (+33.1%) | **`0.8552` (+33.5%)** | `0.8084` (+26.2%) |
| **DINOv3+SigLIP2 Aesthetic** | `0.5203` | `0.6313` | `0.6393` (+22.9%) | **`0.6831` (+31.3%)** | `0.6726` (+29.3%) |
| Chapter Palette Diversity | `0.4121` | `0.3284` | `0.5739` (+39.3%) | **`0.6312` (+53.2%)** | `0.4897` (+18.8%) |
| Continuity (Anti-Strobe) | `0.8750` | `1.0000` | **`1.0000`** | **`1.0000`** | `0.9711` |
| **Inkling-Small Story Win vs Gold** | `7.1%` | `6.2%` | `18.8%` (2.6x) | `18.8%` (2.6x) | **`25.0%` (3.5x)** |
| Judge AB/BA Order Agreement | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` |

### Standalone 4-Song Per-Track Breakdown (`eval_v2.py`)

Per-track results from `reports/v2_eval_base_s0/eval_summary.json`, `v2_eval_rl_s20`, `v2_eval_rl_r2_s10`, and `v2_eval_rl_r2_final`:

| Unseen Holdout Track | Base S0 (`tot / aes / micro / judge`) | **R1-S20 (`tot / aes / micro / judge`)** | R2-S10 (`tot / aes / micro / judge`) | R2-Final (`tot / aes / micro / judge`) |
|---|---|---|---|---|
| `ia_gt390fandorinprojet2` (123 BPM) | `0.548 / 0.617 / 0.484 / 0.00` | **`0.748 / 0.612 / 0.462 / 1.00`** | `0.564 / 0.721 / 0.521 / 0.00` | `0.699 / 0.743 / 0.154 / 1.00` |
| `ia_m3d049_baudofpassion_by_` (144 BPM) | `0.430 / 0.542 / 0.275 / 0.00` | **`0.499 / 0.697 / 0.464 / 0.00`** | `0.521 / 0.680 / 0.255 / 0.00` | `0.406 / 0.659 / 0.209 / 0.00` |
| `ia_shoki005g` (118 BPM) | `0.496 / 0.587 / 0.479 / 0.00` | **`0.546 / 0.622 / 0.625 / 0.00`** | `0.513 / 0.674 / 0.348 / 0.00` | `0.503 / 0.571 / 0.359 / 0.00` |
| `ia_unfound88` (99 BPM) | `0.764 / 0.672 / 0.528 / 0.50` | `0.512 / 0.639 / 0.263 / 0.00` | `0.618 / 0.651 / 0.306 / 0.50` | `0.452 / 0.517 / 0.320 / 0.00` |
| **4-Song Mean (Turn-1 Pass)** | `0.559 (50%)` | **`0.576 (100%)`** | `0.554 (75%)` | `0.515 (100%)` |

### Explaining the Round 1 vs Round 2 Pareto Trade-Off

Comparing R1 Step 20 against R2 Step 10 and R2 Final reveals a classic multi-objective RL trade-off rather than monotonic improvement:

- **What Round 2 improved:** Adding `r_palette_arc` and resuming at `lr=5.40e-5` pushed holdout DINOv3+SigLIP2 aesthetic from `0.6393` to `0.6831`, chapter palette diversity from `0.5739` to `0.6312`, Turn-1 pass rate from `62.5%` to `75.0%` (`0.0%` malformed truncations at R2-S10), and `Inkling-Small` story win rate against hand-crafted gold programs from `18.8%` to `25.0%`. On `ia_gt390fandorinprojet2`, R2-Final reached `0.7434` aesthetic and beat gold `2-0`.
- **What Round 2 regressed:** 15 FPS micro beat-sync dropped from `0.5075` (R1-S20) to `0.3822` (R2-S10) and `0.3374` (R2-Final; `0.1537` on `gt390`).
- **Mechanism:** The static 6-frame `arc_sheet.png` evaluated by both `NeuralScorer` and `Inkling-Small` rewards deep obsidian cavities, high relief, multi-chapter chromatic contrast, and smooth `prevAdvect` liquid trails. Heavier temporal feedback decay and richer dark cavities lower raw pixel-to-pixel L1 delta during kick transients, directly reducing `r_micro_sync` unless the shader explicitly injects sharp kick-coupled ring or ridge displacement. Meanwhile, R1 continued past Step 20 (to Step 30) showed mild holdout overfitting (`0.5801 -> 0.4811` on `n=8`, `0.5763 -> 0.5471` on `n=4`) on the 12-song training corpus.

Because live audiovisual playback feels broken when visuals lag kick transients, we pinned **R1 Step 20** (`tinker://520c15b9-4295-594d-a4ea-34fcc4f2e328:train:0/sampler_weights/000020`) as the default production sampler while exposing `PHASENRAUM_V2_SAMPLER_URI` for operators who prefer R2 Step 10's higher static aesthetic contrast.

### Visual Holdout Evidence (`R1 Step 20`)

On unseen holdout `ia_gt390fandorinprojet2` (`123.0 BPM`, `03:01`, `total=0.7479`, `2-0` win over gold):

![Holdout gt390 6-Chapter Arc Contact Sheet](assets/v2_rl_s20_holdout_gt390_arc.png)

![Holdout gt390 Macro-Arc and 15 FPS Beat-Sync Diagnostic](assets/v2_rl_s20_holdout_gt390_diag.png)

On unseen holdout `ia_shoki005g` (`117.5 BPM`, `04:28`, `micro_sync=0.6252`, `macro_arc=0.8513`):

![Holdout shoki005g 6-Chapter Arc Contact Sheet](assets/v2_rl_s20_holdout_shoki_arc.png)

---

## 6. Production Studio Deployment and Real-World Error Modes

`scripts/serve_player.py` and `player/index.html` wire the trained Tinker checkpoint into a live browser studio using the exact same `macro_fluid_prelude.glsl` compiled under WebGL2:

1. Upload any local MP3, WAV, FLAC, or OGG (or launch a bundled demo track via `GET /api/v2/demos`).
2. Local `audio_analyzer.py` extracts chapters and the score sheet PNG.
3. Server streams SSE events (`stage`, `chunk`, `turn`, `complete`) while running Turn 1 -> local ModernGL AST/GPU verification -> Turn 2 self-critique directly against `R1 Step 20`.
4. The browser WebGL2 canvas plays the continuous quintic-blended fluid film synchronized to WebAudio playback, with real-time `uP0..uP4` sliders and offline full-song H.264/AAC MP4 export (`render_full_song_mp4`).

![PHASENRAUM v2 Studio Standby](assets/v2_studio_standby.png)

![PHASENRAUM v2 Research Workbench](assets/v2_studio_workbench.png)

### Live Upload Failure Caught in Testing

Uploading an out-of-distribution ambient track (`Lyria 3 Pro - Liquid Mineral Film`) surfaced a subtle failure mode in Turn 1: the policy declared `"name": "pFlow"` and `"name": "pMica"` in `params`, then wrote `uPFlow` and `uPMica` inside `visual_glsl` instead of the positional uniforms `uP2` and `uP4`. The AST gate rejected Turn 1 cleanly (`Declared param 'pFlow' (uP2) is unused in visual_glsl`), and Turn 2 repaired the shader and passed GPU rendering.

We closed this failure class at three layers:
- Added explicit negative examples in `V2_SYSTEM_PROMPT` and `build_v2_turn1_prompt` forbidding named `uP<Name>` uniforms.
- Added a regression test in `tests/test_v2_pipeline.py` verifying `check_v2_ast_gate` rejects `uPFlow` substitutions.
- Surfaced `repaired_from_turn1_error` over SSE so the UI displays explicit `TURN 01 [FIX]` -> `TURN 02 [PASS]` tab badges and an auto-repair banner instead of showing an unexplained Turn-1 error.

---

## 7. Limitations and Next Experiments

1. **Corpus scale (`12` train / `4` holdout tracks):** With 12 training tracks, R1 already began overfitting between Step 20 and Step 30, and single-track variance dominates `n=4` sweeps (note `ia_unfound88` at 99.4 BPM where Base S0 scored `0.764` vs R1-S20's `0.512`). Scaling ingestion to 100+ verified CC tracks spanning 90 to 150 BPM is the highest-leverage data intervention.
2. **Decoupling beat-sync from raw pixel L1 flux:** Round 2's aesthetic-vs-beat-sync trade-off happened partly because `r_micro_sync` measures full-frame RGB L1 delta, which dark obsidian palettes and smooth `prevAdvect` trails dampen. Computing micro beat-sync over high-pass luminance or optical-flow magnitude (or increasing `r_micro_sync` weight alongside `r_palette_arc`) should remove the conflict between deep chiaroscuro and tight kick sync.
3. **Retraining under the monotonic Turn-1/Turn-2 blend:** Running a fresh RL round with the post-review `0.10 * t1_q + 0.90 * core` blend in `compute_v2_reward` should improve Turn-1 first-shot pass rate directly while eliminating any incentive to rely on Turn-2 recovery.
4. **Causal live-DJ mode:** Current analysis requires full-track lookahead (`analyze_full_song`) before Turn 1 generation. Supporting streaming/live decks requires a causal chapter detector that triggers smooth spline transitions on live onset-novelty shifts without pre-scanning the audio file.

---

## Reproducibility

All code, tests, benchmark summaries, and visual assets are in `main` (`6bdec61`):

- Training entrypoint: `phasenraum/v2/train_rl.py`
- Holdout benchmark harness: `phasenraum/v2/eval_v2.py`
- Non-GPU CI suite (`37` tests): `uv run pytest -v -m "not gpu"`
- Local GPU + MP4 suite (`5` tests): `uv run pytest -v tests/test_v2_pipeline.py`
- Production checkpoint URI: `tinker://520c15b9-4295-594d-a4ea-34fcc4f2e328:train:0/sampler_weights/000020`
