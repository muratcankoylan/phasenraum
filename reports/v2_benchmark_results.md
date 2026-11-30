# PHASENRAUM v2 Benchmark Results

Full-song macro-fluid audiovisual live-coding policy trained via 2-turn multimodal reinforcement learning on `thinkingmachines/Inkling-2-Mini` (`26.4B` total / `5.4B` active, LoRA `rank=32`, `effort=0.7`) with `thinkingmachines/Inkling-Small` (`276B` / `12B` active, native WAV audio + vision) as the position-debiased pairwise story judge.

![PHASENRAUM v2 RL Training Curve and Strict Holdout Benchmarks](assets/v2_rl_training_curve.png)

## 1. Dataset & Split Hygiene

- **Source**: 16 real full-length underground electronic and techno tracks ingested from Internet Archive Creative Commons Netlabels (`collection:netlabels`) with programmatically verified permissive licenses (`CC-BY`, `CC-BY-SA`, or `CC0`; all `NC`/`ND` licenses rejected).
- **Split**: 12 training tracks (`train_songs`) and 4 strict disjoint-artist holdout tracks (`holdout_songs`: `ia_gt390fandorinprojet2`, `ia_m3d049_baudofpassion_by_`, `ia_shoki005g`, `ia_unfound88`). Zero artist overlap between train and holdout sets.
- **Audio Representation**: Full-track decoding, HPSS harmonic/percussive decomposition, 4-band log-mel energy curves at 10 Hz, kick/onset envelopes, structural chapter segmentation (4 to 7 chapters per track), a 1024x512 visual-acoustic score sheet fed to Turn 1, and representative 6-second WAV slices (`intro`, `drop`, `breakdown`) passed to `Inkling-Small` during judging.

## 2. Training Runs (Trackio `project=phasenraum`)

| Run | Base / Init | Optimizer Steps | Group Size | Trained Tokens | Tinker Spend (USD) | Key Checkpoint URI |
|---|---|---:|---:|---:|---:|---|
| **Round 1 (`v2_macro_fluid_rl`)** | Base `Inkling-2-Mini` | 30 | 6 | 21.07M | 23.68 | `tinker://520c15b9-4295-594d-a4ea-34fcc4f2e328:train:0/sampler_weights/000020` |
| **Round 2 (`v2_macro_fluid_rl_r2`)** | R1 Step 20 (`000020`) | 20 | 6 | 13.69M | 15.42 | `tinker://d394c45e-7889-5613-a047-f76ea8323611:train:0/sampler_weights/000010` |
| **Combined Total** | | **50** | | **34.76M** | **39.10** | Production pin: R1 Step 20 (`000020`) |

- **Algorithm**: Asynchronous multi-turn `stable_reinforce` (`loss_fn=importance_sampling`, `lora_rank=32`, `max_tokens=8192`, `effort=0.7`). Round 1 used `lr=6.48e-5`; Round 2 resumed from R1 Step 20 (`weights/000020`) with `lr=5.40e-5` and added explicit palette-arc contrast weighting (`r_palette_arc` inside `phasenraum-scorer`).
- **Reward Stack**: Hard AST + ModernGL 330 compile gate, DINOv3 ViT-L/16 (FP32) + SigLIP 2 SO400M (BF16) macro-fluid photographic aesthetic score (`r_macro_aesthetic`), 15 FPS drop-window micro beat-sync correlation with silent/swapped counterfactual multipliers (`r_micro_sync`), full-song chapter energy arc alignment (`r_macro_arc`), anti-strobe continuity (`r_continuity`), live slider editability (`r_param_edit`), Turn-1-to-Turn-2 refinement telemetry (`r_refine`, capped at `+0.08`, with post-review monotonic `0.10 * t1_q + 0.90 * core` blending in `compute_v2_reward`), rolling AST-shingle diversity penalty, and position-debiased AB/BA `Inkling-Small` audio+vision story win rate (`r_story_judge`).

## 3. Strict Disjoint-Artist Holdout Results (`n=8` Episodes, 4 Unseen Artists)

Evaluated identically inside the RL harness on 2 episodes per unseen holdout song (`total_episodes=8`, `total_turns=16`, `effort=0.7`):

| Metric | Base `Inkling-2-Mini` (R1-S0) | R1 Step 15 | **R1 Step 20 (`000020`, Production Pin)** | R2 Step 10 (`000010`) | R2 Step 20 (`final`) |
|---|---:|---:|---:|---:|---:|
| **Mean Total Reward** | `0.4449` | `0.5215` | **`0.5801` (+30.4%)** | `0.5730` (+28.8%) | `0.5579` (+25.4%) |
| Turn-2 Gate Pass Rate | `87.5%` | `100.0%` | **`100.0%`** | `100.0%` | `100.0%` |
| Turn-1 First-Shot Pass Rate | `62.5%` | `37.5%` | `62.5%` | **`75.0%`** | **`75.0%`** |
| Malformed Truncation Rate | `6.25%` | `18.75%` | `12.50%` | **`0.00%`** | `6.25%` |
| **Micro Beat Sync (15 FPS)** | `0.3356` | `0.4398` | **`0.5075` (+51.2%)** | `0.3822` (+13.9%) | `0.3374` (+0.5%) |
| **Macro Chapter Arc** | `0.6406` | `0.7497` | `0.8525` (+33.1%) | **`0.8552` (+33.5%)** | `0.8084` (+26.2%) |
| **DINOv3+SigLIP2 Macro Aesthetic** | `0.5203` | `0.6313` | `0.6393` (+22.9%) | **`0.6831` (+31.3%)** | `0.6726` (+29.3%) |
| Chapter Palette Diversity | `0.4121` | `0.3284` | `0.5739` (+39.3%) | **`0.6312` (+53.2%)** | `0.4897` (+18.8%) |
| Continuity (Anti-Strobe) | `0.8750` | `1.0000` | **`1.0000`** | **`1.0000`** | `0.9711` |
| **Inkling-Small Story Win vs Gold** | `7.1%` | `6.2%` | `18.8%` (2.6x) | `18.8%` (2.6x) | **`25.0%` (3.5x)** |
| Judge AB/BA Order Agreement | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` |

## 4. Standalone 4-Song Holdout Sweep (`eval_v2.py`, `n=4` Songs)

Raw summary files are committed under `reports/v2_eval_*/eval_summary.json`:

| Eval Label | Checkpoint | Turn-1 Pass | Turn-2 Pass | Mean Total | Aesthetic | Micro Sync | Macro Arc | Story Win vs Gold |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `base_s0` | R1 Step 0 (`000000`) | 50.0% | 100.0% | `0.5593` | `0.6044` | `0.4411` | `0.7682` | `12.5%` |
| `rl_s20` | **R1 Step 20 (`000020`)** | **100.0%** | **100.0%** | **`0.5763`** | `0.6423` | **`0.4536`** | `0.8257` | **`25.0%`** |
| `rl_final` | R1 Step 30 (`final`) | **100.0%** | **100.0%** | `0.5471` | `0.6361` | `0.4384` | `0.7128` | **`25.0%`** |
| `rl_r2_s10` | R2 Step 10 (`000010`) | 75.0% | 100.0% | `0.5541` | **`0.6815`** | `0.3573` | **`0.8384`** | `12.5%` |
| `rl_r2_final` | R2 Step 20 (`final`) | **100.0%** | **100.0%** | `0.5147` | `0.6226` | `0.2605` | `0.7936` | **`25.0%`** |

### Why R1 Step 20 (`000020`) Is Pinned for Production

There is a measurable multi-objective Pareto trade-off between Round 1 and Round 2:

- **R1 Step 20 (`000020`)** achieves the highest balanced multi-objective reward (`0.5801` on `n=8`, `0.5763` on `n=4`), highest 15 FPS micro beat-sync (`0.5075`, `+51.2%` vs base), `100%` Turn-2 gate pass rate, `1.000` continuity, and beats the hand-crafted gold reference `2-0` (`1.00` win rate across both AB and BA orderings) on unseen holdout `ia_gt390fandorinprojet2`.
- **R2 Step 10 (`000010`)** and **R2 Step 20 (`final`)** push visual aesthetic (`0.6831`), palette diversity (`0.6312`), Turn-1 pass rate (`75%`), and pairwise judge win rate (`25.0%`, `3.5x` vs base), but optimize painterly relief and palette range at the expense of 15 FPS drop beat-sync (`0.3822` at R2-S10, `0.3374` at R2-S20).
- Production studio defaults to `tinker://520c15b9-4295-594d-a4ea-34fcc4f2e328:train:0/sampler_weights/000020` and exposes `PHASENRAUM_V2_SAMPLER_URI` so operators can swap to R2 Step 10 or R2 Final without code changes.

## 5. Unseen Holdout Visual Evidence (`rl_s20`)

### `ia_gt390fandorinprojet2` (`123.0 BPM`, `03:01`, `total=0.7479`, Beats Gold `2-0`)

![Holdout gt390 6-Chapter Arc Contact Sheet](assets/v2_rl_s20_holdout_gt390_arc.png)

![Holdout gt390 Macro-Arc and 15 FPS Beat-Sync Diagnostic](assets/v2_rl_s20_holdout_gt390_diag.png)

### `ia_shoki005g` (`117.5 BPM`, `04:28`, 6 Continuous Macro-Fluid Chapters)

![Holdout shoki005g 6-Chapter Arc Contact Sheet](assets/v2_rl_s20_holdout_shoki_arc.png)
