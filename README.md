# PHASENRAUM

Full-song audiovisual live-coding policies trained via two-turn multimodal reinforcement learning on Thinking Machines Tinker (`thinkingmachines/Inkling-2-Mini` student policy, `thinkingmachines/Inkling-Small` native audio+vision judge).

Upload any full-length track (`MP3`, `WAV`, `FLAC`, `OGG`, `M4A`, up to 150 MB). PHASENRAUM decodes the track into a 3-panel visual-acoustic score sheet (Log-Mel spectrogram, HPSS harmonic/percussive envelopes, 10 Hz band curves, structural chapter boundaries, and optional LAION-CLAP timbre tags), synthesizes custom GLSL shaders with C2 quintic chapter splines and 5 live parameters (`uP0..uP4`), verifies compilation and counterfactual 15 FPS beat-sync in a hardware ModernGL GPU sandbox, runs Turn-2 visual self-repair, renders live in WebGL2, and exports 1280x720@30fps H.264+AAC MP4s.

## Architectural Evolution: v2 vs. v3 (Specialization vs. Generalization)

This repository and its [Hugging Face bundle](https://huggingface.co/MuratcanKoylan/phasenraum-v3-inkling-2-mini) ship **both** PHASENRAUM v2 and PHASENRAUM v3 side-by-side so users and researchers can inspect the concrete trade-off between domain-specialized shader physics and general-purpose multi-style synthesis.

| Axis | PHASENRAUM v2 (`Analytical Macro-Fluid Engine`) | PHASENRAUM v3 (`Universal 2-Pass Multi-Style Engine`) |
|---|---|---|
| **Shader Architecture** | Single-pass analytical GLSL macro-fluid prelude (curl-advected multi-octave relief, mineral Fresnel shading, volumetric lighting) | Open 2-pass WebGL2 / GLSL 330 (`Buffer A` RGBA16F ping-pong state + `Image` compositing pass) authored from scratch |
| **Visual & Musical Scope** | 1 specialized aesthetic (painterly macro-fluid mineral), 16 full-length CC techno tracks (`12` train / `4` holdout) | 6 distinct aesthetics (4 train + 2 strict zero-shot holdouts), 154 full-length CC tracks across 7 genres (`107` train / `47` holdout) |
| **Visual Reference Targets** | Curated macro-fluid reference sheet (`DINOv3 + SigLIP 2`) | 48 positive + 16 negative verified `CC0`/`PDM` photographs and scientific imagery (zero circular shader anchors) |
| **Public Tinker Checkpoint** | `tinker://520c15b9-4295-594d-a4ea-34fcc4f2e328:train:0/sampler_weights/000020` | `tinker://7a32d7ec-7b8d-55d0-8661-dcc59b04e0c2:train:0/sampler_weights/final` |
| **Live WebGL2 Studio** | `scripts/serve_player.py` (`http://127.0.0.1:8080`) | `scripts/serve_v3_studio.py` (`http://127.0.0.1:8083`) |

**Why we ran the v2 -> v3 experiment:**
v2 established that two-turn multimodal RL on a 5.4B-active MoE (`Inkling-2-Mini`) can direct coherent full-song macro-fluid visuals when given a specialized analytical physical fluid prelude. For v3, we deliberately removed that single-domain fluid prelude and gave the policy an unconstrained 2-pass `Buffer A` + `Image` runtime to test whether the same model could generalize across 6 aesthetics (including 2 zero-shot holdout styles never seen in RL) and 7 music genres under clean `CC0`/`PDM` visual anchors and multiplicative sync-craft gating.

**What the experiment showed:**
- **v2 (Specialization)**: Because v2's fluid relief and mineral lighting are analytical rather than driven by unbounded frame-to-frame ping-pong accumulation, it maintains high organic fluid detail, smooth continuous motion, and zero multi-minute saturation drift across full 3 to 5 minute tracks (`100%` holdout pass rate, `+51.2%` 15 FPS beat-sync vs base, beats the hand-coded gold baseline `2-0` on unseen artist `ia_gt390fandorinprojet2`). It is restricted to a single visual family.
- **v3 (Generalization)**: Removing the domain prelude unlocked multi-style and zero-shot generalization (`100.0%` holdout GPU pass rate across `n=36` episodes, `80.6%` blind H2H win rate vs base, `66.7%` vs `Inkling-2-Small`, `75.0%` win vs gold on `brutalist_raymarch_arch` under zero-oracle `BoK-4`, `58.3%` on `volumetric_laser_haze`, and `0.602` zero-shot reward under `BoK-4`). The empirical cost of removing the analytical prelude is lower specialized fluid fidelity on `macro_fluid_mineral` and sensitivity of stateful `Buffer A` feedback loops to short-horizon (`18`-frame) verifier rollouts vs multi-minute live playback.

---

## Release v3.0.0 (`phasenraum-v3-universal-av-director`)

- **Primary Production Sampler URI (`rl_r2_step110`, 230 cumulative RL steps)**: `tinker://7a32d7ec-7b8d-55d0-8661-dcc59b04e0c2:train:0/sampler_weights/final`
- **Primary Training State (`rl_r2_step110`)**: `tinker://7a32d7ec-7b8d-55d0-8661-dcc59b04e0c2:train:0/weights/final`
- **Stage 1 Checkpoint (`rl_r1_step120`, 120 RL steps)**: `tinker://3ea6400f-ae7f-5f82-b4b1-1ddb98c8214e:train:0/sampler_weights/final`
- **Full Technical Research Article**: [reports/v3_research_article.md](reports/v3_research_article.md)
- **Model Card & Inference API**: [reports/MODEL_CARD.md](reports/MODEL_CARD.md)
- **Complete Evaluation Reports & H2H Summary**: [reports/v3_eval/comparison_summary.json](reports/v3_eval/comparison_summary.json)

### v3 Disjoint-Artist Multi-Genre Holdout Benchmark (`n=36` Episodes, 7 Genres, 0 Artist Overlap)

Evaluated on `24` seen-style + `12` strict zero-shot holdout-style episodes (`lidar_topography_grid`, `analog_oscilloscope_crt`) across `42` unseen artists (`seed=2026`, `effort=0.5`, `max_tokens=10240`, 95% bootstrap CIs):

| Model / Regime | Pass (T1) | Overall Reward `[95% CI]` | Seen Rew | 0-Shot Rew | 15 FPS Sync | CC0 Craft | Style Spec | Blind Win vs Gold `[95% CI]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Inkling-Small + Audio` (untrained) | `25.0%` (`5.6%`) | `0.076 [0.034, 0.122]` | `0.034` | `0.160` | `0.203` | `0.058` | `0.037` | `0.0% [0.0%, 0.0%]` |
| `Base Inkling-2-Mini` (`K=1`) | `77.8%` (`33.3%`) | `0.327 [0.259, 0.391]` | `0.311` | `0.360` | `0.287` | `0.294` | `0.234` | `6.9% [1.4%, 13.9%]` |
| `Base Inkling-2-Mini` (`BoK-4` Zero-Oracle) | `97.2%` | `0.447 [0.409, 0.481]` | `0.441` | `0.460` | `0.427` | `0.378` | `0.234` | `9.7% [4.2%, 16.7%]` |
| `Frontier Inkling-2-Small` (`e0.5`, `K=1`) | `86.1%` (`55.6%`) | `0.405 [0.343, 0.463]` | `0.414` | `0.387` | `0.398` | `0.363` | `0.250` | `12.5% [4.2%, 23.6%]` |
| `Frontier Inkling-2-Small` (`e0.7`, `K=1`) | `88.9%` (`52.8%`) | `0.432 [0.370, 0.489]` | `0.408` | `0.481` | `0.395` | `0.406` | `0.279` | `19.4% [8.3%, 31.9%]` |
| `v3 RL R1 Step 120` (`K=1`) | `97.2%` (`77.8%`) | `0.452 [0.407, 0.500]` | `0.478` | `0.400` | `0.415` | `0.390` | `0.282` | `20.8% [9.7%, 33.3%]` |
| **`v3 RL R2 Step 110` (`K=1`)** | **`100.0%` (`88.9%`)** | **`0.514 [0.477, 0.549]`** | **`0.502`** | **`0.536`** | **`0.467`** | **`0.409`** | **`0.318`** | **`27.8% [15.3%, 40.3%]`** |
| **`v3 RL R2 Step 110` (`BoK-4` Zero-Oracle)** | **`100.0%`** | **`0.566 [0.530, 0.601]`** | **`0.548`** | **`0.602`** | **`0.581`** | **`0.451`** | **`0.395`** | **`30.6% [18.1%, 43.1%]`** |
| `Gold Baselines` (hand-coded) | `100.0%` | `0.603 [0.574, 0.631]` | `0.570` | `0.669` | `0.558` | `0.463` | `0.315` | reference |

### v3 Blind Video+Audio Head-to-Head (`n=36`, Position-Debiased `Inkling-Small`)

| Matchup | Overall `[95% CI]` | Seen Styles (`n=24`) | Zero-Shot Styles (`n=12`) |
|---|---:|---:|---:|
| **`v3 RL R2 (K=1)` vs `Base Inkling-2-Mini (K=1)`** | **`80.6% [68.1%, 91.7%]`** | **`83.3%`** | **`75.0%`** |
| **`v3 RL R2 (K=1)` vs `Base Inkling-2-Mini (BoK-4)`** | **`66.7% [52.8%, 79.2%]`** | **`68.8%`** | **`62.5%`** |
| **`v3 RL R2 (K=1)` vs `Frontier Inkling-2-Small (e0.5)`** | **`66.7% [52.8%, 80.6%]`** | **`62.5%`** | **`75.0%`** |
| **`v3 RL R2 (BoK-4)` vs `Base Inkling-2-Mini (BoK-4)`** | **`62.5% [48.6%, 76.4%]`** | **`58.3%`** | **`70.8%`** |
| **`v3 RL R2 (K=1)` vs `Frontier Inkling-2-Small (e0.7)`** | **`59.7% [45.8%, 73.6%]`** | **`70.8%`** | `37.5%` |

![PHASENRAUM v3 RL Learning Curve](reports/v3_plots/rl_learning_curve.png)
![PHASENRAUM v3 Holdout Benchmark Comparison](reports/v3_plots/benchmark_comparison.png)
![PHASENRAUM v3 Head-to-Head Win Rates](reports/v3_plots/h2h_comparison.png)
![PHASENRAUM v3 Six-Style Before/After Showcase](reports/v3_plots/before_after_showcase.png)

---

## Release v2.0.0 (`phasenraum-v2-macro-fluid-rl`)

- **Primary Production Sampler URI (`rl_r1_s20`, public on Tinker)**: `tinker://520c15b9-4295-594d-a4ea-34fcc4f2e328:train:0/sampler_weights/000020`
- **Full v2 Technical Write-Up**: [reports/v2_training_article.md](reports/v2_training_article.md)
- **Full v2 Benchmark Breakdown**: [reports/v2_benchmark_results.md](reports/v2_benchmark_results.md)

### v2 Disjoint-Artist Holdout Benchmark (`n=8` Episodes, 4 Unseen Techno Artists)

Evaluated identically inside the v2 RL harness (`effort=0.7`, `max_tokens=8192`, 2 episodes per unseen holdout track):

| Metric | Base `Inkling-2-Mini` (`R1-S0`) | **`v2 RL R1 Step 20` (`000020`, Production Pin)** | `v2 RL R2 Step 10` | `v2 RL R2 Final` |
|---|---:|---:|---:|---:|
| **Mean Total Reward** | `0.4449` | **`0.5801` (+30.4%)** | `0.5730` | `0.5579` |
| Turn-2 Gate Pass Rate | `87.5%` | **`100.0%`** | `100.0%` | `100.0%` |
| **15 FPS Micro Beat Sync** | `0.3356` | **`0.5075` (+51.2%)** | `0.3822` | `0.3374` |
| **Macro Chapter Arc** | `0.6406` | `0.8525` (+33.1%) | **`0.8552`** | `0.8084` |
| **DINOv3 + SigLIP2 Macro Aesthetic** | `0.5203` | `0.6393` (+22.9%) | **`0.6831`** | `0.6726` |
| Continuity (Anti-Strobe) | `0.8750` | **`1.0000`** | **`1.0000`** | `0.9711` |
| **Inkling-Small Story Win vs Gold** | `7.1%` | `18.8%` (2.6x) | `18.8%` (2.6x) | **`25.0%` (3.5x)** |

![PHASENRAUM v2 Holdout gt390 6-Chapter Macro-Fluid Arc](reports/assets/v2_rl_s20_holdout_gt390_arc.png)
![PHASENRAUM v2 Holdout shoki005g 6-Chapter Macro-Fluid Arc](reports/assets/v2_rl_s20_holdout_shoki_arc.png)
![PHASENRAUM v2 RL Training Curve](reports/assets/v2_rl_training_curve.png)

---

## Architecture

- **v3 Universal Multi-Style Engine (`phasenraum/v3/`)**:
  - `styles.py`: 4 training aesthetics (`macro_fluid_mineral`, `brutalist_raymarch_arch`, `volumetric_laser_haze`, `reaction_diffusion_bio`) and 2 strict zero-shot holdout aesthetics (`lidar_topography_grid`, `analog_oscilloscope_crt`).
  - `build_v3_dataset.py` & `audio_analyzer.py`: 154 permissive CC full-length tracks across 7 genres (`107` train / `47` holdout, 0 artist overlap, zero `NC`/`ND`), 10 Hz acoustic curves, chapter detection, 3-panel visual score sheet, LAION-CLAP timbre tags, and the 48+16 verified `CC0`/`PDM` visual anchor bank.
  - `local_scorer.py`: Zero-Modal local PyTorch fallback for FP32 `timm/vit_large_patch16_dinov3.lvd1689m` + BF16 `google/siglip2-so400m-patch14-384` visual craft and style-specificity scoring.
  - `stdlib.glsl`, `schema.py`, `ast_gate.py`, `renderer.py`: Open 2-pass GLSL 330 / WebGL2 runtime (`Buffer A` RGBA16F ping-pong + `Image`), C2 quintic chapter interpolation, static AST gate, counterfactual 15 FPS beat-sync verification (silent, time-swapped, frozen-time), 8-frame Drop motion strip, and 1280x720@30fps H.264+AAC MP4 exporter.
  - `reward.py`, `story_judge.py`, `env.py`, `train_rl.py`, `eval_v3.py`: Multiplicative soft-floor reward (`stage1` & `stage2`), AST-Jaccard group anti-collapse penalty, position-debiased native video+audio `Inkling-Small` judge, zero-oracle `--best-of-k` verifier scaling, and Trackio-logged RL/evaluation pipelines.
- **v2 Analytical Macro-Fluid Engine (`phasenraum/v2/`)**:
  - `macro_prelude.glsl`, `schema.py`, `ast_gate.py`, `renderer.py`: Dedicated single-pass analytical macro-fluid prelude, C2 quintic chapter choreography, counterfactual 15 FPS beat-sync verifier, and 720p30 MP4 exporter.
  - `scripts/serve_player.py` + `player/index.html`: Swiss editorial full-song v2 live-coding studio pinned to `rl_r1_s20`.
- **v3 Two-Pass Live Studio (`scripts/serve_v3_studio.py` + `player/v3.html`)**:
  - Streams live SSE (`stage`, `analysis`, `thought`, `turn`, `done`) from the pinned Stage-2 RL checkpoint, compiles both GLSL passes in browser WebGL2 against `/api/v3/stdlib.glsl` with locked `30 Hz` `Buffer A` / `uPrevImage` simulation parity, supports instant in-place style re-directing (`POST /api/v3/jobs/<job_id>/redirect`) across all 6 styles without re-uploading or re-analyzing, exposes 5 live uniform sliders (`uP0..uP4`), and exports 720p30 MP4s.
- **Modal GPU Services (`phasenraum/modal_apps/`)**:
  - `phasenraum-sandbox` (`sandbox_app.py`): Headless EGL ModernGL supporting v1, v2, and v3 2-pass verification (single-input concurrent per container for thread-bound EGL contexts).
  - `phasenraum-scorer` (`scorer_app.py`): FP32 DINOv3 ViT-L/16 + BF16 SigLIP 2 SO400M + LAION-CLAP with thread-safe GPU locking.
- **Experiment Tracking**: Trackio (`trackio`, MIT) with local SQLite persistence (`project=phasenraum`) via `phasenraum.tracking.load_project_env()`.

## Quickstart & Runbook

### Prerequisites

- Python `3.11+`, `uv`, `ffmpeg`, `libsndfile1`, and `node` (for v1 DSP checks).
- `.env` configured from `.env.example` with `TINKER_API_KEY` (for live model synthesis), plus `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, and `HF_TOKEN` for remote Modal scaling.

```bash
uv sync --extra dev --extra tinker --extra modal --extra audio-ingest
# Optional: local PyTorch DINOv3+SigLIP2 scorer (zero Modal required)
uv sync --extra dev --extra tinker --extra local-scorer --extra audio-ingest
cp .env.example .env
```

### 1. Launch Both Live-Coding Studios (v3 Multi-Style & v2 Macro-Fluid)

**PHASENRAUM v3 Studio** (2-pass multi-style engine, 6 styles, 7 genres):

```bash
uv run python scripts/serve_v3_studio.py --host 127.0.0.1 --port 8083
# Open http://127.0.0.1:8083
# Health probe: http://127.0.0.1:8083/healthz
```

**PHASENRAUM v2 Studio** (dedicated analytical macro-fluid engine):

```bash
uv run python scripts/serve_player.py --host 127.0.0.1 --port 8080
# Open http://127.0.0.1:8080
# Health probe: http://127.0.0.1:8080/healthz
```

Or run the Docker container (v3 studio by default):

```bash
docker build -t phasenraum:3.0.0 .
docker run --rm -p 8083:8083 --env-file .env phasenraum:3.0.0
```

Runtime environment variables:

- `TINKER_API_KEY`: Enables live 2-turn `Inkling-2-Mini` synthesis on Tinker (falls back cleanly to deterministic gold baselines if unset).
- `PHASENRAUM_V3_SAMPLER_URI`: Override the pinned v3 checkpoint (default: `tinker://7a32d7ec-7b8d-55d0-8661-dcc59b04e0c2:train:0/sampler_weights/final`).
- `PHASENRAUM_V2_SAMPLER_URI`: Override the pinned v2 checkpoint (default: `tinker://520c15b9-4295-594d-a4ea-34fcc4f2e328:train:0/sampler_weights/000020`).
- `PHASENRAUM_CLAP_TIMEOUT_SEC`: Hard wall-clock cap for optional Modal LAION-CLAP timbre extraction in v3 Studio (default: `8.0`; set to `0` to skip Modal CLAP locally).
- `PHASENRAUM_V3_JOBS_DIR`: Directory for uploaded audio and rendered MP4 outputs.
- `PHASENRAUM_STUDIO_MAX_JOBS`: Bounded job retention count (default: `12`).

### 2. Run Tests & Showcase Rendering

```bash
# Non-GPU unit suite (CI default)
uv run pytest -v -m "not gpu"

# Full v3 local GPU rendering, anti-hack, MP4 export, and studio HTTP tests
uv run pytest -v tests/test_v3_pipeline.py

# Render 720p30 H.264+AAC showcase MP4s across all 6 styles
uv run python scripts/render_v3_showcase.py --eval-dir reports/v3_eval/rl_r2_step110 --out-dir reports/v3_showcase
```

### 3. Train, Evaluate & Package Open-Source Releases

```bash
# Deploy Modal GPU sandbox and neural scorer
uv run modal deploy phasenraum/modal_apps/sandbox_app.py
uv run modal deploy phasenraum/modal_apps/scorer_app.py

# Two-stage multi-turn RL on Tinker (Trackio logged)
uv run python -m phasenraum.v3.train_rl --steps 120 --batch-groups 6 --group-size 6 --effort 0.5 --max-tokens 10240 --lr-mult 0.14 --reward-stage stage1 --log-dir artifacts/v3_universal_rl_r1
uv run python -m phasenraum.v3.train_rl --steps 110 --batch-groups 6 --group-size 6 --effort 0.5 --max-tokens 10240 --lr-mult 0.11 --reward-stage stage2 --resume-weights <R1_WEIGHTS_URI> --log-dir artifacts/v3_universal_rl_r2

# Evaluate any checkpoint on the n=36 holdout split (add --local for zero-Modal scoring, --best-of-k 4 for test-time scaling)
uv run python -m phasenraum.v3.eval_v3 \
  --label rl_r2_step110 \
  --model thinkingmachines/Inkling-2-Mini \
  --checkpoint tinker://7a32d7ec-7b8d-55d0-8661-dcc59b04e0c2:train:0/sampler_weights/final \
  --effort 0.5 --max-tokens 10240 --seen-per-style 6 --holdout-per-style 6 --seed 2026 \
  --out-dir reports/v3_eval/rl_r2_step110

# Assemble local release bundle (v2 + v3 checkpoints, manifests, Trackio traces, eval summaries, figures, model card)
uv run python scripts/export_hf_release.py \
  --checkpoint tinker://7a32d7ec-7b8d-55d0-8661-dcc59b04e0c2:train:0/sampler_weights/final \
  --v2-checkpoint tinker://520c15b9-4295-594d-a4ea-34fcc4f2e328:train:0/sampler_weights/000020 \
  --run-dir artifacts/v3_universal_rl_r1 artifacts/v3_universal_rl_r2 artifacts/v2_macro_fluid_rl artifacts/v2_macro_fluid_rl_r2 \
  --out-dir release_bundle/phasenraum_v3
```

## Release History

- **v3.0.0** (`feat/v3-universal-av-director`): Multi-style 2-pass WebGL2/GLSL 330 engine (`Buffer A` + `Image`), 154-track 7-genre disjoint-artist CC corpus, clean CC0/PDM visual anchors, multiplicative sync-craft gating, 230-step two-stage RL (`100%` holdout pass, `80.6%` H2H vs base, `66.7%` H2H vs `Inkling-2-Small`), zero-oracle `Best-of-4` test-time scaling, and v3 2-pass live studio with `30 Hz` simulation parity and instant style re-directing. See [reports/v3_research_article.md](reports/v3_research_article.md).
- **v2.0.0** (`feat/v2-macro-fluid-engine`): Dedicated analytical macro-fluid cinematography engine, 2-turn multimodal RL on 16 full-length CC techno tracks (`100%` holdout pass, `0.5801` reward, `+51.2%` 15 FPS beat-sync), Swiss archival live-coding studio (`scripts/serve_player.py`), and 720p30 MP4 export. See [reports/v2_benchmark_results.md](reports/v2_benchmark_results.md) and [reports/v2_training_article.md](reports/v2_training_article.md).
- **v0.1.0** (`#1` - `#6`): 6-second single-clip dark underground techno AV synthesis (`visual_shader` + JS `audio_dsp`) across 8 training styles and 2 zero-shot holdout styles (`ferrofluid_obsidian_spikes`, `infrared_bunker_lidar`). See [reports/benchmark_results.md](reports/benchmark_results.md).

## License

Code, shader runtime, evaluation harness, and documentation in this repository are released under the [MIT License](LICENSE). Training and evaluation manifests exclusively reference permissive Creative Commons audio (`CC-BY`, `CC-BY-SA`, `CC0`) and `CC0`/`PDM` visual anchors; see [reports/MODEL_CARD.md](reports/MODEL_CARD.md) and the [Hugging Face release bundle](https://huggingface.co/MuratcanKoylan/phasenraum-v3-inkling-2-mini) for complete per-item provenance.
