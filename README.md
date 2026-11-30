# PHASENRAUM

Full-song macro-fluid audiovisual cinematography and dark underground techno live-coding trained via multi-turn multimodal reinforcement learning on Thinking Machines Tinker.

Upload any full-length techno or electronic track (`MP3`, `WAV`, `FLAC`, `OGG`, `M4A`, up to 150 MB). PHASENRAUM v2 decodes the entire song into a visual-acoustic score sheet (Log-Mel spectrogram, HPSS harmonic/percussive curves, 10 Hz band envelopes, and structural chapters), runs a trained 2-turn `Inkling-2-Mini` RL policy to live-code a continuous multi-chapter GLSL ES 3.00 macro-fluid film, verifies it in a hardware ModernGL GPU sandbox, visually self-repairs on Turn 2, streams live in full-bleed WebGL2, and exports 720p30 H.264+AAC MP4 masters.

## Release v2.0.0 (`phasenraum-v2-macro-fluid-rl`)

- **Primary Production Sampler URI**: `tinker://520c15b9-4295-594d-a4ea-34fcc4f2e328:train:0/sampler_weights/000020` (R1 Step 20)
- **Peak Aesthetic Sampler URI**: `tinker://d394c45e-7889-5613-a047-f76ea8323611:train:0/sampler_weights/000010` (R2 Step 10)
- **Technical Training Article**: [reports/v2_training_article.md](reports/v2_training_article.md)
- **Full v2 Benchmark Analysis**: [reports/v2_benchmark_results.md](reports/v2_benchmark_results.md)
- **Model Card & Inference API**: [reports/MODEL_CARD.md](reports/MODEL_CARD.md)

### Strict Disjoint-Artist Holdout Results (`n=8` Episodes, 4 Unseen Artists)

Evaluated exclusively on 4 unseen Internet Archive Netlabels artists (`effort=0.7`, `max_tokens=8192`):

| Metric | Base `Inkling-2-Mini` | **R1 Step 20 (`000020`, Pin)** | R2 Step 10 (`000010`) | R2 Step 20 (`final`) |
|---|---:|---:|---:|---:|
| **Mean Total Reward** | `0.4449` | **`0.5801` (+30.4%)** | `0.5730` (+28.8%) | `0.5579` (+25.4%) |
| Turn-2 Gate Pass Rate | `87.5%` | **`100.0%`** | **`100.0%`** | **`100.0%`** |
| **Micro Beat Sync (15 FPS)** | `0.3356` | **`0.5075` (+51.2%)** | `0.3822` (+13.9%) | `0.3374` |
| **Macro Chapter Arc** | `0.6406` | `0.8525` (+33.1%) | **`0.8552` (+33.5%)** | `0.8084` (+26.2%) |
| **DINOv3+SigLIP2 Aesthetic** | `0.5203` | `0.6393` (+22.9%) | **`0.6831` (+31.3%)** | `0.6726` (+29.3%) |
| Chapter Palette Diversity | `0.4121` | `0.5739` (+39.3%) | **`0.6312` (+53.2%)** | `0.4897` (+18.8%) |
| **Inkling-Small Story Win vs Gold** | `7.1%` | `18.8%` (2.6x) | `18.8%` (2.6x) | **`25.0%` (3.5x)** |

![PHASENRAUM v2 RL Training Curve and Strict Holdouts](reports/assets/v2_rl_training_curve.png)

| Unseen Holdout `ia_gt390fandorinprojet2` (`rl_s20`, Beats Gold 2-0) | Macro-Arc & 15 FPS Beat-Sync Diagnostic |
|---|---|
| ![Holdout gt390 Arc](reports/assets/v2_rl_s20_holdout_gt390_arc.png) | ![Holdout gt390 Diagnostic](reports/assets/v2_rl_s20_holdout_gt390_diag.png) |

## Swiss Editorial Live-Coding Studio

The production studio (`scripts/serve_player.py` + `player/index.html`) separates idle setup, live model inspection, and full-bleed dark projection into three explicit modes:

1. **Standby**: Archival bone-paper Bayer dither surface with zero auto-processing on load; accepts drag-and-drop audio uploads up to 150 MB and optional director notes.
2. **Research & Live-Coding Workbench**: Streams live SSE stages (`analysis`, `thought`, `turn`, `done`), Log-Mel/HPSS score sheet (`FIG. 01`), quintic chapter pigment table (`FIG. 02`), GPU sandbox contact sheets and 15 FPS beat-sync diagnostic (`FIG. 03`), Turn-1/Turn-2 reasoning transcript with explicit auto-repair status (`FIG. 04`), and light-paper syntax-highlighted GLSL ES 3.00 with Turn-2 diff markers (`FIG. 05`).
3. **Full-Bleed Film Stage & MP4 Export**: Cuts cleanly to 100% dark WebGL2 macro-fluid playback synced to WebAudio FFT + 10 Hz structural telemetry (`CINEMA [H]` hides all HUD), plus 1280x720@30fps H.264+AAC MP4 export (`POST /api/v2/jobs/<id>/export-mp4`).

| Standby Instrument | Research Workbench (Turn-1/Turn-2 Self-Repair & GLSL Diff) |
|---|---|
| ![Standby Studio](reports/assets/v2_studio_standby.png) | ![Research Workbench](reports/assets/v2_studio_workbench.png) |

## Architecture

- **v2 Core Engine (`phasenraum/v2/`)**:
  - `audio_analyzer.py`: Full-song decoding (`soundfile` fast path + `ffmpeg`), HPSS harmonic/percussive separation, 10 Hz 4-band timelines, structural chapter segmentation (4 to 7 chapters), and 1024x512 visual-acoustic score-sheet generation.
  - `macro_fluid_prelude.glsl`: Locked GLSL ES 3.00 physical fluid optics prelude (`fbm`, `ridgedFbm`, `curlFlow`, `fluidWarp`, `dropletLens`, `filamentRidge`, `micaGlint`, `inkIrisField`, `prevAdvect`, `macroFluidBase`, `acesToneMap`) across 5 continuous motifs (`dust_nebula`, `obsidian_spark`, `ink_iris`, `gold_mica`, `mercury_copper`).
  - `schema.py` & `ast_gate.py`: Strict Pydantic `SongVisualProgram` schema, C2 quintic Hermite spline interpolation across chapters (zero hard cuts), and static GLSL AST verification (signatures, line cap, constant loop bounds, literal `uP0..uP4` coverage, acoustic uniform coupling).
  - `renderer.py`: Hardware ModernGL 330 sandbox verifier (6-chapter contact print, 15 FPS drop beat-sync with silent/swapped counterfactuals, parameter perturbation tests) and full-song H.264+AAC MP4 exporter.
  - `reward.py`, `env.py`, `story_judge.py`, `train_rl.py`, `eval_v2.py`: Multi-turn RL environment, anti-sandbagging reward stack, `Inkling-Small` native audio+vision pairwise story judge, and Trackio-logged training/eval harnesses.
- **Modal GPU Services (`phasenraum/modal_apps/`)**:
  - `phasenraum-sandbox` (`sandbox_app.py`): Headless EGL ModernGL (single-input concurrent per container for thread-bound EGL contexts) supporting both v1 and v2 sandboxing.
  - `phasenraum-scorer` (`scorer_app.py`): FP32 `timm/vit_large_patch16_dinov3.lvd1689m` + BF16 `google/siglip2-so400m-patch14-384` + `laion/clap-htsat-unfused` with `r_palette_arc` and thread-safe GPU locking.
- **Experiment Tracking**: Trackio (`trackio`, MIT) with local SQLite persistence (`project=phasenraum`) and automatic `.env` loading via `phasenraum.tracking.load_project_env()`.

## Quickstart & Production Runbook

### Prerequisites

- Python `3.11+`, `uv`, `ffmpeg`, `libsndfile1`, and `node` (for v1 DSP sandbox / frontend checks).
- `.env` configured from `.env.example` with `TINKER_API_KEY` (required for live model synthesis), plus `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, and `HF_TOKEN` for remote Modal training/eval.

```bash
uv sync --extra dev --extra tinker --extra modal --extra audio-ingest
cp .env.example .env
```

### 1. Run the Live Production Studio

```bash
uv run python scripts/serve_player.py --host 127.0.0.1 --port 8090
# Open http://127.0.0.1:8090
# Health probe: http://127.0.0.1:8090/healthz
```

Or build and run the production Docker container:

```bash
docker build -t phasenraum:2.0.0 .
docker run --rm -p 8080:8080 --env-file .env phasenraum:2.0.0
```

Supported runtime environment variables:

- `TINKER_API_KEY`: Enables live 2-turn `Inkling-2-Mini` synthesis on Tinker (falls back cleanly to verified gold macro-fluid shaders if unset).
- `PHASENRAUM_V2_SAMPLER_URI`: Override the pinned v2 checkpoint (default: `tinker://520c15b9-4295-594d-a4ea-34fcc4f2e328:train:0/sampler_weights/000020`).
- `PHASENRAUM_STUDIO_JOBS_DIR`: Directory for uploaded audio and rendered MP4 masters (default: `<tmpdir>/phasenraum_v2_studio_jobs`).
- `PHASENRAUM_STUDIO_MAX_JOBS`: Bounded job retention count before evicting oldest job directories from disk and memory (default: `12`).

### 2. Run Verification & Tests

```bash
# Non-GPU unit suite (matches GitHub Actions CI)
uv run pytest -v -m "not gpu"

# Full v2 suite including local ModernGL GPU rendering and MP4 export
uv run pytest -v tests/test_v2_pipeline.py

# Local v2 sandbox gold-vs-adversarial verification
uv run python scripts/verify_v2_sandbox.py

# Rebuild bundled player GLSL prelude & showcase assets
uv run python scripts/build_v2_player_assets.py --eval-dir reports/v2_eval_rl_s20
```

### 3. Deploy Modal GPU Backends & Train/Evaluate

```bash
# Deploy Modal EGL sandbox and DINOv3+SigLIP2+CLAP scorer
uv run modal deploy phasenraum/modal_apps/sandbox_app.py
uv run modal deploy phasenraum/modal_apps/scorer_app.py

# Build full-length CC techno v2 dataset (12 train + 4 disjoint-artist holdout)
uv run python -m phasenraum.v2.build_v2_dataset

# Run 2-turn multi-objective RL (Trackio logged)
uv run python -m phasenraum.v2.train_rl --steps 30 --groups-per-batch 6 --group-size 6 --effort 0.7 --use-modal --use-judge

# Evaluate any checkpoint on strict disjoint-artist holdouts
uv run python -m phasenraum.v2.eval_v2 \
  --label rl_s20 \
  --sampler-path tinker://520c15b9-4295-594d-a4ea-34fcc4f2e328:train:0/sampler_weights/000020 \
  --split holdout
```

## Release History

- **v2.0.0** (`feat/v2-macro-fluid-engine`): Full-song macro-fluid cinematography engine, 2-turn multimodal RL on 16 full-length CC tracks, Swiss archival live-coding studio, and 720p30 MP4 export. See [reports/v2_benchmark_results.md](reports/v2_benchmark_results.md).
- **v0.1.0** (`#1` - `#6`): 6-second single-clip dark underground techno AV synthesis (`visual_shader` + JS `audio_dsp`) across 8 training styles and 2 zero-shot holdout styles (`ferrofluid_obsidian_spikes`, `infrared_bunker_lidar`). See [reports/benchmark_results.md](reports/benchmark_results.md).
