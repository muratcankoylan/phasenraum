# PHASENRAUM

Mathematical dark underground techno synaesthesia trained via multi-turn multimodal reinforcement learning on Thinking Machines Tinker.

Given a visual style reference (and optional input techno audio), the model synthesizes a single self-contained mathematical artifact (`visual_shader` in GLSL ES 3.00 + `audio_dsp` in deterministic JS DSP + interactive `params`) that compiles and executes at 60 FPS in WebGL2 + WebAudio `AudioWorklet`, then inspects its own rendered 2x2 contact sheet and spectrogram coupling plot on Turn 2 to refine audio-visual synchronization and visual fidelity.

## Release v0.1.0 (`phasenraum-inkling-2-mini-rl-v0.1.0`)

- **Primary Release Sampler URI**: `tinker://79fe01c5-cc6d-5b69-ba47-3fbfdb37fa60:train:0/sampler_weights/final`
- **Primary Release Training State URI**: `tinker://79fe01c5-cc6d-5b69-ba47-3fbfdb37fa60:train:0/weights/final`
- **Full Benchmark Analysis**: [reports/benchmark_results.md](reports/benchmark_results.md)
- **Model Card & Inference Usage**: [reports/MODEL_CARD.md](reports/MODEL_CARD.md)

### Strict Zero-Shot Holdout Results (`n=16`, Unseen Styles Only)

Evaluated exclusively on the two strict holdout styles (`ferrofluid_obsidian_spikes` and `infrared_bunker_lidar`) at `effort=0.7`, `temperature=0.7`:

| Metric | Base `Inkling-2-Mini` | RL Step 8 (`000008`) | **RL Final (`000024` / v0.1.0)** | Delta vs Base |
|---|---:|---:|---:|---:|
| Turn-2 Gate Pass Rate | `56.25%` (9/16) | `62.50%` (10/16) | **`68.75%` (11/16)** | `+12.50 pp` |
| `coupled_av` (Audio+Visual) Pass Rate | `25.00%` (2/8) | `25.00%` (2/8) | **`62.50%` (5/8)** | **`+37.50 pp` (2.5x)** |
| Malformed Truncation Rate | `12.50%` | `3.12%` | **`3.12%`** | `-75%` |
| Mean Total Reward | `0.3223` | `0.3273` | **`0.3668`** | `+13.8%` |
| DINOv3+SigLIP2 Style Contrast | `0.3549` | `0.3201` | **`0.4070`** | `+14.7%` |
| SigLIP2 Dark Techno Aesthetic | `0.3092` | **`0.3487`** | `0.3357` | `+8.6%` |
| Cross-Modal AV Sync | `0.4758` | `0.5197` | **`0.5414`** | `+13.8%` |
| Audio DSP Math (`r_audio_math`) | `0.1541` | `0.1660` | **`0.4240`** | `+175.1%` |
| LAION-CLAP Club Audio Score | `0.5115` | `0.7969` | **`0.8842`** | `+72.9%` |
| Native Audio Pairwise Judge Win Rate | `0.1250` | `0.1250` | **`0.2000`** | `+60.0%` |

![RL Training Curve and Strict Zero-Shot Holdouts](reports/assets/rl_training_curve.png)

| Zero-Shot `coupled_av`: `ferrofluid_obsidian_spikes` (`rew=0.630`) | Zero-Shot `coupled_av`: `infrared_bunker_lidar` (`style=0.824`) |
|---|---|
| ![RL Final Ferrofluid](reports/assets/rl_final_holdout_ferrofluid_coupled.png) | ![RL Final LiDAR](reports/assets/rl_final_holdout_lidar_coupled.png) |

## Model & Infrastructure Architecture

- **Student Policy**: `thinkingmachines/Inkling-2-Mini` (26.4B / 5.4B active, Vision + Text, `tml_v0` renderer). Trained via multi-turn RL (`stable_reinforce`, `G=8`, `effort=0.7`, LoRA `rank=32`).
- **Teacher & Pairwise Audio+Vision Judge**: `thinkingmachines/Inkling-Small` (276B / 12B active, native WAV audio + Vision + Text). Runs position-debiased (AB/BA) pairwise evaluations on rendered contact sheets + raw WAV audio.
- **Modal GPU Sandbox (`phasenraum-sandbox`)**: Hardware EGL ModernGL + Node.js DSP worker executing AST-gated rollouts, 6-second stereo WAV synthesis, counterfactual audio reactivity checks (silent + swapped audio), parameter perturbation checks, contact sheets, and spectrogram coupling diagnostics.
- **Modal GPU Neural Scorer (`phasenraum-scorer`)**:
  - `timm/vit_large_patch16_dinov3.lvd1689m` (FP32) + `google/siglip2-so400m-patch14-384` (BF16): 2176-d fused L2-normalized contrastive style embeddings + zero-shot dark techno aesthetic scoring (`r_aesthetic`).
  - `laion/clap-htsat-unfused`: audio-text alignment scoring (`clap_score`).
- **Experiment Tracking**: Trackio (`trackio`, MIT) with thread-safe per-run logging and automated RL/SFT diagnostic watchdog alerts.
- **Free Audio Pipeline**: Internet Archive Creative Commons Netlabels (`collection:netlabels`, permissive CC-BY / CC-BY-SA / CC0 verified) for training datasets and Audius public CORS API (`api.audius.co/v1`) for direct browser WebAudio streaming.

## Visual Style Taxonomy (Dark Underground Techno)

8 training styles + 2 strict zero-shot holdouts across 6 subgenres (`minimal_techno`, `hypnotic_minimal`, `industrial_rumble`, `berlin_dub`, `acid_303`, `detroit_electro`):

- **Train (8)**: `brutalist_monolith_shadows`, `crt_phosphor_oscilloscope`, `acid_thermal_corrosion`, `dub_tape_echo_fog`, `nocturnal_sonar_telemetry`, `industrial_slag_fracture`, `op_art_void_interference`, `xerox_zine_noir`.
- **Zero-Shot Holdouts (2)**: `ferrofluid_obsidian_spikes`, `infrared_bunker_lidar`.

## Quickstart

```bash
uv sync --extra dev --extra modal --extra tinker --extra audio-ingest
cp .env.example .env  # Fill TINKER_API_KEY, MODAL_TOKEN_ID, MODAL_TOKEN_SECRET, HF_TOKEN

# 1. Verify local sandbox (8/8 gold PASS, 5/5 adversarial hacks CAUGHT)
uv run python scripts/build_player_presets.py
uv run python scripts/run_phase1_verify.py
uv run pytest -v -m "not gpu"

# 2. Deploy Modal GPU services
uv run modal deploy phasenraum/modal_apps/sandbox_app.py
uv run modal deploy phasenraum/modal_apps/scorer_app.py

# 3. Verify live connectivity (Inkling-2-Mini, Inkling-Small audio+vision, Trackio, Modal EGL)
uv run python -m phasenraum.training.check_connectivity --check-modal

# 4. Run zero-shot holdout evaluation on the v0.1.0 release checkpoint
uv run python -m phasenraum.training.eval_holdouts \
  --label v0_1_0 \
  --model-path tinker://79fe01c5-cc6d-5b69-ba47-3fbfdb37fa60:train:0/sampler_weights/final \
  --split eval --num-prompts 16 --effort 0.7

# 5. Open interactive WebGL2 + AudioWorklet + Audius/Archive CORS player (includes 8 gold + 2 RL zero-shot presets)
python3 -m http.server 8080 -d player
```
