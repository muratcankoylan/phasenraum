# PHASENRAUM

Mathematical dark underground techno synaesthesia trained via multi-turn multimodal reinforcement learning on Thinking Machines Tinker.

Given a visual style reference (and optional input techno audio), the model synthesizes a single self-contained mathematical artifact (`visual_shader` in GLSL ES 3.00 + `audio_dsp` in deterministic JS DSP + interactive `params`) that compiles and executes at 60 FPS in WebGL2 + WebAudio `AudioWorklet`, then inspects its own rendered 2x2 contact sheet and spectrogram coupling plot on Turn 2 to refine audio-visual synchronization and visual fidelity.

## Model & Infrastructure Architecture

- **Student Policy**: `thinkingmachines/Inkling-2-Mini` (26.4B / 5.4B active, Vision + Text, `tml_v0` renderer). Trained via LoRA SFT warm-start followed by multi-turn RL (`stable_reinforce`, `G=8`, `effort=0.7`).
- **Teacher & Pairwise Audio+Vision Judge**: `thinkingmachines/Inkling-Small` (276B / 12B active, native WAV audio + Vision + Text). Synthesizes 2-turn teacher trajectories and runs position-debiased (AB/BA) pairwise evaluations on rendered contact sheets + raw WAV audio.
- **Modal GPU Sandbox (`phasenraum-sandbox`)**: Hardware EGL ModernGL + Node.js DSP worker executing AST-gated rollouts, 6-second stereo WAV synthesis, counterfactual audio reactivity checks (silent + swapped audio), parameter perturbation checks, contact sheets, and spectrogram coupling diagnostics.
- **Modal GPU Neural Scorer (`phasenraum-scorer`)**:
  - `timm/vit_large_patch16_dinov3.lvd1689m` (FP32) + `google/siglip2-so400m-patch14-384` (BF16): 2176-d fused L2-normalized contrastive style embeddings + zero-shot dark techno aesthetic scoring (`r_aesthetic`).
  - `laion/clap-htsat-unfused`: audio-text alignment scoring (`clap_score`).
- **Experiment Tracking**: Trackio (`trackio`, MIT) logging locally and syncing to Hugging Face Space (`MuratcanKoylan/phasenraum-trackio`) with automated RL/SFT diagnostic watchdog alerts.
- **Free Audio Pipeline**: Internet Archive Creative Commons Netlabels (`collection:netlabels`, CC-verified) for training datasets and Audius public CORS API (`api.audius.co/v1`) for direct browser WebAudio streaming.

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
uv run pytest -v

# 2. Deploy Modal GPU services
uv run modal deploy phasenraum/modal_apps/sandbox_app.py
uv run modal deploy phasenraum/modal_apps/scorer_app.py

# 3. Verify live connectivity (Inkling-2-Mini, Inkling-Small audio+vision, Trackio, Modal EGL)
uv run python -m phasenraum.training.check_connectivity

# 4. Open interactive WebGL2 + AudioWorklet + Audius/Archive CORS player
python3 -m http.server 8080 -d player
```
