# Model Card: PHASENRAUM (`v3.0.0`, `v2.0.0` & `v0.1.0`)

Both **PHASENRAUM v3** (unconstrained 2-pass multi-style synthesis across 6 styles and 7 genres) and **PHASENRAUM v2** (dedicated analytical macro-fluid cinematography engine) are published publicly on Tinker and packaged together in the [Hugging Face release bundle](https://huggingface.co/MuratcanKoylan/phasenraum-v3-inkling-2-mini). Moving from v2 to v3 removed v2's specialized analytical macro-fluid prelude to test multi-style and zero-shot generalization; run v2 (`scripts/serve_player.py`) when you want continuous single-domain painterly macro-fluid physics without stateful ping-pong accumulation drift, and v3 (`scripts/serve_v3_studio.py`) for multi-style 2-pass synthesis across 6 aesthetics.

## 1. Release v3.0.0 (`phasenraum-v3-universal-av-director`)

`phasenraum-v3-universal-av-director` is a LoRA-adapted (`rank=32`, `train_attn=True`, `train_mlp=True`, `train_unembed=True`) two-turn multimodal RL policy trained on `thinkingmachines/Inkling-2-Mini` (`tml_v0` renderer, `effort=0.5`, `max_tokens=10240`).

Given any full-length audio track's 3-panel visual-acoustic score sheet (Log-Mel spectrogram, HPSS harmonic/percussive envelopes, chapter energy curve, and LAION-CLAP timbre tags) and a target visual style brief, the model authors a complete `V3VisualProgram` JSON containing two custom GLSL 330 / ES 3.00 passes (`buffer_a_glsl` for RGBA16F ping-pong simulation and `image_glsl` for final compositing), 3 to 7 C2 quintic-interpolated structural chapters, and 5 named live parameters (`uP0..uP4`). After hardware ModernGL verification renders a 6-chapter arc sheet, an 8-frame beat-locked Drop motion strip, and a 15 FPS beat-sync diagnostic plot, the policy executes Turn-2 visual self-repair and refinement.

### Released v3 Checkpoints (Tinker)

| Artifact | Tinker URI | Summary (`n=36` Disjoint-Artist Holdout, 7 Genres) |
|---|---|---|
| **Primary Production Sampler (`rl_r2_step110`, 230 steps)** | `tinker://7a32d7ec-7b8d-55d0-8661-dcc59b04e0c2:train:0/sampler_weights/final` | `100.0%` GPU pass (`88.9%` T1), `0.514 [0.477, 0.549]` reward (`0.536` zero-shot), `0.467` sync, `0.409` CC0 craft, `0.318` style spec, `27.8%` blind win vs gold; `80.6%` H2H vs base, `66.7%` H2H vs `Inkling-2-Small` (`e0.5`), `66.7%` H2H vs `Base BoK-4`. With zero-oracle `BoK-4`: `0.566` reward (`0.602` zero-shot), `0.581` sync, `0.395` style spec, `30.6%` blind win vs gold (`75.0%` on `brutalist_raymarch_arch`, `58.3%` on `volumetric_laser_haze`). Pinned in `scripts/serve_v3_studio.py`. |
| **Primary Training State (`rl_r2_step110`)** | `tinker://7a32d7ec-7b8d-55d0-8661-dcc59b04e0c2:train:0/weights/final` | Resume Stage-2 RL training from cumulative Step 230. |
| **Stage 1 Final Sampler (`rl_r1_step120`, 120 steps)** | `tinker://3ea6400f-ae7f-5f82-b4b1-1ddb98c8214e:train:0/sampler_weights/final` | `97.2%` pass (`77.8%` T1), `0.452 [0.407, 0.500]` reward, `20.8%` blind win vs gold, `75.0%` H2H vs base, `69.4%` H2H vs `Inkling-2-Small`. |

### v3 Training & Evaluation Specification

- **Base Model**: `thinkingmachines/Inkling-2-Mini`, LoRA `rank=32`, `effort=0.5`, `max_tokens=10240`, `stable_reinforce`, `batch_groups=6`, `group_size=6`.
- **Curriculum**: Stage 1 (`120` steps, `lr_mult=0.14`, `60.32M` sampled / `102.43M` trained tokens, `$113.64`) followed by Stage 2 (`110` steps, `lr_mult=0.11`, judge-dominant multiplicative floors `0.48`, `49.00M` sampled / `83.11M` trained tokens, `$92.51`).
- **Data Provenance**: `154` permissive CC tracks (`71` CC-BY, `46` CC-BY-SA, `37` CC0; `107` train / `47` holdout; `0` artist overlap across `7` genres) + `48` verified `CC0`/`PDM` positive visual anchors and `16` verified `CC0`/`PDM` negative anchors (zero copyrighted media, zero self-rendered shader baselines inside reward targets).
- **Zero-Shot Holdout Styles**: `lidar_topography_grid` and `analog_oscilloscope_crt` were completely excluded from RL training prompts, centroids, and contrastive negatives.

### v3 Inference Quickstart

```python
import asyncio
from pathlib import Path
import tinker
from tinker_cookbook import model_info
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.tokenizer_utils import get_tokenizer
from phasenraum.tinker_utils import make_image_part_from_bytes
from phasenraum.v3.audio_analyzer import analyze_v3_song
from phasenraum.v3.prompts import build_v3_system_prompt, build_v3_turn1_prompt

MODEL_NAME = "thinkingmachines/Inkling-2-Mini"
V3_SAMPLER = "tinker://7a32d7ec-7b8d-55d0-8661-dcc59b04e0c2:train:0/sampler_weights/final"

async def direct_v3_song(audio_path: Path, out_dir: Path, style_id: str = "brutalist_raymarch_arch"):
    profile = analyze_v3_song(audio_path, out_dir=out_dir, song_id="live_track")
    renderer = get_renderer(
        model_info.get_recommended_renderer_name(MODEL_NAME),
        get_tokenizer(MODEL_NAME),
    )
    client = await tinker.ServiceClient().create_sampling_client_async(model_path=V3_SAMPLER)
    sheet_bytes = Path(profile.score_sheet_png_path).read_bytes()
    messages = [
        {"role": "system", "content": build_v3_system_prompt()},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": build_v3_turn1_prompt(profile, style_id)},
                make_image_part_from_bytes(sheet_bytes),
            ],
        },
    ]
    prompt = renderer.build_generation_prompt(messages, effort=0.5)
    resp = await client.sample_async(
        prompt=prompt,
        num_samples=1,
        sampling_params=tinker.SamplingParams(
            max_tokens=10240, temperature=0.65, stop=renderer.get_stop_sequences()
        ),
    )
    msg, _ = renderer.parse_response(resp.sequences[0].tokens)
    return profile, msg
```

### v3 Known Limitations

- **`reaction_diffusion_bio` Warmup Horizon**: 18-frame `Buffer A` warmup in the verifier is too short for Gray-Scott reaction-diffusion PDEs to converge from a central seed into crisp labyrinths, and CC0 microscopy photographs sit far from procedural PDE renders in SigLIP2 space (`0.378` reward at `K=1`, `0.0%` win vs gold).
- **Proxy-vs-Judge Divergence Under `BoK-4` on `macro_fluid_mineral`**: Judge-free `BoK-4` raises `micro_sync` (`0.482 -> 0.591`) and `style_spec` (`0.515 -> 0.569`) on `macro_fluid_mineral` while lowering blind judge win rate (`33.3% -> 8.3%`), illustrating Goodhart tension when selecting purely on proxy metrics.
- **Tinker Checkpoint Hosting**: `thinkingmachines/Inkling-2-Mini` checkpoints are hosted on Tinker and shared across Tinker organizations via `RestClient.publish_checkpoint_from_tinker_path` rather than raw `.safetensors` downloads.

Full v3 research analysis, ablations, and plots are in [reports/v3_research_article.md](v3_research_article.md).

---

## 2. Release v2.0.0 (`phasenraum-v2-macro-fluid-rl`)

`phasenraum-v2-macro-fluid-rl` is a LoRA-adapted (`rank=32`) 2-turn multimodal RL policy trained on `thinkingmachines/Inkling-2-Mini` (`effort=0.7`, `max_tokens=8192`) for single-style full-song macro-fluid cinematography (`12` train + `4` disjoint-artist holdout CC techno tracks).

| Artifact | Tinker URI | Recommended Use |
|---|---|---|
| **Primary Production Sampler (`rl_r1_s20`)** | `tinker://520c15b9-4295-594d-a4ea-34fcc4f2e328:train:0/sampler_weights/000020` | Best v2 balance (`total=0.5801`, `micro_sync=0.5075`, `macro_arc=0.8525`, `gate=1.00`, `18.8%` vs gold). Published publicly on Tinker and pinned in `scripts/serve_player.py`. |
| **Peak Aesthetic Sampler (`rl_r2_s10`, archived)** | `tinker://d394c45e-7889-5613-a047-f76ea8323611:train:0/sampler_weights/000010` | Peak v2 DINOv3+SigLIP2 aesthetic (`0.6831`) and palette diversity (`0.6312`), lower sync (`0.3822`). Expired from Tinker storage; historical reference only. |
| **Peak Judge Win-Rate Sampler (`rl_r2_final`, archived)** | `tinker://d394c45e-7889-5613-a047-f76ea8323611:train:0/sampler_weights/final` | Peak v2 `Inkling-Small` story win rate (`25.0%`), lower sync (`0.3374`). Expired from Tinker storage; historical reference only. |

Full v2 benchmark numbers and visuals are in [reports/v2_benchmark_results.md](v2_benchmark_results.md).

---

## 3. Archived Release v0.1.0 (`phasenraum-inkling-2-mini-rl-v0.1.0`)

Single-clip (`6s`) dark underground techno synaesthesia (`visual_shader` GLSL ES 3.00 + sandboxed JS `audio_dsp`) trained on 8 dark techno visual styles and evaluated on 2 strict zero-shot holdout styles (`ferrofluid_obsidian_spikes`, `infrared_bunker_lidar`).

- **Primary Sampler (`rl_final`, step 24, archived)**: `tinker://79fe01c5-cc6d-5b69-ba47-3fbfdb37fa60:train:0/sampler_weights/final` (expired from Tinker storage; historical reference only).
- **SFT Ablation (Negative Result, Do Not Deploy)**: `tinker://b2f24ce0-f61c-5c39-8216-8629464b80b9:train:0/sampler_weights/phasenraum-mini-sft-v1`
- **Full Benchmark**: [reports/benchmark_results.md](benchmark_results.md).
