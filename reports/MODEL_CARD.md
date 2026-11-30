# Model Card: PHASENRAUM (`v2.0.0` & `v0.1.0`)

## 1. Release v2.0.0 (`phasenraum-v2-macro-fluid-rl`)

`phasenraum-v2-macro-fluid-rl` is a LoRA-adapted (`rank=32`) 2-turn multimodal RL policy trained on `thinkingmachines/Inkling-2-Mini` (`26.4B` total / `5.4B` active, Vision + Text, `tml_v0` renderer).

Given a full-length audio track's visual-acoustic score sheet (full Log-Mel spectrogram, HPSS harmonic/percussive curves, and detected musical chapter timestamps) plus a macro-fluid photographic reference contact sheet, the model live-codes a single `SongVisualProgram` JSON containing 4 to 7 quintic-Hermite-interpolated visual chapters (5 continuous physical motifs, mineral pigment palettes, fluid physics) and custom GLSL ES 3.00 (`songField` + `songGrade`). After hardware GPU verification renders a 6-chapter contact print and a 15 FPS beat-sync diagnostic plot, the policy performs Turn-2 visual self-repair and refinement.

### Released v2 Checkpoints (Tinker)

| Artifact | Tinker URI | Recommended Use |
|---|---|---|
| **Primary Production Sampler (`rl_r1_s20`)** | `tinker://520c15b9-4295-594d-a4ea-34fcc4f2e328:train:0/sampler_weights/000020` | Best multi-objective balance (`total=0.5801`, `micro_sync=0.5075`, `macro_arc=0.8525`, `gate=1.00`, `18.8%` vs gold on `n=8` holdouts; beats gold 2-0 on `ia_gt390fandorinprojet2`). Pinned default in `scripts/serve_player.py`. |
| **Primary Training State (`rl_r1_s20`)** | `tinker://520c15b9-4295-594d-a4ea-34fcc4f2e328:train:0/weights/000020` | Resume RL training from Round 1 Step 20. |
| **Peak Aesthetic Sampler (`rl_r2_s10`)** | `tinker://d394c45e-7889-5613-a047-f76ea8323611:train:0/sampler_weights/000010` | Highest DINOv3+SigLIP2 aesthetic (`0.6831`), highest chapter palette diversity (`0.6312`), `0%` malformed truncation, `75%` Turn-1 pass rate; trades off micro beat-sync (`0.3822`). |
| **Peak Judge Win-Rate Sampler (`rl_r2_final`)** | `tinker://d394c45e-7889-5613-a047-f76ea8323611:train:0/sampler_weights/final` | Peak `Inkling-Small` pairwise story win rate (`25.0%`, `3.5x` vs base) and text-macro alignment (`0.5017`); lower micro beat-sync (`0.3374`). |

### v2 Training & Reward Architecture

- **Base Model**: `thinkingmachines/Inkling-2-Mini`, `tml_v0` renderer, pinned `effort=0.7`, `max_tokens=8192`, LoRA `rank=32`.
- **Training Runs**:
  - Round 1: 30 optimizer steps (`group_size=6`, `lr=6.48e-5`, `21.07M` trained tokens, USD 23.68).
  - Round 2: 20 optimizer steps resumed from R1 Step 20 (`group_size=6`, `lr=5.40e-5`, `13.69M` trained tokens, USD 15.42) with added `r_palette_arc` scoring.
- **Reward Components**:
  1. **AST & GPU Hard Gate**: `songField` + `songGrade` signatures, <=180 GLSL lines, constant loop bounds <=48, no `while`/oversized arrays, all declared positional `uP0..uP{k-1}` uniforms used, >=2 acoustic uniforms, ModernGL 330 compilation, and chapter evolution checks.
  2. **Macro-Fluid Aesthetic (`r_macro_aesthetic`)**: Fused FP32 `timm/vit_large_patch16_dinov3.lvd1689m` + BF16 `google/siglip2-so400m-patch14-384` positive-vs-negative photographic similarity margin + zero-shot macro-fluid text margin + inter-chapter palette contrast (`r_palette_arc`).
  3. **Acoustic Alignment (`r_micro_sync`, `r_macro_arc`)**: 15 FPS drop-window motion flux correlation against kick/sub/onset envelopes verified under silent and swapped-audio counterfactuals, plus 6-chapter visual-energy vs audio-energy correlation.
  4. **Continuity & Editability (`r_continuity`, `r_param_edit`)**: Strobe rejection, non-flat spatial variance, and parameter perturbation L1 response.
  5. **Pairwise Audio+Vision Story Judge (`r_story_judge`)**: Position-debiased AB/BA evaluation via `thinkingmachines/Inkling-Small` over rendered 6-chapter contact sheets and 3 representative 6-second WAV slices (`intro`, `drop`, `breakdown`) vs hand-crafted gold programs.
  6. **Anti-Sandbagging & Anti-Collapse**: Rolling AST-shingle Jaccard archive diversity multiplier and Turn-1/Turn-2 quality blend (`0.10 * t1_q + 0.90 * core` with diagnostic `r_refine <= 0.08`; R1/R2 checkpoints logged historical additive `r_refine`, tightened to monotonic blending post-review).

### v2 Inference Quickstart

```python
import asyncio
from pathlib import Path
import tinker
from tinker_cookbook import model_info
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.tokenizer_utils import get_tokenizer
from phasenraum.tinker_utils import make_image_part
from phasenraum.v2.audio_analyzer import analyze_full_song
from phasenraum.v2.prompts import V2_SYSTEM_PROMPT, build_v2_turn1_prompt

MODEL_NAME = "thinkingmachines/Inkling-2-Mini"
V2_SAMPLER = "tinker://520c15b9-4295-594d-a4ea-34fcc4f2e328:train:0/sampler_weights/000020"

async def direct_song(audio_path: Path, out_dir: Path):
    profile = analyze_full_song(audio_path, out_dir=out_dir, song_id="live_track")
    renderer = get_renderer(
        model_info.get_recommended_renderer_name(MODEL_NAME),
        get_tokenizer(MODEL_NAME),
    )
    client = await tinker.ServiceClient().create_sampling_client_async(model_path=V2_SAMPLER)
    messages = [
        {"role": "system", "content": V2_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": build_v2_turn1_prompt(profile)},
                make_image_part(profile.score_sheet_png_path),
                make_image_part("phasenraum/v2/assets/macro_fluid_ref_sheet.png"),
            ],
        },
    ]
    prompt = renderer.build_generation_prompt(messages, effort=0.7)
    resp = await client.sample_async(
        prompt=prompt,
        num_samples=1,
        sampling_params=tinker.SamplingParams(
            max_tokens=8192, temperature=0.65, stop=renderer.get_stop_sequences()
        ),
    )
    msg, _ = renderer.parse_response(resp.sequences[0].tokens)
    return profile, msg
```

### v2 Known Limitations

- **Aesthetic vs Beat-Sync Pareto Trade-Off**: Longer RL with higher aesthetic/palette weights (Round 2) increases SigLIP2/DINOv3 aesthetic score and `Inkling-Small` story win rate up to `25.0%` (`3.5x` vs base), while reducing 15 FPS micro beat-sync (`0.5075` at R1-S20 down to `0.3374` at R2-S20). Future training should couple micro-sync with a hard floor or Lagrangian constraint.
- **Occasional Turn-1 Uniform Naming Typos**: When generating custom GLSL under novel user prompts, Turn 1 can occasionally reference invented uniform names (`uPFlow`, `uPMica`) instead of positional `uP0..uP4`. The AST gate catches this deterministically and Turn 2 repairs it; `V2_SYSTEM_PROMPT` has been tightened to prohibit named parameter uniforms directly on Turn 1.
- **Dataset Scale**: Training used 12 full-length CC techno tracks and 4 strict disjoint-artist holdouts. Expanding to 100+ multi-genre tracks and longer training horizons is the primary scaling lever.

Full v2 benchmark numbers and visuals are in [reports/v2_benchmark_results.md](v2_benchmark_results.md).

---

## 2. Archived Release v0.1.0 (`phasenraum-inkling-2-mini-rl-v0.1.0`)

Single-clip (`6s`) dark underground techno synaesthesia (`visual_shader` GLSL ES 3.00 + sandboxed JS `audio_dsp`) trained on 8 dark techno visual styles and evaluated on 2 strict zero-shot holdout styles (`ferrofluid_obsidian_spikes`, `infrared_bunker_lidar`).

- **Primary Sampler (`rl_final`, step 24)**: `tinker://79fe01c5-cc6d-5b69-ba47-3fbfdb37fa60:train:0/sampler_weights/final`
- **Primary Training State**: `tinker://79fe01c5-cc6d-5b69-ba47-3fbfdb37fa60:train:0/weights/final`
- **SFT Ablation (Negative Result, Do Not Deploy)**: `tinker://b2f24ce0-f61c-5c39-8216-8629464b80b9:train:0/sampler_weights/phasenraum-mini-sft-v1`
- **Key `n=16` Zero-Shot Holdout Deltas vs Base**: Turn-2 pass `56.25% -> 68.75%`, `coupled_av` pass `25.0% -> 62.5%` (`2.5x`), truncation `12.5% -> 3.12%`, CLAP `0.5115 -> 0.8842`, audio judge win rate `12.5% -> 20.0%`. Full details in [reports/benchmark_results.md](benchmark_results.md).
