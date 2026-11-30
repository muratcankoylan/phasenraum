# Model Card: `phasenraum-inkling-2-mini-rl-v0.1.0`

## Model Summary

`phasenraum-inkling-2-mini-rl-v0.1.0` is a LoRA-adapted multimodal reasoning and code-synthesis policy trained on `thinkingmachines/Inkling-2-Mini` (`26.4B` total / `5.4B` active parameters, Vision + Text, `tml_v0` renderer).

Given dark underground visual style reference images and optional techno audio telemetry (mel-spectrogram + BPM/onset statistics), the model generates self-contained mathematical audiovisual programs (`visual_shader` in GLSL ES 3.00 + `audio_dsp` in pure sandboxed JavaScript DSP + 3 to 5 live interactive `params`), then performs Turn-2 visual and acoustic self-refinement after inspecting its rendered 2x2 contact sheet and audio-visual coupling diagnostic plot.

## Released Checkpoints (Tinker)

| Artifact | Tinker URI | Recommended Use |
|---|---|---|
| **Primary Release Sampler (`rl_final`, step 24)** | `tinker://79fe01c5-cc6d-5b69-ba47-3fbfdb37fa60:train:0/sampler_weights/final` | Best zero-shot `coupled_av` pass rate (`62.5%` n=16 / `66.7%` combined vs `25.0%` base), highest CLAP (`0.8842`), audio DSP (`0.4240`), and n=16 reward (`0.3668`). |
| **Primary Release Training State (`rl_final`, step 24)** | `tinker://79fe01c5-cc6d-5b69-ba47-3fbfdb37fa60:train:0/weights/final` | Resume RL or continue training with lower LR / larger group budgets. |
| **Alternative Sampler (`rl_step8`, step 8)** | `tinker://79fe01c5-cc6d-5b69-ba47-3fbfdb37fa60:train:0/sampler_weights/000008` | Early RL checkpoint with peak 2-turn visual contrast on `n=8` (`style_contrast=0.4877`, `r_aesthetic=0.3487` on `n=16`). |
| **Alternative Sampler (`rl_step16`, step 16)** | `tinker://79fe01c5-cc6d-5b69-ba47-3fbfdb37fa60:train:0/sampler_weights/000016` | Mid-run checkpoint (train `n=8` `mean_vlm_vis_win=0.050`; `0.250` on 1/2 passing `industrial_slag_fracture` prompts, style mean `0.125`, `order_agreement=0.5`). |
| **SFT Ablation Sampler (`sft_v1`, do not deploy)** | `tinker://b2f24ce0-f61c-5c39-8216-8629464b80b9:train:0/sampler_weights/phasenraum-mini-sft-v1` | Archived negative-result ablation demonstrating gate-only rejection-sampled SFT collapse. |

## Architecture and Training Details

- **Base Model**: `thinkingmachines/Inkling-2-Mini` (`tml_v0` renderer, pinned `effort=0.7`, `max_tokens=8192`).
- **Adapter**: LoRA `rank=32`.
- **RL Algorithm**: Multi-turn asynchronous `stable_reinforce` (`groups_per_batch=6`, `group_size=8`, `sampling_steps_ahead=1`, `lr=4.32e-5`, `24` optimizer steps, `15.50M` trained tokens, `$17.77` total Tinker spend).
- **Reward Stack**:
  1. **Hard Gate**: Static AST & allowlist gate (<=240 lines hard cap with soft compactness penalty above 190 lines, constant loop bounds <=128 in `audio_dsp` and <=64 in `visual_shader`, zero `while` loops, no oversized arrays, all declared `p*` parameters used), Node `vm` isolated DSP execution (finite Float32, RMS/crest/spectral flatness/beat/bar-evolution health), ModernGL hardware EGL WebGL2 compilation, counterfactual audio reactivity (`silent_audio` + `swapped_audio` L1 diffs), and parameter perturbation verification.
  2. **Contrastive Visual Style (`r_style_contrast`)**: 2176-d fused `timm/vit_large_patch16_dinov3.lvd1689m` (FP32) + `google/siglip2-so400m-patch14-384` (BF16) cosine margin against training style centroids (strictly excluding holdout centroids during training).
  3. **Dark Techno Aesthetic (`r_aesthetic`)**: Zero-shot SigLIP2 preference margin over dark architectural contrast vs generic neon/flat frames.
  4. **Audio Alignment (`clap_score`)**: `laion/clap-htsat-unfused` subgenre prompt scoring.
  5. **Native Audio+Vision Pairwise Judge (`vlm_vis_win`, `vlm_aud_win`)**: Position-debiased (AB+BA concurrent) evaluation using `thinkingmachines/Inkling-Small` (native WAV + contact sheets) on Turn 2 against reference pool entries.
  6. **Anti-Collapse & Anti-Sandbagging**: Rolling archive AST-shingle Jaccard diversity penalty (`RollingArchiveDiversityPenalizer`) and matched judge-free Turn 1 -> Turn 2 refinement delta (`r_refine`).

## Style Taxonomy and Split Hygiene

- **8 Training Styles**: `brutalist_monolith_shadows`, `crt_phosphor_oscilloscope`, `acid_thermal_corrosion`, `dub_tape_echo_fog`, `nocturnal_sonar_telemetry`, `industrial_slag_fracture`, `op_art_void_interference`, `xerox_zine_noir`.
- **2 Strict Zero-Shot Holdouts**: `ferrofluid_obsidian_spikes`, `infrared_bunker_lidar`.
- **Zero-Leakage Guarantees**: Holdout style images, holdout centroids, holdout reference pool entries, and eval audio clips are programmatically isolated from training batches and negative centroids (enforced by unit tests in `tests/test_training_pipeline.py`).

## Evaluation Summary (`n=16` Strict Zero-Shot Holdouts)

- Turn-2 Gate Pass Rate: `56.25%` -> `68.75%` (`+12.5 pp`)
- `coupled_av` Simultaneous Audio+Visual Pass Rate: `25.00%` -> `62.50%` (`2.5x`)
- Malformed Truncation Rate: `12.50%` -> `3.12%` (`-75%`)
- Mean Reward: `0.3223` -> `0.3668` (`+13.8%`)
- DINOv3+SigLIP2 Style Contrast: `0.3549` -> `0.4070` (`+14.7%`)
- LAION-CLAP Club Audio Score: `0.5115` -> `0.8842` (`+72.9%`)
- Native Audio Pairwise Judge Win Rate vs Hand-Crafted Gold Audio: `12.5%` -> `20.0%` (`+60%`)

Full metrics and visual comparisons are in [reports/benchmark_results.md](benchmark_results.md).

## Inference Quickstart

```python
import asyncio
import tinker
from tinker_cookbook import model_info
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.tokenizer_utils import get_tokenizer
from phasenraum.prompts import SYSTEM_PROMPT_ALLOWLIST
from phasenraum.tinker_utils import make_image_part

MODEL_NAME = "thinkingmachines/Inkling-2-Mini"
RELEASE_SAMPLER = "tinker://79fe01c5-cc6d-5b69-ba47-3fbfdb37fa60:train:0/sampler_weights/final"

async def generate(style_png: str, prompt_text: str):
    renderer = get_renderer(
        model_info.get_recommended_renderer_name(MODEL_NAME),
        get_tokenizer(MODEL_NAME),
    )
    client = await tinker.ServiceClient().create_sampling_client_async(model_path=RELEASE_SAMPLER)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_ALLOWLIST},
        {"role": "user", "content": [{"type": "text", "text": prompt_text}, make_image_part(style_png)]},
    ]
    prompt = renderer.build_generation_prompt(messages, effort=0.7)
    resp = await client.sample_async(
        prompt=prompt,
        num_samples=1,
        sampling_params=tinker.SamplingParams(
            max_tokens=8192, temperature=0.7, stop=renderer.get_stop_sequences()
        ),
    )
    msg, _ = renderer.parse_response(resp.sequences[0].tokens)
    return msg
```

## Limitations and Next Directions

- **Visual Pairwise Win Rate vs Gold References**: While `rl_final` improved zero-shot `coupled_av` reliability by 2.5x and audio judge win rate to 20%, visual pairwise win rate against hand-crafted multi-pass reference shaders remained near 0% on the two zero-shot holdouts (peaking at `19.8%` on train batches at Step 14). Scaling RL beyond 24 steps with cosine LR decay and a larger LoRA rank (`64`) or higher `r_visual_taste` weight is the direct next step.
- **Audio Synthesis Ceiling**: The 14-primitive JS DSP prelude deliberately excludes external sample libraries to guarantee self-contained mathematical execution in WebAudio `AudioWorklet`. Percussion realism is bounded by deterministic synthesis primitives.
- **Browser Execution Security**: Generated JS DSP must always be screened through `phasenraum.scorers.ast_gate.check_ast_gate` (and the player's `DSP_BANNED_RE` gate) before loading into an `AudioWorklet`.
