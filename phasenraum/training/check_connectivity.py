"""Phase 0 Verifiable Connectivity Check:
1. Trackio + Hugging Face token verification (MIT experiment tracking, no W&B)
2. thinkingmachines/Inkling-2-Mini (native ImagePart + text via TmlV0Renderer)
3. thinkingmachines/Inkling-Small (native AudioPart WAV + ImagePart + text)
4. Deployed Modal GPU SandboxWorker hardware EGL verification
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from phasenraum.tinker_utils import extract_assistant_text, make_audio_part, make_image_part
from phasenraum.tracking import (
    DEFAULT_TRACKIO_PROJECT,
    TrackioRun,
    load_project_env,
    resolve_hf_username,
    resolve_trackio_space_id,
)


async def check_tinker_models(sample_png: Path, sample_wav: Path) -> dict[str, Any]:
    import tinker
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    out: dict[str, Any] = {}
    service = tinker.ServiceClient()

    # 1. Inkling-2-Mini Vision + Text
    mini_name = os.environ.get("PHASENRAUM_MINI_MODEL", "thinkingmachines/Inkling-2-Mini")
    mini_client = await service.create_sampling_client_async(base_model=mini_name)
    mini_renderer = get_renderer(
        model_info.get_recommended_renderer_name(mini_name),
        get_tokenizer(mini_name),
    )
    mini_msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Identify the primary geometric motif in this image in 15 words."},
                make_image_part(sample_png),
            ],
        }
    ]
    mini_prompt = mini_renderer.build_generation_prompt(mini_msgs, effort=0.2)
    mini_resp = await mini_client.sample_async(
        prompt=mini_prompt,
        num_samples=1,
        sampling_params=tinker.SamplingParams(
            max_tokens=1024, temperature=1.0, stop=mini_renderer.get_stop_sequences()
        ),
    )
    mini_msg, mini_term = mini_renderer.parse_response(mini_resp.sequences[0].tokens)
    out["inkling_2_mini"] = {
        "model": mini_name,
        "termination": str(mini_term),
        "tokens": len(mini_resp.sequences[0].tokens),
        "preview": extract_assistant_text(mini_msg)[:240],
    }

    # 2. Inkling-Small Native Audio + Vision + Text
    small_name = "thinkingmachines/Inkling-Small"
    small_client = await service.create_sampling_client_async(base_model=small_name)
    small_renderer = get_renderer(
        model_info.get_recommended_renderer_name(small_name),
        get_tokenizer(small_name),
    )
    small_msgs = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Listen to this techno loop and view the frame. Describe the kick/groove and visual match in 20 words.",
                },
                make_image_part(sample_png),
                make_audio_part(sample_wav, fmt="wav"),
            ],
        }
    ]
    small_prompt = small_renderer.build_generation_prompt(small_msgs, effort=0.2)
    small_resp = await small_client.sample_async(
        prompt=small_prompt,
        num_samples=1,
        sampling_params=tinker.SamplingParams(
            max_tokens=1024, temperature=1.0, stop=small_renderer.get_stop_sequences()
        ),
    )
    small_msg, small_term = small_renderer.parse_response(small_resp.sequences[0].tokens)
    out["inkling_small_audio_vision"] = {
        "model": small_name,
        "termination": str(small_term),
        "tokens": len(small_resp.sequences[0].tokens),
        "preview": extract_assistant_text(small_msg)[:240],
    }
    return out


def check_modal_egl() -> dict[str, Any]:
    import modal

    SandboxWorker = modal.Cls.from_name("phasenraum-sandbox", "SandboxWorker")
    return SandboxWorker().health.remote()


def check_trackio_and_hf() -> dict[str, Any]:
    hf_user = resolve_hf_username()
    configured_space = resolve_trackio_space_id(sync_hf=False)
    suggested_space = f"{hf_user}/phasenraum-trackio" if hf_user else None

    with TrackioRun(
        project=DEFAULT_TRACKIO_PROJECT,
        name="phase0-connectivity-smoke",
        group="phase0_checks",
        local_only=True,  # Local SQLite smoke check so Phase 0 does not create a Space unprompted
        config={"check": "phase0_connectivity"},
    ) as tracker:
        tracker.log({"connectivity_ok": 1.0}, step=0)
        tracker.alert("Phase 0 connectivity check", "Trackio local SQLite logging verified.", level="info")

    return {
        "ok": True,
        "hf_authenticated": bool(hf_user),
        "hf_username": hf_user,
        "configured_space_id": configured_space,
        "suggested_space_id": suggested_space,
    }


def main() -> None:
    load_project_env()
    sample_png = Path("artifacts/phase1_gold_renders/brutalist_monolith_shadows/contact_sheet.png")
    sample_wav = Path("artifacts/phase1_gold_renders/brutalist_monolith_shadows/audio.wav")
    if not sample_png.exists() or not sample_wav.exists():
        raise FileNotFoundError(
            "Run `uv run python scripts/run_phase1_verify.py` first to generate sample WAV and PNG fixtures."
        )

    report: dict[str, Any] = {}
    try:
        report["trackio_hf"] = check_trackio_and_hf()
    except Exception as exc:  # noqa: BLE001
        report["trackio_hf"] = {"ok": False, "error": str(exc)}

    try:
        report["tinker"] = asyncio.run(check_tinker_models(sample_png, sample_wav))
    except Exception as exc:  # noqa: BLE001
        report["tinker"] = {"ok": False, "error": str(exc)}

    try:
        report["modal_egl"] = check_modal_egl()
    except Exception as exc:  # noqa: BLE001
        report["modal_egl"] = {"ok": False, "error": str(exc)}

    out_path = Path("artifacts/phase0_connectivity.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
