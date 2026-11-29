"""Phase 4A: Native-Audio Teacher Trajectory Synthesis using thinkingmachines/Inkling-Small.

Inkling-Small (276B / 12B active, Hybrid + Audio + Vision) hears the raw WAV audio
(both input techno loops and its own Turn 1 synthesized WAV) alongside visual style
references and Turn 1 contact sheets, then outputs verified 2-turn trajectories.

Before saving for Inkling-2-Mini SFT, raw audio turns are mapped cleanly to the
student's Vision+Text format (mel-spectrogram + coupling PNG + acoustic telemetry),
persisting Turn 1 feedback images on disk, preserving ThinkingParts on valid turns,
validating strict task mode compliance, and enforcing AST Jaccard diversity (<0.75).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import shutil
from pathlib import Path
from typing import Any

from phasenraum.env.dataset import PhasenraumRLDataset
from phasenraum.env.synaesthesia_env import validate_artifact_matches_task
from phasenraum.prompts import SYSTEM_PROMPT_ALLOWLIST, build_turn1_prompt, build_turn2_refinement_prompt
from phasenraum.runtime.gpu_renderer import evaluate_artifact_locally
from phasenraum.schema import SandboxResult, parse_artifact_from_text
from phasenraum.scorers.ast_gate import shingle_jaccard
from phasenraum.tinker_utils import extract_assistant_text, make_audio_part, make_image_part
from phasenraum.tracking import DEFAULT_TRACKIO_PROJECT, TrackioRun, load_project_env


def _serialize_assistant_message(msg: dict[str, Any]) -> dict[str, Any]:
    """Preserve Inkling ThinkingPart + TextPart structure in JSONL-safe form for SFT."""
    content = msg.get("content", "")
    if isinstance(content, list):
        clean_parts: list[dict[str, Any]] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            ptype = item.get("type")
            if ptype == "thinking" and "thinking" in item:
                clean_parts.append({"type": "thinking", "thinking": str(item["thinking"])})
            elif ptype == "text" and "text" in item:
                clean_parts.append({"type": "text", "text": str(item["text"])})
        if clean_parts:
            return {"role": "assistant", "content": clean_parts}
    return {"role": "assistant", "content": extract_assistant_text(msg)}


async def _eval_artifact(
    artifact: Any,
    out_dir: Path,
    ext_wav: str | None,
    alt_wav: str | None,
    modal_sandbox_cls: Any | None,
) -> SandboxResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    if modal_sandbox_cls is not None:
        ext_b64 = base64.b64encode(Path(ext_wav).read_bytes()).decode("ascii") if ext_wav else None
        alt_b64 = base64.b64encode(Path(alt_wav).read_bytes()).decode("ascii") if alt_wav else None
        payload = await asyncio.wait_for(
            modal_sandbox_cls().evaluate_artifact.remote.aio(
                artifact.model_dump(),
                external_wav_b64=ext_b64,
                alt_wav_b64=alt_b64,
                return_media=True,
            ),
            timeout=120.0,
        )
        res = SandboxResult.model_validate(payload["result"])
        media = payload.get("media", {})
        if media.get("contact_sheet_b64"):
            cs = out_dir / "contact_sheet.png"
            cs.write_bytes(base64.b64decode(media["contact_sheet_b64"]))
            res.contact_sheet_png_path = str(cs)
        if media.get("diagnostic_plot_b64"):
            dp = out_dir / "diagnostic_plot.png"
            dp.write_bytes(base64.b64decode(media["diagnostic_plot_b64"]))
            res.diagnostic_png_path = str(dp)
        if media.get("wav_b64"):
            wp = out_dir / "audio.wav"
            wp.write_bytes(base64.b64decode(media["wav_b64"]))
            res.wav_path = str(wp)
        return res

    return await asyncio.to_thread(
        evaluate_artifact_locally,
        artifact,
        out_dir,
        ext_wav,
        alt_wav,
    )


async def synthesize_teacher_dataset(
    data_root: Path,
    out_jsonl: Path,
    target_count: int = 80,
    teacher_model: str = "thinkingmachines/Inkling-Small",
    teacher_effort: float = 0.7,
    max_jaccard: float = 0.75,
    max_tokens: int = 8192,
    concurrency: int = 4,
    use_modal: bool = False,
    *,
    trackio_project: str = DEFAULT_TRACKIO_PROJECT,
    trackio_name: str = "stage1-teacher-synth",
    trackio_space_id: str | None = None,
    sync_hf: bool = False,
    enable_trackio: bool = True,
) -> dict[str, Any]:
    load_project_env()
    import tinker
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    service = tinker.ServiceClient()
    client = await service.create_sampling_client_async(base_model=teacher_model)
    renderer = get_renderer(model_info.get_recommended_renderer_name(teacher_model), get_tokenizer(teacher_model))

    modal_sandbox_cls = None
    if use_modal:
        import modal

        modal_sandbox_cls = modal.Cls.from_name("phasenraum-sandbox", "SandboxWorker")

    max_attempts = max(target_count * 3, target_count + 20)
    ds = PhasenraumRLDataset(
        data_root=data_root,
        renderer=renderer,
        split="train",
        groups_per_batch=1,
        group_size=1,
        num_batches=max_attempts,
        pinned_effort=teacher_effort,
        seed=2026,
    )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    renders_root = (out_jsonl.parent / "teacher_renders").resolve()
    renders_root.mkdir(parents=True, exist_ok=True)

    accepted_shingles: list[set[str]] = []
    stats = {"attempted": 0, "accepted": 0, "rejected_gate": 0, "rejected_duplicate": 0, "errors": 0}
    low_yield_warned = False
    state_lock = asyncio.Lock()
    sem = asyncio.Semaphore(max(1, concurrency))
    next_idx = 0

    with TrackioRun(
        project=trackio_project,
        name=trackio_name,
        group="stage1_teacher_synth",
        space_id=trackio_space_id,
        sync_hf=sync_hf,
        enabled=enable_trackio,
        config={
            "stage": "teacher_synth",
            "teacher_model": teacher_model,
            "teacher_effort": teacher_effort,
            "target_count": target_count,
            "max_jaccard": max_jaccard,
            "concurrency": concurrency,
            "use_modal": use_modal,
        },
    ) as tracker:
        with out_jsonl.open("w", encoding="utf-8") as fh:

            async def _worker() -> None:
                nonlocal next_idx, low_yield_warned
                while True:
                    async with state_lock:
                        if stats["accepted"] >= target_count or next_idx >= max_attempts:
                            return
                        idx = next_idx
                        next_idx += 1

                    task = ds.get_batch(idx)[0].task
                    task_render_dir = renders_root / task.task_id
                    t1_dir = task_render_dir / "turn1"
                    t2_dir = task_render_dir / "turn2"
                    ext_wav = task.audio_spec.wav_path if task.audio_spec else None

                    try:
                        async with sem:
                            # Teacher Turn 1: sees style PNGs + hears raw WAV if audio_to_visual
                            t1_content: list[dict[str, Any]] = [{"type": "text", "text": build_turn1_prompt(task)}]
                            student_t1_content: list[dict[str, Any]] = [{"type": "text", "text": build_turn1_prompt(task)}]
                            for p in task.style_image_paths:
                                img_part = make_image_part(p)
                                t1_content.append(img_part)
                                student_t1_content.append(img_part)
                            if task.mode == "audio_to_visual" and task.audio_spec is not None:
                                t1_content.append(make_audio_part(task.audio_spec.wav_path, fmt="wav"))
                                student_t1_content.append(make_image_part(task.audio_spec.spectrogram_png_path))

                            teacher_msgs: list[dict[str, Any]] = [
                                {"role": "system", "content": SYSTEM_PROMPT_ALLOWLIST},
                                {"role": "user", "content": t1_content},
                            ]
                            p1 = renderer.build_generation_prompt(teacher_msgs, effort=teacher_effort)
                            r1 = await asyncio.wait_for(
                                client.sample_async(
                                    prompt=p1,
                                    num_samples=1,
                                    sampling_params=tinker.SamplingParams(
                                        max_tokens=max_tokens, temperature=1.0, stop=renderer.get_stop_sequences()
                                    ),
                                ),
                                timeout=120.0,
                            )
                            msg1, _ = renderer.parse_response(r1.sequences[0].tokens)
                            txt1 = extract_assistant_text(msg1)
                            art1, err1 = parse_artifact_from_text(txt1)
                            if art1 is not None:
                                mode_err1 = validate_artifact_matches_task(art1, task)
                                if mode_err1 is not None:
                                    art1 = None
                                    err1 = mode_err1

                            res1 = (
                                await _eval_artifact(art1, t1_dir, ext_wav, task.alt_audio_wav_path, modal_sandbox_cls)
                                if art1 is not None
                                else None
                            )

                            # Teacher Turn 2: hears its own Turn 1 WAV + sees Turn 1 contact sheet & coupling plot
                            t2_text = build_turn2_refinement_prompt(res1, turn1_error=err1 if res1 is None else res1.error)
                            teacher_t2_parts: list[dict[str, Any]] = [{"type": "text", "text": t2_text}]
                            student_t2_parts: list[dict[str, Any]] = [{"type": "text", "text": t2_text}]
                            if res1 and res1.contact_sheet_png_path and Path(res1.contact_sheet_png_path).exists():
                                cs_part = make_image_part(res1.contact_sheet_png_path)
                                teacher_t2_parts.append(cs_part)
                                student_t2_parts.append(cs_part)
                            if res1 and res1.diagnostic_png_path and Path(res1.diagnostic_png_path).exists():
                                dp_part = make_image_part(res1.diagnostic_png_path)
                                teacher_t2_parts.append(dp_part)
                                student_t2_parts.append(dp_part)
                            if res1 and res1.wav_path and Path(res1.wav_path).exists():
                                teacher_t2_parts.append(make_audio_part(res1.wav_path, fmt="wav"))

                            teacher_msgs.append(msg1)
                            teacher_msgs.append({"role": "user", "content": teacher_t2_parts})
                            p2 = renderer.build_generation_prompt(teacher_msgs, effort=teacher_effort)
                            r2 = await asyncio.wait_for(
                                client.sample_async(
                                    prompt=p2,
                                    num_samples=1,
                                    sampling_params=tinker.SamplingParams(
                                        max_tokens=max_tokens, temperature=1.0, stop=renderer.get_stop_sequences()
                                    ),
                                ),
                                timeout=120.0,
                            )
                            msg2, _ = renderer.parse_response(r2.sequences[0].tokens)
                            txt2 = extract_assistant_text(msg2)
                            art2, _ = parse_artifact_from_text(txt2)
                            if art2 is not None and validate_artifact_matches_task(art2, task) is not None:
                                art2 = None

                            res2 = (
                                await _eval_artifact(art2, t2_dir, ext_wav, task.alt_audio_wav_path, modal_sandbox_cls)
                                if art2 is not None
                                else None
                            )
                    except Exception as exc:  # noqa: BLE001
                        shutil.rmtree(task_render_dir, ignore_errors=True)
                        async with state_lock:
                            stats["attempted"] += 1
                            stats["errors"] += 1
                            print(f"[teacher error {task.task_id}] {exc}")
                        continue

                    async with state_lock:
                        stats["attempted"] += 1
                        if stats["accepted"] >= target_count:
                            shutil.rmtree(task_render_dir, ignore_errors=True)
                            return

                        if res2 is None or not res2.ok or res2.ast_gate is None:
                            stats["rejected_gate"] += 1
                            shutil.rmtree(task_render_dir, ignore_errors=True)
                            continue

                        s_set = set(res2.ast_gate.shingles)
                        if any(shingle_jaccard(s_set, prev) > max_jaccard for prev in accepted_shingles):
                            stats["rejected_duplicate"] += 1
                            shutil.rmtree(task_render_dir, ignore_errors=True)
                            continue

                        # Keep Turn-1 feedback PNGs; remove Turn-2 temp files & only delete Turn-1 WAV if inside t1_dir
                        shutil.rmtree(t2_dir, ignore_errors=True)
                        if res1 and res1.wav_path:
                            wp = Path(res1.wav_path).resolve()
                            if wp.exists() and t1_dir.exists() and wp.is_relative_to(t1_dir.resolve()):
                                wp.unlink(missing_ok=True)

                        accepted_shingles.append(s_set)
                        stats["accepted"] += 1
                        t2_sync = res2.visual_sync.av_sync_score if res2.visual_sync else 0.0
                        t2_dsp = res2.dsp.dsp_health_score if res2.dsp else 0.0
                        student_record = {
                            "task_id": task.task_id,
                            "mode": task.mode,
                            "style_ids": task.style_ids,
                            "subgenre": task.subgenre,
                            "messages": [
                                {"role": "system", "content": SYSTEM_PROMPT_ALLOWLIST},
                                {"role": "user", "content": student_t1_content},
                                _serialize_assistant_message(msg1),
                                {"role": "user", "content": student_t2_parts},
                                _serialize_assistant_message(msg2),
                            ],
                            "turn1_ok": bool(res1 and res1.ok),
                            "turn2_sync": t2_sync,
                            "turn2_dsp": t2_dsp,
                        }
                        fh.write(json.dumps(student_record) + "\n")
                        fh.flush()

                        accept_rate = stats["accepted"] / max(1, stats["attempted"])
                        print(
                            f"[teacher {stats['accepted']}/{target_count} | att={stats['attempted']}] "
                            f"{task.task_id} ({task.mode}/{task.style_ids[0]}) "
                            f"t1_ok={bool(res1 and res1.ok)} sync={t2_sync:.3f} dsp={t2_dsp:.3f}"
                        )
                        tracker.log(
                            {
                                "attempted": stats["attempted"],
                                "accepted": stats["accepted"],
                                "rejected_gate": stats["rejected_gate"],
                                "rejected_duplicate": stats["rejected_duplicate"],
                                "errors": stats["errors"],
                                "accept_rate": accept_rate,
                                "turn2_sync": t2_sync,
                                "turn2_dsp": t2_dsp,
                            },
                            step=stats["attempted"],
                        )
                        if not low_yield_warned and stats["attempted"] >= 20 and accept_rate < 0.15:
                            low_yield_warned = True
                            tracker.alert(
                                "Low teacher synthesis yield",
                                f"accept_rate={accept_rate:.3f} after {stats['attempted']} attempts.",
                                level="warn",
                            )

            workers = [asyncio.create_task(_worker()) for _ in range(max(1, concurrency))]
            await asyncio.gather(*workers)

        tracker.alert(
            "Teacher synthesis complete",
            f"accepted={stats['accepted']} / attempted={stats['attempted']} -> {out_jsonl}",
            level="info",
        )

    return stats


def main() -> None:
    load_project_env()
    parser = argparse.ArgumentParser(description="Stage 1 Native-Audio Teacher Synthesis (Inkling-Small + Trackio)")
    parser.add_argument("--data-root", default="data/phase2_dataset")
    parser.add_argument("--out-jsonl", default="artifacts/phase4_sft_trajectories.jsonl")
    parser.add_argument("--target-count", type=int, default=80)
    parser.add_argument("--effort", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--use-modal", action="store_true")
    parser.add_argument("--trackio-project", default=DEFAULT_TRACKIO_PROJECT)
    parser.add_argument("--trackio-name", default="stage1-teacher-synth")
    parser.add_argument("--trackio-space-id", default=None)
    parser.add_argument("--sync-hf", action="store_true")
    parser.add_argument("--no-trackio", action="store_true")
    args = parser.parse_args()

    stats = asyncio.run(
        synthesize_teacher_dataset(
            data_root=Path(args.data_root),
            out_jsonl=Path(args.out_jsonl),
            target_count=args.target_count,
            teacher_effort=args.effort,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            use_modal=args.use_modal,
            trackio_project=args.trackio_project,
            trackio_name=args.trackio_name,
            trackio_space_id=args.trackio_space_id,
            sync_hf=args.sync_hf,
            enable_trackio=not args.no_trackio,
        )
    )
    out_stats = Path("artifacts/phase4_sft_dataset_stats.json")
    out_stats.parent.mkdir(parents=True, exist_ok=True)
    out_stats.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
