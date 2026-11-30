"""Apples-to-apples Strict Holdout Full-Song Evaluation for PHASENRAUM v2 (Base vs Trained RL)."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import modal
import numpy as np
import tinker
from tinker_cookbook import model_info
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.renderers.base import ParseTermination
from tinker_cookbook.tokenizer_utils import get_tokenizer

from phasenraum.tinker_utils import extract_assistant_text, make_image_part
from phasenraum.tracking import load_project_env
from phasenraum.v2.prompts import V2_SYSTEM_PROMPT, build_v2_turn1_prompt, build_v2_turn2_prompt
from phasenraum.v2.renderer import evaluate_v2_program_locally
from phasenraum.v2.reward import compute_v2_judge_free_quality, compute_v2_reward
from phasenraum.v2.schema import SongAudioProfile, V2SandboxResult, parse_v2_program_from_text
from phasenraum.v2.story_judge import V2StoryJudge


def _extract_thought(msg: dict[str, Any]) -> str:
    c = msg.get("content")
    if isinstance(c, list):
        parts = []
        for p in c:
            if isinstance(p, dict) and p.get("type") == "thinking":
                parts.append(str(p.get("thinking") or ""))
        return "\n".join(parts).strip()
    return ""


async def _eval_one_song(
    *,
    song_rec: dict[str, Any],
    ref_style_sheet: str,
    anchors: dict[str, Any],
    sampling_client: Any,
    renderer: Any,
    scorer: Any,
    judge: V2StoryJudge | None,
    effort: float,
    max_tokens: int,
    out_dir: Path,
) -> dict[str, Any]:
    prof = SongAudioProfile.model_validate_json(Path(song_rec["profile_path"]).read_text(encoding="utf-8"))
    sdir = out_dir / prof.song_id
    sdir.mkdir(parents=True, exist_ok=True)

    user_content: list[dict[str, Any]] = [{"type": "text", "text": build_v2_turn1_prompt(prof)}]
    if prof.score_sheet_png_path and Path(prof.score_sheet_png_path).exists():
        user_content.append(make_image_part(prof.score_sheet_png_path))
    if ref_style_sheet and Path(ref_style_sheet).exists():
        user_content.append(make_image_part(ref_style_sheet))

    history: list[dict[str, Any]] = [
        {"role": "system", "content": V2_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    params = tinker.SamplingParams(
        max_tokens=max_tokens,
        temperature=0.6,
        stop=renderer.get_stop_sequences(),
    )

    traces: list[dict[str, Any]] = []
    t1_q = 0.0
    final_prog = None
    final_res = V2SandboxResult(ok=False, error="uninitialized")
    final_aes = 0.0
    final_judge = 0.5
    final_scored_judge = False

    for turn_idx in (1, 2):
        prompt = renderer.build_generation_prompt(history, effort=effort)
        out = await asyncio.wait_for(
            sampling_client.sample_async(prompt=prompt, num_samples=1, sampling_params=params),
            timeout=180.0,
        )
        msg, term = renderer.parse_response(out.sequences[0].tokens)
        thought = _extract_thought(msg)
        raw_txt = extract_assistant_text(msg)

        if term == ParseTermination.MALFORMED:
            err = "ParseTermination.MALFORMED"
            prog = None
        else:
            prog, err = parse_v2_program_from_text(raw_txt)

        tdir = sdir / f"turn_{turn_idx}"
        if prog is not None:
            res = await asyncio.to_thread(evaluate_v2_program_locally, prog, prof, out_dir=tdir)
        else:
            res = V2SandboxResult(ok=False, error=err or "Parse error")

        aes_score = 0.0
        aes_detail: dict[str, Any] = {}
        if res.ok and res.chapter_keyframe_paths:
            kfs_b64 = [base64.b64encode(Path(p).read_bytes()).decode("ascii") for p in res.chapter_keyframe_paths]
            aes_detail = await scorer.score_v2_macro_fluid.remote.aio(
                chapter_images_b64=kfs_b64,
                positive_bank_vecs=anchors["positive_bank_vecs"],
                negative_bank_vecs=anchors["negative_bank_vecs"],
            )
            aes_score = float(aes_detail["macro_aesthetic_score"])

        q = compute_v2_judge_free_quality(res, macro_aesthetic_score=aes_score)
        traces.append(
            {
                "turn": turn_idx,
                "ok": res.ok,
                "error": res.error,
                "thought": thought[:2500],
                "diagnostics": res.diagnostics_text,
                "macro_aesthetic": aes_score,
                "quality_no_judge": round(q, 4),
                "arc_sheet": res.arc_sheet_png_path,
            }
        )

        if turn_idx == 1:
            t1_q = q
            history.append(msg if term != ParseTermination.MALFORMED else {"role": "assistant", "content": raw_txt})
            fb: list[dict[str, Any]] = [
                {"type": "text", "text": build_v2_turn2_prompt(res, turn1_error=res.error if not res.ok else None)}
            ]
            if res.arc_sheet_png_path and Path(res.arc_sheet_png_path).exists():
                fb.append(make_image_part(res.arc_sheet_png_path))
            if res.diagnostic_png_path and Path(res.diagnostic_png_path).exists():
                fb.append(make_image_part(res.diagnostic_png_path))
            history.append({"role": "user", "content": fb})
        else:
            final_prog = prog
            final_res = res
            final_aes = aes_score
            if res.ok and judge is not None and res.arc_sheet_png_path and song_rec.get("gold_arc_sheet_png"):
                clips = prof.representative_clips or {}
                j = await judge.score_candidate_vs_reference(
                    song_title=prof.title,
                    ref_style_sheet=ref_style_sheet,
                    cand_arc_png=res.arc_sheet_png_path,
                    ref_arc_png=song_rec["gold_arc_sheet_png"],
                    drop_wav=clips.get("drop"),
                    breakdown_wav=clips.get("breakdown") or clips.get("intro"),
                )
                final_judge = float(j["story_win_rate"])
                final_scored_judge = True

    rb = compute_v2_reward(
        final_res,
        macro_aesthetic_score=final_aes,
        story_judge_score=final_judge if final_scored_judge else 0.5,
        turn1_quality_no_judge=t1_q,
        is_turn2=True,
    )
    if final_prog is not None:
        (sdir / "final_program.json").write_text(final_prog.model_dump_json(indent=2), encoding="utf-8")

    return {
        "song_id": prof.song_id,
        "title": prof.title,
        "bpm": prof.bpm,
        "duration_sec": prof.duration_sec,
        "turn1_ok": traces[0]["ok"],
        "turn2_ok": final_res.ok,
        "turn1_quality": round(t1_q, 4),
        "turn2_quality_no_judge": round(compute_v2_judge_free_quality(final_res, final_aes), 4),
        "reward": rb.model_dump(),
        "story_judge_win_rate": final_judge if final_scored_judge else None,
        "final_arc_sheet": final_res.arc_sheet_png_path,
        "final_diagnostic": final_res.diagnostic_png_path,
        "traces": traces,
    }


async def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    load_project_env()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    anchors = json.loads(Path(manifest["aesthetic_anchors_json"]).read_text(encoding="utf-8"))
    ref_sheet = manifest["macro_fluid_ref_sheet_png"]
    songs = manifest["holdout_songs"] if args.split == "holdout" else manifest["train_songs"][:4]

    service_client = tinker.ServiceClient()
    if args.sampler_path:
        sampling_client = await service_client.create_sampling_client_async(model_path=args.sampler_path)
    else:
        sampling_client = await service_client.create_sampling_client_async(base_model=args.model)

    tokenizer = get_tokenizer(args.model)
    renderer = get_renderer(model_info.get_recommended_renderer_name(args.model), tokenizer)
    scorer = modal.Cls.from_name("phasenraum-scorer", "NeuralScorer")()
    judge = V2StoryJudge() if args.use_judge else None

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for rec in songs:
        print(f"Evaluating [{args.label}] on {rec['song_id']} ({rec['title'][:42]})...", flush=True)
        r = await _eval_one_song(
            song_rec=rec,
            ref_style_sheet=ref_sheet,
            anchors=anchors,
            sampling_client=sampling_client,
            renderer=renderer,
            scorer=scorer,
            judge=judge,
            effort=args.effort,
            max_tokens=args.max_tokens,
            out_dir=out_dir,
        )
        rew = r["reward"]
        print(
            f"  -> ok={r['turn2_ok']} (t1={r['turn1_ok']}) | total={rew['total']:.3f} | "
            f"aes={rew['r_macro_aesthetic']:.3f} micro={rew['r_micro_sync']:.3f} "
            f"arc={rew['r_macro_arc']:.3f} cont={rew['r_continuity']:.3f} judge={r['story_judge_win_rate']}",
            flush=True,
        )
        results.append(r)

    def _mean(vals: list[float]) -> float:
        return round(float(np.mean(vals)), 4) if vals else 0.0

    summary = {
        "label": args.label,
        "model": args.model,
        "sampler_path": args.sampler_path,
        "split": args.split,
        "n_songs": len(results),
        "turn1_pass_rate": _mean([float(r["turn1_ok"]) for r in results]),
        "turn2_pass_rate": _mean([float(r["turn2_ok"]) for r in results]),
        "mean_reward_total": _mean([r["reward"]["total"] for r in results]),
        "mean_macro_aesthetic": _mean([r["reward"]["r_macro_aesthetic"] for r in results]),
        "mean_micro_sync": _mean([r["reward"]["r_micro_sync"] for r in results]),
        "mean_macro_arc": _mean([r["reward"]["r_macro_arc"] for r in results]),
        "mean_continuity": _mean([r["reward"]["r_continuity"] for r in results]),
        "mean_param_edit": _mean([r["reward"]["r_param_edit"] for r in results]),
        "mean_story_judge": _mean([r["story_judge_win_rate"] for r in results if r["story_judge_win_rate"] is not None]),
        "songs": results,
    }
    out_json = out_dir / "eval_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== SUMMARY [{args.label}] ({args.split}, N={len(results)}) ===", flush=True)
    for k in (
        "turn1_pass_rate", "turn2_pass_rate", "mean_reward_total",
        "mean_macro_aesthetic", "mean_micro_sync", "mean_macro_arc",
        "mean_continuity", "mean_param_edit", "mean_story_judge",
    ):
        print(f"  {k:22s}: {summary[k]}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PHASENRAUM v2 on strict holdout full-length songs")
    parser.add_argument("--manifest", default="data/v2_dataset/manifest.json")
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--sampler-path", default=None)
    parser.add_argument("--label", default="base_v2")
    parser.add_argument("--split", choices=["holdout", "train"], default="holdout")
    parser.add_argument("--effort", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--out-dir", default="reports/v2_eval_base")
    parser.add_argument("--use-judge", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_eval(args))


if __name__ == "__main__":
    main()
