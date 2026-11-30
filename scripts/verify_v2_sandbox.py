"""Verify PHASENRAUM v2 full-song analyzer, macro-fluid renderer, gold programs, and anti-hack traps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from phasenraum.v2.audio_analyzer import analyze_full_song, format_chapters_for_prompt
from phasenraum.v2.gold_programs import build_gold_macro_fluid_program, build_v2_adversarial_hacks
from phasenraum.v2.renderer import V2MacroFluidRenderer, evaluate_v2_program_locally
from phasenraum.v2.reward import compute_v2_reward


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify PHASENRAUM v2 engine locally")
    parser.add_argument(
        "--audio",
        type=str,
        default="/tmp/innerbloom_ref/video.mp4",
        help="Path to full-length audio/video file to analyze and render",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="/tmp/phasenraum_v2_verify",
        help="Directory to write score sheet, arc sheets, and diagnostics",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Analyzing full-length audio: {args.audio}")
    profile = analyze_full_song(
        args.audio,
        out_dir=out_dir / "analysis",
        song_id="verify_song",
        title=Path(args.audio).stem,
        max_duration_sec=360.0,
    )
    print(format_chapters_for_prompt(profile))
    print(f"Score sheet PNG: {profile.score_sheet_png_path}")
    print(f"WAV slices: {profile.representative_clips}")

    renderer = V2MacroFluidRenderer(width=384, height=216)
    summary: dict[str, dict] = {"gold": {}, "adversarial": {}}
    try:
        print("\n[2/3] Evaluating Gold Macro-Fluid Programs...")
        for kernel in ("innerbloom_arc", "ferro_mercury_tides"):
            prog = build_gold_macro_fluid_program(profile, kernel_name=kernel)
            res = evaluate_v2_program_locally(
                prog,
                profile,
                out_dir=out_dir / f"gold_{kernel}",
                renderer=renderer,
            )
            rew = compute_v2_reward(res, macro_aesthetic_score=0.85, story_judge_score=0.85)
            print(f"  GOLD [{kernel}]: ok={res.ok} | elapsed={res.elapsed_ms:.0f}ms | {res.diagnostics_text}")
            print(f"    reward(mock_aes=0.85)={rew.total:.3f} | arc_sheet={res.arc_sheet_png_path}")
            summary["gold"][kernel] = {
                "ok": res.ok,
                "error": res.error,
                "diagnostics": res.diagnostics_text,
                "arc_sheet": res.arc_sheet_png_path,
                "diagnostic_plot": res.diagnostic_png_path,
                "reward": rew.model_dump(),
            }

        print("\n[3/3] Evaluating Adversarial Reward-Hacking Traps (MUST FAIL or be crushed)...")
        hacks = build_v2_adversarial_hacks(profile)
        for name, hprog in hacks.items():
            res = evaluate_v2_program_locally(
                hprog,
                profile,
                out_dir=out_dir / f"hack_{name}",
                renderer=renderer,
            )
            rew = compute_v2_reward(res, macro_aesthetic_score=0.35, story_judge_score=0.20)
            print(f"  HACK [{name}]: ok={res.ok} | reward={rew.total:.3f} | {res.diagnostics_text}")
            summary["adversarial"][name] = {
                "ok": res.ok,
                "error": res.error,
                "reward_total": rew.total,
                "diagnostics": res.diagnostics_text,
            }
    finally:
        renderer.release()

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    all_gold_ok = all(v["ok"] for v in summary["gold"].values())
    all_hacks_caught = all((not v["ok"]) or v["reward_total"] < 0.25 for v in summary["adversarial"].values())
    print(f"\nSUMMARY: gold_ok={all_gold_ok} | hacks_caught={all_hacks_caught}")
    if not (all_gold_ok and all_hacks_caught):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
