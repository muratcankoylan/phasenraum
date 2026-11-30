"""Render showcase 1280x720@30fps H.264+AAC MP4s from winning PHASENRAUM v3 RL holdout evaluations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from phasenraum.v3.renderer import render_v3_full_song_mp4
from phasenraum.v3.schema import V3SongProfile, V3VisualProgram


def main() -> None:
    ap = argparse.ArgumentParser(description="Render PHASENRAUM v3 showcase MP4s across all 6 styles")
    ap.add_argument("--eval-dir", required=True, help="Winning RL eval directory containing eval_report.json")
    ap.add_argument("--corpus", default="data/v3_dataset/corpus_manifest.json")
    ap.add_argument("--out-dir", default="reports/v3_showcase")
    ap.add_argument("--duration", type=float, default=20.0, help="Clip duration around peak drop (seconds)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rep = json.loads((eval_dir / "eval_report.json").read_text())
    corpus = json.loads(Path(args.corpus).read_text())
    profile_map = {
        e["song_id"]: Path(e["profile_path"])
        for e in (corpus.get("tracks") or corpus.get("songs") or [])
    }

    # Select best winning episode per style (4 seen + 2 strict zero-shot holdout styles)
    by_style: dict[str, list[dict]] = {}
    for ep in rep["episodes"]:
        if not ep.get("ok"):
            continue
        by_style.setdefault(ep["style_id"], []).append(ep)

    manifest_items = []
    for sid, items in sorted(by_style.items()):
        items.sort(key=lambda x: float(x.get("reward", 0.0)), reverse=True)
        best = items[0]
        ep_dir = eval_dir / best["key"]
        prog_path = ep_dir / "program.json"
        if not prog_path.exists():
            print(f"Skipping {sid}: missing {prog_path}")
            continue
        prof_path = profile_map.get(best["song_id"])
        if prof_path is None or not prof_path.exists():
            print(f"Skipping {sid}: missing profile for {best['song_id']}")
            continue
        prog = V3VisualProgram.model_validate(json.loads(prog_path.read_text()))
        prof = V3SongProfile.model_validate(json.loads(prof_path.read_text()))

        # Center the showcase clip around the highest-energy drop/climax chapter midpoint
        peak_ch = max(
            prof.chapters,
            key=lambda c: (1 if c.role in ("drop", "climax") else 0, float(c.energy_mean)),
        )
        t_center = 0.5 * (float(peak_ch.t_start) + float(peak_ch.t_end))
        t_start = max(0.0, min(t_center - args.duration * 0.35, max(0.0, prof.duration_sec - args.duration)))
        mp4_path = out_dir / f"{sid}__{prof.genre}__{best['song_id'][:24]}.mp4"
        print(
            f"Rendering {sid} ({best['style_split']}, {prof.genre}, rew={best['reward']:.3f}) "
            f"[{t_start:.1f}s..{t_start + args.duration:.1f}s] -> {mp4_path.name}",
            flush=True,
        )
        render_v3_full_song_mp4(
            prog=prog,
            profile=prof,
            out_mp4_path=mp4_path,
            width=args.width,
            height=args.height,
            fps=args.fps,
            t_start=t_start,
            max_duration_sec=args.duration,
        )
        manifest_items.append(
            {
                "style_id": sid,
                "style_split": best["style_split"],
                "genre": prof.genre,
                "song_id": best["song_id"],
                "song_title": prof.title,
                "artist": prof.artist,
                "license": prof.license,
                "reward": best["reward"],
                "micro_sync": (best.get("metrics") or {}).get("v3/micro_sync"),
                "visual_craft": (best.get("craft") or {}).get("visual_craft_score"),
                "judge_win": (best.get("judge") or {}).get("win_score"),
                "mp4_path": str(mp4_path),
                "program_path": str(prog_path),
                "arc_sheet_path": best.get("arc_sheet_path"),
                "motion_strip_path": best.get("motion_strip_path"),
            }
        )

    (out_dir / "showcase_manifest.json").write_text(json.dumps(manifest_items, indent=2))
    print(f"Rendered {len(manifest_items)} showcase MP4s -> {out_dir}")


if __name__ == "__main__":
    main()
