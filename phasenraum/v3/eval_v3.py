"""Rigorous multi-baseline evaluation harness for PHASENRAUM v3.

Evaluates any policy or baseline on the strict disjoint-artist multi-genre holdout split across BOTH:
  - Seen styles (`V3_TRAIN_STYLE_IDS`, 4 styles) on unseen songs/artists
  - Strict zero-shot holdout styles (`V3_HOLDOUT_STYLE_IDS`, 2 styles) on unseen songs/artists

Supported systems (`--mode`):
  - `policy`: Thinking Machines model (`thinkingmachines/Inkling-2-Mini`, `thinkingmachines/Inkling-2-Small`,
    `thinkingmachines/Inkling-Small`) or any Tinker RL sampler checkpoint (`--checkpoint tinker://...`).
    When `--native-audio` is set (for `Inkling-Small`), feeds native Drop + Breakdown WAV clips into Turn 1!
  - `gold`: Deterministic `v3_gold_baselines` (evaluated on the EXACT same clean non-circular CC0 visual craft
    + micro-sync + macro-arc + continuity + param-edit metrics!).

Computes per-split means, 95% bootstrap confidence intervals, per-style & per-genre breakdowns, and blind
video-level + native-audio `V3StoryJudge` head-to-head win rates vs `v3_gold_baselines` (or vs any opponent run dir!).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from phasenraum.tinker_utils import make_audio_part_from_bytes, make_image_part_from_bytes
from phasenraum.tracking import load_project_env
from phasenraum.v3.env import (
    V3EpisodeTask,
    V3RuntimeBackend,
    V3VisualDirectorEnv,
    load_v3_tasks,
)
from phasenraum.v3.gold_baselines import build_v3_gold_baseline
from phasenraum.v3.prompts import build_v3_system_prompt, build_v3_turn1_prompt
from phasenraum.v3.reward import compute_v3_judge_free_quality, compute_v3_reward
from phasenraum.v3.story_judge import V3StoryJudge
from phasenraum.v3.styles import V3_ALL_STYLE_IDS, V3_HOLDOUT_STYLE_IDS, V3_TRAIN_STYLE_IDS


def _bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 123) -> tuple[float, float, float]:
    if not vals:
        return 0.0, 0.0, 0.0
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(np.mean(arr))
    if len(arr) < 2:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo = float(np.percentile(boots, 2.5))
    hi = float(np.percentile(boots, 97.5))
    return round(mean, 4), round(lo, 4), round(hi, 4)


def select_balanced_holdout_episodes(
    all_holdout_tasks: list[V3EpisodeTask],
    *,
    seen_per_style: int = 6,
    holdout_per_style: int = 6,
    seed: int = 2026,
) -> list[V3EpisodeTask]:
    """Select a deterministic, genre-stratified holdout benchmark covering all 6 styles (4 seen + 2 zero-shot).

    Default: 4 seen styles x 6 songs + 2 zero-shot styles x 6 songs = 36 disjoint-artist episodes across 7 genres!
    """
    rng = random.Random(seed)
    by_style: dict[str, list[V3EpisodeTask]] = {}
    for t in all_holdout_tasks:
        by_style.setdefault(t.style_id, []).append(t)

    selected: list[V3EpisodeTask] = []
    for style_id in V3_ALL_STYLE_IDS:
        pool = list(by_style.get(style_id, []))
        target_n = seen_per_style if style_id in V3_TRAIN_STYLE_IDS else holdout_per_style
        # Stratify round-robin across genres so every genre is represented in every style!
        by_genre: dict[str, list[V3EpisodeTask]] = {}
        for t in pool:
            by_genre.setdefault(t.profile.genre, []).append(t)
        for g_list in by_genre.values():
            g_list.sort(key=lambda x: x.song_id)
            rng.shuffle(g_list)
        genres = sorted(by_genre.keys())
        rng.shuffle(genres)
        picked: list[V3EpisodeTask] = []
        cursor = {g: 0 for g in genres}
        while len(picked) < target_n and any(cursor[g] < len(by_genre[g]) for g in genres):
            for g in genres:
                if len(picked) >= target_n:
                    break
                if cursor[g] < len(by_genre[g]):
                    picked.append(by_genre[g][cursor[g]])
                    cursor[g] += 1
        selected.extend(picked)
    return selected


class _JudgeFreeBackendProxy:
    """Wraps V3RuntimeBackend with judge disabled for strict zero-oracle Best-of-K selection."""

    def __init__(self, inner: V3RuntimeBackend) -> None:
        self._inner = inner

    async def evaluate_sandbox(self, prog: Any, profile: Any) -> Any:
        return await self._inner.evaluate_sandbox(prog, profile)

    async def score_visual_craft(self, keyframes_b64: list[str], style_id: str) -> dict[str, float]:
        return await self._inner.score_visual_craft(keyframes_b64, style_id)

    async def judge_candidate(self, *args: Any, **kwargs: Any) -> None:
        return None


async def _rollout_one_policy_env(
    task: V3EpisodeTask,
    sampling_client: Any,
    renderer: Any,
    backend: Any,
    *,
    effort: float,
    max_tokens: int,
    temperature: float,
    max_turns: int,
    native_audio: bool,
) -> tuple[V3VisualDirectorEnv, Any]:
    import tinker

    env = V3VisualDirectorEnv(task, renderer, backend, max_turns=max_turns, pinned_effort=effort)
    if native_audio and (task.drop_wav_bytes or task.breakdown_wav_bytes):
        parts: list[dict[str, Any]] = [
            {"type": "text", "text": build_v3_turn1_prompt(task.profile, task.style_id)},
            make_image_part_from_bytes(task.score_sheet_bytes),
        ]
        if task.drop_wav_bytes:
            parts.append({"type": "text", "text": "Native Track Drop Audio (6s WAV):"})
            parts.append(make_audio_part_from_bytes(task.drop_wav_bytes, fmt="wav"))
        if task.breakdown_wav_bytes:
            parts.append({"type": "text", "text": "Native Track Breakdown Audio (6s WAV):"})
            parts.append(make_audio_part_from_bytes(task.breakdown_wav_bytes, fmt="wav"))
        env._messages = [
            {"role": "system", "content": build_v3_system_prompt()},
            {"role": "user", "content": parts},
        ]
        try:
            obs = renderer.build_generation_prompt(env._messages, effort=effort)
        except TypeError:
            obs = renderer.build_generation_prompt(env._messages)
        stop = renderer.get_stop_sequences()
    else:
        obs, stop = await env.initial_observation()

    params = tinker.SamplingParams(max_tokens=max_tokens, temperature=temperature, stop=stop)

    step_res = None
    for _turn in range(max_turns):
        samp = await sampling_client.sample_async(prompt=obs, num_samples=1, sampling_params=params)
        tokens = list(samp.sequences[0].tokens)
        step_res = await env.step(tokens)
        if step_res.episode_done:
            break
        obs = step_res.next_observation
    return env, step_res


async def _run_policy_episode(
    task: V3EpisodeTask,
    sampling_client: Any,
    renderer: Any,
    backend: V3RuntimeBackend,
    *,
    effort: float,
    max_tokens: int,
    temperature: float,
    max_turns: int,
    native_audio: bool,
    save_dir: Path,
    sem: asyncio.Semaphore,
    best_of_k: int = 1,
) -> dict[str, Any]:
    async with sem:
        if best_of_k <= 1:
            env, step_res = await _rollout_one_policy_env(
                task,
                sampling_client,
                renderer,
                backend,
                effort=effort,
                max_tokens=max_tokens,
                temperature=temperature,
                max_turns=max_turns,
                native_audio=native_audio,
            )
            reward_val = float(step_res.reward if step_res else 0.0)
            m = dict(env.last_metrics)
            judge_res = env.last_judge
        else:
            # Strict zero-oracle Best-of-K: select ONLY using judge-free GPU + Sync + Clean CC0 Craft verifier
            jf_proxy = _JudgeFreeBackendProxy(backend)
            candidates = await asyncio.gather(
                *[
                    _rollout_one_policy_env(
                        task,
                        sampling_client,
                        renderer,
                        jf_proxy,
                        effort=effort,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        max_turns=max_turns,
                        native_audio=native_audio,
                    )
                    for _ in range(best_of_k)
                ]
            )

            def _verifiable_key(item: tuple[V3VisualDirectorEnv, Any]) -> tuple[int, float]:
                e_cand, _sr = item
                if not (e_cand.last_sandbox and e_cand.last_sandbox.ok):
                    return (0, 0.0)
                vc = float((e_cand.last_craft or {}).get("visual_craft_score", 0.0))
                return (1, float(compute_v3_judge_free_quality(e_cand.last_sandbox, visual_craft_score=vc)))

            env, step_res = max(candidates, key=_verifiable_key)
            judge_res = None
            m = dict(env.last_metrics)
            if (
                backend.use_judge
                and env.last_sandbox is not None
                and env.last_sandbox.ok
                and env.last_sandbox.telemetry is not None
                and env.last_sandbox.telemetry.micro_sync_score >= 0.10
                and env.last_media.get("arc_sheet_b64")
                and env.last_media.get("motion_strip_b64")
            ):
                try:
                    judge_res = await backend.judge_candidate(
                        task,
                        base64.b64decode(env.last_media["arc_sheet_b64"]),
                        base64.b64decode(env.last_media["motion_strip_b64"]),
                    )
                except Exception:
                    judge_res = None

            vc = float((env.last_craft or {}).get("visual_craft_score", 0.0))
            vj = float(judge_res.get("judge_score", 0.0)) if judge_res else 0.0
            bd = compute_v3_reward(
                env.last_sandbox,
                visual_craft_score=vc,
                video_judge_score=vj,
                diversity_mult=1.0,
                turn1_quality_no_judge=env._t1_quality if env._t1_passed else None,
                is_turn2=(max_turns >= 2),
            )
            reward_val = float(bd.total)
            m["v3/reward_raw"] = round(reward_val, 4)
            m["v3/judge_win"] = round(float(judge_res.get("win_score", 0.0)), 4) if judge_res else 0.0
            m["v3/judge_score"] = round(vj, 4)
            m["v3/judge_called"] = 1.0 if judge_res is not None else 0.0

        ep_key = f"{task.song_id}__{task.style_id}"
        ep_dir = save_dir / ep_key
        ep_dir.mkdir(parents=True, exist_ok=True)
        if env.last_program is not None:
            (ep_dir / "program.json").write_text(env.last_program.model_dump_json(indent=2))
        if env.last_media.get("arc_sheet_b64"):
            (ep_dir / "arc_sheet.png").write_bytes(base64.b64decode(env.last_media["arc_sheet_b64"]))
        if env.last_media.get("motion_strip_b64"):
            (ep_dir / "motion_strip.png").write_bytes(base64.b64decode(env.last_media["motion_strip_b64"]))
        if env.last_media.get("diagnostic_plot_b64"):
            (ep_dir / "diagnostic.png").write_bytes(base64.b64decode(env.last_media["diagnostic_plot_b64"]))

        return {
            "key": ep_key,
            "song_id": task.song_id,
            "song_title": task.profile.title,
            "genre": task.profile.genre,
            "style_id": task.style_id,
            "style_split": "holdout_zero_shot" if task.style_id in V3_HOLDOUT_STYLE_IDS else "seen_style",
            "ok": bool(env.last_sandbox and env.last_sandbox.ok),
            "error": env.last_sandbox.error if env.last_sandbox else "no_sandbox",
            "reward": round(reward_val, 4),
            "metrics": m,
            "craft": env.last_craft,
            "judge": judge_res,
            "arc_sheet_path": str(ep_dir / "arc_sheet.png") if (ep_dir / "arc_sheet.png").exists() else None,
            "motion_strip_path": str(ep_dir / "motion_strip.png") if (ep_dir / "motion_strip.png").exists() else None,
        }


async def _run_gold_episode(
    task: V3EpisodeTask,
    backend: V3RuntimeBackend,
    save_dir: Path,
    sem: asyncio.Semaphore,
) -> dict[str, Any]:
    async with sem:
        prog = build_v3_gold_baseline(task.profile, task.style_id)
        s_res, media = await backend.evaluate_sandbox(prog, task.profile)
        craft = (
            await backend.score_visual_craft(media.get("chapter_keyframes_b64") or [], task.style_id)
            if s_res.ok
            else {}
        )
        vc = float(craft.get("visual_craft_score", 0.0)) if craft else 0.0
        bd = compute_v3_reward(
            s_res,
            visual_craft_score=vc,
            video_judge_score=0.5,
            diversity_mult=1.0,
            is_turn2=False,
        )
        ep_key = f"{task.song_id}__{task.style_id}"
        ep_dir = save_dir / ep_key
        ep_dir.mkdir(parents=True, exist_ok=True)
        (ep_dir / "program.json").write_text(prog.model_dump_json(indent=2))
        if media.get("arc_sheet_b64"):
            (ep_dir / "arc_sheet.png").write_bytes(base64.b64decode(media["arc_sheet_b64"]))
        if media.get("motion_strip_b64"):
            (ep_dir / "motion_strip.png").write_bytes(base64.b64decode(media["motion_strip_b64"]))
        tel = s_res.telemetry
        return {
            "key": ep_key,
            "song_id": task.song_id,
            "song_title": task.profile.title,
            "genre": task.profile.genre,
            "style_id": task.style_id,
            "style_split": "holdout_zero_shot" if task.style_id in V3_HOLDOUT_STYLE_IDS else "seen_style",
            "ok": bool(s_res.ok),
            "error": s_res.error,
            "reward": round(float(bd.total), 4),
            "metrics": {
                "v3/pass_rate": 1.0 if s_res.ok else 0.0,
                "v3/reward_raw": round(float(bd.total), 4),
                "v3/visual_craft": round(vc, 4),
                "v3/style_spec": round(float(craft.get("r_style_spec", 0.0)), 4),
                "v3/text_style": round(float(craft.get("r_text_style", 0.0)), 4),
                "v3/chiaroscuro": round(float(craft.get("r_chiaroscuro", 0.0)), 4),
                "v3/palette_arc": round(float(craft.get("r_palette_arc", 0.0)), 4),
                "v3/micro_sync": round(float(tel.micro_sync_score), 4) if tel else 0.0,
                "v3/macro_arc": round(float(tel.macro_arc_score), 4) if tel else 0.0,
                "v3/continuity": round(float(tel.continuity_score), 4) if tel else 0.0,
                "v3/param_edit": round(float(tel.param_edit_score), 4) if tel else 0.0,
                "v3/sync_gate": round(float(bd.sync_gate), 4),
                "v3/craft_gate": round(float(bd.craft_gate), 4),
                "v3/judge_win": 0.5,
            },
            "craft": craft,
            "judge": None,
            "arc_sheet_path": str(ep_dir / "arc_sheet.png") if (ep_dir / "arc_sheet.png").exists() else None,
            "motion_strip_path": str(ep_dir / "motion_strip.png") if (ep_dir / "motion_strip.png").exists() else None,
        }


def summarize_results(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0}
        keys = [
            "v3/pass_rate",
            "v3/t1_pass_rate",
            "v3/t2_repair",
            "v3/reward_raw",
            "v3/visual_craft",
            "v3/style_spec",
            "v3/text_style",
            "v3/chiaroscuro",
            "v3/palette_arc",
            "v3/micro_sync",
            "v3/macro_arc",
            "v3/continuity",
            "v3/param_edit",
            "v3/sync_gate",
            "v3/craft_gate",
            "v3/judge_win",
            "v3/judge_score",
        ]
        summary: dict[str, Any] = {"n": len(subset)}
        for k in keys:
            vals = [float(ep["metrics"].get(k, 0.0)) for ep in subset]
            mean, lo, hi = _bootstrap_ci(vals)
            summary[k] = {"mean": mean, "ci95": [lo, hi]}
        # Also compute judge win rate conditional on compiled episodes AND overall (counting fails as 0.0 loss!)
        overall_wins = [float((ep.get("judge") or {}).get("win_score", 0.0)) if ep["ok"] else 0.0 for ep in subset]
        judged_wins = [float(ep["judge"]["win_score"]) for ep in subset if ep.get("judge") is not None]
        m_all, lo_all, hi_all = _bootstrap_ci(overall_wins)
        summary["blind_win_rate_overall"] = {"mean": m_all, "ci95": [lo_all, hi_all]}
        if judged_wins:
            m_j, lo_j, hi_j = _bootstrap_ci(judged_wins)
            summary["blind_win_rate_when_judged"] = {"mean": m_j, "ci95": [lo_j, hi_j], "n_judged": len(judged_wins)}
        return summary

    seen = [e for e in episodes if e["style_split"] == "seen_style"]
    zero_shot = [e for e in episodes if e["style_split"] == "holdout_zero_shot"]
    by_style = {s: _agg([e for e in episodes if e["style_id"] == s]) for s in V3_ALL_STYLE_IDS}
    genres = sorted({e["genre"] for e in episodes})
    by_genre = {g: _agg([e for e in episodes if e["genre"] == g]) for g in genres}
    return {
        "overall": _agg(episodes),
        "seen_styles_unseen_songs": _agg(seen),
        "zero_shot_holdout_styles_unseen_songs": _agg(zero_shot),
        "by_style": by_style,
        "by_genre": by_genre,
    }


async def run_head_to_head(run_a_dir: Path, run_b_dir: Path, out_path: Path) -> dict[str, Any]:
    """Run blind video-level + native-audio Inkling-Small head-to-head between ANY two saved eval runs!"""
    ra = json.loads((run_a_dir / "eval_report.json").read_text())
    rb = json.loads((run_b_dir / "eval_report.json").read_text())
    a_by_key = {e["key"]: e for e in ra["episodes"]}
    b_by_key = {e["key"]: e for e in rb["episodes"]}
    common = sorted(set(a_by_key) & set(b_by_key))

    corpus = json.loads(Path("data/v3_dataset/corpus_manifest.json").read_text())
    prof_map = {t["song_id"]: t["profile_path"] for t in corpus["tracks"]}
    judge = V3StoryJudge()
    sem = asyncio.Semaphore(10)

    async def _cmp(key: str) -> dict[str, Any]:
        ea, eb = a_by_key[key], b_by_key[key]
        if ea["ok"] and not eb["ok"]:
            return {"key": key, "style_id": ea["style_id"], "style_split": ea["style_split"], "win_score": 1.0, "reason": "B failed hard gate"}
        if eb["ok"] and not ea["ok"]:
            return {"key": key, "style_id": ea["style_id"], "style_split": ea["style_split"], "win_score": 0.0, "reason": "A failed hard gate"}
        if not ea["ok"] and not eb["ok"]:
            return {"key": key, "style_id": ea["style_id"], "style_split": ea["style_split"], "win_score": 0.5, "reason": "Both failed"}
        prof_json = json.loads(Path(prof_map[ea["song_id"]]).read_text())
        clips = prof_json.get("representative_clips") or {}
        drop_b = Path(clips["drop"]).read_bytes() if clips.get("drop") and Path(clips["drop"]).exists() else None
        brk_b = Path(clips["breakdown"]).read_bytes() if clips.get("breakdown") and Path(clips["breakdown"]).exists() else None
        async with sem:
            j = await judge.judge_pair_debiased(
                style_id=ea["style_id"],
                song_title=ea["song_title"],
                genre=ea["genre"],
                bpm=float(prof_json.get("bpm", 124.0)),
                cand_arc_bytes=Path(ea["arc_sheet_path"]).read_bytes(),
                cand_motion_bytes=Path(ea["motion_strip_path"]).read_bytes(),
                opp_arc_bytes=Path(eb["arc_sheet_path"]).read_bytes(),
                opp_motion_bytes=Path(eb["motion_strip_path"]).read_bytes(),
                drop_wav_bytes=drop_b,
                breakdown_wav_bytes=brk_b,
            )
        return {"key": key, "style_id": ea["style_id"], "style_split": ea["style_split"], **j}

    rows = await asyncio.gather(*[_cmp(k) for k in common])
    all_w = [r["win_score"] for r in rows]
    seen_w = [r["win_score"] for r in rows if r["style_split"] == "seen_style"]
    zs_w = [r["win_score"] for r in rows if r["style_split"] == "holdout_zero_shot"]
    rep = {
        "run_a": str(run_a_dir),
        "run_b": str(run_b_dir),
        "n": len(rows),
        "a_win_rate_overall": _bootstrap_ci(all_w),
        "a_win_rate_seen": _bootstrap_ci(seen_w),
        "a_win_rate_zero_shot": _bootstrap_ci(zs_w),
        "pairs": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2))
    print(
        f"H2H ({run_a_dir.name} vs {run_b_dir.name}, n={len(rows)}): "
        f"overall={rep['a_win_rate_overall']} | seen={rep['a_win_rate_seen']} | zero_shot={rep['a_win_rate_zero_shot']}"
    )
    return rep


async def main_async(args: argparse.Namespace) -> None:
    if args.h2h_a and args.h2h_b:
        await run_head_to_head(Path(args.h2h_a), Path(args.h2h_b), Path(args.out_dir) / "h2h_report.json")
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_holdout = load_v3_tasks(
        Path(args.corpus),
        Path(args.gold_opponents),
        split="holdout",
        style_ids=V3_ALL_STYLE_IDS,
    )
    tasks = select_balanced_holdout_episodes(
        all_holdout,
        seen_per_style=args.seen_per_style,
        holdout_per_style=args.holdout_per_style,
        seed=args.seed,
    )
    print(
        f"Evaluating label={args.label} mode={args.mode} on {len(tasks)} disjoint-artist holdout episodes "
        f"({sum(1 for t in tasks if t.style_id in V3_TRAIN_STYLE_IDS)} seen-style + "
        f"{sum(1 for t in tasks if t.style_id in V3_HOLDOUT_STYLE_IDS)} zero-shot-style)..."
    )

    backend = V3RuntimeBackend(
        Path(args.anchors_eval),
        use_modal=not args.local,
        use_judge=not args.no_judge,
        sandbox_concurrency=18,
        scorer_concurrency=14,
        judge_concurrency=10,
    )
    sem = asyncio.Semaphore(args.concurrency)

    if args.mode == "gold":
        episodes = await asyncio.gather(*[_run_gold_episode(t, backend, out_dir, sem) for t in tasks])
    else:
        import tinker
        from tinker_cookbook import model_info
        from tinker_cookbook.renderers import get_renderer
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        sc = tinker.ServiceClient()
        if args.checkpoint:
            sampling_client = sc.create_sampling_client(model_path=args.checkpoint)
        else:
            sampling_client = sc.create_sampling_client(base_model=args.model)
        renderer = get_renderer(
            model_info.get_recommended_renderer_name(args.model),
            get_tokenizer(args.model),
        )
        episodes = await asyncio.gather(
            *[
                _run_policy_episode(
                    t,
                    sampling_client,
                    renderer,
                    backend,
                    effort=args.effort,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    max_turns=args.max_turns,
                    native_audio=args.native_audio,
                    save_dir=out_dir,
                    sem=sem,
                    best_of_k=args.best_of_k,
                )
                for t in tasks
            ]
        )

    summary = summarize_results(list(episodes))
    report = {
        "label": args.label,
        "mode": args.mode,
        "model": args.model,
        "checkpoint": args.checkpoint,
        "effort": args.effort,
        "max_turns": args.max_turns,
        "best_of_k": args.best_of_k,
        "native_audio": args.native_audio,
        "n_episodes": len(episodes),
        "summary": summary,
        "episodes": list(episodes),
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2))

    ov = summary["overall"]
    se = summary["seen_styles_unseen_songs"]
    zs = summary["zero_shot_holdout_styles_unseen_songs"]
    print(f"\n=== PHASENRAUM v3 HOLDOUT REPORT: {args.label} (n={len(episodes)}) ===")
    for tag, d in (("OVERALL ", ov), ("SEEN    ", se), ("0-SHOT  ", zs)):
        print(
            f"  {tag} | pass={d['v3/pass_rate']['mean']*100:5.1f}% | "
            f"reward={d['v3/reward_raw']['mean']:.3f} {d['v3/reward_raw']['ci95']} | "
            f"sync={d['v3/micro_sync']['mean']:.3f} | craft={d['v3/visual_craft']['mean']:.3f} | "
            f"style_spec={d['v3/style_spec']['mean']:.3f} | "
            f"blind_win_vs_gold={d['blind_win_rate_overall']['mean']*100:5.1f}% {d['blind_win_rate_overall']['ci95']}"
        )


def main() -> None:
    load_project_env()
    ap = argparse.ArgumentParser(description="Evaluate PHASENRAUM v3 policies & baselines on multi-genre holdout.")
    ap.add_argument("--label", default="eval_run")
    ap.add_argument("--mode", choices=["policy", "gold"], default="policy")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--effort", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=10240)
    ap.add_argument("--max-turns", type=int, default=2)
    ap.add_argument("--best-of-k", type=int, default=1, help="Zero-oracle verifier-guided Best-of-K rollouts")
    ap.add_argument("--native-audio", action="store_true", help="Attach native WAV clips for Inkling-Small baseline")
    ap.add_argument("--seen-per-style", type=int, default=6)
    ap.add_argument("--holdout-per-style", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--corpus", default="data/v3_dataset/corpus_manifest.json")
    ap.add_argument("--anchors-eval", default="data/v3_dataset/anchors_eval.json")
    ap.add_argument("--gold-opponents", default="data/v3_dataset/gold_opponents/index.json")
    ap.add_argument("--out-dir", default="reports/v3_eval/run")
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--h2h-a", default=None, help="Run blind video+audio head-to-head: run A dir")
    ap.add_argument("--h2h-b", default=None, help="Run blind video+audio head-to-head: run B dir")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
