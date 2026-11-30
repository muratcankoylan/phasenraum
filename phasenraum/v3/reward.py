"""Multiplicative-coupled, strictly monotonic multi-objective RL reward for PHASENRAUM v3."""

from __future__ import annotations

import math

from phasenraum.v3.schema import V3RewardBreakdown, V3SandboxResult


def _finite_01(x: float, default: float = 0.0) -> float:
    try:
        fx = float(x)
    except Exception:
        return default
    if not math.isfinite(fx):
        return default
    return max(0.0, min(1.0, fx))


def compute_v3_judge_free_quality(
    res: V3SandboxResult,
    visual_craft_score: float = 0.0,
) -> float:
    """Matched Turn-1 / Turn-2 judge-free quality with multiplicative sync-craft soft floors."""
    if not res.ok or res.telemetry is None:
        return 0.0
    tel = res.telemetry
    r_craft = _finite_01(visual_craft_score)
    r_micro = _finite_01(tel.micro_sync_score)
    r_macro = _finite_01(tel.macro_arc_score)
    r_cont = _finite_01(tel.continuity_score)
    r_param = _finite_01(tel.param_edit_score)

    sync_gate = 0.40 + 0.60 * min(1.0, r_micro / 0.45)
    craft_gate = 0.40 + 0.60 * min(1.0, r_craft / 0.45)
    return (
        0.34 * (r_craft * sync_gate)
        + 0.30 * (r_micro * craft_gate)
        + 0.20 * r_macro
        + 0.11 * r_cont
        + 0.05 * r_param
    )


def compute_v3_reward(
    res: V3SandboxResult,
    *,
    visual_craft_score: float = 0.0,
    video_judge_score: float = 0.0,
    diversity_mult: float = 1.0,
    turn1_quality_no_judge: float | None = None,
    is_turn2: bool = False,
    reward_stage: str = "stage1",
) -> V3RewardBreakdown:
    """Compute final RL reward for a PHASENRAUM v3 2-pass visual program rollout.

    Two critical mathematical guarantees:
    1. Multiplicative Pareto anti-collapse: `sync_gate` dampens visual-craft credit when
       `r_micro_sync` is below floor, and `craft_gate` dampens sync credit when `r_visual_craft`
       is below floor. The policy cannot sacrifice beat-sync for static prettiness or flash noise.
    2. Strict anti-sandbagging monotonicity: for all `is_turn2=True` rollouts (including Turn-1
       parse/malformed failures where `turn1_quality_no_judge is None`), total reward blends
       `0.12 * t1_q + 0.88 * core`, making reward strictly non-decreasing in BOTH Turn 1 and Turn 2.

    `reward_stage`:
      - `"stage1"` (default & standardized benchmark scale): balanced dense verifiable + 0.24 judge.
      - `"stage2"` (Round-2 refinement curriculum): judge-dominant (0.46 judge * sync-coupled gate)
        with tighter sync/craft floors (0.48) to push past hand-coded baselines without Pareto collapse.
    """
    if not res.ok or res.telemetry is None:
        return V3RewardBreakdown(gate=0.0, total=0.0)

    tel = res.telemetry
    r_craft = _finite_01(visual_craft_score)
    r_micro = _finite_01(tel.micro_sync_score)
    r_macro = _finite_01(tel.macro_arc_score)
    r_cont = _finite_01(tel.continuity_score)
    r_judge = _finite_01(video_judge_score)
    r_param = _finite_01(tel.param_edit_score)
    div = max(0.25, min(1.0, _finite_01(diversity_mult, default=1.0)))

    core_no_judge = compute_v3_judge_free_quality(res, visual_craft_score=r_craft)
    if reward_stage == "stage2":
        sync_gate = 0.35 + 0.65 * min(1.0, r_micro / 0.48)
        craft_gate = 0.35 + 0.65 * min(1.0, r_craft / 0.48)
        judge_gate = 0.45 + 0.55 * sync_gate
        core = (
            0.46 * (r_judge * judge_gate)
            + 0.22 * (r_craft * sync_gate)
            + 0.20 * (r_micro * craft_gate)
            + 0.06 * r_macro
            + 0.04 * r_cont
            + 0.02 * r_param
        )
    else:
        sync_gate = 0.40 + 0.60 * min(1.0, r_micro / 0.45)
        craft_gate = 0.40 + 0.60 * min(1.0, r_craft / 0.45)
        core = (
            0.25 * (r_craft * sync_gate)
            + 0.23 * (r_micro * craft_gate)
            + 0.16 * r_macro
            + 0.08 * r_cont
            + 0.24 * r_judge
            + 0.04 * r_param
        )

    r_refine = 0.0
    if is_turn2:
        t1_q = _finite_01(turn1_quality_no_judge) if turn1_quality_no_judge is not None else 0.0
        r_refine = min(0.08, max(0.0, core_no_judge - t1_q) * 0.25)
        blended = 0.12 * t1_q + 0.88 * core
    else:
        blended = core

    total_lines = res.ast_gate.total_glsl_lines if res.ast_gate else 120
    compact_mult = 1.0 if total_lines <= 210 else max(0.86, 1.0 - (total_lines - 210) * 0.0025)

    total = max(0.0, min(1.0, blended * div * compact_mult))
    return V3RewardBreakdown(
        gate=1.0,
        r_visual_craft=round(r_craft, 4),
        r_micro_sync=round(r_micro, 4),
        r_macro_arc=round(r_macro, 4),
        r_continuity=round(r_cont, 4),
        r_video_judge=round(r_judge, 4),
        r_param_edit=round(r_param, 4),
        sync_gate=round(sync_gate, 4),
        craft_gate=round(craft_gate, 4),
        r_refine=round(r_refine, 4),
        diversity_mult=round(div, 4),
        total=round(total, 4),
    )
