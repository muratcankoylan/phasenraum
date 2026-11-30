"""Composite multi-objective reward stack for PHASENRAUM v2 full-song macro-fluid RL."""

from __future__ import annotations

import math

from phasenraum.v2.schema import V2RewardBreakdown, V2SandboxResult


def _finite_01(x: float, default: float = 0.0) -> float:
    try:
        fx = float(x)
    except Exception:
        return default
    if not math.isfinite(fx):
        return default
    return max(0.0, min(1.0, fx))


def compute_v2_reward(
    res: V2SandboxResult,
    *,
    macro_aesthetic_score: float = 0.0,
    story_judge_score: float = 0.0,
    diversity_mult: float = 1.0,
    turn1_quality_no_judge: float | None = None,
    is_turn2: bool = False,
) -> V2RewardBreakdown:
    """Compute final RL reward for a PHASENRAUM v2 SongVisualProgram rollout.

    Anti-sandbagging invariant: `r_refine` records matched judge-free Turn-1 -> Turn-2
    improvement as a diagnostic metric, while `total` blends 10% Turn-1 judge-free quality
    with 90% Turn-2 core so total reward is strictly non-decreasing in both Turn 1 and Turn 2.
    """
    if not res.ok or res.telemetry is None:
        return V2RewardBreakdown(gate=0.0, total=0.0)

    tel = res.telemetry
    r_aes = _finite_01(macro_aesthetic_score)
    r_micro = _finite_01(tel.micro_sync_score)
    r_macro = _finite_01(tel.macro_arc_score)
    r_cont = _finite_01(tel.continuity_score)
    r_judge = _finite_01(story_judge_score)
    r_param = _finite_01(tel.param_edit_score)
    div = max(0.25, min(1.0, _finite_01(diversity_mult, default=1.0)))

    # Core song-visual fidelity score (0..1)
    core_no_judge = (
        0.34 * r_aes
        + 0.28 * r_micro
        + 0.22 * r_macro
        + 0.12 * r_cont
        + 0.04 * r_param
    )

    core = (
        0.24 * r_aes
        + 0.22 * r_micro
        + 0.18 * r_macro
        + 0.08 * r_cont
        + 0.24 * r_judge
        + 0.04 * r_param
    )

    r_refine = 0.0
    if is_turn2:
        t1_q = _finite_01(turn1_quality_no_judge) if turn1_quality_no_judge is not None else 0.0
        delta = max(0.0, core_no_judge - t1_q)
        r_refine = min(0.08, delta * 0.25)
        # Strict monotonicity in both Turn-1 quality and Turn-2 core prevents sandbagging,
        # including deliberate Turn-1 parse/malformed failures where turn1_quality_no_judge is None.
        blended = 0.10 * t1_q + 0.90 * core
    else:
        blended = core

    # Compact GLSL bonus (penalize bloated >140-line shaders gently)
    glsl_lines = res.ast_gate.glsl_lines if res.ast_gate else 60
    compact_mult = 1.0 if glsl_lines <= 135 else max(0.85, 1.0 - (glsl_lines - 135) * 0.003)

    total = max(0.0, min(1.0, blended * div * compact_mult))
    return V2RewardBreakdown(
        gate=1.0,
        r_macro_aesthetic=round(r_aes, 4),
        r_micro_sync=round(r_micro, 4),
        r_macro_arc=round(r_macro, 4),
        r_continuity=round(r_cont, 4),
        r_story_judge=round(r_judge, 4),
        r_param_edit=round(r_param, 4),
        r_refine=round(r_refine, 4),
        diversity_mult=round(div, 4),
        total=round(total, 4),
    )


def compute_v2_judge_free_quality(
    res: V2SandboxResult,
    macro_aesthetic_score: float = 0.0,
) -> float:
    if not res.ok or res.telemetry is None:
        return 0.0
    tel = res.telemetry
    return (
        0.34 * _finite_01(macro_aesthetic_score)
        + 0.28 * _finite_01(tel.micro_sync_score)
        + 0.22 * _finite_01(tel.macro_arc_score)
        + 0.12 * _finite_01(tel.continuity_score)
        + 0.04 * _finite_01(tel.param_edit_score)
    )
