"""Composite reward calculation and group-level AST anti-collapse diversity."""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from phasenraum.schema import ArtifactMode, RewardBreakdown, SandboxResult
from phasenraum.scorers.ast_gate import shingle_jaccard


def _safe_unit(val: float | None, default: float = 0.0) -> float:
    if val is None or not math.isfinite(float(val)):
        return default
    return float(min(1.0, max(0.0, float(val))))


def compute_contrastive_style_reward(
    target_cos: float,
    max_neg_cos: float,
    dual_pair_cos: tuple[float, float] | None = None,
) -> float:
    """Contrastive margin reward preventing mode collapse to a style-ignoring shader."""
    if not (math.isfinite(target_cos) and math.isfinite(max_neg_cos)):
        return 0.0
    margin = float(target_cos) - float(max_neg_cos)
    base = float(np.clip((margin + 0.05) / 0.25, 0.0, 1.0))
    if dual_pair_cos is not None:
        c0, c1 = dual_pair_cos
        if not (math.isfinite(c0) and math.isfinite(c1)):
            return 0.0
        min_pair = min(float(c0), float(c1))
        pair_gate = float(np.clip((min_pair - 0.35) / 0.25, 0.0, 1.0))
        return round(0.65 * base + 0.35 * pair_gate, 4)
    return round(base, 4)


def compute_trajectory_reward(
    mode: ArtifactMode,
    sandbox_res: SandboxResult,
    style_contrast: float = 0.0,
    hpsv3_norm: float = 0.0,
    vlm_pairwise_win_rate: float | None = None,
    clap_audio_score: float = 0.0,
    audio_judge_win_rate: float | None = None,
    perturbed_style_retention: float = 1.0,
    turn1_core_score: float | None = None,
    turn2_refine_core: float | None = None,
    malformed_parse: bool = False,
) -> RewardBreakdown:
    """Combine deterministic gates, neural style/audio scores, and Turn 1 -> Turn 2 progression.

    Monotonicity guarantee: total_reward is strictly non-decreasing in both Turn 1 and Turn 2
    quality, preventing Turn 1 sandbagging hacks while rewarding genuine Turn 2 refinement.
    """
    if malformed_parse:
        return RewardBreakdown(gate=0.0, total_reward=-0.1, core_score=0.0)

    if not sandbox_res.ok or sandbox_res.visual_sync is None or sandbox_res.ast_gate is None:
        return RewardBreakdown(gate=0.0, total_reward=0.0, core_score=0.0)

    r_style = _safe_unit(style_contrast)
    if vlm_pairwise_win_rate is not None:
        r_taste = _safe_unit(0.30 * _safe_unit(hpsv3_norm) + 0.70 * _safe_unit(vlm_pairwise_win_rate))
    else:
        r_taste = _safe_unit(hpsv3_norm)
    r_sync = _safe_unit(sandbox_res.visual_sync.av_sync_score)

    # Compactness + parametric responsiveness + style retention under perturbation
    lines = sandbox_res.ast_gate.total_lines
    compact_mult = 1.0 if lines <= 190 else _safe_unit(1.0 - (lines - 190) / 100.0, 0.5)
    compact_mult = max(0.5, compact_mult)
    r_param = _safe_unit(
        _safe_unit(sandbox_res.visual_sync.param_edit_score)
        * _safe_unit(perturbed_style_retention, 1.0)
        * compact_mult
    )

    if mode == "audio_to_visual":
        r_audio = 0.0
        core = _safe_unit(0.40 * r_style + 0.30 * r_taste + 0.30 * r_sync)
        t2_total = _safe_unit(0.37 * r_style + 0.27 * r_taste + 0.26 * r_sync + 0.10 * r_param)
    else:
        dsp_health = _safe_unit(sandbox_res.dsp.dsp_health_score if sandbox_res.dsp else 0.0)
        clap_u = _safe_unit(clap_audio_score)
        if audio_judge_win_rate is not None:
            perceptual_audio = _safe_unit(0.35 * clap_u + 0.65 * _safe_unit(audio_judge_win_rate))
        else:
            perceptual_audio = clap_u
        r_audio = _safe_unit(0.50 * dsp_health + 0.50 * perceptual_audio)
        core = _safe_unit(0.30 * r_style + 0.20 * r_taste + 0.30 * r_audio + 0.20 * r_sync)
        t2_total = _safe_unit(
            0.26 * r_style + 0.16 * r_taste + 0.26 * r_audio + 0.22 * r_sync + 0.10 * r_param
        )

    # Anti-sandbagging multi-turn aggregation:
    # r_refine logs genuine Turn 2 gain on matched judge-free cores as a diagnostic metric,
    # while total_reward blends 10% Turn 1 core + 90% Turn 2 total so tanking Turn 1 lowers total_reward.
    if turn1_core_score is not None:
        t1_u = _safe_unit(turn1_core_score)
        t2_ref = _safe_unit(turn2_refine_core) if turn2_refine_core is not None else core
        r_refine = _safe_unit((t2_ref - t1_u) / 0.25)
        total = _safe_unit(0.10 * t1_u + 0.90 * t2_total)
    else:
        r_refine = 0.0
        total = t2_total

    return RewardBreakdown(
        gate=1.0,
        r_style_contrast=round(r_style, 4),
        r_visual_taste=round(r_taste, 4),
        r_audio_math=round(r_audio, 4),
        r_av_sync=round(r_sync, 4),
        r_param_edit=round(r_param, 4),
        r_refine=round(r_refine, 4),
        total_reward=round(total, 4),
        core_score=round(core, 4),
    )


class RollingArchiveDiversityPenalizer:
    """Computes group-level anti-collapse penalties in EnvGroupBuilder.compute_group_rewards()."""

    def __init__(self, max_archive: int = 200, jaccard_threshold: float = 0.72, max_penalty: float = 0.15) -> None:
        self.archive: deque[set[str]] = deque(maxlen=max_archive)
        self.jaccard_threshold = jaccard_threshold
        self.max_penalty = max_penalty

    def score_group(self, group_shingles: list[list[str] | None], group_rewards: list[float]) -> list[float]:
        n = len(group_shingles)
        penalties = [0.0] * n
        valid_sets: list[set[str] | None] = [set(s) if s else None for s in group_shingles]

        for i in range(n):
            si = valid_sets[i]
            if not si:
                continue
            max_sim = 0.0
            for j in range(n):
                if i == j or not valid_sets[j]:
                    continue
                max_sim = max(max_sim, shingle_jaccard(si, valid_sets[j]))
            for arch in self.archive:
                max_sim = max(max_sim, shingle_jaccard(si, arch))

            excess = max(0.0, max_sim - self.jaccard_threshold)
            norm_excess = excess / max(1e-6, 1.0 - self.jaccard_threshold)
            penalties[i] = round(-self.max_penalty * norm_excess, 4)

        best_idx = -1
        best_r = -1e9
        for i, (si, r) in enumerate(zip(valid_sets, group_rewards)):
            if si and math.isfinite(r) and r > best_r:
                best_r = r
                best_idx = i
        if best_idx >= 0 and valid_sets[best_idx]:
            self.archive.append(valid_sets[best_idx])

        return penalties
