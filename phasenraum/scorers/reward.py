"""Composite reward calculation and group-level AST anti-collapse diversity."""

from __future__ import annotations

from collections import deque

import numpy as np

from phasenraum.schema import ArtifactMode, RewardBreakdown, SandboxResult
from phasenraum.scorers.ast_gate import shingle_jaccard


def compute_contrastive_style_reward(
    target_cos: float,
    max_neg_cos: float,
    dual_pair_cos: tuple[float, float] | None = None,
) -> float:
    """Contrastive margin reward preventing mode collapse to a style-ignoring shader."""
    margin = target_cos - max_neg_cos
    base = float(np.clip((margin + 0.05) / 0.25, 0.0, 1.0))
    if dual_pair_cos is not None:
        # Both blended reference styles must be genuinely represented
        min_pair = min(dual_pair_cos[0], dual_pair_cos[1])
        pair_gate = float(np.clip((min_pair - 0.35) / 0.25, 0.0, 1.0))
        return round(0.65 * base + 0.35 * pair_gate, 4)
    return round(base, 4)


def compute_trajectory_reward(
    mode: ArtifactMode,
    sandbox_res: SandboxResult,
    style_contrast: float = 0.0,
    hpsv3_norm: float = 0.0,
    vlm_pairwise_win_rate: float = 0.0,
    clap_audio_score: float = 0.0,
    audio_judge_win_rate: float | None = None,
    perturbed_style_retention: float = 1.0,
    turn1_core_score: float | None = None,
    malformed_parse: bool = False,
) -> RewardBreakdown:
    """Combine deterministic gates, neural style/audio scores, and eyes-open refinement gain."""
    if malformed_parse:
        return RewardBreakdown(gate=0.0, total_reward=-0.1, core_score=0.0)

    if not sandbox_res.ok or sandbox_res.visual_sync is None or sandbox_res.ast_gate is None:
        return RewardBreakdown(gate=0.0, total_reward=0.0, core_score=0.0)

    r_style = float(np.clip(style_contrast, 0.0, 1.0))
    r_taste = float(np.clip(0.30 * hpsv3_norm + 0.70 * vlm_pairwise_win_rate, 0.0, 1.0))
    r_sync = float(np.clip(sandbox_res.visual_sync.av_sync_score, 0.0, 1.0))

    # Compactness + parametric responsiveness + style retention under perturbation
    lines = sandbox_res.ast_gate.total_lines
    compact_mult = 1.0 if lines <= 190 else float(np.clip(1.0 - (lines - 190) / 100.0, 0.5, 1.0))
    r_param = float(
        np.clip(
            sandbox_res.visual_sync.param_edit_score
            * np.clip(perturbed_style_retention, 0.0, 1.0)
            * compact_mult,
            0.0,
            1.0,
        )
    )

    if mode == "audio_to_visual":
        r_audio = 0.0
        core = 0.40 * r_style + 0.30 * r_taste + 0.30 * r_sync
    else:
        dsp_health = sandbox_res.dsp.dsp_health_score if sandbox_res.dsp else 0.0
        if audio_judge_win_rate is not None:
            perceptual_audio = 0.35 * clap_audio_score + 0.65 * audio_judge_win_rate
        else:
            perceptual_audio = clap_audio_score
        r_audio = float(np.clip(0.50 * dsp_health + 0.50 * perceptual_audio, 0.0, 1.0))
        core = 0.30 * r_style + 0.20 * r_taste + 0.30 * r_audio + 0.20 * r_sync

    if turn1_core_score is not None:
        r_refine = float(np.clip((core - turn1_core_score) / 0.25, 0.0, 1.0))
    else:
        r_refine = 0.0

    if mode == "audio_to_visual":
        total = (
            0.35 * r_style
            + 0.25 * r_taste
            + 0.25 * r_sync
            + 0.10 * r_param
            + 0.05 * r_refine
        )
    else:
        total = (
            0.25 * r_style
            + 0.15 * r_taste
            + 0.25 * r_audio
            + 0.20 * r_sync
            + 0.10 * r_param
            + 0.05 * r_refine
        )

    return RewardBreakdown(
        gate=1.0,
        r_style_contrast=round(r_style, 4),
        r_visual_taste=round(r_taste, 4),
        r_audio_math=round(r_audio, 4),
        r_av_sync=round(r_sync, 4),
        r_param_edit=round(r_param, 4),
        r_refine=round(r_refine, 4),
        total_reward=round(float(np.clip(total, 0.0, 1.0)), 4),
        core_score=round(float(np.clip(core, 0.0, 1.0)), 4),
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
            # Compare against sibling rollouts in the same GRPO group
            for j in range(n):
                if i == j or not valid_sets[j]:
                    continue
                max_sim = max(max_sim, shingle_jaccard(si, valid_sets[j]))
            # Compare against rolling archive of recent winning solutions
            for arch in self.archive:
                max_sim = max(max_sim, shingle_jaccard(si, arch))

            excess = max(0.0, max_sim - self.jaccard_threshold)
            norm_excess = excess / max(1e-6, 1.0 - self.jaccard_threshold)
            penalties[i] = round(-self.max_penalty * norm_excess, 4)

        # Record the best valid rollout from this group into the rolling archive
        best_idx = -1
        best_r = -1e9
        for i, (si, r) in enumerate(zip(valid_sets, group_rewards)):
            if si and r > best_r:
                best_r = r
                best_idx = i
        if best_idx >= 0 and valid_sets[best_idx]:
            self.archive.append(valid_sets[best_idx])

        return penalties
