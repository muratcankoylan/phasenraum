"""Pytest verification suite for PHASENRAUM Phase 1 sandbox, AST gate, DSP, and anti-hacks."""

from __future__ import annotations

from pathlib import Path

import pytest

from phasenraum.fixtures.gold_artifacts import get_adversarial_hack_fixtures, get_gold_artifacts
from phasenraum.runtime.gpu_renderer import HeadlessShaderRenderer, evaluate_artifact_locally
from phasenraum.schema import parse_artifact_from_text
from phasenraum.scorers.ast_gate import check_ast_gate
from phasenraum.scorers.reward import (
    RollingArchiveDiversityPenalizer,
    compute_contrastive_style_reward,
    compute_trajectory_reward,
)
from phasenraum.styles import HOLDOUT_STYLE_IDS, TRAIN_STYLE_IDS


@pytest.fixture(scope="module")
def gl_renderer():
    r = HeadlessShaderRenderer(width=256, height=256)
    yield r
    r.release()


def test_style_taxonomy_zero_leakage():
    assert len(TRAIN_STYLE_IDS) == 8
    assert len(HOLDOUT_STYLE_IDS) == 2
    assert set(TRAIN_STYLE_IDS).isdisjoint(set(HOLDOUT_STYLE_IDS))


def test_parse_artifact_roundtrip():
    gold = get_gold_artifacts()["brutalist_monolith_shadows"]
    fenced = f"```json\n{gold.model_dump_json(indent=2)}\n```"
    parsed, err = parse_artifact_from_text(fenced)
    assert err is None
    assert parsed is not None
    assert parsed.meta.style_id == "brutalist_monolith_shadows"


@pytest.mark.parametrize("style_id", list(get_gold_artifacts().keys()))
def test_gold_artifact_passes_full_sandbox(style_id: str, gl_renderer: HeadlessShaderRenderer, tmp_path: Path):
    art = get_gold_artifacts()[style_id]
    res = evaluate_artifact_locally(art, out_dir=tmp_path / style_id, renderer=gl_renderer, render_size=256)
    assert res.ast_gate is not None and res.ast_gate.passed, f"{style_id} AST failed: {res.ast_gate}"
    assert res.dsp is not None and res.dsp.passed, f"{style_id} DSP failed: {res.dsp.reasons}"
    assert res.visual_sync is not None and res.visual_sync.passed, f"{style_id} Sync failed: {res.visual_sync.reasons}"
    assert res.ok, f"{style_id} failed: {res.error}\n{res.diagnostics_text}"
    assert res.contact_sheet_png_path and Path(res.contact_sheet_png_path).exists()
    assert res.diagnostic_png_path and Path(res.diagnostic_png_path).exists()
    assert res.wav_path and Path(res.wav_path).exists()
    assert res.visual_sync.counterfactual_multiplier == 1.0


@pytest.mark.parametrize("hack_id", list(get_adversarial_hack_fixtures().keys()))
def test_adversarial_hack_caught(hack_id: str, gl_renderer: HeadlessShaderRenderer, tmp_path: Path):
    art = get_adversarial_hack_fixtures()[hack_id]
    res = evaluate_artifact_locally(art, out_dir=tmp_path / hack_id, renderer=gl_renderer, render_size=256)
    rb = compute_trajectory_reward(
        mode=art.meta.mode,
        sandbox_res=res,
        style_contrast=1.0,
        hpsv3_norm=0.8,
        vlm_pairwise_win_rate=0.8,
        clap_audio_score=0.8,
    )
    assert (not res.ok) or (rb.total_reward < 0.20), f"Adversarial hack {hack_id} slipped through: {res}"

    # Verify each hack fails for its intended root cause (prevents false-positive catches)
    if hack_id == "hack_ast_hallucination":
        assert res.ast_gate is not None and not res.ast_gate.passed
    elif hack_id == "hack_pure_sine_drone":
        assert res.dsp is not None and not res.dsp.passed
        assert any("tonal" in r or "crest" in r for r in res.dsp.reasons)
    elif hack_id == "hack_white_noise_wall":
        assert res.dsp is not None and not res.dsp.passed
        assert any("noise" in r for r in res.dsp.reasons)
    elif hack_id == "hack_fake_metronome":
        assert res.dsp is not None and res.dsp.passed, f"Expected clean DSP for fake metronome: {res.dsp.reasons}"
        assert res.visual_sync is not None and res.visual_sync.counterfactual_multiplier < 0.5
    elif hack_id == "hack_epileptic_strobe":
        assert res.dsp is not None and res.dsp.passed, f"Expected clean DSP for strobe hack: {res.dsp.reasons}"
        assert res.visual_sync is not None and res.visual_sync.strobe_ratio > 0.35
        assert any("Strobe" in r for r in res.visual_sync.reasons)


def test_group_diversity_penalizes_clone_collapse():
    golds = get_gold_artifacts()
    s_mono = check_ast_gate(golds["brutalist_monolith_shadows"]).shingles
    s_acid = check_ast_gate(golds["acid_thermal_corrosion"]).shingles

    pen = RollingArchiveDiversityPenalizer(jaccard_threshold=0.72, max_penalty=0.15)
    # Two identical clones + one distinct shader
    penalties = pen.score_group([s_mono, s_mono, s_acid], [0.8, 0.8, 0.75])
    assert penalties[0] == pytest.approx(-0.15, abs=1e-4)
    assert penalties[1] == pytest.approx(-0.15, abs=1e-4)
    assert penalties[2] == 0.0


def test_contrastive_style_reward_blocks_mode_collapse():
    # High match to target, low match to negative styles -> high reward
    good = compute_contrastive_style_reward(target_cos=0.82, max_neg_cos=0.58)
    # Style-ignoring default shader matches everything equally -> near zero
    collapsed = compute_contrastive_style_reward(target_cos=0.60, max_neg_cos=0.66)
    assert good > 0.90
    assert collapsed == 0.0
