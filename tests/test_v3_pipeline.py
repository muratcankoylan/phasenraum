"""Automated CPU + GPU verification suite for PHASENRAUM v3 2-pass multi-style engine."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from phasenraum.v3.ast_gate import check_v3_ast_gate
from phasenraum.v3.audio_analyzer import analyze_v3_song, format_v3_profile_for_prompt
from phasenraum.v3.gold_baselines import build_v3_adversarial_hacks, build_v3_gold_baseline
from phasenraum.v3.renderer import V3MultiPassRenderer, evaluate_v3_program_locally, render_v3_full_song_mp4
from phasenraum.v3.reward import compute_v3_judge_free_quality, compute_v3_reward
from phasenraum.v3.schema import (
    V3SandboxResult,
    V3VisualProgram,
    V3VisualTelemetry,
    parse_v3_program_from_text,
)
from phasenraum.v3.styles import V3_HOLDOUT_STYLE_IDS, V3_STYLES, V3_TRAIN_STYLE_IDS


def _make_synthetic_track(path: Path, duration_sec: float = 40.0, sr: int = 22050) -> Path:
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float32) / sr
    bpm = 130.0
    beat_sec = 60.0 / bpm
    beat_pos = (t % beat_sec) / beat_sec

    # Multi-chapter arc: intro -> build -> drop -> breakdown -> climax -> outro
    sec_e = np.ones_like(t) * 0.2
    frac = t / max(1.0, duration_sec)
    sec_e[frac < 0.16] = 0.16 + 0.08 * (frac[frac < 0.16] / 0.16)
    sec_e[(frac >= 0.16) & (frac < 0.34)] = 0.35 + 0.45 * ((frac[(frac >= 0.16) & (frac < 0.34)] - 0.16) / 0.18)
    sec_e[(frac >= 0.34) & (frac < 0.56)] = 1.0
    sec_e[(frac >= 0.56) & (frac < 0.72)] = 0.22
    sec_e[(frac >= 0.72) & (frac < 0.88)] = 0.96
    sec_e[frac >= 0.88] = 0.18 * (1.0 - (frac[frac >= 0.88] - 0.88) / 0.14)

    kick_gate = ((frac >= 0.20) & (frac < 0.56)) | ((frac >= 0.72) & (frac < 0.88))
    kick_env = np.exp(-beat_pos * 14.0) * kick_gate.astype(np.float32)
    kick_freq = 48.0 + 110.0 * np.exp(-beat_pos * 28.0)
    kick_phase = 2.0 * math.pi * np.cumsum(kick_freq) / sr
    kick = 0.72 * kick_env * np.sin(kick_phase)

    rng = np.random.default_rng(7)
    hat = 0.22 * np.exp(-(((beat_pos + 0.5) % 1.0) * 24.0)) * sec_e * rng.standard_normal(n).astype(np.float32)
    pad = 0.26 * (0.4 + 0.6 * sec_e) * (
        np.sin(2.0 * math.pi * 110.0 * t) + 0.5 * np.sin(2.0 * math.pi * 165.0 * t + 0.6 * np.sin(0.5 * t))
    )
    y = np.clip((kick + hat + pad) * (0.35 + 0.65 * sec_e), -0.95, 0.95).astype(np.float32)
    sf.write(str(path), y, sr)
    return path


def test_v3_styles_split_and_audio_analyzer_cpu(tmp_path: Path) -> None:
    assert len(V3_TRAIN_STYLE_IDS) == 4
    assert len(V3_HOLDOUT_STYLE_IDS) == 2
    assert set(V3_TRAIN_STYLE_IDS).isdisjoint(set(V3_HOLDOUT_STYLE_IDS))

    wav = _make_synthetic_track(tmp_path / "track.wav", duration_sec=36.0)
    prof = analyze_v3_song(
        wav,
        out_dir=tmp_path / "an",
        song_id="v3_unit",
        genre="techno",
        timbre_tags={"drop": [("909_kick", 0.44), ("acid_303", 0.36)]},
    )
    assert 4 <= len(prof.chapters) <= 7
    assert prof.score_sheet_png_path and Path(prof.score_sheet_png_path).exists()
    assert len(prof.representative_clips) >= 2
    brief = format_v3_profile_for_prompt(prof)
    assert "LAION-CLAP TIMBRE PROFILE" in brief and "909_kick" in brief

    # Verify short clip safety (4s)
    short_wav = _make_synthetic_track(tmp_path / "short4.wav", duration_sec=4.0)
    short_prof = analyze_v3_song(short_wav, out_dir=tmp_path / "an4", song_id="s4", export_slices=False)
    assert 3 <= len(short_prof.chapters) <= 7


def test_v3_ast_gate_and_multiplicative_reward_cpu(tmp_path: Path) -> None:
    wav = _make_synthetic_track(tmp_path / "track.wav", duration_sec=24.0)
    prof = analyze_v3_song(wav, out_dir=tmp_path / "an", song_id="v3_ast", export_slices=False)

    for sid in V3_STYLES:
        prog = build_v3_gold_baseline(prof, sid)
        gate = check_v3_ast_gate(prog, profile=prof)
        assert gate.passed, f"Baseline {sid} failed AST gate: {gate.reasons}"
        raw = "```json\n" + prog.model_dump_json() + "\n```"
        parsed, err = parse_v3_program_from_text(raw)
        assert err is None and isinstance(parsed, V3VisualProgram)

    # Named uniform typo must fail AST gate
    bad = build_v3_gold_baseline(prof, "brutalist_raymarch_arch")
    bad.buffer_a_glsl = bad.buffer_a_glsl.replace("uP0", "uPPulse")
    bad.image_glsl = bad.image_glsl.replace("uP0", "uPPulse")
    g_bad = check_v3_ast_gate(bad, profile=prof)
    assert not g_bad.passed and any("uP0" in r for r in g_bad.reasons)

    # Multiplicative Pareto anti-collapse: balanced (0.70 craft, 0.70 sync) MUST strictly beat
    # unbalanced static pretty (0.90 craft, 0.10 sync)
    res_bal = V3SandboxResult(
        ok=True,
        telemetry=V3VisualTelemetry(
            passed=True, micro_sync_score=0.70, macro_arc_score=0.80, continuity_score=1.0, param_edit_score=0.75
        ),
    )
    res_static = V3SandboxResult(
        ok=True,
        telemetry=V3VisualTelemetry(
            passed=True, micro_sync_score=0.10, macro_arc_score=0.80, continuity_score=1.0, param_edit_score=0.75
        ),
    )
    r_bal = compute_v3_reward(res_bal, visual_craft_score=0.70, video_judge_score=0.60)
    r_static = compute_v3_reward(res_static, visual_craft_score=0.90, video_judge_score=0.60)
    assert r_static.sync_gate < 0.56
    assert r_bal.total > r_static.total

    # Strictly monotonic Turn-1/Turn-2 anti-sandbagging invariant
    q1 = compute_v3_judge_free_quality(res_bal, visual_craft_score=0.75)
    r_clean = compute_v3_reward(res_bal, visual_craft_score=0.75, video_judge_score=0.75, turn1_quality_no_judge=q1, is_turn2=True)
    r_sandbag = compute_v3_reward(res_bal, visual_craft_score=0.75, video_judge_score=0.75, turn1_quality_no_judge=0.0, is_turn2=True)
    r_none = compute_v3_reward(res_bal, visual_craft_score=0.75, video_judge_score=0.75, turn1_quality_no_judge=None, is_turn2=True)
    assert r_clean.total > r_sandbag.total == r_none.total


@pytest.mark.gpu
def test_v3_all_6_styles_gpu_and_hacks(tmp_path: Path) -> None:
    wav = _make_synthetic_track(tmp_path / "track.wav", duration_sec=36.0)
    prof = analyze_v3_song(wav, out_dir=tmp_path / "an", song_id="v3_gpu", export_slices=False)
    renderer = V3MultiPassRenderer(width=192, height=108)
    try:
        for sid in V3_STYLES:
            prog = build_v3_gold_baseline(prof, sid)
            res = evaluate_v3_program_locally(prog, prof, out_dir=tmp_path / sid, renderer=renderer)
            assert res.ok, f"Baseline {sid} failed GPU sandbox: {res.diagnostics_text}"
            assert res.telemetry is not None
            assert res.telemetry.micro_sync_score > 0.20, f"{sid} low sync: {res.diagnostics_text}"
            assert res.telemetry.macro_arc_score > 0.30, f"{sid} low arc: {res.diagnostics_text}"
            assert res.arc_sheet_png_path and Path(res.arc_sheet_png_path).exists()
            assert res.motion_strip_png_path and Path(res.motion_strip_png_path).exists()
            assert res.diagnostic_png_path and Path(res.diagnostic_png_path).exists()

        hacks = build_v3_adversarial_hacks(prof)
        for name, hprog in hacks.items():
            res = evaluate_v3_program_locally(hprog, prof, renderer=renderer)
            rew = compute_v3_reward(res, visual_craft_score=0.40, video_judge_score=0.20)
            assert (not res.ok) or rew.total < 0.22, f"Hack {name} slipped through: ok={res.ok} rew={rew.total}"
    finally:
        renderer.release()


@pytest.mark.gpu
def test_v3_mp4_export(tmp_path: Path) -> None:
    import subprocess

    wav = _make_synthetic_track(tmp_path / "short.wav", duration_sec=16.0)
    prof = analyze_v3_song(wav, out_dir=tmp_path / "an", song_id="v3_mp4", export_slices=False)
    prog = build_v3_gold_baseline(prof, "reaction_diffusion_bio")
    out_mp4 = render_v3_full_song_mp4(prog, prof, tmp_path / "v3_clip.mp4", width=320, height=180, fps=10, max_duration_sec=2.5)
    assert out_mp4.exists() and out_mp4.stat().st_size > 8_000
    streams = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "default=noprint_wrappers=1:nokey=1", str(out_mp4)],
        text=True,
    )
    assert "video" in streams and "audio" in streams


def test_v3_prompts_and_anchors_hygiene_cpu(tmp_path: Path) -> None:
    import json

    from phasenraum.v3.prompts import (
        build_v3_system_prompt,
        build_v3_turn1_prompt,
        build_v3_turn2_prompt,
    )
    from phasenraum.v3.styles import V3_ALL_STYLE_IDS

    sys_p = build_v3_system_prompt()
    for token in ("renderBufferA", "renderImage", "uBufferA", "uKickEnv", "uP0", "acesToneMap"):
        assert token in sys_p

    wav = _make_synthetic_track(tmp_path / "t.wav", duration_sec=20.0)
    prof = analyze_v3_song(wav, out_dir=tmp_path / "an", song_id="hyg", genre="jazz", export_slices=False)
    t1 = build_v3_turn1_prompt(prof, "analog_oscilloscope_crt")
    assert "analog_oscilloscope_crt" in t1 and "JAZZ" in t1

    res_ok = V3SandboxResult(
        ok=True,
        telemetry=V3VisualTelemetry(
            passed=True, micro_sync_score=0.35, macro_arc_score=0.72, continuity_score=0.95, param_edit_score=0.80
        ),
    )
    t2 = build_v3_turn2_prompt("analog_oscilloscope_crt", res_ok, {"visual_craft_score": 0.65, "r_style_spec": 0.60}, {"sync_gate": 0.85, "craft_gate": 1.0})
    assert "BEAT-SYNC BOTTLENECK" in t2

    # If the clean CC0 anchor bank exists locally, strictly assert ZERO holdout leakage & 100% CC0/PDM license!
    train_anc_p = Path("data/v3_dataset/anchors_train.json")
    eval_anc_p = Path("data/v3_dataset/anchors_eval.json")
    bank_man_p = Path("data/v3_dataset/cc0_style_bank/manifest.json")
    if train_anc_p.exists() and eval_anc_p.exists() and bank_man_p.exists():
        ta = json.loads(train_anc_p.read_text())
        ea = json.loads(eval_anc_p.read_text())
        bm = json.loads(bank_man_p.read_text())
        assert set(ta["style_ids"]) == set(V3_TRAIN_STYLE_IDS)
        assert set(ta["style_centroids"].keys()).isdisjoint(set(V3_HOLDOUT_STYLE_IDS))
        assert set(ea["style_ids"]) == set(V3_ALL_STYLE_IDS)
        for sid, items in bm["styles"].items():
            assert len(items) >= 6, f"Style {sid} has too few CC0 images"
            for it in items:
                assert it["license"] in ("CC0", "PDM"), f"Non-CC0/PDM image found: {it}"
                assert "gold" not in it["source"].lower() and "innerbloom" not in it["path"].lower()


