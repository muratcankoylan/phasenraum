"""Automated tests for PHASENRAUM v2 full-song macro-fluid architecture."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from phasenraum.v2.ast_gate import check_v2_ast_gate
from phasenraum.v2.audio_analyzer import analyze_full_song
from phasenraum.v2.gold_programs import build_gold_macro_fluid_program, build_v2_adversarial_hacks
from phasenraum.v2.renderer import V2MacroFluidRenderer, evaluate_v2_program_locally, render_full_song_mp4
from phasenraum.v2.reward import compute_v2_judge_free_quality, compute_v2_reward
from phasenraum.v2.schema import (
    SongVisualProgram,
    V2SandboxResult,
    V2VisualTelemetry,
    parse_v2_program_from_text,
)


def _make_synthetic_techno_song(path: Path, duration_sec: float = 48.0, sr: int = 22050) -> Path:
    """Create a realistic 48s multi-chapter techno track: intro -> build -> drop -> breakdown -> climax -> outro."""
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float32) / sr
    bpm = 132.0
    beat_sec = 60.0 / bpm
    beat_pos = (t % beat_sec) / beat_sec

    # Envelope per 8s section: intro(0.18), build(0.50), drop(1.0), breakdown(0.24), climax(1.0), outro(0.15)
    sec_e = np.ones_like(t) * 0.2
    sec_e[(t >= 0) & (t < 8)] = 0.16 + 0.08 * (t[(t >= 0) & (t < 8)] / 8.0)
    sec_e[(t >= 8) & (t < 16)] = 0.35 + 0.45 * ((t[(t >= 8) & (t < 16)] - 8.0) / 8.0)
    sec_e[(t >= 16) & (t < 24)] = 1.0
    sec_e[(t >= 24) & (t < 32)] = 0.22
    sec_e[(t >= 32) & (t < 40)] = 0.96
    sec_e[(t >= 40)] = 0.18 * (1.0 - (t[(t >= 40)] - 40.0) / 8.5)

    # 909-style pitching kick on active chapters
    kick_gate = ((t >= 10.0) & (t < 24.0)) | ((t >= 32.0) & (t < 42.0))
    kick_env = np.exp(-beat_pos * 14.0) * kick_gate.astype(np.float32)
    kick_freq = 48.0 + 115.0 * np.exp(-beat_pos * 28.0)
    kick_phase = 2.0 * math.pi * np.cumsum(kick_freq) / sr
    kick = 0.72 * kick_env * np.sin(kick_phase)

    # Offbeat metallic hi-hat + resonant acid/pad drone
    rng = np.random.default_rng(42)
    hat_env = np.exp(-(((beat_pos + 0.5) % 1.0) * 24.0)) * sec_e
    hat = 0.24 * hat_env * rng.standard_normal(n).astype(np.float32)

    pad = 0.28 * (0.4 + 0.6 * sec_e) * (
        np.sin(2.0 * math.pi * 110.0 * t) + 0.5 * np.sin(2.0 * math.pi * 165.0 * t + 0.7 * np.sin(0.5 * t))
    )
    y = np.clip((kick + hat + pad) * (0.35 + 0.65 * sec_e), -0.95, 0.95).astype(np.float32)
    sf.write(str(path), y, sr)
    return path


def test_v2_audio_analyzer_and_chapter_interpolation(tmp_path: Path) -> None:
    wav = _make_synthetic_techno_song(tmp_path / "techno_arc.wav")
    profile = analyze_full_song(wav, out_dir=tmp_path / "analysis", song_id="test_song")

    assert 4 <= len(profile.chapters) <= 7
    assert profile.chapters[0].t_start == 0.0
    assert abs(profile.chapters[-1].t_end - profile.duration_sec) < 0.5
    assert profile.score_sheet_png_path is not None and Path(profile.score_sheet_png_path).exists()
    assert len(profile.representative_clips) >= 2

    prog = build_gold_macro_fluid_program(profile, kernel_name="innerbloom_arc")
    # Verify smooth quintic chapter blending across the whole song
    st_start = prog.evaluate_chapter_state(1.0)
    st_mid = prog.evaluate_chapter_state(20.0)
    st_end = prog.evaluate_chapter_state(46.0)
    assert abs(sum(st_start["motif0"]) + st_start["motif1"] - 1.0) < 1e-4
    assert abs(sum(st_mid["motif0"]) + st_mid["motif1"] - 1.0) < 1e-4
    assert st_start["c_body"] != st_mid["c_body"]
    assert st_mid["c_body"] != st_end["c_body"]

    # Verify JSON round-trip parsing with fenced block
    raw = "```json\n" + prog.model_dump_json() + "\n```"
    parsed, err = parse_v2_program_from_text(raw)
    assert err is None
    assert isinstance(parsed, SongVisualProgram)
    assert len(parsed.chapters) == len(prog.chapters)


def test_v2_ast_gate_and_anti_sandbagging_cpu(tmp_path: Path) -> None:
    wav = _make_synthetic_techno_song(tmp_path / "techno_cpu.wav", duration_sec=24.0)
    profile = analyze_full_song(wav, out_dir=tmp_path / "analysis", song_id="cpu_song", export_slices=False)

    for kernel in ("innerbloom_arc", "ferro_mercury_tides"):
        prog = build_gold_macro_fluid_program(profile, kernel_name=kernel)
        gate = check_v2_ast_gate(prog, profile=profile)
        assert gate.passed, f"Gold kernel {kernel} failed AST gate: {gate.reasons}"

    # Verify AST gate blocks undeclared named uniform typos (e.g., uPFlow instead of uP2)
    prog_bad = build_gold_macro_fluid_program(profile, kernel_name="innerbloom_arc")
    prog_bad.visual_glsl = prog_bad.visual_glsl.replace("uP2", "uPFlow")
    gate_bad = check_v2_ast_gate(prog_bad, profile=profile)
    assert not gate_bad.passed
    assert any("uP2" in r for r in gate_bad.reasons)

    # Anti-sandbagging invariant: Turn-1 degradation must strictly lower total reward
    synth_res = V2SandboxResult(
        ok=True,
        telemetry=V2VisualTelemetry(
            passed=True,
            micro_sync_score=0.62,
            macro_arc_score=0.84,
            continuity_score=0.98,
            param_edit_score=0.75,
        ),
    )
    q = compute_v2_judge_free_quality(synth_res, macro_aesthetic_score=0.80)
    r_sandbag = compute_v2_reward(
        synth_res, macro_aesthetic_score=0.80, story_judge_score=0.80, turn1_quality_no_judge=0.0, is_turn2=True
    )
    r_none_t1 = compute_v2_reward(
        synth_res, macro_aesthetic_score=0.80, story_judge_score=0.80, turn1_quality_no_judge=None, is_turn2=True
    )
    r_clean = compute_v2_reward(
        synth_res, macro_aesthetic_score=0.80, story_judge_score=0.80, turn1_quality_no_judge=q, is_turn2=True
    )
    assert r_sandbag.r_refine <= 0.08
    assert r_clean.r_refine == 0.0
    assert r_clean.total > r_sandbag.total
    assert r_none_t1.total == r_sandbag.total

    # Short audio clips (4s and 10s, >= 2.5s floor) must segment into >=3 valid chapters without ValidationError
    for dur in (4.0, 10.0):
        short_wav = _make_synthetic_techno_song(tmp_path / f"short_{int(dur)}s.wav", duration_sec=dur)
        short_prof = analyze_full_song(short_wav, out_dir=tmp_path / f"an_{int(dur)}", song_id=f"s_{int(dur)}", export_slices=False)
        assert 3 <= len(short_prof.chapters) <= 7
        assert short_prof.chapters[0].t_start == 0.0
        assert abs(short_prof.chapters[-1].t_end - short_prof.duration_sec) < 0.25


@pytest.mark.gpu
def test_v2_ast_gate_and_gpu_gold_vs_hacks(tmp_path: Path) -> None:
    wav = _make_synthetic_techno_song(tmp_path / "techno_arc.wav")
    profile = analyze_full_song(wav, out_dir=tmp_path / "analysis", song_id="test_song")

    renderer = V2MacroFluidRenderer(width=192, height=108)
    try:
        for kernel in ("innerbloom_arc", "ferro_mercury_tides"):
            prog = build_gold_macro_fluid_program(profile, kernel_name=kernel)
            gate = check_v2_ast_gate(prog, profile=profile)
            assert gate.passed, f"Gold kernel {kernel} failed AST gate: {gate.reasons}"

            res = evaluate_v2_program_locally(prog, profile, out_dir=tmp_path / kernel, renderer=renderer)
            assert res.ok, f"Gold kernel {kernel} failed sandbox: {res.diagnostics_text}"
            assert res.telemetry is not None
            assert res.telemetry.micro_sync_score > 0.25
            assert res.telemetry.macro_arc_score > 0.35
            assert res.telemetry.mean_inter_chapter_l1 > 0.02
            assert res.arc_sheet_png_path and Path(res.arc_sheet_png_path).exists()
            rew = compute_v2_reward(res, macro_aesthetic_score=0.80, story_judge_score=0.80)
            assert rew.total > 0.55

        hacks = build_v2_adversarial_hacks(profile)
        for name, hprog in hacks.items():
            res = evaluate_v2_program_locally(hprog, profile, renderer=renderer)
            rew = compute_v2_reward(res, macro_aesthetic_score=0.40, story_judge_score=0.20)
            assert (not res.ok) or rew.total < 0.25, f"Adversarial hack {name} slipped through: ok={res.ok} rew={rew.total}"
    finally:
        renderer.release()


@pytest.mark.gpu
def test_v2_mp4_export_and_anti_sandbagging(tmp_path: Path) -> None:
    import subprocess

    wav = _make_synthetic_techno_song(tmp_path / "techno_short.wav", duration_sec=16.0)
    profile = analyze_full_song(wav, out_dir=tmp_path / "analysis", song_id="mp4_test", export_slices=False)
    prog = build_gold_macro_fluid_program(profile, kernel_name="innerbloom_arc")

    out_mp4 = render_full_song_mp4(
        prog,
        profile,
        tmp_path / "out_clip.mp4",
        width=320,
        height=180,
        fps=10,
        max_duration_sec=3.0,
    )
    assert out_mp4.exists() and out_mp4.stat().st_size > 10_000
    streams = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(out_mp4),
        ],
        text=True,
    )
    assert "video" in streams and "audio" in streams


def test_v2_studio_server_http_endpoints(tmp_path: Path) -> None:
    import importlib.util
    import json
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    spec = importlib.util.spec_from_file_location(
        "serve_player",
        Path(__file__).resolve().parent.parent / "scripts" / "serve_player.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Verify bundled macro-fluid reference sheet exists for fresh clones without data/
    assert mod.V2_BUNDLED_REF_SHEET_PATH.exists()

    engine = mod.V2StudioEngine(sampler_uri="tinker://unit-test:train:0/sampler_weights/final", max_retained_jobs=2)
    sample_wav = _make_synthetic_techno_song(tmp_path / "range_test.wav", duration_sec=4.0)
    engine.register_job(
        "job_unit_old",
        {"job_id": "job_unit_old", "job_dir": str(tmp_path / "old"), "audio_path": str(sample_wav)},
    )
    engine.register_job(
        "job_unit_mid",
        {"job_id": "job_unit_mid", "job_dir": str(tmp_path / "mid"), "audio_path": str(sample_wav)},
    )
    engine.register_job(
        "job_unit_test",
        {
            "job_id": "job_unit_test",
            "job_dir": str(tmp_path),
            "audio_path": str(sample_wav),
            "profile": None,
            "program": None,
            "mp4_path": None,
        },
    )
    # Bounded retention must evict oldest job beyond max_retained_jobs=2
    assert engine.get_job("job_unit_old") is None
    assert engine.get_job("job_unit_test") is not None

    server = ThreadingHTTPServer(("127.0.0.1", 0), mod.make_handler(engine))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=5) as resp:
            assert resp.status == 200
            hz = json.loads(resp.read().decode("utf-8"))
            assert hz["ok"] is True and hz["version"] == "v2" and hz["release"] == "2.0.0"

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/v2/health", timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert resp.headers.get("X-Frame-Options") == "SAMEORIGIN"
            h = json.loads(resp.read().decode("utf-8"))
            assert h["ok"] is True and h["version"] == "v2" and h["release"] == "2.0.0"

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/v2/demos", timeout=5) as resp:
            assert resp.status == 200
            d = json.loads(resp.read().decode("utf-8"))
            assert d["ok"] is True and isinstance(d["demos"], list)

        # Partial byte-range audio streaming (206)
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/v2/jobs/job_unit_test/audio",
            headers={"Range": "bytes=0-15"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 206
            data = resp.read()
            assert len(data) == 16
            assert resp.headers.get("Content-Range", "").startswith("bytes 0-15/")

        # Suffix range (206)
        req_suf = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/v2/jobs/job_unit_test/audio",
            headers={"Range": "bytes=-32"},
        )
        with urllib.request.urlopen(req_suf, timeout=5) as resp:
            assert resp.status == 206
            assert len(resp.read()) == 32

        # Out-of-bounds range must return 416 cleanly
        req_bad = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/v2/jobs/job_unit_test/audio",
            headers={"Range": "bytes=999999999-9999999999"},
        )
        try:
            urllib.request.urlopen(req_bad, timeout=5)
            raise AssertionError("Expected 416 for out-of-bounds byte range")
        except urllib.error.HTTPError as e:
            assert e.code == 416
    finally:
        server.shutdown()
        server.server_close()


