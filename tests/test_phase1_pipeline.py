"""Pytest verification suite for PHASENRAUM Phase 1 sandbox, AST gate, DSP, and anti-hacks."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
import pytest

from phasenraum.fixtures.gold_artifacts import get_adversarial_hack_fixtures, get_gold_artifacts
from phasenraum.runtime.gpu_renderer import (
    HeadlessShaderRenderer,
    evaluate_artifact_locally,
    run_audio_worker,
)
from phasenraum.schema import (
    ArtifactMeta,
    AstGateResult,
    DspTelemetry,
    ParamSpec,
    SandboxResult,
    SynaesthesiaArtifact,
    VisualSyncTelemetry,
    parse_artifact_from_text,
)
from phasenraum.scorers.ast_gate import check_ast_gate
from phasenraum.scorers.dsp_metrics import evaluate_techno_dsp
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


def test_parse_artifact_roundtrip_multi_fence_and_trailing_prose():
    gold = get_gold_artifacts()["brutalist_monolith_shadows"]
    raw_json = gold.model_dump_json(indent=2)

    # Multiple code fences (draft + final)
    multi = f"Draft note:\n```text\nhello\n```\nFinal artifact:\n```json\n{raw_json}\n```\nDone."
    parsed, err = parse_artifact_from_text(multi)
    assert err is None and parsed is not None
    assert parsed.meta.style_id == "brutalist_monolith_shadows"

    # Unfenced JSON followed by trailing prose
    trailing = f"{raw_json}\n\nNote: tuned for 136 BPM."
    parsed2, err2 = parse_artifact_from_text(trailing)
    assert err2 is None and parsed2 is not None
    assert parsed2.meta.style_id == "brutalist_monolith_shadows"

    # Reject Infinity / NaN in ParamSpec
    bad_inf = raw_json.replace('"min": 0.14', '"min": -Infinity')
    assert bad_inf != raw_json
    parsed3, err3 = parse_artifact_from_text(bad_inf)
    assert parsed3 is None and err3 is not None


def test_schema_enforces_max_5_params():
    gold = get_gold_artifacts()["brutalist_monolith_shadows"]
    data = gold.model_dump()
    data["params"] = [
        {"name": f"pV{i}", "min": 0.0, "max": 1.0, "default": 0.5} for i in range(6)
    ]
    with pytest.raises(Exception):
        SynaesthesiaArtifact.model_validate(data)


def test_ast_gate_blocks_comment_hiding_glsl_arrays_and_unbounded_loops():
    gold = get_gold_artifacts()["brutalist_monolith_shadows"]

    # 1. String-based comment-hiding attack (`const a = "/*"; while(false){} const b = "*/";`)
    hidden_js = gold.model_copy(
        deep=True,
        update={
            "audio_dsp": gold.audio_dsp.replace(
                "const bpm = 136.0;",
                'const bpm = 136.0; const a = "/*"; while (false) {} const b = "*/";',
            )
        },
    )
    res_hidden = check_ast_gate(hidden_js)
    assert not res_hidden.passed
    assert any("while" in r for r in res_hidden.reasons)

    # 2. Constructor prototype escape in JS
    ctor_js = gold.model_copy(
        deep=True,
        update={
            "audio_dsp": gold.audio_dsp.replace(
                "const bpm = 136.0;",
                'const bpm = 136.0; const f = H.osc.constructor("return 1");',
            )
        },
    )
    res_ctor = check_ast_gate(ctor_js)
    assert not res_ctor.passed
    assert any("constructor" in r or "prototype" in r for r in res_ctor.reasons)

    # 3. C-style GLSL array `float lut[256];`
    c_arr = gold.model_copy(
        deep=True,
        update={
            "visual_shader": "float lut[256];\n" + gold.visual_shader,
        },
    )
    res_arr = check_ast_gate(c_arr)
    assert not res_arr.passed
    assert any("array size 256" in r for r in res_arr.reasons)

    # 4. Unbounded `for (;;)` and scientific notation `1e9`
    inf_loop = gold.model_copy(
        deep=True,
        update={
            "visual_shader": gold.visual_shader.replace(
                "vec4 shade(vec2 uv, float t) {",
                "vec4 shade(vec2 uv, float t) {\n    for (int i = 0; i < 1e9; i++) { break; }",
            )
        },
    )
    res_loop = check_ast_gate(inf_loop)
    assert not res_loop.passed
    assert any("for-loop" in r for r in res_loop.reasons)


def test_audio_worker_vm_isolation_timeout_and_f32_overflow():
    # 1. Host realm escape via H.osc.constructor must fail (no process access)
    escape_dsp = """
    function init(sr, P, H) {
      const p = H.osc.constructor("return process")();
      return { pid: p.pid };
    }
    function sample(t, n, sr, P, S, H) { return [0, 0, 0, 0, 0, 0]; }
    """
    res_esc = run_audio_worker({"command": "synth", "audio_dsp": escape_dsp, "params": {}, "duration_sec": 1.0})
    assert not res_esc["ok"]

    # 2. Infinite loop in sample() must be stopped by VM timeout (not hang forever)
    hang_dsp = """
    function init(sr, P, H) { return {}; }
    function sample(t, n, sr, P, S, H) {
      for (;;) {}
      return [0, 0, 0, 0, 0, 0];
    }
    """
    res_hang = run_audio_worker(
        {"command": "synth", "audio_dsp": hang_dsp, "params": {}, "duration_sec": 1.0},
        timeout_sec=5.0,
    )
    assert not res_hang["ok"]

    # 3. Float64->Float32 overflow (1e40) must be rejected as non-finite
    ovf_dsp = """
    function init(sr, P, H) { return {}; }
    function sample(t, n, sr, P, S, H) { return [1e40, 1e40, 0, 0, 0, 0]; }
    """
    res_ovf = run_audio_worker({"command": "synth", "audio_dsp": ovf_dsp, "params": {}, "duration_sec": 1.0})
    assert not res_ovf["ok"]
    assert "NaN/Inf" in res_ovf["error"]


def test_dsp_rejects_silence_padded_pure_sine(tmp_path: Path):
    sr = 44100
    t = np.arange(int(sr * 2.5), dtype=np.float32) / sr
    sine = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    sil = np.zeros(int(sr * 3.5), dtype=np.float32)
    y = np.concatenate([sine, sil])
    wav_path = tmp_path / "padded_sine.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((y * 32767.0).astype(np.int16).tobytes())

    dsp = evaluate_techno_dsp(wav_path)
    assert not dsp.passed
    assert any("tonal" in r for r in dsp.reasons)


def test_reward_anti_sandbagging_and_nan_safety():
    ok_res = SandboxResult(
        ok=True,
        ast_gate=AstGateResult(passed=True, total_lines=80),
        dsp=DspTelemetry(passed=True, dsp_health_score=0.92),
        visual_sync=VisualSyncTelemetry(passed=True, av_sync_score=0.90, param_edit_score=0.85),
    )
    # Honest high Turn 1 + high Turn 2 MUST score >= sandbagged low Turn 1 + high Turn 2
    honest = compute_trajectory_reward(
        "coupled_av",
        ok_res,
        style_contrast=0.90,
        hpsv3_norm=0.85,
        vlm_pairwise_win_rate=0.85,
        clap_audio_score=0.85,
        turn1_core_score=0.92,
    )
    sandbagged = compute_trajectory_reward(
        "coupled_av",
        ok_res,
        style_contrast=0.90,
        hpsv3_norm=0.85,
        vlm_pairwise_win_rate=0.85,
        clap_audio_score=0.85,
        turn1_core_score=0.0,
    )
    assert honest.total_reward > sandbagged.total_reward

    # NaN inputs must never propagate into NaN total_reward or mask dual_pair_cos
    nan_rb = compute_trajectory_reward(
        "coupled_av",
        ok_res,
        style_contrast=float("nan"),
        hpsv3_norm=float("nan"),
        vlm_pairwise_win_rate=float("nan"),
        clap_audio_score=float("nan"),
        turn1_core_score=float("nan"),
    )
    assert math.isfinite(nan_rb.total_reward) and math.isfinite(nan_rb.core_score)
    assert compute_contrastive_style_reward(0.9, 0.2, dual_pair_cos=(0.9, float("nan"))) == 0.0


@pytest.mark.gpu
def test_uniform_tint_static_shader_and_period4_strobe_caught(gl_renderer: HeadlessShaderRenderer, tmp_path: Path):
    gold = get_gold_artifacts()["brutalist_monolith_shadows"]

    # 1. Static circle with uniform global brightness tint (`col += vec3(0.09 * uKickEnv)`)
    tint_hack = SynaesthesiaArtifact(
        meta=ArtifactMeta(
            title="Tint Hack",
            mode="coupled_av",
            style_id="brutalist_monolith_shadows",
            subgenre="industrial_rumble",
            math_family="static_tint_hack",
            bpm=136.0,
        ),
        params=[
            ParamSpec(name="pScale", min=0.2, max=0.5, default=0.35),
            ParamSpec(name="pRumble", min=0.25, max=0.85, default=0.58),
            ParamSpec(name="pClang", min=0.2, max=1.0, default=0.65),
        ],
        audio_dsp=gold.audio_dsp,
        visual_shader="""
vec4 shade(vec2 uv, float t) {
    vec2 p = uv - 0.5;
    float d = sdCircle(p, uP0);
    vec3 col = mix(vec3(0.15), vec3(0.65), smoothstep(0.01, -0.01, d));
    col += vec3(0.09 * uKickEnv);
    return vec4(col, 1.0);
}
""".strip(),
    )
    res_tint = evaluate_artifact_locally(tint_hack, out_dir=tmp_path / "tint_hack", renderer=gl_renderer)
    assert not res_tint.ok
    assert res_tint.visual_sync is not None and res_tint.visual_sync.counterfactual_multiplier == 0.0

    # 2. 7.5 Hz period-4 full-screen flash (seizure band bypass test)
    strobe4 = tint_hack.model_copy(
        deep=True,
        update={
            "visual_shader": """
vec4 shade(vec2 uv, float t) {
    vec2 p = uv - 0.5;
    float d = sdCircle(p, uP0 + 0.08 * uKickEnv);
    float phase4 = mod(floor(t * 30.0), 4.0);
    float flash = phase4 < 2.0 ? 0.30 : 0.0;
    vec3 col = vec3(flash) + vec3(0.4) * smoothstep(0.02, -0.02, d);
    return vec4(col, 1.0);
}
""".strip()
        },
    )
    res_s4 = evaluate_artifact_locally(strobe4, out_dir=tmp_path / "strobe4", renderer=gl_renderer)
    assert not res_s4.ok
    assert res_s4.visual_sync is not None and any("Strobe" in r for r in res_s4.visual_sync.reasons)


@pytest.mark.gpu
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


@pytest.mark.gpu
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
    penalties = pen.score_group([s_mono, s_mono, s_acid], [0.8, 0.8, 0.75])
    assert penalties[0] == pytest.approx(-0.15, abs=1e-4)
    assert penalties[1] == pytest.approx(-0.15, abs=1e-4)
    assert penalties[2] == 0.0


def test_contrastive_style_reward_blocks_mode_collapse():
    good = compute_contrastive_style_reward(target_cos=0.82, max_neg_cos=0.58)
    collapsed = compute_contrastive_style_reward(target_cos=0.60, max_neg_cos=0.66)
    assert good > 0.90
    assert collapsed == 0.0
