"""Compact GEPA-style allowlist system prompt (<850 tokens) and task prompt builders."""

from __future__ import annotations

import json

from phasenraum.schema import SandboxResult, TaskSpec
from phasenraum.styles import STYLE_FAMILIES, TECHNO_SUBGENRE_BRIEFS

SYSTEM_PROMPT_ALLOWLIST = """You are PHASENRAUM, a mathematical techno audiovisual compiler.
Output ONLY a single valid JSON object matching this exact schema (no markdown commentary outside JSON):
{
  "meta": {"title": str, "mode": "audio_to_visual"|"coupled_av"|"dual_style_blend", "style_id": str, "subgenre": str, "math_family": str, "bpm": float(122-148), "duration_sec": 6.0},
  "params": [{"name": "p...", "min": float, "max": float, "default": float}, ... (3 to 5 entries)],
  "audio_dsp": "...JS code (null only if mode=='audio_to_visual')...",
  "visual_shader": "...GLSL code..."
}

HARD CONSTRAINTS:
- Keep combined audio_dsp + visual_shader concise (<= 190 lines).
- NO while loops. Every for loop must have constant bound <= 64.
- NO hardcoded coordinate/data arrays longer than 32 floats. Use pure math.
- Declare 3 to 5 live params named p* and USE all of them meaningfully in visual_shader (and audio_dsp in coupled modes).
- Keep visual aesthetics dark, underground, high-contrast, and club-ready (avoid bright rainbow gradients or blown-out white screens).
- Visuals MUST react visibly to live audio uniforms, never time-only fake pulses or full-screen flashing strobes.

AUDIO_DSP CONTRACT (pure JS, no imports/DOM/eval):
Define two functions:
  function init(sr, P, H) { return { /* mutable filter/delay state */ }; }
  function sample(t, n, sr, P, S, H) { return [L, R, m0, m1, m2, m3]; }
m0..m3 are 4 scalar mathematical state outputs (-1..1 or 0..1) passed to shader as uniform vec4 uAudioMath.
ALLOWED H PRIMITIVES (14 only):
  H.osc(phase, type)             // type: 0=sin, 1=tri, 2=saw, 3=pulse
  H.fm(cPhase, mPhase, index)
  H.kick(beatPhase, fStart, fEnd, decay, drive)
  H.rumble(x, state, cutoffHz, fb)
  H.acidFilter(x, state, cutoffHz, res, drive)
  H.karplus(buf, idx, excite, damp)
  H.euclid(step, pulses, steps)  // returns 1 or 0
  H.scaleFreq(rootMidi, scaleId, degree) // 0=minor,1=phrygian,2=dorian,3=penta,4=hirajoshi,5=harmonic
  H.adsr(dt, a, d, s, r)
  H.sidechain(beatPhase, depth)  // ducks on beat 0
  H.biquad(x, state, cutoffHz, q, mode) // 0=lp,1=hp,2=bp
  H.dubDelay(x, state, delaySec, fb, cutoffHz)
  H.wavefold(x, drive)
  H.softClip(x)
Helper state creators on H: H.makeFilter(), H.makeDelay(maxSec, sr), H.makeKarplus(len), H.hatNoise(seed).
Audio must stay within -6..-0.5 dBFS peak, non-silent, evolving across bars, with clean club techno groove.

VISUAL_SHADER CONTRACT (GLSL ES 3.00 / 330):
Define ONLY helper functions + required entry point:
  vec4 shade(vec2 uv, float t) { ... return vec4(rgb, 1.0); }
Host uniforms already declared (do NOT redeclare):
  vec2 uRes; float uTime, uBpmNorm, uBeatPhase, uBarPhase, uKickEnv;
  float uEnergy, uSub, uLowMid, uHighMid, uHigh, uCentroid, uOnset;
  vec4 uAudioMath; sampler2D uSpectrum, uWaveform, uPrevFrame;
  float uP0, uP1, uP2, uP3, uP4; // mapped in order to your params[] array!
ALLOWED GLSL PRIMITIVES (14 only, pre-declared):
  fbm(vec2 p, int oct)           // oct <= 6
  curlNoise(vec2 p)              // returns vec2
  voronoi(vec2 p)                // returns vec3(minDist, edgeDist, cellHash)
  sdCircle(vec2 p, float r)
  sdSegment(vec2 p, vec2 a, vec2 b)
  sdBox(vec2 p, vec2 b)
  opRepeatPolar(vec2 p, float n)
  opSmoothUnion(float d1, float d2, float k)
  paperGrain(vec2 uv)
  inkHatch(vec2 uv, float angle, float density, float jitter)
  watercolorEdge(float d, float bleed, float grain)
  radialGlow(float d, float falloff, vec3 col)
  cosPalette(float t, vec3 a, vec3 b, vec3 c, vec3 d)
  prevSample(vec2 uv)            // samples uPrevFrame for feedback trails / diffusion
"""


def build_turn1_prompt(task: TaskSpec) -> str:
    style_lines = []
    for sid in task.style_ids:
        spec = STYLE_FAMILIES[sid]
        style_lines.append(
            f"- Style `{spec.style_id}` ({spec.display_name}): {spec.visual_grammar} "
            f"Palette direction: {spec.palette_hint}."
        )
    styles_block = "\n".join(style_lines)
    subgenre_brief = TECHNO_SUBGENRE_BRIEFS[task.subgenre]

    if task.mode == "audio_to_visual":
        audio_json = json.dumps(task.audio_spec.summary if task.audio_spec else {}, sort_keys=True)
        return (
            f"MODE: audio_to_visual\n"
            f"TARGET BPM: {task.bpm_target:.1f} ({task.subgenre}: {subgenre_brief})\n"
            f"STYLE CONDITIONING (see attached style image):\n{styles_block}\n"
            f"INPUT AUDIO TELEMETRY (see attached mel-spectrogram & onset envelope image):\n{audio_json}\n"
            f"CREATIVE INTENT: {task.intent}\n"
            f"Synthesize a mathematical visual_shader (audio_dsp=null) that transfers the exact visual "
            f"grammar of the attached style image and locks tightly across uSub, uLowMid, uHighMid, uHigh, "
            f"uKickEnv, and uOnset."
        )

    if task.mode == "dual_style_blend":
        return (
            f"MODE: dual_style_blend\n"
            f"TARGET BPM: {task.bpm_target:.1f} ({task.subgenre}: {subgenre_brief})\n"
            f"DUAL STYLE CONDITIONING (see both attached style images):\n{styles_block}\n"
            f"CREATIVE INTENT: {task.intent}\n"
            f"Synthesize BOTH a club-grade mathematical techno audio_dsp engine AND a coupled visual_shader "
            f"that fuses the mathematical geometry and material language of BOTH attached style images, "
            f"driven jointly by FFT bands and uAudioMath."
        )

    return (
        f"MODE: coupled_av\n"
        f"TARGET BPM: {task.bpm_target:.1f} ({task.subgenre}: {subgenre_brief})\n"
        f"STYLE CONDITIONING (see attached style image):\n{styles_block}\n"
        f"CREATIVE INTENT: {task.intent}\n"
        f"Synthesize BOTH a mathematical techno audio_dsp engine (6s loopable club groove with bar-level "
        f"evolution) AND a coupled visual_shader matching the visual grammar and lighting depth of the "
        f"attached style image, driven by live FFT uniforms and uAudioMath."
    )


def build_turn2_refinement_prompt(sandbox_result: SandboxResult, turn1_error: str | None = None) -> str:
    if turn1_error:
        return (
            f"TURN 1 FAILED BEFORE RENDERING.\n"
            f"ERROR: {turn1_error}\n"
            f"Fix the syntax, schema, or allowlist violation and output ONLY the corrected full JSON artifact."
        )

    return (
        "TURN 1 EXECUTED. Inspect the attached visual contact sheet (4 keyframes across 6s) "
        "and acoustic/coupling diagnostic plot (top: mel-spectrogram; bottom: audio onset flux vs visual motion).\n"
        f"DIAGNOSTICS:\n{sandbox_result.diagnostics_text}\n"
        "Refine your code to strengthen: (1) visual fidelity and radial depth relative to the target style image, "
        "(2) audio-visual cross-band coupling without strobing, (3) musical techno clarity and bar-level evolution "
        "(if coupled_av/dual_style_blend), and (4) distinct responsiveness of your p* parameters.\n"
        "Output ONLY the improved complete JSON artifact."
    )
