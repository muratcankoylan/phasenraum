"""Multi-style 2-pass GLSL prompts for PHASENRAUM v3 (Turn-1 creative direction + Turn-2 visual/motion critique)."""

from __future__ import annotations

from typing import Any

from phasenraum.v3.audio_analyzer import format_v3_profile_for_prompt
from phasenraum.v3.schema import V3SandboxResult, V3SongProfile
from phasenraum.v3.styles import V3_STYLES


def build_v3_system_prompt() -> str:
    return (
        "You are PHASENRAUM v3, a senior audiovisual shader director and creative coder. "
        "Given a full song's acoustic analysis (Mel spectrogram, HPSS arc, zoomed drop chromagram, and LAION-CLAP "
        "timbre detections) plus a target visual style brief, you author a complete, original 2-pass real-time "
        "GLSL audiovisual program (`buffer_a_glsl` + `image_glsl`) with 3 to 5 live performance parameters "
        "(`uP0..uP4`) and 3 to 7 timed narrative chapters across the full song.\n\n"
        "## 2-Pass Architecture & Exact GLSL Contract (GLSL 330 core / WebGL2)\n"
        "The runtime prepends `phasenraum/v3/stdlib.glsl` and invokes your two entrypoints every frame:\n"
        "1. `vec4 renderBufferA(vec2 uv, vec2 p, float t)` (<= 85 non-empty lines):\n"
        "   - Renders into an RGBA16F ping-pong persistent feedback texture (`uBufferA`) at full resolution.\n"
        "   - Use it for real temporal physics/state: fluid/curl advection, Gray-Scott / Turing reaction-diffusion PDEs, "
        "phosphor/CRT decay trails, volumetric haze/light accumulation, or LiDAR scan trails.\n"
        "   - `uv` is in `[0,1]^2`, `p` is aspect-corrected centered coordinates `(uv - 0.5) * vec2(uRes.x/uRes.y, 1.0)`, "
        "`t = uTime`. Initialize cleanly when `uFrame < 1.5` and keep channels finite (clamp to `[0, 4]` or `[-4, 4]`).\n"
        "2. `vec3 renderImage(vec2 uv, vec2 p, float t)` (<= 165 non-empty lines):\n"
        "   - MUST sample `uBufferA` (or call `laplacianA`/`advectA`) so both passes are genuinely coupled.\n"
        "   - Returns final RGB color in `[0, 1]` (use `acesToneMap(...)` for filmic highlight rolloff).\n"
        "   - Do NOT declare `#version`, `void main()`, `uniform`, `in`, or `out` variables.\n\n"
        "## Exact Built-in Uniforms (already declared in stdlib.glsl)\n"
        "- Screen & Timing: `uRes` (vec2), `uTime`, `uSongTime`, `uSongProgress` (0..1), `uChapterProgress` (0..1), "
        "`uBeatPhase` (0..1), `uBarPhase` (0..1), `uFrame` (float)\n"
        "- Acoustic Envelopes (all 0..1): `uSub`, `uLowMid`, `uHighMid`, `uHigh`, `uEnergy`, `uKickEnv`, `uOnset`, "
        "`uHarmonic`, `uPercussive`, `uCentroid`, `uSectionEnergy`\n"
        "- Quintic-Hermite Blended Chapter Choreography (auto-interpolated across your `chapters`):\n"
        "  - Colors: `uBgColor`, `uColorA`, `uColorB`, `uColorC` (all vec3 in 0..1)\n"
        "  - Scalars: `uIntensity`, `uDensity`, `uSpeed`, `uScale`, `uMorph`, `uContrast`, `uGlow`, `uReactivity`, `uFeedback`, `uCameraZ`\n"
        "- Live Interactive Performance Sliders (use literal names, NEVER index arrays): `uP0`, `uP1`, `uP2`, `uP3`, `uP4`\n"
        "- Persistent Textures: `sampler2D uBufferA`, `sampler2D uPrevImage`\n\n"
        "## Exact Built-in Stdlib Helpers (already defined in stdlib.glsl)\n"
        "- Constants: `PI`, `TAU`\n"
        "- Noise & Flow: `hash12(vec2)`, `hash22(vec2)`, `hash33(vec3)`, `vnoise(vec2)`, `fbm(vec2 p, int oct)`, "
        "`ridgedFbm(vec2 p, int oct)`, `curlFlow(vec2 p, float t)`, `voronoi(vec2 p)` -> `vec2(minDist, cellEdgeDist)`\n"
        "- 3D SDFs & Transforms: `rot2D(float a)`, `sdSphere(vec3 p, float r)`, `sdBox(vec3 p, vec3 b)`, "
        "`sdTorus(vec3 p, vec2 t)`, `sdCylinder(vec3 p, float h, float r)`, `sdOctahedron(vec3 p, float s)`, "
        "`smin(float a, float b, float k)`, `opRepLim(vec3 p, float s, vec3 lim)`\n"
        "- 2D Optics & Color: `sdSegment(vec2 p, vec2 a, vec2 b)`, `glowLine(vec2 p, vec2 a, vec2 b, float width, float sharpness)`, "
        "`dropletLens(vec2 p, vec2 center, float radius)` -> `vec2(dome, rim)`, `micaGlint(vec2 p, vec3 normal, float t, float density)`, "
        "`paletteCos(float t, vec3 a, vec3 b, vec3 c, vec3 d)`, `acesToneMap(vec3 x)`\n"
        "- Buffer A PDE/Advection: `laplacianA(vec2 uv)`, `advectA(vec2 uv, vec2 vel)`\n\n"
        "## Strict Hard Gate Rules (AST & GPU Sandbox)\n"
        "- Use GLSL 330 core `texture(...)` ONLY (NEVER legacy `texture2D(...)`, which fails compilation). Keep all floats "
        "explicitly typed (`1.0`, not `1`, in `mix`/`pow`/vector arithmetic) and avoid undefined `smoothstep(a, b, x)` where `a >= b`.\n"
        "- Every `for` loop MUST have a constant integer bound <= 48 (hard gate <= 64). Never use `while`, `do`, or `discard`.\n"
        "- Every declared `params[i]` (`i = 0..4`) MUST have a `name` starting with `p` (regex `^p[A-Za-z0-9_]{1,31}$`, e.g., `pTurbulence`) "
        "and MUST be referenced in `buffer_a_glsl` or `image_glsl` by its exact literal uniform name `uP0`, `uP1`, `uP2`, `uP3`, `uP4` "
        "(NEVER custom names like `uPDrive` or `uPWarp`, which are undeclared).\n"
        "- `buffer_a_glsl` + `image_glsl` MUST couple to >= 2 acoustic uniforms (e.g. `uKickEnv`, `uOnset`, `uSub`, `uEnergy`).\n"
        "- Chapters MUST span `t_start=0.0` to `t_end=duration_sec` and evolve visibly in both `palette` (`bg`, `a`, `b`, `c`) "
        "and `params` (`intensity`, `density`, `speed`, `scale`, `morph`, `contrast`, `glow`, `reactivity`, `feedback`, `camera_z`).\n"
        "- Output ONLY valid JSON inside a single ```json ... ``` fence matching this EXACT schema:\n"
        "```json\n"
        "{\n"
        '  "meta": {"title": "2-6 Word Title", "style_id": "<exact requested style_id>", "director_vision": "...", "mood_arc": "...", "bpm": 124.0, "duration_sec": 180.0},\n'
        '  "params": [\n'
        '    {"name": "pDrive", "min": 0.2, "max": 2.0, "default": 1.0},\n'
        '    {"name": "pScale", "min": 0.4, "max": 2.4, "default": 1.1},\n'
        '    {"name": "pGlow", "min": 0.1, "max": 1.8, "default": 0.8},\n'
        '    {"name": "pWarp", "min": 0.1, "max": 2.0, "default": 0.9}\n'
        "  ],\n"
        '  "chapters": [\n'
        "    {\n"
        '      "name": "Intro", "t_start": 0.0, "t_end": 32.0, "director_note": "...",\n'
        '      "palette": {"bg": [0.02, 0.02, 0.03], "a": [0.25, 0.32, 0.44], "b": [0.75, 0.45, 0.22], "c": [0.95, 0.96, 1.0]},\n'
        '      "params": {"intensity": 0.75, "density": 0.7, "speed": 0.6, "scale": 1.1, "morph": 0.3, "contrast": 1.1, "glow": 0.5, "reactivity": 0.9, "feedback": 0.86, "camera_z": 0.0}\n'
        "    }\n"
        "  ],\n"
        '  "buffer_a_glsl": "vec4 renderBufferA(vec2 uv, vec2 p, float t) { ... }",\n'
        '  "image_glsl": "vec3 renderImage(vec2 uv, vec2 p, float t) { ... }"\n'
        "}\n"
        "```\n\n"
        "## High-Craft Artistic & Beat-Sync Principles (How You Are Judged)\n"
        "1. **Multiplicative Beat-Sync & Kinetic Punch**: Visual craft and beat-sync are coupled multiplicatively! "
        "Static pretty frames get heavily penalized! Make `uKickEnv`, `uOnset`, and `uSub` drive crisp, physical, "
        "beat-locked structural motion (advection impulses, SDF displacement/extrusion, spotlight/laser flares, PDE feed "
        "pulses, or trace deflections) so consecutive drop frames pulse visibly on kick spikes and settle on silence.\n"
        "2. **True Style Fidelity**: Honor the requested visual style's exact geometry, physical mechanism, and optical "
        "signature. Never fall back to generic rainbow swirls or flat noise.\n"
        "3. **Chiaroscuro Discipline & Narrative Arc**: Maintain rich dark negative space (low shadow floor, never washed-out "
        "gray fog) with crisp specular/emissive highlights, and evolve `uBgColor`/`uColorA`/`uColorB`/`uColorC` + chapter "
        "choreography dramatically from Intro -> Build -> Drop -> Breakdown -> Peak -> Outro."
    )


def build_v3_turn1_prompt(profile: V3SongProfile, style_id: str) -> str:
    spec = V3_STYLES[style_id]
    song_text = format_v3_profile_for_prompt(profile)
    return (
        f"## TARGET VISUAL STYLE: `{spec.id}` — {spec.name}\n"
        f"- Director Brief: {spec.director_brief}\n"
        f"- Aesthetic Positives: {'; '.join(spec.siglip_pos_prompts)}\n"
        f"- Anti-Patterns to Avoid: {'; '.join(spec.siglip_neg_prompts)}\n\n"
        f"## SONG ACOUSTIC SCORE SHEET & CLAP TIMBRE PROFILE\n"
        f"{song_text}\n\n"
        "The attached image is the 3-panel acoustic score sheet: (Top) full-song Mel spectrogram with chapter boundaries, "
        "(Middle) harmonic vs percussive energy arc and sub/brightness envelopes, (Bottom) zoomed 4-second Drop "
        "chromagram with kick/onset transient spikes.\n\n"
        f"Author the complete 2-pass PHASENRAUM v3 JSON visual program for style `{spec.id}` tailored to "
        f"`{profile.title}` ({profile.genre}, {profile.bpm:.1f} BPM, key {profile.key_estimate}, duration {profile.duration_sec:.1f}s). "
        f"Align your 4-6 `chapters` to the song's chapters from `0.0` to `{profile.duration_sec:.1f}` with contrasting "
        "palettes and choreography parameters, and make `uKickEnv`/`uOnset`/`uSub` visibly punch every beat."
    )


def build_v3_turn2_prompt(
    style_id: str,
    sandbox_res: V3SandboxResult,
    craft_metrics: dict[str, Any] | None,
    reward_summary: dict[str, float] | None,
) -> str:
    spec = V3_STYLES[style_id]
    lines: list[str] = [
        f"## TURN-1 RENDER VERIFICATION & DIAGNOSTICS (`{spec.id}` — {spec.name})",
    ]
    if not sandbox_res.ok:
        lines.append("STATUS: FAILED HARD GATE — fix EVERY error below completely.")
        if sandbox_res.ast_gate and sandbox_res.ast_gate.reasons:
            lines.append("AST Gate Errors:")
            for e in sandbox_res.ast_gate.reasons[:6]:
                lines.append(f"  - {e}")
        if sandbox_res.error:
            lines.append(f"Compile / Runtime Error:\n  {sandbox_res.error[:900]}")
        if sandbox_res.telemetry and sandbox_res.telemetry.reasons:
            lines.append("Telemetry Hard-Gate Errors:")
            for e in sandbox_res.telemetry.reasons[:6]:
                lines.append(f"  - {e}")
        lines.append(
            "\nInspect the error, fix all JSON schema / uniform / GLSL / loop issues, and output the complete corrected JSON program."
        )
        return "\n".join(lines)

    tel = sandbox_res.telemetry
    if tel is not None:
        lines.append(
            f"STATUS: COMPILED & PASSED HARD GATE ({sandbox_res.elapsed_ms:.0f}ms) | "
            f"micro_sync={tel.micro_sync_score:.3f} (xcorr={tel.best_band_xcorr:+.3f} on {tel.best_band_name}, "
            f"cf_mult={tel.counterfactual_multiplier:.2f}, silent_diff={tel.silent_l1_diff:.3f}, "
            f"swapped_diff={tel.swapped_l1_diff:.3f}) | "
            f"macro_arc={tel.macro_arc_score:.3f} (corr={tel.macro_arc_corr:+.3f}, ch_l1={tel.mean_inter_chapter_l1:.3f}) | "
            f"continuity={tel.continuity_score:.3f} (strobe={tel.strobe_ratio:.3f}) | "
            f"param_edit={tel.param_edit_score:.3f} | bufA_act={tel.buffer_a_activity:.3f}"
        )
    if craft_metrics:
        lines.append(
            f"VISUAL CRAFT: total={craft_metrics.get('visual_craft_score', 0.0):.3f} | "
            f"style_spec={craft_metrics.get('r_style_spec', 0.0):.3f} "
            f"(margin={craft_metrics.get('style_margin', 0.0):+.3f}) | "
            f"text_align={craft_metrics.get('r_text_style', 0.0):.3f} | "
            f"chiaroscuro={craft_metrics.get('r_chiaroscuro', 0.0):.3f} | "
            f"palette_arc={craft_metrics.get('r_palette_arc', 0.0):.3f} | "
            f"chapter_div={craft_metrics.get('chapter_diversity', 0.0):.3f}"
        )
    if reward_summary:
        lines.append(
            f"MULTIPLICATIVE GATES: sync_gate={reward_summary.get('sync_gate', 1.0):.2f} | "
            f"craft_gate={reward_summary.get('craft_gate', 1.0):.2f}"
        )

    advice: list[str] = []
    if tel is not None:
        if tel.micro_sync_score < 0.55:
            advice.append(
                "BEAT-SYNC BOTTLENECK: Inspect the attached 4x2 Drop Motion Strip (`motion_strip.png`). Consecutive frames "
                "need much stronger, cleaner response to the red KICK bar! Directly modulate physical displacement, "
                "specular/emissive flare, advection impulse, or beam aperture with `uKickEnv` and `uOnset` (and reduce "
                "autonomous `uTime`-only wobble when audio is quiet)."
            )
        if tel.counterfactual_multiplier < 0.85:
            advice.append(
                "AUDIO COUNTERFACTUAL GAP: Silent or swapped audio produces too similar an output "
                f"(silent_diff={tel.silent_l1_diff:.3f}, swapped_diff={tel.swapped_l1_diff:.3f}). "
                "Make `uKickEnv`, `uSub`, `uEnergy`, `uOnset`, and `uHigh` drive core forms, luminance, and Buffer A injection."
            )
        if tel.macro_arc_score < 0.65:
            advice.append(
                "MACRO SONG ARC: Chapter energy and visual density do not track Intro -> Drop -> Breakdown -> Peak strongly "
                "enough. Increase `intensity`, `glow`, and palette contrast during Drop/Peak and pull them back during Intro/Breakdown."
            )
        if tel.param_edit_score < 0.70:
            advice.append(
                f"SLIDER SENSITIVITY: Weak `uP0..uP{len(tel.param_l1_diffs)-1}` visual impact ({[round(x, 3) for x in tel.param_l1_diffs]}). "
                "Wire every `uP*` parameter directly into major geometry scale, simulation speed/feedback, warp, or lighting."
            )
        if tel.buffer_a_activity < 0.08:
            advice.append(
                "BUFFER A UNDERUSED: `renderBufferA` shows weak temporal state activity. Add real ping-pong advection, "
                "reaction-diffusion, or persistent trail accumulation sampled prominently in `renderImage`."
            )

    if craft_metrics:
        if craft_metrics.get("r_style_spec", 1.0) < 0.55 or craft_metrics.get("r_text_style", 1.0) < 0.55:
            advice.append(
                f"STYLE FIDELITY: Sharpen the unmistakable visual signature of `{spec.name}` ({spec.director_brief})."
            )
        if craft_metrics.get("r_chiaroscuro", 1.0) < 0.65:
            advice.append(
                "CHIAROSCURO: Deepen dark negative space (`uBgColor` near black) and sculpt crisp highlights with `acesToneMap`."
            )
        if craft_metrics.get("chapter_diversity", 1.0) < 0.55 or craft_metrics.get("r_palette_arc", 1.0) < 0.55:
            advice.append(
                "PALETTE & CHAPTER ARC: Differentiate `palette` (`bg`, `a`, `b`, `c`) and choreography params across "
                "all 6 chapters so `arc_sheet.png` tells a compelling visual story."
            )

    if not advice:
        advice.append(
            "Turn-1 passed every metric cleanly! Push craft and rhythm even further: sharpen physical micro-detail, "
            "tighten beat-locked kinetic punch in the Drop motion strip, and widen the chapter palette/composition arc."
        )

    lines.append("\n### Priority Refinements (inspect attached `arc_sheet.png`, `motion_strip.png`, and `diagnostic.png`):")
    for item in advice:
        lines.append(f"- {item}")
    lines.append("\nOutput ONE complete, improved 2-pass JSON program inside ```json ... ```.")
    return "\n".join(lines)
