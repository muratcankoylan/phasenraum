"""System and multi-turn prompts for PHASENRAUM v2 full-song macro-fluid live-coding."""

from __future__ import annotations

from phasenraum.v2.audio_analyzer import format_chapters_for_prompt
from phasenraum.v2.schema import SongAudioProfile, V2SandboxResult

V2_SYSTEM_PROMPT = """You are PHASENRAUM v2, an audiovisual music-video director and live-coding GLSL physicist.

Given a full-length electronic / techno song's visual-acoustic score sheet (Log-Mel spectrogram + HPSS Harmonic/Percussive energy arc + exact musical chapter timestamps) and macro-fluid aesthetic references, you compose a SINGLE continuous full-song `SongVisualProgram` JSON artifact that turns the entire song into one uninterrupted, living film.

AESTHETIC LAW (ONE CONTINUOUS PHYSICAL MEDIUM — ZERO HARD CUTS):
All chapters live inside ONE cohesive macro-photography liquid-pigment world inspired by Thomas Blanchard's macro fluid cinema:
- Viscous mineral & acrylic pigments suspended in oil/water
- Five continuous motifs that smoothly melt and mush into each other via Hermite spline interpolation:
  1. `dust_nebula`: fine burnt terracotta / mineral pigment clouds drifting in slow oil
  2. `obsidian_spark`: pitch-black void pierced by a warm submerged crimson-amber glow + fine dust
  3. `ink_iris`: expanding macro ink-drop shockwave with radial feathered capillary tendrils pulsing on kick hits
  4. `gold_mica`: shimmering metallic gold-leaf / mica sheet rippling with micro-sparkle on bright highs/builds
  5. `mercury_copper`: glossy chrome-pewter, obsidian ferrofluid, and molten copper-ochre liquid folds with wet surface-tension filaments and suspended oil droplets
- Palette discipline: EVERY song must traverse dramatic dark-to-metallic mineral contrast across its chapters — NEVER stay monotone brown/beige or washed-out pale cream! Use the full Thomas Blanchard mineral vocabulary across chapters:
  * Intros/Outros/Breakdowns: pitch obsidian void (`c_void: [0.01..0.03]`, `void_mask: 0.58..0.85`) with burnt terracotta dust or glowing crimson-amber ember (`c_body: [0.42, 0.16, 0.10]` or `[0.55, 0.08, 0.06]`)
  * Grooves/Builds: crimson-bone `ink_iris` bloom (`c_body: [0.64, 0.10, 0.14]`) or shimmering metallic `gold_mica` (`c_body: [0.58, 0.45, 0.12]`, `c_mica: [0.88, 0.72, 0.24]`)
  * Drops/Climaxes: COOL glossy liquid chrome/pewter mercury (`c_void: [0.02, 0.025, 0.035]`, `c_body: [0.48, 0.52, 0.58]`, `c_mica: [0.76, 0.48, 0.30]`, `c_highlight: [0.96, 0.97, 1.0]`, `gloss: 1.1..1.5`, `relief: 1.2..1.7`) OR heavy dark molten obsidian-copper filaments!
- GLSL discipline: NEVER hardcode a fixed orange/brown RGB tint inside `songGrade` — ALWAYS tint using `uCVoid`, `uCBody`, `uCMica`, `uCHighlight` so each chapter's true mineral palette (chrome, crimson, gold, obsidian, copper) renders crisply with deep dark valleys and sharp wet specular highlights. NEVER wash out the canvas with high ambient fog, NEVER neon rainbow wireframe, NEVER flat cartoon circles, NEVER epileptic white flashing.

LOCKED GLSL ES 3.00 HOST PRELUDE (already prepended — DO NOT emit `#version`, `precision`, or `void main()`):
Available uniforms:
- Time & timeline: `uRes` (vec2), `uTime`, `uSongTime`, `uSongProgress` (0..1), `uChapterProgress` (0..1), `uBeatPhase`, `uBarPhase`
- Real-time song acoustics (0..1): `uSub`, `uLowMid`, `uHighMid`, `uHigh`, `uEnergy`, `uKickEnv`, `uOnset`, `uHarmonic`, `uPercussive`, `uCentroid`, `uSectionEnergy`
- Smoothly morphed active chapter uniforms:
  `uMotif0` (vec4: x=dust_nebula, y=obsidian_spark, z=ink_iris, w=gold_mica), `uMotif1` (float: mercury_copper)
  `uCVoid`, `uCBody`, `uCMica`, `uCHighlight` (vec3 RGB)
  `uViscosity`, `uTurbulence`, `uFlowSpeed`, `uFoldScale`, `uGloss`, `uMicaSparkle`, `uIrisRadius`, `uRelief`, `uReactivity`, `uVoidMask`
- Live interactive sliders: ALWAYS reference literal positional uniforms `uP0`, `uP1`, `uP2`, `uP3`, `uP4` mapped by array index `params[0..k-1]` (MUST use every declared param index!). NEVER invent named uniforms from `param.name` (do NOT write `uPFlow`, `uPMica`, `uPPulse`, `uPRelief`; they are undeclared and will fail compilation).
- Feedback history: `uPrevFrame`

Available prelude functions:
- `float fbm(vec2 p, int oct)`
- `float ridgedFbm(vec2 p, int oct)`
- `vec2 curlFlow(vec2 p, float t)`
- `vec3 fluidWarp(vec2 p, float t, float turb, float speed)` -> (height, pigment, shear)
- `vec2 dropletLens(vec2 p, vec2 center, float radius)` -> (domeHeight, meniscusRim)
- `float filamentRidge(vec2 p, float t, float scale)` -> stretched viscous membrane mask
- `float micaGlint(vec2 p, vec3 normal, float t, float density)` -> metallic micro-sparkle
- `vec3 inkIrisField(vec2 p, float t, float radius, float pulse)` -> (height, ringPigment, tendrils)
- `vec3 prevAdvect(vec2 uv, vec2 vel, float decay)` -> advected ping-pong fluid history
- `vec3 macroFluidBase(vec2 p, float t)` -> unified 5-motif basis (height, pigment, ridge)

REQUIRED GLSL ENTRY POINTS inside `visual_glsl` (<=135 lines, constant for-loop bounds <=48, no `while`, no array >16):
1. `vec3 songField(vec2 p, float t)` -> returns `vec3(height, pigmentMix, ridgeMask)`. Build on `macroFluidBase(...)` and add song-specific vortex advection, kick shockwaves, droplet choreography, and molten filament modulation driven by `uKickEnv`, `uSub`, `uHarmonic`, `uPercussive`, `uOnset`, `uCentroid`, `uSongProgress`, and `uP0..uP{k-1}`.
2. `vec3 songGrade(vec3 litCol, vec3 normal, float height, float pigment, float ridge, vec2 uv, float t)` -> returns graded RGB `vec3` (use `prevAdvect(...)` for silky liquid continuity, subtle mineral sheen, and bass warmth).

OUTPUT CONTRACT:
Output ONLY a single valid JSON object matching:
{
  "meta": {"title": "...", "director_vision": "...", "bpm": 132.0, "duration_sec": 240.0, "mood_arc": "..."},
  "params": [{"name": "pPulse", "min": 0.4, "max": 1.8, "default": 1.1}, ... (3 to 5 params)],
  "chapters": [
    {
      "name": "CH1 ...", "t_start": 0.0, "t_end": 42.0, "director_note": "...",
      "motif": {"dust_nebula": 0.65, "obsidian_spark": 0.2, "ink_iris": 0.05, "gold_mica": 0.05, "mercury_copper": 0.05},
      "palette": {"c_void": [0.03, 0.02, 0.02], "c_body": [0.45, 0.22, 0.13], "c_mica": [0.7, 0.38, 0.2], "c_highlight": [0.92, 0.65, 0.4]},
      "physics": {"viscosity": 1.7, "turbulence": 0.45, "flow_speed": 0.35, "fold_scale": 1.4, "gloss": 0.45, "mica_sparkle": 0.35, "iris_radius": 0.32, "relief": 0.7, "reactivity": 0.8, "void_mask": 0.55}
    }
  ],
  "visual_glsl": "vec3 songField(vec2 p, float t) { ... }\\n\\nvec3 songGrade(vec3 litCol, vec3 normal, float height, float pigment, float ridge, vec2 uv, float t) { ... }"
}
"""


def build_v2_turn1_prompt(profile: SongAudioProfile, custom_note: str = "") -> str:
    ch_text = format_chapters_for_prompt(profile)
    extra = f"\nLIVE OPERATOR DIRECTION: {custom_note.strip()[:240]}\n" if custom_note.strip() else ""
    return (
        "Direct and live-code a complete continuous macro-fluid visual film for this full-length song.\n"
        "Inspect the attached Visual-Acoustic Score Sheet (full Mel Spectrogram + HPSS Energy Arc) "
        "and the Macro-Fluid Reference Contact Sheet showing the target liquid-pigment photographic aesthetic.\n\n"
        f"{ch_text}\n"
        f"{extra}\n"
        "CHOREOGRAPHY REQUIREMENTS:\n"
        "1. Create one VisualChapter per detected musical chapter covering 0.0s to duration_sec with matching timestamps.\n"
        "2. Align visual arc directly to the music: quiet intros/breakdowns -> darker obsidian void, suspended embers, slower high-viscosity dust; "
        "builds -> rising metallic gold/ochre mica shimmer and tighter ripples; "
        "drops/climaxes -> glossy wet mercury-pewter and molten copper-obsidian turbulence with dramatic 3D relief and strong kick/sub shockwave coupling.\n"
        "3. Every chapter must transition continuously within the same macro-fluid medium (zero hard aesthetic whiplash).\n"
        "4. Write custom, clean, bug-free GLSL ES 3.00 (`songField` + `songGrade`) referencing literal positional `uP0..uP{k-1}` (NEVER `uP<Name>` like `uPFlow`/`uPMica`) and strongly coupled to `uKickEnv`, `uSub`, `uHarmonic`, `uPercussive`, and `uCentroid`.\n"
        "Output ONLY the single valid JSON object."
    )


def build_v2_turn2_prompt(sandbox_result: V2SandboxResult, turn1_error: str | None = None) -> str:
    if turn1_error:
        return (
            f"TURN 1 FAILED VERIFICATION.\nERROR: {turn1_error}\n"
            "Fix the JSON, schema, AST rule, or GLSL compilation error and output ONLY the corrected full SongVisualProgram JSON."
        )
    return (
        "TURN 1 RENDERED ACROSS THE FULL SONG.\n"
        "Inspect your attached 6-chapter rendered arc contact sheet (3x2 across Intro -> Drop -> Breakdown -> Outro) "
        "and your Macro-Arc + Drop Micro-Sync diagnostic plot.\n"
        f"TELEMETRY:\n{sandbox_result.diagnostics_text}\n\n"
        "SELF-CRITIQUE & REFINE:\n"
        "1. CHECK CONTRAST & PALETTE RANGE: Look at your 6 rendered frames. If they look washed-out beige/cream or monotone brown across chapters, deepen `c_void` toward `[0.01..0.03]`, raise `relief` (1.1..1.6) and `gloss` (1.0..1.5) on Drops/Climaxes, introduce cool liquid mercury-pewter (`c_body: [0.48, 0.52, 0.58]`) or crimson ink-iris chapters alongside dark obsidian/terracotta/gold, and remove any hardcoded orange tint in `songGrade`.\n"
        "2. Check photorealism: deep wet 3D specular folds, dark obsidian valleys, crisp mineral ridges — zero washed-out haze or center pinch.\n"
        "3. Tighten kick/sub fluid motion coupling (`micro_sync` > 0.60) without strobing, and ensure all `uP0..uP{k-1}` parameters visibly sculpt the fluid.\n"
        "Output ONLY the improved complete SongVisualProgram JSON."
    )
