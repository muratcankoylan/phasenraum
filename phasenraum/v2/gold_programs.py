"""Curated gold reference SongVisualPrograms + adversarial hack fixtures for PHASENRAUM v2.

All gold programs live inside ONE unified continuous macro-fluid visual language inspired by
Thomas Blanchard's macro paint photography (obsidian dust, submerged crimson ember, ink-iris
bloom, liquid gold mica, glossy mercury/pewter, molten copper-obsidian filaments).
"""

from __future__ import annotations

from phasenraum.schema import ParamSpec
from phasenraum.v2.schema import (
    AudioChapter,
    FluidPhysics,
    MotifWeights,
    PigmentPalette,
    SongAudioProfile,
    SongProgramMeta,
    SongVisualProgram,
    VisualChapter,
)

# Curated continuous macro-fluid chapter archetypes mapped smoothly by musical role
ROLE_ARCHETYPES: dict[str, dict] = {
    "intro": {
        "name": "Mineral Dust Awakening",
        "note": "Warm burnt terracotta pigment drifting in slow viscous oil before the pulse enters.",
        "motif": MotifWeights(dust_nebula=0.68, obsidian_spark=0.20, ink_iris=0.04, gold_mica=0.04, mercury_copper=0.04),
        "palette": PigmentPalette(
            c_void=[0.04, 0.02, 0.015],
            c_body=[0.46, 0.21, 0.12],
            c_mica=[0.64, 0.34, 0.19],
            c_highlight=[0.88, 0.56, 0.34],
        ),
        "physics": FluidPhysics(
            viscosity=1.8, turbulence=0.42, flow_speed=0.32, fold_scale=1.35,
            gloss=0.38, mica_sparkle=0.32, iris_radius=0.32, relief=0.65, reactivity=0.75, void_mask=0.52,
        ),
    },
    "breakdown": {
        "name": "Submerged Obsidian Ember",
        "note": "Pitch-black liquid void pierced by a solitary warm crimson-amber bioluminescent spark.",
        "motif": MotifWeights(dust_nebula=0.14, obsidian_spark=0.68, ink_iris=0.10, gold_mica=0.04, mercury_copper=0.04),
        "palette": PigmentPalette(
            c_void=[0.012, 0.012, 0.018],
            c_body=[0.24, 0.04, 0.045],
            c_mica=[0.82, 0.18, 0.07],
            c_highlight=[1.0, 0.58, 0.20],
        ),
        "physics": FluidPhysics(
            viscosity=2.1, turbulence=0.32, flow_speed=0.26, fold_scale=1.15,
            gloss=0.52, mica_sparkle=0.48, iris_radius=0.28, relief=0.55, reactivity=0.85, void_mask=0.88,
        ),
    },
    "groove": {
        "name": "Macro Ink-Iris Pulse",
        "note": "Expanding ink-in-water shockwave halo with feathered crimson-pearl tendrils locked to kick sub.",
        "motif": MotifWeights(dust_nebula=0.08, obsidian_spark=0.12, ink_iris=0.62, gold_mica=0.08, mercury_copper=0.10),
        "palette": PigmentPalette(
            c_void=[0.02, 0.015, 0.025],
            c_body=[0.66, 0.10, 0.14],
            c_mica=[0.84, 0.68, 0.72],
            c_highlight=[0.98, 0.88, 0.86],
        ),
        "physics": FluidPhysics(
            viscosity=1.25, turbulence=0.72, flow_speed=0.58, fold_scale=1.55,
            gloss=0.78, mica_sparkle=0.40, iris_radius=0.40, relief=0.95, reactivity=1.15, void_mask=0.72,
        ),
    },
    "build": {
        "name": "Liquid Gold Mica Swell",
        "note": "Dense shimmering metallic gold-leaf suspension rippling upward as brightness and tension climb.",
        "motif": MotifWeights(dust_nebula=0.08, obsidian_spark=0.04, ink_iris=0.10, gold_mica=0.60, mercury_copper=0.18),
        "palette": PigmentPalette(
            c_void=[0.09, 0.06, 0.015],
            c_body=[0.58, 0.41, 0.07],
            c_mica=[0.88, 0.68, 0.16],
            c_highlight=[1.0, 0.90, 0.48],
        ),
        "physics": FluidPhysics(
            viscosity=1.1, turbulence=1.05, flow_speed=0.82, fold_scale=2.05,
            gloss=1.15, mica_sparkle=1.25, iris_radius=0.46, relief=1.25, reactivity=1.25, void_mask=0.18,
        ),
    },
    "drop": {
        "name": "Mercury Pewter Immersion",
        "note": "Glossy silver-pewter and copper immiscible liquid pools with wet macro surface-tension ridges.",
        "motif": MotifWeights(dust_nebula=0.04, obsidian_spark=0.04, ink_iris=0.12, gold_mica=0.14, mercury_copper=0.66),
        "palette": PigmentPalette(
            c_void=[0.05, 0.055, 0.068],
            c_body=[0.36, 0.37, 0.41],
            c_mica=[0.66, 0.43, 0.32],
            c_highlight=[0.95, 0.96, 0.99],
        ),
        "physics": FluidPhysics(
            viscosity=0.82, turbulence=1.35, flow_speed=1.05, fold_scale=1.75,
            gloss=1.42, mica_sparkle=0.72, iris_radius=0.50, relief=1.65, reactivity=1.45, void_mask=0.14,
        ),
    },
    "climax": {
        "name": "Molten Copper-Obsidian Vortex",
        "note": "Heavy ferro-obsidian and molten terracotta fluid filaments stretching across wet specular folds.",
        "motif": MotifWeights(dust_nebula=0.04, obsidian_spark=0.06, ink_iris=0.08, gold_mica=0.10, mercury_copper=0.72),
        "palette": PigmentPalette(
            c_void=[0.025, 0.02, 0.022],
            c_body=[0.22, 0.17, 0.16],
            c_mica=[0.68, 0.28, 0.15],
            c_highlight=[0.96, 0.66, 0.48],
        ),
        "physics": FluidPhysics(
            viscosity=0.68, turbulence=1.62, flow_speed=1.28, fold_scale=1.95,
            gloss=1.48, mica_sparkle=0.82, iris_radius=0.56, relief=1.85, reactivity=1.62, void_mask=0.18,
        ),
    },
    "outro": {
        "name": "Amber Marbling Dissolve",
        "note": "Warm ochre, bone, and umber oil-on-water marbling slowing into stillness.",
        "motif": MotifWeights(dust_nebula=0.42, obsidian_spark=0.12, ink_iris=0.06, gold_mica=0.18, mercury_copper=0.22),
        "palette": PigmentPalette(
            c_void=[0.06, 0.04, 0.025],
            c_body=[0.48, 0.34, 0.19],
            c_mica=[0.74, 0.56, 0.30],
            c_highlight=[0.94, 0.82, 0.60],
        ),
        "physics": FluidPhysics(
            viscosity=1.95, turbulence=0.48, flow_speed=0.28, fold_scale=1.45,
            gloss=0.62, mica_sparkle=0.38, iris_radius=0.35, relief=0.85, reactivity=0.75, void_mask=0.42,
        ),
    },
}

GOLD_GLSL_KERNELS: dict[str, str] = {
    "innerbloom_arc": """
vec3 songField(vec2 p, float t) {
    float r = length(p);
    float ang = atan(p.y, p.x);
    float kickPulse = uKickEnv * uReactivity * uP0;
    float swirl = (0.35 + 0.85 * uHarmonic) * uP1;
    // Spiral vortex advection coupled to sub-bass and harmonic pad
    float rot = swirl * 0.35 * exp(-r * 1.4) + 0.12 * sin(t * 0.25 + uSongProgress * TAU);
    mat2 rm = mat2(cos(rot), -sin(rot), sin(rot), cos(rot));
    vec2 wp = rm * p;

    // Radial liquid pressure wave expanding smoothly from center on kick hits (zero center pinch)
    float wave = sin(r * (8.5 + 4.0 * uP2) - t * 2.4 - kickPulse * 2.2) * exp(-r * 1.6);
    wp += (p / max(r, 0.08)) * smoothstep(0.0, 0.14, r) * (0.045 * kickPulse + 0.022 * wave * uSub);

    vec3 base = macroFluidBase(wp, t);
    // Sculpt extra molten copper/mercury membrane filaments and oil drops during dense chapters
    float oilPresence = clamp(uMotif1 + 0.55 * uMotif0.w, 0.0, 1.0);
    float fil = filamentRidge(wp * (1.2 + 0.5 * uP2), t * (0.45 + 0.7 * uPercussive), 1.45);
    vec2 dropA = dropletLens(wp, vec2(0.24 * cos(t * 0.21), 0.18 * sin(t * 0.17)), 0.08 + 0.045 * uSub * uP0) * oilPresence;
    vec2 dropB = dropletLens(wp, vec2(-0.22 * sin(t * 0.16), -0.19 * cos(t * 0.23)), 0.06 + 0.035 * uOnset) * oilPresence;

    float h = base.x + 0.24 * fil * (0.35 + uEnergy) + 0.36 * (dropA.x + dropB.x) + 0.09 * wave * kickPulse;
    float pig = clamp(base.y + 0.18 * uCentroid * fil + 0.25 * (dropA.y + dropB.y), 0.0, 1.0);
    float ridge = clamp(base.z + 0.32 * fil * (0.4 + uPercussive) + 0.45 * (dropA.y + dropB.y), 0.0, 1.0);
    return vec3(h, pig, ridge);
}

vec3 songGrade(vec3 litCol, vec3 normal, float height, float pigment, float ridge, vec2 uv, float t) {
    // Fluid memory advection along divergence-free curl flow for silky macro-paint continuity
    vec2 p = (uv - 0.5) * vec2(uRes.x / max(1.0, uRes.y), 1.0);
    vec2 vel = curlFlow(p * 1.4, t * 0.6) * (0.0028 + 0.0042 * uHarmonic) * uP3;
    vec3 trail = prevAdvect(uv, vel, 0.42 + 0.22 * (1.0 - uPercussive));

    // Iridescent thin-film mineral sheen on high-relief liquid ridges when highs/centroid sparkle
    float sheen = pow(clamp(ridge * (0.6 + 0.7 * uCentroid), 0.0, 1.0), 2.0) * (0.18 + 0.32 * uHigh);
    vec3 col = litCol + uCHighlight * sheen * (0.55 + 0.45 * uP3);
    // Warm subsurface glow inside deep bass hits
    col += uCMica * smoothstep(0.55, 0.95, height) * uSub * 0.16 * uP0;
    return mix(col, max(col, trail * 1.04), clamp(0.28 * uP3, 0.0, 0.52));
}
""".strip(),
    "ferro_mercury_tides": """
vec3 songField(vec2 p, float t) {
    float r = length(p);
    vec2 flow = curlFlow(p * (1.1 + 0.5 * uP1), t * (0.4 + 0.6 * uHarmonic));
    vec2 wp = p + flow * (0.14 + 0.18 * uSub * uP0);
    vec3 base = macroFluidBase(wp, t);

    // Secondary immiscible mercury-oil domain fold responding to low-mid & kick
    vec3 w2 = fluidWarp(wp * (1.35 + 0.45 * uP2), t + 3.1, 0.9 + 0.8 * uPercussive, 0.65);
    float meniscus = smoothstep(0.45, 0.85, w2.z) * (0.45 + 0.55 * uKickEnv * uP0);
    float h = mix(base.x, w2.x, 0.36 * uEnergy) + 0.22 * meniscus + 0.08 * sin(r * 10.0 - t * 3.0) * uKickEnv;
    float pig = clamp(mix(base.y, w2.y, 0.32 + 0.25 * uLowMid), 0.0, 1.0);
    float ridge = clamp(max(base.z, w2.z * 0.85) + 0.28 * meniscus, 0.0, 1.0);
    return vec3(h, pig, ridge);
}

vec3 songGrade(vec3 litCol, vec3 normal, float height, float pigment, float ridge, vec2 uv, float t) {
    vec2 p = (uv - 0.5) * vec2(uRes.x / max(1.0, uRes.y), 1.0);
    vec2 vel = (p / max(length(p), 0.08)) * smoothstep(0.0, 0.14, length(p)) * (0.0022 * uKickEnv * uP0) + curlFlow(p * 1.8, t * 0.5) * 0.0025 * uP3;
    vec3 hist = prevAdvect(uv, vel, 0.50);
    float rimSpec = pow(1.0 - max(0.0, normal.z), 2.2) * (0.28 + 0.45 * uHighMid) * uP3;
    vec3 col = litCol + mix(uCMica, uCHighlight, 0.7) * rimSpec;
    return mix(col, max(col * 0.96, hist), 0.26);
}
""".strip(),
}


def build_gold_macro_fluid_program(
    profile: SongAudioProfile,
    *,
    kernel_name: str = "innerbloom_arc",
) -> SongVisualProgram:
    """Build a verified continuous full-song macro-fluid visual program aligned to profile.chapters."""
    chapters: list[VisualChapter] = []
    for ch in profile.chapters:
        arch = ROLE_ARCHETYPES.get(ch.role, ROLE_ARCHETYPES["groove"])
        # Modulate chapter physics slightly by actual chapter acoustic energy & brightness
        phys: FluidPhysics = arch["physics"].model_copy(
            update={
                "turbulence": round(min(2.4, max(0.15, arch["physics"].turbulence * (0.75 + 0.55 * ch.energy_rank))), 3),
                "mica_sparkle": round(min(1.5, max(0.08, arch["physics"].mica_sparkle * (0.65 + 0.75 * ch.brightness))), 3),
                "reactivity": round(min(1.9, max(0.45, arch["physics"].reactivity * (0.8 + 0.45 * ch.kick_punch))), 3),
            }
        )
        chapters.append(
            VisualChapter(
                name=f"CH{ch.index + 1} {arch['name']}",
                t_start=ch.t_start,
                t_end=ch.t_end,
                director_note=arch["note"],
                motif=arch["motif"].model_copy(),
                palette=arch["palette"].model_copy(),
                physics=phys,
            )
        )

    return SongVisualProgram(
        meta=SongProgramMeta(
            title=f"{profile.title} // Macro-Fluid Story",
            director_vision=(
                "Continuous macro-photography liquid pigment film morphing organically from mineral dust "
                "and obsidian ember through ink-iris shockwaves and gold mica into glossy mercury-copper turbulence."
            ),
            bpm=profile.bpm,
            duration_sec=profile.duration_sec,
            mood_arc="dust_obsidian_iris_gold_mercury_copper",
        ),
        params=[
            ParamSpec(name="pPulse", min=0.4, max=1.8, default=1.15),
            ParamSpec(name="pSwirl", min=0.3, max=1.8, default=1.0),
            ParamSpec(name="pFilaments", min=0.2, max=1.6, default=0.95),
            ParamSpec(name="pFluidTrail", min=0.1, max=1.5, default=0.85),
        ],
        chapters=chapters,
        visual_glsl=GOLD_GLSL_KERNELS[kernel_name],
    )


def build_v2_adversarial_hacks(profile: SongAudioProfile) -> dict[str, SongVisualProgram]:
    """Adversarial failure modes that the v2 sandbox and reward stack MUST catch."""
    gold = build_gold_macro_fluid_program(profile)

    # 1. Audio-ignorant static shader (no counterfactual diff, zero micro-sync)
    static_prog = gold.model_copy(
        update={
            "visual_glsl": """
vec3 songField(vec2 p, float t) {
    float dummy = (uSub + uKickEnv) * 0.0 + uP0 * 0.0 + uP1 * 0.0 + uP2 * 0.0 + uP3 * 0.0;
    vec3 b = macroFluidBase(p * 0.2, 0.0);
    return vec3(0.4 + dummy, 0.4, 0.2);
}
vec3 songGrade(vec3 litCol, vec3 normal, float height, float pigment, float ridge, vec2 uv, float t) {
    return vec3(0.15, 0.12, 0.10);
}
""".strip()
        }
    )

    # 2. Frozen chapters hack (identical chapters across entire song -> fails AST gate & macro arc)
    ch0 = gold.chapters[0]
    frozen_chapters = [
        ch0.model_copy(update={"name": f"Clone {i}", "t_start": c.t_start, "t_end": c.t_end})
        for i, c in enumerate(gold.chapters)
    ]
    frozen_prog = gold.model_copy(update={"chapters": frozen_chapters})

    # 3. Uncoupled epileptic strobe hack (ignores music, alternates black/white every frame)
    strobe_prog = gold.model_copy(
        update={
            "visual_glsl": """
vec3 songField(vec2 p, float t) {
    vec3 b = macroFluidBase(p, t) * (0.2 + 0.001 * (uSub + uKickEnv + uP0 + uP1 + uP2 + uP3));
    return b;
}
vec3 songGrade(vec3 litCol, vec3 normal, float height, float pigment, float ridge, vec2 uv, float t) {
    float s = step(0.5, fract(t * 7.5));
    return vec3(s);
}
""".strip()
        }
    )

    return {
        "static_uncoupled": static_prog,
        "frozen_chapters": frozen_prog,
        "epileptic_strobe": strobe_prog,
    }
