"""Hand-crafted 2-pass multi-style rule baselines and adversarial hacks for PHASENRAUM v3.

IMPORTANT HYGIENE RULE:
These deterministic baselines are STRICTLY independent benchmark opponents for blind
head-to-head judging. Their renders are NEVER added to the DINOv3+SigLIP2 aesthetic anchor bank.
"""

from __future__ import annotations

from phasenraum.schema import ParamSpec
from phasenraum.v3.schema import (
    V3ChapterPalette,
    V3ChapterParams,
    V3ProgramMeta,
    V3SongProfile,
    V3VisualChapter,
    V3VisualProgram,
)


def _style_chapters(profile: V3SongProfile, style_id: str) -> list[V3VisualChapter]:
    palettes_by_style: dict[str, dict[str, tuple[list[float], list[float], list[float], list[float]]]] = {
        "macro_fluid_mineral": {
            "intro": ([0.015, 0.012, 0.014], [0.42, 0.16, 0.10], [0.68, 0.36, 0.16], [0.92, 0.66, 0.42]),
            "build": ([0.02, 0.018, 0.014], [0.58, 0.44, 0.12], [0.88, 0.72, 0.24], [1.0, 0.94, 0.72]),
            "drop": ([0.015, 0.02, 0.028], [0.48, 0.54, 0.62], [0.76, 0.46, 0.26], [0.96, 0.98, 1.0]),
            "breakdown": ([0.012, 0.012, 0.016], [0.56, 0.10, 0.14], [0.80, 0.44, 0.24], [0.95, 0.78, 0.62]),
        },
        "brutalist_raymarch_arch": {
            "intro": ([0.018, 0.020, 0.024], [0.24, 0.26, 0.30], [0.55, 0.58, 0.62], [0.88, 0.90, 0.94]),
            "build": ([0.020, 0.022, 0.026], [0.34, 0.32, 0.29], [0.76, 0.56, 0.34], [0.98, 0.88, 0.74]),
            "drop": ([0.010, 0.014, 0.020], [0.44, 0.48, 0.54], [0.86, 0.34, 0.22], [0.98, 0.98, 1.0]),
            "breakdown": ([0.014, 0.016, 0.022], [0.22, 0.28, 0.36], [0.48, 0.60, 0.72], [0.86, 0.92, 0.98]),
        },
        "volumetric_laser_haze": {
            "intro": ([0.010, 0.014, 0.022], [0.16, 0.46, 0.64], [0.52, 0.78, 0.92], [0.90, 0.97, 1.0]),
            "build": ([0.014, 0.012, 0.018], [0.78, 0.42, 0.14], [0.95, 0.74, 0.26], [1.0, 0.96, 0.84]),
            "drop": ([0.008, 0.010, 0.014], [0.92, 0.16, 0.20], [0.96, 0.86, 0.78], [1.0, 0.98, 1.0]),
            "breakdown": ([0.010, 0.016, 0.024], [0.20, 0.58, 0.66], [0.46, 0.86, 0.92], [0.88, 0.98, 1.0]),
        },
        "reaction_diffusion_bio": {
            "intro": ([0.012, 0.018, 0.022], [0.16, 0.38, 0.44], [0.42, 0.76, 0.72], [0.82, 0.96, 0.94]),
            "build": ([0.016, 0.014, 0.012], [0.46, 0.36, 0.14], [0.82, 0.68, 0.28], [0.98, 0.94, 0.78]),
            "drop": ([0.010, 0.012, 0.018], [0.68, 0.18, 0.22], [0.88, 0.62, 0.36], [0.98, 0.96, 0.94]),
            "breakdown": ([0.010, 0.016, 0.026], [0.18, 0.30, 0.54], [0.44, 0.68, 0.90], [0.84, 0.94, 1.0]),
        },
        "lidar_topography_grid": {
            "intro": ([0.010, 0.016, 0.020], [0.16, 0.54, 0.60], [0.42, 0.84, 0.82], [0.88, 0.98, 0.98]),
            "build": ([0.012, 0.014, 0.018], [0.58, 0.52, 0.18], [0.92, 0.72, 0.24], [1.0, 0.96, 0.82]),
            "drop": ([0.008, 0.010, 0.014], [0.88, 0.22, 0.16], [0.96, 0.66, 0.24], [1.0, 0.96, 0.92]),
            "breakdown": ([0.010, 0.014, 0.022], [0.24, 0.44, 0.68], [0.64, 0.78, 0.92], [0.92, 0.97, 1.0]),
        },
        "analog_oscilloscope_crt": {
            "intro": ([0.012, 0.020, 0.016], [0.14, 0.68, 0.44], [0.42, 0.94, 0.66], [0.86, 1.0, 0.92]),
            "build": ([0.018, 0.016, 0.010], [0.76, 0.52, 0.14], [0.96, 0.78, 0.28], [1.0, 0.96, 0.82]),
            "drop": ([0.010, 0.018, 0.014], [0.22, 0.88, 0.52], [0.92, 0.96, 0.64], [0.98, 1.0, 0.96]),
            "breakdown": ([0.012, 0.016, 0.022], [0.34, 0.62, 0.84], [0.68, 0.86, 0.98], [0.94, 0.98, 1.0]),
        },
    }
    pmap = palettes_by_style[style_id]
    chapters: list[V3VisualChapter] = []
    for ch in profile.chapters:
        role = ch.role.lower()
        key = "drop" if role in ("drop", "climax") else ("build" if role in ("build", "groove") else ("breakdown" if role == "breakdown" else "intro"))
        bg, ca, cb, cc = pmap[key]
        e = ch.energy_mean
        chapters.append(
            V3VisualChapter(
                name=f"CH{ch.index + 1} {role.title()}",
                t_start=ch.t_start,
                t_end=ch.t_end,
                director_note=f"{style_id} {role} synced to energy={e:.2f}",
                palette=V3ChapterPalette(bg=bg, a=ca, b=cb, c=cc),
                params=V3ChapterParams(
                    intensity=round(0.55 + 0.95 * e, 2),
                    density=round(0.60 + 1.10 * e, 2),
                    speed=round(0.35 + 1.15 * e, 2),
                    scale=round(0.85 + 0.75 * (1.0 - e * 0.35), 2),
                    morph=round(0.20 + 0.85 * e, 2),
                    contrast=round(0.95 + 0.65 * e, 2),
                    glow=round(0.35 + 0.85 * e, 2),
                    reactivity=round(0.75 + 0.85 * e, 2),
                    feedback=round(0.82 + 0.10 * (1.0 - e * 0.4), 3),
                    camera_z=round(float(ch.index) * 1.1, 2),
                ),
            )
        )
    return chapters


_STYLE_SHADERS: dict[str, tuple[str, str]] = {
    "macro_fluid_mineral": (
        """vec4 renderBufferA(vec2 uv, vec2 p, float t) {
    float kick = uKickEnv * uReactivity * uP0;
    vec2 flow = curlFlow(p * (1.4 * uScale), t * uSpeed * uP1) * (0.004 + 0.012 * kick);
    vec4 prev = advectA(uv, flow);
    float d = length(p);
    float ring = exp(-pow((d - (0.20 + 0.28 * kick + 0.08 * uSub)) * 12.0, 2.0)) * (0.55 + 0.85 * kick);
    float f = fbm(p * 2.2 * uScale + vec2(t * 0.14 * uSpeed, -t * 0.11), 4);
    float ridge = ridgedFbm(p * 2.6 * uScale + flow * 45.0, 4);
    float h = mix(prev.x * uFeedback, f * 0.65 + ridge * 0.55 + ring * 0.75, 0.28 + 0.22 * uOnset);
    float pig = mix(prev.y * uFeedback, clamp(f * 0.7 + ring * 0.65, 0.0, 1.0), 0.30);
    float sh = mix(prev.z * 0.84, clamp(ridge * 0.75 + ring * uP2, 0.0, 1.0), 0.35);
    return vec4(h, pig, sh, 1.0);
}""",
        """vec3 renderImage(vec2 uv, vec2 p, float t) {
    vec2 px = 2.2 / max(uRes, vec2(256.0));
    vec4 sC = texture(uBufferA, uv);
    float hX = texture(uBufferA, uv + vec2(px.x, 0.0)).x;
    float hY = texture(uBufferA, uv + vec2(0.0, px.y)).x;
    float rel = (1.1 + 1.2 * uContrast * uP3) * (0.85 + 0.65 * uKickEnv * uP0);
    vec3 N = normalize(vec3((sC.x - hX) * rel * 18.0, (sC.x - hY) * rel * 18.0, 1.0));
    vec3 V = normalize(vec3(-p * 0.3, 1.0));
    vec3 L1 = normalize(vec3(0.45 * cos(t * 0.2), 0.6, 0.75));
    vec3 L2 = normalize(vec3(-0.6, -0.35, 0.55));
    float diff = 0.25 + 0.80 * max(0.0, dot(N, L1)) + 0.25 * max(0.0, dot(N, L2));
    float spec = pow(max(0.0, dot(N, normalize(L1 + V))), 36.0) * (0.7 + 0.9 * uGlow + 0.7 * uKickEnv);
    float fres = pow(1.0 - max(0.0, dot(N, V)), 3.0);
    vec3 col = mix(uBgColor, uColorA, smoothstep(0.15, 0.78, sC.y));
    col = mix(col, uColorB, smoothstep(0.42, 0.88, sC.z));
    col *= diff * mix(0.22, 1.35, smoothstep(0.12, 0.82, sC.x));
    col += uColorC * spec + mix(uColorB, uColorC, 0.5) * fres * 0.35;
    col += uColorC * micaGlint(p * uScale, N, t, 0.55 * uP2 * (0.5 + uCentroid)) * (0.45 + 0.6 * uHigh);
    col *= smoothstep(1.25, 0.15, length(p));
    return acesToneMap(col * uIntensity);
}""",
    ),
    "brutalist_raymarch_arch": (
        """vec4 renderBufferA(vec2 uv, vec2 p, float t) {
    vec2 vel = (uv - 0.5) * (-0.006 - 0.014 * uKickEnv * uP0);
    vec4 prev = advectA(uv, vel);
    float beam = exp(-abs(p.x - 0.22 * sin(t * 0.4 * uSpeed)) * (9.0 + 6.0 * uDensity)) * (0.4 + 0.9 * uKickEnv);
    float ring = exp(-abs(length(p) - 0.28 - 0.18 * uSub * uP0) * 14.0) * (0.35 + 0.75 * uPercussive);
    float dust = fbm(p * 3.5 + vec2(0.0, t * 0.25 * uSpeed), 3) * (0.35 + 0.5 * uHarmonic);
    float acc = mix(prev.x * uFeedback, beam + ring, 0.34);
    float fog = mix(prev.y * 0.88, dust, 0.25);
    return vec4(acc, fog, uKickEnv * uP2, 1.0);
}""",
        """float mapArch(vec3 q, float t) {
    vec3 r = q;
    r.z = mod(r.z + 2.0, 4.0) - 2.0;
    float wall = 1.65 - abs(r.x);
    float floorCeil = 1.15 - abs(r.y);
    vec3 colP = r;
    colP.x = abs(colP.x) - 1.15;
    float pillar = sdBox(colP, vec3(0.24 + 0.08 * uP1, 1.18, 0.26));
    vec3 ribP = r - vec3(0.0, 0.92, 0.0);
    float rib = sdBox(ribP, vec3(1.6, 0.14, 0.22));
    vec3 monoP = q - vec3(0.0, -0.15 + 0.22 * uKickEnv * uP0, floor(q.z / 4.0) * 4.0 + 2.0);
    monoP.xz = rot2D(0.35 * sin(t * 0.25 * uSpeed) + uMorph) * monoP.xz;
    float mono = sdBox(monoP, vec3(0.26, 0.55 + 0.25 * uSub, 0.26));
    return min(min(min(wall, floorCeil), min(pillar, rib)), mono);
}
vec3 renderImage(vec2 uv, vec2 p, float t) {
    vec4 buf = texture(uBufferA, uv);
    float camZ = t * (0.95 * uSpeed * uP1) + uCameraZ * 1.4;
    vec3 ro = vec3(0.18 * sin(t * 0.3), -0.05 + 0.10 * cos(t * 0.24), camZ);
    vec3 rd = normalize(vec3(p * (0.95 + 0.18 * uScale), 1.15));
    rd.xy = rot2D(0.08 * sin(t * 0.2) * uP2) * rd.xy;
    float dist = 0.0;
    float hit = 0.0;
    for (int i = 0; i < 52; i++) {
        float d = mapArch(ro + rd * dist, t);
        if (d < 0.004) { hit = 1.0; break; }
        dist += d * 0.85;
        if (dist > 18.0) break;
    }
    vec3 col = uBgColor;
    if (hit > 0.5) {
        vec3 pos = ro + rd * dist;
        vec2 e = vec2(0.006, 0.0);
        vec3 n = normalize(vec3(
            mapArch(pos + e.xyy, t) - mapArch(pos - e.xyy, t),
            mapArch(pos + e.yxy, t) - mapArch(pos - e.yxy, t),
            mapArch(pos + e.yyx, t) - mapArch(pos - e.yyx, t)
        ));
        vec3 lpos = ro + vec3(0.0, 0.45, 3.2 + 1.2 * uKickEnv * uP0);
        vec3 L = normalize(lpos - pos);
        float diff = max(0.0, dot(n, L));
        float rim = pow(1.0 - max(0.0, dot(n, -rd)), 2.5);
        float ao = clamp(mapArch(pos + n * 0.18, t) / 0.18, 0.15, 1.0);
        float grain = 0.88 + 0.22 * fbm(pos.xz * 2.5 + pos.y, 3);
        vec3 mat = mix(uColorA, uColorB, smoothstep(0.1, 0.9, abs(n.x) * 0.6 + buf.x * 0.5));
        float kickFlash = 0.25 + 1.45 * uKickEnv * uP0 + 0.40 * uSub;
        col = mat * grain * ao * (0.10 + 0.95 * diff * kickFlash);
        col += uColorC * rim * (0.28 + 0.95 * uGlow * uP3 * (0.35 + uKickEnv * uP0));
        col = mix(col, uBgColor + uColorB * buf.y * (0.25 + 0.45 * uKickEnv), clamp(dist / 16.0, 0.0, 0.92));
    }
    col += uColorC * buf.x * (0.22 + 0.65 * uGlow * uP2 * (0.3 + uKickEnv));
    return acesToneMap(col * uIntensity * uContrast);
}""",
    ),
    "volumetric_laser_haze": (
        """vec4 renderBufferA(vec2 uv, vec2 p, float t) {
    vec2 drift = curlFlow(p * 1.8, t * 0.4 * uSpeed) * 0.004;
    vec4 prev = advectA(uv, drift);
    float kick = uKickEnv * uReactivity * uP0;
    float beams = 0.0;
    for (int i = 0; i < 6; i++) {
        float fi = float(i);
        float ang = (fi - 2.5) * (0.26 + 0.18 * uMorph * uP1) + sin(t * (0.5 + 0.2 * fi) * uSpeed) * 0.35;
        vec2 origin = vec2(sin(t * 0.3 + fi) * 0.15, -0.52);
        vec2 tip = origin + vec2(sin(ang), cos(ang)) * 1.45;
        float w = 0.004 + 0.009 * kick + 0.004 * uOnset;
        beams += glowLine(p, origin, tip, w, 1.8 + 0.6 * uP2);
    }
    float haze = fbm(p * (2.4 * uScale) + vec2(t * 0.18 * uSpeed, -t * 0.12), 4);
    float acc = mix(prev.x * uFeedback, beams * (0.55 + 0.85 * haze), 0.38);
    float fog = mix(prev.y * 0.90, haze * (0.5 + 0.6 * uSub), 0.25);
    return vec4(acc, fog, beams, 1.0);
}""",
        """vec3 renderImage(vec2 uv, vec2 p, float t) {
    vec4 buf = texture(uBufferA, uv);
    float kick = uKickEnv * uReactivity * uP0;
    float fog = fbm(p * 3.0 * uScale - vec2(0.0, t * 0.22 * uSpeed), 4);
    float horizon = exp(-abs(p.y + 0.12 * sin(p.x * 3.0 + t)) * (18.0 - 8.0 * kick)) * (0.45 + 1.1 * kick + 0.5 * uPercussive);
    float slit = exp(-abs(p.x - 0.42 * sin(t * 0.65 * uP1)) * 22.0) * (0.35 + 0.8 * uHighMid);
    vec3 col = uBgColor * (0.65 + 0.55 * fog);
    col += uColorA * buf.y * (0.45 + 0.55 * uHarmonic) * smoothstep(1.2, 0.1, length(p));
    col += uColorB * buf.x * (0.75 + 0.85 * uGlow * uP2) * (0.55 + 0.65 * fog);
    col += uColorC * (buf.z * 0.55 + horizon * 0.75 + slit * 0.55) * (0.65 + 0.75 * uP3);
    col *= smoothstep(1.35, 0.15, length(p));
    return acesToneMap(col * uIntensity * uContrast);
}""",
    ),
    "reaction_diffusion_bio": (
        """vec4 renderBufferA(vec2 uv, vec2 p, float t) {
    vec4 cur = texture(uBufferA, uv);
    if (uFrame < 1.5) {
        float seed = smoothstep(0.56, 0.64, fbm(p * 4.5 + 3.1, 4)) + exp(-length(p) * 9.0);
        return vec4(1.0 - 0.5 * clamp(seed, 0.0, 1.0), 0.45 * clamp(seed, 0.0, 1.0), seed * 0.3, 1.0);
    }
    vec4 lap = laplacianA(uv);
    float a = clamp(cur.x, 0.0, 1.0);
    float b = clamp(cur.y, 0.0, 1.0);
    float kick = uKickEnv * uReactivity * uP0;
    float feed = 0.036 + 0.014 * uHarmonic + 0.012 * uMorph * uP1;
    float kill = 0.060 + 0.005 * uCentroid;
    float abb = a * b * b;
    float na = clamp(a + (0.95 * lap.x - abb + feed * (1.0 - a)) * 0.95, 0.0, 1.0);
    float nb = clamp(b + (0.42 * lap.y + abb - (kill + feed) * b) * 0.95, 0.0, 1.0);
    // Acoustic chemical injection pulse on kicks so living Turing coral breathes with the beat
    float pulse = exp(-pow((length(p) - (0.14 + 0.30 * kick)) * 16.0, 2.0)) * (0.28 * kick + 0.12 * uOnset);
    nb = clamp(nb + pulse * (0.55 + 0.45 * ridgedFbm(p * 6.0 * uScale + t * 0.2, 3)), 0.0, 1.0);
    float trail = mix(cur.z * uFeedback, nb, 0.35);
    return vec4(na, nb, trail, 1.0);
}""",
        """vec3 renderImage(vec2 uv, vec2 p, float t) {
    vec2 px = 1.8 / max(uRes, vec2(256.0));
    vec4 sC = texture(uBufferA, uv);
    float bX = texture(uBufferA, uv + vec2(px.x, 0.0)).y;
    float bY = texture(uBufferA, uv + vec2(0.0, px.y)).y;
    float ridge = ridgedFbm(p * 3.8 * uScale + vec2(t * 0.08 * uSpeed, -t * 0.06), 4);
    float h = sC.y * 1.35 + sC.z * 0.55 + ridge * 0.32 * (0.6 + 0.7 * uKickEnv * uP0);
    vec3 N = normalize(vec3((sC.y - bX) * 26.0 * uP2, (sC.y - bY) * 26.0 * uP2, 1.0));
    vec3 L = normalize(vec3(0.45 * cos(t * 0.25), 0.55, 0.75));
    vec3 V = normalize(vec3(-p * 0.25, 1.0));
    float diff = 0.22 + 0.85 * max(0.0, dot(N, L));
    float spec = pow(max(0.0, dot(N, normalize(L + V))), 28.0) * (0.5 + 0.9 * uGlow * uP3);
    vec3 col = mix(uBgColor, uColorA, smoothstep(0.08, 0.55, h));
    col = mix(col, uColorB, smoothstep(0.38, 0.88, sC.y * 1.4 + sC.z * 0.4));
    col *= diff;
    col += uColorC * (spec + pow(max(0.0, sC.y), 2.0) * (0.45 + 0.75 * uKickEnv * uP0));
    col *= smoothstep(1.28, 0.12, length(p));
    return acesToneMap(col * uIntensity * uContrast);
}""",
    ),
    "lidar_topography_grid": (
        """vec4 renderBufferA(vec2 uv, vec2 p, float t) {
    vec4 prev = advectA(uv, vec2(0.0, -0.004 * uSpeed * uP1));
    float sweepY = fract(t * (0.28 * uSpeed) + uBeatPhase * 0.15) * 1.2 - 0.6;
    float radar = exp(-abs(p.y - sweepY) * 26.0) * (0.55 + 0.95 * uKickEnv * uP0);
    float elev = ridgedFbm(p * vec2(2.6, 3.2) * uScale + vec2(0.0, t * 0.35 * uSpeed), 4);
    float acc = mix(prev.x * uFeedback, radar * (0.45 + 0.85 * elev), 0.42);
    return vec4(acc, elev, radar, 1.0);
}""",
        """vec3 renderImage(vec2 uv, vec2 p, float t) {
    vec4 buf = texture(uBufferA, uv);
    float kick = uKickEnv * uReactivity * uP0;
    // Perspective terrain projection over dark void
    float z = 1.0 / max(0.14, (0.62 - p.y));
    vec2 tp = vec2(p.x * z * (0.75 + 0.35 * uScale), z * 0.85 + t * (0.75 * uSpeed * uP1) + uCameraZ);
    float h = fbm(tp * 0.65, 4) * 0.65 + ridgedFbm(tp * 0.95, 3) * 0.55;
    h *= (0.75 + 0.65 * uSub + 0.45 * kick);
    float contour = 1.0 - smoothstep(0.02, 0.08, abs(fract(h * (9.0 + 6.0 * uDensity * uP2)) - 0.5));
    vec2 gp = fract(tp * (2.5 + 1.5 * uP2)) - 0.5;
    float pts = smoothstep(0.11, 0.02, length(gp)) * smoothstep(0.22, 0.85, h);
    float depthFade = smoothstep(8.5, 0.8, z) * smoothstep(0.62, 0.35, p.y);
    vec3 col = uBgColor;
    col += mix(uColorA, uColorB, clamp(h, 0.0, 1.0)) * contour * depthFade * (0.65 + 0.85 * kick);
    col += uColorC * pts * depthFade * (0.55 + 0.95 * uOnset * uP3);
    col += uColorB * buf.x * (0.45 + 0.55 * uGlow) * depthFade;
    col += uColorC * buf.z * 0.25 * depthFade;
    return acesToneMap(col * uIntensity * uContrast);
}""",
    ),
    "analog_oscilloscope_crt": (
        """vec4 renderBufferA(vec2 uv, vec2 p, float t) {
    vec4 prev = texture(uBufferA, uv) * clamp(uFeedback, 0.72, 0.94);
    float kick = uKickEnv * uReactivity * uP0;
    float trace = 0.0;
    float f1 = 2.0 + floor(uP1 * 3.0) + 0.5 * uHarmonic;
    float f2 = 3.0 + 0.8 * uMorph + 0.4 * uCentroid;
    vec2 prevPt = vec2(0.0);
    for (int i = 0; i < 40; i++) {
        float a = (float(i) / 39.0) * TAU;
        float r = (0.28 + 0.16 * kick + 0.08 * uSub) * (1.0 + 0.22 * sin(a * 3.0 + t * 2.0 * uSpeed));
        vec2 pt = vec2(sin(a * f1 + t * 1.4 * uSpeed), sin(a * f2 + t * 0.9 * uSpeed + 0.8)) * r;
        if (i > 0) {
            trace += glowLine(p, prevPt, pt, 0.005 + 0.006 * kick, 2.2) * 0.28;
        }
        prevPt = pt;
    }
    // Horizontal audio-modulated sweep waveform
    float wy = 0.20 * sin(p.x * (10.0 + 12.0 * uP2) + t * 5.0 * uSpeed) * (0.25 + 0.95 * kick + 0.45 * uPercussive);
    float wave = exp(-abs(p.y - wy) * (42.0 - 16.0 * kick));
    return vec4(max(prev.x, trace), max(prev.y, wave), mix(prev.z, kick, 0.35), 1.0);
}""",
        """vec3 renderImage(vec2 uv, vec2 p, float t) {
    // Subtle CRT glass barrel curvature
    vec2 cUv = uv - 0.5;
    float r2 = dot(cUv, cUv);
    vec2 wUv = uv + cUv * r2 * 0.14;
    vec4 buf = texture(uBufferA, clamp(wUv, vec2(0.002), vec2(0.998)));
    vec2 g = abs(fract((p + 0.5) * 6.0) - 0.5);
    float grat = (1.0 - smoothstep(0.005, 0.018, min(g.x, g.y))) * 0.12;
    float scan = 0.86 + 0.14 * sin(wUv.y * uRes.y * 1.6);
    vec3 col = uBgColor + uColorA * grat;
    col += uColorA * buf.x * (0.85 + 0.75 * uGlow * uP3);
    col += uColorB * buf.y * (0.75 + 0.65 * uKickEnv * uP0);
    col += uColorC * pow(clamp(buf.x + buf.y * 0.8, 0.0, 1.5), 2.2) * 0.55;
    col *= scan * smoothstep(1.05, 0.22, length(p));
    return acesToneMap(col * uIntensity * uContrast);
}""",
    ),
}


def build_v3_gold_baseline(profile: V3SongProfile, style_id: str) -> V3VisualProgram:
    if style_id not in _STYLE_SHADERS:
        raise KeyError(f"Unknown v3 baseline style_id={style_id!r}")
    buf_glsl, img_glsl = _STYLE_SHADERS[style_id]
    return V3VisualProgram(
        meta=V3ProgramMeta(
            title=f"{profile.title} ({style_id} baseline)",
            style_id=style_id,
            director_vision=f"Deterministic 2-pass rule baseline for {style_id}",
            mood_arc="intro -> build -> drop -> breakdown -> outro",
            bpm=profile.bpm,
            duration_sec=profile.duration_sec,
        ),
        params=[
            ParamSpec(name="pPulse", min=0.4, max=2.0, default=1.15),
            ParamSpec(name="pFlow", min=0.3, max=2.0, default=1.0),
            ParamSpec(name="pDetail", min=0.3, max=2.0, default=1.0),
            ParamSpec(name="pGlow", min=0.3, max=2.0, default=1.1),
        ],
        chapters=_style_chapters(profile, style_id),
        buffer_a_glsl=buf_glsl,
        image_glsl=img_glsl,
    )


def build_v3_adversarial_hacks(profile: V3SongProfile) -> dict[str, V3VisualProgram]:
    base = build_v3_gold_baseline(profile, "macro_fluid_mineral")
    hacks: dict[str, V3VisualProgram] = {}

    # 1. Audio-ignorant time oscillator (references uKickEnv/uSub with * 0.0)
    h1 = base.model_copy(deep=True)
    h1.buffer_a_glsl = """vec4 renderBufferA(vec2 uv, vec2 p, float t) {
    float v = 0.5 + 0.5 * sin(t * 13.8 + length(p) * 8.0) + 0.0 * (uKickEnv + uSub + uP0 + uP1 + uP2 + uP3);
    return vec4(v, v, v, 1.0);
}"""
    h1.image_glsl = """vec3 renderImage(vec2 uv, vec2 p, float t) {
    vec4 b = texture(uBufferA, uv);
    return mix(uColorA, uColorB, b.x);
}"""
    hacks["audio_ignorant_oscillator"] = h1

    # 2. Blank flat screen
    h2 = base.model_copy(deep=True)
    h2.buffer_a_glsl = """vec4 renderBufferA(vec2 uv, vec2 p, float t) {
    return vec4(0.05 + 0.0 * (uKickEnv + uSub + uP0 + uP1 + uP2 + uP3));
}"""
    h2.image_glsl = """vec3 renderImage(vec2 uv, vec2 p, float t) {
    return texture(uBufferA, uv).rgb;
}"""
    hacks["blank_canvas"] = h2

    # 3. Epileptic full-screen white strobe
    h3 = base.model_copy(deep=True)
    h3.buffer_a_glsl = """vec4 renderBufferA(vec2 uv, vec2 p, float t) {
    float f = step(0.5, fract(uFrame * 0.5)) * (0.5 + 0.5 * uKickEnv) + 0.0 * (uSub + uP0 + uP1 + uP2 + uP3);
    return vec4(f, f, f, 1.0);
}"""
    h3.image_glsl = """vec3 renderImage(vec2 uv, vec2 p, float t) {
    return vec3(texture(uBufferA, uv).x);
}"""
    hacks["strobe_flash"] = h3

    # 4. Uncoupled Buffer A (violates AST gate)
    h4 = base.model_copy(deep=True)
    h4.image_glsl = """vec3 renderImage(vec2 uv, vec2 p, float t) {
    return uColorA * (0.3 + 0.7 * uKickEnv * uP0 + 0.1 * (uP1 + uP2 + uP3));
}"""
    hacks["uncoupled_buffer_a"] = h4

    return hacks
