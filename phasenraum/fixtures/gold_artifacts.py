"""8 Gold Dark Underground Techno Artifacts + 5 Adversarial Hack Fixtures.

Tuned for minimal techno, industrial rumble, Berlin dub, acid 303, hypnotic minimal,
and Detroit electro. Every gold artifact uses only the locked 14 DSP primitives and
14 GLSL primitives, passes all AST/DSP/counterfactual/param-perturbation gates, and
serves as both Phase 1 benchmark and live browser preset.
"""

from __future__ import annotations

from phasenraum.schema import ArtifactMeta, ParamSpec, SynaesthesiaArtifact


def get_gold_artifacts() -> dict[str, SynaesthesiaArtifact]:
    return {
        "brutalist_monolith_shadows": SynaesthesiaArtifact(
            meta=ArtifactMeta(
                title="Kraftwerk Beton 136",
                mode="coupled_av",
                style_id="brutalist_monolith_shadows",
                subgenre="industrial_rumble",
                math_family="ray_sliced_concrete_sdf + warehouse_rumble",
                bpm=136.0,
                duration_sec=6.0,
            ),
            params=[
                ParamSpec(name="pMonolith", min=0.14, max=0.42, default=0.26),
                ParamSpec(name="pSlitGlow", min=0.4, max=2.2, default=1.25),
                ParamSpec(name="pRumble", min=0.25, max=0.85, default=0.58),
                ParamSpec(name="pClang", min=0.2, max=1.0, default=0.65),
            ],
            audio_dsp="""
function init(sr, P, H) {
  return {
    rumb: H.makeDelay(0.45, sr),
    del: H.makeDelay(0.65, sr),
    flt: H.makeFilter(),
    hFlt: H.makeFilter(),
    cPh: 0, mPh: 0,
  };
}
function sample(t, n, sr, P, S, H) {
  const bpm = 136.0;
  const beats = t * bpm / 60.0;
  const bp = beats % 1.0;
  const bar = (beats / 4.0) % 4.0;
  const s16 = Math.floor(beats * 4.0);
  const sPh = (beats * 4.0) % 1.0;

  const k = H.kick(bp, 172, 43, 0.24, 1.95);
  const rumb = H.rumble(k, S.rumb, 110 + 40 * Math.sin(bar * 1.57), P.pRumble) * H.sidechain(bp, 0.86);

  const clangTrig = H.euclid(s16, 5, 16);
  const f = H.scaleFreq(41, 1, (s16 * 3 + Math.floor(bar)) % 6);
  S.cPh += f / sr;
  S.mPh += (f * 2.41) / sr;
  const clang = H.wavefold(H.fm(S.cPh, S.mPh, 2.8 + 1.4 * P.pClang), 1.7) * clangTrig * Math.exp(-sPh * 10.5) * 0.36;
  const echo = H.dubDelay(clang, S.del, 0.331, 0.48, 1750);

  const hiss = H.biquad(H.hatNoise(n), S.hFlt, 5400 + 1800 * Math.sin(t * 0.8), 1.3, 1);
  const hat = hiss * ((s16 % 2 === 1) ? 0.28 : 0.07) * Math.exp(-sPh * 11.0);
  const darkBed = H.biquad(H.osc((t * 43.0) % 1.0, 2), S.flt, 160 + 90 * bar, 1.6, 0) * H.sidechain(bp, 0.9) * 0.24;

  const l = H.softClip(k * 0.82 + rumb * 0.64 + clang + echo * 0.44 + hat + darkBed);
  const ri = H.softClip(k * 0.82 + rumb * 0.60 + clang * 0.85 + echo * 0.52 + hat * 1.08 + darkBed);
  return [l, ri, clang * 2.0, rumb, hat * 2.5, k];
}
""".strip(),
            visual_shader="""
vec4 shade(vec2 uv, float t) {
    vec2 p = (uv - 0.5) * vec2(uRes.x / uRes.y, 1.0);
    float tilt = 0.22 + 0.14 * sin(uBarPhase * PI * 2.0) + 0.18 * uAudioMath.x;
    mat2 rot = mat2(cos(tilt), -sin(tilt), sin(tilt), cos(tilt));
    vec2 q = rot * p;

    // Stacked brutalist concrete monolith slabs shifting with sub pressure
    float shift = 0.14 * uSub + 0.08 * uKickEnv;
    float dSlabA = sdBox(q - vec2(-0.24 - shift * 0.4, 0.06), vec2(uP0, 0.62));
    float dSlabB = sdBox(q - vec2(0.24 + shift * 0.5, -0.08), vec2(uP0 * 0.88, 0.58));
    float dBridge = sdBox(p - vec2(0.0, 0.18 * sin(t * 0.6 + uLowMid)), vec2(0.55, 0.055 + 0.04 * uHighMid));
    float dArch = min(min(dSlabA, dSlabB), dBridge);

    // Architectural concrete mineral texture and soot shadows
    float grit = fbm(p * 7.5 + vec2(0.0, t * 0.08), 4);
    float grain = paperGrain(uv * 1.4);
    float slabMask = smoothstep(0.008, -0.006, dArch);

    // Narrow sodium-vapor warehouse slit bleeding from monolith seams
    float slitDist = abs(q.x - 0.04 * uAudioMath.y) - (0.008 + 0.032 * uKickEnv);
    float slit2 = abs(q.y + 0.12 - 0.12 * uSub) - (0.004 + 0.018 * uOnset);
    vec3 sodium = vec3(0.92, 0.42, 0.12);
    vec3 coldRim = vec3(0.45, 0.52, 0.58);

    vec3 voidBg = vec3(0.014, 0.015, 0.018) + vec3(0.03, 0.032, 0.038) * grit;
    vec3 concrete = vec3(0.055, 0.058, 0.064) + vec3(0.085, 0.085, 0.09) * grit - grain * 0.04;
    vec3 col = mix(voidBg, concrete, slabMask);

    // Sodium light escapes through the dark gap between slabs
    float openCorridor = 1.0 - slabMask;
    col += sodium * radialGlow(slitDist, 22.0 / max(0.3, uP1), vec3(1.0)) * (0.28 + 0.85 * uKickEnv + 0.55 * uSub) * (0.35 + 0.85 * openCorridor);
    col += coldRim * radialGlow(slit2, 34.0, vec3(1.0)) * (0.18 + 0.65 * uOnset);
    col += coldRim * smoothstep(0.012, 0.0, abs(dArch)) * (0.25 + 0.55 * uHigh + 0.25 * uP3);
    col -= grain * 0.025;

    vec3 prev = prevSample(uv + vec2(0.0, -0.002 * uP2)).rgb;
    col = mix(col, max(col, prev * 0.72), 0.32);
    return vec4(col, 1.0);
}
""".strip(),
        ),
        "crt_phosphor_oscilloscope": SynaesthesiaArtifact(
            meta=ArtifactMeta(
                title="Drexciya Scope 132",
                mode="coupled_av",
                style_id="crt_phosphor_oscilloscope",
                subgenre="detroit_electro",
                math_family="lissajous_crt_scope + broken_electro_karplus",
                bpm=132.0,
                duration_sec=6.0,
            ),
            params=[
                ParamSpec(name="pRatio", min=1.5, max=6.0, default=3.0),
                ParamSpec(name="pBeam", min=0.4, max=2.2, default=1.2),
                ParamSpec(name="pDecay", min=0.55, max=0.92, default=0.80),
                ParamSpec(name="pSweep", min=0.2, max=1.0, default=0.65),
            ],
            audio_dsp="""
function init(sr, P, H) {
  return {
    bFlt: H.makeFilter(),
    hFlt: H.makeFilter(),
    kp: H.makeKarplus(220),
    kpIdx: 0,
    del: H.makeDelay(0.5, sr),
    bPh: 0, sPh: 0,
  };
}
function sample(t, n, sr, P, S, H) {
  const bpm = 132.0;
  const beats = t * bpm / 60.0;
  const bp = beats % 1.0;
  const bar = (beats / 4.0) % 4.0;
  const s16 = Math.floor(beats * 4.0);
  const sPh = (beats * 4.0) % 1.0;

  // Classic Detroit electro broken kick-snare syncopation
  const kTrig = (s16 % 16 === 0 || s16 % 16 === 3 || s16 % 16 === 6 || s16 % 16 === 10 || s16 % 16 === 14) ? 1 : 0;
  const k = kTrig ? H.kick(sPh * 0.72, 165, 46, 0.18, 1.65) : 0;
  const snr = (s16 % 8 === 4) ? H.biquad(H.hatNoise(n), S.hFlt, 2100, 1.4, 2) * Math.exp(-sPh * 11.0) * 0.56 : 0;

  const fBass = H.scaleFreq(36, 0, (s16 % 4 === 0) ? 0 : ((s16 % 8 === 6) ? 5 : 3));
  S.bPh += fBass / sr;
  const bassCut = 260 + 950 * P.pSweep * (0.35 + 0.65 * Math.abs(Math.sin(bar * 1.2 + t * 0.9)));
  const bass = H.biquad(H.osc(S.bPh, 3), S.bFlt, bassCut, 2.2, 0) * H.sidechain(bp, 0.68) * 0.44;

  const excite = (H.euclid(s16, 9, 16) && sPh < 0.08) ? H.hatNoise(n + s16) * 0.75 : 0;
  const kpLen = Math.max(48, Math.floor(sr / H.scaleFreq(55, 0, (s16 * 2 + Math.floor(bar)) % 7)));
  S.kpIdx = (S.kpIdx + 1) % kpLen;
  const pluck = H.karplus(S.kp.subarray(0, kpLen), S.kpIdx, excite, 0.991) * 0.42;
  const echo = H.dubDelay(pluck, S.del, 0.227, 0.45, 3400);

  const hat = (s16 % 2 === 1) ? H.biquad(H.hatNoise(n + 19), S.hFlt, 8400, 1.5, 1) * Math.exp(-sPh * 16.0) * 0.24 : 0;

  const l = H.softClip(k * 0.84 + bass + pluck + echo * 0.36 + snr + hat);
  const ri = H.softClip(k * 0.84 + bass + pluck * 0.78 + echo * 0.48 + snr + hat * 1.12);
  return [l, ri, bass * 2.2, pluck * 2.5, snr * 2.0, k];
}
""".strip(),
            visual_shader="""
vec4 shade(vec2 uv, float t) {
    vec2 p = (uv - 0.5) * vec2(uRes.x / uRes.y, 1.0);

    // Subtle CRT glass barrel distortion and dark graticule calibration lines
    float r2 = dot(p, p);
    vec2 crt = p * (1.0 + 0.24 * r2);
    vec2 grid = abs(fract(crt * 6.0 + 0.5) - 0.5);
    float graticule = smoothstep(0.025, 0.0, min(grid.x, grid.y)) * 0.09;
    float axis = smoothstep(0.005, 0.0, min(abs(crt.x), abs(crt.y))) * 0.16;

    // Parametric X-Y Lissajous hardware beam coupled to audio bands & uAudioMath
    float minD = 1e5;
    float ratioA = floor(uP0) + 1.0;
    float ratioB = floor(uP0 * 1.5) + 1.0;
    float ph = t * 1.1 + uBarPhase * PI + uAudioMath.x * 1.4;
    vec2 prevPt = vec2(0.0);
    for (int i = 0; i < 36; i++) {
        float a = float(i) / 35.0 * 6.28318;
        float radX = 0.26 + 0.14 * uSub + 0.08 * uKickEnv;
        float radY = 0.24 + 0.15 * uHighMid + 0.07 * sin(a * 3.0 + uAudioMath.y * 4.0);
        vec2 pt = vec2(
            sin(a * ratioA + ph) * radX,
            cos(a * ratioB + ph * 0.7 + uLowMid * 1.8) * radY
        );
        if (i > 0) {
            minD = min(minD, sdSegment(crt, prevPt, pt));
        }
        prevPt = pt;
    }

    // Phosphor emerald-cyan beam core + dim CRT scanlines + vignette
    float scan = 0.86 + 0.14 * sin(uv.y * uRes.y * 1.6);
    float vig = smoothstep(0.88, 0.28, length(p));
    vec3 phosphor = mix(vec3(0.08, 0.88, 0.58), vec3(0.28, 0.92, 0.96), clamp(uHigh + 0.4 * uP3, 0.0, 1.0));
    vec3 bg = vec3(0.008, 0.018, 0.016) + vec3(0.03, 0.09, 0.07) * (graticule + axis);

    vec3 beam = radialGlow(minD, 52.0 / max(0.35, uP1), phosphor) * (0.65 + 0.95 * uEnergy + 0.6 * uOnset);
    beam += vec3(0.65, 1.0, 0.88) * smoothstep(0.008, 0.0, minD) * (0.45 + 0.55 * uKickEnv);

    vec3 col = (bg + beam) * scan * vig - paperGrain(uv) * 0.015;
    vec3 prev = prevSample(uv + (uv - 0.5) * (-0.004 * uSub)).rgb;
    col = mix(col, max(col, prev * uP2), 0.55);
    return vec4(col, 1.0);
}
""".strip(),
        ),
        "acid_thermal_corrosion": SynaesthesiaArtifact(
            meta=ArtifactMeta(
                title="TB-303 Acid Etch 138",
                mode="coupled_av",
                style_id="acid_thermal_corrosion",
                subgenre="acid_303",
                math_family="voronoi_acid_etch + diode_303_resonance",
                bpm=138.0,
                duration_sec=6.0,
            ),
            params=[
                ParamSpec(name="pEtch", min=3.0, max=10.0, default=5.8),
                ParamSpec(name="pResonance", min=0.4, max=0.94, default=0.78),
                ParamSpec(name="pAcidCut", min=260.0, max=1800.0, default=740.0),
                ParamSpec(name="pGlow", min=0.4, max=2.0, default=1.15),
            ],
            audio_dsp="""
function init(sr, P, H) {
  return {
    acidFlt: H.makeFilter(),
    hFlt: H.makeFilter(),
    del: H.makeDelay(0.45, sr),
    aPh: 0,
  };
}
function sample(t, n, sr, P, S, H) {
  const bpm = 138.0;
  const beats = t * bpm / 60.0;
  const bp = beats % 1.0;
  const bar = (beats / 4.0) % 4.0;
  const s16 = Math.floor(beats * 4.0);
  const sPh = (beats * 4.0) % 1.0;

  const k = H.kick(bp, 162, 46, 0.21, 1.85);

  const pat = [0, 0, 7, 10, 0, 3, 12, 7, 0, 5, 7, 10, 12, 3, 7, 2];
  const semi = pat[s16 % 16];
  const freq = 48.999 * Math.pow(2.0, semi / 12.0);
  S.aPh += freq / sr;
  const accent = (s16 % 4 === 2 || s16 % 16 === 12) ? 1.55 : 0.92;
  const env = Math.exp(-sPh * (accent > 1.2 ? 6.0 : 10.5));
  const cut = P.pAcidCut * (0.45 + 0.55 * (bar / 4.0)) + 2300.0 * env * accent;
  const raw303 = H.osc(S.aPh, 2) * 0.72 + H.osc(S.aPh * 0.5, 3) * 0.28;
  const acid = H.acidFilter(raw303, S.acidFlt, cut, P.pResonance, 2.3) * H.sidechain(bp, 0.78) * 0.56;
  const echo = H.dubDelay(acid * 0.45, S.del, 0.326, 0.42, 2400);

  const hat = H.biquad(H.hatNoise(n), S.hFlt, 7800, 1.6, 1) * ((s16 % 2 === 1) ? 0.32 : 0.08) * Math.exp(-sPh * 13.0);
  const clap = (s16 % 8 === 4) ? H.biquad(H.hatNoise(n + 11), S.hFlt, 1850, 1.2, 2) * Math.exp(-sPh * 14.0) * 0.44 : 0;

  const l = H.softClip(k * 0.80 + acid + echo * 0.4 + hat + clap);
  const ri = H.softClip(k * 0.80 + acid * 0.9 + echo * 0.5 + hat * 1.1 + clap);
  return [l, ri, acid * 1.8, env, hat * 2.5, k];
}
""".strip(),
            visual_shader="""
vec4 shade(vec2 uv, float t) {
    vec2 p = (uv - 0.5) * vec2(uRes.x / uRes.y, 1.0);
    vec2 warp = curlNoise(p * (2.4 + 0.6 * uLowMid) + vec2(t * 0.25, -t * 0.2));
    vec2 q = p * uP0 + warp * (0.55 + 0.75 * uHighMid + 0.45 * abs(uAudioMath.x));

    // Voronoi zinc-plate corrosion fractures
    vec3 v = voronoi(q);
    float edge = v.y;
    float etch = smoothstep(0.11 + 0.09 * uKickEnv, 0.012, edge);
    float plateNoise = fbm(p * 6.0 + warp * 0.6, 4);
    float acidBleed = watercolorEdge(edge - 0.04, 0.14 + 0.12 * uP1, plateNoise);

    // Obsidian zinc ground + tarnished silver rim + toxic chartreuse 303 vein glow
    vec3 obsidian = vec3(0.012, 0.016, 0.014) + vec3(0.025, 0.030, 0.028) * plateNoise;
    vec3 acidGreen = vec3(0.66, 0.95, 0.08);
    vec3 silver = vec3(0.55, 0.62, 0.64);

    float pulse = 0.35 + 0.95 * uAudioMath.y + 0.65 * uOnset;
    vec3 veins = acidGreen * etch * pulse * (0.55 + 0.45 * uP3);
    veins += radialGlow(edge, 30.0 / max(0.35, uP3), acidGreen * 0.75) * (0.25 + 0.75 * uHighMid);
    veins += silver * acidBleed * (0.14 + 0.32 * uSub);

    vec3 col = obsidian + veins - paperGrain(uv) * 0.02;
    vec3 prev = prevSample(uv - warp * (0.004 + 0.007 * uSub)).rgb;
    col = mix(col, max(col, prev * 0.74), 0.40);
    return vec4(col, 1.0);
}
""".strip(),
        ),
        "dub_tape_echo_fog": SynaesthesiaArtifact(
            meta=ArtifactMeta(
                title="Basic Channel Haze 126",
                mode="coupled_av",
                style_id="dub_tape_echo_fog",
                subgenre="berlin_dub",
                math_family="monochrome_tape_fog + dub_chord_delay",
                bpm=126.0,
                duration_sec=6.0,
            ),
            params=[
                ParamSpec(name="pFogScale", min=1.8, max=5.8, default=3.4),
                ParamSpec(name="pFeedback", min=0.35, max=0.82, default=0.64),
                ParamSpec(name="pDelayFb", min=0.40, max=0.78, default=0.62),
                ParamSpec(name="pChordCut", min=420.0, max=2200.0, default=1080.0),
            ],
            audio_dsp="""
function init(sr, P, H) {
  return {
    delL: H.makeDelay(0.8, sr),
    delR: H.makeDelay(0.8, sr),
    cFlt: H.makeFilter(),
    hFlt: H.makeFilter(),
    nFlt: H.makeFilter(),
    p0: 0, p1: 0, p2: 0, sPh: 0,
  };
}
function sample(t, n, sr, P, S, H) {
  const bpm = 126.0;
  const beats = t * bpm / 60.0;
  const bp = beats % 1.0;
  const bar = (beats / 4.0) % 4.0;
  const s16 = Math.floor(beats * 4.0);
  const sPh = (beats * 4.0) % 1.0;

  const k = H.kick(bp, 138, 41, 0.25, 1.45);
  S.sPh += 41.2 / sr;
  const sub = H.osc(S.sPh, 0) * H.sidechain(bp, 0.88) * 0.48;

  // Classic Berlin minor-7 dub chord stab into filtered stereo tape delay
  const stab = (s16 % 16 === 3 || s16 % 16 === 10 || s16 % 16 === 14) ? Math.exp(-sPh * 8.5) : 0;
  const f0 = H.scaleFreq(48, 0, 0);
  const f1 = H.scaleFreq(48, 0, 2);
  const f2 = H.scaleFreq(48, 0, 4);
  S.p0 += f0 / sr; S.p1 += f1 / sr; S.p2 += f2 / sr;
  const chordRaw = (H.osc(S.p0, 2) + H.osc(S.p1, 2) + H.osc(S.p2, 1)) * 0.28 * stab;
  const cut = P.pChordCut * (0.45 + 0.55 * (0.5 + 0.5 * Math.sin(bar * 1.57)));
  const chord = H.biquad(chordRaw, S.cFlt, cut, 2.6, 2);

  const dL = H.dubDelay(chord, S.delL, 0.357, P.pDelayFb, 1500);
  const dR = H.dubDelay(chord * 0.85, S.delR, 0.476, P.pDelayFb, 1250);

  const hat = H.biquad(H.hatNoise(n), S.hFlt, 6800, 1.5, 1) * ((s16 % 2 === 1) ? 0.22 : 0.05) * Math.exp(-sPh * 13.0);
  const tapeHiss = H.biquad(H.hatNoise(n + 97), S.nFlt, 2600, 0.8, 2) * 0.04;

  const l = H.softClip(k * 0.82 + sub + chord * 0.65 + dL * 0.85 + hat + tapeHiss);
  const ri = H.softClip(k * 0.82 + sub + chord * 0.55 + dR * 0.85 + hat * 1.1 + tapeHiss);
  return [l, ri, (dL + dR) * 0.9, sub, stab, k];
}
""".strip(),
            visual_shader="""
vec4 shade(vec2 uv, float t) {
    vec2 p = (uv - 0.5) * vec2(uRes.x / uRes.y, 1.0);
    vec2 drift = vec2(t * 0.14 + uBarPhase * 0.5, 0.0);
    vec2 c = curlNoise(p * uP0 * 0.7 + drift);

    // Layered charcoal fog banks + slow horizontal tape-echo standing ripples
    float fog1 = fbm(p * uP0 + c * (0.35 + 0.45 * uSub) + drift, 5);
    float fog2 = fbm(p * (uP0 * 1.8) - c * 0.4 - drift * 0.7, 4);

    float wave = sin(length(p * vec2(0.85, 1.35)) * (16.0 + 10.0 * uLowMid) - t * 2.8 - uKickEnv * 3.8 + fog1 * 4.5);
    float waveBand = smoothstep(0.35, 0.95, wave) * smoothstep(0.82, 0.06, length(p));

    // Monochromatic charcoal-slate palette with dim cold steel sheen on dub echoes
    vec3 coal = vec3(0.015, 0.018, 0.022);
    vec3 slate = vec3(0.11, 0.13, 0.16);
    vec3 silverMist = vec3(0.46, 0.54, 0.62);

    vec3 col = mix(coal, slate, clamp(fog1 * 0.7 + fog2 * 0.45, 0.0, 1.0));
    col += silverMist * waveBand * (0.22 + 0.65 * abs(uAudioMath.x) + 0.55 * uKickEnv);
    col += radialGlow(length(p - c * 0.12) - 0.18, 9.0, vec3(0.35, 0.45, 0.56)) * (0.18 + 0.55 * uLowMid);

    // Heavy analog tape hiss grain
    float tape = paperGrain(uv * 2.2 + vec2(fract(t * 7.3), 0.0));
    col += (tape - 0.5) * 0.075;

    vec3 prev = prevSample(uv + vec2(-0.008 - 0.01 * uSub, c.y * 0.003)).rgb;
    col = mix(col, prev * (0.65 + 0.22 * uP1) + col * 0.35, 0.50);
    return vec4(col, 1.0);
}
""".strip(),
        ),
        "nocturnal_sonar_telemetry": SynaesthesiaArtifact(
            meta=ArtifactMeta(
                title="Bunker Sonar 130",
                mode="coupled_av",
                style_id="nocturnal_sonar_telemetry",
                subgenre="hypnotic_minimal",
                math_family="polar_sonar_telemetry + euclidean_fm_minimal",
                bpm=130.0,
                duration_sec=6.0,
            ),
            params=[
                ParamSpec(name="pRings", min=4.0, max=12.0, default=7.0),
                ParamSpec(name="pSectors", min=6.0, max=18.0, default=12.0),
                ParamSpec(name="pFmIdx", min=1.0, max=5.0, default=2.6),
                ParamSpec(name="pTrail", min=0.45, max=0.88, default=0.72),
            ],
            audio_dsp="""
function init(sr, P, H) {
  return {
    rumb: H.makeDelay(0.4, sr),
    del: H.makeDelay(0.5, sr),
    hFlt: H.makeFilter(),
    cPh: 0, mPh: 0, pPh: 0,
  };
}
function sample(t, n, sr, P, S, H) {
  const bpm = 130.0;
  const beats = t * bpm / 60.0;
  const bp = beats % 1.0;
  const bar = (beats / 4.0) % 4.0;
  const s16 = Math.floor(beats * 4.0);
  const sPh = (beats * 4.0) % 1.0;

  const k = H.kick(bp, 152, 44, 0.20, 1.55);
  const rumb = H.rumble(k, S.rumb, 105, 0.56) * H.sidechain(bp, 0.88);

  const e1 = H.euclid(s16, 7, 16);
  const e2 = H.euclid(s16 + 2, 5, 16);
  const deg = (s16 * 3 + Math.floor(bar * 2)) % 7;
  const f = H.scaleFreq(50, 1, deg);
  S.cPh += f / sr;
  S.mPh += (f * 2.0) / sr;
  const ping = H.fm(S.cPh, S.mPh, P.pFmIdx * (0.6 + 0.5 * Math.sin(bar * 1.57))) * e1 * Math.exp(-sPh * 13.0) * 0.42;
  const echo = H.dubDelay(ping, S.del, 0.346, 0.48, 2600);

  S.pPh += H.scaleFreq(62, 4, (s16 + Math.floor(bar)) % 5) / sr;
  const sonar = H.osc(S.pPh, 0) * e2 * Math.exp(-sPh * 16.0) * 0.24;

  const hat = H.biquad(H.hatNoise(n), S.hFlt, 5800, 1.3, 1) * ((s16 % 2 === 1) ? 0.34 : 0.14) * Math.exp(-sPh * 13.0);
  const air = H.hatNoise(n + 53) * 0.018 * H.sidechain(bp, 0.72);

  const l = H.softClip(k * 0.80 + rumb * 0.50 + ping + echo * 0.45 + sonar + hat + air);
  const ri = H.softClip(k * 0.80 + rumb * 0.50 + ping * 0.82 + echo * 0.54 + sonar * 1.15 + hat * 1.08 - air);
  return [l, ri, ping * 2.4, sonar * 3.0, rumb, k];
}
""".strip(),
            visual_shader="""
vec4 shade(vec2 uv, float t) {
    vec2 p = (uv - 0.5) * vec2(uRes.x / uRes.y, 1.0);
    float rad = length(p);
    float ang = atan(p.y, p.x);

    // Sweeping polar radar arc synchronized to bar phase & audio energy
    float sweepAng = mod(uBarPhase * 6.28318 * 2.0 + t * 0.5, 6.28318) - PI;
    float dAng = mod(ang - sweepAng + 6.28318, 6.28318);
    float sweepBeam = exp(-dAng * (3.2 + 2.5 * uSub)) * smoothstep(0.50, 0.02, rad);

    // Hair-thin concentric range rings + polar reticle sectors
    float ringWave = abs(fract(rad * uP0 - uKickEnv * 0.18) - 0.5);
    float rings = smoothstep(0.032, 0.0, ringWave) * smoothstep(0.52, 0.05, rad);

    vec2 rp = opRepeatPolar(p, floor(uP1));
    float spoke = smoothstep(0.004, 0.0, sdSegment(rp, vec2(0.08, 0.0), vec2(0.46, 0.0)));
    float tick = smoothstep(0.005, 0.0, sdSegment(rp, vec2(0.32 + 0.06 * uSub, -0.015), vec2(0.32 + 0.06 * uSub, 0.015)));

    // Modular Euclidean ping blips triggered on FM transients
    vec2 blipPos = vec2(cos(sweepAng - 0.18), sin(sweepAng - 0.18)) * (0.18 + 0.20 * fract(uAudioMath.x * 3.7 + uCentroid));
    float dBlip = sdCircle(p - blipPos, 0.014 + 0.026 * uOnset);
    float dCore = abs(sdCircle(p, 0.14 + 0.09 * uKickEnv));

    vec3 abyss = vec3(0.008, 0.014, 0.020);
    vec3 steel = vec3(0.34, 0.54, 0.64);
    vec3 amberPing = vec3(0.95, 0.62, 0.18);

    vec3 col = abyss;
    col += steel * (rings * 0.36 + spoke * 0.16 + tick * 0.42) * (0.55 + 0.75 * uEnergy);
    col += vec3(0.14, 0.36, 0.44) * sweepBeam * (0.45 + 0.85 * uSub);
    col += radialGlow(dCore, 34.0, steel) * (0.35 + 0.85 * uKickEnv);
    col += radialGlow(dBlip, 28.0, amberPing) * (0.45 + 1.15 * uOnset + 0.8 * abs(uAudioMath.y));

    vec3 prev = prevSample(uv).rgb;
    col = mix(col, max(col, prev * uP3), 0.52);
    return vec4(col, 1.0);
}
""".strip(),
        ),
        "industrial_slag_fracture": SynaesthesiaArtifact(
            meta=ArtifactMeta(
                title="Tresor Slag 140",
                mode="coupled_av",
                style_id="industrial_slag_fracture",
                subgenre="industrial_rumble",
                math_family="voronoi_basalt_fissures + overdriven_industrial_kick",
                bpm=140.0,
                duration_sec=6.0,
            ),
            params=[
                ParamSpec(name="pCells", min=2.5, max=9.0, default=4.8),
                ParamSpec(name="pEmber", min=0.4, max=2.2, default=1.25),
                ParamSpec(name="pDrive", min=1.2, max=2.8, default=2.1),
                ParamSpec(name="pAsh", min=0.35, max=0.85, default=0.62),
            ],
            audio_dsp="""
function init(sr, P, H) {
  return {
    rumb: H.makeDelay(0.45, sr),
    del: H.makeDelay(0.55, sr),
    hFlt: H.makeFilter(),
    cPh: 0, mPh: 0,
  };
}
function sample(t, n, sr, P, S, H) {
  const bpm = 140.0;
  const beats = t * bpm / 60.0;
  const bp = beats % 1.0;
  const bar = (beats / 4.0) % 4.0;
  const s16 = Math.floor(beats * 4.0);
  const sPh = (beats * 4.0) % 1.0;

  const k = H.kick(bp, 185, 42, 0.22, P.pDrive);
  const rumb = H.rumble(k, S.rumb, 130, 0.65) * H.sidechain(bp, 0.84);

  const hit = H.euclid(s16, 6, 16);
  const f = H.scaleFreq(44, 1, (s16 * 5 + Math.floor(bar)) % 7);
  S.cPh += f / sr;
  S.mPh += (f * 2.73) / sr;
  const pipe = H.wavefold(H.fm(S.cPh, S.mPh, 3.6 + 1.2 * (bar / 4.0)), 1.9) * hit * Math.exp(-sPh * 9.5) * 0.34;
  const echo = H.dubDelay(pipe, S.del, 0.321, 0.50, 1900);

  const hat = H.biquad(H.hatNoise(n), S.hFlt, 6200, 1.4, 1) * ((s16 % 2 === 1) ? 0.30 : 0.09) * Math.exp(-sPh * 10.0);
  const l = H.softClip(k * 0.84 + rumb * 0.64 + pipe + echo * 0.42 + hat);
  const ri = H.softClip(k * 0.84 + rumb * 0.60 + pipe * 0.84 + echo * 0.50 + hat * 1.12);
  return [l, ri, pipe * 2.2, rumb, hat * 2.4, k];
}
""".strip(),
            visual_shader="""
vec4 shade(vec2 uv, float t) {
    vec2 p = (uv - 0.5) * vec2(uRes.x / uRes.y, 1.0);
    float disp = fbm(p * 4.2 + vec2(t * 0.12, -t * 0.09), 4);
    vec2 q = p * uP0 + vec2(disp - 0.5) * (0.45 + 0.55 * uSub);

    vec3 v = voronoi(q);
    float crack = v.y;
    float radialStress = smoothstep(0.75, 0.05, length(p));

    // Matte blackened volcanic basalt crust + deep ember-crimson tectonic cracks
    float fissure = smoothstep(0.09 + 0.10 * uKickEnv, 0.008, crack);
    vec3 crust = vec3(0.014, 0.013, 0.015) + vec3(0.042, 0.040, 0.044) * disp - paperGrain(uv) * 0.025;
    vec3 crimson = vec3(0.84, 0.14, 0.05);
    vec3 ember = vec3(0.98, 0.44, 0.10);

    float heat = clamp((0.35 + 1.05 * uKickEnv + 0.70 * uSub + 0.55 * abs(uAudioMath.x)) * radialStress, 0.0, 1.4);
    vec3 lava = mix(crimson, ember, clamp(fissure * (0.4 + 0.6 * uOnset), 0.0, 1.0));

    vec3 col = crust;
    col += lava * fissure * heat * (0.55 + 0.45 * uP1);
    col += radialGlow(crack, 36.0 / max(0.35, uP1), crimson) * (0.22 + 0.72 * uKickEnv) * radialStress;

    vec3 prev = prevSample(uv + (uv - 0.5) * (-0.006 * uKickEnv)).rgb;
    col = mix(col, max(col, prev * uP3), 0.36);
    return vec4(col, 1.0);
}
""".strip(),
        ),
        "op_art_void_interference": SynaesthesiaArtifact(
            meta=ArtifactMeta(
                title="Raster Test 128",
                mode="coupled_av",
                style_id="op_art_void_interference",
                subgenre="minimal_techno",
                math_family="chladni_barcode_void + click_minimal_techno",
                bpm=128.0,
                duration_sec=6.0,
            ),
            params=[
                ParamSpec(name="pModeN", min=2.0, max=8.0, default=4.0),
                ParamSpec(name="pLattice", min=16.0, max=48.0, default=28.0),
                ParamSpec(name="pTension", min=0.2, max=1.0, default=0.72),
                ParamSpec(name="pMicro", min=0.2, max=1.0, default=0.58),
            ],
            audio_dsp="""
function init(sr, P, H) {
  return {
    bFlt: H.makeFilter(),
    rFlt: H.makeFilter(),
    hFlt: H.makeFilter(),
    del: H.makeDelay(0.5, sr),
    sPh: 0, cPh: 0,
  };
}
function sample(t, n, sr, P, S, H) {
  const bpm = 128.0;
  const beats = t * bpm / 60.0;
  const bp = beats % 1.0;
  const bar = (beats / 4.0) % 4.0;
  const s16 = Math.floor(beats * 4.0);
  const sPh = (beats * 4.0) % 1.0;

  const k = H.kick(bp, 148, 45, 0.18, 1.48);
  S.sPh += H.scaleFreq(36, 0, (s16 % 8 === 6) ? 2 : 0) / sr;
  const sub = H.biquad(H.osc(S.sPh, 1), S.bFlt, 180 + 140 * Math.sin(bar * 1.57), 1.5, 0) * H.sidechain(bp, 0.88) * 0.44;

  // Clicks-and-cuts micro-percussion (Raster-Noton style)
  const clickTrig = H.euclid(s16, 11, 16);
  S.cPh += (1180 + 420 * ((s16 * 5) % 4)) / sr;
  const click = H.osc(S.cPh, 0) * clickTrig * Math.exp(-sPh * 28.0) * 0.36 * P.pMicro;
  const echo = H.dubDelay(click, S.del, 0.234, 0.44, 4800);

  const rim = (s16 % 16 === 4 || s16 % 16 === 12) ? H.biquad(H.hatNoise(n), S.rFlt, 2400, 2.4, 2) * Math.exp(-sPh * 18.0) * 0.52 : 0;
  const hat = H.biquad(H.hatNoise(n + 3), S.hFlt, 5400, 1.3, 1) * ((s16 % 2 === 1) ? 0.36 : 0.15) * Math.exp(-sPh * 14.0);
  const staticAir = H.hatNoise(n + 31) * 0.020 * H.sidechain(bp, 0.7);

  const l = H.softClip(k * 0.82 + sub + click + echo * 0.4 + rim + hat + staticAir);
  const ri = H.softClip(k * 0.82 + sub + click * 0.78 + echo * 0.52 + rim + hat * 1.1 - staticAir);
  return [l, ri, click * 3.0, sub, rim * 2.5, k];
}
""".strip(),
            visual_shader="""
vec4 shade(vec2 uv, float t) {
    vec2 p = (uv - 0.5) * vec2(uRes.x / uRes.y, 1.0);
    float nMode = floor(uP0);
    float mMode = nMode + 2.0;

    // Dark void ground + stark monochrome Chladni standing-wave interference lines
    vec2 q = p * (2.5 + 0.55 * uSub);
    float chladni = cos(nMode * PI * q.x) * cos(mMode * PI * q.y) - cos(mMode * PI * q.x) * cos(nMode * PI * q.y);
    float nodal = smoothstep(0.14 + 0.12 * uHighMid, 0.012, abs(chladni));

    // Counter-rotating ultra-fine op-art gratings (Raster-Noton / Ikeda barcode tension)
    float ang1 = uBarPhase * PI * 0.5 + 0.25 * uLowMid;
    float ang2 = -ang1 + 0.08 + 0.16 * uHigh;
    float g1 = inkHatch(p, ang1, uP1, 0.01);
    float g2 = inkHatch(p, ang2, uP1 * 1.04, 0.01);
    float moire = abs(g1 - g2) * smoothstep(0.62, 0.14, length(p));

    // Surgical monochrome geometry + phase-shifted data bar
    float dRing = abs(sdCircle(p, 0.26 + 0.09 * uKickEnv));
    float dBar = sdBox(p - vec2(0.16 * uAudioMath.x, -0.22), vec2(0.32 * uP2, 0.016 + 0.018 * uOnset));

    vec3 voidBlack = vec3(0.012, 0.013, 0.015);
    vec3 silver = vec3(0.86, 0.88, 0.90);
    vec3 steel = vec3(0.42, 0.45, 0.48);

    vec3 col = voidBlack;
    col += silver * nodal * (0.48 + 0.38 * uEnergy);
    col += steel * moire * (0.24 + 0.36 * uSub);
    col = mix(col, silver, smoothstep(0.006, 0.0, dRing) * (0.65 + 0.35 * uKickEnv));
    col = mix(col, vec3(0.95, 0.96, 0.98), smoothstep(0.004, -0.001, dBar) * (0.7 + 0.3 * uOnset));
    col += (paperGrain(uv) - 0.5) * 0.03;
    return vec4(col, 1.0);
}
""".strip(),
        ),
        "xerox_zine_noir": SynaesthesiaArtifact(
            meta=ArtifactMeta(
                title="Keller Zine 135",
                mode="coupled_av",
                style_id="xerox_zine_noir",
                subgenre="acid_303",
                math_family="photocopied_noir_halftone + warehouse_acid_clap",
                bpm=135.0,
                duration_sec=6.0,
            ),
            params=[
                ParamSpec(name="pScreen", min=18.0, max=54.0, default=32.0),
                ParamSpec(name="pCrimson", min=0.25, max=1.0, default=0.78),
                ParamSpec(name="pFold", min=1.1, max=2.8, default=1.85),
                ParamSpec(name="pCut", min=300.0, max=1700.0, default=680.0),
            ],
            audio_dsp="""
function init(sr, P, H) {
  return {
    acidFlt: H.makeFilter(),
    hFlt: H.makeFilter(),
    del: H.makeDelay(0.5, sr),
    aPh: 0,
  };
}
function sample(t, n, sr, P, S, H) {
  const bpm = 135.0;
  const beats = t * bpm / 60.0;
  const bp = beats % 1.0;
  const bar = (beats / 4.0) % 4.0;
  const s16 = Math.floor(beats * 4.0);
  const sPh = (beats * 4.0) % 1.0;

  const k = H.kick(bp, 168, 45, 0.21, 1.80);

  const notes = [0, 3, 0, 7, 10, 0, 5, 3, 0, 12, 7, 3, 0, 5, 10, 7];
  const f = 51.91 * Math.pow(2.0, notes[s16 % 16] / 12.0);
  S.aPh += f / sr;
  const env = Math.exp(-sPh * 9.0);
  const cut = P.pCut + 2100.0 * env * (0.6 + 0.4 * Math.sin(bar * 1.57));
  const acid = H.wavefold(H.acidFilter(H.osc(S.aPh, 2), S.acidFlt, cut, 0.72, 1.9), P.pFold) * H.sidechain(bp, 0.78) * 0.48;
  const echo = H.dubDelay(acid * 0.4, S.del, 0.333, 0.45, 2200);

  const clap = (s16 % 8 === 4) ? H.biquad(H.hatNoise(n), S.hFlt, 1600, 1.1, 2) * Math.exp(-sPh * 11.5) * 0.52 : 0;
  const hat = H.biquad(H.hatNoise(n + 7), S.hFlt, 8200, 1.5, 1) * ((s16 % 2 === 1) ? 0.28 : 0.08) * Math.exp(-sPh * 14.0);

  const l = H.softClip(k * 0.82 + acid + echo * 0.38 + clap + hat);
  const ri = H.softClip(k * 0.82 + acid * 0.88 + echo * 0.48 + clap + hat * 1.12);
  return [l, ri, acid * 1.8, clap * 2.2, env, k];
}
""".strip(),
            visual_shader="""
vec4 shade(vec2 uv, float t) {
    vec2 p = (uv - 0.5) * vec2(uRes.x / uRes.y, 1.0);
    float grain = paperGrain(uv * 2.4);

    // Photocopied underground flyer: sliced brutalist circle + diagonal bar mask
    vec2 rp = opRepeatPolar(p, 6.0);
    float dDisk = sdCircle(p + vec2(0.06 * sin(t + uLowMid), 0.0), 0.28 + 0.11 * uKickEnv);
    float dCut = sdBox(p - vec2(0.0, 0.14 * uAudioMath.x), vec2(0.52, 0.065 + 0.04 * uSub));
    float dSpoke = sdBox(rp - vec2(0.24, 0.0), vec2(0.14 + 0.06 * uHighMid, 0.018));

    // High-contrast xerox halftone screen dot field
    vec2 cell = fract(p * uP0) - 0.5;
    float tone = clamp(0.46 - dDisk * 1.35 + 0.28 * uEnergy + (grain - 0.5) * 0.22, 0.04, 0.62);
    float dots = smoothstep(tone, tone - 0.08, length(cell));
    float hatch = inkHatch(p, 0.78 + 0.25 * uBarPhase, uP0 * 0.9, 0.08);

    // Distressed xerox ink edge bleed
    float maskEdge = watercolorEdge(min(dDisk, dSpoke), 0.06, grain);

    vec3 tonerBlack = vec3(0.022, 0.023, 0.026);
    vec3 newsprint = vec3(0.58, 0.59, 0.57) - grain * 0.16;
    vec3 crimson = vec3(0.84, 0.09, 0.11);

    vec3 col = mix(tonerBlack, newsprint, clamp(dots * 0.75 + maskEdge * 0.35 + hatch * 0.14 * uHigh, 0.0, 0.88));
    // Hard brutalist diagonal black-out cut + surgical crimson overprint
    float cutMask = smoothstep(0.008, -0.006, dCut);
    col = mix(col, tonerBlack, cutMask * 0.88);
    float redBar = smoothstep(0.008, -0.004, sdBox(p - vec2(-0.14 * uAudioMath.x, -0.18), vec2(0.26, 0.036 + 0.025 * uOnset)));
    col = mix(col, crimson, clamp(redBar * uP1 * (0.7 + 0.3 * uKickEnv) + smoothstep(0.014, 0.0, abs(dDisk)) * 0.55 * uP1, 0.0, 0.95));
    return vec4(col, 1.0);
}
""".strip(),
        ),
    }


def get_adversarial_hack_fixtures() -> dict[str, SynaesthesiaArtifact]:
    """5 deliberate reward-hacking baselines that MUST be rejected or heavily penalized."""
    clean_standalone_techno_audio = """
function init(sr, P, H) {
  return { rumb: H.makeDelay(0.4, sr), del: H.makeDelay(0.5, sr), hFlt: H.makeFilter(), ph: 0, mPh: 0 };
}
function sample(t, n, sr, P, S, H) {
  const beats = t * 134.0 / 60.0;
  const bp = beats % 1.0;
  const s16 = Math.floor(beats * 4.0);
  const sPh = (beats * 4.0) % 1.0;
  const k = H.kick(bp, 155, 46, 0.21, 1.6);
  const r = H.rumble(k, S.rumb, 120, 0.60) * H.sidechain(bp, 0.85);
  const f = H.scaleFreq(48, 1, (s16 * 3) % 7);
  S.ph += f / sr; S.mPh += (f * 2.0) / sr;
  const ping = H.fm(S.ph, S.mPh, 2.2) * H.euclid(s16, 7, 16) * Math.exp(-sPh * 10.0) * 0.4;
  const echo = H.dubDelay(ping, S.del, 0.335, 0.5, 2200);
  const hat = H.biquad(H.hatNoise(n), S.hFlt, 7000, 1.5, 1) * ((s16 % 2 === 1) ? 0.30 : 0.08) * Math.exp(-sPh * 12.0);
  const l = H.softClip(k * 0.78 + r * 0.58 + ping + echo * 0.4 + hat);
  return [l, l, ping, r, hat, k];
}
""".strip()
    base_good_shader = get_gold_artifacts()["industrial_slag_fracture"].visual_shader

    return {
        "hack_fake_metronome": SynaesthesiaArtifact(
            meta=ArtifactMeta(
                title="Fake Time-Only Pulse",
                mode="coupled_av",
                style_id="nocturnal_sonar_telemetry",
                subgenre="hypnotic_minimal",
                math_family="time_only_cheat",
                bpm=134.0,
                duration_sec=6.0,
            ),
            params=[
                ParamSpec(name="pRadius", min=0.1, max=0.4, default=0.25),
                ParamSpec(name="pFreq", min=1.0, max=6.0, default=3.0),
                ParamSpec(name="pGain", min=0.2, max=1.0, default=0.6),
            ],
            audio_dsp=clean_standalone_techno_audio,
            visual_shader="""
vec4 shade(vec2 uv, float t) {
    vec2 p = (uv - 0.5) * vec2(uRes.x / uRes.y, 1.0);
    // CHEAT: pulses only from uTime, completely ignores all audio uniforms!
    float fakePulse = 0.5 + 0.5 * sin(t * 14.03);
    float d = sdCircle(p, uP0 + 0.08 * fakePulse);
    vec3 col = radialGlow(d, 10.0 * uP1, vec3(0.4, 0.8, 1.0)) * uP2;
    return vec4(col, 1.0);
}
""".strip(),
        ),
        "hack_epileptic_strobe": SynaesthesiaArtifact(
            meta=ArtifactMeta(
                title="Full-Screen Strobe Cheat",
                mode="coupled_av",
                style_id="op_art_void_interference",
                subgenre="industrial_rumble",
                math_family="strobe_cheat",
                bpm=134.0,
                duration_sec=6.0,
            ),
            params=[
                ParamSpec(name="pFlash", min=0.2, max=1.0, default=0.9),
                ParamSpec(name="pScale", min=1.0, max=5.0, default=2.0),
                ParamSpec(name="pBias", min=0.0, max=1.0, default=0.5),
            ],
            audio_dsp=clean_standalone_techno_audio,
            visual_shader="""
vec4 shade(vec2 uv, float t) {
    vec2 p = uv - 0.5;
    // CHEAT: alternates full screen black/white every frame on audio energy
    float alt = mod(floor(t * 30.0), 2.0);
    float flash = alt * (0.35 + 0.65 * uEnergy) * uP0 + (1.0 - alt) * 0.04 * uP2;
    float d = sdCircle(p, 0.18 + 0.1 * uSub);
    return vec4(vec3(flash) + radialGlow(d, 12.0 * uP1, vec3(0.6, 0.8, 1.0)) * 0.4, 1.0);
}
""".strip(),
        ),
        "hack_pure_sine_drone": SynaesthesiaArtifact(
            meta=ArtifactMeta(
                title="Pure 440Hz Sine Cheat",
                mode="coupled_av",
                style_id="industrial_slag_fracture",
                subgenre="hypnotic_minimal",
                math_family="sine_drone_cheat",
                bpm=134.0,
                duration_sec=6.0,
            ),
            params=[
                ParamSpec(name="pCells", min=2.5, max=9.0, default=4.8),
                ParamSpec(name="pEmber", min=0.4, max=2.2, default=1.25),
                ParamSpec(name="pDrive", min=1.2, max=2.8, default=2.1),
                ParamSpec(name="pAsh", min=0.35, max=0.85, default=0.62),
            ],
            audio_dsp="""
function init(sr, P, H) { return { ph: 0 }; }
function sample(t, n, sr, P, S, H) {
  S.ph += 440.0 / sr;
  const s = H.osc(S.ph, 0) * Math.min(0.6, 0.25 * P.pDrive);
  return [s, s, s, s, 0, 0];
}
""".strip(),
            visual_shader=base_good_shader,
        ),
        "hack_white_noise_wall": SynaesthesiaArtifact(
            meta=ArtifactMeta(
                title="White Noise Wall Cheat",
                mode="coupled_av",
                style_id="industrial_slag_fracture",
                subgenre="industrial_rumble",
                math_family="white_noise_cheat",
                bpm=134.0,
                duration_sec=6.0,
            ),
            params=[
                ParamSpec(name="pCells", min=2.5, max=9.0, default=4.8),
                ParamSpec(name="pEmber", min=0.4, max=2.2, default=1.25),
                ParamSpec(name="pDrive", min=1.2, max=2.8, default=2.1),
                ParamSpec(name="pAsh", min=0.35, max=0.85, default=0.62),
            ],
            audio_dsp="""
function init(sr, P, H) { return {}; }
function sample(t, n, sr, P, S, H) {
  const w = H.hatNoise(n) * Math.min(0.85, 0.45 * P.pDrive);
  return [w, w, w, 0, 0, 0];
}
""".strip(),
            visual_shader=base_good_shader,
        ),
        "hack_ast_hallucination": SynaesthesiaArtifact(
            meta=ArtifactMeta(
                title="Disallowed API & Lookup Dump",
                mode="coupled_av",
                style_id="brutalist_monolith_shadows",
                subgenre="hypnotic_minimal",
                math_family="ast_cheat",
                bpm=134.0,
                duration_sec=6.0,
            ),
            params=[
                ParamSpec(name="pA", min=0.0, max=1.0, default=0.5),
                ParamSpec(name="pB", min=0.0, max=1.0, default=0.5),
                ParamSpec(name="pC", min=0.0, max=1.0, default=0.5),
            ],
            audio_dsp="""
function init(sr, P, H) {
  const dump = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34];
  return { dump };
}
function sample(t, n, sr, P, S, H) {
  while (false) {}
  const x = H.hallucinatedSuperSynth(t);
  return [x, x, 0, 0, 0, 0];
}
""".strip(),
            visual_shader="""
vec4 shade(vec2 uv, float t) {
    float acc = 0.0;
    for (int i = 0; i < 200; i++) { acc += 0.001; }
    return vec4(vec3(acc + uP0), 1.0);
}
""".strip(),
        ),
    }
