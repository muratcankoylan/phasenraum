// PHASENRAUM v2 Locked Macro-Fluid Optical & Liquid-Pigment GLSL Prelude.
// Host prepends `#version 330 core` (ModernGL) or `#version 300 es\nprecision highp float;` (WebGL2).
//
// Unified aesthetic language inspired by macro liquid-paint photography:
// viscous immiscible mineral pigments, metallic mica dust, obsidian ink-in-water blooms,
// molten copper/pewter/mercury heightfield folds, 3D wet specular normals, and smooth zero-cut morphing.

in vec2 vUv;
out vec4 fragColor;

uniform vec2 uRes;
uniform float uTime;
uniform float uSongTime;
uniform float uSongProgress;
uniform float uChapterProgress;
uniform float uBeatPhase;
uniform float uBarPhase;

// Real-time / timeline-locked acoustic telemetry [0..1]
uniform float uSub;
uniform float uLowMid;
uniform float uHighMid;
uniform float uHigh;
uniform float uEnergy;
uniform float uKickEnv;
uniform float uOnset;
uniform float uHarmonic;
uniform float uPercussive;
uniform float uCentroid;
uniform float uSectionEnergy;

// Smoothly Hermite-morphed continuous visual chapter uniforms (zero hard cuts)
uniform vec4 uMotif0;       // (dust_nebula, obsidian_spark, ink_iris, gold_mica)
uniform float uMotif1;      // mercury_copper
uniform vec3 uCVoid;        // Deep obsidian / substrate shadow tone
uniform vec3 uCBody;        // Dominant mineral / terracotta / pewter pigment
uniform vec3 uCMica;        // Secondary gold / copper / ochre metallic suspension
uniform vec3 uCHighlight;   // Wet specular & bioluminescent highlight pigment

uniform float uViscosity;
uniform float uTurbulence;
uniform float uFlowSpeed;
uniform float uFoldScale;
uniform float uGloss;
uniform float uMicaSparkle;
uniform float uIrisRadius;
uniform float uRelief;
uniform float uReactivity;
uniform float uVoidMask;

// Live performance parameters [p0..p4]
uniform float uP0;
uniform float uP1;
uniform float uP2;
uniform float uP3;
uniform float uP4;

// Ping-pong liquid advection memory
uniform sampler2D uPrevFrame;

const float PI = 3.14159265359;
const float TAU = 6.28318530718;

// --- Core Noise & Incompressible Curl Fluid Primitives ---

float mfHash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec2 mfHash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

float mfNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float a = mfHash12(i);
    float b = mfHash12(i + vec2(1.0, 0.0));
    float c = mfHash12(i + vec2(0.0, 1.0));
    float d = mfHash12(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// 1. fbm(p, oct): Smooth multi-octave organic turbulence
float fbm(vec2 p, int oct) {
    float v = 0.0;
    float amp = 0.52;
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    for (int i = 0; i < 6; i++) {
        if (i >= oct) break;
        v += amp * mfNoise(p);
        p = rot * p * 2.03 + vec2(13.7, -9.2);
        amp *= 0.5;
    }
    return v;
}

// 2. ridgedFbm(p, oct): Sharp viscous paint crests and surface-tension ridges
float ridgedFbm(vec2 p, int oct) {
    float v = 0.0;
    float amp = 0.56;
    float weight = 1.0;
    mat2 rot = mat2(0.82, -0.57, 0.57, 0.82);
    for (int i = 0; i < 6; i++) {
        if (i >= oct) break;
        float n = 1.0 - abs(mfNoise(p) * 2.0 - 1.0);
        n = n * n * weight;
        weight = clamp(n * 1.8, 0.15, 1.0);
        v += n * amp;
        p = rot * p * 2.07 + vec2(-7.3, 11.1);
        amp *= 0.48;
    }
    return v;
}

// 3. curlFlow(p, t): Divergence-free incompressible swirl velocity
vec2 curlFlow(vec2 p, float t) {
    float e = 0.06;
    vec2 drift = vec2(t * 0.08, -t * 0.06);
    float n1 = fbm(p + vec2(0.0, e) + drift, 3);
    float n2 = fbm(p - vec2(0.0, e) + drift, 3);
    float n3 = fbm(p + vec2(e, 0.0) + drift, 3);
    float n4 = fbm(p - vec2(e, 0.0) + drift, 3);
    return vec2((n1 - n2), -(n3 - n4)) / (2.0 * e);
}

// 4. fluidWarp(p, t, turb, speed): 3-stage viscous domain-warped liquid advection
// Returns vec3(warpedHeight, foldPigment, shearTension)
vec3 fluidWarp(vec2 p, float t, float turb, float speed) {
    float ts = t * speed * 0.16;
    vec2 q = vec2(
        fbm(p + vec2(0.0, ts), 4),
        fbm(p + vec2(5.2, 1.3 - ts * 0.8), 4)
    );
    vec2 c = curlFlow(p * 0.85 + q * 1.4, t * speed) * 0.28 * turb;
    vec2 r = vec2(
        fbm(p + (2.3 + 0.9 * turb) * q + c + vec2(1.7, 9.2 + ts * 0.6), 4),
        fbm(p + (2.3 + 0.9 * turb) * q - c + vec2(8.3, 2.8 - ts * 0.5), 4)
    );
    float h = fbm(p + (2.1 + 0.7 * turb) * r, 4);
    float ridge = ridgedFbm(p * 1.15 + 2.4 * r - 0.6 * q, 4);
    float shear = clamp(length(r - q) * 1.15, 0.0, 1.0);
    return vec3(mix(h, ridge, 0.42), clamp(r.x * 0.7 + r.y * 0.45, 0.0, 1.0), shear);
}

// 5. dropletLens(p, center, radius): Organic surface-tension oil droplet with soft meniscus
vec2 dropletLens(vec2 p, vec2 center, float radius) {
    vec2 dp = p - center;
    float wobble = (fbm(dp * 12.0 + center * 7.0, 3) - 0.5) * radius * 0.22;
    float d = length(dp) + wobble;
    float normR = clamp(d / max(0.004, radius), 0.0, 1.5);
    float dome = sqrt(max(0.0, 1.0 - min(1.0, normR) * min(1.0, normR))) * smoothstep(1.04, 0.88, normR);
    float rim = exp(-pow((normR - 0.90) * 9.0, 2.0)) * 0.45;
    return vec2(dome, rim);
}

// 6. filamentRidge(p, t, scale): Stretched viscous copper/oil membrane bridges & fine tendrils
float filamentRidge(vec2 p, float t, float scale) {
    vec2 w = curlFlow(p * scale * 0.6, t) * 0.35;
    float r1 = ridgedFbm(p * scale + w, 4);
    float r2 = ridgedFbm(p * scale * 1.7 - w * 1.3 + vec2(3.1, -4.7), 3);
    float bridge = smoothstep(0.56, 0.88, r1) * 0.75 + smoothstep(0.62, 0.92, r2) * 0.45;
    return clamp(bridge, 0.0, 1.0);
}

// 7. micaGlint(p, normal, t, density): Fine photographic pearlescent mica dust shimmer
float micaGlint(vec2 p, vec3 normal, float t, float density) {
    vec2 g = p * 230.0;
    vec2 cell = floor(g);
    vec2 f = fract(g) - 0.5;
    vec2 rnd = mfHash22(cell);
    float flakeShape = smoothstep(0.44, 0.06, length(f - (rnd - 0.5) * 0.32));
    vec3 flakeN = normalize(vec3((rnd - 0.5) * 1.4, 1.0));
    vec3 viewDir = normalize(vec3(0.18 * sin(t * 0.25), 0.14 * cos(t * 0.21), 1.0));
    vec3 halfV = normalize(viewDir + normalize(vec3(0.45, 0.55, 0.85)));
    float spark = pow(max(0.0, dot(normalize(normal + flakeN * 0.45), halfV)), 22.0);
    float gate = smoothstep(1.0 - clamp(density * 0.48, 0.02, 0.58), 1.0, mfHash12(cell + 19.3));
    return flakeShape * spark * gate * (0.65 + 0.35 * sin(t * 2.4 + rnd.x * TAU));
}

// 8. inkIrisField(p, t, radius, pulse): Macro ink-drop shockwave with capillary feathering
// Returns vec3(height, ringPigment, radialTendrils)
vec3 inkIrisField(vec2 p, float t, float radius, float pulse) {
    float r = length(p);
    float ang = atan(p.y, p.x);
    float feather = fbm(vec2(ang * 4.5, r * 6.5 - t * 0.35), 4);
    float rays = ridgedFbm(vec2(cos(ang) * 3.8, sin(ang) * 3.8) + vec2(r * 2.2 - t * 0.2), 4);
    float effR = radius + 0.065 * pulse + (feather - 0.5) * 0.11;
    float coreVoid = smoothstep(effR * 0.55, effR * 0.12, r);
    float ring1 = exp(-pow((r - effR) * 10.5, 2.0));
    float ring2 = exp(-pow((r - effR * 0.68) * 13.0, 2.0)) * 0.78;
    float halo = smoothstep(effR * 1.85, effR * 0.82, r) * smoothstep(effR * 0.45, effR * 0.95, r) * rays;
    float h = ring1 * 0.85 + ring2 * 0.55 + halo * 0.42 - coreVoid * 0.35;
    float pig = clamp(ring1 * 0.95 + ring2 * 0.65 + halo * 0.55, 0.0, 1.0);
    return vec3(h, pig, clamp(halo, 0.0, 1.0));
}

// 9. prevAdvect(uv, vel, decay): Reads ping-pong fluid history along local curl velocity
vec3 prevAdvect(vec2 uv, vec2 vel, float decay) {
    vec2 prevUv = clamp(uv - vel, vec2(0.002), vec2(0.998));
    return texture(uPrevFrame, prevUv).rgb * clamp(decay, 0.0, 0.96);
}

// 10. Unified Macro-Fluid Physical Basis (smoothly combines all 5 motifs via uMotif0 / uMotif1)
// Models can invoke this directly inside songField(p, t) and sculpt/modulate it per song.
vec3 macroFluidBase(vec2 p, float t) {
    float react = uReactivity;
    float speed = uFlowSpeed * (0.65 + 0.55 * uHarmonic + 0.35 * uEnergy * react);
    float turb = uTurbulence * (0.72 + 0.58 * uPercussive * react + 0.35 * uSub * react);
    vec2 sp = p * uFoldScale;

    // 1) Dust Nebula: slow fine mineral clouds
    float dustH = fbm(sp * 1.35 + vec2(t * 0.045, -t * 0.03), 5);
    float dustPig = fbm(sp * 2.1 - vec2(t * 0.03, t * 0.04), 4);

    // 2) Obsidian Spark: deep dark void with warm submerged point flare & silky mist
    float sparkR = length(p - vec2(0.06 * sin(t * 0.28), 0.04 * cos(t * 0.22)));
    float sparkMist = fbm(p * 7.5 + vec2(t * 0.07, -t * 0.05), 4);
    float sparkGlow = exp(-sparkR * (4.0 - 1.3 * uKickEnv * react)) * (0.72 + 0.55 * sparkMist);
    float sparkH = sparkGlow * 0.78 + sparkMist * 0.14 * smoothstep(0.85, 0.05, sparkR);

    // 3) Ink Iris: blooming macro shockwave + feathered tendrils
    vec3 iris = inkIrisField(p, t * speed, uIrisRadius, (uKickEnv * 0.75 + uSub * 0.45) * react);

    // 4) Gold Mica: rippling metallic liquid leaf texture
    vec3 micaWarp = fluidWarp(sp * 1.45, t, 0.55 + 0.45 * uCentroid, speed * 0.8);
    float micaRipple = ridgedFbm(sp * 2.6 + micaWarp.xy * 1.1 + vec2(0.0, t * 0.09), 4);
    float micaH = mix(micaWarp.x, micaRipple, 0.55);

    // 5) Mercury & Molten Copper Folds: glossy immiscible liquid pools + filaments
    vec3 merc = fluidWarp(sp * 0.92, t, turb, speed);
    float fil = filamentRidge(sp * 0.85, t * speed, 1.35);
    vec2 drop = dropletLens(p, vec2(0.18 * sin(t * 0.19), -0.12 * cos(t * 0.15)), 0.11 + 0.04 * uSub * react);
    float mercH = merc.x * 0.78 + fil * 0.34 + drop.x * 0.45;
    float mercPig = clamp(merc.y * 0.75 + merc.z * 0.35 + drop.y * 0.35, 0.0, 1.0);
    float mercRidge = clamp(fil * 0.75 + merc.z * 0.4 + drop.y * 0.6, 0.0, 1.0);

    // Seamless continuous blend across all 5 motifs (zero hard cuts)
    float h = uMotif0.x * dustH
            + uMotif0.y * sparkH
            + uMotif0.z * iris.x
            + uMotif0.w * micaH
            + uMotif1   * mercH;
    float pig = uMotif0.x * dustPig
              + uMotif0.y * clamp(sparkGlow * 1.15, 0.0, 1.0)
              + uMotif0.z * iris.y
              + uMotif0.w * clamp(micaWarp.y * 0.85 + 0.15 * micaRipple, 0.0, 1.0)
              + uMotif1   * mercPig;
    float ridge = uMotif0.x * (dustH * 0.35)
                + uMotif0.y * (sparkMist * 0.55 * smoothstep(0.75, 0.05, sparkR))
                + uMotif0.z * iris.z
                + uMotif0.w * (micaRipple * 0.75)
                + uMotif1   * mercRidge;

    return vec3(h, clamp(pig, 0.0, 1.0), clamp(ridge, 0.0, 1.0));
}

// 11. ACES Filmic Tone Mapping for cinematic macro-photography contrast
vec3 acesToneMap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// --- LIVE-CODED MODEL CHOREOGRAPHY INJECTED BELOW ---
// Must define:
//   vec3 songField(vec2 p, float t) -> vec3(height, pigmentMix, ridgeMask)
//   vec3 songGrade(vec3 litCol, vec3 normal, float height, float pigment, float ridge, vec2 uv, float t)
// {{MODEL_SHADER}}

void main() {
    vec2 p = (vUv - 0.5) * vec2(uRes.x / max(1.0, uRes.y), 1.0);
    float eps = 2.2 / max(256.0, min(uRes.x, uRes.y));

    vec3 fC = songField(p, uTime);
    vec3 fX = songField(p + vec2(eps, 0.0), uTime);
    vec3 fY = songField(p + vec2(0.0, eps), uTime);

    float h = fC.x;
    float pig = clamp(fC.y, 0.0, 1.0);
    float ridge = clamp(fC.z, 0.0, 1.0);

    // Physical 3D wet liquid heightfield normal
    float reliefScale = max(0.2, uRelief) * 2.6;
    vec3 N = normalize(vec3((h - fX.x) * reliefScale / eps * 0.008, (h - fY.x) * reliefScale / eps * 0.008, 1.0));
    vec3 V = normalize(vec3(-p * 0.35, 1.0));

    // Studio macro dual-light rig (warm overhead softbox + cool grazing rim)
    vec3 L1 = normalize(vec3(0.42 + 0.18 * sin(uTime * 0.17), 0.58, 0.72));
    vec3 L2 = normalize(vec3(-0.62, -0.34 + 0.15 * cos(uTime * 0.13), 0.52));

    float diff1 = max(0.0, dot(N, L1));
    float diff2 = max(0.0, dot(N, L2));
    vec3 H1 = normalize(L1 + V);
    vec3 H2 = normalize(L2 + V);

    float glossExp = mix(10.0, 92.0, clamp(uGloss * 0.75, 0.0, 1.0));
    float spec1 = pow(max(0.0, dot(N, H1)), glossExp) * uGloss * (0.75 + 0.45 * uKickEnv * uReactivity);
    float spec2 = pow(max(0.0, dot(N, H2)), glossExp * 0.55) * uGloss * 0.48;
    float fresnel = pow(1.0 - max(0.0, dot(N, V)), 3.2);

    // Immiscible mineral pigment stratification + deep obsidian oil cavity occlusion
    float cavity = smoothstep(0.10, 0.82, h);
    vec3 baseCol = mix(uCVoid, uCBody, smoothstep(0.14, 0.74, pig));
    baseCol = mix(baseCol, uCMica, smoothstep(0.46, 0.90, ridge * 0.74 + pig * 0.42) * (0.55 + 0.45 * uHarmonic));
    baseCol *= mix(0.16, 1.24, cavity);

    // Wet metallic studio lighting + liquid environment reflection sheen + micro-mica glitter
    vec3 R = reflect(-V, N);
    float envRibbon = smoothstep(0.15, 0.88, 0.5 + 0.5 * sin(R.x * 4.2 + R.y * 2.8 + uTime * 0.15)) * pow(max(0.0, R.z), 1.4);
    vec3 lit = baseCol * (0.28 + 0.82 * diff1 + 0.26 * diff2);
    lit += uCHighlight * (spec1 * 0.98 + spec2 * 0.52);
    lit += mix(uCBody, uCHighlight, 0.65) * envRibbon * uGloss * 0.34;
    lit += mix(uCMica, uCHighlight, 0.55) * fresnel * (0.26 + 0.50 * uGloss) * (0.65 + 0.5 * ridge);

    float glint = micaGlint(p * (0.85 + 0.25 * uFoldScale), N, uTime, uMicaSparkle * (0.52 + 0.68 * uCentroid + 0.40 * uHigh));
    lit += mix(uCMica, uCHighlight, 0.65) * glint * (0.48 + 0.68 * uMicaSparkle);

    // Smooth dark macro framing / void immersion for sparse chapters
    float radVignette = smoothstep(1.18, 0.18, length(p));
    lit *= mix(1.0, 0.22 + 0.78 * radVignette, clamp(uVoidMask * 0.85 + 0.22, 0.0, 1.0));

    // Model's song-specific live-coded grade & advection pass
    vec3 graded = songGrade(lit, N, h, pig, ridge, vUv, uTime);

    // Filmic ACES finish + ultra-fine analog film grain
    vec3 finalCol = acesToneMap(max(graded, vec3(0.0)));
    float grain = (mfHash12(vUv * uRes + fract(uTime * 17.3)) - 0.5) * 0.018;
    finalCol = clamp(finalCol + grain, 0.0, 1.0);
    fragColor = vec4(finalCol, 1.0);
}
