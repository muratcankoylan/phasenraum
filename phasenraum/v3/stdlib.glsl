// PHASENRAUM v3 Modular Creative-Coding GLSL Stdlib (Two-Pass Render Graph: Buffer A + Image).
// Host prepends `#version 330 core` (ModernGL) or `#version 300 es\nprecision highp float;` (WebGL2).
// Unlike v2, NO visual style or lighting rig is hardcoded in main(). Models have full creative control
// over raymarching, 3D SDFs, reaction-diffusion PDEs, volumetric lasers, LiDAR scans, CRT traces, or fluids.

in vec2 vUv;
out vec4 fragColor;

// Resolution, timeline, and beat/bar phase
uniform vec2 uRes;
uniform float uTime;
uniform float uSongTime;
uniform float uSongProgress;
uniform float uChapterProgress;
uniform float uBeatPhase;
uniform float uBarPhase;
uniform float uFrame;

// Real-time / timeline-locked acoustic envelopes [0..1]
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

// Smoothly quintic-Hermite-blended chapter choreography uniforms (zero hard cuts across full songs)
uniform vec3 uBgColor;
uniform vec3 uColorA;
uniform vec3 uColorB;
uniform vec3 uColorC;

uniform float uIntensity;
uniform float uDensity;
uniform float uSpeed;
uniform float uScale;
uniform float uMorph;
uniform float uContrast;
uniform float uGlow;
uniform float uReactivity;
uniform float uFeedback;
uniform float uCameraZ;

// Live interactive performance sliders [uP0..uP4]
uniform float uP0;
uniform float uP1;
uniform float uP2;
uniform float uP3;
uniform float uP4;

// Two-pass persistent render graph textures:
// - uBufferA: persistent RGBA16F simulation/feedback state (Gray-Scott PDEs, advection, phosphor decay)
// - uPrevImage: previous rendered final Image frame
uniform sampler2D uBufferA;
uniform sampler2D uPrevImage;

const float PI = 3.14159265359;
const float TAU = 6.28318530718;

// =========================================================================
// 1. Hashing, Value Noise, FBM, Ridged FBM, Curl Flow, Voronoi
// =========================================================================

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec2 hash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

vec3 hash33(vec3 p3) {
    p3 = fract(p3 * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yxx) * p3.zyx);
}

float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    return mix(
        mix(hash12(i), hash12(i + vec2(1.0, 0.0)), u.x),
        mix(hash12(i + vec2(0.0, 1.0)), hash12(i + vec2(1.0, 1.0)), u.x),
        u.y
    );
}

float fbm(vec2 p, int oct) {
    float v = 0.0;
    float amp = 0.52;
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    for (int i = 0; i < 6; i++) {
        if (i >= oct) break;
        v += amp * vnoise(p);
        p = rot * p * 2.03 + vec2(13.7, -9.2);
        amp *= 0.5;
    }
    return v;
}

float ridgedFbm(vec2 p, int oct) {
    float v = 0.0;
    float amp = 0.56;
    float weight = 1.0;
    mat2 rot = mat2(0.82, -0.57, 0.57, 0.82);
    for (int i = 0; i < 6; i++) {
        if (i >= oct) break;
        float n = 1.0 - abs(vnoise(p) * 2.0 - 1.0);
        n = n * n * weight;
        weight = clamp(n * 1.8, 0.15, 1.0);
        v += n * amp;
        p = rot * p * 2.07 + vec2(-7.3, 11.1);
        amp *= 0.48;
    }
    return v;
}

vec2 curlFlow(vec2 p, float t) {
    float e = 0.06;
    vec2 drift = vec2(t * 0.08, -t * 0.06);
    float n1 = fbm(p + vec2(0.0, e) + drift, 3);
    float n2 = fbm(p - vec2(0.0, e) + drift, 3);
    float n3 = fbm(p + vec2(e, 0.0) + drift, 3);
    float n4 = fbm(p - vec2(e, 0.0) + drift, 3);
    return vec2(n1 - n2, -(n3 - n4)) / (2.0 * e);
}

// Returns vec2(minDistToCell, cellEdgeDist)
vec2 voronoi(vec2 p) {
    vec2 n = floor(p);
    vec2 f = fract(p);
    float md = 8.0;
    float md2 = 8.0;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            vec2 g = vec2(float(i), float(j));
            vec2 o = hash22(n + g);
            vec2 r = g + o - f;
            float d = dot(r, r);
            if (d < md) {
                md2 = md;
                md = d;
            } else if (d < md2) {
                md2 = d;
            }
        }
    }
    return vec2(sqrt(md), sqrt(md2) - sqrt(md));
}

// =========================================================================
// 2. 3D SDF Primitives & Raymarching Transforms
// =========================================================================

mat2 rot2D(float a) {
    float c = cos(a);
    float s = sin(a);
    return mat2(c, -s, s, c);
}

float sdSphere(vec3 p, float r) {
    return length(p) - r;
}

float sdBox(vec3 p, vec3 b) {
    vec3 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}

float sdTorus(vec3 p, vec2 t) {
    vec2 q = vec2(length(p.xz) - t.x, p.y);
    return length(q) - t.y;
}

float sdCylinder(vec3 p, float h, float r) {
    vec2 d = abs(vec2(length(p.xz), p.y)) - vec2(r, h);
    return min(max(d.x, d.y), 0.0) + length(max(d, 0.0));
}

float sdOctahedron(vec3 p, float s) {
    p = abs(p);
    return (p.x + p.y + p.z - s) * 0.57735027;
}

float smin(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0) / max(1e-4, k);
    return min(a, b) - h * h * k * 0.25;
}

vec3 opRepLim(vec3 p, float s, vec3 lim) {
    return p - s * clamp(round(p / s), -lim, lim);
}

// =========================================================================
// 3. 2D Vector/Optics, Fluid Helpers, Color & Tone Mapping
// =========================================================================

float sdSegment(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a;
    vec2 ba = b - a;
    float h = clamp(dot(pa, ba) / max(1e-5, dot(ba, ba)), 0.0, 1.0);
    return length(pa - ba * h);
}

float glowLine(vec2 p, vec2 a, vec2 b, float width, float sharpness) {
    float d = sdSegment(p, a, b);
    return pow(clamp(width / (d + width), 0.0, 1.0), sharpness);
}

vec2 dropletLens(vec2 p, vec2 center, float radius) {
    vec2 dp = p - center;
    float wobble = (fbm(dp * 12.0 + center * 7.0, 3) - 0.5) * radius * 0.22;
    float d = length(dp) + wobble;
    float normR = clamp(d / max(0.004, radius), 0.0, 1.5);
    float dome = sqrt(max(0.0, 1.0 - min(1.0, normR) * min(1.0, normR))) * smoothstep(1.04, 0.88, normR);
    float rim = exp(-pow((normR - 0.90) * 9.0, 2.0)) * 0.45;
    return vec2(dome, rim);
}

float micaGlint(vec2 p, vec3 normal, float t, float density) {
    vec2 g = p * 220.0;
    vec2 cell = floor(g);
    vec2 f = fract(g) - 0.5;
    vec2 rnd = hash22(cell);
    float flake = smoothstep(0.44, 0.06, length(f - (rnd - 0.5) * 0.32));
    vec3 fn = normalize(vec3((rnd - 0.5) * 1.4, 1.0));
    vec3 halfV = normalize(vec3(0.45, 0.55, 1.25));
    float spark = pow(max(0.0, dot(normalize(normal + fn * 0.45), halfV)), 20.0);
    float gate = smoothstep(1.0 - clamp(density * 0.48, 0.02, 0.58), 1.0, hash12(cell + 19.3));
    return flake * spark * gate * (0.65 + 0.35 * sin(t * 2.4 + rnd.x * TAU));
}

vec3 paletteCos(float t, vec3 a, vec3 b, vec3 c, vec3 d) {
    return clamp(a + b * cos(TAU * (c * t + d)), 0.0, 1.0);
}

vec3 acesToneMap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// =========================================================================
// 4. Persistent Buffer A Simulation Helpers (Gray-Scott PDEs, Advection)
// =========================================================================

vec4 laplacianA(vec2 uv) {
    vec2 px = 1.0 / max(uRes, vec2(64.0));
    vec4 c  = texture(uBufferA, uv);
    vec4 n  = texture(uBufferA, uv + vec2(0.0, px.y));
    vec4 s  = texture(uBufferA, uv - vec2(0.0, px.y));
    vec4 e  = texture(uBufferA, uv + vec2(px.x, 0.0));
    vec4 w  = texture(uBufferA, uv - vec2(px.x, 0.0));
    vec4 ne = texture(uBufferA, uv + vec2(px.x, px.y));
    vec4 nw = texture(uBufferA, uv + vec2(-px.x, px.y));
    vec4 se = texture(uBufferA, uv + vec2(px.x, -px.y));
    vec4 sw = texture(uBufferA, uv + vec2(-px.x, -px.y));
    return (n + s + e + w) * 0.20 + (ne + nw + se + sw) * 0.05 - c;
}

vec4 advectA(vec2 uv, vec2 vel) {
    vec2 prevUv = clamp(uv - vel, vec2(0.002), vec2(0.998));
    return texture(uBufferA, prevUv);
}

// {{PASS_BODY}}
