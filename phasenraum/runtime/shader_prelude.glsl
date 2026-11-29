// PHASENRAUM Locked 14-Primitive Mathematical Material & Optics GLSL Prelude.
// Host prepends `#version 330 core` (ModernGL) or `#version 300 es\nprecision highp float;` (WebGL2).

in vec2 vUv;
out vec4 fragColor;

uniform vec2 uRes;
uniform float uTime;
uniform float uBpmNorm;
uniform float uBeatPhase;
uniform float uBarPhase;
uniform float uKickEnv;
uniform float uEnergy;
uniform float uSub;
uniform float uLowMid;
uniform float uHighMid;
uniform float uHigh;
uniform float uCentroid;
uniform float uOnset;
uniform vec4 uAudioMath;
uniform sampler2D uSpectrum;
uniform sampler2D uWaveform;
uniform sampler2D uPrevFrame;
uniform float uP0;
uniform float uP1;
uniform float uP2;
uniform float uP3;
uniform float uP4;

const float PI = 3.14159265359;
const float TAU = 6.28318530718;

float _pr_hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec2 _pr_hash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

float _pr_vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = _pr_hash12(i + vec2(0.0, 0.0));
    float b = _pr_hash12(i + vec2(1.0, 0.0));
    float c = _pr_hash12(i + vec2(0.0, 1.0));
    float d = _pr_hash12(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// 1. fbm(p, oct): fractional Brownian motion (oct clamped 1..6)
float fbm(vec2 p, int oct) {
    int count = clamp(oct, 1, 6);
    float v = 0.0;
    float amp = 0.5;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 6; i++) {
        if (i >= count) break;
        v += amp * _pr_vnoise(p);
        p = rot * p * 2.03 + vec2(13.7, 7.1);
        amp *= 0.5;
    }
    return v;
}

// 2. curlNoise(p): divergence-free 2D curl vector field
vec2 curlNoise(vec2 p) {
    float e = 0.015;
    float n1 = fbm(p + vec2(0.0, e), 3);
    float n2 = fbm(p - vec2(0.0, e), 3);
    float n3 = fbm(p + vec2(e, 0.0), 3);
    float n4 = fbm(p - vec2(e, 0.0), 3);
    return vec2((n1 - n2) / (2.0 * e), -(n3 - n4) / (2.0 * e));
}

// 3. voronoi(p): returns vec3(minDist, edgeDist, cellHash)
vec3 voronoi(vec2 p) {
    vec2 n = floor(p);
    vec2 f = fract(p);
    vec2 mg = vec2(0.0);
    vec2 mr = vec2(0.0);
    float md = 8.0;
    float id = 0.0;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            vec2 g = vec2(float(i), float(j));
            vec2 o = _pr_hash22(n + g);
            vec2 r = g + o - f;
            float d = dot(r, r);
            if (d < md) {
                md = d;
                mr = r;
                mg = g;
                id = _pr_hash12(n + g);
            }
        }
    }
    float edge = 8.0;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            vec2 g = mg + vec2(float(i), float(j));
            vec2 o = _pr_hash22(n + g);
            vec2 r = g + o - f;
            if (dot(mr - r, mr - r) > 0.00001) {
                edge = min(edge, dot(0.5 * (mr + r), normalize(r - mr)));
            }
        }
    }
    return vec3(sqrt(md), edge, id);
}

// 4. sdCircle(p, r)
float sdCircle(vec2 p, float r) {
    return length(p) - r;
}

// 5. sdSegment(p, a, b)
float sdSegment(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a;
    vec2 ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}

// 6. sdBox(p, b)
float sdBox(vec2 p, vec2 b) {
    vec2 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
}

// 7. opRepeatPolar(p, n): n-fold radial symmetry folding
vec2 opRepeatPolar(vec2 p, float n) {
    float count = max(1.0, n);
    float sector = TAU / count;
    float ang = atan(p.y, p.x);
    ang = mod(ang + 0.5 * sector, sector) - 0.5 * sector;
    return vec2(cos(ang), sin(ang)) * length(p);
}

// 8. opSmoothUnion(d1, d2, k)
float opSmoothUnion(float d1, float d2, float k) {
    float kk = max(k, 1e-4);
    float h = clamp(0.5 + 0.5 * (d2 - d1) / kk, 0.0, 1.0);
    return mix(d2, d1, h) - kk * h * (1.0 - h);
}

// 9. paperGrain(uv): fine archival cotton/drafting paper micro-texture
float paperGrain(vec2 uv) {
    float coarse = fbm(uv * 18.0, 3);
    float fine = _pr_vnoise(uv * 220.0);
    return mix(coarse, fine, 0.45);
}

// 10. inkHatch(uv, angle, density, jitter): precision technical/risograph hatching mask
float inkHatch(vec2 uv, float angle, float density, float jitter) {
    float c = cos(angle);
    float s = sin(angle);
    vec2 r = mat2(c, -s, s, c) * uv;
    float warp = (_pr_vnoise(r * vec2(12.0, 3.0)) - 0.5) * jitter;
    float stripes = sin((r.x + warp) * max(4.0, density) * PI);
    return smoothstep(0.65, 0.96, stripes);
}

// 11. watercolorEdge(d, bleed, grain): translucent pigment fill with capillary darkened rim
float watercolorEdge(float d, float bleed, float grain) {
    float b = max(0.004, bleed);
    float warped = d + (grain - 0.5) * b * 1.4;
    float fillMask = 1.0 - smoothstep(-b * 0.4, b, warped);
    float rim = exp(-pow(warped / (b * 0.45), 2.0)) * 0.45;
    return clamp(fillMask + rim, 0.0, 1.35);
}

// 12. radialGlow(d, falloff, col): physically motivated inverse-distance luminous bloom
vec3 radialGlow(float d, float falloff, vec3 col) {
    float dist = max(0.003, abs(d));
    float intensity = 1.0 / (1.0 + pow(dist * max(1.0, falloff), 1.85));
    return col * intensity;
}

// 13. cosPalette(t, a, b, c, d): IQ analytical cosine color palette
vec3 cosPalette(float t, vec3 a, vec3 b, vec3 c, vec3 d) {
    return a + b * cos(TAU * (c * t + d));
}

// 14. prevSample(uv): reads ping-pong feedback texture cleanly
vec4 prevSample(vec2 uv) {
    return texture(uPrevFrame, clamp(uv, 0.0, 1.0));
}

// --- MODEL CODE INJECTED BELOW ---
// {{MODEL_SHADER}}

void main() {
    vec4 col = shade(vUv, uTime);
    fragColor = vec4(clamp(col.rgb, 0.0, 1.0), 1.0);
}
