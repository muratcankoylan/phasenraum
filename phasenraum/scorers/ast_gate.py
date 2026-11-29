"""Static JS/GLSL allowlist gate, anti-lookup-table checks, and AST shingle diversity."""

from __future__ import annotations

import re

from phasenraum.schema import AstGateResult, SynaesthesiaArtifact

ALLOWED_DSP_PRIMITIVES = {
    "osc",
    "fm",
    "kick",
    "rumble",
    "acidFilter",
    "karplus",
    "euclid",
    "scaleFreq",
    "adsr",
    "sidechain",
    "biquad",
    "dubDelay",
    "wavefold",
    "softClip",
    "makeFilter",
    "makeDelay",
    "makeKarplus",
    "hatNoise",
}

ALLOWED_SHADER_PRIMITIVES = {
    "fbm",
    "curlNoise",
    "voronoi",
    "sdCircle",
    "sdSegment",
    "sdBox",
    "opRepeatPolar",
    "opSmoothUnion",
    "paperGrain",
    "inkHatch",
    "watercolorEdge",
    "radialGlow",
    "cosPalette",
    "prevSample",
}

_FORBIDDEN_JS_PATTERNS = [
    (re.compile(r"\bwhile\s*\("), "while loops are forbidden in audio_dsp"),
    (re.compile(r"\bdo\s*\{"), "do-while loops are forbidden in audio_dsp"),
    (re.compile(r"\b(?:eval|Function|import|require|process|globalThis|fetch|XMLHttpRequest|WebAssembly)\b"), "unsafe JS global/API in audio_dsp"),
    (re.compile(r"\b(?:__proto__|constructor\s*\[|prototype)\b"), "prototype access is forbidden in audio_dsp"),
]

_FORBIDDEN_GLSL_PATTERNS = [
    (re.compile(r"\bwhile\s*\("), "while loops are forbidden in visual_shader"),
    (re.compile(r"\bdo\s*\{"), "do-while loops are forbidden in visual_shader"),
    (re.compile(r"#\s*version\b"), "do not redeclare #version in visual_shader"),
    (re.compile(r"\bvoid\s+main\s*\("), "define shade(vec2 uv, float t), not void main()"),
    (re.compile(r"\buniform\s+"), "do not redeclare host uniforms in visual_shader"),
]

_ARRAY_LITERAL_RE = re.compile(r"\[([^\[\]]{20,})\]")
_GLSL_ARRAY_RE = re.compile(r"float\s*\[\s*(\d+)\s*\]|vec[234]\s*\[\s*(\d+)\s*\]")
_FOR_BOUND_RE = re.compile(r"for\s*\([^;]*;[^;]*(?:<=|<)\s*(\d+(?:\.\d+)?)\s*;")
_H_CALL_RE = re.compile(r"\bH\.([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[+\-*/=<>!&|?:;.,(){}\[\]]")


def _strip_comments(code: str) -> str:
    code = re.sub(r"/\*[\s\S]*?\*/", "", code)
    code = re.sub(r"//[^\n]*", "", code)
    return code


def _compute_shingles(code: str, k: int = 4) -> list[str]:
    clean = _strip_comments(code)
    # Normalize numeric literals so trivial constant tweaks do not evade diversity checks
    tokens = [
        "NUM" if re.fullmatch(r"\d+(?:\.\d+)?", tok) else tok
        for tok in _TOKEN_RE.findall(clean)
    ]
    if len(tokens) < k:
        return tokens
    shingles = {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}
    return sorted(shingles)


def shingle_jaccard(shingles_a: list[str] | set[str], shingles_b: list[str] | set[str]) -> float:
    sa = set(shingles_a)
    sb = set(shingles_b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def check_ast_gate(artifact: SynaesthesiaArtifact, max_lines: int = 240) -> AstGateResult:
    reasons: list[str] = []
    js_code = artifact.audio_dsp or ""
    glsl_code = artifact.visual_shader or ""

    js_clean = _strip_comments(js_code)
    glsl_clean = _strip_comments(glsl_code)

    total_lines = len([ln for ln in (js_code + "\n" + glsl_code).splitlines() if ln.strip()])
    if total_lines > max_lines:
        reasons.append(f"Combined code length {total_lines} exceeds hard limit {max_lines} lines")

    max_arr = 0
    max_loop = 0
    used_dsp: set[str] = set()
    used_shader: set[str] = set()

    # Check audio_dsp if present
    if js_code.strip():
        for pattern, msg in _FORBIDDEN_JS_PATTERNS:
            if pattern.search(js_clean):
                reasons.append(msg)
        if not re.search(r"\bfunction\s+init\s*\(", js_clean):
            reasons.append("audio_dsp missing `function init(sr, P)`")
        if not re.search(r"\bfunction\s+sample\s*\(", js_clean):
            reasons.append("audio_dsp missing `function sample(t, n, sr, P, S, H)`")

        for m in _H_CALL_RE.finditer(js_clean):
            fn_name = m.group(1)
            if fn_name not in ALLOWED_DSP_PRIMITIVES:
                reasons.append(f"Hallucinated/disallowed DSP host primitive: H.{fn_name}")
            else:
                used_dsp.add(fn_name)

        if not used_dsp:
            reasons.append("audio_dsp must use at least one H.* mathematical DSP primitive")

        for m in _ARRAY_LITERAL_RE.finditer(js_clean):
            count = m.group(1).count(",") + 1
            max_arr = max(max_arr, count)
            if count > 32:
                reasons.append(f"audio_dsp literal array length {count} exceeds anti-cheat cap 32")

        for m in _FOR_BOUND_RE.finditer(js_clean):
            bound = int(float(m.group(1)))
            max_loop = max(max_loop, bound)
            if bound > 128:
                reasons.append(f"audio_dsp loop bound {bound} exceeds cap 128")

    # Check visual_shader
    for pattern, msg in _FORBIDDEN_GLSL_PATTERNS:
        if pattern.search(glsl_clean):
            reasons.append(msg)

    if not re.search(r"\bvec4\s+shade\s*\(\s*vec2\s+\w+\s*,\s*float\s+\w+\s*\)", glsl_clean):
        reasons.append("visual_shader missing required `vec4 shade(vec2 uv, float t)` signature")

    for prim in ALLOWED_SHADER_PRIMITIVES:
        if re.search(rf"\b{prim}\s*\(", glsl_clean):
            used_shader.add(prim)

    if not used_shader:
        reasons.append("visual_shader must use at least one host GLSL material/math primitive")

    for m in _GLSL_ARRAY_RE.finditer(glsl_clean):
        sz = int(m.group(1) or m.group(2))
        max_arr = max(max_arr, sz)
        if sz > 32:
            reasons.append(f"visual_shader array size {sz} exceeds anti-cheat cap 32")

    for m in _FOR_BOUND_RE.finditer(glsl_clean):
        bound = int(float(m.group(1)))
        max_loop = max(max_loop, bound)
        if bound > 64:
            reasons.append(f"visual_shader loop bound {bound} exceeds cap 64")

    # Verify declared p* params are actually wired into shader or audio
    for idx, p in enumerate(artifact.params):
        u_name = f"uP{idx}"
        in_shader = re.search(rf"\b{u_name}\b", glsl_clean) is not None
        in_js = re.search(rf"\bP\.{re.escape(p.name)}\b", js_clean) is not None
        if not (in_shader or in_js):
            reasons.append(f"Declared param {p.name} ({u_name}) is unused in shader and audio_dsp")

    shingles = _compute_shingles(js_clean + "\n" + glsl_clean, k=4)
    return AstGateResult(
        passed=len(reasons) == 0,
        reasons=reasons,
        total_lines=total_lines,
        max_literal_array=max_arr,
        max_loop_bound=max_loop,
        used_dsp_primitives=sorted(used_dsp),
        used_shader_primitives=sorted(used_shader),
        shingles=shingles,
    )
