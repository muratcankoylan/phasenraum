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
    (
        re.compile(
            r"\b(?:eval|Function|import|require|process|globalThis|Reflect|Proxy|fetch|XMLHttpRequest|WebAssembly|window|self)\b"
        ),
        "unsafe JS global/API in audio_dsp",
    ),
    (
        re.compile(r"\b(?:__proto__|prototype|constructor)\b"),
        "prototype/constructor access is forbidden in audio_dsp",
    ),
]

_FORBIDDEN_GLSL_PATTERNS = [
    (re.compile(r"\bwhile\s*\("), "while loops are forbidden in visual_shader"),
    (re.compile(r"\bdo\s*\{"), "do-while loops are forbidden in visual_shader"),
    (re.compile(r"#\s*version\b"), "do not redeclare #version in visual_shader"),
    (re.compile(r"\bvoid\s+main\s*\("), "define shade(vec2 uv, float t), not void main()"),
    (re.compile(r"\buniform\s+"), "do not redeclare host uniforms in visual_shader"),
]

# Matches GLSL arrays in both `type[N]` and C-style `type ident[N]` forms
_GLSL_ARRAY_RE = re.compile(
    r"\b(?:float|int|uint|bool|[iu]?vec[234]|mat[234](?:x[234])?)\s*(?:\[\s*(\d+)\s*\]|[A-Za-z_]\w*\s*\[\s*(\d+)\s*\])"
)
_GLSL_UNSIZED_INIT_RE = re.compile(
    r"\b(?:float|int|uint|bool|[iu]?vec[234])\s*\[\s*\]\s*\(([^)]{20,})\)"
)
_TYPED_ARRAY_CTOR_RE = re.compile(r"\b(?:Float32|Float64|Int32|Uint32|Int16|Uint8)Array\s*\(\s*(\d+)\s*\)")
_TYPED_ARRAY_OF_RE = re.compile(r"\b(?:Float32|Float64|Int32|Uint32|Int16|Uint8)Array\.of\s*\(([^)]+)\)")
_H_CALL_RE = re.compile(r"\bH\.([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[+\-*/=<>!&|?:;.,(){}\[\]]")


def _strip_comments_lex(code: str, allow_strings: bool = True) -> str:
    """String-aware comment stripper preventing `'/*'` ... `'*/'` comment-hiding attacks."""
    out: list[str] = []
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        # String literals (JS single/double/template quotes)
        if allow_strings and ch in ('"', "'", "`"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = code[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(code[i + 1])
                    i += 2
                    continue
                i += 1
                if c == quote:
                    break
            continue
        # Line comments
        if ch == "/" and i + 1 < n and code[i + 1] == "/":
            i += 2
            while i < n and code[i] != "\n":
                i += 1
            continue
        # Block comments
        if ch == "/" and i + 1 < n and code[i + 1] == "*":
            i += 2
            while i + 1 < n and not (code[i] == "*" and code[i + 1] == "/"):
                i += 1
            i = min(n, i + 2)
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_for_headers(code: str) -> list[str]:
    """Extract balanced `(...)` header string for every `for (...)` loop in code."""
    headers: list[str] = []
    for m in re.finditer(r"\bfor\s*\(", code):
        start = m.end()
        depth = 1
        i = start
        n = len(code)
        while i < n and depth > 0:
            if code[i] == "(":
                depth += 1
            elif code[i] == ")":
                depth -= 1
            i += 1
        if depth == 0:
            headers.append(code[start : i - 1])
        else:
            headers.append("")
    return headers


def _parse_strict_for_bound(header: str) -> tuple[int | None, str | None]:
    """Enforce bounded constant integer `for` loops: `init; i < CONST; i++ / i += K`."""
    parts = [p.strip() for p in header.split(";")]
    if len(parts) != 3:
        return None, f"for-loop header must have 3 clauses (got `{header[:40]}`)"
    init_p, cond_p, step_p = parts

    # Condition must compare an identifier against a plain integer literal (no 1e9, no variable cap)
    m_lt = re.fullmatch(r"([A-Za-z_]\w*)\s*(<=|<)\s*(\d+)", cond_p)
    if m_lt:
        var_name, op, raw_bound = m_lt.group(1), m_lt.group(2), m_lt.group(3)
        bound = int(raw_bound) + (1 if op == "<=" else 0)
        # Step must strictly increase var_name by a positive constant
        inc_ok = bool(
            re.fullmatch(rf"(?:\+\+{var_name}|{var_name}\+\+|{var_name}\s*\+=\s*[1-9]\d*|{var_name}\s*=\s*{var_name}\s*\+\s*[1-9]\d*)", step_p)
        )
        if not inc_ok:
            return None, f"for-loop `{header[:48]}` must monotonically increment `{var_name}` by a positive integer"
        return bound, None

    # Also allow bounded descending literal loop: `int i = CONST; i >= 0; i--`
    m_gt = re.fullmatch(r"([A-Za-z_]\w*)\s*(>=|>)\s*(\d+)", cond_p)
    if m_gt:
        var_name = m_gt.group(1)
        m_init = re.search(rf"\b{var_name}\s*=\s*(\d+)\b", init_p)
        dec_ok = bool(
            re.fullmatch(rf"(?:--{var_name}|{var_name}--|{var_name}\s*-=\s*[1-9]\d*|{var_name}\s*=\s*{var_name}\s*-\s*[1-9]\d*)", step_p)
        )
        if m_init and dec_ok:
            return int(m_init.group(1)), None

    return None, f"Unbounded or non-constant for-loop rejected (`for ({header[:48]})`)"


def _max_js_bracket_elements(code: str) -> int:
    """Count top-level & nested comma-separated elements inside JS array literals `[...]`."""
    max_elems = 0
    stack: list[int] = []
    in_str: str | None = None
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'", "`"):
            in_str = ch
        elif ch == "[":
            stack.append(1)
        elif ch == "," and stack:
            # Count every element across the enclosing array (catches nested lookup tables too)
            for k in range(len(stack)):
                stack[k] += 1
        elif ch == "]" and stack:
            cnt = stack.pop()
            if cnt > max_elems:
                max_elems = cnt
        i += 1
    return max_elems


def _compute_shingles(code: str, k: int = 4) -> list[str]:
    clean = _strip_comments_lex(code, allow_strings=True)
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

    js_clean = _strip_comments_lex(js_code, allow_strings=True)
    glsl_clean = _strip_comments_lex(glsl_code, allow_strings=False)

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

        js_arr_elems = _max_js_bracket_elements(js_clean)
        for m in _TYPED_ARRAY_OF_RE.finditer(js_clean):
            js_arr_elems = max(js_arr_elems, m.group(1).count(",") + 1)
        for m in _TYPED_ARRAY_CTOR_RE.finditer(js_clean):
            sz = int(m.group(1))
            if sz > 1024:
                reasons.append(f"audio_dsp TypedArray size {sz} exceeds cap 1024")
        max_arr = max(max_arr, js_arr_elems)
        if js_arr_elems > 32:
            reasons.append(f"audio_dsp literal array length {js_arr_elems} exceeds anti-cheat cap 32")

        for hdr in _extract_for_headers(js_clean):
            bound, err = _parse_strict_for_bound(hdr)
            if err:
                reasons.append(f"audio_dsp: {err}")
            elif bound is not None:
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

    for m in _GLSL_UNSIZED_INIT_RE.finditer(glsl_clean):
        cnt = m.group(1).count(",") + 1
        max_arr = max(max_arr, cnt)
        if cnt > 32:
            reasons.append(f"visual_shader unsized array initializer length {cnt} exceeds anti-cheat cap 32")

    for hdr in _extract_for_headers(glsl_clean):
        bound, err = _parse_strict_for_bound(hdr)
        if err:
            reasons.append(f"visual_shader: {err}")
        elif bound is not None:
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
