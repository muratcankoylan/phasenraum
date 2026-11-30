"""Static AST & structural gate for PHASENRAUM v3 2-pass (Buffer A + Image) visual programs."""

from __future__ import annotations

import hashlib
import re

from phasenraum.v3.schema import V3AstGateResult, V3SongProfile, V3VisualProgram

V3_ACOUSTIC_UNIFORMS = (
    "uSub",
    "uLowMid",
    "uHighMid",
    "uHigh",
    "uEnergy",
    "uKickEnv",
    "uOnset",
    "uHarmonic",
    "uPercussive",
    "uCentroid",
    "uSectionEnergy",
)

FORBIDDEN_GLSL_RE = re.compile(
    r"(#version|\bvoid\s+main\s*\(|\bwhile\s*\(|\bdo\s*\{|\bdiscard\b|\bimageStore\b|\bmemoryBarrier\b)",
    re.MULTILINE,
)
GLSL_ARRAY_DECL_RE = re.compile(r"\[\s*(\d+)\s*\]")
FOR_LOOP_BOUND_RE = re.compile(
    r"for\s*\([^;]*;[^;]*?(?:<=?|>=?)\s*(\d+(?:\.\d+)?)\s*;[^)]*\)",
    re.MULTILINE,
)


def _strip_comments(code: str) -> str:
    code = re.sub(r"/\*[\s\S]*?\*/", "", code)
    code = re.sub(r"//[^\n]*", "", code)
    return code


def _compute_shingles(code: str, k: int = 5) -> list[str]:
    clean = _strip_comments(code)
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+(?:\.[0-9]+)?|[{}()\[\];,+\-*/=<>!&|?:]+", clean)
    if len(tokens) < k:
        return [hashlib.md5(" ".join(tokens).encode()).hexdigest()[:12]] if tokens else []
    shingles = set()
    for i in range(len(tokens) - k + 1):
        shingles.add(hashlib.md5(" ".join(tokens[i : i + k]).encode()).hexdigest()[:12])
    return sorted(shingles)


def _check_glsl_block(
    code_clean: str,
    label: str,
    max_lines: int,
    max_loop_limit: int,
    reasons: list[str],
) -> tuple[int, int]:
    lines = [ln for ln in code_clean.splitlines() if ln.strip()]
    n_lines = len(lines)
    if n_lines > max_lines:
        reasons.append(f"{label} exceeds max {max_lines} non-empty lines (got {n_lines})")

    m_forb = FORBIDDEN_GLSL_RE.search(code_clean)
    if m_forb:
        reasons.append(f"{label} contains forbidden construct: {m_forb.group(0)!r}")

    for arr_m in GLSL_ARRAY_DECL_RE.finditer(code_clean):
        sz = int(arr_m.group(1))
        if sz > 16:
            reasons.append(f"{label} array size {sz} exceeds limit 16")

    max_bound = 0
    for for_m in re.finditer(r"\bfor\s*\([^)]*\)", code_clean):
        hdr = for_m.group(0)
        bm = FOR_LOOP_BOUND_RE.search(hdr)
        if not bm:
            reasons.append(f"{label} non-constant or unrecognized for-loop bound: {hdr[:60]}")
        else:
            b = int(float(bm.group(1)))
            max_bound = max(max_bound, b)
            if b > max_loop_limit:
                reasons.append(f"{label} loop bound {b} exceeds max {max_loop_limit}")

    return n_lines, max_bound


def check_v3_ast_gate(
    prog: V3VisualProgram,
    profile: V3SongProfile | None = None,
    *,
    max_buffer_a_lines: int = 90,
    max_image_lines: int = 175,
    max_loop_limit: int = 64,
) -> V3AstGateResult:
    reasons: list[str] = []
    buf_clean = _strip_comments(prog.buffer_a_glsl)
    img_clean = _strip_comments(prog.image_glsl)

    buf_lines, buf_loop = _check_glsl_block(buf_clean, "buffer_a_glsl", max_buffer_a_lines, max_loop_limit, reasons)
    img_lines, img_loop = _check_glsl_block(img_clean, "image_glsl", max_image_lines, max_loop_limit, reasons)
    max_bound = max(buf_loop, img_loop)

    if not re.search(
        r"\bvec4\s+renderBufferA\s*\(\s*vec2\s+\w+\s*,\s*vec2\s+\w+\s*,\s*float\s+\w+\s*\)",
        buf_clean,
    ):
        reasons.append("buffer_a_glsl must define `vec4 renderBufferA(vec2 uv, vec2 p, float t)`")

    if not re.search(
        r"\bvec3\s+renderImage\s*\(\s*vec2\s+\w+\s*,\s*vec2\s+\w+\s*,\s*float\s+\w+\s*\)",
        img_clean,
    ):
        reasons.append("image_glsl must define `vec3 renderImage(vec2 uv, vec2 p, float t)`")

    uses_buffer_a = bool(re.search(r"\b(uBufferA|laplacianA|advectA)\b", img_clean))
    if not uses_buffer_a:
        reasons.append("image_glsl must sample `uBufferA` (or `laplacianA`/`advectA`) so the 2-pass render graph is coupled")

    combined = buf_clean + "\n" + img_clean

    # Verify every declared slider uP0..uP{k-1} is wired into GLSL
    for i, param in enumerate(prog.params):
        if not re.search(rf"\buP{i}\b", combined):
            reasons.append(f"Declared param {param.name!r} (uP{i}) is unused in buffer_a_glsl/image_glsl")

    used_audio = [u for u in V3_ACOUSTIC_UNIFORMS if re.search(rf"\b{u}\b", combined)]
    if len(used_audio) < 2:
        reasons.append(f"Program must couple to >=2 acoustic uniforms (found {used_audio})")

    # Verify chapter timeline coverage and genuine progression
    chs = prog.chapters
    dur = profile.duration_sec if profile is not None else prog.meta.duration_sec
    if chs[0].t_start > max(3.0, dur * 0.05):
        reasons.append(f"First chapter starts too late ({chs[0].t_start:.1f}s vs 0.0s)")
    if chs[-1].t_end < dur * 0.85:
        reasons.append(f"Final chapter ends too early ({chs[-1].t_end:.1f}s vs duration {dur:.1f}s)")

    pal_vecs = [ch.palette.bg + ch.palette.a + ch.palette.b for ch in chs]
    param_vecs = [
        [ch.params.intensity, ch.params.density, ch.params.speed, ch.params.scale, ch.params.morph, ch.params.glow]
        for ch in chs
    ]
    max_pal_delta = max(
        sum(abs(a[j] - b[j]) for j in range(9))
        for i, a in enumerate(pal_vecs)
        for b in pal_vecs[i + 1 :]
    ) if len(pal_vecs) > 1 else 0.0
    max_param_delta = max(
        sum(abs(a[j] - b[j]) for j in range(6))
        for i, a in enumerate(param_vecs)
        for b in param_vecs[i + 1 :]
    ) if len(param_vecs) > 1 else 0.0
    if max_pal_delta < 0.20 and max_param_delta < 0.35:
        reasons.append("Chapters are nearly identical; song arc must evolve across palettes and choreography params")

    return V3AstGateResult(
        passed=len(reasons) == 0,
        reasons=reasons,
        buffer_a_lines=buf_lines,
        image_lines=img_lines,
        total_glsl_lines=buf_lines + img_lines,
        max_loop_bound=max_bound,
        uses_buffer_a=uses_buffer_a,
        shingles=_compute_shingles(prog.buffer_a_glsl + "\n" + prog.image_glsl),
    )
