"""Static AST & structural gate for PHASENRAUM v2 SongVisualProgram artifacts."""

from __future__ import annotations

import hashlib
import re

from phasenraum.v2.schema import SongAudioProfile, SongVisualProgram, V2AstGateResult

V2_GLSL_PRIMITIVES = [
    "fbm",
    "ridgedFbm",
    "curlFlow",
    "fluidWarp",
    "dropletLens",
    "filamentRidge",
    "micaGlint",
    "inkIrisField",
    "prevAdvect",
    "macroFluidBase",
    "acesToneMap",
]

V2_ACOUSTIC_UNIFORMS = [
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
]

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


def check_v2_ast_gate(
    prog: SongVisualProgram,
    profile: SongAudioProfile | None = None,
    max_lines: int = 180,
) -> V2AstGateResult:
    reasons: list[str] = []
    glsl_raw = prog.visual_glsl
    glsl_clean = _strip_comments(glsl_raw)
    lines = [ln for ln in glsl_raw.splitlines() if ln.strip()]
    n_lines = len(lines)

    if n_lines > max_lines:
        reasons.append(f"visual_glsl exceeds max {max_lines} non-empty lines (got {n_lines})")

    m_forb = FORBIDDEN_GLSL_RE.search(glsl_clean)
    if m_forb:
        reasons.append(f"Forbidden GLSL construct: {m_forb.group(0)!r}")

    if not re.search(r"\bvec3\s+songField\s*\(\s*vec2\s+\w+\s*,\s*float\s+\w+\s*\)", glsl_clean):
        reasons.append("visual_glsl must define `vec3 songField(vec2 p, float t)`")

    if not re.search(
        r"\bvec3\s+songGrade\s*\(\s*vec3\s+\w+\s*,\s*vec3\s+\w+\s*,\s*float\s+\w+\s*,\s*float\s+\w+\s*,\s*float\s+\w+\s*,\s*vec2\s+\w+\s*,\s*float\s+\w+\s*\)",
        glsl_clean,
    ):
        reasons.append(
            "visual_glsl must define `vec3 songGrade(vec3 litCol, vec3 normal, float height, float pigment, float ridge, vec2 uv, float t)`"
        )

    for arr_m in GLSL_ARRAY_DECL_RE.finditer(glsl_clean):
        sz = int(arr_m.group(1))
        if sz > 16:
            reasons.append(f"GLSL array size {sz} exceeds limit 16")

    max_bound = 0
    for for_m in re.finditer(r"\bfor\s*\([^)]*\)", glsl_clean):
        hdr = for_m.group(0)
        bm = FOR_LOOP_BOUND_RE.search(hdr)
        if not bm:
            reasons.append(f"Non-constant or unrecognized for-loop bound: {hdr[:60]}")
        else:
            b = int(float(bm.group(1)))
            max_bound = max(max_bound, b)
            if b > 48:
                reasons.append(f"GLSL loop bound {b} exceeds max 48")

    # Verify all declared performance parameters uP0..uP{k-1} are wired into visual_glsl
    for i, param in enumerate(prog.params):
        if not re.search(rf"\buP{i}\b", glsl_clean):
            reasons.append(f"Declared param {param.name!r} (uP{i}) is unused in visual_glsl")

    # Require genuine acoustic coupling
    used_audio = [u for u in V2_ACOUSTIC_UNIFORMS if re.search(rf"\b{u}\b", glsl_clean)]
    if len(used_audio) < 2:
        reasons.append(f"visual_glsl must couple to at least 2 acoustic uniforms (found {used_audio})")

    # Require macro-fluid physical language primitives
    used_prims = [p for p in V2_GLSL_PRIMITIVES if re.search(rf"\b{p}\s*\(", glsl_clean)]
    if "macroFluidBase" not in used_prims and len(used_prims) < 2:
        reasons.append(
            f"visual_glsl must build on macroFluidBase() or >=2 macro-fluid primitives (found {used_prims})"
        )

    # Verify chapter timeline coverage and genuine evolution across the song
    chs = prog.chapters
    dur = profile.duration_sec if profile is not None else prog.meta.duration_sec
    if chs[0].t_start > max(3.0, dur * 0.05):
        reasons.append(f"First chapter starts too late ({chs[0].t_start:.1f}s vs 0.0s)")
    if chs[-1].t_end < dur * 0.85:
        reasons.append(f"Final chapter ends too early ({chs[-1].t_end:.1f}s vs duration {dur:.1f}s)")

    # Check chapters are not identical clones (must actually tell a visual story)
    motif_vecs = [ch.motif.normalized() for ch in chs]
    pal_vecs = [ch.palette.c_body + ch.palette.c_mica for ch in chs]
    max_motif_delta = max(
        sum(abs(a[j] - b[j]) for j in range(5))
        for i, a in enumerate(motif_vecs)
        for b in motif_vecs[i + 1 :]
    ) if len(motif_vecs) > 1 else 0.0
    max_pal_delta = max(
        sum(abs(a[j] - b[j]) for j in range(6))
        for i, a in enumerate(pal_vecs)
        for b in pal_vecs[i + 1 :]
    ) if len(pal_vecs) > 1 else 0.0
    if max_motif_delta < 0.25 and max_pal_delta < 0.25:
        reasons.append("Chapters are nearly identical; song story must evolve across motif weights and mineral palettes")

    return V2AstGateResult(
        passed=len(reasons) == 0,
        reasons=reasons,
        glsl_lines=n_lines,
        max_loop_bound=max_bound,
        used_primitives=used_prims,
        shingles=_compute_shingles(glsl_raw),
    )
