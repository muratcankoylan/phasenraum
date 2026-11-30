"""Pydantic v2 schemas for PHASENRAUM v2 full-song macro-fluid live-coding programs."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from phasenraum.schema import ParamSpec

ChapterRole = Literal[
    "intro",
    "groove",
    "build",
    "drop",
    "breakdown",
    "climax",
    "outro",
]


class AudioChapter(BaseModel):
    index: int = Field(..., ge=0)
    t_start: float = Field(..., ge=0.0)
    t_end: float = Field(..., gt=0.0)
    role: ChapterRole
    energy_mean: float = Field(..., ge=0.0, le=1.0)
    energy_peak: float = Field(..., ge=0.0, le=1.0)
    sub_mean: float = Field(..., ge=0.0, le=1.0)
    kick_punch: float = Field(..., ge=0.0, le=1.0)
    harmonic_ratio: float = Field(..., ge=0.0, le=1.0)
    brightness: float = Field(..., ge=0.0, le=1.0)
    onset_density: float = Field(..., ge=0.0, le=1.0)
    energy_rank: float = Field(..., ge=0.0, le=1.0)


class SongAudioProfile(BaseModel):
    """Complete acoustic deconstruction of a full-length uploaded or dataset techno track."""

    song_id: str
    title: str
    audio_path: str
    duration_sec: float = Field(..., gt=2.0)
    bpm: float = Field(..., ge=70.0, le=190.0)
    fps_timeline: float = Field(default=10.0, gt=0.0)
    # Dense 10 Hz normalized [0..1] curves across the full song duration
    sub: list[float] = Field(default_factory=list)
    low_mid: list[float] = Field(default_factory=list)
    high_mid: list[float] = Field(default_factory=list)
    high: list[float] = Field(default_factory=list)
    energy: list[float] = Field(default_factory=list)
    kick_env: list[float] = Field(default_factory=list)
    onset: list[float] = Field(default_factory=list)
    harmonic: list[float] = Field(default_factory=list)
    percussive: list[float] = Field(default_factory=list)
    centroid: list[float] = Field(default_factory=list)
    beat_times: list[float] = Field(default_factory=list)
    chapters: list[AudioChapter] = Field(..., min_length=3, max_length=10)
    score_sheet_png_path: str | None = None
    representative_clips: dict[str, str] = Field(default_factory=dict)

    def sample_at(self, t: float) -> dict[str, float]:
        """Linearly interpolate acoustic telemetry at arbitrary timestamp t (seconds)."""
        n = len(self.energy)
        if n == 0:
            return {
                k: 0.0
                for k in (
                    "sub", "low_mid", "high_mid", "high", "energy",
                    "kick_env", "onset", "harmonic", "percussive", "centroid",
                    "beat_phase", "bar_phase", "section_energy",
                )
            }
        pos = max(0.0, min(float(n - 1), t * self.fps_timeline))
        i0 = int(math.floor(pos))
        i1 = min(n - 1, i0 + 1)
        f = pos - i0

        def _lerp(arr: list[float]) -> float:
            if not arr:
                return 0.0
            a = arr[min(i0, len(arr) - 1)]
            b = arr[min(i1, len(arr) - 1)]
            return float(a + (b - a) * f)

        beats = (t * self.bpm) / 60.0
        sec_e = self.chapters[0].energy_mean
        for ch in self.chapters:
            if ch.t_start <= t <= ch.t_end + 1e-6:
                sec_e = ch.energy_mean
                break

        return {
            "sub": _lerp(self.sub),
            "low_mid": _lerp(self.low_mid),
            "high_mid": _lerp(self.high_mid),
            "high": _lerp(self.high),
            "energy": _lerp(self.energy),
            "kick_env": _lerp(self.kick_env),
            "onset": _lerp(self.onset),
            "harmonic": _lerp(self.harmonic),
            "percussive": _lerp(self.percussive),
            "centroid": _lerp(self.centroid),
            "beat_phase": float(beats % 1.0),
            "bar_phase": float((beats * 0.25) % 1.0),
            "section_energy": float(sec_e),
        }


class MotifWeights(BaseModel):
    """Continuous blend weights across the 5 unified macro-fluid pigment motifs."""

    dust_nebula: float = Field(default=0.2, ge=0.0, le=1.0)
    obsidian_spark: float = Field(default=0.1, ge=0.0, le=1.0)
    ink_iris: float = Field(default=0.2, ge=0.0, le=1.0)
    gold_mica: float = Field(default=0.2, ge=0.0, le=1.0)
    mercury_copper: float = Field(default=0.3, ge=0.0, le=1.0)

    def normalized(self) -> tuple[float, float, float, float, float]:
        vals = [
            max(0.0, float(self.dust_nebula)),
            max(0.0, float(self.obsidian_spark)),
            max(0.0, float(self.ink_iris)),
            max(0.0, float(self.gold_mica)),
            max(0.0, float(self.mercury_copper)),
        ]
        s = sum(vals)
        if s <= 1e-6:
            return (0.2, 0.1, 0.2, 0.2, 0.3)
        return tuple(v / s for v in vals)  # type: ignore[return-value]


class PigmentPalette(BaseModel):
    """4 mineral/metallic liquid pigment RGB triples in [0..1]."""

    c_void: list[float] = Field(..., min_length=3, max_length=3)
    c_body: list[float] = Field(..., min_length=3, max_length=3)
    c_mica: list[float] = Field(..., min_length=3, max_length=3)
    c_highlight: list[float] = Field(..., min_length=3, max_length=3)

    @field_validator("c_void", "c_body", "c_mica", "c_highlight")
    @classmethod
    def _clamp_rgb(cls, v: list[float]) -> list[float]:
        out: list[float] = []
        for x in v:
            fx = float(x)
            if not math.isfinite(fx):
                raise ValueError("RGB component must be finite")
            if fx > 1.0 and fx <= 255.0:
                fx = fx / 255.0
            out.append(max(0.0, min(1.0, fx)))
        return out


class FluidPhysics(BaseModel):
    """Continuous macro-fluid dynamics parameters interpolated smoothly across chapters."""

    viscosity: float = Field(default=1.0, ge=0.15, le=2.8)
    turbulence: float = Field(default=0.9, ge=0.05, le=2.5)
    flow_speed: float = Field(default=0.65, ge=0.05, le=2.2)
    fold_scale: float = Field(default=1.8, ge=0.5, le=4.0)
    gloss: float = Field(default=0.85, ge=0.05, le=1.6)
    mica_sparkle: float = Field(default=0.45, ge=0.0, le=1.6)
    iris_radius: float = Field(default=0.42, ge=0.12, le=0.9)
    relief: float = Field(default=1.0, ge=0.15, le=2.4)
    reactivity: float = Field(default=1.0, ge=0.35, le=2.0)
    void_mask: float = Field(default=0.25, ge=0.0, le=1.0)


class VisualChapter(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    t_start: float = Field(..., ge=0.0)
    t_end: float = Field(..., gt=0.0)
    director_note: str = Field(default="", max_length=500)
    motif: MotifWeights
    palette: PigmentPalette
    physics: FluidPhysics

    @model_validator(mode="after")
    def _check_times(self) -> "VisualChapter":
        if self.t_end <= self.t_start:
            raise ValueError(f"Chapter {self.name}: t_end ({self.t_end}) must exceed t_start ({self.t_start})")
        return self


class SongProgramMeta(BaseModel):
    title: str = Field(..., min_length=2, max_length=160)
    director_vision: str = Field(..., min_length=8, max_length=1000)
    bpm: float = Field(..., ge=70.0, le=190.0)
    duration_sec: float = Field(..., gt=2.0)
    mood_arc: str = Field(default="obsidian_to_molten_copper", max_length=320)


class SongVisualProgram(BaseModel):
    """Complete live-coded full-song visual story generated by PHASENRAUM v2."""

    meta: SongProgramMeta
    params: list[ParamSpec] = Field(..., min_length=3, max_length=5)
    chapters: list[VisualChapter] = Field(..., min_length=3, max_length=10)
    visual_glsl: str = Field(..., min_length=80)

    @model_validator(mode="after")
    def _check_chapters_ordered(self) -> "SongVisualProgram":
        self.chapters.sort(key=lambda c: c.t_start)
        names = [p.name for p in self.params]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate parameter names in SongVisualProgram.params")
        return self

    def evaluate_chapter_state(self, t: float) -> dict[str, Any]:
        """Smooth Hermite-spline interpolation across chapters at song timestamp t (zero hard cuts)."""
        chs = self.chapters
        if len(chs) == 1:
            return _chapter_to_uniform_dict(chs[0], 0.5)

        # Compute chapter midpoints as smooth spline anchors so transitions glide organically across boundaries
        mids = [0.5 * (c.t_start + c.t_end) for c in chs]
        if t <= mids[0]:
            ch_prog = max(0.0, min(1.0, (t - chs[0].t_start) / max(1e-3, chs[0].t_end - chs[0].t_start)))
            return _chapter_to_uniform_dict(chs[0], ch_prog)
        if t >= mids[-1]:
            last = chs[-1]
            ch_prog = max(0.0, min(1.0, (t - last.t_start) / max(1e-3, last.t_end - last.t_start)))
            return _chapter_to_uniform_dict(last, ch_prog)

        idx = 0
        for i in range(len(mids) - 1):
            if mids[i] <= t <= mids[i + 1]:
                idx = i
                break

        a = chs[idx]
        b = chs[idx + 1]
        u = (t - mids[idx]) / max(1e-4, mids[idx + 1] - mids[idx])
        # Quintic smootherstep for silky liquid-cinema cross-dissolves
        w = u * u * u * (u * (u * 6.0 - 15.0) + 10.0)

        da = _chapter_to_uniform_dict(a, u)
        db = _chapter_to_uniform_dict(b, u)
        blended: dict[str, Any] = {}
        for k, va in da.items():
            vb = db[k]
            if isinstance(va, (int, float)):
                blended[k] = float(va + (vb - va) * w)
            elif isinstance(va, list):
                blended[k] = [float(x + (y - x) * w) for x, y in zip(va, vb)]
            else:
                blended[k] = va if w < 0.5 else vb
        # Re-normalize blended motif weights
        m0 = blended["motif0"]
        m1 = blended["motif1"]
        msum = sum(m0) + m1
        if msum > 1e-6:
            blended["motif0"] = [x / msum for x in m0]
            blended["motif1"] = m1 / msum
        blended["chapter_progress"] = float(u)
        return blended


def _chapter_to_uniform_dict(ch: VisualChapter, ch_prog: float) -> dict[str, Any]:
    m = ch.motif.normalized()
    return {
        "chapter_name": ch.name,
        "chapter_progress": float(ch_prog),
        "motif0": [m[0], m[1], m[2], m[3]],
        "motif1": float(m[4]),
        "c_void": list(ch.palette.c_void),
        "c_body": list(ch.palette.c_body),
        "c_mica": list(ch.palette.c_mica),
        "c_highlight": list(ch.palette.c_highlight),
        "viscosity": float(ch.physics.viscosity),
        "turbulence": float(ch.physics.turbulence),
        "flow_speed": float(ch.physics.flow_speed),
        "fold_scale": float(ch.physics.fold_scale),
        "gloss": float(ch.physics.gloss),
        "mica_sparkle": float(ch.physics.mica_sparkle),
        "iris_radius": float(ch.physics.iris_radius),
        "relief": float(ch.physics.relief),
        "reactivity": float(ch.physics.reactivity),
        "void_mask": float(ch.physics.void_mask),
    }


class V2AstGateResult(BaseModel):
    passed: bool
    reasons: list[str] = Field(default_factory=list)
    glsl_lines: int = 0
    max_loop_bound: int = 0
    used_primitives: list[str] = Field(default_factory=list)
    shingles: list[str] = Field(default_factory=list)


class V2VisualTelemetry(BaseModel):
    passed: bool
    reasons: list[str] = Field(default_factory=list)
    # Micro acoustic reactivity (measured on drop window at 15 FPS)
    best_band_xcorr: float = 0.0
    best_band_name: str = "kick_env"
    silent_l1_diff: float = 0.0
    swapped_l1_diff: float = 0.0
    counterfactual_multiplier: float = 1.0
    micro_sync_score: float = 0.0
    # Macro full-song narrative arc (measured across all 6 chapter keyframes)
    chapter_lumas: list[float] = Field(default_factory=list)
    chapter_motion_energies: list[float] = Field(default_factory=list)
    chapter_audio_energies: list[float] = Field(default_factory=list)
    macro_arc_corr: float = 0.0
    macro_arc_score: float = 0.0
    # Visual evolution & anti-strobe continuity
    mean_inter_chapter_l1: float = 0.0
    max_frame_l1: float = 0.0
    strobe_ratio: float = 0.0
    spatial_variance: float = 0.0
    continuity_score: float = 0.0
    # Parameter responsiveness
    param_l1_diffs: list[float] = Field(default_factory=list)
    param_edit_score: float = 0.0


class V2SandboxResult(BaseModel):
    ok: bool
    error: str | None = None
    elapsed_ms: float = 0.0
    ast_gate: V2AstGateResult | None = None
    telemetry: V2VisualTelemetry | None = None
    arc_sheet_png_path: str | None = None
    diagnostic_png_path: str | None = None
    chapter_keyframe_paths: list[str] = Field(default_factory=list)
    diagnostics_text: str = ""


class V2RewardBreakdown(BaseModel):
    gate: float
    r_macro_aesthetic: float = 0.0
    r_micro_sync: float = 0.0
    r_macro_arc: float = 0.0
    r_continuity: float = 0.0
    r_story_judge: float = 0.0
    r_param_edit: float = 0.0
    r_refine: float = 0.0
    diversity_mult: float = 1.0
    total: float = 0.0


def _extract_balanced_json(text: str) -> str | None:
    fence_matches = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    candidates = list(reversed(fence_matches)) + [text]
    for cand in candidates:
        s = cand.strip()
        start = s.find("{")
        while start != -1:
            depth = 0
            in_str = False
            esc = False
            for i in range(start, len(s)):
                ch = s[i]
                if esc:
                    esc = False
                    continue
                if in_str:
                    if ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return s[start : i + 1]
            start = s.find("{", start + 1)
    return None


def parse_v2_program_from_text(text: str) -> tuple[SongVisualProgram | None, str | None]:
    raw_json = _extract_balanced_json(text)
    if not raw_json:
        return None, "No valid JSON object found in model output."
    try:
        obj = json.loads(raw_json)
    except Exception as exc:
        return None, f"Invalid JSON: {exc}"
    try:
        prog = SongVisualProgram.model_validate(obj)
        return prog, None
    except Exception as exc:
        return None, f"Schema validation error: {exc}"
