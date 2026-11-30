"""Strict Pydantic schemas for PHASENRAUM v3 multi-style 2-pass SongVisualProgram & AudioProfile."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from phasenraum.schema import ParamSpec
from phasenraum.v2.schema import AudioChapter


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _quintic_smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _lerp_rgb(a: list[float], b: list[float], t: float) -> list[float]:
    return [a[i] + (b[i] - a[i]) * t for i in range(3)]


class V3SongProfile(BaseModel):
    """Full-song acoustic, timbral (CLAP), and structural chapter representation for v3."""

    song_id: str
    title: str
    artist: str = "Unknown"
    genre: str = "electronic"
    license: str = ""
    source_url: str = ""
    audio_path: str
    duration_sec: float = Field(gt=2.0)
    bpm: float = Field(default=124.0, ge=50.0, le=220.0)
    key_estimate: str = "C minor"
    dynamic_range_db: float = 10.0
    percussive_ratio: float = 0.5
    fps: float = Field(default=10.0, gt=1.0)
    chapters: list[AudioChapter] = Field(min_length=3, max_length=7)
    # Per-section LAION-CLAP top timbre tags: {"intro": [["ambient_pad", 0.34], ...], "drop": [...], "breakdown": [...]}
    timbre_tags: dict[str, list[tuple[str, float]]] = Field(default_factory=dict)
    # 10 Hz normalized curves [0..1]
    times: list[float]
    sub: list[float]
    low_mid: list[float]
    high_mid: list[float]
    high: list[float]
    energy: list[float]
    kick_env: list[float]
    onset: list[float]
    harmonic: list[float]
    percussive: list[float]
    centroid: list[float]
    section_energy: list[float]
    score_sheet_png_path: str | None = None
    representative_clips: dict[str, str] = Field(default_factory=dict)

    def sample_at(self, t_sec: float) -> dict[str, float]:
        n = len(self.times)
        if n == 0:
            return {
                k: 0.0
                for k in (
                    "sub", "low_mid", "high_mid", "high", "energy", "kick_env",
                    "onset", "harmonic", "percussive", "centroid", "section_energy",
                    "song_progress", "chapter_progress", "beat_phase", "bar_phase",
                )
            }
        t = max(0.0, min(self.duration_sec, float(t_sec)))
        pos = t * self.fps
        i0 = max(0, min(n - 1, int(math.floor(pos))))
        i1 = max(0, min(n - 1, i0 + 1))
        frac = max(0.0, min(1.0, pos - i0))

        def interp(arr: list[float]) -> float:
            return arr[i0] + (arr[i1] - arr[i0]) * frac

        beat_sec = 60.0 / max(50.0, self.bpm)
        beat_phase = (t / beat_sec) % 1.0
        bar_phase = (t / (beat_sec * 4.0)) % 1.0
        song_progress = t / max(1e-5, self.duration_sec)

        ch_prog = 0.0
        for ch in self.chapters:
            if ch.t_start <= t <= ch.t_end or ch is self.chapters[-1]:
                ch_prog = max(0.0, min(1.0, (t - ch.t_start) / max(1e-4, ch.t_end - ch.t_start)))
                break

        return {
            "sub": interp(self.sub),
            "low_mid": interp(self.low_mid),
            "high_mid": interp(self.high_mid),
            "high": interp(self.high),
            "energy": interp(self.energy),
            "kick_env": interp(self.kick_env),
            "onset": interp(self.onset),
            "harmonic": interp(self.harmonic),
            "percussive": interp(self.percussive),
            "centroid": interp(self.centroid),
            "section_energy": interp(self.section_energy),
            "song_progress": song_progress,
            "chapter_progress": ch_prog,
            "beat_phase": beat_phase,
            "bar_phase": bar_phase,
        }


class V3ChapterPalette(BaseModel):
    bg: list[float] = Field(default_factory=lambda: [0.02, 0.02, 0.025], min_length=3, max_length=3)
    a: list[float] = Field(default_factory=lambda: [0.42, 0.48, 0.56], min_length=3, max_length=3)
    b: list[float] = Field(default_factory=lambda: [0.78, 0.46, 0.22], min_length=3, max_length=3)
    c: list[float] = Field(default_factory=lambda: [0.95, 0.96, 1.0], min_length=3, max_length=3)

    @field_validator("bg", "a", "b", "c", mode="before")
    @classmethod
    def _coerce_rgb(cls, v: Any) -> list[float]:
        if isinstance(v, (list, tuple)) and len(v) == 3:
            out = [float(x) for x in v]
            if max(out) > 1.5:
                out = [x / 255.0 for x in out]
            return [_clamp(x, 0.0, 1.0) for x in out]
        raise ValueError("Palette RGB must be a 3-element float list")


class V3ChapterParams(BaseModel):
    intensity: float = Field(default=0.85, ge=0.1, le=2.0)
    density: float = Field(default=0.85, ge=0.1, le=2.5)
    speed: float = Field(default=0.75, ge=0.05, le=2.5)
    scale: float = Field(default=1.15, ge=0.2, le=4.0)
    morph: float = Field(default=0.50, ge=0.0, le=1.5)
    contrast: float = Field(default=1.15, ge=0.3, le=2.5)
    glow: float = Field(default=0.65, ge=0.0, le=2.0)
    reactivity: float = Field(default=1.0, ge=0.1, le=2.2)
    feedback: float = Field(default=0.86, ge=0.0, le=0.985)
    camera_z: float = Field(default=0.0, ge=-8.0, le=8.0)


class V3VisualChapter(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    t_start: float = Field(ge=0.0)
    t_end: float = Field(gt=0.0)
    director_note: str = Field(default="", max_length=600)
    palette: V3ChapterPalette = Field(default_factory=V3ChapterPalette)
    params: V3ChapterParams = Field(default_factory=V3ChapterParams)

    @model_validator(mode="after")
    def _check_times(self) -> V3VisualChapter:
        if self.t_end <= self.t_start:
            raise ValueError(f"Chapter {self.name!r}: t_end ({self.t_end}) must be > t_start ({self.t_start})")
        return self


class V3ProgramMeta(BaseModel):
    title: str = Field(min_length=2, max_length=160)
    style_id: str = Field(min_length=2, max_length=64)
    director_vision: str = Field(default="", max_length=1200)
    mood_arc: str = Field(default="", max_length=800)
    bpm: float = Field(default=124.0, ge=50.0, le=220.0)
    duration_sec: float = Field(default=180.0, gt=2.0)


class V3VisualProgram(BaseModel):
    """Complete two-pass multi-style full-song live-coded audiovisual program."""

    meta: V3ProgramMeta
    params: list[ParamSpec] = Field(min_length=3, max_length=5)
    chapters: list[V3VisualChapter] = Field(min_length=3, max_length=7)
    buffer_a_glsl: str = Field(min_length=30)
    image_glsl: str = Field(min_length=50)

    @model_validator(mode="after")
    def _validate_structure(self) -> V3VisualProgram:
        names = [p.name for p in self.params]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate param names: {names}")
        self.chapters.sort(key=lambda c: c.t_start)
        return self

    def evaluate_chapter_state(self, t_sec: float) -> dict[str, Any]:
        """Quintic-Hermite smooth continuous morphing across chapters (zero hard cuts)."""
        chs = self.chapters
        if len(chs) == 1:
            return self._single_state(chs[0])

        t = max(0.0, float(t_sec))
        mids = [0.5 * (c.t_start + c.t_end) for c in chs]
        if t <= mids[0]:
            return self._single_state(chs[0])
        if t >= mids[-1]:
            return self._single_state(chs[-1])

        idx = 0
        for i in range(len(mids) - 1):
            if mids[i] <= t <= mids[i + 1]:
                idx = i
                break

        a = chs[idx]
        b = chs[idx + 1]
        w = _quintic_smoothstep(mids[idx], mids[idx + 1], t)
        return {
            "bg": _lerp_rgb(a.palette.bg, b.palette.bg, w),
            "color_a": _lerp_rgb(a.palette.a, b.palette.a, w),
            "color_b": _lerp_rgb(a.palette.b, b.palette.b, w),
            "color_c": _lerp_rgb(a.palette.c, b.palette.c, w),
            "intensity": _lerp(a.params.intensity, b.params.intensity, w),
            "density": _lerp(a.params.density, b.params.density, w),
            "speed": _lerp(a.params.speed, b.params.speed, w),
            "scale": _lerp(a.params.scale, b.params.scale, w),
            "morph": _lerp(a.params.morph, b.params.morph, w),
            "contrast": _lerp(a.params.contrast, b.params.contrast, w),
            "glow": _lerp(a.params.glow, b.params.glow, w),
            "reactivity": _lerp(a.params.reactivity, b.params.reactivity, w),
            "feedback": _lerp(a.params.feedback, b.params.feedback, w),
            "camera_z": _lerp(a.params.camera_z, b.params.camera_z, w),
        }

    @staticmethod
    def _single_state(ch: V3VisualChapter) -> dict[str, Any]:
        return {
            "bg": list(ch.palette.bg),
            "color_a": list(ch.palette.a),
            "color_b": list(ch.palette.b),
            "color_c": list(ch.palette.c),
            "intensity": ch.params.intensity,
            "density": ch.params.density,
            "speed": ch.params.speed,
            "scale": ch.params.scale,
            "morph": ch.params.morph,
            "contrast": ch.params.contrast,
            "glow": ch.params.glow,
            "reactivity": ch.params.reactivity,
            "feedback": ch.params.feedback,
            "camera_z": ch.params.camera_z,
        }


class V3AstGateResult(BaseModel):
    passed: bool
    reasons: list[str] = Field(default_factory=list)
    buffer_a_lines: int = 0
    image_lines: int = 0
    total_glsl_lines: int = 0
    max_loop_bound: int = 0
    uses_buffer_a: bool = False
    shingles: list[str] = Field(default_factory=list)


class V3VisualTelemetry(BaseModel):
    passed: bool
    reasons: list[str] = Field(default_factory=list)
    best_band_xcorr: float = 0.0
    best_band_name: str = "kick_env"
    silent_l1_diff: float = 0.0
    swapped_l1_diff: float = 0.0
    counterfactual_multiplier: float = 0.0
    micro_sync_score: float = 0.0
    chapter_lumas: list[float] = Field(default_factory=list)
    chapter_motion_energies: list[float] = Field(default_factory=list)
    chapter_audio_energies: list[float] = Field(default_factory=list)
    macro_arc_corr: float = 0.0
    macro_arc_score: float = 0.0
    mean_inter_chapter_l1: float = 0.0
    max_frame_l1: float = 0.0
    strobe_ratio: float = 0.0
    spatial_variance: float = 0.0
    continuity_score: float = 0.0
    param_l1_diffs: list[float] = Field(default_factory=list)
    param_edit_score: float = 0.0
    buffer_a_activity: float = 0.0


class V3SandboxResult(BaseModel):
    ok: bool
    error: str | None = None
    elapsed_ms: float = 0.0
    ast_gate: V3AstGateResult | None = None
    telemetry: V3VisualTelemetry | None = None
    arc_sheet_png_path: str | None = None
    motion_strip_png_path: str | None = None
    diagnostic_png_path: str | None = None
    chapter_keyframe_paths: list[str] = Field(default_factory=list)
    diagnostics_text: str = ""


class V3RewardBreakdown(BaseModel):
    gate: float = 0.0
    r_visual_craft: float = 0.0
    r_micro_sync: float = 0.0
    r_macro_arc: float = 0.0
    r_continuity: float = 0.0
    r_video_judge: float = 0.0
    r_param_edit: float = 0.0
    sync_gate: float = 1.0
    craft_gate: float = 1.0
    r_refine: float = 0.0
    diversity_mult: float = 1.0
    total: float = 0.0


def _extract_json_candidates(text: str) -> list[str]:
    candidates: list[str] = []
    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE):
        s = m.group(1).strip()
        if s.startswith("{"):
            candidates.append(s)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1].strip())
    return candidates


def parse_v3_program_from_text(text: str) -> tuple[V3VisualProgram | None, str | None]:
    candidates = _extract_json_candidates(text)
    if not candidates:
        return None, "No JSON object found in model output"
    last_err = "JSON parse failed"
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception as exc:
            last_err = f"Invalid JSON syntax: {exc}"
            continue
        if not isinstance(obj, dict):
            last_err = "Top-level JSON value must be an object"
            continue
        try:
            return V3VisualProgram.model_validate(obj), None
        except Exception as exc:
            last_err = f"Schema validation error: {exc}"
    return None, last_err
