"""Core schemas for Phasenraum artifacts, tasks, sandbox results, and rewards."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ArtifactMode = Literal["audio_to_visual", "coupled_av", "dual_style_blend"]
TechnoSubgenre = Literal[
    "minimal_techno",
    "hypnotic_minimal",
    "industrial_rumble",
    "berlin_dub",
    "acid_303",
    "detroit_electro",
]


class ParamSpec(BaseModel):
    name: str = Field(..., pattern=r"^p[A-Za-z0-9_]{1,31}$")
    min: float = Field(..., allow_inf_nan=False)
    max: float = Field(..., allow_inf_nan=False)
    default: float = Field(..., allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "ParamSpec":
        if not (math.isfinite(self.min) and math.isfinite(self.max) and math.isfinite(self.default)):
            raise ValueError(f"Param {self.name}: min/max/default must be finite")
        if not math.isfinite(self.max - self.min):
            raise ValueError(f"Param {self.name}: range (max - min) overflows float")
        if not (self.min < self.max):
            raise ValueError(f"Param {self.name}: min ({self.min}) must be < max ({self.max})")
        if not (self.min <= self.default <= self.max):
            raise ValueError(
                f"Param {self.name}: default ({self.default}) must lie in [{self.min}, {self.max}]"
            )
        return self


class ArtifactMeta(BaseModel):
    title: str = Field(default="untitled", max_length=120)
    mode: ArtifactMode
    style_id: str = Field(..., max_length=80)
    subgenre: TechnoSubgenre = "hypnotic_minimal"
    math_family: str = Field(..., max_length=160)
    bpm: float = Field(default=132.0, ge=118.0, le=156.0, allow_inf_nan=False)
    duration_sec: float = Field(default=6.0, ge=4.0, le=12.0, allow_inf_nan=False)


class SynaesthesiaArtifact(BaseModel):
    meta: ArtifactMeta
    params: list[ParamSpec] = Field(..., min_length=3, max_length=5)
    audio_dsp: str | None = Field(
        default=None,
        description="Pure JS defining init(sr, P) and sample(t, n, sr, P, S, H) -> [L, R, m0..m3]. Required for coupled_av and dual_style_blend.",
    )
    visual_shader: str = Field(
        ...,
        min_length=20,
        description="GLSL ES 3.00 / 330 function body implementing vec4 shade(vec2 uv, float t).",
    )

    @field_validator("params")
    @classmethod
    def _unique_param_names(cls, params: list[ParamSpec]) -> list[ParamSpec]:
        names = [p.name for p in params]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate parameter names in params list")
        return params

    @model_validator(mode="after")
    def _mode_requirements(self) -> "SynaesthesiaArtifact":
        if self.meta.mode in ("coupled_av", "dual_style_blend"):
            if not self.audio_dsp or len(self.audio_dsp.strip()) < 20:
                raise ValueError(f"mode={self.meta.mode} requires non-empty audio_dsp")
        return self


class StyleFamilySpec(BaseModel):
    style_id: str
    display_name: str
    split: Literal["train", "holdout"]
    visual_grammar: str
    key_primitives: list[str]
    palette_hint: str
    sonic_affinity: list[TechnoSubgenre]


class AudioConditioningSpec(BaseModel):
    clip_id: str
    wav_path: str
    spectrogram_png_path: str
    bpm: float
    subgenre: TechnoSubgenre
    license: str = "CC0"
    source_url: str | None = None
    summary: dict[str, Any] = Field(default_factory=dict)


class TaskSpec(BaseModel):
    task_id: str
    mode: ArtifactMode
    style_ids: list[str] = Field(..., min_length=1, max_length=2)
    style_image_paths: list[str] = Field(..., min_length=1, max_length=2)
    subgenre: TechnoSubgenre
    intent: str
    bpm_target: float = 134.0
    audio_spec: AudioConditioningSpec | None = None
    alt_audio_wav_path: str | None = None


class AstGateResult(BaseModel):
    passed: bool
    reasons: list[str] = Field(default_factory=list)
    total_lines: int = 0
    max_literal_array: int = 0
    max_loop_bound: int = 0
    used_dsp_primitives: list[str] = Field(default_factory=list)
    used_shader_primitives: list[str] = Field(default_factory=list)
    shingles: list[str] = Field(default_factory=list)


class DspTelemetry(BaseModel):
    passed: bool
    reasons: list[str] = Field(default_factory=list)
    rms_dbfs: float = -96.0
    peak_dbfs: float = -96.0
    dc_offset: float = 0.0
    crest_factor_db: float = 0.0
    spectral_flatness: float = 0.0
    sub_energy_ratio: float = 0.0
    mid_energy_ratio: float = 0.0
    high_energy_ratio: float = 0.0
    estimated_bpm: float = 0.0
    beat_autocorr_peak: float = 0.0
    bar_evolution_score: float = 0.0
    dsp_health_score: float = 0.0


class VisualSyncTelemetry(BaseModel):
    passed: bool
    reasons: list[str] = Field(default_factory=list)
    spatial_variance: float = 0.0
    temporal_delta_mean: float = 0.0
    max_frame_l1: float = 0.0
    strobe_ratio: float = 0.0
    radial_depth_score: float = 0.0
    best_band_xcorr: float = 0.0
    best_band_name: str = ""
    best_lag_frames: int = 0
    silent_l1_diff: float = 0.0
    swapped_audio_l1_diff: float = 0.0
    counterfactual_multiplier: float = 0.0
    param_perturbation_valid: bool = False
    param_l1_diffs: list[float] = Field(default_factory=list)
    av_sync_score: float = 0.0
    param_edit_score: float = 0.0


class SandboxResult(BaseModel):
    ok: bool
    error: str | None = None
    elapsed_ms: float = 0.0
    ast_gate: AstGateResult | None = None
    dsp: DspTelemetry | None = None
    visual_sync: VisualSyncTelemetry | None = None
    wav_path: str | None = None
    contact_sheet_png_path: str | None = None
    diagnostic_png_path: str | None = None
    keyframe_paths: list[str] = Field(default_factory=list)
    perturbed_keyframe_paths: list[str] = Field(default_factory=list)
    diagnostics_text: str = ""


class RewardBreakdown(BaseModel):
    gate: float
    r_style_contrast: float = 0.0
    r_visual_taste: float = 0.0
    r_audio_math: float = 0.0
    r_av_sync: float = 0.0
    r_param_edit: float = 0.0
    r_refine: float = 0.0
    r_group_diversity: float = 0.0
    total_reward: float = 0.0
    core_score: float = 0.0


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def _decode_first_json_object(text: str) -> tuple[Any | None, str | None]:
    decoder = json.JSONDecoder(parse_constant=_reject_non_finite_constant)
    last_err: str | None = None
    idx = text.find("{")
    while idx != -1:
        try:
            obj, _end = decoder.raw_decode(text, idx)
            if isinstance(obj, dict):
                return obj, None
        except (json.JSONDecodeError, ValueError) as exc:
            last_err = str(exc)
        idx = text.find("{", idx + 1)
    return None, last_err or "No JSON object found in model completion"


def parse_artifact_from_text(raw_text: str) -> tuple[SynaesthesiaArtifact | None, str | None]:
    """Extract and validate a SynaesthesiaArtifact JSON object from model text.

    Handles multiple fenced blocks (scanning last-to-first), trailing prose after
    closing braces, and strictly rejects NaN/Infinity JSON constants.
    """
    text = raw_text.strip()
    fences = _JSON_FENCE_RE.findall(text)

    payload: Any = None
    last_err: str | None = None

    # Prefer fenced JSON blocks from last to first (handles reasoning + final answer blocks)
    for block in reversed(fences):
        obj, err = _decode_first_json_object(block.strip())
        if obj is not None:
            payload = obj
            break
        last_err = err

    if payload is None:
        obj, err = _decode_first_json_object(text)
        if obj is None:
            return None, f"Invalid JSON: {err or last_err}"
        payload = obj

    try:
        artifact = SynaesthesiaArtifact.model_validate(payload)
    except Exception as exc:  # noqa: BLE001
        return None, f"Schema validation error: {exc}"

    return artifact, None
