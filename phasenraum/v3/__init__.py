"""PHASENRAUM v3: Universal Multi-Style, Two-Pass Full-Song Audiovisual Director."""

from phasenraum.v3.schema import (
    V3AstGateResult,
    V3ChapterPalette,
    V3ChapterParams,
    V3RewardBreakdown,
    V3SandboxResult,
    V3SongProfile,
    V3VisualChapter,
    V3VisualProgram,
    V3VisualTelemetry,
    parse_v3_program_from_text,
)
from phasenraum.v3.styles import (
    V3_CLAP_TIMBRE_PROMPTS,
    V3_HOLDOUT_STYLE_IDS,
    V3_STYLES,
    V3_TRAIN_STYLE_IDS,
    get_v3_style,
)

__all__ = [
    "V3_CLAP_TIMBRE_PROMPTS",
    "V3_HOLDOUT_STYLE_IDS",
    "V3_STYLES",
    "V3_TRAIN_STYLE_IDS",
    "V3AstGateResult",
    "V3ChapterPalette",
    "V3ChapterParams",
    "V3RewardBreakdown",
    "V3SandboxResult",
    "V3SongProfile",
    "V3VisualChapter",
    "V3VisualProgram",
    "V3VisualTelemetry",
    "get_v3_style",
    "parse_v3_program_from_text",
]
