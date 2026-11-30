"""Shared Tinker / TmlV0Renderer multimodal content-part helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def make_image_part(path: str | Path) -> dict[str, Any]:
    """Construct a TmlV0Renderer-native ImagePart from a local image path."""
    return {"type": "image", "image": str(Path(path).resolve())}


def make_image_part_from_bytes(img_bytes: bytes, mime: str = "image/png") -> dict[str, Any]:
    """Construct a TmlV0Renderer-native ImagePart from in-memory PNG/JPEG bytes."""
    import base64

    return {"type": "image", "image": f"data:{mime};base64," + base64.b64encode(img_bytes).decode("ascii")}


def make_audio_part_from_bytes(audio_bytes: bytes, fmt: str = "wav") -> dict[str, Any]:
    """Construct a TmlV0Renderer-native AudioPart from in-memory WAV bytes."""
    return {"type": "audio", "audio": audio_bytes, "format": fmt}


def make_audio_part(path: str | Path, fmt: str = "wav") -> dict[str, Any]:
    """Construct a TmlV0Renderer-native AudioPart (client-side DMel encoded for Inkling-Small)."""
    return {"type": "audio", "audio": Path(path).read_bytes(), "format": fmt}


def extract_assistant_text(msg: dict[str, Any]) -> str:
    """Extract only visible TextPart content from a parsed TmlV0Renderer Message.

    When TmlV0Renderer parses a complete thinking-model turn, `msg["content"]` is a list of
    `ThinkingPart` and `TextPart` dicts; malformed/truncated turns may return raw `str`.
    """
    content = msg.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content)
