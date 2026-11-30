"""Native Audio + Vision Full-Song Story Judge using thinkingmachines/Inkling-Small on Tinker.

Listens directly to real representative WAV slices (drop + breakdown) of the techno song
while inspecting the candidate's 6-chapter rendered `arc_sheet.png` vs the song's reference
macro-fluid arc sheet in position-debiased AB and BA order.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

from phasenraum.tinker_utils import extract_assistant_text, make_audio_part, make_image_part

V2_JUDGE_MODEL = "thinkingmachines/Inkling-Small"
V2_JUDGE_EFFORT = 0.2


def _parse_story_winner(text: str) -> str:
    matches = list(re.finditer(r"\{[^{}]*\}", text))
    candidates = [m.group(0) for m in reversed(matches)]
    if not candidates:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            candidates.append(m.group(0))
    for raw in candidates:
        try:
            data = json.loads(raw)
            if not isinstance(data, dict) or "winner" not in data:
                continue
            w = str(data["winner"]).strip().upper()
            if w in ("A", "B", "TIE"):
                return w
        except Exception:
            continue
    return "TIE"


class V2StoryJudge:
    """Async Tinker client querying Inkling-Small as native Audio+Vision full-song story judge."""

    def __init__(self, model_name: str = V2_JUDGE_MODEL, effort: float = V2_JUDGE_EFFORT) -> None:
        self.model_name = model_name
        self.effort = effort
        self._sampling_client: Any = None
        self._renderer: Any = None
        self._init_lock: asyncio.Lock | None = None

    def _get_lock(self) -> asyncio.Lock:
        if self._init_lock is None:
            self._init_lock = asyncio.Lock()
        return self._init_lock

    async def _ensure_initialized(self) -> None:
        if self._sampling_client is not None and self._renderer is not None:
            return
        async with self._get_lock():
            if self._sampling_client is not None and self._renderer is not None:
                return
            import tinker
            from tinker_cookbook import model_info
            from tinker_cookbook.renderers import get_renderer
            from tinker_cookbook.tokenizer_utils import get_tokenizer

            service_client = tinker.ServiceClient()
            sampling_client = await service_client.create_sampling_client_async(base_model=self.model_name)
            tokenizer = get_tokenizer(self.model_name)
            renderer_name = model_info.get_recommended_renderer_name(self.model_name)
            self._renderer = get_renderer(renderer_name, tokenizer)
            self._sampling_client = sampling_client

    async def _compare_once(
        self,
        *,
        song_title: str,
        ref_style_sheet: str | Path,
        arc_a_png: str | Path,
        arc_b_png: str | Path,
        drop_wav: str | Path | None = None,
        breakdown_wav: str | Path | None = None,
    ) -> str:
        await self._ensure_initialized()
        import tinker

        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "You are a senior music-video cinematography director evaluating full-song generative "
                    "macro-fluid visual films for electronic/techno music.\n"
                    f"Song: {song_title}\n"
                    "Image 1: Target Macro-Fluid Aesthetic Reference (wet metallic mineral pigments, terracotta dust, "
                    "obsidian embers, ink iris blooms, liquid gold mica, glossy chrome-copper folds).\n"
                    "Image 2: Director A's 6-chapter visual film arc across the full song (CH1 -> CH6).\n"
                    "Image 3: Director B's 6-chapter visual film arc across the full song (CH1 -> CH6).\n"
                ),
            },
            make_image_part(ref_style_sheet),
            make_image_part(arc_a_png),
            make_image_part(arc_b_png),
        ]

        audio_notes = []
        if drop_wav and Path(drop_wav).exists():
            content.append(make_audio_part(drop_wav, fmt="wav"))
            audio_notes.append("Peak Drop/Climax audio clip")
        if breakdown_wav and Path(breakdown_wav).exists():
            content.append(make_audio_part(breakdown_wav, fmt="wav"))
            audio_notes.append("Atmospheric Intro/Breakdown audio clip")

        audio_clause = (
            f"Listen to the attached song audio ({' & '.join(audio_notes)}). "
            if audio_notes
            else ""
        )
        content.append(
            {
                "type": "text",
                "text": (
                    f"{audio_clause}"
                    "Choose which director's 6-chapter arc is superior on:\n"
                    "1. Authentic photographic macro-fluid materiality (wet 3D liquid specular folds, mineral pigment "
                    "depth, organic surface tension — strictly reject flat color, neon grids, washed-out glare, or visual repetition).\n"
                    "2. Cohesive zero-cut continuous visual world across all 6 chapters with clear dramatic story progression "
                    "that matches the energy, tension, and atmosphere of the song.\n"
                    'Respond ONLY with JSON: {"winner": "A"|"B"|"TIE"}'
                ),
            }
        )

        messages = [{"role": "user", "content": content}]
        model_input = self._renderer.build_generation_prompt(messages, effort=self.effort)
        params = tinker.SamplingParams(
            max_tokens=512,
            temperature=0.0,
            stop=self._renderer.get_stop_sequences(),
        )
        out = await asyncio.wait_for(
            self._sampling_client.sample_async(prompt=model_input, num_samples=1, sampling_params=params),
            timeout=90.0,
        )
        msg, _term = self._renderer.parse_response(out.sequences[0].tokens)
        return _parse_story_winner(extract_assistant_text(msg))

    async def score_candidate_vs_reference(
        self,
        *,
        song_title: str,
        ref_style_sheet: str | Path,
        cand_arc_png: str | Path,
        ref_arc_png: str | Path,
        drop_wav: str | Path | None = None,
        breakdown_wav: str | Path | None = None,
    ) -> dict[str, float]:
        """Run position-debiased AB and BA comparison concurrently against song's gold reference arc."""
        w_ab, w_ba = await asyncio.gather(
            self._compare_once(
                song_title=song_title,
                ref_style_sheet=ref_style_sheet,
                arc_a_png=cand_arc_png,
                arc_b_png=ref_arc_png,
                drop_wav=drop_wav,
                breakdown_wav=breakdown_wav,
            ),
            self._compare_once(
                song_title=song_title,
                ref_style_sheet=ref_style_sheet,
                arc_a_png=ref_arc_png,
                arc_b_png=cand_arc_png,
                drop_wav=drop_wav,
                breakdown_wav=breakdown_wav,
            ),
        )

        # Map winners to candidate score: win=1.0, tie=0.5, loss=0.0
        s_ab = 1.0 if w_ab == "A" else (0.5 if w_ab == "TIE" else 0.0)
        s_ba = 1.0 if w_ba == "B" else (0.5 if w_ba == "TIE" else 0.0)
        # Order agreement: AB says A == BA says B, or both TIE
        agreed = (
            (w_ab == "A" and w_ba == "B")
            or (w_ab == "B" and w_ba == "A")
            or (w_ab == "TIE" and w_ba == "TIE")
        )
        return {
            "story_win_rate": round(0.5 * (s_ab + s_ba), 4),
            "order_agreement": 1.0 if agreed else 0.0,
        }
