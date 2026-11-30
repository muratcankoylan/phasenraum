"""Video-level + Native Audio blind pairwise judge using thinkingmachines/Inkling-Small.

Unlike v2's static-only contact-sheet judge, V3StoryJudge inspects BOTH:
  1. 6-chapter full-song visual arc (`arc_sheet.png`)
  2. 4x2 8-frame beat-locked Drop motion strip (`motion_strip.png` with red kick-energy bars)
  3. Native Drop + Breakdown WAV audio clips (`drop.wav`, `breakdown.wav`)
with position-debiased concurrent AB + BA calls.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

from phasenraum.tinker_utils import (
    extract_assistant_text,
    make_audio_part_from_bytes,
    make_image_part_from_bytes,
)
from phasenraum.v3.styles import V3_STYLES

JUDGE_MODEL = "thinkingmachines/Inkling-Small"

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _extract_judge_json(text: str) -> dict[str, Any]:
    raw = text.strip()
    m = _JSON_BLOCK_RE.search(raw)
    candidates = [m.group(1)] if m else []
    lbrace, rbrace = raw.find("{"), raw.rfind("}")
    if lbrace != -1 and rbrace > lbrace:
        candidates.append(raw[lbrace : rbrace + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return {}


class V3StoryJudge:
    """Position-debiased Inkling-Small multimodal (audio + arc + motion-strip) pairwise judge."""

    def __init__(
        self,
        model_name: str = JUDGE_MODEL,
        effort: float = 0.2,
        max_tokens: int = 1024,
    ) -> None:
        self.model_name = model_name
        self.effort = effort
        self.max_tokens = max_tokens
        self._client = None
        self._renderer = None

    def _ensure_client(self) -> None:
        if self._client is not None:
            return
        import tinker
        from tinker_cookbook.model_info import get_recommended_renderer_name
        from tinker_cookbook.renderers import get_renderer
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        from phasenraum.tracking import load_project_env

        load_project_env()
        sc = tinker.ServiceClient()
        self._client = sc.create_sampling_client(base_model=self.model_name)
        tok = get_tokenizer(self.model_name)
        rname = get_recommended_renderer_name(self.model_name)
        self._renderer = get_renderer(rname, tok)

    async def _single_call(
        self,
        style_id: str,
        song_title: str,
        genre: str,
        bpm: float,
        a_arc_bytes: bytes,
        a_motion_bytes: bytes,
        b_arc_bytes: bytes,
        b_motion_bytes: bytes,
        drop_wav_bytes: bytes | None,
        breakdown_wav_bytes: bytes | None,
    ) -> dict[str, Any]:
        import tinker

        self._ensure_client()
        spec = V3_STYLES[style_id]
        parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"You are an impartial audiovisual art director and creative-coding critic judging TWO "
                    f"real-time 2-pass GLSL shader music visualizers (Program A vs Program B) for:\n"
                    f"- Track: '{song_title}' (Genre: {genre}, {bpm:.1f} BPM)\n"
                    f"- Requested Visual Style: `{spec.id}` ({spec.name})\n"
                    f"- Style Director Brief: {spec.director_brief}\n\n"
                    "You will hear the actual Drop and Breakdown audio clips, and inspect TWO visual sheets for EACH program:\n"
                    "  (1) `arc_sheet`: 6 chapter keyframes across the full song (Intro -> Build -> Drop -> Breakdown -> Peak -> Outro)\n"
                    "  (2) `motion_strip`: 8 rapid frames (0.35s apart) during the Drop, each with a RED BAR at the bottom "
                    "showing real-time kick energy at that exact instant! Watch how strongly and cleanly frames transform "
                    "when the red kick bar spikes vs recedes!\n"
                ),
            }
        ]
        if drop_wav_bytes:
            parts.append({"type": "text", "text": "AUDIO 1 — Track Drop (6s):"})
            parts.append(make_audio_part_from_bytes(drop_wav_bytes, fmt="wav"))
        if breakdown_wav_bytes:
            parts.append({"type": "text", "text": "AUDIO 2 — Track Breakdown (6s):"})
            parts.append(make_audio_part_from_bytes(breakdown_wav_bytes, fmt="wav"))

        parts.extend(
            [
                {"type": "text", "text": "=== PROGRAM A: 6-Chapter Full-Song Arc ==="},
                make_image_part_from_bytes(a_arc_bytes),
                {"type": "text", "text": "=== PROGRAM A: 8-Frame Beat-Locked Drop Motion Strip ==="},
                make_image_part_from_bytes(a_motion_bytes),
                {"type": "text", "text": "=== PROGRAM B: 6-Chapter Full-Song Arc ==="},
                make_image_part_from_bytes(b_arc_bytes),
                {"type": "text", "text": "=== PROGRAM B: 8-Frame Beat-Locked Drop Motion Strip ==="},
                make_image_part_from_bytes(b_motion_bytes),
                {
                    "type": "text",
                    "text": (
                        "Evaluate Program A vs Program B strictly on:\n"
                        "1. Beat-Locked Kinetic Motion: In the 8-frame drop motion strip, do frames visibly pulse, morph, "
                        "or ignite cleanly on red kick spikes rather than looking static or chaotic?\n"
                        "2. Style Fidelity & Craft: Does it unmistakably deliver the requested visual style with rich depth, "
                        "chiaroscuro lighting, and zero washed-out/muddy artifacts?\n"
                        "3. Musical Timbre Alignment: Does the visual texture match the instruments and mood you HEAR in the WAV audio?\n"
                        "4. Full-Song Narrative Arc: Do the 6 chapters evolve meaningfully from Intro to Drop to Breakdown to Outro?\n\n"
                        "Return ONLY valid JSON:\n"
                        '{"winner": "A" | "B" | "TIE", "a_motion": 1..10, "b_motion": 1..10, '
                        '"a_craft": 1..10, "b_craft": 1..10, "a_timbre": 1..10, "b_timbre": 1..10, '
                        '"a_arc": 1..10, "b_arc": 1..10, "reason": "<2 concise sentences>"}'
                    ),
                },
            ]
        )

        convo = [
            {
                "role": "system",
                "content": "You are a strict, unbiased audiovisual film & real-time graphics judge. Output ONLY valid JSON.",
            },
            {"role": "user", "content": parts},
        ]
        try:
            prompt = self._renderer.build_generation_prompt(convo, effort=self.effort)
        except TypeError:
            prompt = self._renderer.build_generation_prompt(convo)
        params = tinker.SamplingParams(
            max_tokens=self.max_tokens,
            temperature=0.0,
            stop=self._renderer.get_stop_sequences(),
        )
        res = await self._client.sample_async(prompt=prompt, num_samples=1, sampling_params=params)
        parsed_msg, _ = self._renderer.parse_response(res.sequences[0].tokens)
        txt = extract_assistant_text(parsed_msg)
        return _extract_judge_json(txt)

    async def judge_pair_debiased(
        self,
        style_id: str,
        song_title: str,
        genre: str,
        bpm: float,
        cand_arc_bytes: bytes,
        cand_motion_bytes: bytes,
        opp_arc_bytes: bytes,
        opp_motion_bytes: bytes,
        drop_wav_bytes: bytes | None = None,
        breakdown_wav_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        """Run concurrent AB and BA judgements to eliminate order bias."""
        ab, ba = await asyncio.gather(
            self._single_call(
                style_id, song_title, genre, bpm,
                cand_arc_bytes, cand_motion_bytes, opp_arc_bytes, opp_motion_bytes,
                drop_wav_bytes, breakdown_wav_bytes,
            ),
            self._single_call(
                style_id, song_title, genre, bpm,
                opp_arc_bytes, opp_motion_bytes, cand_arc_bytes, cand_motion_bytes,
                drop_wav_bytes, breakdown_wav_bytes,
            ),
        )

        w_ab = str(ab.get("winner", "TIE")).strip().upper()
        w_ba = str(ba.get("winner", "TIE")).strip().upper()

        # Candidate is A in `ab` and B in `ba`
        s_ab = 1.0 if w_ab == "A" else (0.0 if w_ab == "B" else 0.5)
        s_ba = 1.0 if w_ba == "B" else (0.0 if w_ba == "A" else 0.5)
        win_score = 0.5 * (s_ab + s_ba)

        def _avg_axis(axis: str) -> tuple[float, float]:
            c_vals, o_vals = [], []
            for d, ck, ok in ((ab, f"a_{axis}", f"b_{axis}"), (ba, f"b_{axis}", f"a_{axis}")):
                if isinstance(d.get(ck), (int, float)):
                    c_vals.append(float(d[ck]))
                if isinstance(d.get(ok), (int, float)):
                    o_vals.append(float(d[ok]))
            c_m = sum(c_vals) / len(c_vals) if c_vals else 5.0
            o_m = sum(o_vals) / len(o_vals) if o_vals else 5.0
            return c_m, o_m

        cm, om = _avg_axis("motion")
        cc, oc = _avg_axis("craft")
        ct, ot = _avg_axis("timbre")
        ca, oa = _avg_axis("arc")

        cand_mean_10 = 0.30 * cm + 0.30 * cc + 0.20 * ct + 0.20 * ca
        opp_mean_10 = 0.30 * om + 0.30 * oc + 0.20 * ot + 0.20 * oa
        # Smooth continuous judge gradient from 1.0..9.5/10 blended 50/50 with binary debiased win_score
        rubric_norm = max(0.0, min(1.0, (cand_mean_10 - 1.0) / 8.5))
        judge_score = 0.50 * win_score + 0.50 * rubric_norm

        return {
            "win_score": round(win_score, 4),
            "judge_score": round(judge_score, 4),
            "ab_winner": w_ab,
            "ba_winner": w_ba,
            "cand_motion": round(cm, 2),
            "opp_motion": round(om, 2),
            "cand_craft": round(cc, 2),
            "opp_craft": round(oc, 2),
            "cand_timbre": round(ct, 2),
            "opp_timbre": round(ot, 2),
            "cand_arc": round(ca, 2),
            "opp_arc": round(oa, 2),
            "cand_rubric_10": round(cand_mean_10, 2),
            "opp_rubric_10": round(opp_mean_10, 2),
            "reason_ab": str(ab.get("reason", ""))[:260],
            "reason_ba": str(ba.get("reason", ""))[:260],
        }


def load_bytes_or_none(path: str | Path | None) -> bytes | None:
    if not path:
        return None
    p = Path(path)
    return p.read_bytes() if p.exists() else None
