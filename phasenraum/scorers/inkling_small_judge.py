"""Native Audio + Vision Pairwise Judge using thinkingmachines/Inkling-Small on Tinker.

Inkling-Small (276B / 12B active, Hybrid + Audio + Vision) directly listens to raw WAV
audio (client-side DMel encoded via tml-renderers) while viewing the target style PNG(s)
and rendered visual contact sheets. Every pairwise comparison is run concurrently in both
A/B and B/A order to eliminate position bias.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

from phasenraum.tinker_utils import extract_assistant_text, make_audio_part, make_image_part

JUDGE_MODEL_DEFAULT = "thinkingmachines/Inkling-Small"
JUDGE_EFFORT = 0.2  # Low effort: fast, deterministic relative preference verdicts


def _parse_verdict(text: str) -> tuple[str, str]:
    """Parse JSON verdict {"visual_winner": "A"|"B"|"TIE", "audio_winner": "A"|"B"|"TIE"}.

    Explicitly requires at least one verdict key (`visual_winner` or `audio_winner`) so
    unrelated trailing JSON objects do not shadow the actual verdict.
    """
    matches = list(re.finditer(r"\{[^{}]*\}", text))
    candidates = [m.group(0) for m in reversed(matches)]
    if not candidates:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            candidates.append(m.group(0))

    valid = ("A", "B", "TIE")
    for raw in candidates:
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                continue
            has_vis = "visual_winner" in data
            has_aud = "audio_winner" in data
            if not (has_vis or has_aud):
                continue
            vis_raw = str(data.get("visual_winner", "")).strip().upper() if has_vis else None
            aud_raw = str(data.get("audio_winner", "")).strip().upper() if has_aud else None
            if (vis_raw in valid) or (aud_raw in valid):
                return (
                    vis_raw if vis_raw in valid else "TIE",
                    aud_raw if aud_raw in valid else "TIE",
                )
        except Exception:  # noqa: BLE001
            continue
    return "TIE", "TIE"


class InklingSmallPairwiseJudge:
    """Async Tinker client querying Inkling-Small as a native Audio + Vision pairwise judge."""

    def __init__(self, model_name: str = JUDGE_MODEL_DEFAULT, effort: float = JUDGE_EFFORT) -> None:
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
            renderer = get_renderer(renderer_name, tokenizer)
            self._renderer = renderer
            self._sampling_client = sampling_client

    async def _compare_once(
        self,
        style_pngs: list[str | Path],
        style_desc: str,
        subgenre: str,
        vis_a_png: str | Path,
        vis_b_png: str | Path,
        wav_a: str | Path | None = None,
        wav_b: str | Path | None = None,
    ) -> tuple[str, str]:
        await self._ensure_initialized()
        import tinker

        has_audio = wav_a is not None and wav_b is not None
        is_blend = len(style_pngs) == 2
        if is_blend:
            img_legend = (
                "Images 1 and 2 are the TWO TARGET STYLE references that must be fused.\n"
                "Image 3 is Candidate A's rendered 2x2 visual contact sheet.\n"
                "Image 4 is Candidate B's rendered 2x2 visual contact sheet.\n"
            )
            style_goal = "cohesive fusion of BOTH Target Styles"
        else:
            img_legend = (
                "Image 1 is the TARGET STYLE reference.\n"
                "Image 2 is Candidate A's rendered 2x2 visual contact sheet.\n"
                "Image 3 is Candidate B's rendered 2x2 visual contact sheet.\n"
            )
            style_goal = "fidelity to the Target Style"

        prompt_text = (
            "You are an expert Berlin underground techno sound designer and generative visual art director.\n"
            f"Target visual style: {style_desc}\n"
            f"Target techno subgenre: {subgenre}\n"
            f"{img_legend}"
        )
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        for sp in style_pngs:
            content.append(make_image_part(sp))
        content.append(make_image_part(vis_a_png))
        content.append(make_image_part(vis_b_png))

        if has_audio:
            content.append(
                {
                    "type": "text",
                    "text": (
                        "Audio 1 is Candidate A's 6-second synthesized techno loop. "
                        "Audio 2 is Candidate B's 6-second synthesized techno loop. "
                        "Evaluate BOTH: (1) which visual contact sheet shows stronger dark architectural "
                        f"shadow contrast, composition, negative space, surface texture, and {style_goal} "
                        "(reject generic rainbow neon), and (2) which techno audio sounds more "
                        "club-grade, cohesive, hypnotic, non-harsh, and matched to the visual mood."
                    ),
                }
            )
            content.append(make_audio_part(wav_a, fmt="wav"))
            content.append(make_audio_part(wav_b, fmt="wav"))
            content.append(
                {
                    "type": "text",
                    "text": 'Respond ONLY with JSON: {"visual_winner": "A"|"B"|"TIE", "audio_winner": "A"|"B"|"TIE"}',
                }
            )
        else:
            content.append(
                {
                    "type": "text",
                    "text": (
                        "Evaluate which visual contact sheet shows stronger dark architectural shadow "
                        f"contrast, composition, negative space, surface texture, and {style_goal} "
                        "(reject generic rainbow neon). "
                        'Respond ONLY with JSON: {"visual_winner": "A"|"B"|"TIE", "audio_winner": "TIE"}'
                    ),
                }
            )

        messages = [{"role": "user", "content": content}]
        model_input = self._renderer.build_generation_prompt(messages, effort=self.effort)
        params = tinker.SamplingParams(
            max_tokens=1024,
            temperature=0.0,
            stop=self._renderer.get_stop_sequences(),
        )
        out = await asyncio.wait_for(
            self._sampling_client.sample_async(prompt=model_input, num_samples=1, sampling_params=params),
            timeout=90.0,
        )
        msg, _term = self._renderer.parse_response(out.sequences[0].tokens)
        return _parse_verdict(extract_assistant_text(msg))

    async def score_against_references(
        self,
        style_png: str | Path | list[str | Path],
        style_desc: str,
        subgenre: str,
        cand_vis_png: str | Path,
        ref_pairs: list[tuple[str | Path, str | Path | None]],
        cand_wav: str | Path | None = None,
    ) -> dict[str, float]:
        """Run position-debiased (AB + BA concurrently) pairwise comparisons against reference pool entries."""
        style_pngs = [style_png] if isinstance(style_png, (str, Path)) else list(style_png)
        if not ref_pairs:
            return {
                "visual_win_rate": 0.5,
                "audio_win_rate": 0.5 if cand_wav is not None else 0.0,
                "order_agreement_rate": 1.0,
            }

        async def _eval_pair(ref_vis: str | Path, ref_wav: str | Path | None):
            use_audio = cand_wav is not None and ref_wav is not None
            (v_ab, a_ab), (v_ba, a_ba) = await asyncio.gather(
                self._compare_once(
                    style_pngs,
                    style_desc,
                    subgenre,
                    cand_vis_png,
                    ref_vis,
                    cand_wav if use_audio else None,
                    ref_wav if use_audio else None,
                ),
                self._compare_once(
                    style_pngs,
                    style_desc,
                    subgenre,
                    ref_vis,
                    cand_vis_png,
                    ref_wav if use_audio else None,
                    cand_wav if use_audio else None,
                ),
            )
            vis_score = 0.0
            vis_score += 1.0 if v_ab == "A" else (0.5 if v_ab == "TIE" else 0.0)
            vis_score += 1.0 if v_ba == "B" else (0.5 if v_ba == "TIE" else 0.0)
            agreed = (
                (v_ab == "A" and v_ba == "B")
                or (v_ab == "B" and v_ba == "A")
                or (v_ab == "TIE" and v_ba == "TIE")
            )
            aud_score = None
            if use_audio:
                s = 0.0
                s += 1.0 if a_ab == "A" else (0.5 if a_ab == "TIE" else 0.0)
                s += 1.0 if a_ba == "B" else (0.5 if a_ba == "TIE" else 0.0)
                aud_score = 0.5 * s
            return 0.5 * vis_score, aud_score, int(agreed)

        results = await asyncio.gather(*(_eval_pair(rv, rw) for rv, rw in ref_pairs))
        total_refs = len(results)
        vis_wins = sum(r[0] for r in results)
        agreements = sum(r[2] for r in results)
        aud_scores = [r[1] for r in results if r[1] is not None]
        audio_win_rate = (
            round(sum(aud_scores) / len(aud_scores), 4)
            if aud_scores
            else (0.5 if cand_wav is not None else 0.0)
        )
        return {
            "visual_win_rate": round(vis_wins / total_refs, 4),
            "audio_win_rate": audio_win_rate,
            "order_agreement_rate": round(agreements / total_refs, 4),
        }
