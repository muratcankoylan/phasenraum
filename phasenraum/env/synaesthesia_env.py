"""Tinker 2-turn multimodal Env for Inkling-2-Mini (eyes-open visual + spectrogram feedback)."""

from __future__ import annotations

import asyncio
import base64
import shutil
import tempfile
import weakref
from pathlib import Path
from typing import Any

# Per-event-loop backpressure semaphores so large RL batches queue cleanly
# locally instead of flooding Modal GPU container quotas and triggering timeouts.
_LOOP_SEMS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Semaphore]] = (
    weakref.WeakKeyDictionary()
)


def _get_modal_sem(name: str, limit: int) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    bucket = _LOOP_SEMS.get(loop)
    if bucket is None:
        bucket = {}
        _LOOP_SEMS[loop] = bucket
    sem = bucket.get(name)
    if sem is None:
        sem = asyncio.Semaphore(limit)
        bucket[name] = sem
    return sem

from phasenraum.prompts import SYSTEM_PROMPT_ALLOWLIST, build_turn1_prompt, build_turn2_refinement_prompt
from phasenraum.runtime.gpu_renderer import evaluate_artifact_locally
from phasenraum.schema import SandboxResult, TaskSpec, parse_artifact_from_text
from phasenraum.scorers.reward import compute_trajectory_reward
from phasenraum.styles import STYLE_FAMILIES
from phasenraum.tinker_utils import extract_assistant_text, make_image_part

try:
    import tinker
    from tinker_cookbook.renderers.base import ParseTermination
    from tinker_cookbook.rl.types import Action, ActionExtra, Env, StepResult
except ImportError:  # Allows non-tinker unit tests when `[tinker]` extra is not installed
    tinker = None  # type: ignore[assignment]
    ParseTermination = None  # type: ignore[assignment]
    Action = list[int]  # type: ignore[misc,assignment]
    ActionExtra = dict[str, Any]  # type: ignore[misc,assignment]
    Env = object  # type: ignore[misc,assignment]
    StepResult = dict[str, Any]  # type: ignore[misc,assignment]


class SandboxInfraError(RuntimeError):
    """Raised on transient Modal/GPU/HTTP failures so Tinker MinViableGroup isolates them."""


def validate_artifact_matches_task(artifact: Any, task: TaskSpec) -> str | None:
    """Prevent mode-switch reward hacking (e.g. emitting coupled_av on audio_to_visual tasks)."""
    if artifact.meta.mode != task.mode:
        return (
            f"Mode mismatch: task requires mode='{task.mode}', but artifact declared "
            f"meta.mode='{artifact.meta.mode}'."
        )
    if task.mode == "audio_to_visual" and artifact.audio_dsp is not None:
        return "Mode 'audio_to_visual' requires audio_dsp to be null (visuals must react to the provided external audio)."
    return None


class SynaesthesiaEnv(Env):
    """Single-use 2-turn multimodal RL episode for thinkingmachines/Inkling-2-Mini."""

    def __init__(
        self,
        task: TaskSpec,
        renderer: Any,
        pinned_effort: float = 0.7,
        max_turns: int = 2,
        modal_sandbox_cls: Any = None,
        modal_scorer_cls: Any = None,
        style_centroids: dict[str, list[float]] | None = None,
        pairwise_judge: Any = None,
        reference_pool: dict[str, list[tuple[str, str | None]]] | None = None,
        use_judge: bool = True,
    ) -> None:
        self.task = task
        self.renderer = renderer
        self.pinned_effort = pinned_effort
        self.max_turns = max_turns
        self.modal_sandbox_cls = modal_sandbox_cls
        self.modal_scorer_cls = modal_scorer_cls
        self.style_centroids = style_centroids or {}
        self.pairwise_judge = pairwise_judge
        self.reference_pool = reference_pool or {}
        self.use_judge = use_judge

        self.turn = 0
        self.history: list[dict[str, Any]] = []
        self.turn1_core_score: float | None = None
        self.last_shingles: list[str] | None = None
        self.last_total_reward: float = 0.0
        self.last_artifact: Any = None
        self.last_sandbox_result: SandboxResult | None = None
        self._tmp_dir: Path | None = None

    def _get_tmp_dir(self) -> Path:
        if self._tmp_dir is None:
            self._tmp_dir = Path(tempfile.mkdtemp(prefix=f"pr_ep_{self.task.task_id}_"))
        return self._tmp_dir

    def cleanup(self) -> None:
        if self._tmp_dir is not None and self._tmp_dir.exists():
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
        self._tmp_dir = None

    async def initial_observation(self):
        user_content: list[dict[str, Any]] = [{"type": "text", "text": build_turn1_prompt(self.task)}]
        for img_path in self.task.style_image_paths:
            user_content.append(make_image_part(img_path))
        if self.task.mode == "audio_to_visual" and self.task.audio_spec is not None:
            user_content.append(make_image_part(self.task.audio_spec.spectrogram_png_path))

        self.history = [
            {"role": "system", "content": SYSTEM_PROMPT_ALLOWLIST},
            {"role": "user", "content": user_content},
        ]
        model_input = self.renderer.build_generation_prompt(self.history, effort=self.pinned_effort)
        return model_input, self.renderer.get_stop_sequences()

    async def _run_sandbox(self, artifact) -> tuple[SandboxResult, dict[str, Any]]:
        turn_dir = self._get_tmp_dir() / f"turn_{self.turn}"
        turn_dir.mkdir(parents=True, exist_ok=True)
        ext_wav = self.task.audio_spec.wav_path if self.task.audio_spec else None

        if self.modal_sandbox_cls is not None:
            try:
                ext_b64 = base64.b64encode(Path(ext_wav).read_bytes()).decode("ascii") if ext_wav else None
                alt_b64 = (
                    base64.b64encode(Path(self.task.alt_audio_wav_path).read_bytes()).decode("ascii")
                    if self.task.alt_audio_wav_path
                    else None
                )
                async with _get_modal_sem("sandbox", 16):
                    payload = await asyncio.wait_for(
                        self.modal_sandbox_cls().evaluate_artifact.remote.aio(
                            artifact.model_dump(),
                            external_wav_b64=ext_b64,
                            alt_wav_b64=alt_b64,
                            return_media=True,
                        ),
                        timeout=180.0,
                    )
            except Exception as exc:
                raise SandboxInfraError(f"Modal sandbox call failed: {exc!r}") from exc

            res = SandboxResult.model_validate(payload["result"])
            media = payload.get("media", {})
            if media.get("contact_sheet_b64"):
                cs = turn_dir / "contact_sheet.png"
                cs.write_bytes(base64.b64decode(media["contact_sheet_b64"]))
                res.contact_sheet_png_path = str(cs)
            if media.get("diagnostic_plot_b64"):
                dp = turn_dir / "diagnostic_plot.png"
                dp.write_bytes(base64.b64decode(media["diagnostic_plot_b64"]))
                res.diagnostic_png_path = str(dp)
            if media.get("wav_b64"):
                wp = turn_dir / "audio.wav"
                wp.write_bytes(base64.b64decode(media["wav_b64"]))
                res.wav_path = str(wp)
            return res, media

        res = await asyncio.to_thread(
            evaluate_artifact_locally,
            artifact,
            turn_dir,
            ext_wav,
            self.task.alt_audio_wav_path,
        )
        media = {
            "keyframes_b64": [
                base64.b64encode(Path(p).read_bytes()).decode("ascii") for p in res.keyframe_paths if Path(p).exists()
            ],
            "perturbed_b64": [
                base64.b64encode(Path(p).read_bytes()).decode("ascii")
                for p in res.perturbed_keyframe_paths
                if Path(p).exists()
            ],
            "wav_b64": base64.b64encode(Path(res.wav_path).read_bytes()).decode("ascii")
            if res.wav_path and Path(res.wav_path).exists()
            else None,
        }
        return res, media

    async def _score_neural(
        self,
        res: SandboxResult,
        media: dict[str, Any],
        *,
        run_judge: bool,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            "style_contrast": 0.5,
            "style_margin": None,
            "perturbed_retention": 1.0,
            "clap_score": None,
            "hpsv3_norm": 0.5,
            "vlm_vis_win": None,
            "vlm_aud_win": None,
            "judge_order_agreement": None,
            "scored_style": False,
        }
        if not res.ok:
            return out

        has_all_centroids = bool(self.style_centroids) and all(
            sid in self.style_centroids for sid in self.task.style_ids
        )
        if self.modal_scorer_cls is not None and has_all_centroids and media.get("keyframes_b64"):
            try:
                scorer = self.modal_scorer_cls()
                primary_sid = self.task.style_ids[0]
                if len(self.task.style_ids) == 2:
                    c0 = self.style_centroids[self.task.style_ids[0]]
                    c1 = self.style_centroids[self.task.style_ids[1]]
                    tgt_emb = [0.5 * (a + b) for a, b in zip(c0, c1)]
                    dual_embs = [c0, c1]
                else:
                    tgt_emb = self.style_centroids[primary_sid]
                    dual_embs = None
                neg_embs = [v for k, v in self.style_centroids.items() if k not in self.task.style_ids]

                async with _get_modal_sem("scorer", 8):
                    dino_res = await asyncio.wait_for(
                        scorer.score_contrastive_style.remote.aio(
                            keyframe_images_b64=media["keyframes_b64"],
                            target_embedding=tgt_emb,
                            negative_centroids=neg_embs,
                            perturbed_images_b64=media.get("perturbed_b64") or None,
                            dual_target_embeddings=dual_embs,
                        ),
                        timeout=180.0,
                    )
                out["style_contrast"] = dino_res["r_style_contrast"]
                out["style_margin"] = dino_res.get("margin", 0.0)
                out["hpsv3_norm"] = dino_res.get("r_aesthetic", 0.5)
                out["perturbed_retention"] = dino_res["perturbed_style_retention"]
                out["scored_style"] = True

                if self.task.mode != "audio_to_visual" and media.get("wav_b64"):
                    async with _get_modal_sem("scorer", 8):
                        clap_res = await asyncio.wait_for(
                            scorer.score_audio_clap.remote.aio(
                                wav_b64=media["wav_b64"],
                                text_prompts=[
                                    f"club-ready {self.task.subgenre.replace('_', ' ')} Berlin techno electronic music loop",
                                    "harsh unpleasant static white noise distortion beep",
                                    "silent empty audio",
                                ],
                            ),
                            timeout=180.0,
                        )
                    out["clap_score"] = clap_res["clap_score"]
            except Exception as exc:
                raise SandboxInfraError(f"Modal neural scorer failed: {exc!r}") from exc

        # Only query the native Audio+Vision pairwise judge on the final turn
        if run_judge and self.use_judge and self.pairwise_judge is not None and res.contact_sheet_png_path:
            refs: list[tuple[str, str | None]] = []
            if len(self.task.style_ids) == 2:
                # For dual_style_blend, pull 1 reference from each style and pass BOTH style PNGs + descriptions
                for sid in self.task.style_ids:
                    if sid in self.reference_pool and self.reference_pool[sid]:
                        refs.append(self.reference_pool[sid][0])
                s0 = STYLE_FAMILIES[self.task.style_ids[0]]
                s1 = STYLE_FAMILIES[self.task.style_ids[1]]
                style_desc = (
                    f"FUSION of (1) {s0.display_name}: {s0.visual_grammar} "
                    f"AND (2) {s1.display_name}: {s1.visual_grammar}"
                )
                style_png_arg: Any = list(self.task.style_image_paths)
            else:
                sid = self.task.style_ids[0]
                refs = list(self.reference_pool.get(sid, [])[:2])
                spec = STYLE_FAMILIES[sid]
                style_desc = f"{spec.display_name}: {spec.visual_grammar}"
                style_png_arg = self.task.style_image_paths[0]

            if refs:
                try:
                    async with _get_modal_sem("judge", 12):
                        j_res = await asyncio.wait_for(
                            self.pairwise_judge.score_against_references(
                                style_png=style_png_arg,
                                style_desc=style_desc,
                                subgenre=self.task.subgenre,
                                cand_vis_png=res.contact_sheet_png_path,
                                ref_pairs=refs,
                                cand_wav=res.wav_path if self.task.mode != "audio_to_visual" else None,
                            ),
                            timeout=180.0,
                        )
                    out["vlm_vis_win"] = j_res["visual_win_rate"]
                    if self.task.mode != "audio_to_visual":
                        out["vlm_aud_win"] = j_res["audio_win_rate"]
                    out["judge_order_agreement"] = j_res.get("order_agreement_rate", 1.0)
                except Exception as exc:
                    raise SandboxInfraError(f"Inkling-Small judge call failed: {exc!r}") from exc

        return out

    async def step(self, action: Action, *, extra: ActionExtra | None = None):
        # Clear stale Turn 1 state so Turn 2 failures never leak Turn 1 artifacts/shingles
        self.last_shingles = None
        self.last_artifact = None
        self.last_sandbox_result = None

        msg, term = self.renderer.parse_response(action)
        self.turn += 1
        is_final = self.turn >= self.max_turns

        empty_obs = tinker.ModelInput.from_ints([]) if tinker is not None else []

        if ParseTermination is not None and term == ParseTermination.MALFORMED:
            if not is_final:
                return self._build_repair_step(
                    assistant_msg={"role": "assistant", "content": extract_assistant_text(msg)},
                    err_text="ParseTermination.MALFORMED: response truncated or malformed structure.",
                    malformed=True,
                )
            self.last_total_reward = -0.1
            return StepResult(
                reward=-0.1,
                episode_done=True,
                next_observation=empty_obs,
                next_stop_condition=[],
                metrics={"malformed": 1.0, "parse_error": 0.0, "gate": 0.0},
            )

        raw_text = extract_assistant_text(msg)
        artifact, parse_err = parse_artifact_from_text(raw_text)
        if artifact is not None:
            mode_err = validate_artifact_matches_task(artifact, self.task)
            if mode_err is not None:
                artifact = None
                parse_err = mode_err

        if artifact is None:
            if not is_final:
                return self._build_repair_step(
                    assistant_msg=msg,
                    err_text=parse_err or "Failed to parse JSON artifact.",
                    parse_error=True,
                )
            self.last_total_reward = 0.0
            return StepResult(
                reward=0.0,
                episode_done=True,
                next_observation=empty_obs,
                next_stop_condition=[],
                metrics={"malformed": 0.0, "parse_error": 1.0, "gate": 0.0},
            )

        res, media = await self._run_sandbox(artifact)
        self.last_artifact = artifact
        self.last_sandbox_result = res
        if is_final and res.ok and res.ast_gate is not None:
            self.last_shingles = res.ast_gate.shingles

        neural = await self._score_neural(res, media, run_judge=is_final)

        # Compute matched judge-free core on both turns so Turn 1 -> Turn 2 r_refine is apples-to-apples
        clap_for_reward = neural["clap_score"] if neural["clap_score"] is not None else 0.5
        judge_free_rb = compute_trajectory_reward(
            mode=self.task.mode,
            sandbox_res=res,
            style_contrast=neural["style_contrast"],
            hpsv3_norm=neural["hpsv3_norm"],
            vlm_pairwise_win_rate=None,
            clap_audio_score=clap_for_reward,
            audio_judge_win_rate=None,
            perturbed_style_retention=neural["perturbed_retention"],
            turn1_core_score=None,
        )

        if not is_final:
            self.turn1_core_score = judge_free_rb.core_score
            # Preserve parsed `msg` (including ThinkingPart) so TmlV0Renderer keeps prefix KV extension
            self.history.append(msg)
            feedback_parts: list[dict[str, Any]] = [
                {"type": "text", "text": build_turn2_refinement_prompt(res, turn1_error=res.error)}
            ]
            if res.contact_sheet_png_path and Path(res.contact_sheet_png_path).exists():
                feedback_parts.append(make_image_part(res.contact_sheet_png_path))
            if res.diagnostic_png_path and Path(res.diagnostic_png_path).exists():
                feedback_parts.append(make_image_part(res.diagnostic_png_path))
            self.history.append({"role": "user", "content": feedback_parts})
            next_obs = self.renderer.build_generation_prompt(self.history, effort=self.pinned_effort)
            return StepResult(
                reward=0.0,
                episode_done=False,
                next_observation=next_obs,
                next_stop_condition=self.renderer.get_stop_sequences(),
                metrics={
                    "malformed": 0.0,
                    "parse_error": 0.0,
                    "turn1_core": judge_free_rb.core_score,
                    "turn1_ok": float(res.ok),
                },
            )

        rb = compute_trajectory_reward(
            mode=self.task.mode,
            sandbox_res=res,
            style_contrast=neural["style_contrast"],
            hpsv3_norm=neural["hpsv3_norm"],
            vlm_pairwise_win_rate=neural["vlm_vis_win"],
            clap_audio_score=clap_for_reward,
            audio_judge_win_rate=neural["vlm_aud_win"] if self.task.mode != "audio_to_visual" else None,
            perturbed_style_retention=neural["perturbed_retention"],
            turn1_core_score=self.turn1_core_score if self.turn > 1 else None,
            turn2_refine_core=judge_free_rb.core_score,
        )

        self.last_total_reward = rb.total_reward
        step_metrics: dict[str, float] = {
            "malformed": 0.0,
            "parse_error": 0.0,
            "gate": rb.gate,
            "r_style_contrast": rb.r_style_contrast,
            "r_visual_taste": rb.r_visual_taste,
            "r_av_sync": rb.r_av_sync,
            "r_param_edit": rb.r_param_edit,
            "r_refine": rb.r_refine,
            "elapsed_ms": res.elapsed_ms,
        }
        # Only log neural / audio-specific metrics when actually measured (avoids dummy 0.5/0.0 pollution)
        if res.ok and neural["scored_style"]:
            step_metrics["r_aesthetic"] = float(neural["hpsv3_norm"])
            if neural["style_margin"] is not None:
                step_metrics["style_margin"] = float(neural["style_margin"])
        if self.task.mode != "audio_to_visual":
            step_metrics["r_audio_math"] = rb.r_audio_math
            if res.ok and neural["clap_score"] is not None:
                step_metrics["clap_score"] = float(neural["clap_score"])
        if res.ok and neural["vlm_vis_win"] is not None:
            step_metrics["vlm_vis_win"] = float(neural["vlm_vis_win"])
            step_metrics["judge_order_agreement"] = float(neural["judge_order_agreement"] or 1.0)
        if res.ok and neural["vlm_aud_win"] is not None:
            step_metrics["vlm_aud_win"] = float(neural["vlm_aud_win"])

        return StepResult(
            reward=rb.total_reward,
            episode_done=True,
            next_observation=empty_obs,
            next_stop_condition=[],
            metrics=step_metrics,
            logs={"task_id": self.task.task_id, "diagnostics": res.diagnostics_text},
        )

    def _build_repair_step(
        self,
        assistant_msg: dict[str, Any],
        err_text: str,
        *,
        malformed: bool = False,
        parse_error: bool = False,
    ):
        self.turn1_core_score = 0.0
        self.history.append(assistant_msg)
        self.history.append(
            {
                "role": "user",
                "content": build_turn2_refinement_prompt(SandboxResult(ok=False), turn1_error=err_text),
            }
        )
        next_obs = self.renderer.build_generation_prompt(self.history, effort=self.pinned_effort)
        return StepResult(
            reward=0.0,
            episode_done=False,
            next_observation=next_obs,
            next_stop_condition=self.renderer.get_stop_sequences(),
            metrics={
                "malformed": 1.0 if malformed else 0.0,
                "parse_error": 1.0 if parse_error else 0.0,
                "turn1_ok": 0.0,
            },
        )
