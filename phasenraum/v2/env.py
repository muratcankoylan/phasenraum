"""Tinker 2-turn multimodal RL Environment, GroupBuilder, and Dataset for PHASENRAUM v2."""

from __future__ import annotations

import asyncio
import base64
import json
import random
import shutil
import tempfile
import weakref
from pathlib import Path
from typing import Any

from phasenraum.scorers.reward import RollingArchiveDiversityPenalizer
from phasenraum.tinker_utils import extract_assistant_text, make_image_part
from phasenraum.v2.prompts import V2_SYSTEM_PROMPT, build_v2_turn1_prompt, build_v2_turn2_prompt
from phasenraum.v2.renderer import evaluate_v2_program_locally
from phasenraum.v2.reward import compute_v2_judge_free_quality, compute_v2_reward
from phasenraum.v2.schema import SongAudioProfile, SongVisualProgram, V2SandboxResult, parse_v2_program_from_text

try:
    import tinker
    from tinker_cookbook.renderers.base import ParseTermination
    from tinker_cookbook.rl.types import Action, ActionExtra, Env, EnvGroupBuilder, RLDataset, StepResult
except ImportError:
    tinker = None  # type: ignore[assignment]
    ParseTermination = None  # type: ignore[assignment]
    Action = list[int]  # type: ignore[misc,assignment]
    ActionExtra = dict[str, Any]  # type: ignore[misc,assignment]
    Env = object  # type: ignore[misc,assignment]
    EnvGroupBuilder = object  # type: ignore[misc,assignment]
    RLDataset = object  # type: ignore[misc,assignment]
    StepResult = dict[str, Any]  # type: ignore[misc,assignment]


_V2_LOOP_SEMS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Semaphore]] = (
    weakref.WeakKeyDictionary()
)


def _get_sem(name: str, limit: int) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    bucket = _V2_LOOP_SEMS.get(loop)
    if bucket is None:
        bucket = {}
        _V2_LOOP_SEMS[loop] = bucket
    sem = bucket.get(name)
    if sem is None:
        sem = asyncio.Semaphore(limit)
        bucket[name] = sem
    return sem


class V2SandboxInfraError(RuntimeError):
    """Raised on transient Modal/Tinker infra failures so MinViableGroup isolates them."""


class V2SongStoryEnv(Env):
    """2-turn multimodal RL episode: Full-Song Score Sheet -> Live Macro-Fluid Film -> Visual Self-Repair."""

    def __init__(
        self,
        song_record: dict[str, Any],
        profile: SongAudioProfile,
        ref_style_sheet_png: str,
        aesthetic_anchors: dict[str, Any],
        renderer: Any,
        *,
        pinned_effort: float = 0.7,
        max_turns: int = 2,
        modal_sandbox_cls: Any = None,
        modal_scorer_cls: Any = None,
        story_judge: Any = None,
        use_judge: bool = True,
    ) -> None:
        self.song_record = song_record
        self.profile = profile
        self.ref_style_sheet_png = ref_style_sheet_png
        self.aesthetic_anchors = aesthetic_anchors
        self.renderer = renderer
        self.pinned_effort = pinned_effort
        self.max_turns = max_turns
        self.modal_sandbox_cls = modal_sandbox_cls
        self.modal_scorer_cls = modal_scorer_cls
        self.story_judge = story_judge
        self.use_judge = use_judge

        self.turn = 0
        self.history: list[dict[str, Any]] = []
        self.turn1_quality_no_judge: float | None = None
        self.last_shingles: list[str] | None = None
        self.last_total_reward: float = 0.0
        self.last_program: SongVisualProgram | None = None
        self.last_sandbox_result: V2SandboxResult | None = None
        self._tmp_dir: Path | None = None

    def _get_tmp_dir(self) -> Path:
        if self._tmp_dir is None:
            self._tmp_dir = Path(tempfile.mkdtemp(prefix=f"prv2_{self.profile.song_id}_"))
        return self._tmp_dir

    def cleanup(self) -> None:
        if self._tmp_dir is not None and self._tmp_dir.exists():
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
        self._tmp_dir = None

    async def initial_observation(self):
        user_content: list[dict[str, Any]] = [
            {"type": "text", "text": build_v2_turn1_prompt(self.profile)},
        ]
        if self.profile.score_sheet_png_path and Path(self.profile.score_sheet_png_path).exists():
            user_content.append(make_image_part(self.profile.score_sheet_png_path))
        if self.ref_style_sheet_png and Path(self.ref_style_sheet_png).exists():
            user_content.append(make_image_part(self.ref_style_sheet_png))

        self.history = [
            {"role": "system", "content": V2_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        model_input = self.renderer.build_generation_prompt(self.history, effort=self.pinned_effort)
        return model_input, self.renderer.get_stop_sequences()

    async def _run_sandbox(self, prog: SongVisualProgram) -> tuple[V2SandboxResult, dict[str, Any]]:
        turn_dir = self._get_tmp_dir() / f"turn_{self.turn}"
        turn_dir.mkdir(parents=True, exist_ok=True)

        if self.modal_sandbox_cls is not None:
            try:
                async with _get_sem("v2_sandbox", 16):
                    payload = await asyncio.wait_for(
                        self.modal_sandbox_cls().evaluate_v2_program.remote.aio(
                            prog.model_dump(),
                            self.profile.model_dump(),
                            return_media=True,
                        ),
                        timeout=180.0,
                    )
            except Exception as exc:
                raise V2SandboxInfraError(f"Modal v2 sandbox failed: {exc!r}") from exc

            res = V2SandboxResult.model_validate(payload["result"])
            media = payload.get("media", {})
            if media.get("arc_sheet_b64"):
                ap = turn_dir / "arc_sheet.png"
                ap.write_bytes(base64.b64decode(media["arc_sheet_b64"]))
                res.arc_sheet_png_path = str(ap)
            if media.get("diagnostic_plot_b64"):
                dp = turn_dir / "diagnostic.png"
                dp.write_bytes(base64.b64decode(media["diagnostic_plot_b64"]))
                res.diagnostic_png_path = str(dp)
            return res, media

        res = await asyncio.to_thread(
            evaluate_v2_program_locally,
            prog,
            self.profile,
            out_dir=turn_dir,
        )
        media = {
            "chapter_keyframes_b64": [
                base64.b64encode(Path(p).read_bytes()).decode("ascii")
                for p in res.chapter_keyframe_paths
                if Path(p).exists()
            ],
        }
        return res, media

    async def _score_neural(
        self,
        res: V2SandboxResult,
        media: dict[str, Any],
        *,
        run_judge: bool,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            "macro_aesthetic": 0.0,
            "pos_cos": 0.0,
            "neg_cos": 0.0,
            "r_text_macro": 0.0,
            "chapter_diversity": 0.0,
            "story_win_rate": 0.5,
            "judge_order_agreement": None,
            "scored_aesthetic": False,
            "scored_judge": False,
        }
        if not res.ok:
            return out

        kfs = media.get("chapter_keyframes_b64") or []
        pos_vecs = self.aesthetic_anchors.get("positive_bank_vecs") or []
        neg_vecs = self.aesthetic_anchors.get("negative_bank_vecs") or []

        if self.modal_scorer_cls is not None and kfs and pos_vecs and neg_vecs:
            try:
                async with _get_sem("v2_scorer", 8):
                    sc = await asyncio.wait_for(
                        self.modal_scorer_cls().score_v2_macro_fluid.remote.aio(
                            chapter_images_b64=kfs,
                            positive_bank_vecs=pos_vecs,
                            negative_bank_vecs=neg_vecs,
                        ),
                        timeout=180.0,
                    )
                out["macro_aesthetic"] = float(sc["macro_aesthetic_score"])
                out["pos_cos"] = float(sc["mean_pos_cos"])
                out["neg_cos"] = float(sc["mean_neg_cos"])
                out["r_text_macro"] = float(sc["r_text_macro"])
                out["chapter_diversity"] = float(sc["chapter_diversity"])
                out["scored_aesthetic"] = True
            except Exception as exc:
                raise V2SandboxInfraError(f"Modal v2 scorer failed: {exc!r}") from exc

        gold_arc = self.song_record.get("gold_arc_sheet_png")
        if (
            run_judge
            and self.use_judge
            and self.story_judge is not None
            and res.arc_sheet_png_path
            and gold_arc
            and Path(gold_arc).exists()
        ):
            try:
                clips = self.profile.representative_clips or {}
                async with _get_sem("v2_judge", 10):
                    j = await asyncio.wait_for(
                        self.story_judge.score_candidate_vs_reference(
                            song_title=self.profile.title,
                            ref_style_sheet=self.ref_style_sheet_png,
                            cand_arc_png=res.arc_sheet_png_path,
                            ref_arc_png=gold_arc,
                            drop_wav=clips.get("drop"),
                            breakdown_wav=clips.get("breakdown") or clips.get("intro"),
                        ),
                        timeout=180.0,
                    )
                out["story_win_rate"] = float(j["story_win_rate"])
                out["judge_order_agreement"] = float(j["order_agreement"])
                out["scored_judge"] = True
            except Exception as exc:
                raise V2SandboxInfraError(f"Inkling-Small v2 story judge failed: {exc!r}") from exc

        return out

    def _build_repair_step(
        self,
        assistant_msg: dict[str, Any],
        err_text: str,
        *,
        malformed: bool = False,
        parse_error: bool = False,
    ):
        self.turn1_quality_no_judge = 0.0
        self.history.append(assistant_msg)
        self.history.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": build_v2_turn2_prompt(
                            V2SandboxResult(ok=False, error=err_text),
                            turn1_error=err_text,
                        ),
                    }
                ],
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
                "turn1_quality": 0.0,
            },
        )

    async def step(self, action: Action, *, extra: ActionExtra | None = None):
        self.last_shingles = None
        self.last_program = None
        self.last_sandbox_result = None

        msg, term = self.renderer.parse_response(action)
        self.turn += 1
        is_final = self.turn >= self.max_turns
        empty_obs = tinker.ModelInput.from_ints([]) if tinker is not None else []

        if ParseTermination is not None and term == ParseTermination.MALFORMED:
            if not is_final:
                return self._build_repair_step(
                    {"role": "assistant", "content": extract_assistant_text(msg)},
                    "ParseTermination.MALFORMED: response truncated or malformed structure.",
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
        prog, parse_err = parse_v2_program_from_text(raw_text)
        if prog is None:
            if not is_final:
                return self._build_repair_step(
                    msg,
                    parse_err or "Failed to parse SongVisualProgram JSON.",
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

        res, media = await self._run_sandbox(prog)
        self.last_program = prog
        self.last_sandbox_result = res
        if is_final and res.ok and res.ast_gate is not None:
            self.last_shingles = res.ast_gate.shingles

        neural = await self._score_neural(res, media, run_judge=is_final)
        t_quality = compute_v2_judge_free_quality(res, macro_aesthetic_score=neural["macro_aesthetic"])

        if not is_final:
            self.turn1_quality_no_judge = t_quality
            # Preserve parsed `msg` including ThinkingPart for clean TmlV0Renderer prefix KV extension
            self.history.append(msg)
            fb_parts: list[dict[str, Any]] = [
                {"type": "text", "text": build_v2_turn2_prompt(res, turn1_error=res.error if not res.ok else None)}
            ]
            if res.arc_sheet_png_path and Path(res.arc_sheet_png_path).exists():
                fb_parts.append(make_image_part(res.arc_sheet_png_path))
            if res.diagnostic_png_path and Path(res.diagnostic_png_path).exists():
                fb_parts.append(make_image_part(res.diagnostic_png_path))
            self.history.append({"role": "user", "content": fb_parts})
            next_obs = self.renderer.build_generation_prompt(self.history, effort=self.pinned_effort)
            return StepResult(
                reward=0.0,
                episode_done=False,
                next_observation=next_obs,
                next_stop_condition=self.renderer.get_stop_sequences(),
                metrics={
                    "malformed": 0.0,
                    "parse_error": 0.0,
                    "turn1_ok": float(res.ok),
                    "turn1_quality": t_quality,
                },
            )

        rb = compute_v2_reward(
            res,
            macro_aesthetic_score=neural["macro_aesthetic"],
            story_judge_score=neural["story_win_rate"] if neural["scored_judge"] else 0.5,
            turn1_quality_no_judge=self.turn1_quality_no_judge if self.turn > 1 else None,
            is_turn2=(self.turn > 1),
        )
        self.last_total_reward = rb.total

        step_metrics: dict[str, float] = {
            "malformed": 0.0,
            "parse_error": 0.0,
            "gate": rb.gate,
            "r_macro_aesthetic": rb.r_macro_aesthetic,
            "r_micro_sync": rb.r_micro_sync,
            "r_macro_arc": rb.r_macro_arc,
            "r_continuity": rb.r_continuity,
            "r_param_edit": rb.r_param_edit,
            "r_refine": rb.r_refine,
            "elapsed_ms": res.elapsed_ms,
        }
        if res.ok and neural["scored_aesthetic"]:
            step_metrics["pos_cos"] = neural["pos_cos"]
            step_metrics["neg_cos"] = neural["neg_cos"]
            step_metrics["r_text_macro"] = neural["r_text_macro"]
            step_metrics["chapter_diversity"] = neural["chapter_diversity"]
        if res.ok and neural["scored_judge"]:
            step_metrics["story_win_rate"] = neural["story_win_rate"]
            step_metrics["judge_order_agreement"] = float(neural["judge_order_agreement"] or 1.0)

        return StepResult(
            reward=rb.total,
            episode_done=True,
            next_observation=empty_obs,
            next_stop_condition=[],
            metrics=step_metrics,
        )


class V2SongGroupBuilder(EnvGroupBuilder):
    """Creates G envs for one full-length song and applies rolling GLSL AST shingle diversity."""

    def __init__(
        self,
        song_record: dict[str, Any],
        profile: SongAudioProfile,
        ref_style_sheet_png: str,
        aesthetic_anchors: dict[str, Any],
        renderer: Any,
        *,
        group_size: int = 8,
        pinned_effort: float = 0.7,
        diversity_penalizer: RollingArchiveDiversityPenalizer | None = None,
        env_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.song_record = song_record
        self.profile = profile
        self.ref_style_sheet_png = ref_style_sheet_png
        self.aesthetic_anchors = aesthetic_anchors
        self.renderer = renderer
        self.group_size = group_size
        self.pinned_effort = pinned_effort
        self.diversity_penalizer = diversity_penalizer
        self.env_kwargs = env_kwargs or {}
        self._envs: list[V2SongStoryEnv] = []

    async def make_envs(self) -> list[V2SongStoryEnv]:
        created = [
            V2SongStoryEnv(
                song_record=self.song_record,
                profile=self.profile,
                ref_style_sheet_png=self.ref_style_sheet_png,
                aesthetic_anchors=self.aesthetic_anchors,
                renderer=self.renderer,
                pinned_effort=self.pinned_effort,
                **self.env_kwargs,
            )
            for _ in range(self.group_size)
        ]
        self._envs = [*self._envs, *created]
        return created

    async def compute_group_rewards(
        self, trajectory_group: Any, env_group: list[V2SongStoryEnv] | None = None
    ) -> list[tuple[float, dict[str, float]]]:
        envs = list(env_group) if env_group is not None else self._envs
        if self.diversity_penalizer is None:
            return [(0.0, {"r_group_diversity": 0.0}) for _ in envs]
        shingles = [e.last_shingles for e in envs]
        rewards = [e.last_total_reward for e in envs]
        penalties = self.diversity_penalizer.score_group(shingles, rewards)
        return [(pen, {"r_group_diversity": pen}) for pen in penalties]

    async def cleanup(self) -> None:
        for e in self._envs:
            e.cleanup()
        self._envs = []

    def logging_tags(self) -> list[str]:
        return ["v2_macro_fluid", self.profile.song_id]


class V2SongRLDataset(RLDataset):
    """Finite RLDataset yielding batches of full-song macro-fluid EnvGroupBuilders."""

    def __init__(
        self,
        manifest_path: Path,
        renderer: Any,
        *,
        split: str = "train",
        groups_per_batch: int = 8,
        group_size: int = 8,
        num_batches: int = 120,
        pinned_effort: float = 0.7,
        seed: int = 42,
        env_kwargs: dict[str, Any] | None = None,
    ) -> None:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.ref_style_sheet_png = str(manifest["macro_fluid_ref_sheet_png"])
        self.aesthetic_anchors = json.loads(
            Path(manifest["aesthetic_anchors_json"]).read_text(encoding="utf-8")
        )
        raw_songs = manifest["train_songs"] if split == "train" else manifest["holdout_songs"]
        self.songs: list[tuple[dict[str, Any], SongAudioProfile]] = []
        for rec in raw_songs:
            prof = SongAudioProfile.model_validate_json(
                Path(rec["profile_path"]).read_text(encoding="utf-8")
            )
            self.songs.append((rec, prof))
        if not self.songs:
            raise ValueError(f"No songs found in manifest split={split!r}")

        self.renderer = renderer
        self.split = split
        self.groups_per_batch = groups_per_batch
        self.group_size = group_size
        self.num_batches = num_batches
        self.pinned_effort = pinned_effort
        self.seed = seed
        self.env_kwargs = env_kwargs or {}
        self.diversity_penalizer = RollingArchiveDiversityPenalizer(max_archive=64) if split == "train" else None

    def __len__(self) -> int:
        return self.num_batches

    def get_batch(self, index: int) -> list[V2SongGroupBuilder]:
        rng = random.Random(self.seed + index * 97)
        builders: list[V2SongGroupBuilder] = []
        if self.split == "eval":
            selected = [self.songs[i % len(self.songs)] for i in range(self.groups_per_batch)]
        else:
            pool = list(self.songs)
            rng.shuffle(pool)
            selected = [pool[i % len(pool)] for i in range(self.groups_per_batch)]
            # Re-shuffle if groups_per_batch > len(songs)
            while len(selected) < self.groups_per_batch:
                selected.append(rng.choice(self.songs))

        for rec, prof in selected[: self.groups_per_batch]:
            builders.append(
                V2SongGroupBuilder(
                    song_record=rec,
                    profile=prof,
                    ref_style_sheet_png=self.ref_style_sheet_png,
                    aesthetic_anchors=self.aesthetic_anchors,
                    renderer=self.renderer,
                    group_size=self.group_size,
                    pinned_effort=self.pinned_effort,
                    diversity_penalizer=self.diversity_penalizer,
                    env_kwargs=self.env_kwargs,
                )
            )
        return builders
