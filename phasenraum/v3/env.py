"""Two-turn multi-style RL environment for PHASENRAUM v3 (Tinker Cookbook Env / EnvGroupBuilder / RLDataset).

Key architectural properties:
  - Samples (song, style_id) pairs strictly from `split == "train"` x `V3_TRAIN_STYLE_IDS` (zero leakage of
    holdout artists or the 2 zero-shot holdout styles into prompts, contrastive negatives, or judge opponents).
  - Turn 1: Student sees 3-panel acoustic score sheet + LAION-CLAP timbral profile + style creative brief.
  - Turn 2: Student inspects its own 6-chapter `arc_sheet.png` + 4x2 beat-locked `motion_strip.png` + `diagnostic.png`
    alongside quantitative beat-sync/craft diagnostics and outputs a refined 2-pass program.
  - Terminal reward: Multiplicative soft-floor sync<->craft coupling + video-level native-audio Inkling-Small
    pairwise judge + strictly monotonic Turn-1/Turn-2 anti-sandbagging blend + group AST diversity gate.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import dataclasses
import json
import math
import random
import weakref
from pathlib import Path
from typing import Any, Sequence

from phasenraum.tinker_utils import extract_assistant_text, make_image_part_from_bytes
from phasenraum.v3.ast_gate import check_v3_ast_gate
from phasenraum.v3.prompts import (
    build_v3_system_prompt,
    build_v3_turn1_prompt,
    build_v3_turn2_prompt,
)
from phasenraum.v3.reward import compute_v3_judge_free_quality, compute_v3_reward
from phasenraum.v3.schema import (
    V3SandboxResult,
    V3SongProfile,
    V3VisualProgram,
    parse_v3_program_from_text,
)
from phasenraum.v3.story_judge import V3StoryJudge, load_bytes_or_none
from phasenraum.v3.styles import V3_STYLES, V3_TRAIN_STYLE_IDS

try:
    from tinker_cookbook.rl.types import Env as _BaseEnv
    from tinker_cookbook.rl.types import EnvGroupBuilder as _BaseEnvGroupBuilder
    from tinker_cookbook.rl.types import RLDataset as _BaseRLDataset
except Exception:  # pragma: no cover - CPU unit test fallback without tinker
    _BaseEnv = object  # type: ignore[assignment,misc]
    _BaseEnvGroupBuilder = object  # type: ignore[assignment,misc]
    _BaseRLDataset = object  # type: ignore[assignment,misc]

# Per-event-loop concurrency semaphores to prevent Modal container quota timeouts during large RL batches.
_LOOP_SEMS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Semaphore]] = (
    weakref.WeakKeyDictionary()
)


def _get_sem(kind: str, limit: int) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    bucket = _LOOP_SEMS.setdefault(loop, {})
    if kind not in bucket:
        bucket[kind] = asyncio.Semaphore(limit)
    return bucket[kind]


def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(1, len(sa | sb))


def _load_anchors(anchors_path: Path) -> dict[str, Any]:
    return json.loads(anchors_path.read_text())


@dataclasses.dataclass
class V3EpisodeTask:
    song_id: str
    style_id: str
    profile: V3SongProfile
    score_sheet_bytes: bytes
    drop_wav_bytes: bytes | None
    breakdown_wav_bytes: bytes | None
    opp_arc_bytes: bytes | None
    opp_motion_bytes: bytes | None


class V3RuntimeBackend:
    """Shared async client wrapping Modal Sandbox, Modal/Local Neural Scorer, and Inkling-Small Video Judge."""

    def __init__(
        self,
        anchors_path: Path,
        *,
        use_modal: bool = True,
        use_judge: bool = True,
        sandbox_concurrency: int = 24,
        scorer_concurrency: int = 16,
        judge_concurrency: int = 12,
    ) -> None:
        self.anchors = _load_anchors(anchors_path)
        self.use_modal = use_modal
        self.use_judge = use_judge
        self.sandbox_concurrency = sandbox_concurrency
        self.scorer_concurrency = scorer_concurrency
        self.judge_concurrency = judge_concurrency

        self._modal_sandbox = None
        self._modal_scorer = None
        self._local_renderer = None
        # EGL/OpenGL contexts are thread-bound: pin local ModernGL calls to one dedicated worker thread.
        self._local_gl_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._local_scorer = None
        self._judge = V3StoryJudge() if use_judge else None

    def _get_local_gl_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        if self._local_gl_executor is None:
            self._local_gl_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="phasenraum-v3-gl"
            )
        return self._local_gl_executor

    def _ensure_modal(self) -> None:
        if self._modal_sandbox is None:
            import modal

            self._modal_sandbox = modal.Cls.from_name("phasenraum-sandbox", "SandboxWorker")()
            self._modal_scorer = modal.Cls.from_name("phasenraum-scorer", "NeuralScorer")()

    async def evaluate_sandbox(
        self, prog: V3VisualProgram, profile: V3SongProfile
    ) -> tuple[V3SandboxResult, dict[str, Any]]:
        sem = _get_sem("sandbox", self.sandbox_concurrency)
        async with sem:
            if self.use_modal:
                self._ensure_modal()
                assert self._modal_sandbox is not None
                payload = await self._modal_sandbox.evaluate_v3_program.remote.aio(
                    prog.model_dump(), profile.model_dump(), True
                )
                return V3SandboxResult.model_validate(payload["result"]), (payload.get("media") or {})
            else:
                import tempfile
                from phasenraum.v3.renderer import V3MultiPassRenderer, evaluate_v3_program_locally

                def _run_local() -> tuple[V3SandboxResult, dict[str, Any]]:
                    if self._local_renderer is None:
                        self._local_renderer = V3MultiPassRenderer(width=384, height=216)
                    with tempfile.TemporaryDirectory(prefix="pr_v3_loc_") as td:
                        res = evaluate_v3_program_locally(prog, profile, out_dir=Path(td), renderer=self._local_renderer)
                        media = {
                            "arc_sheet_b64": base64.b64encode(Path(res.arc_sheet_png_path).read_bytes()).decode("ascii")
                            if res.arc_sheet_png_path and Path(res.arc_sheet_png_path).exists()
                            else None,
                            "motion_strip_b64": base64.b64encode(Path(res.motion_strip_png_path).read_bytes()).decode("ascii")
                            if res.motion_strip_png_path and Path(res.motion_strip_png_path).exists()
                            else None,
                            "diagnostic_plot_b64": base64.b64encode(Path(res.diagnostic_png_path).read_bytes()).decode("ascii")
                            if res.diagnostic_png_path and Path(res.diagnostic_png_path).exists()
                            else None,
                            "chapter_keyframes_b64": [
                                base64.b64encode(Path(p).read_bytes()).decode("ascii")
                                for p in res.chapter_keyframe_paths
                                if Path(p).exists()
                            ],
                        }
                        return res, media

                loop = asyncio.get_running_loop()
                return await loop.run_in_executor(self._get_local_gl_executor(), _run_local)

    async def score_visual_craft(
        self, chapter_keyframes_b64: list[str], style_id: str
    ) -> dict[str, float]:
        if not chapter_keyframes_b64:
            return {"visual_craft_score": 0.0}
        spec = V3_STYLES[style_id]
        style_pos = self.anchors["style_pos_vecs"][style_id]
        neg_bank = self.anchors["neg_bank_vecs"]
        # Contrastive negatives strictly from styles present in the loaded anchors file
        # (during training: ONLY the other 3 train styles; never holdout styles!)
        other_centroids = [
            vec for sid, vec in self.anchors["style_centroids"].items() if sid != style_id
        ]
        sem = _get_sem("scorer", self.scorer_concurrency)
        async with sem:
            if self.use_modal:
                self._ensure_modal()
                assert self._modal_scorer is not None
                return await self._modal_scorer.score_v3_visual_craft.remote.aio(
                    chapter_keyframes_b64,
                    style_pos,
                    neg_bank,
                    other_centroids,
                    list(spec.siglip_pos_prompts),
                    list(spec.siglip_neg_prompts),
                )
            else:
                from phasenraum.v3.local_scorer import LocalV3NeuralScorer

                if self._local_scorer is None:
                    self._local_scorer = LocalV3NeuralScorer(load_clap=False)
                return await asyncio.to_thread(
                    self._local_scorer.score_v3_visual_craft,
                    chapter_keyframes_b64,
                    style_pos,
                    neg_bank,
                    other_centroids,
                    list(spec.siglip_pos_prompts),
                    list(spec.siglip_neg_prompts),
                )

    async def judge_candidate(
        self,
        task: V3EpisodeTask,
        cand_arc_bytes: bytes,
        cand_motion_bytes: bytes,
    ) -> dict[str, Any] | None:
        if not self.use_judge or self._judge is None:
            return None
        if not task.opp_arc_bytes or not task.opp_motion_bytes:
            return None
        sem = _get_sem("judge", self.judge_concurrency)
        async with sem:
            return await self._judge.judge_pair_debiased(
                style_id=task.style_id,
                song_title=task.profile.title,
                genre=task.profile.genre,
                bpm=task.profile.bpm,
                cand_arc_bytes=cand_arc_bytes,
                cand_motion_bytes=cand_motion_bytes,
                opp_arc_bytes=task.opp_arc_bytes,
                opp_motion_bytes=task.opp_motion_bytes,
                drop_wav_bytes=task.drop_wav_bytes,
                breakdown_wav_bytes=task.breakdown_wav_bytes,
            )


def _extract_assistant_text(msg: dict[str, Any]) -> str:
    content = msg.get("content", "")
    if isinstance(content, list):
        return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
    return str(content)


class V3VisualDirectorEnv(_BaseEnv):
    """Two-turn Tinker Cookbook Env for multi-style 2-pass audiovisual program synthesis."""

    def __init__(
        self,
        task: V3EpisodeTask,
        renderer: Any,
        backend: V3RuntimeBackend,
        *,
        max_turns: int = 2,
        pinned_effort: float = 0.7,
        reward_stage: str = "stage1",
    ) -> None:
        self.task = task
        self.renderer = renderer
        self.backend = backend
        self.max_turns = max_turns
        self.pinned_effort = pinned_effort
        self.reward_stage = reward_stage

        self._messages: list[dict[str, Any]] = []
        self._turn = 0
        self._t1_quality: float = 0.0
        self._t1_passed: bool = False
        self.last_shingles: list[str] = []
        self.last_metrics: dict[str, float] = {}
        self.last_breakdown: dict[str, float] = {}
        self.last_program: V3VisualProgram | None = None
        self.last_sandbox: V3SandboxResult | None = None
        self.last_media: dict[str, Any] = {}
        self.last_craft: dict[str, float] = {}
        self.last_judge: dict[str, Any] | None = None

    async def initial_observation(self) -> tuple[Any, Any]:
        sys_msg = {"role": "system", "content": build_v3_system_prompt()}
        user_msg = {
            "role": "user",
            "content": [
                {"type": "text", "text": build_v3_turn1_prompt(self.task.profile, self.task.style_id)},
                make_image_part_from_bytes(self.task.score_sheet_bytes),
            ],
        }
        self._messages = [sys_msg, user_msg]
        try:
            obs = self.renderer.build_generation_prompt(self._messages, effort=self.pinned_effort)
        except TypeError:
            obs = self.renderer.build_generation_prompt(self._messages)
        return obs, self.renderer.get_stop_sequences()

    async def _evaluate_response(
        self, text: str, *, run_judge: bool
    ) -> tuple[V3VisualProgram | None, V3SandboxResult, dict[str, Any], dict[str, float], dict[str, Any] | None]:
        prog, parse_err = parse_v3_program_from_text(text)
        if prog is None:
            return None, V3SandboxResult(ok=False, error=parse_err or "Parse error"), {}, {}, None

        # Force exact target style_id check so policy cannot cheat by emitting an easier style
        if prog.meta.style_id != self.task.style_id:
            return (
                prog,
                V3SandboxResult(
                    ok=False,
                    error=f"style_id mismatch: requested {self.task.style_id!r}, got {prog.meta.style_id!r}",
                ),
                {},
                {},
                None,
            )

        ast_res = check_v3_ast_gate(prog, self.task.profile)
        if not ast_res.passed:
            return (
                prog,
                V3SandboxResult(ok=False, error="AST gate failed", ast_gate=ast_res),
                {},
                {},
                None,
            )

        try:
            s_res, media = await self.backend.evaluate_sandbox(prog, self.task.profile)
        except Exception as exc:
            return (
                prog,
                V3SandboxResult(ok=False, error=f"Sandbox execution exception: {exc}", ast_gate=ast_res),
                {},
                {},
                None,
            )

        if s_res.ast_gate is None:
            s_res.ast_gate = ast_res

        craft: dict[str, float] = {}
        judge_res: dict[str, Any] | None = None

        if s_res.ok and media.get("chapter_keyframes_b64"):
            try:
                craft = await self.backend.score_visual_craft(media["chapter_keyframes_b64"], self.task.style_id)
            except Exception:
                craft = {"visual_craft_score": 0.0}

            tel = s_res.telemetry
            if (
                run_judge
                and tel is not None
                and tel.micro_sync_score >= 0.10
                and media.get("arc_sheet_b64")
                and media.get("motion_strip_b64")
            ):
                try:
                    judge_res = await self.backend.judge_candidate(
                        self.task,
                        base64.b64decode(media["arc_sheet_b64"]),
                        base64.b64decode(media["motion_strip_b64"]),
                    )
                except Exception:
                    judge_res = None

        return prog, s_res, media, craft, judge_res

    async def step(self, action: list[int], *, extra: Any = None) -> Any:
        from tinker_cookbook.renderers.base import ParseTermination
        from tinker_cookbook.rl.types import StepResult

        self._turn += 1
        parsed_msg, parse_term = self.renderer.parse_response(action)
        assistant_text = extract_assistant_text(parsed_msg)
        if parse_term == ParseTermination.MALFORMED:
            self._messages.append({"role": "assistant", "content": assistant_text})
        else:
            self._messages.append(parsed_msg)

        is_final = self._turn >= self.max_turns
        prog, s_res, media, craft, judge_res = await self._evaluate_response(
            assistant_text, run_judge=is_final
        )
        self.last_program = prog
        self.last_sandbox = s_res
        self.last_media = media
        self.last_craft = craft
        self.last_judge = judge_res
        self.last_shingles = list(s_res.ast_gate.shingles) if (s_res.ok and s_res.ast_gate) else []

        visual_craft_score = float(craft.get("visual_craft_score", 0.0)) if craft else 0.0
        video_judge_score = float(judge_res.get("judge_score", 0.0)) if judge_res else 0.0

        if not is_final:
            # Compute Turn-1 judge-free quality scalar strictly for Turn-2 monotonic blend
            t1_bd = compute_v3_reward(
                s_res,
                visual_craft_score=visual_craft_score,
                video_judge_score=0.0,
                diversity_mult=1.0,
                is_turn2=False,
            )
            self._t1_quality = (
                float(compute_v3_judge_free_quality(s_res, visual_craft_score=visual_craft_score)) if s_res.ok else 0.0
            )
            self._t1_passed = bool(s_res.ok)

            t2_parts: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": build_v3_turn2_prompt(
                        self.task.style_id,
                        s_res,
                        craft if craft else None,
                        {"sync_gate": t1_bd.sync_gate, "craft_gate": t1_bd.craft_gate},
                    ),
                }
            ]
            if s_res.ok:
                if media.get("arc_sheet_b64"):
                    t2_parts.append({"type": "text", "text": "Your Turn-1 6-Chapter Full-Song Arc (`arc_sheet.png`):"})
                    t2_parts.append(make_image_part_from_bytes(base64.b64decode(media["arc_sheet_b64"])))
                if media.get("motion_strip_b64"):
                    t2_parts.append(
                        {
                            "type": "text",
                            "text": "Your Turn-1 4x2 Beat-Locked Drop Motion Strip (`motion_strip.png`, red bar = kick):",
                        }
                    )
                    t2_parts.append(make_image_part_from_bytes(base64.b64decode(media["motion_strip_b64"])))
                if media.get("diagnostic_plot_b64"):
                    t2_parts.append({"type": "text", "text": "Your Turn-1 Telemetry Diagnostics (`diagnostic.png`):"})
                    t2_parts.append(make_image_part_from_bytes(base64.b64decode(media["diagnostic_plot_b64"])))

            self._messages.append({"role": "user", "content": t2_parts})
            try:
                next_obs = self.renderer.build_generation_prompt(self._messages, effort=self.pinned_effort)
            except TypeError:
                next_obs = self.renderer.build_generation_prompt(self._messages)
            return StepResult(
                reward=0.0,
                episode_done=False,
                next_observation=next_obs,
                next_stop_condition=self.renderer.get_stop_sequences(),
                metrics={
                    "v3/t1_ok": 1.0 if s_res.ok else 0.0,
                    "v3/t1_quality": round(self._t1_quality, 4),
                    "v3/t1_micro_sync": round(float(s_res.telemetry.micro_sync_score), 4)
                    if s_res.telemetry
                    else 0.0,
                    "v3/t1_craft": round(visual_craft_score, 4),
                },
            )

        # Final Turn 2 terminal reward (monotonic anti-sandbagging + multiplicative sync<->craft coupling)
        bd = compute_v3_reward(
            s_res,
            visual_craft_score=visual_craft_score,
            video_judge_score=video_judge_score,
            diversity_mult=1.0,
            turn1_quality_no_judge=self._t1_quality if self._t1_passed else None,
            is_turn2=True,
            reward_stage=self.reward_stage,
        )
        self.last_breakdown = bd.model_dump()
        tel = s_res.telemetry
        metrics = {
            "v3/pass_rate": 1.0 if s_res.ok else 0.0,
            "v3/t1_pass_rate": 1.0 if self._t1_passed else 0.0,
            "v3/t2_repair": 1.0 if (not self._t1_passed and s_res.ok) else 0.0,
            "v3/reward_raw": round(float(bd.total), 4),
            "v3/visual_craft": round(visual_craft_score, 4),
            "v3/style_spec": round(float(craft.get("r_style_spec", 0.0)), 4) if craft else 0.0,
            "v3/text_style": round(float(craft.get("r_text_style", 0.0)), 4) if craft else 0.0,
            "v3/chiaroscuro": round(float(craft.get("r_chiaroscuro", 0.0)), 4) if craft else 0.0,
            "v3/palette_arc": round(float(craft.get("r_palette_arc", 0.0)), 4) if craft else 0.0,
            "v3/chapter_div": round(float(craft.get("chapter_diversity", 0.0)), 4) if craft else 0.0,
            "v3/micro_sync": round(float(tel.micro_sync_score), 4) if tel else 0.0,
            "v3/macro_arc": round(float(tel.macro_arc_score), 4) if tel else 0.0,
            "v3/continuity": round(float(tel.continuity_score), 4) if tel else 0.0,
            "v3/param_edit": round(float(tel.param_edit_score), 4) if tel else 0.0,
            "v3/buf_a_act": round(float(tel.buffer_a_activity), 4) if tel else 0.0,
            "v3/sync_gate": round(float(bd.sync_gate), 4),
            "v3/craft_gate": round(float(bd.craft_gate), 4),
            "v3/judge_win": round(float(judge_res.get("win_score", 0.0)), 4) if judge_res else 0.0,
            "v3/judge_score": round(float(judge_res.get("judge_score", 0.0)), 4) if judge_res else 0.0,
            "v3/judge_called": 1.0 if judge_res is not None else 0.0,
        }
        self.last_metrics = metrics

        import tinker

        return StepResult(
            reward=float(bd.total),
            episode_done=True,
            next_observation=tinker.ModelInput.empty(),
            next_stop_condition=self.renderer.get_stop_sequences(),
            metrics=metrics,
        )


class V3EnvGroupBuilder(_BaseEnvGroupBuilder):
    """Tinker Cookbook EnvGroupBuilder with group-level AST shingle diversity penalty."""

    def __init__(
        self,
        task: V3EpisodeTask,
        renderer: Any,
        backend: V3RuntimeBackend,
        group_size: int = 6,
        pinned_effort: float = 0.7,
        reward_stage: str = "stage1",
    ) -> None:
        self.task = task
        self.renderer = renderer
        self.backend = backend
        self.group_size = group_size
        self.pinned_effort = pinned_effort
        self.reward_stage = reward_stage

    async def make_envs(self) -> Sequence[V3VisualDirectorEnv]:
        return [
            V3VisualDirectorEnv(
                self.task,
                self.renderer,
                self.backend,
                max_turns=2,
                pinned_effort=self.pinned_effort,
                reward_stage=self.reward_stage,
            )
            for _ in range(self.group_size)
        ]

    async def compute_group_rewards(
        self, trajectory_group: list[Any], env_group: Sequence[V3VisualDirectorEnv]
    ) -> list[tuple[float, dict[str, float]]]:
        """Penalize near-duplicate AST shingle collapse within a sampled rollout group."""
        n = len(env_group)
        shingles_list = [env.last_shingles for env in env_group]
        out: list[tuple[float, dict[str, float]]] = []
        for i, env in enumerate(env_group):
            si = shingles_list[i]
            if not si:
                out.append((0.0, {"v3/group_div_penalty": 0.0}))
                continue
            max_sim = 0.0
            for j in range(n):
                if i == j or not shingles_list[j]:
                    continue
                max_sim = max(max_sim, _jaccard(si, shingles_list[j]))
            # Mild anti-collapse penalty only when two rollouts share >72% of 5-token AST shingles
            excess = max(0.0, max_sim - 0.72) / 0.28
            raw_r = float(env.last_breakdown.get("total", 0.0))
            delta = -0.22 * excess * raw_r
            out.append(
                (
                    round(delta, 4),
                    {"v3/group_max_jaccard": round(max_sim, 4), "v3/group_div_penalty": round(delta, 4)},
                )
            )
        return out

    def logging_tags(self) -> list[str]:
        return [f"style:{self.task.style_id}", f"genre:{self.task.profile.genre}"]


def load_v3_tasks(
    corpus_manifest_path: Path,
    gold_opponents_index_path: Path | None,
    *,
    split: str = "train",
    style_ids: Sequence[str] = V3_TRAIN_STYLE_IDS,
) -> list[V3EpisodeTask]:
    """Load strictly split (song, style) episode tasks with preloaded images & WAV clips."""
    manifest = json.loads(corpus_manifest_path.read_text())
    opp_index: dict[str, Any] = {}
    if gold_opponents_index_path and gold_opponents_index_path.exists():
        opp_index = json.loads(gold_opponents_index_path.read_text())

    tasks: list[V3EpisodeTask] = []
    for rec in manifest["tracks"]:
        if rec.get("split") != split:
            continue
        prof_path = Path(rec["profile_path"])
        if not prof_path.exists():
            continue
        prof = V3SongProfile.model_validate_json(prof_path.read_text())
        if not prof.score_sheet_png_path or not Path(prof.score_sheet_png_path).exists():
            continue
        sheet_bytes = Path(prof.score_sheet_png_path).read_bytes()
        drop_wav = load_bytes_or_none((prof.representative_clips or {}).get("drop"))
        brk_wav = load_bytes_or_none((prof.representative_clips or {}).get("breakdown"))

        for style_id in style_ids:
            key = f"{prof.song_id}__{style_id}"
            opp = opp_index.get(key) or {}
            tasks.append(
                V3EpisodeTask(
                    song_id=prof.song_id,
                    style_id=style_id,
                    profile=prof,
                    score_sheet_bytes=sheet_bytes,
                    drop_wav_bytes=drop_wav,
                    breakdown_wav_bytes=brk_wav,
                    opp_arc_bytes=load_bytes_or_none(opp.get("arc_sheet_path")),
                    opp_motion_bytes=load_bytes_or_none(opp.get("motion_strip_path")),
                )
            )
    return tasks


class V3RLDataset(_BaseRLDataset):
    """Tinker Cookbook RLDataset yielding balanced multi-genre, multi-style episode batches."""

    def __init__(
        self,
        tasks: list[V3EpisodeTask],
        renderer: Any,
        backend: V3RuntimeBackend,
        *,
        groups_per_batch: int = 6,
        group_size: int = 6,
        num_batches: int = 160,
        pinned_effort: float = 0.7,
        reward_stage: str = "stage1",
        seed: int = 42,
    ) -> None:
        if not tasks:
            raise ValueError("V3RLDataset received zero tasks")
        self.tasks = tasks
        self.renderer = renderer
        self.backend = backend
        self.groups_per_batch = groups_per_batch
        self.group_size = group_size
        self.num_batches = num_batches
        self.pinned_effort = pinned_effort
        self.reward_stage = reward_stage

        # Build a deterministic style-balanced schedule across all batches
        rng = random.Random(seed)
        by_style: dict[str, list[V3EpisodeTask]] = {}
        for t in tasks:
            by_style.setdefault(t.style_id, []).append(t)
        styles = sorted(by_style.keys())
        self._schedule: list[list[V3EpisodeTask]] = []
        cursors = {s: 0 for s in styles}
        for s in styles:
            rng.shuffle(by_style[s])

        style_ring = 0
        for _ in range(num_batches):
            batch: list[V3EpisodeTask] = []
            for _g in range(groups_per_batch):
                st = styles[style_ring % len(styles)]
                style_ring += 1
                pool = by_style[st]
                if cursors[st] >= len(pool):
                    rng.shuffle(pool)
                    cursors[st] = 0
                batch.append(pool[cursors[st]])
                cursors[st] += 1
            self._schedule.append(batch)

    def __len__(self) -> int:
        return self.num_batches

    def get_batch(self, index: int) -> Sequence[V3EnvGroupBuilder]:
        batch = self._schedule[index % len(self._schedule)]
        return [
            V3EnvGroupBuilder(
                task,
                self.renderer,
                self.backend,
                group_size=self.group_size,
                pinned_effort=self.pinned_effort,
                reward_stage=self.reward_stage,
            )
            for task in batch
        ]
