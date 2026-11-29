"""Tinker EnvGroupBuilder with group-level AST Jaccard anti-collapse diversity."""

from __future__ import annotations

from typing import Any

from phasenraum.env.synaesthesia_env import SynaesthesiaEnv
from phasenraum.schema import TaskSpec
from phasenraum.scorers.reward import RollingArchiveDiversityPenalizer

try:
    from tinker_cookbook.rl.types import EnvGroupBuilder
except ImportError:
    EnvGroupBuilder = object  # type: ignore[misc,assignment]


class SynaesthesiaGroupBuilder(EnvGroupBuilder):
    """Creates G=8 Envs per prompt and applies group AST diversity penalties in compute_group_rewards."""

    def __init__(
        self,
        task: TaskSpec,
        renderer: Any,
        group_size: int = 8,
        pinned_effort: float = 0.7,
        diversity_penalizer: RollingArchiveDiversityPenalizer | None = None,
        env_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.task = task
        self.renderer = renderer
        self.group_size = group_size
        self.pinned_effort = pinned_effort
        self.diversity_penalizer = diversity_penalizer
        self.env_kwargs = env_kwargs or {}
        self._envs: list[SynaesthesiaEnv] = []

    async def make_envs(self) -> list[SynaesthesiaEnv]:
        created = [
            SynaesthesiaEnv(
                task=self.task,
                renderer=self.renderer,
                pinned_effort=self.pinned_effort,
                **self.env_kwargs,
            )
            for _ in range(self.group_size)
        ]
        # Rebind non-mutatingly so MinViableGroup retries & copy.copy(builder) never orphan temp dirs
        self._envs = [*self._envs, *created]
        return created

    async def compute_group_rewards(
        self, trajectory_group: Any, env_group: list[SynaesthesiaEnv] | None = None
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
        return [self.task.mode, self.task.subgenre, *self.task.style_ids]
