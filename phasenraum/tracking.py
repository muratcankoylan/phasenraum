"""Trackio (Hugging Face / gradio-app, MIT) experiment tracking and diagnostic alerts.

Replaces Weights & Biases across every Phasenraum stage (effort sweep, teacher synthesis,
LoRA SFT, and Tinker RL) with local-first SQLite logging plus optional Hugging Face Space
sync via `HF_TOKEN` / `TRACKIO_SPACE_ID`.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

DEFAULT_TRACKIO_PROJECT = "phasenraum"
DEFAULT_TRACKIO_SPACE_SUFFIX = "phasenraum-trackio"


def load_project_env(env_path: Path | None = None) -> Path | None:
    """Load `.env` from workspace root without overriding explicit shell variables."""
    if env_path is not None:
        if env_path.exists():
            load_dotenv(env_path, override=False)
            return env_path
        return None

    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent.parent / ".env",
    ]
    for p in candidates:
        if p.exists():
            load_dotenv(p, override=False)
            return p
    return None


def resolve_hf_username() -> str | None:
    """Resolve authenticated Hugging Face username from `HF_TOKEN` without printing secrets."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        return None
    try:
        from huggingface_hub import HfApi

        info = HfApi(token=token).whoami()
        name = info.get("name")
        return str(name) if name else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not resolve Hugging Face username from HF_TOKEN: %s", exc)
        return None


def resolve_trackio_space_id(
    explicit_space_id: str | None = None,
    *,
    sync_hf: bool = False,
) -> str | None:
    """Resolve Trackio HF Space target (`<username>/<space>`) or `None` for local-only mode."""
    if explicit_space_id:
        return explicit_space_id.strip()

    env_space = os.environ.get("TRACKIO_SPACE_ID", "").strip()
    if env_space:
        return env_space

    if sync_hf:
        user = resolve_hf_username()
        if user:
            return f"{user}/{DEFAULT_TRACKIO_SPACE_SUFFIX}"
        logger.warning("--sync-hf requested, but HF_TOKEN could not resolve a username; using local Trackio SQLite.")
    return None


def sanitize_metrics(metrics: dict[str, Any]) -> tuple[dict[str, float], list[str]]:
    """Convert numeric metrics to finite floats and return any NaN/Inf keys."""
    clean: dict[str, float] = {}
    bad_keys: list[str] = []
    for k, v in metrics.items():
        if isinstance(v, bool):
            clean[k] = 1.0 if v else 0.0
        elif isinstance(v, (int, float)):
            fv = float(v)
            if math.isnan(fv) or math.isinf(fv):
                bad_keys.append(k)
            else:
                clean[k] = fv
    return clean, bad_keys


def _pick_metric(clean: dict[str, float], preferred_keys: tuple[str, ...]) -> float | None:
    for key in preferred_keys:
        if key in clean:
            return clean[key]
    return None


class DiagnosticAlertWatchdog:
    """Structured `run.alert()` watchdog for SFT and multi-turn RL failure modes."""

    def __init__(self, *, save_every: int = 20, run: Any = None) -> None:
        self.save_every = save_every
        self.run = run
        self._best_reward: float | None = None
        self._stale_steps = 0

    def bind_run(self, run: Any) -> None:
        self.run = run

    def fire(self, title: str, text: str, level: str = "warn") -> None:
        import trackio

        lvl_map = {
            "info": trackio.AlertLevel.INFO,
            "warn": trackio.AlertLevel.WARN,
            "error": trackio.AlertLevel.ERROR,
        }
        lvl = lvl_map.get(level.lower(), trackio.AlertLevel.WARN)
        if self.run is not None:
            self.run.alert(title=title, text=text, level=lvl)
        else:
            trackio.alert(title=title, text=text, level=lvl)

    def check_sft(self, step: int, metrics: dict[str, Any]) -> None:
        clean, bad_keys = sanitize_metrics(metrics)
        if bad_keys:
            self.fire(
                "SFT NaN/Inf metric",
                f"Non-finite values at step {step}: {', '.join(bad_keys)}",
                level="error",
            )
            return

        loss = _pick_metric(clean, ("train_mean_nll", "loss", "train/loss", "cross_entropy"))
        if loss is None:
            return
        if step >= 10 and loss > 8.0:
            self.fire(
                "SFT loss divergence",
                f"Loss={loss:.4f} at step {step}; check learning rate or effort tokenization.",
                level="error",
            )
        elif step >= 5 and abs(loss) < 1e-6:
            self.fire(
                "SFT vanishing loss",
                f"Loss={loss:.2e} at step {step}; possible label-masking bug.",
                level="warn",
            )

    def check_rl(self, step: int | None, metrics: dict[str, Any]) -> None:
        clean, bad_keys = sanitize_metrics(metrics)
        step_i = int(step) if step is not None else 0
        if bad_keys:
            self.fire(
                "RL NaN/Inf metric",
                f"Non-finite RL metrics at step {step_i}: {', '.join(bad_keys)}",
                level="error",
            )
            return

        # Skip pure evaluation event payloads (test/* or eval/*) so holdout evals don't trigger train alerts
        has_train_keys = any(not (k.startswith("test/") or k.startswith("eval/")) for k in clean)
        if not has_train_keys:
            return

        gate = _pick_metric(clean, ("env/all/gate", "gate"))
        if gate is not None and step_i >= 20 and gate < 0.25:
            self.fire(
                "RL compile/DSP gate collapse",
                f"Pass rate gate={gate:.3f} at step {step_i} (<0.25). Check KL penalty or lr.",
                level="error",
            )

        div_pen = _pick_metric(clean, ("env/all/r_group_diversity", "r_group_diversity"))
        if div_pen is not None and div_pen < -0.09:
            self.fire(
                "RL AST clone collapse warning",
                f"Mean r_group_diversity={div_pen:.3f} at step {step_i}; trajectories converging to template clones.",
                level="warn",
            )

        malformed = _pick_metric(clean, ("env/all/malformed", "malformed"))
        if malformed is not None and malformed > 0.20:
            self.fire(
                "High ParseTermination.MALFORMED rate",
                f"malformed={malformed:.3f} at step {step_i}; inspect max_tokens or thinking effort cap.",
                level="warn",
            )

        reward = _pick_metric(
            clean,
            ("env/all/reward/total", "reward/mean", "train/reward", "reward"),
        )
        if reward is not None:
            if self._best_reward is None or reward > self._best_reward + 0.005:
                self._best_reward = reward
                self._stale_steps = 0
            else:
                self._stale_steps += 1
                if self._stale_steps == 40:
                    self.fire(
                        "RL reward plateau",
                        f"No reward improvement for 40 logged steps (best={self._best_reward:.4f}, curr={reward:.4f}).",
                        level="warn",
                    )


class TrackioRun:
    """Thread-safe context manager for standalone scripts (effort sweep, teacher synth, SFT, eval)."""

    def __init__(
        self,
        *,
        project: str | None = None,
        name: str | None = None,
        group: str | None = None,
        config: dict[str, Any] | None = None,
        space_id: str | None = None,
        sync_hf: bool = False,
        local_only: bool = False,
        enabled: bool = True,
    ) -> None:
        load_project_env()
        self.project = project or os.environ.get("TRACKIO_PROJECT") or DEFAULT_TRACKIO_PROJECT
        self.name = name
        self.group = group
        self.config = config or {}
        self.local_only = local_only
        self.space_id = None if local_only else resolve_trackio_space_id(space_id, sync_hf=sync_hf)
        self.enabled = enabled
        self.run: Any = None
        self.watchdog = DiagnosticAlertWatchdog()

    def __enter__(self) -> "TrackioRun":
        if not self.enabled:
            return self
        import trackio

        saved_env_space = None
        if self.local_only and "TRACKIO_SPACE_ID" in os.environ:
            saved_env_space = os.environ.pop("TRACKIO_SPACE_ID")
        try:
            self.run = trackio.init(
                project=self.project,
                name=self.name,
                group=self.group,
                space_id=self.space_id,
                config=self.config,
                auto_log_gpu=False,
            )
            self.watchdog.bind_run(self.run)
        finally:
            if saved_env_space is not None:
                os.environ["TRACKIO_SPACE_ID"] = saved_env_space
        return self

    def log(self, metrics: dict[str, Any], *, step: int | None = None) -> None:
        if not self.enabled or self.run is None:
            return

        clean, bad_keys = sanitize_metrics(metrics)
        if bad_keys:
            self.watchdog.fire(
                "Non-finite metric dropped",
                f"Skipped non-finite keys at step {step}: {', '.join(bad_keys)}",
                level="error",
            )
        if clean:
            self.run.log(clean, step=step)

    def alert(self, title: str, text: str = "", level: str = "info") -> None:
        if not self.enabled or self.run is None:
            return
        self.watchdog.fire(title=title, text=text, level=level)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if not self.enabled or self.run is None:
            return

        if exc_type is not None:
            self.watchdog.fire(
                f"Run crashed: {exc_type.__name__}",
                str(exc_val)[:500],
                level="error",
            )
        self.run.finish()
        self.run = None
        self.watchdog.bind_run(None)


def configure_tinker_trackio(
    *,
    space_id: str | None = None,
    sync_hf: bool = False,
    group: str | None = "stage2_rl",
    save_every: int = 20,
) -> str | None:
    """Route `tinker_cookbook.utils.ml_log` exclusively to Trackio (never W&B).

    Patches `ml_log.setup_logging`'s `TrackioLogger` so it calls `self.run.log/alert/finish`
    directly (safe across worker threads), honors `space_id`, `group`, `auto_log_gpu=False`,
    returns the HF Space URL via `get_logger_url()`, and fires automated alerts on RL failures.
    """
    load_project_env()
    resolved_space = resolve_trackio_space_id(space_id, sync_hf=sync_hf)

    import trackio
    import tinker_cookbook.utils.ml_log as ml_log

    # Guarantee Weights & Biases is strictly disabled even if installed globally.
    ml_log._wandb_available = False
    ml_log._trackio_available = True
    ml_log.trackio = trackio

    class PhasenraumTrackioLogger(ml_log.Logger):
        def __init__(
            self,
            project: str | None = None,
            config: Any | None = None,
            log_dir: str | Path | None = None,
            trackio_name: str | None = None,
        ) -> None:
            self.space_id = resolved_space
            self.run = trackio.init(
                project=project or DEFAULT_TRACKIO_PROJECT,
                name=trackio_name,
                group=group,
                space_id=resolved_space,
                config=ml_log.dump_config(config) if config else None,
                auto_log_gpu=False,
            )
            self.watchdog = DiagnosticAlertWatchdog(save_every=save_every, run=self.run)

        def log_hparams(self, config: Any) -> None:
            return None

        def log_metrics(self, metrics: dict[str, Any], step: int | None = None) -> None:
            if self.run is None:
                return
            clean, _ = sanitize_metrics(metrics)
            if clean:
                self.run.log(clean, step=step)
            self.watchdog.check_rl(step=step, metrics=metrics)

        def get_logger_url(self) -> str | None:
            if self.space_id:
                return f"https://huggingface.co/spaces/{self.space_id}"
            return None

        def close(self) -> None:
            if self.run is not None:
                self.run.finish()
                self.run = None
                self.watchdog.bind_run(None)

    ml_log.TrackioLogger = PhasenraumTrackioLogger  # type: ignore[misc]
    return resolved_space
