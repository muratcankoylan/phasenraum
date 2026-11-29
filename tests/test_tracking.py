"""Tests for Trackio experiment tracking, alert watchdog, and Tinker ml_log routing."""

from __future__ import annotations

import math

import pytest

from phasenraum.tracking import (
    TrackioRun,
    configure_tinker_trackio,
    resolve_trackio_space_id,
    sanitize_metrics,
)


def test_sanitize_metrics_handles_bool_and_non_finite():
    clean, bad = sanitize_metrics(
        {
            "loss": 1.25,
            "ok": True,
            "nan_val": float("nan"),
            "inf_val": float("inf"),
            "text_skip": "ignored",
        }
    )
    assert clean == {"loss": 1.25, "ok": 1.0}
    assert set(bad) == {"nan_val", "inf_val"}


def test_resolve_space_id_prefers_explicit_then_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("TRACKIO_SPACE_ID", raising=False)
    assert resolve_trackio_space_id("alice/custom-space") == "alice/custom-space"
    monkeypatch.setenv("TRACKIO_SPACE_ID", "bob/env-space")
    assert resolve_trackio_space_id() == "bob/env-space"
    assert resolve_trackio_space_id("alice/override") == "alice/override"


def test_trackio_run_logs_and_alerts_locally(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TRACKIO_DIR", str(tmp_path / "trackio_db"))
    monkeypatch.delenv("TRACKIO_SPACE_ID", raising=False)

    with TrackioRun(
        project="phasenraum-test",
        name="unit-smoke",
        group="unit",
        space_id=None,
        config={"effort": 0.7, "lora_rank": 32},
    ) as tracker:
        tracker.log({"loss": 2.4, "gate": 0.9}, step=0)
        tracker.log({"loss": 1.8, "gate": 1.0, "bad": math.nan}, step=1)
        tracker.watchdog.check_rl(step=25, metrics={"gate": 0.12, "r_group_diversity": -0.14})
        tracker.alert("Milestone", "Smoke test complete", level="info")


def test_configure_tinker_trackio_disables_wandb_and_routes_metrics(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    pytest.importorskip("tinker_cookbook")
    monkeypatch.setenv("TRACKIO_DIR", str(tmp_path / "trackio_tinker_db"))
    monkeypatch.delenv("TRACKIO_SPACE_ID", raising=False)

    import tinker_cookbook.utils.ml_log as ml_log

    resolved = configure_tinker_trackio(space_id=None, sync_hf=False, group="stage2_rl_test")
    assert resolved is None
    assert ml_log._wandb_available is False
    assert ml_log._trackio_available is True

    ml_logger = ml_log.setup_logging(
        log_dir=str(tmp_path / "logs"),
        wandb_project="phasenraum-tinker-test",
        wandb_name="rl-bridge-smoke",
        config={"lr": 1e-5, "effort": 0.7},
        do_configure_logging_module=False,
    )
    try:
        # Confirm no WandbLogger exists in MultiplexLogger, only TrackioLogger + Json/PrettyPrint
        logger_types = [type(lg).__name__ for lg in ml_logger.loggers]
        assert "WandbLogger" not in logger_types
        assert "PhasenraumTrackioLogger" in logger_types

        ml_logger.log_metrics({"reward/mean": 0.62, "gate": 0.88, "r_group_diversity": -0.01}, step=1)
    finally:
        ml_logger.close()


def test_watchdog_skips_eval_metrics_and_reads_env_all_keys():
    from phasenraum.tracking import DiagnosticAlertWatchdog

    fired: list[tuple[str, str]] = []

    class StubRun:
        def alert(self, *, title: str, text: str, level: object) -> None:
            fired.append((title, str(level)))

    wd = DiagnosticAlertWatchdog(run=StubRun())
    # Test/eval metrics must not trigger training alerts
    wd.check_rl(step=25, metrics={"test/env/all/gate": 0.0, "test/env/all/malformed": 1.0})
    assert fired == []

    # Training env/all/gate collapse after step 10 triggers alert
    wd.check_rl(step=25, metrics={"env/all/gate": 0.15})
    assert any("gate collapse" in t.lower() for t, _ in fired)

    # SFT check handles train_mean_nll=0.0 explicitly (fires vanishing loss after step 5)
    fired.clear()
    wd.check_sft(step=10, metrics={"train_mean_nll": 0.0})
    assert any("vanishing loss" in t.lower() for t, _ in fired)
    fired.clear()
    wd.check_sft(step=11, metrics={"train_mean_nll": 8.5})
    assert any("loss divergence" in t.lower() for t, _ in fired)

