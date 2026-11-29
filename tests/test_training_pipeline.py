"""Unit tests for Inkling RL env, pairwise judge, dataset split isolation, and multimodal SFT datums."""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from phasenraum.env.dataset import PhasenraumRLDataset, split_audio_clips
from phasenraum.env.group_builder import SynaesthesiaGroupBuilder
from phasenraum.env.synaesthesia_env import (
    ParseTermination,
    StepResult,
    SynaesthesiaEnv,
    validate_artifact_matches_task,
)
from phasenraum.fixtures.gold_artifacts import get_gold_artifacts
from phasenraum.schema import (
    AstGateResult,
    AudioConditioningSpec,
    DspTelemetry,
    SandboxResult,
    TaskSpec,
    VisualSyncTelemetry,
)
from phasenraum.scorers.ast_gate import check_ast_gate
from phasenraum.scorers.inkling_small_judge import InklingSmallPairwiseJudge, _parse_verdict
from phasenraum.styles import HOLDOUT_STYLE_IDS, STYLE_FAMILIES, TRAIN_STYLE_IDS
from phasenraum.tracking import TrackioRun
from phasenraum.training.build_phase2_dataset import _build_holdout_reference_artifacts
from phasenraum.training.stage1_sft_warmstart import prepare_sft_messages_with_turn1_mask


def test_judge_parse_verdict_handles_prose_trailing_unrelated_json_and_malformed():
    assert _parse_verdict('{"visual_winner": "A", "audio_winner": "B"}') == ("A", "B")
    assert _parse_verdict(
        'Candidate A has stronger brutalist contrast.\n{"visual_winner": "a", "audio_winner": "tie"}'
    ) == ("A", "TIE")
    # Unrelated trailing JSON object MUST NOT shadow the actual verdict
    assert _parse_verdict(
        '{"visual_winner": "B", "audio_winner": "A"} metadata: {"contrast": 0.9}'
    ) == ("B", "A")
    assert _parse_verdict('{"visual_winner": "INVALID", "audio_winner": "B"}') == ("TIE", "B")
    assert _parse_verdict('{"unrelated": 123}') == ("TIE", "TIE")
    assert _parse_verdict("no json here") == ("TIE", "TIE")


@pytest.mark.asyncio
async def test_judge_position_debiased_scoring_and_concurrency():
    judge = InklingSmallPairwiseJudge()

    async def fake_compare(_style_pngs, _desc, _sub, vis_a, vis_b, wav_a=None, wav_b=None):
        if str(vis_a) == "cand.png":
            return ("A", "A")
        return ("B", "B")

    judge._compare_once = fake_compare  # type: ignore[method-assign]
    res = await judge.score_against_references(
        style_png="style.png",
        style_desc="Brutalist",
        subgenre="industrial_rumble",
        cand_vis_png="cand.png",
        ref_pairs=[("ref1.png", "ref1.wav"), ("ref2.png", "ref2.wav")],
        cand_wav="cand.wav",
    )
    assert res["visual_win_rate"] == 1.0
    assert res["audio_win_rate"] == 1.0
    assert res["order_agreement_rate"] == 1.0


@pytest.mark.asyncio
async def test_judge_init_lock_prevents_duplicate_clients():
    judge = InklingSmallPairwiseJudge()
    init_calls = 0

    async def slow_init() -> None:
        nonlocal init_calls
        if judge._sampling_client is not None:
            return
        async with judge._get_lock():
            if judge._sampling_client is not None:
                return
            await asyncio.sleep(0.02)
            init_calls += 1
            judge._sampling_client = object()
            judge._renderer = object()

    await asyncio.gather(*(slow_init() for _ in range(8)))
    assert init_calls == 1


def test_mode_switch_reward_hack_rejected():
    gold_coupled = get_gold_artifacts()["brutalist_monolith_shadows"]
    task_a2v = TaskSpec(
        task_id="a2v_check",
        mode="audio_to_visual",
        style_ids=["brutalist_monolith_shadows"],
        style_image_paths=["dummy.png"],
        subgenre="industrial_rumble",
        intent="dark concrete",
    )
    err = validate_artifact_matches_task(gold_coupled, task_a2v)
    assert err is not None and "Mode mismatch" in err


@pytest.mark.asyncio
async def test_env_turn1_skips_judge_preserves_thinking_returns_step_result_and_cleans_up(tmp_path: Path):
    style_png = tmp_path / "style.png"
    Image.new("RGB", (32, 32), (10, 12, 16)).save(style_png)
    ref_png = tmp_path / "ref.png"
    Image.new("RGB", (32, 32), (12, 14, 18)).save(ref_png)

    gold = get_gold_artifacts()["brutalist_monolith_shadows"]
    gold_json = gold.model_dump_json()

    class DummyRenderer:
        def build_generation_prompt(self, messages, effort=0.7):
            return {"messages": messages, "effort": effort}

        def get_stop_sequences(self):
            return ["<|end|>"]

        def parse_response(self, action):
            return (
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Plan concrete shadow SDF."},
                        {"type": "text", "text": gold_json},
                    ],
                },
                None,
            )

    fake_judge = AsyncMock()
    fake_judge.score_against_references.return_value = {
        "visual_win_rate": 0.75,
        "audio_win_rate": 0.80,
        "order_agreement_rate": 1.0,
    }

    task = TaskSpec(
        task_id="unit_t1_t2",
        mode="coupled_av",
        style_ids=["brutalist_monolith_shadows"],
        style_image_paths=[str(style_png)],
        subgenre="industrial_rumble",
        intent="dark concrete shadows",
        bpm_target=134.0,
    )
    env = SynaesthesiaEnv(
        task=task,
        renderer=DummyRenderer(),
        max_turns=2,
        pairwise_judge=fake_judge,
        reference_pool={"brutalist_monolith_shadows": [(str(ref_png), None)]},
        use_judge=True,
    )
    # Lazy temp dir must not exist until sandbox actually runs
    assert env._tmp_dir is None

    cs_path = tmp_path / "cs.png"
    Image.new("RGB", (32, 32), (20, 20, 24)).save(cs_path)
    fake_res = SandboxResult(
        ok=True,
        elapsed_ms=120.0,
        ast_gate=AstGateResult(passed=True, total_lines=40, shingles=["a", "b", "c"]),
        dsp=DspTelemetry(
            passed=True,
            rms_dbfs=-11.0,
            peak_dbfs=-1.0,
            crest_factor_db=10.0,
            dc_offset=0.0,
            sub_energy_ratio=0.35,
            mid_energy_ratio=0.40,
            high_energy_ratio=0.25,
            spectral_flatness=0.18,
            beat_autocorr_peak=0.72,
            estimated_bpm=134.0,
            bar_evolution_score=0.65,
            dsp_health_score=0.92,
        ),
        visual_sync=VisualSyncTelemetry(
            passed=True,
            spatial_variance=0.04,
            temporal_delta_mean=0.08,
            max_frame_l1=0.22,
            strobe_ratio=0.02,
            radial_depth_score=0.72,
            best_band_xcorr=0.68,
            best_band_name="sub",
            best_lag_frames=0,
            silent_l1_diff=0.12,
            swapped_audio_l1_diff=0.11,
            counterfactual_multiplier=1.0,
            param_perturbation_valid=True,
            param_l1_diffs=[0.11, 0.09, 0.08],
            av_sync_score=0.84,
            param_edit_score=0.80,
        ),
        contact_sheet_png_path=str(cs_path),
    )

    async def fake_run_sandbox(_artifact):
        _ = env._get_tmp_dir()
        return fake_res, {"keyframes_b64": [], "perturbed_b64": [], "wav_b64": None}

    env._run_sandbox = fake_run_sandbox  # type: ignore[method-assign]

    await env.initial_observation()
    s1 = await env.step([1, 2, 3])
    if ParseTermination is not None:
        # When tinker_cookbook is installed, StepResult must be the real dataclass (never a fallback dict)
        assert isinstance(s1, StepResult)
        assert s1.episode_done is False
        assert s1.metrics["malformed"] == 0.0
    else:
        assert s1["episode_done"] is False
    assert fake_judge.score_against_references.await_count == 0
    # Turn 1 assistant message preserves ThinkingPart for TmlV0Renderer prefix extension
    assert isinstance(env.history[2]["content"], list)
    assert any(p.get("type") == "thinking" for p in env.history[2]["content"])

    s2 = await env.step([4, 5, 6])
    done2 = s2.episode_done if hasattr(s2, "episode_done") else s2["episode_done"]
    rew2 = s2.reward if hasattr(s2, "reward") else s2["reward"]
    assert done2 is True
    assert fake_judge.score_against_references.await_count == 1
    assert rew2 > 0.5

    tmp_dir = env._tmp_dir
    assert tmp_dir is not None and tmp_dir.exists()
    env.cleanup()
    assert not tmp_dir.exists()


@pytest.mark.asyncio
async def test_group_builder_retry_does_not_orphan_envs():
    task = TaskSpec(
        task_id="retry_test",
        mode="coupled_av",
        style_ids=["brutalist_monolith_shadows"],
        style_image_paths=["dummy.png"],
        subgenre="industrial_rumble",
        intent="dark concrete",
    )
    builder = SynaesthesiaGroupBuilder(task=task, renderer=None, group_size=2, diversity_penalizer=None)
    batch1 = await builder.make_envs()
    d0 = batch1[0]._get_tmp_dir()
    batch2 = await builder.make_envs()
    d1 = batch2[0]._get_tmp_dir()
    assert d0.exists() and d1.exists()
    await builder.cleanup()
    assert not d0.exists() and not d1.exists()


def test_dataset_strict_train_holdout_split_and_centroid_and_audio_isolation(tmp_path: Path):
    style_manifest: dict[str, list[str]] = {}
    centroids_all: dict[str, list[float]] = {}
    for sid in STYLE_FAMILIES:
        p = tmp_path / f"{sid}.png"
        Image.new("RGB", (16, 16), (8, 8, 10)).save(p)
        style_manifest[sid] = [str(p)]
        centroids_all[sid] = [1.0, 0.0]
    (tmp_path / "style_manifest.json").write_text(json.dumps(style_manifest), encoding="utf-8")

    audio_manifest = [
        AudioConditioningSpec(
            clip_id=f"clip_{i:02d}",
            wav_path=str(tmp_path / f"clip_{i:02d}.wav"),
            spectrogram_png_path=str(tmp_path / f"clip_{i:02d}.png"),
            bpm=132.0,
            subgenre="berlin_dub",
        ).model_dump()
        for i in range(8)
    ]
    (tmp_path / "audio_manifest.json").write_text(json.dumps(audio_manifest), encoding="utf-8")

    train_ds = PhasenraumRLDataset(
        data_root=tmp_path,
        renderer=None,
        split="train",
        groups_per_batch=12,
        num_batches=5,
        env_kwargs={"style_centroids": centroids_all},
    )
    eval_ds = PhasenraumRLDataset(
        data_root=tmp_path,
        renderer=None,
        split="eval",
        groups_per_batch=6,
        num_batches=2,
        env_kwargs={"style_centroids": centroids_all},
    )

    # Zero holdout centroid leakage into training negatives
    assert set(train_ds.env_kwargs["style_centroids"].keys()) == set(TRAIN_STYLE_IDS)
    assert not (set(train_ds.env_kwargs["style_centroids"].keys()) & set(HOLDOUT_STYLE_IDS))
    # Eval split disables mutable diversity penalizer
    assert eval_ds.diversity_penalizer is None
    # Disjoint audio clips between train and eval splits
    train_clips = {c.clip_id for c in train_ds.audio_clips}
    eval_clips = {c.clip_id for c in eval_ds.audio_clips}
    assert train_clips and eval_clips and not (train_clips & eval_clips)

    train_styles_seen = {sid for idx in range(5) for b in train_ds.get_batch(idx) for sid in b.task.style_ids}
    eval_styles_seen = {sid for idx in range(2) for b in eval_ds.get_batch(idx) for sid in b.task.style_ids}
    assert train_styles_seen.issubset(set(TRAIN_STYLE_IDS))
    assert not (train_styles_seen & set(HOLDOUT_STYLE_IDS))
    assert eval_styles_seen.issubset(set(HOLDOUT_STYLE_IDS))


def test_holdout_reference_artifacts_pass_ast_gate():
    refs = _build_holdout_reference_artifacts()
    assert set(refs.keys()) == set(HOLDOUT_STYLE_IDS)
    for sid, art in refs.items():
        gate = check_ast_gate(art)
        assert gate.passed, f"Holdout reference {sid} failed AST gate: {gate.reasons}"


def test_sft_masks_failed_turn1_and_keeps_turn2():
    row_failed_t1 = {
        "turn1_ok": False,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "broken turn 1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "fixed turn 2"},
        ],
    }
    masked = prepare_sft_messages_with_turn1_mask(row_failed_t1)
    assert masked[2]["trainable"] is False
    assert masked[4]["trainable"] is True

    row_ok_t1 = {**row_failed_t1, "turn1_ok": True}
    unmasked = prepare_sft_messages_with_turn1_mask(row_ok_t1)
    assert unmasked[2]["trainable"] is True
    assert unmasked[4]["trainable"] is True


def test_trackio_run_thread_safe_and_local_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TRACKIO_DIR", str(tmp_path / "trackio_thread"))
    monkeypatch.setenv("TRACKIO_SPACE_ID", "should-not-be-used/space")

    with TrackioRun(project="phasenraum-thread-test", name="t1", local_only=True) as tracker:
        assert tracker.space_id is None
        with ThreadPoolExecutor(max_workers=2) as pool:
            pool.submit(tracker.log, {"gate": 0.9}, step=0).result()
            pool.submit(tracker.alert, "Thread alert", "ok", "info").result()


def test_multimodal_sft_datum_preserves_image_chunks_and_turn1_masking(tmp_path: Path):
    pytest.importorskip("tinker_cookbook")
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.renderers.base import TrainOnWhat
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from phasenraum.tinker_utils import make_image_part

    img = tmp_path / "ref.png"
    Image.new("RGB", (32, 32), (10, 12, 16)).save(img)
    model_name = "thinkingmachines/Inkling-2-Mini"
    renderer = get_renderer(model_info.get_recommended_renderer_name(model_name), get_tokenizer(model_name))
    row = {
        "turn1_ok": False,
        "messages": [
            {"role": "system", "content": "Output valid JSON."},
            {"role": "user", "content": [{"type": "text", "text": "Target:"}, make_image_part(img)]},
            {"role": "assistant", "content": "BAD_TURN_1"},
            {"role": "user", "content": "Fix it."},
            {"role": "assistant", "content": '{"ok": true}'},
        ],
    }
    masked = prepare_sft_messages_with_turn1_mask(row)
    mi, w = renderer.build_supervised_example(masked, train_on_what=TrainOnWhat.CUSTOMIZED, effort=0.7)
    datum = datum_from_model_input_weights(mi, w, reduction="mean")
    assert len(datum.model_input.chunks) >= 2
    assert len(datum.loss_fn_inputs["weights"].data) == len(datum.loss_fn_inputs["target_tokens"].data)
    assert sum(datum.loss_fn_inputs["weights"].data) == pytest.approx(1.0, rel=1e-3)
