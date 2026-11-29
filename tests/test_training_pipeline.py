"""Unit tests for Inkling RL env, pairwise judge, dataset split isolation, and multimodal SFT datums."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from phasenraum.env.dataset import PhasenraumRLDataset
from phasenraum.env.synaesthesia_env import SynaesthesiaEnv
from phasenraum.fixtures.gold_artifacts import get_gold_artifacts
from phasenraum.schema import (
    AstGateResult,
    DspTelemetry,
    SandboxResult,
    TaskSpec,
    VisualSyncTelemetry,
)
from phasenraum.scorers.ast_gate import check_ast_gate
from phasenraum.scorers.inkling_small_judge import InklingSmallPairwiseJudge, _parse_verdict
from phasenraum.styles import HOLDOUT_STYLE_IDS, STYLE_FAMILIES, TRAIN_STYLE_IDS
from phasenraum.training.build_phase2_dataset import _build_holdout_reference_artifacts


def test_judge_parse_verdict_handles_prose_and_malformed():
    assert _parse_verdict('{"visual_winner": "A", "audio_winner": "B"}') == ("A", "B")
    assert _parse_verdict(
        'Candidate A has stronger brutalist contrast.\n{"visual_winner": "a", "audio_winner": "tie"}'
    ) == ("A", "TIE")
    assert _parse_verdict('{"visual_winner": "INVALID", "audio_winner": "B"}') == ("TIE", "B")
    assert _parse_verdict("no json here") == ("TIE", "TIE")


@pytest.mark.asyncio
async def test_judge_position_debiased_scoring_and_concurrency():
    judge = InklingSmallPairwiseJudge()

    # Candidate A wins in AB and Candidate B (=cand) wins in BA -> 1.0 win rate, 1.0 order agreement
    async def fake_compare(_style, _desc, _sub, vis_a, vis_b, wav_a=None, wav_b=None):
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


@pytest.mark.asyncio
async def test_env_turn1_skips_judge_and_turn2_runs_judge_and_cleans_up(tmp_path: Path):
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
            return {"role": "assistant", "content": [{"type": "text", "text": gold_json}]}, None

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

    # Mock sandbox execution so test stays fast & non-GPU in CI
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
        return fake_res, {"keyframes_b64": [], "perturbed_b64": [], "wav_b64": None}

    env._run_sandbox = fake_run_sandbox  # type: ignore[method-assign]

    await env.initial_observation()
    s1 = await env.step([1, 2, 3])
    assert (s1["episode_done"] if isinstance(s1, dict) else s1.episode_done) is False
    assert fake_judge.score_against_references.await_count == 0

    s2 = await env.step([4, 5, 6])
    assert (s2["episode_done"] if isinstance(s2, dict) else s2.episode_done) is True
    assert fake_judge.score_against_references.await_count == 1
    rew = s2["reward"] if isinstance(s2, dict) else s2.reward
    assert rew > 0.5

    tmp_dir = env._tmp_dir
    assert tmp_dir.exists()
    env.cleanup()
    assert not tmp_dir.exists()


def test_dataset_strict_train_holdout_split_isolation(tmp_path: Path):
    style_manifest: dict[str, list[str]] = {}
    for sid in STYLE_FAMILIES:
        p = tmp_path / f"{sid}.png"
        Image.new("RGB", (16, 16), (8, 8, 10)).save(p)
        style_manifest[sid] = [str(p)]
    (tmp_path / "style_manifest.json").write_text(json.dumps(style_manifest), encoding="utf-8")

    train_ds = PhasenraumRLDataset(data_root=tmp_path, renderer=None, split="train", groups_per_batch=12, num_batches=5)
    eval_ds = PhasenraumRLDataset(data_root=tmp_path, renderer=None, split="eval", groups_per_batch=6, num_batches=2)

    train_styles_seen = {sid for idx in range(5) for b in train_ds.get_batch(idx) for sid in b.task.style_ids}
    eval_styles_seen = {sid for idx in range(2) for b in eval_ds.get_batch(idx) for sid in b.task.style_ids}

    assert train_styles_seen.issubset(set(TRAIN_STYLE_IDS))
    assert not (train_styles_seen & set(HOLDOUT_STYLE_IDS))
    assert eval_styles_seen.issubset(set(HOLDOUT_STYLE_IDS))
    assert not (eval_styles_seen & set(TRAIN_STYLE_IDS))


def test_holdout_reference_artifacts_pass_ast_gate():
    refs = _build_holdout_reference_artifacts()
    assert set(refs.keys()) == set(HOLDOUT_STYLE_IDS)
    for sid, art in refs.items():
        gate = check_ast_gate(art)
        assert gate.passed, f"Holdout reference {sid} failed AST gate: {gate.reasons}"


def test_multimodal_sft_datum_preserves_image_chunks(tmp_path: Path):
    pytest.importorskip("tinker_cookbook")
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from phasenraum.tinker_utils import make_image_part

    img = tmp_path / "ref.png"
    Image.new("RGB", (32, 32), (10, 12, 16)).save(img)
    model_name = "thinkingmachines/Inkling-2-Mini"
    renderer = get_renderer(model_info.get_recommended_renderer_name(model_name), get_tokenizer(model_name))
    msgs = [
        {"role": "system", "content": "Output valid JSON."},
        {"role": "user", "content": [{"type": "text", "text": "Target:"}, make_image_part(img)]},
        {"role": "assistant", "content": '{"ok": true}'},
    ]
    mi, w = renderer.build_supervised_example(msgs, effort=0.7)
    datum = datum_from_model_input_weights(mi, w)
    assert len(datum.model_input.chunks) >= 2
    assert len(datum.loss_fn_inputs["weights"].data) == len(datum.loss_fn_inputs["target_tokens"].data)
