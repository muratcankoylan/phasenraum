"""Zero-Shot Holdout & Train Split Evaluation Harness for Inkling-2-Mini Checkpoints (Trackio-logged).

Evaluates any checkpoint (Base `thinkingmachines/Inkling-2-Mini`, SFT sampler weights, or
RL sampler weights) on:
- `eval` split: Strict zero-shot holdout styles (`ferrofluid_obsidian_spikes`, `infrared_bunker_lidar`)
- `train` split: Seen dark underground techno styles

Computes objective DSP/AV-sync metrics, Modal DINOv3+SigLIP2 contrastive style margin & dark
aesthetic score, LAION-CLAP audio alignment, and position-debiased `Inkling-Small` Audio+Vision
pairwise win rates. Saves top rendered contact sheets and artifacts for release inspection.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

from phasenraum.env.dataset import PhasenraumRLDataset
from phasenraum.env.synaesthesia_env import SynaesthesiaEnv
from phasenraum.scorers.inkling_small_judge import InklingSmallPairwiseJudge
from phasenraum.tracking import DEFAULT_TRACKIO_PROJECT, TrackioRun, load_project_env


async def evaluate_checkpoint(
    *,
    label: str,
    data_root: Path,
    model_name: str = "thinkingmachines/Inkling-2-Mini",
    model_path: str | None = None,
    split: str = "eval",
    num_prompts: int = 8,
    effort: float = 0.7,
    max_tokens: int = 8192,
    temperature: float = 0.7,
    concurrency: int = 4,
    use_modal: bool = True,
    use_judge: bool = True,
    out_dir: Path = Path("artifacts/eval"),
    trackio_project: str = DEFAULT_TRACKIO_PROJECT,
    trackio_space_id: str | None = None,
    sync_hf: bool = False,
    enable_trackio: bool = True,
) -> dict[str, Any]:
    load_project_env()
    import tinker
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    service = tinker.ServiceClient()
    if model_path:
        client = await service.create_sampling_client_async(model_path=model_path)
    else:
        client = await service.create_sampling_client_async(base_model=model_name)

    renderer = get_renderer(model_info.get_recommended_renderer_name(model_name), get_tokenizer(model_name))

    modal_sandbox_cls = None
    modal_scorer_cls = None
    if use_modal:
        import modal

        modal_sandbox_cls = modal.Cls.from_name("phasenraum-sandbox", "SandboxWorker")
        modal_scorer_cls = modal.Cls.from_name("phasenraum-scorer", "NeuralScorer")

    style_centroids: dict[str, list[float]] = {}
    centroids_path = data_root / "style_centroids.json"
    if centroids_path.exists():
        style_centroids = json.loads(centroids_path.read_text(encoding="utf-8"))

    ref_pool: dict[str, list[tuple[str, str | None]]] = {}
    ref_all_path = data_root / "reference_pool_all.json"
    ref_train_path = data_root / "reference_pool.json"
    ref_path = ref_all_path if ref_all_path.exists() else ref_train_path
    if ref_path.exists():
        raw_pool = json.loads(ref_path.read_text(encoding="utf-8"))
        ref_pool = {k: [(item[0], item[1]) for item in v] for k, v in raw_pool.items()}

    judge = InklingSmallPairwiseJudge() if use_judge else None

    ds = PhasenraumRLDataset(
        data_root=data_root,
        renderer=renderer,
        split=split,
        groups_per_batch=num_prompts,
        group_size=1,
        num_batches=1,
        pinned_effort=effort,
        seed=777 if split == "eval" else 333,
    )
    builders = ds.get_batch(0)

    run_dir = out_dir / f"{label}_{split}"
    run_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _eval_task(idx: int, task: Any) -> dict[str, Any]:
        async with sem:
            env = SynaesthesiaEnv(
                task=task,
                renderer=renderer,
                pinned_effort=effort,
                max_turns=2,
                modal_sandbox_cls=modal_sandbox_cls,
                modal_scorer_cls=modal_scorer_cls,
                style_centroids=style_centroids,
                pairwise_judge=judge,
                reference_pool=ref_pool,
                use_judge=use_judge,
            )
            rec: dict[str, Any] = {
                "task_id": task.task_id,
                "mode": task.mode,
                "style_ids": task.style_ids,
                "subgenre": task.subgenre,
                "turn1_ok": 0,
                "turn2_ok": 0,
                "malformed": 0,
                "reward": 0.0,
                "metrics": {},
                "saved_contact_sheet": None,
                "saved_artifact": None,
            }
            try:
                obs, stop = await env.initial_observation()
                for _turn in range(2):
                    resp = await asyncio.wait_for(
                        client.sample_async(
                            prompt=obs,
                            num_samples=1,
                            sampling_params=tinker.SamplingParams(
                                max_tokens=max_tokens, temperature=temperature, stop=stop
                            ),
                        ),
                        timeout=120.0,
                    )
                    toks = resp.sequences[0].tokens
                    step_res = await env.step(toks)
                    if step_res.metrics.get("malformed"):
                        rec["malformed"] += 1
                    if not step_res.episode_done:
                        rec["turn1_ok"] = int(step_res.metrics.get("turn1_ok", 0.0) > 0.5)
                        obs = step_res.next_observation
                        stop = step_res.next_stop_condition
                    else:
                        rec["turn2_ok"] = int(step_res.metrics.get("gate", 0.0) > 0.5)
                        rec["reward"] = float(step_res.reward)
                        rec["metrics"] = dict(step_res.metrics)
                        break

                if env.last_artifact is not None:
                    art_path = run_dir / f"{idx:02d}_{task.style_ids[0]}_{task.mode}.json"
                    art_path.write_text(env.last_artifact.model_dump_json(indent=2), encoding="utf-8")
                    rec["saved_artifact"] = str(art_path)
                if (
                    env.last_sandbox_result is not None
                    and env.last_sandbox_result.contact_sheet_png_path
                    and Path(env.last_sandbox_result.contact_sheet_png_path).exists()
                ):
                    cs_dst = run_dir / f"{idx:02d}_{task.style_ids[0]}_{task.mode}_sheet.png"
                    shutil.copy2(env.last_sandbox_result.contact_sheet_png_path, cs_dst)
                    rec["saved_contact_sheet"] = str(cs_dst)
            except Exception as exc:  # noqa: BLE001
                rec["error"] = str(exc)
                print(f"[eval {label}/{split} {idx + 1}/{num_prompts} ERROR] {exc}")
            finally:
                env.cleanup()
            print(
                f"[eval {label}/{split} {idx + 1}/{num_prompts}] {task.style_ids[0]:28s} ({task.mode:15s}) "
                f"t1={rec['turn1_ok']} t2={rec['turn2_ok']} rew={rec['reward']:.3f} "
                f"style={rec['metrics'].get('r_style_contrast', 0.0):.3f} "
                f"aes={rec['metrics'].get('r_aesthetic', 0.0):.3f} "
                f"vis_win={rec['metrics'].get('vlm_vis_win', 0.0):.3f}"
            )
            return rec

    records = await asyncio.gather(*(_eval_task(i, b.task) for i, b in enumerate(builders)))
    n = max(1, len(records))
    passed = [r for r in records if r["turn2_ok"] == 1]
    audio_records = [r for r in records if r["mode"] != "audio_to_visual"]
    audio_passed = [r for r in passed if r["mode"] != "audio_to_visual"]

    def _mean_present(key: str, subset: list[dict[str, Any]]) -> float:
        vals = [float(r["metrics"][key]) for r in subset if key in r["metrics"]]
        if not vals:
            return 0.0
        return round(sum(vals) / len(vals), 4)

    def _mean_zero_fill(key: str, subset: list[dict[str, Any]]) -> float:
        if not subset:
            return 0.0
        vals = [float(r["metrics"].get(key, 0.0)) for r in subset]
        return round(sum(vals) / len(vals), 4)

    summary = {
        "label": label,
        "split": split,
        "model_name": model_name,
        "model_path": model_path,
        "effort": effort,
        "num_prompts": len(records),
        "turn1_compile_rate": round(sum(r["turn1_ok"] for r in records) / n, 4),
        "turn2_gate_rate": round(sum(r["turn2_ok"] for r in records) / n, 4),
        "malformed_rate": round(sum(r["malformed"] for r in records) / (2 * n), 4),
        "mean_reward": round(sum(r["reward"] for r in records) / n, 4),
        "mean_r_style_contrast": _mean_zero_fill("r_style_contrast", records),
        "mean_style_margin": _mean_present("style_margin", passed),
        "mean_r_aesthetic": _mean_present("r_aesthetic", passed),
        "mean_r_av_sync": _mean_zero_fill("r_av_sync", records),
        "mean_r_audio_math": _mean_zero_fill("r_audio_math", audio_records),
        "mean_clap_score": _mean_present("clap_score", audio_passed),
        "mean_vlm_vis_win": _mean_present("vlm_vis_win", passed),
        "mean_vlm_aud_win": _mean_present("vlm_aud_win", audio_passed),
        "mean_judge_order_agreement": _mean_present("judge_order_agreement", passed),
        "passed_count": len(passed),
        "audio_mode_count": len(audio_records),
        "records": records,
    }

    with TrackioRun(
        project=trackio_project,
        name=f"eval-{label}-{split}",
        group=f"eval_{split}",
        space_id=trackio_space_id,
        sync_hf=sync_hf,
        enabled=enable_trackio,
        config={
            "stage": f"eval_{split}",
            "label": label,
            "model_name": model_name,
            "model_path": model_path or "base",
            "effort": effort,
            "num_prompts": num_prompts,
            "use_judge": use_judge,
        },
    ) as tracker:
        tracker.log(
            {k: v for k, v in summary.items() if isinstance(v, (int, float))},
            step=0,
        )

    out_json = run_dir / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    load_project_env()
    parser = argparse.ArgumentParser(description="Evaluate Inkling-2-Mini checkpoint on train or zero-shot holdout styles")
    parser.add_argument("--label", required=True, help="Checkpoint label (e.g. base, sft, rl)")
    parser.add_argument("--data-root", default="data/phase2_dataset")
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--model-path", default=None, help="Tinker sampler weights URI (`tinker://...`) or omit for base")
    parser.add_argument("--split", choices=["eval", "train"], default="eval")
    parser.add_argument("--num-prompts", type=int, default=8)
    parser.add_argument("--effort", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--no-modal", action="store_true")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--out-dir", default="artifacts/eval")
    parser.add_argument("--trackio-project", default=DEFAULT_TRACKIO_PROJECT)
    parser.add_argument("--trackio-space-id", default=None)
    parser.add_argument("--sync-hf", action="store_true")
    parser.add_argument("--no-trackio", action="store_true")
    args = parser.parse_args()

    res = asyncio.run(
        evaluate_checkpoint(
            label=args.label,
            data_root=Path(args.data_root),
            model_name=args.model,
            model_path=args.model_path,
            split=args.split,
            num_prompts=args.num_prompts,
            effort=args.effort,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            concurrency=args.concurrency,
            use_modal=not args.no_modal,
            use_judge=not args.no_judge,
            out_dir=Path(args.out_dir),
            trackio_project=args.trackio_project,
            trackio_space_id=args.trackio_space_id,
            sync_hf=args.sync_hf,
            enable_trackio=not args.no_trackio,
        )
    )
    compact = {k: v for k, v in res.items() if k != "records"}
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
