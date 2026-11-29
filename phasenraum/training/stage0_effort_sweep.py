"""Phase 3 (Stage 0): Sweep thinking effort [0.2, 0.7, 0.9] on base Inkling-2-Mini at T=1.0 (Trackio-logged)."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from phasenraum.env.dataset import PhasenraumRLDataset
from phasenraum.env.synaesthesia_env import SynaesthesiaEnv
from phasenraum.tracking import DEFAULT_TRACKIO_PROJECT, TrackioRun, load_project_env


async def run_sweep(
    data_root: Path,
    efforts: list[float],
    num_prompts: int,
    max_tokens: int,
    model_name: str,
    use_modal: bool,
    concurrency: int = 4,
    *,
    trackio_project: str = DEFAULT_TRACKIO_PROJECT,
    trackio_name: str = "stage0-effort-sweep",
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
    client = await service.create_sampling_client_async(base_model=model_name)
    renderer = get_renderer(model_info.get_recommended_renderer_name(model_name), get_tokenizer(model_name))

    modal_sandbox_cls = None
    modal_scorer_cls = None
    style_centroids: dict[str, list[float]] = {}
    centroids_train_path = data_root / "style_centroids_train.json"
    centroids_path = centroids_train_path if centroids_train_path.exists() else (data_root / "style_centroids.json")
    if centroids_path.exists():
        from phasenraum.styles import TRAIN_STYLE_IDS

        raw_c = json.loads(centroids_path.read_text(encoding="utf-8"))
        style_centroids = {k: v for k, v in raw_c.items() if k in TRAIN_STYLE_IDS}

    if use_modal:
        import modal

        modal_sandbox_cls = modal.Cls.from_name("phasenraum-sandbox", "SandboxWorker")
        modal_scorer_cls = modal.Cls.from_name("phasenraum-scorer", "NeuralScorer")

    summary: dict[str, Any] = {"model": model_name, "max_tokens": max_tokens, "efforts": {}}
    sem = asyncio.Semaphore(max(1, concurrency))

    with TrackioRun(
        project=trackio_project,
        name=trackio_name,
        group="stage0_effort_sweep",
        space_id=trackio_space_id,
        sync_hf=sync_hf,
        enabled=enable_trackio,
        config={
            "stage": "effort_sweep",
            "model": model_name,
            "efforts": efforts,
            "num_prompts": num_prompts,
            "max_tokens": max_tokens,
            "use_modal": use_modal,
            "concurrency": concurrency,
        },
    ) as tracker:
        for step_idx, eff in enumerate(efforts):
            ds = PhasenraumRLDataset(
                data_root=data_root,
                renderer=renderer,
                split="train",
                groups_per_batch=num_prompts,
                group_size=1,
                num_batches=1,
                pinned_effort=eff,
                seed=101,
            )
            builders = ds.get_batch(0)

            async def _eval_one(task: Any) -> dict[str, Any]:
                async with sem:
                    env = SynaesthesiaEnv(
                        task=task,
                        renderer=renderer,
                        pinned_effort=eff,
                        max_turns=2,
                        modal_sandbox_cls=modal_sandbox_cls,
                        modal_scorer_cls=modal_scorer_cls,
                        style_centroids=style_centroids,
                        use_judge=False,
                    )
                    rec = {
                        "ok_t1": 0,
                        "ok_t2": 0,
                        "malformed": 0,
                        "reward": 0.0,
                        "tokens": [],
                        "r_style_contrast": 0.0,
                        "r_aesthetic": 0.0,
                        "r_av_sync": 0.0,
                        "clap_score": 0.0,
                    }
                    try:
                        obs, stop = await env.initial_observation()
                        for _turn in range(2):
                            resp = await client.sample_async(
                                prompt=obs,
                                num_samples=1,
                                sampling_params=tinker.SamplingParams(
                                    max_tokens=max_tokens, temperature=1.0, stop=stop
                                ),
                            )
                            toks = resp.sequences[0].tokens
                            rec["tokens"].append(len(toks))
                            step_res = await env.step(toks)
                            if step_res.metrics.get("malformed"):
                                rec["malformed"] += 1
                            if not step_res.episode_done:
                                if step_res.metrics.get("turn1_ok", 0.0) > 0.5:
                                    rec["ok_t1"] = 1
                                obs = step_res.next_observation
                                stop = step_res.next_stop_condition
                            else:
                                if step_res.metrics.get("gate", 0.0) > 0.5:
                                    rec["ok_t2"] = 1
                                rec["reward"] = float(step_res.reward)
                                rec["r_style_contrast"] = float(step_res.metrics.get("r_style_contrast", 0.0))
                                rec["r_aesthetic"] = (
                                    float(step_res.metrics["r_aesthetic"])
                                    if "r_aesthetic" in step_res.metrics
                                    else None
                                )
                                rec["r_av_sync"] = float(step_res.metrics.get("r_av_sync", 0.0))
                                rec["clap_score"] = (
                                    float(step_res.metrics["clap_score"])
                                    if "clap_score" in step_res.metrics
                                    else None
                                )
                                break
                    finally:
                        env.cleanup()
                    return rec

            results = await asyncio.gather(*(_eval_one(b.task) for b in builders))
            n = max(1, len(results))
            all_toks = [tok for r in results for tok in r["tokens"]]
            aes_vals = [float(r["r_aesthetic"]) for r in results if r.get("r_aesthetic") is not None]
            clap_vals = [float(r["clap_score"]) for r in results if r.get("clap_score") is not None]
            eff_metrics = {
                "effort": eff,
                "num_prompts": len(results),
                "turn1_compile_rate": round(sum(r["ok_t1"] for r in results) / n, 4),
                "turn2_gate_rate": round(sum(r["ok_t2"] for r in results) / n, 4),
                "malformed_rate": round(sum(r["malformed"] for r in results) / (2 * n), 4),
                "mean_reward": round(sum(r["reward"] for r in results) / n, 4),
                "mean_r_style_contrast": round(sum(r["r_style_contrast"] for r in results) / n, 4),
                "mean_r_aesthetic": round(sum(aes_vals) / len(aes_vals), 4) if aes_vals else 0.0,
                "mean_r_av_sync": round(sum(r["r_av_sync"] for r in results) / n, 4),
                "mean_clap_score": round(sum(clap_vals) / len(clap_vals), 4) if clap_vals else 0.0,
                "mean_tokens_per_turn": round(sum(all_toks) / max(1, len(all_toks)), 1),
            }
            summary["efforts"][str(eff)] = eff_metrics
            print(f"[Effort Sweep effort={eff}] {json.dumps(eff_metrics)}")
            tracker.log(eff_metrics, step=step_idx)
            if eff_metrics["malformed_rate"] > 0.25:
                tracker.alert(
                    "High malformed rate in effort sweep",
                    f"effort={eff} produced malformed_rate={eff_metrics['malformed_rate']:.3f}",
                    level="warn",
                )

    return summary


def main() -> None:
    load_project_env()
    parser = argparse.ArgumentParser(description="Stage 0 Effort Sweep on Base Inkling-2-Mini (Trackio)")
    parser.add_argument("--data-root", default="data/phase2_dataset")
    parser.add_argument("--efforts", default="0.2,0.7,0.9")
    parser.add_argument("--num-prompts", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--use-modal", action="store_true")
    parser.add_argument("--out", default="artifacts/phase3_baseline_sweep.json")
    parser.add_argument("--trackio-project", default=DEFAULT_TRACKIO_PROJECT)
    parser.add_argument("--trackio-name", default="stage0-effort-sweep")
    parser.add_argument("--trackio-space-id", default=None)
    parser.add_argument("--sync-hf", action="store_true")
    parser.add_argument("--no-trackio", action="store_true")
    args = parser.parse_args()

    efforts = [float(x.strip()) for x in args.efforts.split(",")]
    res = asyncio.run(
        run_sweep(
            data_root=Path(args.data_root),
            efforts=efforts,
            num_prompts=args.num_prompts,
            max_tokens=args.max_tokens,
            model_name=args.model,
            use_modal=args.use_modal,
            concurrency=args.concurrency,
            trackio_project=args.trackio_project,
            trackio_name=args.trackio_name,
            trackio_space_id=args.trackio_space_id,
            sync_hf=args.sync_hf,
            enable_trackio=not args.no_trackio,
        )
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
