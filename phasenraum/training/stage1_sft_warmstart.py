"""Phase 4B: Tinker LoRA SFT Warm-Start on thinkingmachines/Inkling-2-Mini at pinned effort (Trackio-logged)."""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any

from phasenraum.tracking import DEFAULT_TRACKIO_PROJECT, TrackioRun, load_project_env


def prepare_sft_messages_with_turn1_mask(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Mask failed Turn 1 assistant outputs (`trainable=False`) so SFT only trains on verified code."""
    msgs = copy.deepcopy(row["messages"])
    turn1_ok = bool(row.get("turn1_ok", True))
    assistant_indices = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
    for pos, msg_idx in enumerate(assistant_indices):
        is_first_of_multi = len(assistant_indices) >= 2 and pos == 0
        msgs[msg_idx]["trainable"] = turn1_ok if is_first_of_multi else True
    return msgs


def run_sft(
    trajectories_jsonl: Path,
    model_name: str,
    pinned_effort: float,
    lora_rank: int,
    epochs: int,
    batch_size: int,
    save_name: str,
    *,
    lr_mult: float = 1.0,
    seed: int = 42,
    trackio_project: str = DEFAULT_TRACKIO_PROJECT,
    trackio_name: str | None = None,
    trackio_space_id: str | None = None,
    sync_hf: bool = False,
    enable_trackio: bool = True,
) -> dict[str, str]:
    load_project_env()
    import tinker
    from tinker_cookbook import hyperparam_utils, model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.renderers.base import TrainOnWhat
    from tinker_cookbook.supervised.common import compute_mean_nll, datum_from_model_input_weights
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(model_name)
    renderer = get_renderer(model_info.get_recommended_renderer_name(model_name), tokenizer)
    lr = hyperparam_utils.get_lr(model_name) * lr_mult

    rows = [json.loads(ln) for ln in trajectories_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        raise ValueError(f"No training trajectories found in {trajectories_jsonl}")

    service = tinker.ServiceClient()
    training_client = service.create_lora_training_client(base_model=model_name, rank=lora_rank)

    # Render multimodal supervised examples at pinned effort using `TrainOnWhat.CUSTOMIZED`
    # so failed Turn 1 outputs have weight=0 while verified Turn 2 repairs get full supervision.
    # `datum_from_model_input_weights(..., reduction="mean")` preserves ImageChunks and balances sequence length.
    datums_all: list[Any] = []
    skipped = 0
    for row in rows:
        try:
            masked_msgs = prepare_sft_messages_with_turn1_mask(row)
            model_input, weights = renderer.build_supervised_example(
                masked_msgs,
                train_on_what=TrainOnWhat.CUSTOMIZED,
                effort=pinned_effort,
            )
            datum = datum_from_model_input_weights(model_input, weights, reduction="mean")
            datums_all.append(datum)
        except Exception as exc:  # noqa: BLE001
            skipped += 1
            print(f"[SFT skip example {row.get('task_id', '?')}] {exc}")

    if not datums_all:
        raise RuntimeError(f"All {len(rows)} SFT examples failed preprocessing (skipped={skipped})")

    print(
        f"Starting Tinker SFT on {model_name} | examples={len(datums_all)} (skipped={skipped}) | "
        f"effort={pinned_effort} | lr={lr:.2e} | rank={lora_rank} | epochs={epochs}"
    )

    run_name = trackio_name or f"sft-{save_name}"
    with TrackioRun(
        project=trackio_project,
        name=run_name,
        group="stage1_sft",
        space_id=trackio_space_id,
        sync_hf=sync_hf,
        enabled=enable_trackio,
        config={
            "stage": "sft_warmstart",
            "model": model_name,
            "pinned_effort": pinned_effort,
            "lora_rank": lora_rank,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "num_examples": len(datums_all),
            "skipped_examples": skipped,
        },
    ) as tracker:
        steps_per_epoch = max(1, (len(datums_all) + batch_size - 1) // batch_size)
        for ep in range(epochs):
            order = list(range(len(datums_all)))
            random.Random(seed + ep).shuffle(order)
            for bi, i in enumerate(range(0, len(order), batch_size)):
                batch = [datums_all[idx] for idx in order[i : i + batch_size]]
                fwd_bwd = training_client.forward_backward(batch, loss_fn="cross_entropy").result()
                training_client.optim_step(tinker.AdamParams(learning_rate=lr)).result()

                step_idx = ep * steps_per_epoch + bi
                raw_metrics = dict(getattr(fwd_bwd, "metrics", {}) or {})
                try:
                    mean_nll = float(
                        compute_mean_nll(
                            [x["logprobs"] for x in fwd_bwd.loss_fn_outputs],
                            [d.loss_fn_inputs["weights"] for d in batch],
                        )
                    )
                except Exception:  # noqa: BLE001
                    mean_nll = None

                log_payload: dict[str, Any] = {
                    **raw_metrics,
                    "epoch": ep + (bi + 1) / steps_per_epoch,
                    "learning_rate": lr,
                }
                if mean_nll is not None:
                    log_payload["train_mean_nll"] = mean_nll

                tracker.log(log_payload, step=step_idx)
                tracker.watchdog.check_sft(step=step_idx, metrics=log_payload)
                if step_idx % 5 == 0 or bi == steps_per_epoch - 1:
                    print(f"[SFT ep={ep} step={step_idx}] train_mean_nll={mean_nll} raw={raw_metrics}")

        # Save BOTH full training state (required by Stage 2 RL `load_checkpoint_path`)
        # and sampler weights (for fast inference/eval with `create_sampling_client_async`).
        state_uri = training_client.save_state(name=f"{save_name}-state", overwrite=True).result().path
        sampler_uri = training_client.save_weights_for_sampler(name=save_name).result().path
        tracker.alert(
            "SFT checkpoints saved",
            f"state={state_uri} | sampler={sampler_uri}",
            level="info",
        )
        print(f"Saved SFT training state: {state_uri}")
        print(f"Saved SFT sampler weights: {sampler_uri}")
        return {"state_path": state_uri, "sampler_path": sampler_uri}


def main() -> None:
    load_project_env()
    parser = argparse.ArgumentParser(description="Stage 1 Tinker LoRA SFT Warm-Start (Inkling-2-Mini + Trackio)")
    parser.add_argument("--trajectories", default="artifacts/phase4_sft_trajectories.jsonl")
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--effort", type=float, default=0.7)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr-mult", type=float, default=1.0)
    parser.add_argument("--save-name", default="phasenraum-mini-sft-v1")
    parser.add_argument("--trackio-project", default=DEFAULT_TRACKIO_PROJECT)
    parser.add_argument("--trackio-name", default=None)
    parser.add_argument("--trackio-space-id", default=None)
    parser.add_argument("--sync-hf", action="store_true")
    parser.add_argument("--no-trackio", action="store_true")
    args = parser.parse_args()

    ckpts = run_sft(
        trajectories_jsonl=Path(args.trajectories),
        model_name=args.model,
        pinned_effort=args.effort,
        lora_rank=args.lora_rank,
        epochs=args.epochs,
        batch_size=args.batch_size,
        save_name=args.save_name,
        lr_mult=args.lr_mult,
        trackio_project=args.trackio_project,
        trackio_name=args.trackio_name,
        trackio_space_id=args.trackio_space_id,
        sync_hf=args.sync_hf,
        enable_trackio=not args.no_trackio,
    )
    out_dir = Path("artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase4_sft_checkpoint.txt").write_text(ckpts["state_path"] + "\n", encoding="utf-8")
    (out_dir / "phase4_sft_checkpoint.json").write_text(json.dumps(ckpts, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
