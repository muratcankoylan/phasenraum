"""Phase 5 (Stage 2): Multi-Turn Contrastive & Cross-Modal RL on Tinker (Inkling-2-Mini).

Wires PhasenraumRLDataset + SynaesthesiaGroupBuilder + Modal SandboxWorker + Modal NeuralScorer
+ InklingSmallPairwiseJudge directly into `tinker_cookbook.rl.train.main`, streaming all
metrics and automated diagnostic alerts to Trackio (Hugging Face / gradio-app, MIT).
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

import chz
from tinker_cookbook.rl.types import RLDatasetBuilder

from phasenraum.env.dataset import PhasenraumRLDataset
from phasenraum.scorers.inkling_small_judge import InklingSmallPairwiseJudge
from phasenraum.styles import TRAIN_STYLE_IDS
from phasenraum.tracking import (
    DEFAULT_TRACKIO_PROJECT,
    configure_tinker_trackio,
    load_project_env,
)


@chz.chz
class PhasenraumDatasetBuilder(RLDatasetBuilder):
    data_root: str
    model_name: str
    pinned_effort: float
    groups_per_batch: int
    group_size: int
    num_batches: int
    use_modal: bool
    use_judge: bool
    centroids_json: str | None = None
    ref_pool_json: str | None = None
    eval_ref_pool_json: str | None = None

    async def __call__(self):
        from tinker_cookbook import model_info
        from tinker_cookbook.renderers import get_renderer
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        renderer = get_renderer(
            model_info.get_recommended_renderer_name(self.model_name),
            get_tokenizer(self.model_name),
        )

        modal_sandbox_cls = None
        modal_scorer_cls = None
        if self.use_modal:
            import modal

            modal_sandbox_cls = modal.Cls.from_name("phasenraum-sandbox", "SandboxWorker")
            modal_scorer_cls = modal.Cls.from_name("phasenraum-scorer", "NeuralScorer")

        all_centroids: dict[str, list[float]] = {}
        if self.centroids_json and Path(self.centroids_json).exists():
            all_centroids = json.loads(Path(self.centroids_json).read_text(encoding="utf-8"))
        # Strictly exclude holdout centroids from training contrastive negatives
        train_centroids = {k: v for k, v in all_centroids.items() if k in TRAIN_STYLE_IDS}

        train_ref_pool: dict[str, list[tuple[str, str | None]]] = {}
        if self.ref_pool_json and Path(self.ref_pool_json).exists():
            raw_pool = json.loads(Path(self.ref_pool_json).read_text(encoding="utf-8"))
            train_ref_pool = {k: [(item[0], item[1]) for item in v] for k, v in raw_pool.items() if k in TRAIN_STYLE_IDS}

        eval_ref_pool: dict[str, list[tuple[str, str | None]]] = {}
        eval_pool_path = (
            Path(self.eval_ref_pool_json)
            if self.eval_ref_pool_json
            else Path(self.data_root) / "reference_pool_all.json"
        )
        if eval_pool_path.exists():
            raw_eval_pool = json.loads(eval_pool_path.read_text(encoding="utf-8"))
            eval_ref_pool = {k: [(item[0], item[1]) for item in v] for k, v in raw_eval_pool.items()}
        else:
            eval_ref_pool = train_ref_pool

        judge = InklingSmallPairwiseJudge() if self.use_judge else None

        train_env_kwargs: dict[str, Any] = {
            "max_turns": 2,
            "modal_sandbox_cls": modal_sandbox_cls,
            "modal_scorer_cls": modal_scorer_cls,
            "style_centroids": train_centroids,
            "pairwise_judge": judge,
            "reference_pool": train_ref_pool,
            "use_judge": self.use_judge,
        }
        eval_env_kwargs: dict[str, Any] = {
            "max_turns": 2,
            "modal_sandbox_cls": modal_sandbox_cls,
            "modal_scorer_cls": modal_scorer_cls,
            "style_centroids": all_centroids,
            "pairwise_judge": judge,
            "reference_pool": eval_ref_pool,
            "use_judge": self.use_judge,
        }

        train_ds = PhasenraumRLDataset(
            data_root=Path(self.data_root),
            renderer=renderer,
            split="train",
            groups_per_batch=self.groups_per_batch,
            group_size=self.group_size,
            num_batches=self.num_batches,
            pinned_effort=self.pinned_effort,
            seed=42,
            env_kwargs=train_env_kwargs,
        )
        eval_ds = PhasenraumRLDataset(
            data_root=Path(self.data_root),
            renderer=renderer,
            split="eval",
            groups_per_batch=8,
            group_size=2,
            num_batches=1,
            pinned_effort=self.pinned_effort,
            seed=999,
            env_kwargs=eval_env_kwargs,
        )
        return train_ds, eval_ds


def main() -> None:
    load_project_env()

    parser = argparse.ArgumentParser(description="Phase 5 Tinker RL Training (Inkling-2-Mini + Trackio)")
    parser.add_argument("--data-root", default="data/phase2_dataset")
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--sft-checkpoint", default=None, help="Tinker SFT training state URI from Phase 4")
    parser.add_argument("--effort", type=float, default=0.7)
    parser.add_argument("--lr-mult", type=float, default=0.1, help="Multiplier on hyperparam_utils.get_lr()")
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--groups-per-batch", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--sampling-steps-ahead", type=int, default=1)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--log-path", default="artifacts/phase5_rl_run")
    parser.add_argument("--trackio-project", default=DEFAULT_TRACKIO_PROJECT)
    parser.add_argument("--trackio-name", default="phasenraum-mini-rl-v1")
    parser.add_argument("--trackio-space-id", default=None, help="Optional HF Space '<user>/<space>' for Trackio sync")
    parser.add_argument("--sync-hf", action="store_true", help="Auto-sync Trackio to '<hf-user>/phasenraum-trackio'")
    parser.add_argument("--no-trackio", action="store_true", help="Disable Trackio logging")
    parser.add_argument("--centroids-json", default="data/phase2_dataset/style_centroids.json")
    parser.add_argument("--ref-pool-json", default="data/phase2_dataset/reference_pool.json")
    parser.add_argument("--eval-ref-pool-json", default="data/phase2_dataset/reference_pool_all.json")
    parser.add_argument("--use-modal", action="store_true")
    parser.add_argument("--use-judge", action="store_true")
    args = parser.parse_args()

    from tinker_cookbook import hyperparam_utils
    from tinker_cookbook.rl.train import AsyncConfig, Config, main as rl_main

    resolved_space = None
    if not args.no_trackio:
        resolved_space = configure_tinker_trackio(
            space_id=args.trackio_space_id,
            sync_hf=args.sync_hf,
            group="stage2_rl",
            save_every=args.save_every,
        )

    base_lr = hyperparam_utils.get_lr(args.model)
    rl_lr = args.lr_mult * base_lr

    # Pad num_batches so `remove_constant_reward_groups=True` never exhausts batches before `max_steps`
    ds_builder = PhasenraumDatasetBuilder(
        data_root=str(args.data_root),
        model_name=args.model,
        pinned_effort=args.effort,
        groups_per_batch=args.groups_per_batch,
        group_size=args.group_size,
        num_batches=max(args.steps * 2, args.steps + 20),
        use_modal=args.use_modal,
        use_judge=args.use_judge,
        centroids_json=str(args.centroids_json) if args.centroids_json else None,
        ref_pool_json=str(args.ref_pool_json) if args.ref_pool_json else None,
        eval_ref_pool_json=str(args.eval_ref_pool_json) if args.eval_ref_pool_json else None,
    )

    cfg = Config(
        learning_rate=rl_lr,
        dataset_builder=ds_builder,
        model_name=args.model,
        recipe_name="phasenraum_techno_synaesthesia_rl",
        max_tokens=args.max_tokens,
        log_path=args.log_path,
        eval_every=args.eval_every,
        save_every=args.save_every,
        max_steps=args.steps,
        load_checkpoint_path=args.sft_checkpoint,
        wandb_project=None if args.no_trackio else args.trackio_project,
        wandb_name=None if args.no_trackio else args.trackio_name,
        lora_rank=args.lora_rank,
        temperature=1.0,
        remove_constant_reward_groups=True,
        rollout_error_tolerance=None,  # Resolves to Inkling default: MinViableGroup
        async_config=AsyncConfig(
            groups_per_batch=args.groups_per_batch,
            sampling_steps_ahead=args.sampling_steps_ahead,
            loss_fn="stable_reinforce",
            inflight_weight_updates=True,
        ),
    )

    print(
        f"Launching Tinker RL | model={args.model} | rl_lr={rl_lr:.2e} ({args.lr_mult}x base) | "
        f"steps={args.steps} | G={args.group_size} | batch_groups={args.groups_per_batch} | "
        f"modal={args.use_modal} | judge={args.use_judge} | "
        f"trackio={args.trackio_project}/{args.trackio_name} (space={resolved_space or 'local'})"
    )
    asyncio.run(rl_main(cfg))


if __name__ == "__main__":
    main()
