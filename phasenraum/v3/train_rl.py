"""Multi-Turn Multi-Style 2-Pass RL Training for PHASENRAUM v3 on Tinker (Inkling-2-Mini + Trackio).

Strict hygiene guarantees:
  - Trains ONLY on `split == "train"` songs x `V3_TRAIN_STYLE_IDS` (4 styles).
  - Loads ONLY `data/v3_dataset/anchors_train.json` (100% CC0/PDM photography + anti-taste negatives;
    ZERO holdout styles, ZERO gold_baselines shader renders, ZERO copyrighted video frames).
  - Evaluates periodically on `split == "holdout"` (disjoint artists) across BOTH seen styles AND the
    2 strict zero-shot holdout styles (`lidar_topography_grid`, `analog_oscilloscope_crt`).
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import chz
from tinker_cookbook.rl.types import RLDatasetBuilder

from phasenraum.tracking import DEFAULT_TRACKIO_PROJECT, configure_tinker_trackio, load_project_env
from phasenraum.v3.env import V3RLDataset, V3RuntimeBackend, load_v3_tasks
from phasenraum.v3.styles import V3_ALL_STYLE_IDS, V3_TRAIN_STYLE_IDS


@chz.chz
class V3DatasetBuilder(RLDatasetBuilder):
    corpus_manifest_path: str
    anchors_train_path: str
    anchors_eval_path: str
    gold_opponents_index_path: str
    model_name: str
    pinned_effort: float
    groups_per_batch: int
    group_size: int
    num_batches: int
    use_modal: bool
    use_judge: bool
    reward_stage: str = "stage1"
    seed: int = 42

    async def __call__(self):
        from tinker_cookbook import model_info
        from tinker_cookbook.renderers import get_renderer
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        renderer = get_renderer(
            model_info.get_recommended_renderer_name(self.model_name),
            get_tokenizer(self.model_name),
        )

        # Strictly isolated train backend (4 train styles ONLY in anchors_train.json!)
        train_backend = V3RuntimeBackend(
            Path(self.anchors_train_path),
            use_modal=self.use_modal,
            use_judge=self.use_judge,
        )
        # Eval backend (all 6 styles including 2 zero-shot holdout styles)
        eval_backend = V3RuntimeBackend(
            Path(self.anchors_eval_path),
            use_modal=self.use_modal,
            use_judge=self.use_judge,
        )

        opp_path = Path(self.gold_opponents_index_path)
        train_tasks = load_v3_tasks(
            Path(self.corpus_manifest_path),
            opp_path,
            split="train",
            style_ids=V3_TRAIN_STYLE_IDS,
        )
        eval_tasks = load_v3_tasks(
            Path(self.corpus_manifest_path),
            opp_path,
            split="holdout",
            style_ids=V3_ALL_STYLE_IDS,
        )

        train_ds = V3RLDataset(
            train_tasks,
            renderer=renderer,
            backend=train_backend,
            groups_per_batch=self.groups_per_batch,
            group_size=self.group_size,
            num_batches=self.num_batches,
            pinned_effort=self.pinned_effort,
            reward_stage=self.reward_stage,
            seed=self.seed,
        )
        # Compact mid-training holdout check: 12 groups (2 per style across all 6 styles) x 1 sample
        eval_ds = V3RLDataset(
            eval_tasks,
            renderer=renderer,
            backend=eval_backend,
            groups_per_batch=12,
            group_size=1,
            num_batches=1,
            pinned_effort=self.pinned_effort,
            reward_stage="stage1",
            seed=999,
        )
        return train_ds, eval_ds


def main() -> None:
    load_project_env()

    ap = argparse.ArgumentParser(description="PHASENRAUM v3 Multi-Style 2-Pass RL on Tinker")
    ap.add_argument("--corpus", default="data/v3_dataset/corpus_manifest.json")
    ap.add_argument("--anchors-train", default="data/v3_dataset/anchors_train.json")
    ap.add_argument("--anchors-eval", default="data/v3_dataset/anchors_eval.json")
    ap.add_argument("--gold-opponents", default="data/v3_dataset/gold_opponents/index.json")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--checkpoint", default=None, help="Optional Tinker checkpoint URI to resume from")
    ap.add_argument("--effort", type=float, default=0.5)
    ap.add_argument("--lr-mult", type=float, default=0.12)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--groups-per-batch", type=int, default=6)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--sampling-steps-ahead", type=int, default=1)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=10240)
    ap.add_argument("--reward-stage", choices=["stage1", "stage2"], default="stage1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-path", default="artifacts/v3_universal_rl_r1")
    ap.add_argument("--trackio-project", default=DEFAULT_TRACKIO_PROJECT)
    ap.add_argument("--trackio-name", default="phasenraum-v3-universal-rl-r1")
    ap.add_argument("--no-trackio", action="store_true")
    ap.add_argument("--local", action="store_true", help="Run sandbox & scorer locally instead of Modal")
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()

    from tinker_cookbook import hyperparam_utils
    from tinker_cookbook.rl.train import AsyncConfig, Config, main as rl_main

    resolved_space = None
    if not args.no_trackio:
        resolved_space = configure_tinker_trackio(
            space_id=None,
            sync_hf=False,
            group="v3_universal_rl",
            save_every=args.save_every,
        )

    base_lr = hyperparam_utils.get_lr(args.model)
    rl_lr = args.lr_mult * base_lr

    ds_builder = V3DatasetBuilder(
        corpus_manifest_path=str(args.corpus),
        anchors_train_path=str(args.anchors_train),
        anchors_eval_path=str(args.anchors_eval),
        gold_opponents_index_path=str(args.gold_opponents),
        model_name=args.model,
        pinned_effort=args.effort,
        groups_per_batch=args.groups_per_batch,
        group_size=args.group_size,
        num_batches=max(args.steps * 2, args.steps + 20),
        use_modal=not args.local,
        use_judge=not args.no_judge,
        reward_stage=args.reward_stage,
        seed=args.seed,
    )

    cfg = Config(
        learning_rate=rl_lr,
        dataset_builder=ds_builder,
        model_name=args.model,
        recipe_name="phasenraum_v3_universal_av_rl",
        max_tokens=args.max_tokens,
        log_path=args.log_path,
        eval_every=args.eval_every,
        save_every=args.save_every,
        max_steps=args.steps,
        load_checkpoint_path=args.checkpoint,
        wandb_project=None if args.no_trackio else args.trackio_project,
        wandb_name=None if args.no_trackio else args.trackio_name,
        lora_rank=args.lora_rank,
        temperature=1.0,
        remove_constant_reward_groups=True,
        rollout_error_tolerance=None,
        async_config=AsyncConfig(
            groups_per_batch=args.groups_per_batch,
            sampling_steps_ahead=args.sampling_steps_ahead,
            loss_fn="stable_reinforce",
            inflight_weight_updates=True,
        ),
    )

    print(
        f"Launching PHASENRAUM v3 RL | model={args.model} | rl_lr={rl_lr:.2e} ({args.lr_mult}x base) | "
        f"steps={args.steps} | G={args.group_size} | batch_groups={args.groups_per_batch} | "
        f"modal={not args.local} | judge={not args.no_judge} | "
        f"trackio={args.trackio_project}/{args.trackio_name} (space={resolved_space or 'local'})",
        flush=True,
    )
    asyncio.run(rl_main(cfg))


if __name__ == "__main__":
    main()
