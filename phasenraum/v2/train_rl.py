"""Multi-Turn Full-Song Macro-Fluid RL Training for PHASENRAUM v2 on Tinker (Inkling-2-Mini + Trackio)."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any

import chz
from tinker_cookbook.rl.types import RLDatasetBuilder

from phasenraum.tracking import DEFAULT_TRACKIO_PROJECT, configure_tinker_trackio, load_project_env
from phasenraum.v2.env import V2SongRLDataset
from phasenraum.v2.story_judge import V2StoryJudge


@chz.chz
class V2DatasetBuilder(RLDatasetBuilder):
    manifest_path: str
    model_name: str
    pinned_effort: float
    groups_per_batch: int
    group_size: int
    num_batches: int
    use_modal: bool
    use_judge: bool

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

        judge = V2StoryJudge() if self.use_judge else None

        env_kwargs: dict[str, Any] = {
            "max_turns": 2,
            "modal_sandbox_cls": modal_sandbox_cls,
            "modal_scorer_cls": modal_scorer_cls,
            "story_judge": judge,
            "use_judge": self.use_judge,
        }

        train_ds = V2SongRLDataset(
            manifest_path=Path(self.manifest_path),
            renderer=renderer,
            split="train",
            groups_per_batch=self.groups_per_batch,
            group_size=self.group_size,
            num_batches=self.num_batches,
            pinned_effort=self.pinned_effort,
            seed=42,
            env_kwargs=env_kwargs,
        )
        eval_ds = V2SongRLDataset(
            manifest_path=Path(self.manifest_path),
            renderer=renderer,
            split="eval",
            groups_per_batch=4,
            group_size=2,
            num_batches=1,
            pinned_effort=self.pinned_effort,
            seed=999,
            env_kwargs=env_kwargs,
        )
        return train_ds, eval_ds


def main() -> None:
    load_project_env()

    parser = argparse.ArgumentParser(description="PHASENRAUM v2 Full-Song Macro-Fluid RL on Tinker")
    parser.add_argument("--manifest", default="data/v2_dataset/manifest.json")
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--checkpoint", default=None, help="Optional Tinker checkpoint URI to resume from")
    parser.add_argument("--effort", type=float, default=0.7)
    parser.add_argument("--lr-mult", type=float, default=0.12)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--groups-per-batch", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--sampling-steps-ahead", type=int, default=1)
    parser.add_argument("--steps", type=int, default=45)
    parser.add_argument("--eval-every", type=int, default=15)
    parser.add_argument("--save-every", type=int, default=15)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--log-path", default="artifacts/v2_macro_fluid_rl")
    parser.add_argument("--trackio-project", default=DEFAULT_TRACKIO_PROJECT)
    parser.add_argument("--trackio-name", default="phasenraum-v2-macro-fluid-rl")
    parser.add_argument("--no-trackio", action="store_true")
    parser.add_argument("--use-modal", action="store_true")
    parser.add_argument("--use-judge", action="store_true")
    args = parser.parse_args()

    from tinker_cookbook import hyperparam_utils
    from tinker_cookbook.rl.train import AsyncConfig, Config, main as rl_main

    resolved_space = None
    if not args.no_trackio:
        resolved_space = configure_tinker_trackio(
            space_id=None,
            sync_hf=False,
            group="v2_macro_fluid_rl",
            save_every=args.save_every,
        )

    base_lr = hyperparam_utils.get_lr(args.model)
    rl_lr = args.lr_mult * base_lr

    ds_builder = V2DatasetBuilder(
        manifest_path=str(args.manifest),
        model_name=args.model,
        pinned_effort=args.effort,
        groups_per_batch=args.groups_per_batch,
        group_size=args.group_size,
        num_batches=max(args.steps * 2, args.steps + 20),
        use_modal=args.use_modal,
        use_judge=args.use_judge,
    )

    cfg = Config(
        learning_rate=rl_lr,
        dataset_builder=ds_builder,
        model_name=args.model,
        recipe_name="phasenraum_v2_macro_fluid_rl",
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
        f"Launching PHASENRAUM v2 RL | model={args.model} | rl_lr={rl_lr:.2e} ({args.lr_mult}x base) | "
        f"steps={args.steps} | G={args.group_size} | batch_groups={args.groups_per_batch} | "
        f"modal={args.use_modal} | judge={args.use_judge} | "
        f"trackio={args.trackio_project}/{args.trackio_name} (space={resolved_space or 'local'})",
        flush=True,
    )
    asyncio.run(rl_main(cfg))


if __name__ == "__main__":
    main()
