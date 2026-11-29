"""Anti-overfitting 3-phase curriculum RLDataset for Phasenraum (strict holdout isolation)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from phasenraum.env.group_builder import SynaesthesiaGroupBuilder
from phasenraum.schema import AudioConditioningSpec, TaskSpec, TechnoSubgenre
from phasenraum.scorers.reward import RollingArchiveDiversityPenalizer
from phasenraum.styles import HOLDOUT_STYLE_IDS, STYLE_FAMILIES, TRAIN_STYLE_IDS

try:
    from tinker_cookbook.rl.types import RLDataset, RLDatasetBuilder
except ImportError:
    RLDataset = object  # type: ignore[misc,assignment]
    RLDatasetBuilder = object  # type: ignore[misc,assignment]

INTENT_TEMPLATES = [
    "dark brutalist architectural shadows pulsing with subterranean sub-bass pressure",
    "stark monochrome optical interference locked tightly to 16th-note minimal subdivisions",
    "nocturnal Berlin warehouse atmosphere with restrained slit lighting and tape grain",
    "hypnotic hardware oscilloscope geometry driven by Euclidean polyrhythms and 303 sweeps",
    "obsidian mineral surface fractures breathing across 4-bar industrial techno phrases",
]


def load_style_images_manifest(data_root: Path) -> dict[str, list[str]]:
    manifest_path = data_root / "style_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run Phase 2 dataset preparation or build from gold renders first."
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def load_audio_manifest(data_root: Path) -> list[AudioConditioningSpec]:
    manifest_path = data_root / "audio_manifest.json"
    if not manifest_path.exists():
        return []
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [AudioConditioningSpec.model_validate(item) for item in raw]


def split_audio_clips(
    all_clips: list[AudioConditioningSpec], split: str
) -> list[AudioConditioningSpec]:
    """Reserve a disjoint subset of audio clips for eval when >= 4 clips exist."""
    if len(all_clips) < 4:
        return list(all_clips)
    ordered = sorted(all_clips, key=lambda c: c.clip_id)
    n_eval = max(2, len(ordered) // 4)
    if split == "eval":
        return ordered[-n_eval:]
    return ordered[:-n_eval]


class PhasenraumRLDataset(RLDataset):
    """Samples factorized (style x subgenre x mode) TaskSpecs with strict train/holdout split."""

    def __init__(
        self,
        data_root: Path,
        renderer: Any,
        split: str = "train",
        groups_per_batch: int = 16,
        group_size: int = 8,
        num_batches: int = 250,
        pinned_effort: float = 0.7,
        seed: int = 42,
        env_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.data_root = data_root
        self.renderer = renderer
        self.split = split
        self.groups_per_batch = groups_per_batch
        self.group_size = group_size
        self.num_batches = num_batches
        self.pinned_effort = pinned_effort
        self.rng = random.Random(seed)

        # Enforce zero holdout centroid leakage into training negatives
        sanitized_kwargs = dict(env_kwargs or {})
        if split == "train" and isinstance(sanitized_kwargs.get("style_centroids"), dict):
            sanitized_kwargs["style_centroids"] = {
                k: v for k, v in sanitized_kwargs["style_centroids"].items() if k in TRAIN_STYLE_IDS
            }
        self.env_kwargs = sanitized_kwargs

        # Disable mutable diversity archive on eval split so checkpoint evals stay stationary
        self.diversity_penalizer = RollingArchiveDiversityPenalizer() if split == "train" else None

        self.style_images = load_style_images_manifest(data_root)
        self.audio_clips = split_audio_clips(load_audio_manifest(data_root), split)
        self.allowed_styles = TRAIN_STYLE_IDS if split == "train" else HOLDOUT_STYLE_IDS

        if split == "train":
            overlap = set(self.allowed_styles) & set(HOLDOUT_STYLE_IDS)
            assert not overlap, f"Holdout leakage detected: {overlap}"

    def __len__(self) -> int:
        return self.num_batches

    def _sample_task(self, step_idx: int, slot_idx: int) -> TaskSpec:
        # 3-phase curriculum matching PRD Section 4.3
        r = self.rng.random()
        has_audio = len(self.audio_clips) >= 2
        if self.split == "eval":
            mode = "coupled_av" if (slot_idx % 2 == 0 or not has_audio) else "audio_to_visual"
        elif step_idx < 60:
            mode = "audio_to_visual" if (has_audio and r < 0.60) else "coupled_av"
        else:
            if has_audio and r < 0.35:
                mode = "audio_to_visual"
            elif r < 0.80:
                mode = "coupled_av"
            else:
                mode = "dual_style_blend"

        if mode == "dual_style_blend" and len(self.allowed_styles) >= 2:
            sids = self.rng.sample(self.allowed_styles, 2)
        else:
            sids = [self.rng.choice(self.allowed_styles)]

        img_paths = [self.rng.choice(self.style_images[sid]) for sid in sids]
        spec0 = STYLE_FAMILIES[sids[0]]
        subgenre: TechnoSubgenre = self.rng.choice(spec0.sonic_affinity)
        bpm_target = round(self.rng.uniform(126.0, 142.0), 1)

        audio_spec = None
        alt_wav = None
        if mode == "audio_to_visual" and has_audio:
            chosen = self.rng.choice(self.audio_clips)
            others = [c for c in self.audio_clips if c.clip_id != chosen.clip_id]
            audio_spec = chosen
            alt_wav = self.rng.choice(others).wav_path if others else None
            bpm_target = chosen.bpm

        return TaskSpec(
            task_id=f"{self.split}_s{step_idx:04d}_g{slot_idx:02d}",
            mode=mode,
            style_ids=sids,
            style_image_paths=img_paths,
            subgenre=subgenre,
            intent=self.rng.choice(INTENT_TEMPLATES),
            bpm_target=bpm_target,
            audio_spec=audio_spec,
            alt_audio_wav_path=alt_wav,
        )

    def get_batch(self, index: int) -> list[SynaesthesiaGroupBuilder]:
        builders: list[SynaesthesiaGroupBuilder] = []
        for slot in range(self.groups_per_batch):
            task = self._sample_task(index, slot)
            builders.append(
                SynaesthesiaGroupBuilder(
                    task=task,
                    renderer=self.renderer,
                    group_size=self.group_size,
                    pinned_effort=self.pinned_effort,
                    diversity_penalizer=self.diversity_penalizer,
                    env_kwargs=self.env_kwargs,
                )
            )
        return builders
