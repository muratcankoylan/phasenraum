"""Unit tests for free techno audio ingestion (Internet Archive CC / Audius) and player presets."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from phasenraum.fixtures.gold_artifacts import get_gold_artifacts
from phasenraum.runtime.ingest_free_techno import (
    _slugify,
    ingest_archive_item,
    update_audio_manifest,
)
from phasenraum.schema import AudioConditioningSpec


def test_slugify_sanitizes_titles():
    assert _slugify("Basic Channel - Phylyps Trak (1993)!") == "basic_channel_phylyps_trak_1993"
    assert _slugify("///", max_len=16) == "track"


def test_ingest_archive_rejects_non_cc_license(tmp_path: Path):
    fake_meta = {
        "metadata": {"licenseurl": "https://example.com/all-rights-reserved"},
        "files": [{"name": "track.mp3", "size": 2_000_000}],
    }
    with patch("phasenraum.runtime.ingest_free_techno._http_get_json", return_value=fake_meta):
        with pytest.raises(ValueError, match="Creative Commons"):
            ingest_archive_item("bad_item", out_dir=tmp_path)


def test_update_audio_manifest_deduplicates_by_clip_id(tmp_path: Path):
    manifest = tmp_path / "audio_manifest.json"
    s1 = AudioConditioningSpec(
        clip_id="ia_dub_01",
        wav_path="data/a.wav",
        spectrogram_png_path="data/a.png",
        bpm=128.0,
        subgenre="berlin_dub",
        license="https://creativecommons.org/licenses/by/4.0/",
    )
    s2 = AudioConditioningSpec(
        clip_id="ia_min_02",
        wav_path="data/b.wav",
        spectrogram_png_path="data/b.png",
        bpm=134.0,
        subgenre="minimal_techno",
        license="https://creativecommons.org/licenses/by-sa/4.0/",
    )
    merged1 = update_audio_manifest(manifest, [s1, s2])
    assert len(merged1) == 2

    # Updating existing clip_id replaces rather than duplicates
    s1_updated = s1.model_copy(update={"bpm": 130.0})
    merged2 = update_audio_manifest(manifest, [s1_updated])
    assert len(merged2) == 2
    saved = {item["clip_id"]: item for item in json.loads(manifest.read_text(encoding="utf-8"))}
    assert saved["ia_dub_01"]["bpm"] == 130.0


def test_player_presets_contains_all_8_dark_gold_styles():
    presets_path = Path("player/presets.js")
    assert presets_path.exists()
    text = presets_path.read_text(encoding="utf-8")
    for style_id in get_gold_artifacts():
        assert f'"{style_id}"' in text
