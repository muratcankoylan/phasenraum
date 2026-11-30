"""Unit tests for free techno audio ingestion (Internet Archive CC / Audius), security hardening, and player presets."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from phasenraum.fixtures.gold_artifacts import get_gold_artifacts
from phasenraum.runtime.ingest_free_techno import (
    _assert_public_https_url,
    _escape_lucene_query,
    _slugify,
    _validate_archive_filename,
    _validate_item_id,
    ingest_archive_item,
    ingest_audius_track,
    update_audio_manifest,
)
from phasenraum.runtime.ingest_soundcloud import (
    ingest_soundcloud_url,
    is_permissive_cc_license,
    validate_clip_id,
)
from phasenraum.schema import AudioConditioningSpec


def test_slugify_sanitizes_titles():
    assert _slugify("Basic Channel - Phylyps Trak (1993)!") == "basic_channel_phylyps_trak_1993"
    assert _slugify("///", max_len=16) == "track"


def test_permissive_cc_license_rejects_nc_nd_and_spoofed_urls():
    assert is_permissive_cc_license("cc-by")
    assert is_permissive_cc_license("CC-BY-SA")
    assert is_permissive_cc_license("CC0")
    assert is_permissive_cc_license("https://creativecommons.org/licenses/by/4.0/")
    assert is_permissive_cc_license("https://creativecommons.org/licenses/by-sa/3.0/")
    assert is_permissive_cc_license("https://creativecommons.org/publicdomain/zero/1.0/")

    # Must reject NonCommercial, NoDerivatives, negated text, and spoofed query-string URLs
    assert not is_permissive_cc_license("cc-by-nc")
    assert not is_permissive_cc_license("cc-by-nd")
    assert not is_permissive_cc_license("cc-by-nc-sa")
    assert not is_permissive_cc_license("not creative commons")
    assert not is_permissive_cc_license("https://creativecommons.org/licenses/by-nc/4.0/")
    assert not is_permissive_cc_license("https://evil.example/?x=creativecommons.org/licenses/by/4.0/")


def test_ingest_archive_rejects_non_cc_and_nc_licenses(tmp_path: Path):
    for bad_lic in (
        "https://example.com/all-rights-reserved",
        "https://creativecommons.org/licenses/by-nc/4.0/",
        ["https://creativecommons.org/licenses/by-nc-nd/4.0/"],
    ):
        fake_meta = {
            "metadata": {"licenseurl": bad_lic},
            "files": [{"name": "track.mp3", "size": 2_000_000}],
        }
        with patch("phasenraum.runtime.ingest_free_techno._http_get_json", return_value=fake_meta):
            with pytest.raises(ValueError, match="Creative Commons"):
                ingest_archive_item("bad_item", out_dir=tmp_path)


def test_path_traversal_and_id_validation(tmp_path: Path):
    for bad in ("../etc/passwd", "/abs/path", "foo/bar", "bad..id", "a b", ""):
        with pytest.raises(ValueError):
            _validate_item_id(bad, "id")
        with pytest.raises(ValueError):
            validate_clip_id(bad)

    with pytest.raises(ValueError):
        ingest_audius_track("../../escape", out_dir=tmp_path)

    for bad_fname in ("../secret.mp3", "/etc/passwd", "sub/../../x.mp3", "bad\\file.mp3", ""):
        with pytest.raises(ValueError):
            _validate_archive_filename(bad_fname)
    assert _validate_archive_filename("disc1/01_track.mp3") == ["disc1", "01_track.mp3"]


def test_ssrf_and_soundcloud_flag_injection_blocked(tmp_path: Path):
    for bad_url in (
        "file:///etc/passwd",
        "http://archive.org/metadata/foo",
        "https://127.0.0.1/internal",
        "https://169.254.169.254/latest/meta-data/",
    ):
        with pytest.raises(ValueError):
            _assert_public_https_url(bad_url)

    for bad_sc in (
        "--exec=touch /tmp/pwn",
        "http://soundcloud.com/artist/track",
        "https://evil.example/artist/track",
        "https://127.0.0.1/track",
    ):
        with pytest.raises(ValueError):
            ingest_soundcloud_url(bad_sc, out_dir=tmp_path, clip_id="valid_clip")


def test_lucene_query_escaping():
    escaped = _escape_lucene_query("dub) OR (*:*)")
    assert "OR" not in escaped.split()
    assert "\\)" in escaped
    assert "\\*" in escaped


def test_scorer_validate_unit_vec_guards_nans_and_dims():
    pytest.importorskip("modal")
    from phasenraum.modal_apps.scorer_app import _validate_unit_vec

    v = _validate_unit_vec([3.0, 4.0], 2, "test")
    assert np.isclose(np.linalg.norm(v), 1.0)
    with pytest.raises(ValueError):
        _validate_unit_vec([1.0, 2.0, 3.0], 2, "wrong_dim")
    with pytest.raises(ValueError):
        _validate_unit_vec([float("nan"), 1.0], 2, "nan_vec")
    with pytest.raises(ValueError):
        _validate_unit_vec([0.0, 0.0], 2, "zero_vec")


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

    s1_updated = s1.model_copy(update={"bpm": 130.0})
    merged2 = update_audio_manifest(manifest, [s1_updated])
    assert len(merged2) == 2
    saved = {item["clip_id"]: item for item in json.loads(manifest.read_text(encoding="utf-8"))}
    assert saved["ia_dub_01"]["bpm"] == 130.0


def test_player_presets_and_html_hardening():
    from phasenraum.schema import SynaesthesiaArtifact
    from phasenraum.scorers.ast_gate import check_ast_gate

    presets_path = Path("player/presets.js")
    assert presets_path.exists()
    text = presets_path.read_text(encoding="utf-8")
    for style_id in get_gold_artifacts():
        assert f'"{style_id}"' in text

    showcase_files = sorted(Path("reports/showcase").glob("*.json"))
    assert len(showcase_files) >= 2
    for fp in showcase_files:
        art = SynaesthesiaArtifact.model_validate_json(fp.read_text(encoding="utf-8"))
        gate = check_ast_gate(art)
        assert gate.passed, f"Showcase artifact {fp.name} failed AST gate: {gate.reasons}"
        assert f'"{fp.stem}"' in text

    html = Path("player/index.html").read_text(encoding="utf-8")
    assert "trackList.innerHTML" not in html
    assert "row.innerHTML" not in html
    assert "isPermissiveCcUrl" in html
    assert "DSP_BANNED_RE" in html
    assert "URL.revokeObjectURL(activeObjectUrl)" in html
