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


def test_player_presets_and_html_hardening(tmp_path: Path):
    import importlib.util
    import re

    from phasenraum.runtime.gpu_renderer import run_audio_worker
    from phasenraum.schema import SynaesthesiaArtifact
    from phasenraum.scorers.ast_gate import check_ast_gate

    repo_root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "build_player_presets", repo_root / "scripts" / "build_player_presets.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    presets_path = repo_root / "player" / "presets.js"
    assert presets_path.exists()
    actual_text = presets_path.read_text(encoding="utf-8")
    expected_text, gold_count, rl_count = mod.build_presets_source(repo_root)
    assert gold_count == len(get_gold_artifacts())
    assert rl_count >= 2
    assert actual_text == expected_text, "player/presets.js drifted from scripts/build_player_presets.py"

    html = (repo_root / "player" / "index.html").read_text(encoding="utf-8")
    assert "trackList.innerHTML" not in html
    assert "row.innerHTML" not in html
    assert "isPermissiveCcUrl" in html
    assert "DSP_BANNED_RE" in html
    assert "URL.revokeObjectURL(activeObjectUrl)" in html

    m_re = re.search(r"const DSP_BANNED_RE\s*=\s*/([^/]+)/;", html)
    assert m_re is not None
    html_dsp_banned = re.compile(m_re.group(1))

    showcase_files = sorted((repo_root / "reports" / "showcase").glob("*.json"))
    assert len(showcase_files) == rl_count
    for fp in showcase_files:
        art = SynaesthesiaArtifact.model_validate_json(fp.read_text(encoding="utf-8"))
        gate = check_ast_gate(art)
        assert gate.passed, f"Showcase artifact {fp.name} failed AST gate: {gate.reasons}"
        if art.audio_dsp:
            assert html_dsp_banned.search(art.audio_dsp) is None
            dsp_res = run_audio_worker(
                {
                    "command": "synth",
                    "audio_dsp": art.audio_dsp,
                    "params": {p.name: p.default for p in art.params},
                    "duration_sec": 1.0,
                },
                timeout_sec=10.0,
            )
            assert dsp_res["ok"], f"Showcase DSP {fp.name} failed runtime: {dsp_res.get('error')}"

    # Verify load_rl_showcase_presets rejects AST failures, DSP_BANNED_RE violations, and key collisions.
    bad_root = tmp_path / "bad_repo"
    (bad_root / "reports" / "showcase").mkdir(parents=True)
    good_art = SynaesthesiaArtifact.model_validate_json(showcase_files[0].read_text(encoding="utf-8"))
    bad_art = good_art.model_copy(update={"audio_dsp": "function init(sr, P, H){return {};} function sample(){eval('1'); return [0,0,0,0,0,0];}"})
    (bad_root / "reports" / "showcase" / "bad_eval.json").write_text(
        bad_art.model_dump_json(), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="failed AST gate"):
        mod.load_rl_showcase_presets(bad_root)

    # Collision check with reserved gold keys
    coll_root = tmp_path / "coll_repo"
    (coll_root / "reports" / "showcase").mkdir(parents=True)
    first_gold = next(iter(get_gold_artifacts().keys()))
    (coll_root / "reports" / "showcase" / f"{first_gold}.json").write_text(
        good_art.model_dump_json(), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="collision"):
        mod.load_rl_showcase_presets(coll_root, reserved_keys={first_gold})

    # Browser DSP_BANNED_RE comment-only violation (passes AST comment-stripper but fails player/index.html)
    comment_root = tmp_path / "comment_repo"
    (comment_root / "reports" / "showcase").mkdir(parents=True)
    assert good_art.audio_dsp is not None
    comment_art = good_art.model_copy(update={"audio_dsp": "// uses process\n" + good_art.audio_dsp})
    (comment_root / "reports" / "showcase" / "comment_ban.json").write_text(
        comment_art.model_dump_json(), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="DSP_BANNED_RE"):
        mod.load_rl_showcase_presets(comment_root)
