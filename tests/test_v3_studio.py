"""CPU HTTP tests for the PHASENRAUM v3 studio server and release packager."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from phasenraum.v2.schema import AudioChapter
from phasenraum.v3.schema import V3SandboxResult, V3SongProfile
from scripts.export_hf_release import build_model_card
import scripts.serve_v3_studio as serve_v3_studio
from scripts.serve_v3_studio import V3StudioEngine, _extract_clap_with_timeout, make_v3_handler


def test_v3_studio_http_endpoints_cpu(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(serve_v3_studio, "STUDIO_JOBS_ROOT", tmp_path / "jobs")
    engine = V3StudioEngine(sampler_uri="tinker://unit-test/sampler_weights/000001")
    monkeypatch.setattr(
        engine,
        "_eval_v3_sandbox",
        lambda prog, profile, out_dir: V3SandboxResult(ok=True, error=None),
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_v3_handler(engine))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        health = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=5).read())
        assert health["ok"] is True and health["styles_count"] == 6

        styles = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/v3/styles", timeout=5).read())
        assert len(styles["styles"]) == 6
        assert sum(1 for s in styles["styles"] if s["is_zero_shot"]) == 2

        stdlib = urllib.request.urlopen(f"http://127.0.0.1:{port}/api/v3/stdlib.glsl", timeout=5).read().decode()
        assert "laplacianA" in stdlib and "acesToneMap" in stdlib

        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read().decode()
        assert "PHASENRAUM V3" in html.upper() and "RGBA16F" in html
        assert "ditherBg" in html and "researchWorkbench" in html and "uPrevImage" in html
        assert "liveStyleSelect" in html and "redirectStyleBtn" in html and "30HZ SIM" in html

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/v3/upload-and-direct",
            data=b"",
            headers={"Content-Length": "0"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req, timeout=5)
            raise AssertionError("Expected HTTP 400 on zero-length upload")
        except urllib.error.HTTPError as err:
            assert err.code == 400

        # Redirect unknown job -> 404
        req404 = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/v3/jobs/v3_missing/redirect",
            data=json.dumps({"style_id": "brutalist_raymarch_arch"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req404, timeout=5)
            raise AssertionError("Expected HTTP 404 on unknown job redirect")
        except urllib.error.HTTPError as err:
            assert err.code == 404

        # Seed a cached analyzed job and test invalid style (400) + valid instant style redirect (200 SSE)
        src_dir = tmp_path / "src_job"
        src_dir.mkdir(parents=True, exist_ok=True)
        audio_p = src_dir / "track.mp3"
        audio_p.write_bytes(b"ID3dummy-audio-bytes")
        prof = V3SongProfile(
            song_id="v3_seed123",
            title="Seed Track",
            artist="Unit Test",
            genre="techno",
            audio_path=str(audio_p),
            duration_sec=60.0,
            bpm=128.0,
            fps=10.0,
            times=[0.0, 30.0, 60.0],
            sub=[0.2, 0.7, 0.3],
            low_mid=[0.2, 0.6, 0.3],
            high_mid=[0.2, 0.5, 0.3],
            high=[0.1, 0.4, 0.2],
            energy=[0.2, 0.8, 0.3],
            kick_env=[0.1, 0.9, 0.2],
            onset=[0.1, 0.7, 0.2],
            harmonic=[0.5, 0.4, 0.6],
            percussive=[0.5, 0.6, 0.4],
            centroid=[0.3, 0.6, 0.4],
            section_energy=[0.2, 0.8, 0.3],
            chapters=[
                AudioChapter(index=0, role="intro", t_start=0.0, t_end=20.0, energy_mean=0.2, energy_peak=0.3, sub_mean=0.2, kick_punch=0.1, harmonic_ratio=0.6, brightness=0.3, onset_density=0.2, energy_rank=0.1),
                AudioChapter(index=1, role="drop", t_start=20.0, t_end=45.0, energy_mean=0.8, energy_peak=0.95, sub_mean=0.8, kick_punch=0.9, harmonic_ratio=0.4, brightness=0.7, onset_density=0.8, energy_rank=1.0),
                AudioChapter(index=2, role="outro", t_start=45.0, t_end=60.0, energy_mean=0.3, energy_peak=0.4, sub_mean=0.3, kick_punch=0.2, harmonic_ratio=0.6, brightness=0.3, onset_density=0.2, energy_rank=0.3),
            ],
        )
        engine.register_job(
            "v3_seed123",
            {
                "job_id": "v3_seed123",
                "job_dir": str(src_dir),
                "audio_path": str(audio_p),
                "title": prof.title,
                "genre": prof.genre,
                "style_id": "macro_fluid_mineral",
                "profile": prof.model_dump(),
                "program": None,
            },
        )

        req_bad = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/v3/jobs/v3_seed123/redirect",
            data=json.dumps({"style_id": "not_a_real_style"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req_bad, timeout=5)
            raise AssertionError("Expected HTTP 400 on unknown style_id")
        except urllib.error.HTTPError as err:
            assert err.code == 400

        req_ok = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/v3/jobs/v3_seed123/redirect",
            data=json.dumps({"style_id": "lidar_topography_grid", "mode": "gold"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        sse_raw = urllib.request.urlopen(req_ok, timeout=10).read().decode("utf-8")
        assert "event: analysis" in sse_raw
        assert "event: done" in sse_raw
        assert '"style_id": "lidar_topography_grid"' in sse_raw
    finally:
        srv.shutdown()
        srv.server_close()


def test_v3_clap_timeout_guard_cpu() -> None:
    t0 = time.perf_counter()
    assert _extract_clap_with_timeout({"intro": "abc"}, ["acid_303"], 3, 0.0) is None
    assert (time.perf_counter() - t0) < 0.2
    assert _extract_clap_with_timeout({}, ["acid_303"], 3, 2.0) is None


def test_v3_hf_model_card_concise_markdown_cpu() -> None:
    card = build_model_card(
        summary_json={"evals": {}, "h2h": {}},
        tinker_uri="tinker://unit-test/sampler_weights/final",
        base_model="thinkingmachines/Inkling-2-Mini",
        v2_tinker_uri="tinker://unit-test-v2/sampler_weights/000020",
    )
    assert "PHASENRAUM (v2 & v3)" in card
    assert "tinker://unit-test/sampler_weights/final" in card
    assert "tinker://unit-test-v2/sampler_weights/000020" in card
    assert "serve_player.py" in card and "serve_v3_studio.py" in card
    assert len(card) < 12000
