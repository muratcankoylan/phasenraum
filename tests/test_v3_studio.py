"""CPU HTTP tests for the PHASENRAUM v3 studio server and release packager."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from scripts.export_hf_release import build_model_card
from scripts.serve_v3_studio import V3StudioEngine, make_v3_handler


def test_v3_studio_http_endpoints_cpu() -> None:
    engine = V3StudioEngine(sampler_uri="tinker://unit-test/sampler_weights/000001")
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
    finally:
        srv.shutdown()
        srv.server_close()


def test_v3_hf_model_card_concise_markdown_cpu() -> None:
    card = build_model_card(
        summary_json={"evals": {}, "h2h": {}},
        tinker_uri="tinker://unit-test/sampler_weights/final",
        base_model="thinkingmachines/Inkling-2-Mini",
    )
    assert "PHASENRAUM v3" in card
    assert "tinker://unit-test/sampler_weights/final" in card
    assert len(card) < 12000
