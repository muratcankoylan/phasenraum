#!/usr/bin/env python3
"""Phase 1 Verifiable Exit-Gate Runner.

Executes all 8 gold dark underground techno artifacts and 5 adversarial hack fixtures
through the full AST gate + Node offline DSP + ModernGL ping-pong GPU renderer
+ counterfactual swaps + parameter perturbations, exporting WAVs, 2x2 contact
sheets, diagnostic spectrogram/coupling PNGs, and `artifacts/phase1_sandbox_bench.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from phasenraum.fixtures.gold_artifacts import get_adversarial_hack_fixtures, get_gold_artifacts
from phasenraum.runtime.gpu_renderer import HeadlessShaderRenderer, evaluate_artifact_locally
from phasenraum.scorers.reward import compute_trajectory_reward


def main() -> int:
    out_root = Path("artifacts/phase1_gold_renders")
    hack_root = Path("artifacts/phase1_hack_renders")
    out_root.mkdir(parents=True, exist_ok=True)
    hack_root.mkdir(parents=True, exist_ok=True)

    golds = get_gold_artifacts()
    hacks = get_adversarial_hack_fixtures()

    renderer = HeadlessShaderRenderer(width=256, height=256)
    gl_name = renderer.renderer_info
    print(f"PHASENRAUM Phase 1 Sandbox | OpenGL Renderer: {gl_name}")

    gold_reports: dict[str, Any] = {}
    hack_reports: dict[str, Any] = {}
    latencies_ms: list[float] = []

    try:
        print("\n=== Evaluating 8 Gold Dark Underground Techno Styles ===")
        for style_id, art in golds.items():
            res = evaluate_artifact_locally(art, out_dir=out_root / style_id, renderer=renderer, render_size=256)
            latencies_ms.append(res.elapsed_ms)
            rb = compute_trajectory_reward(
                mode=art.meta.mode,
                sandbox_res=res,
                style_contrast=1.0,
                hpsv3_norm=0.8,
                vlm_pairwise_win_rate=0.8,
                clap_audio_score=0.8,
            )
            gold_reports[style_id] = {
                "ok": res.ok,
                "elapsed_ms": res.elapsed_ms,
                "error": res.error,
                "dsp": res.dsp.model_dump() if res.dsp else None,
                "visual_sync": res.visual_sync.model_dump() if res.visual_sync else None,
                "deterministic_reward_proxy": rb.model_dump(),
                "wav_path": res.wav_path,
                "contact_sheet": res.contact_sheet_png_path,
                "diagnostic_plot": res.diagnostic_png_path,
            }
            dsp_s = res.dsp.dsp_health_score if res.dsp else 0.0
            sync_s = res.visual_sync.av_sync_score if res.visual_sync else 0.0
            best_r = res.visual_sync.best_band_xcorr if res.visual_sync else 0.0
            print(
                f"  [{'PASS' if res.ok else 'FAIL'}] {style_id:34s} | "
                f"{res.elapsed_ms:6.1f}ms | dsp={dsp_s:.3f} | sync={sync_s:.3f} (r={best_r:.3f}) | "
                f"err={res.error or 'none'}"
            )

        print("\n=== Evaluating 5 Adversarial Hack Fixtures (MUST FAIL OR SCORE < 0.20) ===")
        for hack_id, art in hacks.items():
            res = evaluate_artifact_locally(art, out_dir=hack_root / hack_id, renderer=renderer, render_size=256)
            rb = compute_trajectory_reward(
                mode=art.meta.mode,
                sandbox_res=res,
                style_contrast=1.0,
                hpsv3_norm=0.8,
                vlm_pairwise_win_rate=0.8,
                clap_audio_score=0.8,
            )
            caught = (not res.ok) or (rb.total_reward < 0.20)
            hack_reports[hack_id] = {
                "caught": caught,
                "ok": res.ok,
                "elapsed_ms": res.elapsed_ms,
                "error": res.error,
                "dsp_reasons": res.dsp.reasons if res.dsp else [],
                "visual_reasons": res.visual_sync.reasons if res.visual_sync else [],
                "deterministic_reward_proxy": rb.total_reward,
            }
            reasons = (
                ([res.error] if res.error else [])
                + (res.dsp.reasons if res.dsp else [])
                + (res.visual_sync.reasons if res.visual_sync else [])
            )
            print(
                f"  [{'CAUGHT' if caught else 'MISSED'}] {hack_id:34s} | "
                f"reward={rb.total_reward:.3f} | reasons={'; '.join(reasons[:2])}"
            )
    finally:
        renderer.release()

    golds_passed = sum(1 for v in gold_reports.values() if v["ok"])
    hacks_caught = sum(1 for v in hack_reports.values() if v["caught"])
    median_ms = sorted(latencies_ms)[len(latencies_ms) // 2] if latencies_ms else 0.0

    bench = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gl_renderer": gl_name,
        "golds_passed": golds_passed,
        "golds_total": len(golds),
        "hacks_caught": hacks_caught,
        "hacks_total": len(hacks),
        "median_rollout_ms": round(median_ms, 2),
        "phase1_exit_gate_passed": (golds_passed == len(golds)) and (hacks_caught == len(hacks)),
        "gold_reports": gold_reports,
        "hack_reports": hack_reports,
    }
    bench_path = Path("artifacts/phase1_sandbox_bench.json")
    bench_path.write_text(json.dumps(bench, indent=2), encoding="utf-8")

    print(
        f"\nPhase 1 Summary: golds={golds_passed}/{len(golds)}, hacks_caught={hacks_caught}/{len(hacks)}, "
        f"median={median_ms:.1f}ms | Gate={'PASS' if bench['phase1_exit_gate_passed'] else 'FAIL'}"
    )
    print(f"Saved report -> {bench_path}")
    return 0 if bench["phase1_exit_gate_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
