"""Phase 2 Dataset Builder: CC Techno Audio Bank + 10-Style Dark Visual Bank + DINOv3/SigLIP2 Centroids.

Constructs `data/phase2_dataset/` with strict zero-shot holdout isolation:
1. `audio_manifest.json`: Creative Commons Internet Archive Netlabel underground techno slices
   across 6 subgenres (verified CC-BY / CC-BY-SA / CC0 via `ingest_free_techno.py`).
2. `style_manifest.json`: 4 visually distinct parameter/time variations per style for all
   8 train styles + 2 strict zero-shot holdout styles (`ferrofluid_obsidian_spikes`,
   `infrared_bunker_lidar`). Holdout styles are NEVER exposed to train split or SFT.
3. `style_centroids.json`: 2176-d fused L2-normalized DINOv3 ViT-L/16 + SigLIP 2 SO400M
   centroids computed on Modal GPU (`phasenraum-scorer`), plus pairwise separation audit.
4. `reference_pool.json`: Contact sheet + WAV reference pairs for `Inkling-Small` pairwise judging.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Any

import numpy as np

from phasenraum.fixtures.gold_artifacts import get_gold_artifacts
from phasenraum.runtime.gpu_renderer import HeadlessShaderRenderer, evaluate_artifact_locally
from phasenraum.runtime.ingest_free_techno import (
    ingest_archive_item,
    search_archive_cc_techno,
    update_audio_manifest,
)
from phasenraum.runtime.ingest_soundcloud import ingest_audio_file
from phasenraum.schema import (
    ArtifactMeta,
    AudioConditioningSpec,
    ParamSpec,
    SynaesthesiaArtifact,
    TechnoSubgenre,
)
from phasenraum.styles import HOLDOUT_STYLE_IDS, STYLE_FAMILIES, TRAIN_STYLE_IDS
from phasenraum.tracking import load_project_env

ARCHIVE_SUBGENRE_QUERIES: list[tuple[TechnoSubgenre, str]] = [
    ("berlin_dub", "dub techno"),
    ("minimal_techno", "minimal techno"),
    ("hypnotic_minimal", "deep minimal techno"),
    ("industrial_rumble", "industrial techno"),
    ("acid_303", "acid techno"),
    ("detroit_electro", "detroit electro"),
]


def _build_holdout_reference_artifacts() -> dict[str, SynaesthesiaArtifact]:
    """Build procedural dark shader references strictly for the 2 zero-shot holdout styles.

    Used ONLY to render evaluation target style images and DINOv3+SigLIP2 holdout centroids;
    never included in training gold fixtures, SFT trajectories, or train batches.
    """
    ferrofluid = SynaesthesiaArtifact(
        meta=ArtifactMeta(
            title="Ferrofluid Obsidian Spikes (Holdout Ref)",
            mode="coupled_av",
            style_id="ferrofluid_obsidian_spikes",
            subgenre="industrial_rumble",
            math_family="magnetic_standing_wave_specular_heightfield",
            bpm=136.0,
        ),
        params=[
            ParamSpec(name="pSpikeFreq", min=3.0, max=9.0, default=6.0, role="Magnetic harmonic lobe count"),
            ParamSpec(name="pSpecSharp", min=4.0, max=18.0, default=10.0, role="Obsidian specular tightness"),
            ParamSpec(name="pPoolDepth", min=0.2, max=0.9, default=0.55, role="Liquid surface displacement"),
            ParamSpec(name="pRimCyan", min=0.0, max=0.6, default=0.25, role="Restrained cold silver-blue rim"),
        ],
        audio_dsp="""function init(sr, P, H) {
  return { rumb: H.makeDelay(0.25, sr), flt: H.makeFilter(), hFlt: H.makeFilter(), ph: 0, mPh: 0 };
}
function sample(t, n, sr, P, S, H) {
  const bpm = 136;
  const beats = t * bpm / 60;
  const bp = beats % 1;
  const s16 = Math.floor(beats * 4) % 16;
  const sPh = (beats * 4) % 1;
  const bar = Math.floor(beats / 4) % 4;
  const k = H.kick(bp, 155, 44, 0.22, 1.7);
  const rumb = H.rumble(k, S.rumb, 125, 0.56 + 0.14 * (P.pPoolDepth || 0.5)) * H.sidechain(bp, 0.72);
  const trig = H.euclid(s16, 7, 16) ? Math.exp(-sPh * 13) : 0;
  const f = H.scaleFreq(41, 1, bar === 3 ? 2 : 0);
  S.ph += f / sr;
  S.mPh += (f * 2.41) / sr;
  const metal = H.biquad(H.fm(S.ph, S.mPh, 1.8 + 0.25 * (P.pSpikeFreq || 6.0)) * trig, S.flt, 950 + 420 * Math.sin(t * 1.1), 2.1, 2);
  const hiss = H.biquad(H.hatNoise(n), S.hFlt, 6200, 1.1, 1);
  const hat = hiss * ((s16 % 2 === 1) ? 0.55 : 0.22) * Math.exp(-sPh * 11) + hiss * 0.06;
  const l = H.softClip(k * 0.64 + rumb * 0.40 + metal * 0.34 + hat * 0.42, 1.45);
  const r = H.softClip(k * 0.64 + rumb * 0.38 + metal * 0.30 + hat * 0.46, 1.45);
  return [l, r, k, rumb, metal, hat];
}""",
        visual_shader="""vec4 shade(vec2 uv, float t) {
  vec2 p = (uv - 0.5) * vec2(uRes.x / uRes.y, 1.0);
  float r = length(p);
  float ang = atan(p.y, p.x);

  // Magnetic standing-wave ridge field creating sharp obsidian ferrofluid spikes
  float lobes = floor(uP0);
  float waveA = sin(ang * lobes + t * 0.8 + uBarPhase * PI * 2.0);
  float waveB = cos(r * 16.0 - uKickEnv * 5.0 - t * 2.4 + waveA * 1.4);
  float ripple = fbm(p * 4.5 + vec2(waveA * 0.35, -t * 0.25), 4);
  float height = (0.55 * waveB + 0.45 * ripple) * exp(-r * 1.65) * (0.65 + uP2 * (0.5 + uSub * 0.9));

  // Analytical finite-difference normal for glossy black chrome reflections
  float eps = 0.012;
  float hX = (0.55 * cos(length(p + vec2(eps, 0.0)) * 16.0 - uKickEnv * 5.0 - t * 2.4 + waveA * 1.4) + 0.45 * fbm((p + vec2(eps, 0.0)) * 4.5 + vec2(waveA * 0.35, -t * 0.25), 4)) * exp(-r * 1.65);
  float hY = (0.55 * cos(length(p + vec2(0.0, eps)) * 16.0 - uKickEnv * 5.0 - t * 2.4 + waveA * 1.4) + 0.45 * fbm((p + vec2(0.0, eps)) * 4.5 + vec2(waveA * 0.35, -t * 0.25), 4)) * exp(-r * 1.65);
  vec3 N = normalize(vec3((height - hX) * 14.0, (height - hY) * 14.0, 0.38));
  vec3 L1 = normalize(vec3(0.55 * cos(t * 0.4), 0.72, 0.42));
  vec3 L2 = normalize(vec3(-0.68, -0.35, 0.35));
  vec3 V = vec3(0.0, 0.0, 1.0);

  float spec1 = pow(max(dot(N, normalize(L1 + V)), 0.0), uP1 * 1.6);
  float spec2 = pow(max(dot(N, normalize(L2 + V)), 0.0), uP1 * 1.2);
  float fres = pow(1.0 - max(dot(N, V), 0.0), 3.4);
  float coreMask = smoothstep(0.62, 0.14, r - height * 0.22);

  vec3 col = vec3(0.014, 0.016, 0.020);
  col += vec3(0.11, 0.12, 0.14) * max(dot(N, L1), 0.0) * coreMask;
  col += vec3(0.86, 0.90, 0.96) * spec1 * (0.75 + 0.55 * uOnset) * coreMask;
  col += vec3(0.45, 0.62, 0.78) * (spec2 * 0.55 + fres * uP3 * (0.4 + 0.6 * uHighMid)) * coreMask;

  // Fine concentric magnetic tension rings in the surrounding dark oil
  float ring = smoothstep(0.025, 0.0, abs(fract(r * 9.0 - uKickEnv * 0.8) - 0.5)) * smoothstep(0.75, 0.25, r);
  col += vec3(0.24, 0.28, 0.34) * ring * (0.2 + 0.45 * uHigh);

  vec3 prev = prevSample(uv + N.xy * 0.004 * (0.3 + uSub)).rgb;
  col = mix(col, max(col, prev * 0.76), 0.34);
  col -= paperGrain(uv * 2.0 + vec2(t * 0.03, 0.0)) * 0.02;
  return vec4(clamp(col, 0.0, 1.0), 1.0);
}""",
    )

    lidar = SynaesthesiaArtifact(
        meta=ArtifactMeta(
            title="Infrared Bunker LiDAR (Holdout Ref)",
            mode="coupled_av",
            style_id="infrared_bunker_lidar",
            subgenre="berlin_dub",
            math_family="topographic_lidar_isoline_contour_field",
            bpm=132.0,
        ),
        params=[
            ParamSpec(name="pScanRate", min=0.4, max=2.2, default=1.1, role="LiDAR elevation sweep speed"),
            ParamSpec(name="pContours", min=8.0, max=22.0, default=14.0, role="Topographic isoline frequency"),
            ParamSpec(name="pEmerald", min=0.25, max=0.95, default=0.68, role="Muted toxic-emerald isoline gain"),
            ParamSpec(name="pDepthFog", min=0.2, max=0.9, default=0.5, role="Gunmetal bunker shadow falloff"),
        ],
        audio_dsp="""function init(sr, P, H) {
  return { rumb: H.makeDelay(0.25, sr), del: H.makeDelay(0.45, sr), flt: H.makeFilter(), hFlt: H.makeFilter(), ph: 0 };
}
function sample(t, n, sr, P, S, H) {
  const bpm = 132;
  const beats = t * bpm / 60;
  const bp = beats % 1;
  const s16 = Math.floor(beats * 4) % 16;
  const sPh = (beats * 4) % 1;
  const bar = Math.floor(beats / 4) % 4;
  const k = H.kick(bp, 148, 46, 0.21, 1.6);
  const sub = H.rumble(k, S.rumb, 118, 0.54) * H.sidechain(bp, 0.68);
  const stepHit = H.euclid(s16, 5, 16) ? Math.exp(-sPh * 14) : 0;
  const f = H.scaleFreq(50, 2, (s16 + bar) % 5);
  S.ph += f / sr;
  const ping = H.biquad(H.osc(S.ph, 2) * stepHit, S.flt, 680 + 540 * (P.pEmerald || 0.68) + 320 * Math.sin(t * 0.9), 2.3, 0);
  const echo = H.dubDelay(ping, S.del, 0.34, 0.48, 1900);
  const hiss = H.biquad(H.hatNoise(n), S.hFlt, 6500, 1.1, 1);
  const hat = hiss * ((s16 % 4 === 2) ? 0.58 : 0.22) * Math.exp(-sPh * 11) + hiss * 0.055;
  const l = H.softClip(k * 0.64 + sub * 0.36 + ping * 0.34 + echo * 0.28 + hat * 0.40, 1.38);
  const r = H.softClip(k * 0.64 + sub * 0.36 + ping * 0.28 + echo * 0.36 + hat * 0.38, 1.38);
  return [l, r, k, sub, ping + echo, hat];
}""",
        visual_shader="""vec4 shade(vec2 uv, float t) {
  vec2 p = (uv - 0.5) * vec2(uRes.x / uRes.y, 1.0);
  float r = length(p);

  // Subterranean bunker elevation heightfield rendered as night-vision LiDAR isolines
  vec2 drift = vec2(t * 0.14 * uP0, -t * 0.10 * uP0) + vec2(0.0, uSub * 0.18);
  float elev = fbm(p * 3.1 + drift, 5) * 0.72 + fbm(p * 6.8 - drift * 0.6, 3) * 0.28;
  elev += 0.22 * exp(-r * 2.1) * (0.4 + uKickEnv * 0.9);

  // Sparse crisp topographic isoline contours + discrete LiDAR point-cloud hits
  float contourPhase = elev * uP1;
  float isoline = smoothstep(0.085, 0.015, abs(fract(contourPhase) - 0.5));
  float majorIso = smoothstep(0.06, 0.01, abs(fract(contourPhase * 0.25) - 0.5));

  vec2 gridUv = p * 34.0 + vec2(0.0, -t * uP0 * 2.2);
  vec2 cell = floor(gridUv);
  vec2 fuv = fract(gridUv) - 0.5;
  float jitter = fract(sin(dot(cell, vec2(127.1, 311.7))) * 43758.5453);
  float lidarPt = smoothstep(0.18 + 0.08 * uHigh, 0.04, length(fuv)) * step(0.48, jitter + 0.28 * isoline);

  // Radial LiDAR laser rangefinder pulse expanding with kick & onset
  float sweepR = fract(t * 0.35 * uP0 + uKickEnv * 0.42) * 0.88;
  float scanRing = exp(-abs(r - sweepR) * 18.0);
  float vig = exp(-r * r * (1.2 + uP3 * 1.4));

  vec3 gunmetal = vec3(0.014, 0.019, 0.021) + vec3(0.045, 0.058, 0.064) * elev * vig;
  vec3 toxicEmerald = vec3(0.18, 0.76, 0.52);
  vec3 brightLidar = vec3(0.55, 0.95, 0.76);

  vec3 col = gunmetal;
  col += toxicEmerald * isoline * vig * (0.20 + uP2 * 0.72 * (0.30 + 0.95 * uKickEnv + 0.75 * scanRing));
  col += brightLidar * majorIso * vig * (0.14 + 0.65 * uLowMid + 0.55 * scanRing);
  col += brightLidar * lidarPt * vig * (0.25 + 0.85 * uOnset + 0.45 * uHighMid);
  col += vec3(0.28, 0.88, 0.62) * scanRing * vig * (0.12 + 0.55 * uOnset);

  // Night-vision optical reticle ticks in center void
  float crossH = smoothstep(0.004, 0.0, abs(p.y)) * smoothstep(0.16, 0.02, abs(p.x));
  float crossV = smoothstep(0.004, 0.0, abs(p.x)) * smoothstep(0.16, 0.02, abs(p.y));
  col += vec3(0.32, 0.78, 0.58) * (crossH + crossV) * (0.18 + 0.48 * uKickEnv);

  vec3 prev = prevSample(uv).rgb;
  col = mix(col, max(col, prev * 0.68), 0.28);
  col -= paperGrain(uv * 2.5 + vec2(0.0, t * 0.02)) * 0.022;
  return vec4(clamp(col, 0.0, 1.0), 1.0);
}""",
    )
    return {
        "ferrofluid_obsidian_spikes": ferrofluid,
        "infrared_bunker_lidar": lidar,
    }


def _vary_artifact_params(art: SynaesthesiaArtifact, variant_idx: int) -> SynaesthesiaArtifact:
    """Create deterministic parameter variations across each style's visual manifold."""
    if variant_idx == 0:
        return art
    fracs = [0.22, 0.50, 0.78, 0.35]
    new_params = []
    for i, p in enumerate(art.params):
        f = fracs[(variant_idx + i) % len(fracs)]
        val = round(p.min + (p.max - p.min) * f, 4)
        new_params.append(p.model_copy(update={"default": val}))
    return art.model_copy(update={"params": new_params})


def _b64(path: str | Path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def build_dataset(
    out_root: Path,
    clips_per_subgenre: int = 2,
    variations_per_style: int = 3,
    compute_modal_centroids: bool = True,
    skip_archive: bool = False,
) -> dict[str, Any]:
    load_project_env()
    out_root = out_root.resolve()
    audio_dir = out_root / "audio_slices"
    style_dir = out_root / "style_bank"
    ref_dir = out_root / "reference_pool"
    for d in (audio_dir, style_dir, ref_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Build Creative Commons Underground Techno Audio Bank
    # ------------------------------------------------------------------
    audio_specs: list[AudioConditioningSpec] = []
    seen_archive_ids: set[str] = set()

    if not skip_archive:
        for subgenre, query in ARCHIVE_SUBGENRE_QUERIES:
            got = 0
            try:
                docs = search_archive_cc_techno(query=query, rows=max(clips_per_subgenre * 5, 10))
            except Exception as exc:  # noqa: BLE001
                print(f"[archive search error {subgenre}] {exc}")
                docs = []

            for doc in docs:
                if got >= clips_per_subgenre:
                    break
                ident = str(doc.get("identifier") or "")
                if not ident or ident in seen_archive_ids:
                    continue
                seen_archive_ids.add(ident)
                try:
                    spec = ingest_archive_item(
                        identifier=ident,
                        out_dir=audio_dir,
                        subgenre=subgenre,
                        duration_sec=6.0,
                    )
                    audio_specs.append(spec)
                    got += 1
                    print(f"[audio CC] {subgenre:18s} <- {spec.clip_id} ({spec.bpm} BPM | {spec.license})")
                except Exception as exc:  # noqa: BLE001
                    print(f"[archive skip {ident}] {exc}")

    # ------------------------------------------------------------------
    # 2. Render 10-Style Dark Visual Bank (8 Train + 2 Strict Holdouts)
    #    + Reference Pool Contact Sheets & WAVs
    # ------------------------------------------------------------------
    train_golds = get_gold_artifacts()
    holdout_refs = _build_holdout_reference_artifacts()
    all_style_artifacts: dict[str, SynaesthesiaArtifact] = {**train_golds, **holdout_refs}
    assert set(all_style_artifacts.keys()) == set(STYLE_FAMILIES.keys())

    style_manifest: dict[str, list[str]] = {}
    reference_pool: dict[str, list[list[str | None]]] = {}
    fallback_wavs_by_subgenre: dict[TechnoSubgenre, list[tuple[str, Path]]] = {}

    renderer = HeadlessShaderRenderer(width=256, height=256)
    try:
        for sid, base_art in all_style_artifacts.items():
            sid_dir = style_dir / sid
            sid_dir.mkdir(parents=True, exist_ok=True)
            img_paths: list[str] = []
            ref_entries: list[list[str | None]] = []

            for v_idx in range(variations_per_style):
                varied = _vary_artifact_params(base_art, v_idx)
                v_out = ref_dir / sid / f"var_{v_idx}"
                res = evaluate_artifact_locally(
                    artifact=varied,
                    out_dir=v_out,
                    renderer=renderer,
                    render_size=256,
                )
                if not res.ok:
                    raise RuntimeError(f"Style reference render failed for {sid} var_{v_idx}: {res.error}")

                # Pick up to 2 crisp keyframes per variation for the style visual bank
                picked_kfs = res.keyframe_paths[:2] if res.keyframe_paths else []
                for kf_idx, kf in enumerate(picked_kfs):
                    dst = sid_dir / f"{sid}_v{v_idx}_kf{kf_idx}.png"
                    dst.write_bytes(Path(kf).read_bytes())
                    img_paths.append(str(dst))

                # Also keep contact sheet + WAV in reference pool (for judge comparisons)
                if v_idx < 2 and res.contact_sheet_png_path:
                    ref_entries.append([str(Path(res.contact_sheet_png_path).resolve()), res.wav_path])

                if v_idx == 0 and sid in TRAIN_STYLE_IDS and res.wav_path:
                    fallback_wavs_by_subgenre.setdefault(base_art.meta.subgenre, []).append(
                        (f"synth_ref_{sid[:18]}", Path(res.wav_path))
                    )

            style_manifest[sid] = img_paths
            reference_pool[sid] = ref_entries
            tag = "HOLDOUT" if sid in HOLDOUT_STYLE_IDS else "TRAIN"
            print(f"[style {tag:7s}] {sid:30s} -> {len(img_paths)} style imgs, {len(ref_entries)} refs")
    finally:
        renderer.release()

    # Ensure every subgenre has at least 1 clip in audio_manifest.json (CC Archive preferred, synth fallback)
    covered_subgenres = {s.subgenre for s in audio_specs}
    for subgenre, wav_list in fallback_wavs_by_subgenre.items():
        if subgenre not in covered_subgenres and wav_list:
            cid, wpath = wav_list[0]
            spec = ingest_audio_file(
                src_audio=wpath,
                out_dir=audio_dir,
                clip_id=cid,
                subgenre=subgenre,
                start_sec=0.0,
                duration_sec=6.0,
                license_str="CC0",
            )
            audio_specs.append(spec)
            print(f"[audio fallback] {subgenre:18s} <- {spec.clip_id} ({spec.bpm} BPM)")

    audio_manifest_path = out_root / "audio_manifest.json"
    update_audio_manifest(audio_manifest_path, audio_specs)

    style_manifest_path = out_root / "style_manifest.json"
    style_manifest_path.write_text(json.dumps(style_manifest, indent=2), encoding="utf-8")

    # Separate train reference pool (used during RL) from full pool (used during holdout eval)
    train_ref_pool = {k: v for k, v in reference_pool.items() if k in TRAIN_STYLE_IDS}
    (out_root / "reference_pool.json").write_text(json.dumps(train_ref_pool, indent=2), encoding="utf-8")
    (out_root / "reference_pool_all.json").write_text(json.dumps(reference_pool, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 3. Compute Fused DINOv3 + SigLIP 2 Centroids on Modal GPU
    # ------------------------------------------------------------------
    centroid_audit: dict[str, Any] = {}
    if compute_modal_centroids:
        import modal

        scorer = modal.Cls.from_name("phasenraum-scorer", "NeuralScorer")()
        centroids: dict[str, list[float]] = {}
        for sid, paths in style_manifest.items():
            embs = scorer.embed_images_style.remote([_b64(p) for p in paths])
            arr = np.asarray(embs, dtype=np.float32)
            mean_v = arr.mean(axis=0)
            mean_v = mean_v / (np.linalg.norm(mean_v) + 1e-8)
            centroids[sid] = [round(float(x), 6) for x in mean_v.tolist()]

        (out_root / "style_centroids.json").write_text(json.dumps(centroids, indent=2), encoding="utf-8")
        train_centroids = {k: v for k, v in centroids.items() if k in TRAIN_STYLE_IDS}
        (out_root / "style_centroids_train.json").write_text(
            json.dumps(train_centroids, indent=2), encoding="utf-8"
        )

        # Audit pairwise separation between all 10 style centroids
        sids = list(centroids.keys())
        mat = np.asarray([centroids[s] for s in sids], dtype=np.float32)
        sim = mat @ mat.T
        off_diag = sim[~np.eye(len(sids), dtype=bool)]
        centroid_audit = {
            "num_styles": len(sids),
            "embed_dim": int(mat.shape[1]),
            "mean_off_diag_cos": round(float(np.mean(off_diag)), 4),
            "max_off_diag_cos": round(float(np.max(off_diag)), 4),
            "min_off_diag_cos": round(float(np.min(off_diag)), 4),
        }
        print(f"[centroids DINOv3+SigLIP2] {json.dumps(centroid_audit)}")

    summary = {
        "out_root": str(out_root),
        "audio_clips": len(audio_specs),
        "train_styles": len(TRAIN_STYLE_IDS),
        "holdout_styles": len(HOLDOUT_STYLE_IDS),
        "style_images_total": sum(len(v) for v in style_manifest.values()),
        "centroid_audit": centroid_audit,
    }
    (out_root / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phasenraum Phase 2 dataset (CC Audio + 10-Style Bank + DINOv3/SigLIP2 Centroids)")
    parser.add_argument("--out-root", default="data/phase2_dataset")
    parser.add_argument("--clips-per-subgenre", type=int, default=2)
    parser.add_argument("--variations-per-style", type=int, default=3)
    parser.add_argument("--skip-modal-centroids", action="store_true")
    parser.add_argument("--skip-archive", action="store_true")
    args = parser.parse_args()

    res = build_dataset(
        out_root=Path(args.out_root),
        clips_per_subgenre=args.clips_per_subgenre,
        variations_per_style=args.variations_per_style,
        compute_modal_centroids=not args.skip_modal_centroids,
        skip_archive=args.skip_archive,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
