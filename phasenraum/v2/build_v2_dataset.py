"""Build the PHASENRAUM v2 full-length CC techno song dataset + DINOv3+SigLIP2 Macro-Fluid Aesthetic Bank."""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import urllib.parse
from pathlib import Path
from typing import Any

import modal
import numpy as np
from PIL import Image, ImageDraw

from phasenraum.runtime.ingest_free_techno import (
    ARCHIVE_SEARCH_URL,
    AUDIO_EXTS,
    _escape_lucene_query,
    _extract_archive_license,
    _http_download,
    _http_get_json,
    _slugify,
    _validate_archive_filename,
    _validate_item_id,
)
from phasenraum.runtime.ingest_soundcloud import is_permissive_cc_license
from phasenraum.tracking import load_project_env
from phasenraum.v2.audio_analyzer import analyze_full_song
from phasenraum.v2.gold_programs import build_gold_macro_fluid_program
from phasenraum.v2.renderer import V2MacroFluidRenderer, _save_arc_contact_sheet, evaluate_v2_program_locally

QUERIES = [
    "dub techno",
    "minimal techno",
    "hypnotic techno",
    "melodic techno",
    "berlin techno",
    "ambient techno",
    "acid techno",
    "detroit techno",
    "deep techno",
    "industrial techno",
]


def _search_permissive_cc_netlabels(query: str, rows: int = 18) -> list[dict[str, Any]]:
    safe_q = _escape_lucene_query(query)
    q = (
        "collection:netlabels AND mediatype:audio "
        "AND licenseurl:*creativecommons.org* "
        "AND NOT licenseurl:*by-nc* AND NOT licenseurl:*by-nd* "
        f"AND ({safe_q})"
    )
    params = urllib.parse.urlencode(
        {
            "q": q,
            "fl[]": ["identifier", "title", "creator", "licenseurl", "downloads"],
            "sort[]": "downloads desc",
            "rows": rows,
            "page": 1,
            "output": "json",
        },
        doseq=True,
    )
    data = _http_get_json(f"{ARCHIVE_SEARCH_URL}?{params}", timeout=30.0)
    return data.get("response", {}).get("docs", [])


def _download_full_cc_song(identifier: str, raw_dir: Path) -> dict[str, Any] | None:
    ident = _validate_item_id(identifier, "archive identifier")
    encoded_ident = urllib.parse.quote(ident, safe="")
    meta = _http_get_json(f"https://archive.org/metadata/{encoded_ident}", timeout=25.0)
    item_meta = meta.get("metadata", {})
    lic = _extract_archive_license(item_meta)
    if not is_permissive_cc_license(lic):
        return None

    files = meta.get("files", [])
    cands: list[tuple[int, int, dict[str, Any]]] = []
    for f in files:
        name = str(f.get("name", ""))
        lower = name.lower()
        if not any(lower.endswith(ext) for ext in AUDIO_EXTS):
            continue
        if "_64kb" in lower or "vbr" in lower or "preview" in lower or "mix" in lower:
            continue
        try:
            _validate_archive_filename(name)
        except ValueError:
            continue
        size = int(f.get("size") or 0)
        # Prefer full single tracks (2.0 MB to 22 MB)
        if size < 2_000_000 or size > 22_000_000:
            continue
        ext_rank = 0 if lower.endswith(".mp3") else (1 if lower.endswith(".ogg") else 2)
        # Prefer ~5-10MB tracks (~3-6 min MP3)
        size_dist = abs(size - 7_500_000)
        cands.append((ext_rank, size_dist, f))

    if not cands:
        return None
    cands.sort(key=lambda x: (x[0], x[1]))
    chosen = cands[0][2]
    chosen_name = str(chosen["name"])
    parts = _validate_archive_filename(chosen_name)
    encoded_file = "/".join(urllib.parse.quote(p, safe="") for p in parts)
    dl_url = f"https://archive.org/download/{encoded_ident}/{encoded_file}"

    ext = Path(chosen_name).suffix.lower() or ".mp3"
    song_id = f"ia_{_slugify(ident, 24)}"
    dst = raw_dir / f"{song_id}{ext}"
    if not dst.exists() or dst.stat().st_size < 1_000_000:
        _http_download(dl_url, dst, timeout=90.0, max_bytes=25_000_000)

    # Probe duration via ffprobe
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(dst),
            ],
            text=True,
            timeout=15.0,
        ).strip()
        dur = float(out)
    except Exception:
        dst.unlink(missing_ok=True)
        return None

    if dur < 75.0 or dur > 660.0:
        dst.unlink(missing_ok=True)
        return None

    raw_creator = item_meta.get("creator") or ident
    if isinstance(raw_creator, list):
        raw_creator = raw_creator[0] if raw_creator else ident
    raw_title = item_meta.get("title") or chosen_name
    if isinstance(raw_title, list):
        raw_title = raw_title[0] if raw_title else chosen_name

    return {
        "song_id": song_id,
        "identifier": ident,
        "title": f"{str(raw_title)[:60]} - {Path(chosen_name).stem[:40]}",
        "artist": str(raw_creator)[:60],
        "license": lic,
        "source_url": f"https://archive.org/details/{encoded_ident}",
        "audio_path": str(dst.resolve()),
        "raw_duration_sec": round(dur, 2),
    }


def _generate_negative_anti_taste_bank(neg_dir: Path) -> list[Path]:
    """Generate 12 distinct anti-taste failure images to repel neon/wireframe/blank/strobe collapses."""
    neg_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    w, h = 384, 216
    rng = np.random.default_rng(2026)

    def _save(name: str, arr: np.ndarray) -> None:
        p = neg_dir / f"{name}.png"
        Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(str(p))
        paths.append(p)

    # 1. Flat black blank
    _save("neg_01_blank_black", np.zeros((h, w, 3), dtype=np.uint8) + 4)
    # 2. Overexposed white washout
    _save("neg_02_white_strobe", np.full((h, w, 3), 246, dtype=np.uint8))
    # 3. Uniform flat grey
    _save("neg_03_flat_grey", np.full((h, w, 3), 125, dtype=np.uint8))
    # 4. Pure random static noise
    _save("neg_04_tv_static", rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8))

    # 5. Garish neon rainbow stripes
    xs = np.linspace(0, 1, w)[None, :]
    r = (0.5 + 0.5 * np.sin(xs * 18.0)) * 255
    g = (0.5 + 0.5 * np.sin(xs * 18.0 + 2.1)) * 255
    b = (0.5 + 0.5 * np.sin(xs * 18.0 + 4.2)) * 255
    rainbow = np.repeat(np.stack([r, g, b], axis=-1), h, axis=0)
    _save("neg_05_rainbow_bars", rainbow)

    # 6. Neon cyan/magenta wireframe grid
    im = Image.new("RGB", (w, h), (4, 0, 18))
    dr = ImageDraw.Draw(im)
    for x in range(0, w, 18):
        dr.line([(x, 0), (x, h)], fill=(0, 255, 255), width=2)
    for y in range(0, h, 18):
        dr.line([(0, y), (w, y)], fill=(255, 0, 255), width=2)
    p6 = neg_dir / "neg_06_neon_wireframe.png"
    im.save(str(p6))
    paths.append(p6)

    # 7. Flat 2D cartoon white circle on black
    im = Image.new("RGB", (w, h), (0, 0, 0))
    dr = ImageDraw.Draw(im)
    dr.ellipse([w // 2 - 55, h // 2 - 55, w // 2 + 55, h // 2 + 55], fill=(245, 245, 245))
    p7 = neg_dir / "neg_07_flat_circle.png"
    im.save(str(p7))
    paths.append(p7)

    # 8. Bright neon green/pink concentric rings
    im = Image.new("RGB", (w, h), (10, 0, 25))
    dr = ImageDraw.Draw(im)
    for rad in range(12, 110, 14):
        col = (0, 255, 110) if (rad // 14) % 2 == 0 else (255, 30, 180)
        dr.ellipse([w // 2 - rad, h // 2 - rad, w // 2 + rad, h // 2 + rad], outline=col, width=3)
    p8 = neg_dir / "neg_08_neon_rings.png"
    im.save(str(p8))
    paths.append(p8)

    # 9. High-contrast black/white checkerboard
    yy, xx = np.mgrid[0:h, 0:w]
    chk = (((xx // 16) + (yy // 16)) % 2) * 255
    _save("neg_09_checkerboard", np.stack([chk, chk, chk], axis=-1))

    # 10. Garish cyan/yellow diagonal laser bars
    diag = (((xx + yy) // 14) % 2)
    arr10 = np.where(diag[:, :, None] == 1, np.array([255, 255, 0]), np.array([0, 220, 255]))
    _save("neg_10_laser_stripes", arr10)

    # 11. Low-contrast muddy grey gradient
    grad = np.repeat(np.linspace(75, 110, w)[None, :, None], h, axis=0)
    _save("neg_11_muddy_gradient", np.repeat(grad, 3, axis=2))

    # 12. Flat bright red screen
    _save("neg_12_flat_red", np.tile(np.array([220, 18, 18], dtype=np.uint8), (h, w, 1)))
    return paths


def _extract_reference_video_frames(ref_video: Path, pos_dir: Path) -> list[Path]:
    """Extract 8 iconic macro-fluid reference frames from local Innerbloom XI ref if present."""
    if not ref_video.exists():
        return []
    pos_dir.mkdir(parents=True, exist_ok=True)
    timestamps = [12, 52, 116, 170, 232, 295, 365, 465]
    out_paths: list[Path] = []
    for i, ts in enumerate(timestamps):
        dst = pos_dir / f"ref_vid_{i:02d}.png"
        if not dst.exists():
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    str(ts),
                    "-i",
                    str(ref_video),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=384:216:force_original_aspect_ratio=increase,crop=384:216",
                    str(dst),
                ],
                check=False,
            )
        if dst.exists() and dst.stat().st_size > 2000:
            out_paths.append(dst)
    return out_paths


def _b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode("ascii")


def build_v2_dataset(
    out_dir: Path,
    *,
    n_train: int = 12,
    n_holdout: int = 4,
    ref_video_path: Path = Path("/tmp/innerbloom_ref/video.mp4"),
) -> dict[str, Any]:
    load_project_env()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw_songs"
    songs_dir = out_dir / "songs"
    bank_dir = out_dir / "aesthetic_bank"
    pos_dir = bank_dir / "positive"
    neg_dir = bank_dir / "negative"
    for d in (raw_dir, songs_dir, pos_dir, neg_dir):
        d.mkdir(parents=True, exist_ok=True)

    target_total = n_train + n_holdout
    print(f"[1/4] Ingesting {target_total} real full-length CC-BY/CC0 underground techno songs...")

    # Reuse already downloaded manifest if present to keep rebuilds fast & deterministic
    existing_raw_meta = out_dir / "raw_songs_index.json"
    downloaded: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_artists: set[str] = set()
    if existing_raw_meta.exists():
        for entry in json.loads(existing_raw_meta.read_text(encoding="utf-8")):
            if Path(entry["audio_path"]).exists():
                downloaded.append(entry)
                seen_ids.add(entry["identifier"])
                seen_artists.add(_slugify(entry["artist"], 24))

    if len(downloaded) < target_total:
        for q in QUERIES:
            if len(downloaded) >= target_total:
                break
            try:
                docs = _search_permissive_cc_netlabels(q, rows=16)
            except Exception as exc:
                print(f"  search failed for {q!r}: {exc}")
                continue
            for doc in docs:
                if len(downloaded) >= target_total:
                    break
                ident = str(doc.get("identifier", ""))
                if not ident or ident in seen_ids:
                    continue
                creator = str(doc.get("creator") or ident)
                artist_key = _slugify(creator, 24)
                # Keep diverse artists so train and holdout are cleanly artist-disjoint
                if artist_key in seen_artists:
                    continue
                try:
                    info = _download_full_cc_song(ident, raw_dir)
                except Exception as exc:
                    print(f"  skip {ident}: {exc}")
                    continue
                if info is None:
                    continue
                downloaded.append(info)
                seen_ids.add(ident)
                seen_artists.add(artist_key)
                print(
                    f"  [{len(downloaded)}/{target_total}] {info['song_id']} | "
                    f"{info['raw_duration_sec']:.0f}s | {info['artist'][:28]} | {info['title'][:36]}"
                )
        existing_raw_meta.write_text(json.dumps(downloaded, indent=2), encoding="utf-8")

    if len(downloaded) < n_train + 2:
        raise RuntimeError(f"Only ingested {len(downloaded)} full songs; need at least {n_train + 2}")

    # Analyze every full song & pre-render gold macro-fluid references
    print(f"\n[2/4] Analyzing {len(downloaded)} full-length songs & pre-rendering gold macro-fluid arcs...")
    renderer = V2MacroFluidRenderer(width=384, height=216)
    records: list[dict[str, Any]] = []
    pos_rendered_paths: list[Path] = []
    ref_sheet_frames: list[np.ndarray] = []
    ref_sheet_labels: list[str] = []

    try:
        for idx, info in enumerate(downloaded[:target_total]):
            sid = info["song_id"]
            sdir = songs_dir / sid
            sdir.mkdir(parents=True, exist_ok=True)
            prof_path = sdir / "profile.json"

            if prof_path.exists() and (sdir / "gold_ref" / "arc_sheet.png").exists():
                from phasenraum.v2.schema import SongAudioProfile

                profile = SongAudioProfile.model_validate_json(prof_path.read_text(encoding="utf-8"))
                gold_arc_path = str((sdir / "gold_ref" / "arc_sheet.png").resolve())
                gold_prog_path = str((sdir / "gold_ref" / "program.json").resolve())
                print(f"  [{idx + 1}/{len(downloaded[:target_total])}] cached {sid} ({profile.duration_sec:.0f}s, {profile.bpm:.1f} BPM, {len(profile.chapters)} ch)")
            else:
                profile = analyze_full_song(
                    info["audio_path"],
                    out_dir=sdir,
                    song_id=sid,
                    title=info["title"],
                    max_duration_sec=360.0,
                )
                prof_path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")

                kernel = "innerbloom_arc" if (idx % 2 == 0) else "ferro_mercury_tides"
                gold_prog = build_gold_macro_fluid_program(profile, kernel_name=kernel)
                gold_dir = sdir / "gold_ref"
                gold_res = evaluate_v2_program_locally(
                    gold_prog, profile, out_dir=gold_dir, renderer=renderer
                )
                (gold_dir / "program.json").write_text(gold_prog.model_dump_json(indent=2), encoding="utf-8")
                gold_arc_path = str(Path(gold_res.arc_sheet_png_path or "").resolve())
                gold_prog_path = str((gold_dir / "program.json").resolve())
                print(
                    f"  [{idx + 1}/{len(downloaded[:target_total])}] {sid} | {profile.duration_sec:.0f}s | "
                    f"{profile.bpm:.1f} BPM | {len(profile.chapters)} ch | gold_ok={gold_res.ok} "
                    f"micro={gold_res.telemetry.micro_sync_score if gold_res.telemetry else 0:.2f} "
                    f"macro={gold_res.telemetry.macro_arc_score if gold_res.telemetry else 0:.2f}"
                )

            # Collect positive rendered macro-fluid keyframes from first 4 train songs (never holdout!)
            if idx < 4:
                for ci in range(6):
                    kp = sdir / "gold_ref" / f"chapter_{ci:02d}.png"
                    if kp.exists():
                        dst = pos_dir / f"synth_mf_{idx:02d}_ch{ci:02d}.png"
                        dst.write_bytes(kp.read_bytes())
                        pos_rendered_paths.append(dst)
                        if idx == 0 and len(ref_sheet_frames) < 6:
                            ref_sheet_frames.append(np.array(Image.open(kp).convert("RGB")))
                            ch_role = profile.chapters[min(ci, len(profile.chapters) - 1)].role.upper()
                            ref_sheet_labels.append(f"MOTIF {ci + 1}: {ch_role}")

            records.append(
                {
                    **info,
                    "duration_sec": profile.duration_sec,
                    "bpm": profile.bpm,
                    "num_chapters": len(profile.chapters),
                    "chapter_roles": [c.role for c in profile.chapters],
                    "profile_path": str(prof_path.resolve()),
                    "score_sheet_png": str(Path(profile.score_sheet_png_path or "").resolve()),
                    "representative_clips": profile.representative_clips,
                    "gold_arc_sheet_png": gold_arc_path,
                    "gold_program_json": gold_prog_path,
                }
            )
    finally:
        renderer.release()

    # Build clean CC0/MIT 6-panel Macro-Fluid Prompt Reference Contact Sheet
    ref_sheet_path = out_dir / "macro_fluid_ref_sheet.png"
    if len(ref_sheet_frames) == 6:
        _save_arc_contact_sheet(ref_sheet_frames, ref_sheet_labels, ref_sheet_path)

    # Strict train/holdout split (last n_holdout songs are completely unseen songs & artists)
    actual_holdout = min(n_holdout, max(2, len(records) // 4))
    train_songs = records[:-actual_holdout]
    holdout_songs = records[-actual_holdout:]

    # Build positive & negative Macro-Fluid aesthetic banks
    print("\n[3/4] Computing 2176-d DINOv3+SigLIP2 Macro-Fluid Aesthetic Anchors on Modal GPU...")
    vid_pos_paths = _extract_reference_video_frames(ref_video_path, pos_dir)
    all_pos_paths = vid_pos_paths + pos_rendered_paths[:16]
    neg_paths = _generate_negative_anti_taste_bank(neg_dir)
    print(f"  Positive bank: {len(all_pos_paths)} images ({len(vid_pos_paths)} ref video + {min(16, len(pos_rendered_paths))} rendered)")
    print(f"  Negative anti-taste bank: {len(neg_paths)} images")

    scorer_cls = modal.Cls.from_name("phasenraum-scorer", "NeuralScorer")
    scorer = scorer_cls()
    pos_embs = scorer.embed_images_style.remote([_b64(p) for p in all_pos_paths])
    neg_embs = scorer.embed_images_style.remote([_b64(p) for p in neg_paths])

    anchors_payload = {
        "embed_dim": len(pos_embs[0]),
        "positive_names": [p.name for p in all_pos_paths],
        "negative_names": [p.name for p in neg_paths],
        "positive_bank_vecs": pos_embs,
        "negative_bank_vecs": neg_embs,
    }
    anchors_path = out_dir / "v2_aesthetic_anchors.json"
    anchors_path.write_text(json.dumps(anchors_payload), encoding="utf-8")

    # Sanity-verify Modal scorer separation on gold chapters vs negative anti-taste frames
    sample_gold_kfs = [
        _b64(Path(train_songs[0]["profile_path"]).parent / "gold_ref" / f"chapter_{i:02d}.png")
        for i in range(6)
    ]
    gold_score = scorer.score_v2_macro_fluid.remote(sample_gold_kfs, pos_embs, neg_embs)
    neg_score = scorer.score_v2_macro_fluid.remote([_b64(p) for p in neg_paths[:6]], pos_embs, neg_embs)
    print(f"  Modal v2 scorer check -> GOLD macro_aesthetic={gold_score['macro_aesthetic_score']:.3f} ({gold_score})")
    print(f"  Modal v2 scorer check -> ANTI-TASTE macro_aesthetic={neg_score['macro_aesthetic_score']:.3f} ({neg_score})")

    # Sanity-verify Modal SandboxWorker.evaluate_v2_program
    print("\n[4/4] Verifying Modal SandboxWorker.evaluate_v2_program on NVIDIA EGL GPU...")
    sandbox_cls = modal.Cls.from_name("phasenraum-sandbox", "SandboxWorker")
    sb = sandbox_cls()
    sample_prof_dict = json.loads(Path(train_songs[0]["profile_path"]).read_text(encoding="utf-8"))
    sample_prog_dict = json.loads(Path(train_songs[0]["gold_program_json"]).read_text(encoding="utf-8"))
    sb_out = sb.evaluate_v2_program.remote(sample_prog_dict, sample_prof_dict, return_media=False)
    print(
        f"  Modal v2 sandbox check -> ok={sb_out['result']['ok']} | "
        f"gpu={sb_out['gl_renderer']} | {sb_out['result']['diagnostics_text']}"
    )

    manifest = {
        "dataset_version": "phasenraum_v2_full_song_macro_fluid",
        "macro_fluid_ref_sheet_png": str(ref_sheet_path.resolve()),
        "aesthetic_anchors_json": str(anchors_path.resolve()),
        "n_train": len(train_songs),
        "n_holdout": len(holdout_songs),
        "train_songs": train_songs,
        "holdout_songs": holdout_songs,
        "modal_verification": {
            "gold_macro_aesthetic": gold_score,
            "neg_macro_aesthetic": neg_score,
            "sandbox_ok": sb_out["result"]["ok"],
            "sandbox_gpu": sb_out["gl_renderer"],
        },
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDONE! Saved manifest to {manifest_path} ({len(train_songs)} train, {len(holdout_songs)} strict holdout)")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PHASENRAUM v2 full-song dataset + aesthetic anchors")
    parser.add_argument("--out-dir", type=str, default="data/v2_dataset")
    parser.add_argument("--n-train", type=int, default=12)
    parser.add_argument("--n-holdout", type=int, default=4)
    args = parser.parse_args()
    build_v2_dataset(Path(args.out_dir), n_train=args.n_train, n_holdout=args.n_holdout)


if __name__ == "__main__":
    main()
