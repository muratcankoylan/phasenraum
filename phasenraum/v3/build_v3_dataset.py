"""Build PHASENRAUM v3 multi-genre permissive CC song corpus & 100% clean non-circular CC0 visual anchor bank.

Zero copyrighted video frames. Zero self-rendered shader gold anchors inside DINOv3+SigLIP2 targets.
Strict disjoint-artist partitioning between train and holdout across 7 genres.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from phasenraum.tracking import load_project_env
from phasenraum.v3.audio_analyzer import analyze_v3_song
from phasenraum.v3.gold_baselines import build_v3_gold_baseline
from phasenraum.v3.schema import V3SongProfile
from phasenraum.v3.styles import (
    V3_ALL_STYLE_IDS,
    V3_CLAP_TIMBRE_PROMPTS,
    V3_HOLDOUT_STYLE_IDS,
    V3_STYLES,
    V3_TRAIN_STYLE_IDS,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
V3_DATA_DIR = REPO_ROOT / "data" / "v3_dataset"
USER_AGENT = "PhasenraumResearch/3.0 (https://github.com/muratcankoylan/phasenraum; open-science-cc0-ingest)"

# Curated Openverse CC0 / Public Domain photography & scientific imagery queries per visual style.
# ZERO shaders, ZERO copyrighted media — 100% redistributable CC0 / PDM visual references.
STYLE_CC0_QUERIES: dict[str, list[str]] = {
    "macro_fluid_mineral": [
        "lava obsidian rock",
        "oil droplet water",
        "ferrofluid",
        "black lava flow",
        "fluid ink water",
        "volcanic basalt texture",
        "agate mineral dark",
        "liquid mercury metal",
        "oil slick dark",
    ],
    "brutalist_raymarch_arch": [
        "brutalist concrete",
        "concrete corridor",
        "concrete tunnel",
        "brutalist architecture",
        "concrete shadow",
        "concrete ceiling",
        "concrete interior",
        "concrete bridge underside",
    ],
    "volumetric_laser_haze": [
        "laser beam",
        "laser light",
        "stage spotlight",
        "concert lighting",
        "laser laboratory dark",
        "light rays fog",
        "spotlight dark",
        "argon laser beam",
    ],
    "reaction_diffusion_bio": [
        "brain coral",
        "diploria coral",
        "bioluminescent jellyfish",
        "sea anemone dark",
        "slime mold",
        "turing pattern",
        "reaction diffusion",
    ],
    "lidar_topography_grid": [
        "lidar terrain",
        "lidar elevation",
        "usgs lidar",
        "digital elevation model",
        "shaded relief terrain",
        "topographic contour",
        "radar terrain",
        "bathymetry grid",
    ],
    "analog_oscilloscope_crt": [
        "oscilloscope waveform",
        "lissajous oscilloscope",
        "oscilloscope trace",
        "oscilloscope screen",
        "sine wave oscilloscope",
        "cathode ray tube waveform",
        "radar scope screen",
    ],
}

# Multi-genre permissive CC-BY / CC-BY-SA / CC0 Internet Archive queries (strictly music only; zero NC/ND, zero audiobooks).
GENRE_IA_QUERIES: dict[str, list[str]] = {
    "techno": [
        '(techno OR "minimal techno" OR "dub techno" OR "acid techno" OR electro)',
    ],
    "ambient": [
        '(ambient OR drone OR "dark ambient" OR electroacoustic)',
    ],
    "idm": [
        '(idm OR glitch OR "experimental electronic" OR braindance OR modular)',
    ],
    "dnb": [
        '("drum and bass" OR jungle OR breakbeat OR dnb OR neurofunk)',
    ],
    "orchestral": [
        '(classical OR symphony OR piano OR cello OR orchestra OR violin)',
    ],
    "jazz": [
        '(jazz OR saxophone OR "nu jazz" OR quartet OR swing)',
    ],
    "hiphop": [
        '("hip hop" OR "hip-hop" OR "trip hop" OR downtempo OR "boom bap" OR beats)',
    ],
}


def _http_get_json(url: str, timeout: int = 25) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _http_get_bytes(url: str, timeout: int = 35, max_bytes: int = 35 * 1024 * 1024) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("Remote file exceeded max_bytes")
    return data


def _is_permissive_cc_license(url: str) -> tuple[bool, str]:
    low = (url or "").strip().lower()
    if not low:
        return False, ""
    if "nc" in re.split(r"[/\-_.\s]+", low) or "nd" in re.split(r"[/\-_.\s]+", low):
        return False, ""
    if "by-nc" in low or "by-nd" in low or "nc-sa" in low or "nc-nd" in low:
        return False, ""
    if "publicdomain/zero" in low or "/cc0/" in low or "publicdomain/mark" in low:
        return True, "CC0"
    if "creativecommons.org/licenses/by-sa/" in low:
        return True, "CC-BY-SA"
    if "creativecommons.org/licenses/by/" in low:
        return True, "CC-BY"
    return False, ""


def _norm_artist(raw: Any) -> str:
    if isinstance(raw, list):
        raw = raw[0] if raw else ""
    s = re.sub(r"[^a-z0-9]+", "_", str(raw or "unknown").lower()).strip("_")
    return s or "unknown"


def _slug(s: str, max_len: int = 44) -> str:
    out = re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
    return (out[:max_len] or "item").strip("_")


# ---------------------------------------------------------------------------
# PART A: 100% CLEAN CC0 / PDM MULTI-STYLE VISUAL REFERENCE BANK
# ---------------------------------------------------------------------------


def _generate_anti_taste_negatives(neg_dir: Path) -> list[Path]:
    """Generate 16 deterministic non-copyrighted anti-taste failure modes."""
    neg_dir.mkdir(parents=True, exist_ok=True)
    h, w = 256, 384
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / w
    v = yy / h
    rng = np.random.default_rng(42)

    specs: list[tuple[str, np.ndarray]] = [
        ("neg_solid_black", np.zeros((h, w, 3), dtype=np.float32)),
        ("neg_solid_white", np.ones((h, w, 3), dtype=np.float32)),
        ("neg_solid_gray", np.full((h, w, 3), 0.55, dtype=np.float32)),
        ("neg_washed_beige", np.tile(np.array([[[0.78, 0.74, 0.68]]], dtype=np.float32), (h, w, 1))),
        ("neg_washed_cyan_fog", np.tile(np.array([[[0.62, 0.72, 0.76]]], dtype=np.float32), (h, w, 1))),
        ("neg_tv_static", rng.uniform(0.0, 1.0, (h, w, 3)).astype(np.float32)),
        ("neg_flat_rainbow_h", np.stack([0.5 + 0.5 * np.sin(u * 18.0), 0.5 + 0.5 * np.sin(u * 18.0 + 2.1), 0.5 + 0.5 * np.sin(u * 18.0 + 4.2)], axis=-1)),
        ("neg_flat_rainbow_diag", np.stack([0.5 + 0.5 * np.sin((u + v) * 24.0), 0.5 + 0.5 * np.sin((u + v) * 24.0 + 2.0), 0.5 + 0.5 * np.sin((u + v) * 24.0 + 4.0)], axis=-1)),
        ("neg_checkerboard", np.repeat((((((xx // 24) + (yy // 24)) % 2) > 0).astype(np.float32))[:, :, None], 3, axis=2)),
        ("neg_harsh_stripes", np.repeat(((np.sin(u * 55.0) > 0).astype(np.float32))[:, :, None], 3, axis=2)),
        ("neg_magenta_lime_blob", np.stack([0.85 * ((u - 0.5) ** 2 + (v - 0.5) ** 2 < 0.14), 0.85 * ((u - 0.5) ** 2 + (v - 0.5) ** 2 >= 0.14), np.full((h, w), 0.5)], axis=-1)),
        ("neg_clipart_circles", np.zeros((h, w, 3), dtype=np.float32)),
        ("neg_muddy_brown", np.tile(np.array([[[0.46, 0.42, 0.36]]], dtype=np.float32), (h, w, 1)) + 0.04 * rng.standard_normal((h, w, 3)).astype(np.float32)),
        ("neg_flat_gradient", np.stack([u, v, 1.0 - u], axis=-1)),
        ("neg_overexposed_bloom", np.clip(0.82 + 0.25 * np.sin(u * 6.0)[:, :, None] * np.ones((1, 1, 3)), 0.0, 1.0).astype(np.float32)),
        ("neg_pixel_blocks", np.repeat(np.repeat(rng.uniform(0.1, 0.9, (16, 24, 3)).astype(np.float32), 16, axis=0), 16, axis=1)),
    ]

    paths: list[Path] = []
    for name, arr in specs:
        p = neg_dir / f"{name}.png"
        if name == "neg_clipart_circles":
            im = Image.new("RGB", (w, h), (225, 225, 225))
            dr = ImageDraw.Draw(im)
            dr.ellipse((40, 40, 160, 160), fill=(255, 0, 0), outline=(0, 0, 255), width=4)
            dr.rectangle((200, 60, 340, 200), fill=(0, 255, 0), outline=(255, 255, 0), width=4)
            im.save(p)
        else:
            Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8)).save(p)
        paths.append(p)
    return paths


def _check_cc0_image_quality(im: Image.Image, style_id: str) -> tuple[bool, dict[str, float]]:
    w, h = im.size
    if w < 220 or h < 180:
        return False, {}
    aspect = w / max(1, h)
    if aspect < 0.45 or aspect > 2.8:
        return False, {}
    arr = np.asarray(im.convert("RGB").resize((256, 160)), dtype=np.float32) / 255.0
    luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    p10 = float(np.percentile(luma, 10))
    p90 = float(np.percentile(luma, 90))
    mean_l = float(np.mean(luma))
    std_l = float(np.std(luma))
    # Reject white-background documents, pure black frames, or low-contrast flat slabs
    max_mean = 0.72 if style_id in ("lidar_topography_grid", "brutalist_raymarch_arch") else 0.62
    max_p10 = 0.42 if style_id in ("lidar_topography_grid", "brutalist_raymarch_arch") else 0.34
    if mean_l > max_mean or mean_l < 0.03 or p10 > max_p10 or std_l < 0.055 or (p90 - p10) < 0.14:
        return False, {"mean_l": mean_l, "p10": p10, "std_l": std_l}
    return True, {"mean_l": round(mean_l, 3), "p10": round(p10, 3), "std_l": round(std_l, 3)}


def _fetch_openverse_cc0(query: str, page_size: int = 20) -> list[dict[str, Any]]:
    url = (
        "https://api.openverse.org/v1/images/?"
        + urllib.parse.urlencode({"q": query, "license": "cc0,pdm", "page_size": page_size})
    )
    try:
        data = _http_get_json(url, timeout=20)
        return list(data.get("results", []))
    except Exception:
        return []


def _fetch_wikimedia_cc0(query: str, limit: int = 50) -> list[dict[str, Any]]:
    url = (
        "https://commons.wikimedia.org/w/api.php?"
        + urllib.parse.urlencode(
            {
                "action": "query",
                "generator": "search",
                "gsrsearch": f"filetype:bitmap {query}",
                "gsrnamespace": "6",
                "gsrlimit": str(limit),
                "prop": "imageinfo",
                "iiprop": "url|extmetadata|size|mime",
                "iiurlwidth": "640",
                "format": "json",
            }
        )
    )
    try:
        data = _http_get_json(url, timeout=20)
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for page in (data.get("query", {}).get("pages", {}) or {}).values():
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        ii = infos[0]
        meta = ii.get("extmetadata") or {}
        lic = str((meta.get("LicenseShortName") or {}).get("value", "")).lower()
        # Strict 100% CC0 / Public Domain (includes PD-USGov NASA/USGS, PD-self, CC0 1.0)
        is_pd_cc0 = (
            "cc0" in lic
            or "cc-zero" in lic
            or "public domain" in lic
            or lic.startswith("pd")
            or " pd" in lic
            or "pd-" in lic
        )
        if not is_pd_cc0:
            continue
        img_url = ii.get("thumburl") or ii.get("url")
        if not img_url:
            continue
        out.append(
            {
                "url": img_url,
                "license": "cc0" if ("cc0" in lic or "zero" in lic) else "pdm",
                "creator": re.sub(r"<[^>]+>", "", str((meta.get("Artist") or {}).get("value", "wikimedia")))[:80],
                "title": str(page.get("title", "")).replace("File:", "")[:120],
                "source": "wikimedia_commons",
            }
        )
    return out


def build_clean_cc0_style_bank(per_style: int = 8, use_modal: bool = True, rebuild: bool = False) -> dict[str, Any]:
    """Download 100% clean CC0/PDM visual references per style, SigLIP2-curate top-K, encode DINOv3+SigLIP2."""
    bank_dir = V3_DATA_DIR / "cc0_style_bank"
    bank_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = bank_dir / "manifest.json"

    scorer = None
    if use_modal:
        import modal

        scorer = modal.Cls.from_name("phasenraum-scorer", "NeuralScorer")()

    seen_hashes: set[str] = set()
    manifest: dict[str, Any] = {"styles": {}, "negatives": []}

    extra_neg_prompts = [
        "a portrait photo of a human person standing outdoors",
        "a green electronic circuit board motherboard PCB hardware",
        "a vintage framed picture gallery wall or old calligraphy page",
        "an insect bug beetle closeup or statue under bright blue sky",
    ]

    for style_id in V3_ALL_STYLE_IDS:
        sdir = bank_dir / style_id
        sdir.mkdir(parents=True, exist_ok=True)
        entries: list[dict[str, Any]] = []

        existing_meta = sdir / "items.json"
        if existing_meta.exists() and not rebuild:
            try:
                prev = json.loads(existing_meta.read_text())
                for item in prev:
                    if Path(item["path"]).exists():
                        seen_hashes.add(item["sha256"])
                        entries.append(item)
            except Exception:
                pass

        if len(entries) < per_style or rebuild:
            # Clear stale files when rebuilding
            if rebuild:
                for p in sdir.glob("*.png"):
                    p.unlink(missing_ok=True)
                entries = []

            candidates: list[dict[str, Any]] = []
            seen_urls: set[str] = set()
            # Primary: Wikimedia Commons (no anonymous burst limit, huge NASA/USGS/CC0/PD archives)
            for q in STYLE_CC0_QUERIES[style_id]:
                for r in _fetch_wikimedia_cc0(q, limit=45):
                    if r["url"] in seen_urls:
                        continue
                    seen_urls.add(r["url"])
                    r["query"] = q
                    r["fallback_url"] = ""
                    candidates.append(r)
            # Secondary: Openverse CC0/PDM (only 2 top queries per style to stay comfortably inside rate limits)
            for q in STYLE_CC0_QUERIES[style_id][:2]:
                for r in _fetch_openverse_cc0(q, page_size=20):
                    lic = str(r.get("license", "")).lower()
                    if lic not in ("cc0", "pdm"):
                        continue
                    img_url = r.get("thumbnail") or r.get("url")
                    if img_url and img_url not in seen_urls:
                        seen_urls.add(img_url)
                        candidates.append(
                            {
                                "url": img_url,
                                "fallback_url": r.get("url") or "",
                                "foreign_landing_url": r.get("foreign_landing_url", ""),
                                "license": lic,
                                "creator": str(r.get("creator") or "unknown")[:80],
                                "title": str(r.get("title") or "")[:120],
                                "source": f"openverse:{r.get('source', 'unknown')}",
                                "query": q,
                            }
                        )
                time.sleep(0.35)

            # Download up to ~38 clean, valid candidate images first, then SigLIP2 re-rank to keep top `per_style`!
            pool: list[tuple[dict[str, Any], bytes, str, dict[str, float]]] = []
            local_hashes: set[str] = set(seen_hashes)

            def _fetch_cand(cand: dict[str, Any]):
                for u in (cand["url"], cand.get("fallback_url", "")):
                    if not u:
                        continue
                    try:
                        raw = _http_get_bytes(u, timeout=14, max_bytes=12 * 1024 * 1024)
                        sha = hashlib.sha256(raw).hexdigest()[:16]
                        with Image.open(io.BytesIO(raw)) as im_raw:
                            im = im_raw.convert("RGB")
                            ok, stats = _check_cc0_image_quality(im, style_id)
                            if not ok:
                                return None
                            w, h = im.size
                            tgt_aspect = 384.0 / 216.0
                            if w / h > tgt_aspect:
                                nw = int(h * tgt_aspect)
                                left = (w - nw) // 2
                                im = im.crop((left, 0, left + nw, h))
                            else:
                                nh = int(w / tgt_aspect)
                                top = (h - nh) // 2
                                im = im.crop((0, top, w, top + nh))
                            im = im.resize((384, 216), Image.Resampling.LANCZOS)
                            buf = io.BytesIO()
                            im.save(buf, format="PNG")
                            return (cand, buf.getvalue(), sha, stats)
                    except Exception:
                        continue
                return None

            with ThreadPoolExecutor(max_workers=10) as ex:
                futs = [ex.submit(_fetch_cand, c) for c in candidates[:160]]
                for fut in as_completed(futs):
                    res = fut.result()
                    if res is None:
                        continue
                    cand, png_bytes, sha, stats = res
                    if sha in local_hashes:
                        continue
                    local_hashes.add(sha)
                    pool.append((cand, png_bytes, sha, stats))
                    if len(pool) >= 60:
                        break

            # Semantic curation + visual deduplication via SigLIP 2 + DINOv3!
            spec = V3_STYLES[style_id]
            pos_prompts = list(spec.siglip_pos_prompts)
            neg_prompts = list(spec.siglip_neg_prompts) + extra_neg_prompts
            if pool and scorer is not None:
                b64s = [base64.b64encode(p[1]).decode("ascii") for p in pool]
                scores: list[float] = []
                cand_embs: list[list[float]] = []
                for start in range(0, len(b64s), 24):
                    chunk = b64s[start : start + 24]
                    scores.extend(scorer.rank_images_by_text.remote(chunk, pos_prompts, neg_prompts))
                    cand_embs.extend(scorer.embed_images_style.remote(chunk))
                ranked = sorted(zip(scores, cand_embs, pool), key=lambda x: x[0], reverse=True)
            else:
                ranked = [(0.0, None, p) for p in pool]

            # Greedy visually diverse top-K selection (skip near-duplicate crops with cos >= 0.87)
            selected: list[tuple[float, tuple[dict[str, Any], bytes, str, dict[str, float]]]] = []
            kept_embs: list[np.ndarray] = []
            for sig_score, emb, item in ranked:
                if len(selected) >= per_style:
                    break
                if emb is not None and kept_embs:
                    ev = np.asarray(emb, dtype=np.float32)
                    if max(float(np.dot(ev, ke)) for ke in kept_embs) >= 0.87:
                        continue
                    kept_embs.append(ev)
                elif emb is not None:
                    kept_embs.append(np.asarray(emb, dtype=np.float32))
                selected.append((sig_score, item))

            entries = []
            for rank_idx, (sig_score, (cand, png_bytes, sha, stats)) in enumerate(selected):
                out_p = sdir / f"{style_id}_{rank_idx:02d}_{sha}.png"
                out_p.write_bytes(png_bytes)
                seen_hashes.add(sha)
                entries.append(
                    {
                        "path": str(out_p),
                        "sha256": sha,
                        "license": cand["license"].upper(),
                        "source": cand["source"],
                        "url": cand["url"],
                        "creator": cand["creator"],
                        "title": cand["title"],
                        "siglip_curation_margin": sig_score,
                        "stats": stats,
                    }
                )
            existing_meta.write_text(json.dumps(entries, indent=2))

        manifest["styles"][style_id] = entries
        top_m = entries[0].get("siglip_curation_margin", 0.0) if entries else 0.0
        bot_m = entries[-1].get("siglip_curation_margin", 0.0) if entries else 0.0
        print(
            f"  [CC0 Bank] {style_id:24s}: {len(entries)}/{per_style} curated CC0/PDM images "
            f"(SigLIP margin {bot_m:+.3f}..{top_m:+.3f})"
        )

    # Anti-taste failure bank
    neg_paths = _generate_anti_taste_negatives(bank_dir / "negatives")
    manifest["negatives"] = [str(p) for p in neg_paths]

    # Visual audit contact sheet (6 rows x per_style cols)
    tw, th = 224, 126
    sheet = Image.new("RGB", (per_style * tw, len(V3_ALL_STYLE_IDS) * (th + 20)), (10, 12, 16))
    dr = ImageDraw.Draw(sheet)
    for r_idx, style_id in enumerate(V3_ALL_STYLE_IDS):
        y0 = r_idx * (th + 20)
        tag = "TRAIN" if style_id in V3_TRAIN_STYLE_IDS else "HOLDOUT (ZERO-SHOT)"
        dr.text((8, y0 + 3), f"{style_id} [{tag}] — 100% CC0/PDM Photography & Scientific Imagery", fill=(215, 225, 240))
        for c_idx, item in enumerate(manifest["styles"][style_id][:per_style]):
            with Image.open(item["path"]) as im:
                sheet.paste(im.convert("RGB").resize((tw - 4, th - 4)), (c_idx * tw + 2, y0 + 20))
    audit_path = bank_dir / "style_bank_audit.png"
    sheet.save(audit_path)
    manifest["audit_sheet"] = str(audit_path)
    manifest_path.write_text(json.dumps(manifest, indent=2))

    # Encode all CC0 anchors + negatives via Modal GPU (or local fallback)
    all_imgs_b64: list[str] = []
    index_map: list[tuple[str, int]] = []
    for style_id in V3_ALL_STYLE_IDS:
        for i, item in enumerate(manifest["styles"][style_id]):
            all_imgs_b64.append(base64.b64encode(Path(item["path"]).read_bytes()).decode("ascii"))
            index_map.append((style_id, i))
    for i, npth in enumerate(neg_paths):
        all_imgs_b64.append(base64.b64encode(npth.read_bytes()).decode("ascii"))
        index_map.append(("__neg__", i))

    print(f"Encoding {len(all_imgs_b64)} CC0/PDM + negative anchors via DINOv3+SigLIP2...")
    if use_modal:
        import modal

        scorer = modal.Cls.from_name("phasenraum-scorer", "NeuralScorer")()
        # Batch in chunks of 32 for safe payload sizing
        vecs: list[list[float]] = []
        for start in range(0, len(all_imgs_b64), 32):
            vecs.extend(scorer.embed_images_style.remote(all_imgs_b64[start : start + 32]))
    else:
        from phasenraum.v3.local_scorer import LocalV3NeuralScorer

        local_s = LocalV3NeuralScorer(load_clap=False)
        vecs = local_s.embed_images_style(all_imgs_b64)

    style_vecs: dict[str, list[list[float]]] = {s: [] for s in V3_ALL_STYLE_IDS}
    neg_vecs: list[list[float]] = []
    for (key, _), vec in zip(index_map, vecs):
        if key == "__neg__":
            neg_vecs.append(vec)
        else:
            style_vecs[key].append(vec)

    def _centroid(vs: list[list[float]]) -> list[float]:
        arr = np.asarray(vs, dtype=np.float32).mean(axis=0)
        arr = arr / max(1e-8, float(np.linalg.norm(arr)))
        return arr.tolist()

    # STRICT SPLIT: anchors_train.json contains ONLY the 4 V3_TRAIN_STYLE_IDS!
    train_anchors = {
        "schema": "phasenraum_v3_anchors_v1",
        "license_guarantee": "100% CC0/PDM photography + synthetic anti-taste negatives; ZERO gold shaders, ZERO copyrighted frames",
        "style_ids": list(V3_TRAIN_STYLE_IDS),
        "style_pos_vecs": {s: style_vecs[s] for s in V3_TRAIN_STYLE_IDS},
        "style_centroids": {s: _centroid(style_vecs[s]) for s in V3_TRAIN_STYLE_IDS},
        "neg_bank_vecs": neg_vecs,
    }
    eval_anchors = {
        "schema": "phasenraum_v3_anchors_v1",
        "license_guarantee": "100% CC0/PDM photography + synthetic anti-taste negatives; ZERO gold shaders, ZERO copyrighted frames",
        "style_ids": list(V3_ALL_STYLE_IDS),
        "train_style_ids": list(V3_TRAIN_STYLE_IDS),
        "holdout_style_ids": list(V3_HOLDOUT_STYLE_IDS),
        "style_pos_vecs": {s: style_vecs[s] for s in V3_ALL_STYLE_IDS},
        "style_centroids": {s: _centroid(style_vecs[s]) for s in V3_ALL_STYLE_IDS},
        "neg_bank_vecs": neg_vecs,
    }
    (V3_DATA_DIR / "anchors_train.json").write_text(json.dumps(train_anchors))
    (V3_DATA_DIR / "anchors_eval.json").write_text(json.dumps(eval_anchors))
    print(f"Saved clean anchors_train.json ({len(V3_TRAIN_STYLE_IDS)} styles) & anchors_eval.json ({len(V3_ALL_STYLE_IDS)} styles)")
    return manifest


# ---------------------------------------------------------------------------
# PART B: SCALED MULTI-GENRE PERMISSIVE CC SONG CORPUS (DISJOINT ARTISTS)
# ---------------------------------------------------------------------------


def _search_ia_genre_items(genre: str, max_items: int = 160) -> list[dict[str, Any]]:
    """Query Internet Archive for strictly music permissive CC-BY/CC-BY-SA/CC0 audio items."""
    seen_ids: set[str] = set()
    docs: list[dict[str, Any]] = []
    base = (
        "collection:(audio_music OR netlabels) AND -collection:librivoxaudio "
        "AND -subject:audiobook AND -subject:podcast AND -subject:speech AND -subject:lecture "
        "AND mediatype:audio AND licenseurl:(*creativecommons.org* OR *publicdomain*) "
        "AND -licenseurl:*nc* AND -licenseurl:*nd*"
    )
    for q_clause in GENRE_IA_QUERIES[genre]:
        if len(docs) >= max_items:
            break
        full_q = f"{base} AND {q_clause}"
        params = {
            "q": full_q,
            "fl[]": ["identifier", "title", "creator", "licenseurl", "downloads"],
            "sort[]": "downloads desc",
            "rows": "200",
            "page": "1",
            "output": "json",
        }
        url = "https://archive.org/advancedsearch.php?" + urllib.parse.urlencode(params, doseq=True)
        try:
            res = _http_get_json(url, timeout=25)
            for doc in res.get("response", {}).get("docs", []):
                ident = str(doc.get("identifier", ""))
                if not ident or ident in seen_ids:
                    continue
                ok_lic, lic_tag = _is_permissive_cc_license(str(doc.get("licenseurl", "")))
                if not ok_lic:
                    continue
                seen_ids.add(ident)
                doc["license_tag"] = lic_tag
                doc["genre"] = genre
                docs.append(doc)
        except Exception:
            continue
        time.sleep(0.15)
    return docs[:max_items]


def _download_one_ia_track(doc: dict[str, Any], raw_dir: Path) -> dict[str, Any] | None:
    """Inspect an IA item's metadata, pick ONE verified 90-480s MP3/OGG track, and download it."""
    ident = doc["identifier"]
    genre = doc["genre"]
    try:
        meta = _http_get_json(f"https://archive.org/metadata/{urllib.parse.quote(ident)}", timeout=20)
    except Exception:
        return None
    md = meta.get("metadata") or {}
    ok_lic, lic_tag = _is_permissive_cc_license(str(md.get("licenseurl") or doc.get("licenseurl", "")))
    if not ok_lic:
        return None

    files = meta.get("files") or []
    best_file = None
    for f in files:
        name = str(f.get("name", ""))
        low = name.lower()
        if not (low.endswith(".mp3") or low.endswith(".ogg")):
            continue
        if low.endswith("_vbr.mp3") and best_file is not None:
            continue
        size = int(f.get("size") or 0)
        if size < 700_000 or size > 24_000_000:
            continue
        # Parse duration if listed
        dur_str = str(f.get("length", ""))
        dur_sec = None
        if ":" in dur_str:
            parts = dur_str.split(":")
            try:
                if len(parts) == 2:
                    dur_sec = float(parts[0]) * 60 + float(parts[1])
                elif len(parts) == 3:
                    dur_sec = float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
            except ValueError:
                pass
        elif dur_str:
            try:
                dur_sec = float(dur_str)
            except ValueError:
                pass
        if dur_sec is not None and not (95.0 <= dur_sec <= 440.0):
            continue
        best_file = f
        if low.endswith(".mp3"):
            break

    if best_file is None:
        return None

    fname = str(best_file["name"])
    ext = Path(fname).suffix.lower()
    artist = str(md.get("creator") or doc.get("creator") or ident)
    if isinstance(md.get("creator"), list):
        artist = str(md["creator"][0])
    title = str(best_file.get("title") or md.get("title") or Path(fname).stem)
    if isinstance(title, list):
        title = str(title[0])

    song_id = f"{genre}_{_slug(ident, 24)}_{hashlib.sha1(fname.encode()).hexdigest()[:6]}"
    gdir = raw_dir / genre
    gdir.mkdir(parents=True, exist_ok=True)
    out_audio = gdir / f"{song_id}{ext}"

    if not out_audio.exists() or out_audio.stat().st_size < 500_000:
        dl_url = f"https://archive.org/download/{urllib.parse.quote(ident)}/{urllib.parse.quote(fname)}"
        try:
            raw = _http_get_bytes(dl_url, timeout=45, max_bytes=26 * 1024 * 1024)
            out_audio.write_bytes(raw)
        except Exception:
            return None

    return {
        "song_id": song_id,
        "genre": genre,
        "title": title[:120],
        "artist": artist[:100],
        "artist_norm": _norm_artist(artist),
        "license": lic_tag,
        "license_url": str(md.get("licenseurl") or doc.get("licenseurl", "")),
        "ia_identifier": ident,
        "audio_path": str(out_audio),
    }


def _has_verified_song_artifacts(prof: V3SongProfile, sdir: Path, *, require_clips: bool = False) -> bool:
    """Check score sheet and optional audio slices using actual paths emitted by `analyze_v3_song`."""
    sheet_candidates = [
        Path(prof.score_sheet_png_path) if prof.score_sheet_png_path else None,
        sdir / f"{prof.song_id}_score_sheet.png",
        sdir / "score_sheet.png",
    ]
    if not any(p is not None and p.exists() for p in sheet_candidates):
        return False
    if require_clips:
        clip_candidates = [Path(p) for p in (prof.representative_clips or {}).values() if p]
        clip_candidates.extend(
            [
                sdir / "slices" / f"{prof.song_id}_drop.wav",
                sdir / "clip_drop.wav",
            ]
        )
        if not any(p.exists() for p in clip_candidates):
            return False
    return True


def _analyze_one_track(item: dict[str, Any], songs_dir: Path) -> dict[str, Any] | None:
    sdir = songs_dir / item["song_id"]
    prof_path = sdir / "profile.json"
    if prof_path.exists():
        try:
            prof = V3SongProfile.model_validate_json(prof_path.read_text())
            if 85.0 <= prof.duration_sec <= 480.0 and _has_verified_song_artifacts(prof, sdir, require_clips=True):
                return {**item, "profile_path": str(prof_path), "duration_sec": prof.duration_sec, "bpm": prof.bpm}
        except Exception:
            pass
    try:
        prof = analyze_v3_song(
            item["audio_path"],
            out_dir=sdir,
            song_id=item["song_id"],
            title=item["title"],
            artist=item["artist"],
            genre=item["genre"],
            license_str=item["license"],
            source_url=f"https://archive.org/details/{item['ia_identifier']}",
            fps=10.0,
        )
        if not (85.0 <= prof.duration_sec <= 480.0):
            return None
        prof_path.write_text(prof.model_dump_json(indent=2))
        return {**item, "profile_path": str(prof_path), "duration_sec": prof.duration_sec, "bpm": prof.bpm}
    except Exception:
        return None


def build_multi_genre_corpus(
    per_genre_target: int = 22,
    holdout_per_genre: int = 6,
    use_modal: bool = True,
) -> dict[str, Any]:
    """Ingest ~150 permissive CC tracks across 7 genres with strict disjoint artists + CLAP timbres."""
    raw_dir = V3_DATA_DIR / "raw_audio"
    songs_dir = V3_DATA_DIR / "songs"
    songs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = V3_DATA_DIR / "corpus_manifest.json"

    all_tracks: list[dict[str, Any]] = []
    artist_counts: dict[str, int] = {}
    global_seen_ids: set[str] = set()

    for genre in GENRE_IA_QUERIES:
        existing_in_genre: list[dict[str, Any]] = []
        # Reuse any verified songs already analyzed on disk under data/v3_dataset/songs/<genre>_*/profile.json
        for p_path in sorted(songs_dir.glob(f"{genre}_*/profile.json")):
            try:
                prof = V3SongProfile.model_validate_json(p_path.read_text())
                if not (85.0 <= prof.duration_sec <= 480.0):
                    continue
                if not _has_verified_song_artifacts(prof, p_path.parent, require_clips=False):
                    continue
                an = _norm_artist(prof.artist)
                ident = prof.source_url.rstrip("/").split("/")[-1] if prof.source_url else prof.song_id
                if artist_counts.get(an, 0) >= 2 or ident in global_seen_ids:
                    continue
                artist_counts[an] = artist_counts.get(an, 0) + 1
                global_seen_ids.add(ident)
                existing_in_genre.append(
                    {
                        "song_id": prof.song_id,
                        "genre": prof.genre,
                        "title": prof.title,
                        "artist": prof.artist,
                        "artist_norm": an,
                        "license": prof.license,
                        "license_url": "",
                        "ia_identifier": ident,
                        "audio_path": prof.audio_path,
                        "profile_path": str(p_path),
                        "duration_sec": prof.duration_sec,
                        "bpm": prof.bpm,
                    }
                )
            except Exception:
                continue

        if len(existing_in_genre) >= per_genre_target:
            all_tracks.extend(existing_in_genre[:per_genre_target])
            print(f"  [Corpus] {genre:12s}: reused {len(existing_in_genre[:per_genre_target])} existing verified tracks", flush=True)
            continue

        print(f"  [Corpus] Searching IA CC-BY/CC0 music for genre='{genre}' (need {per_genre_target})...", flush=True)
        docs = _search_ia_genre_items(genre, max_items=160)
        kept_docs: list[dict[str, Any]] = []
        local_artist_cnt = dict(artist_counts)
        for d in docs:
            if d["identifier"] in global_seen_ids:
                continue
            an = _norm_artist(d.get("creator"))
            if an == "unknown" or local_artist_cnt.get(an, 0) >= 2:
                continue
            local_artist_cnt[an] = local_artist_cnt.get(an, 0) + 1
            kept_docs.append(d)

        # Download & analyze in small crisp chunks of 12 so slow IA mirrors never block early completion!
        analyzed: list[dict[str, Any]] = list(existing_in_genre)
        cursor = 0
        while len(analyzed) < per_genre_target and cursor < len(kept_docs):
            need = per_genre_target - len(analyzed)
            chunk = kept_docs[cursor : cursor + max(10, min(18, need + 6))]
            cursor += len(chunk)

            downloaded: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=10) as ex:
                futs = [ex.submit(_download_one_ia_track, d, raw_dir) for d in chunk]
                for fut in as_completed(futs):
                    res = fut.result()
                    if res is not None:
                        downloaded.append(res)

            with ThreadPoolExecutor(max_workers=6) as ex:
                futs = [ex.submit(_analyze_one_track, item, songs_dir) for item in downloaded]
                for fut in as_completed(futs):
                    rec = fut.result()
                    if rec is None:
                        continue
                    an = rec["artist_norm"]
                    if artist_counts.get(an, 0) >= 2 or rec["ia_identifier"] in global_seen_ids:
                        continue
                    artist_counts[an] = artist_counts.get(an, 0) + 1
                    global_seen_ids.add(rec["ia_identifier"])
                    analyzed.append(rec)
                    if len(analyzed) >= per_genre_target:
                        break
            print(f"    [{genre:10s}] progress: {len(analyzed)}/{per_genre_target} verified tracks (scanned {cursor}/{len(kept_docs)})", flush=True)

        all_tracks.extend(analyzed)
        print(f"  [Corpus] {genre:12s}: DONE {len(analyzed)}/{per_genre_target} verified full-length CC tracks", flush=True)

    # Step 2: Run LAION-CLAP timbre extraction across EVERY track lacking `timbre_tags`
    needs_clap: list[tuple[dict[str, Any], V3SongProfile, dict[str, str]]] = []
    for rec in all_tracks:
        p_path = Path(rec["profile_path"])
        prof = V3SongProfile.model_validate_json(p_path.read_text())
        if prof.timbre_tags and len(prof.timbre_tags) >= 2:
            continue
        wavs_b64: dict[str, str] = {}
        for sec, wp in (prof.representative_clips or {}).items():
            if wp and Path(wp).exists():
                wavs_b64[sec] = base64.b64encode(Path(wp).read_bytes()).decode("ascii")
        if wavs_b64:
            needs_clap.append((rec, prof, wavs_b64))

    if needs_clap:
        print(f"Extracting LAION-CLAP musical timbres for {len(needs_clap)} tracks...")
        if use_modal:
            import modal

            scorer = modal.Cls.from_name("phasenraum-scorer", "NeuralScorer")()
            inputs = [wb for _, _, wb in needs_clap]
            clap_results = list(
                scorer.extract_clap_timbres.map(
                    inputs, kwargs={"timbre_prompts": V3_CLAP_TIMBRE_PROMPTS, "top_k": 6}
                )
            )
        else:
            from phasenraum.v3.local_scorer import LocalV3NeuralScorer

            local_s = LocalV3NeuralScorer(load_clap=True)
            clap_results = [
                local_s.extract_clap_timbres(wb, V3_CLAP_TIMBRE_PROMPTS, top_k=6) for _, _, wb in needs_clap
            ]

        for (rec, prof, _), timbres in zip(needs_clap, clap_results):
            prof.timbre_tags = timbres
            Path(rec["profile_path"]).write_text(prof.model_dump_json(indent=2))
            # Stamp top CLAP timbre descriptors cleanly onto existing score_sheet.png footer in ~10ms (no HPSS re-run)
            if prof.score_sheet_png_path and Path(prof.score_sheet_png_path).exists():
                try:
                    drop_tags = [t[0] for t in (timbres.get("drop") or next(iter(timbres.values()), []))[:4]]
                    if drop_tags:
                        with Image.open(prof.score_sheet_png_path) as im_s:
                            im_copy = im_s.convert("RGB")
                        dr = ImageDraw.Draw(im_copy)
                        dr.rectangle((0, im_copy.height - 18, im_copy.width, im_copy.height), fill=(7, 9, 13))
                        dr.text(
                            (10, im_copy.height - 15),
                            f"LAION-CLAP TIMBRE (DROP): {', '.join(drop_tags)}",
                            fill=(148, 226, 213),
                        )
                        im_copy.save(prof.score_sheet_png_path)
                except Exception:
                    pass

    # Step 3: Strict Disjoint-Artist Train / Holdout Partition balanced across all 7 genres
    by_genre: dict[str, list[dict[str, Any]]] = {g: [] for g in GENRE_IA_QUERIES}
    for rec in all_tracks:
        by_genre.setdefault(rec["genre"], []).append(rec)

    holdout_artists: set[str] = set()
    holdout_ids: set[str] = set()
    for genre, recs in by_genre.items():
        # Group by artist_norm; prefer single-track artists for holdout to maximize artist diversity
        by_art: dict[str, list[dict[str, Any]]] = {}
        for r in recs:
            by_art.setdefault(r["artist_norm"], []).append(r)
        # Deterministic sort by hash of artist_norm
        sorted_arts = sorted(by_art.keys(), key=lambda a: (len(by_art[a]), hashlib.md5(f"{genre}:{a}".encode()).hexdigest()))
        picked_in_genre = 0
        for art in sorted_arts:
            if picked_in_genre >= holdout_per_genre:
                break
            if art in holdout_artists:
                continue
            holdout_artists.add(art)
            for r in by_art[art]:
                holdout_ids.add(r["song_id"])
                picked_in_genre += 1

    train_tracks: list[dict[str, Any]] = []
    holdout_tracks: list[dict[str, Any]] = []
    for rec in all_tracks:
        # Strict artist disjointness enforcement across ALL genres!
        if rec["artist_norm"] in holdout_artists or rec["song_id"] in holdout_ids:
            rec["split"] = "holdout"
            holdout_tracks.append(rec)
        else:
            rec["split"] = "train"
            train_tracks.append(rec)

    train_arts = {r["artist_norm"] for r in train_tracks}
    hold_arts = {r["artist_norm"] for r in holdout_tracks}
    overlap = train_arts & hold_arts
    assert len(overlap) == 0, f"Artist leakage detected: {overlap}"

    manifest = {
        "schema": "phasenraum_v3_corpus_v1",
        "license_policy": "CC0 / CC-BY / CC-BY-SA ONLY (zero NC/ND)",
        "total_tracks": len(all_tracks),
        "train_count": len(train_tracks),
        "holdout_count": len(holdout_tracks),
        "train_unique_artists": len(train_arts),
        "holdout_unique_artists": len(hold_arts),
        "artist_overlap": 0,
        "genre_counts_train": {g: sum(1 for r in train_tracks if r["genre"] == g) for g in GENRE_IA_QUERIES},
        "genre_counts_holdout": {g: sum(1 for r in holdout_tracks if r["genre"] == g) for g in GENRE_IA_QUERIES},
        "tracks": train_tracks + holdout_tracks,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(
        f"Built clean corpus: {len(train_tracks)} train ({len(train_arts)} artists) + "
        f"{len(holdout_tracks)} holdout ({len(hold_arts)} disjoint artists) across {len(GENRE_IA_QUERIES)} genres!"
    )
    print(f"  Train per genre:   {manifest['genre_counts_train']}")
    print(f"  Holdout per genre: {manifest['genre_counts_holdout']}")
    return manifest


# ---------------------------------------------------------------------------
# PART C: PRE-RENDER INDEPENDENT DETERMINISTIC GOLD BASELINE OPPONENTS
# ---------------------------------------------------------------------------


def prerender_gold_opponents(use_modal: bool = True) -> dict[str, Any]:
    """Pre-render deterministic gold_baselines (`arc_sheet.png` + `motion_strip.png`) strictly as judge opponents."""
    manifest = json.loads((V3_DATA_DIR / "corpus_manifest.json").read_text())
    opp_dir = V3_DATA_DIR / "gold_opponents"
    opp_dir.mkdir(parents=True, exist_ok=True)
    index_path = opp_dir / "index.json"
    index: dict[str, Any] = json.loads(index_path.read_text()) if index_path.exists() else {}

    jobs: list[tuple[str, str, dict[str, Any], dict[str, Any], Path]] = []
    for rec in manifest["tracks"]:
        sid = rec["song_id"]
        prof = V3SongProfile.model_validate_json(Path(rec["profile_path"]).read_text())
        # Train songs need only the 4 train styles; holdout songs need ALL 6 styles (including 2 zero-shot holdouts!)
        styles = V3_TRAIN_STYLE_IDS if rec["split"] == "train" else V3_ALL_STYLE_IDS
        for style_id in styles:
            key = f"{sid}__{style_id}"
            out_sub = opp_dir / key
            if (
                key in index
                and (out_sub / "arc_sheet.png").exists()
                and (out_sub / "motion_strip.png").exists()
            ):
                continue
            prog = build_v3_gold_baseline(prof, style_id)
            jobs.append((key, style_id, prog.model_dump(), prof.model_dump(), out_sub))

    if not jobs:
        print(f"All {len(index)} gold baseline opponent sheets already rendered.")
        return index

    print(f"Pre-rendering {len(jobs)} deterministic v3_gold_baselines opponent sheets (arc + motion_strip)...")
    if use_modal:
        import modal

        worker = modal.Cls.from_name("phasenraum-sandbox", "SandboxWorker")()
        # Run in chunks of 80 to keep Modal map super smooth
        for start in range(0, len(jobs), 80):
            chunk = jobs[start : start + 80]
            p_dicts = [j[2] for j in chunk]
            prof_dicts = [j[3] for j in chunk]
            results = list(
                worker.evaluate_v3_program.map(p_dicts, prof_dicts, kwargs={"return_media": True})
            )
            for (key, style_id, _, _, out_sub), payload in zip(chunk, results):
                out_sub.mkdir(parents=True, exist_ok=True)
                res = payload["result"]
                media = payload.get("media") or {}
                if media.get("arc_sheet_b64"):
                    (out_sub / "arc_sheet.png").write_bytes(base64.b64decode(media["arc_sheet_b64"]))
                if media.get("motion_strip_b64"):
                    (out_sub / "motion_strip.png").write_bytes(base64.b64decode(media["motion_strip_b64"]))
                tel = res.get("telemetry") or {}
                index[key] = {
                    "key": key,
                    "style_id": style_id,
                    "ok": bool(res.get("ok")),
                    "micro_sync_score": float(tel.get("micro_sync_score", 0.0)),
                    "macro_arc_score": float(tel.get("macro_arc_score", 0.0)),
                    "continuity_score": float(tel.get("continuity_score", 0.0)),
                    "param_edit_score": float(tel.get("param_edit_score", 0.0)),
                    "arc_sheet_path": str(out_sub / "arc_sheet.png"),
                    "motion_strip_path": str(out_sub / "motion_strip.png"),
                }
            index_path.write_text(json.dumps(index, indent=2))
            print(f"  Rendered {min(start + 80, len(jobs))}/{len(jobs)} gold opponents...")
    else:
        from phasenraum.v3.renderer import V3MultiPassRenderer, evaluate_v3_program_locally
        from phasenraum.v3.schema import V3VisualProgram

        r = V3MultiPassRenderer(width=384, height=216)
        try:
            for key, style_id, p_dict, prof_dict, out_sub in jobs:
                out_sub.mkdir(parents=True, exist_ok=True)
                res = evaluate_v3_program_locally(
                    V3VisualProgram.model_validate(p_dict),
                    V3SongProfile.model_validate(prof_dict),
                    out_dir=out_sub,
                    renderer=r,
                )
                tel = res.telemetry
                index[key] = {
                    "key": key,
                    "style_id": style_id,
                    "ok": res.ok,
                    "micro_sync_score": float(tel.micro_sync_score if tel else 0.0),
                    "macro_arc_score": float(tel.macro_arc_score if tel else 0.0),
                    "continuity_score": float(tel.continuity_score if tel else 0.0),
                    "param_edit_score": float(tel.param_edit_score if tel else 0.0),
                    "arc_sheet_path": res.arc_sheet_png_path,
                    "motion_strip_path": res.motion_strip_png_path,
                }
        finally:
            r.release()
        index_path.write_text(json.dumps(index, indent=2))

    ok_n = sum(1 for v in index.values() if v.get("ok"))
    print(f"Pre-rendered {ok_n}/{len(index)} deterministic gold opponents cleanly (ZERO inclusion in DINOv3+SigLIP2 anchors).")
    return index


def main() -> None:
    load_project_env()
    ap = argparse.ArgumentParser(description="Build PHASENRAUM v3 dataset & clean CC0 multi-style anchor bank.")
    ap.add_argument("--per-style-cc0", type=int, default=8)
    ap.add_argument("--per-genre", type=int, default=20, help="Target tracks per genre (7 genres x 20 = 140 tracks)")
    ap.add_argument("--holdout-per-genre", type=int, default=6, help="Disjoint-artist holdout tracks per genre (42 holdout)")
    ap.add_argument("--skip-bank", action="store_true")
    ap.add_argument("--rebuild-bank", action="store_true")
    ap.add_argument("--skip-corpus", action="store_true")
    ap.add_argument("--skip-opponents", action="store_true")
    ap.add_argument("--local", action="store_true", help="Run DINOv3/SigLIP2/CLAP and ModernGL locally instead of Modal")
    args = ap.parse_args()

    use_modal = not args.local
    if not args.skip_bank:
        build_clean_cc0_style_bank(per_style=args.per_style_cc0, use_modal=use_modal, rebuild=args.rebuild_bank)
    if not args.skip_corpus:
        build_multi_genre_corpus(
            per_genre_target=args.per_genre,
            holdout_per_genre=args.holdout_per_genre,
            use_modal=use_modal,
        )
    if not args.skip_opponents:
        prerender_gold_opponents(use_modal=use_modal)


if __name__ == "__main__":
    main()
