"""Free, zero-API-key underground techno audio ingestion CLI (Internet Archive CC Netlabels + Audius + Local).

Replaces SoundCloud with open, legal, CORS-friendly sources:
1. Internet Archive CC Netlabels (`collection:netlabels` with explicit Creative Commons licenseurl):
   Best source for training datasets (verified CC-BY / CC-BY-SA / CC0 underground dub/minimal/industrial techno).
2. Audius Public REST API (`https://api.audius.co/v1/tracks/search` + `/stream`):
   Zero API key, CORS-enabled live streaming for interactive player + local testing.
3. Local WAV/MP3/FLAC files.

Outputs per clip:
- `<clip_id>.wav`: 6.0s 44.1kHz stereo PCM loop sliced at highest-energy groove window
- `<clip_id>_spec.png`: Log-frequency spectrogram + 4-band envelope PNG for Inkling-2-Mini vision conditioning
- `<clip_id>.json`: `AudioConditioningSpec` acoustic metadata
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from phasenraum.runtime.ingest_soundcloud import ingest_audio_file
from phasenraum.schema import AudioConditioningSpec, TechnoSubgenre
from phasenraum.scorers.dsp_metrics import _read_wav_mono

USER_AGENT = "Phasenraum/0.2 (open-source audio-visual research; https://github.com/phasenraum)"
ARCHIVE_SEARCH_URL = "https://archive.org/advancedsearch.php"
AUDIUS_API_BASE = "https://api.audius.co/v1"
AUDIO_EXTS = (".flac", ".wav", ".mp3", ".ogg", ".m4a")


def _http_get_json(url: str, timeout: float = 30.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_download(url: str, dst: Path, timeout: float = 90.0) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp, dst.open("wb") as f:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)


def _slugify(text: str, max_len: int = 36) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return clean[:max_len] or "track"


def find_active_segment_start(src_audio: Path, duration_sec: float = 6.0) -> float:
    """Scan audio energy via ffmpeg pipe to find a punchy active groove window (avoiding silent intros)."""
    import subprocess

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(src_audio),
        "-t",
        "180",
        "-ar",
        "8000",
        "-ac",
        "1",
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0 or len(proc.stdout) < 8000 * 4 * int(duration_sec):
        return 0.0

    y = np.frombuffer(proc.stdout, dtype=np.float32)
    sr = 8000
    win = int(duration_sec * sr)
    hop = sr  # 1-second stride
    if len(y) <= win:
        return 0.0

    # Skip first 10% and last 10% if track is long enough (> 40s) to stay inside main groove
    start_idx = int(len(y) * 0.15) if len(y) > 40 * sr else 0
    end_idx = int(len(y) * 0.85) - win if len(y) > 40 * sr else len(y) - win
    if end_idx <= start_idx:
        return 0.0

    best_score = -1.0
    best_t = start_idx / sr
    for idx in range(start_idx, end_idx, hop):
        seg = y[idx : idx + win]
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-10))
        # Prefer punchy rhythmic energy (high RMS + variance across 0.25s frames)
        blocks = seg[: (len(seg) // 2000) * 2000].reshape(-1, 2000)
        block_rms = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-10)
        pulse = float(np.std(block_rms) / (np.mean(block_rms) + 1e-6))
        score = rms * (1.0 + 0.5 * pulse)
        if score > best_score:
            best_score = score
            best_t = idx / sr
    return round(best_t, 2)


def search_archive_cc_techno(query: str = "dub techno", rows: int = 10) -> list[dict[str, Any]]:
    """Query Internet Archive `collection:netlabels` for Creative Commons underground techno releases."""
    q = f'collection:netlabels AND mediatype:audio AND licenseurl:*creativecommons.org* AND ({query})'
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
    data = _http_get_json(f"{ARCHIVE_SEARCH_URL}?{params}")
    return data.get("response", {}).get("docs", [])


def ingest_archive_item(
    identifier: str,
    out_dir: Path,
    subgenre: TechnoSubgenre = "berlin_dub",
    clip_id: str | None = None,
    start_sec: float | None = None,
    duration_sec: float = 6.0,
) -> AudioConditioningSpec:
    """Fetch metadata for an Internet Archive CC release, download one audio track, and slice."""
    meta = _http_get_json(f"https://archive.org/metadata/{urllib.parse.quote(identifier)}")
    item_meta = meta.get("metadata", {})
    lic = str(item_meta.get("licenseurl") or item_meta.get("license") or "")
    if "creativecommons.org" not in lic.lower() and "publicdomain" not in lic.lower():
        raise ValueError(f"Archive item '{identifier}' lacks explicit Creative Commons licenseurl: {lic!r}")

    files = meta.get("files", [])
    # Prefer MP3 (fast download, reliable ffmpeg decode) then OGG/FLAC/WAV; avoid tiny samples or huge full DJ mixes
    candidates: list[tuple[int, dict[str, Any]]] = []
    for f in files:
        name = str(f.get("name", ""))
        lower = name.lower()
        if not any(lower.endswith(ext) for ext in AUDIO_EXTS):
            continue
        if "_64kb" in lower or "vbr" in lower and lower.endswith(".m3u"):
            continue
        size = int(f.get("size") or 0)
        if size < 400_000 or size > 60_000_000:
            continue
        ext_rank = 0 if lower.endswith(".mp3") else (1 if lower.endswith(".ogg") else 2)
        candidates.append((ext_rank, f))

    if not candidates:
        raise RuntimeError(f"No suitable audio files found in Internet Archive item '{identifier}'")
    candidates.sort(key=lambda x: (x[0], int(x[1].get("size") or 0)))
    chosen_file = candidates[0][1]["name"]
    dl_url = f"https://archive.org/download/{urllib.parse.quote(identifier)}/{urllib.parse.quote(chosen_file)}"
    cid = clip_id or f"ia_{_slugify(identifier, 28)}"

    with tempfile.TemporaryDirectory(prefix="phasenraum_ia_") as tmp:
        raw_path = Path(tmp) / Path(chosen_file).name
        _http_download(dl_url, raw_path)
        t0 = start_sec if start_sec is not None else find_active_segment_start(raw_path, duration_sec)
        return ingest_audio_file(
            src_audio=raw_path,
            out_dir=out_dir,
            clip_id=cid,
            subgenre=subgenre,
            start_sec=t0,
            duration_sec=duration_sec,
            license_str=lic,
            source_url=f"https://archive.org/details/{identifier}",
        )


def search_audius_techno(query: str = "minimal techno", limit: int = 10) -> list[dict[str, Any]]:
    """Query Audius public REST API (zero API key, CORS-enabled)."""
    params = urllib.parse.urlencode({"query": query, "limit": limit})
    data = _http_get_json(f"{AUDIUS_API_BASE}/tracks/search?{params}")
    return data.get("data", [])


def ingest_audius_track(
    track_id: str,
    out_dir: Path,
    subgenre: TechnoSubgenre = "minimal_techno",
    clip_id: str | None = None,
    start_sec: float | None = None,
    duration_sec: float = 6.0,
) -> AudioConditioningSpec:
    """Download an Audius track stream (public API, zero auth) and extract a 6s groove slice."""
    meta = _http_get_json(f"{AUDIUS_API_BASE}/tracks/{urllib.parse.quote(track_id)}").get("data", {})
    title = str(meta.get("title") or track_id)
    lic = str(meta.get("license") or "Audius Stream (personal/eval)")
    stream_url = f"{AUDIUS_API_BASE}/tracks/{urllib.parse.quote(track_id)}/stream"
    cid = clip_id or f"audius_{_slugify(title, 22)}_{track_id[:6]}"

    with tempfile.TemporaryDirectory(prefix="phasenraum_audius_") as tmp:
        raw_path = Path(tmp) / f"{track_id}.mp3"
        _http_download(stream_url, raw_path)
        t0 = start_sec if start_sec is not None else find_active_segment_start(raw_path, duration_sec)
        return ingest_audio_file(
            src_audio=raw_path,
            out_dir=out_dir,
            clip_id=cid,
            subgenre=subgenre,
            start_sec=t0,
            duration_sec=duration_sec,
            license_str=lic,
            source_url=f"https://audius.co{meta.get('permalink', '')}",
        )


def update_audio_manifest(manifest_path: Path, new_specs: list[AudioConditioningSpec]) -> list[dict[str, Any]]:
    existing: list[dict[str, Any]] = []
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id = {item["clip_id"]: item for item in existing}
    for s in new_specs:
        by_id[s.clip_id] = s.model_dump()
    merged = list(by_id.values())
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PHASENRAUM Free Underground Techno Audio Ingest (Internet Archive CC Netlabels + Audius + Local)"
    )
    parser.add_argument(
        "--source-type",
        choices=["archive", "audius", "local"],
        required=True,
        help="Audio source backend",
    )
    parser.add_argument("--query", default="dub techno", help="Search query for archive or audius")
    parser.add_argument("--item-id", default=None, help="Specific Archive identifier or Audius track_id")
    parser.add_argument("--local-path", default=None, help="Local WAV/MP3/FLAC path for --source-type local")
    parser.add_argument("--clip-id", default=None, help="Optional output clip ID override")
    parser.add_argument("--count", type=int, default=1, help="Number of tracks to ingest from search")
    parser.add_argument("--out-dir", default="data/audio_slices", help="Output directory for slices")
    parser.add_argument("--subgenre", default="minimal_techno", help="TechnoSubgenre tag")
    parser.add_argument("--start-sec", type=float, default=None, help="Override auto groove-window start offset")
    parser.add_argument("--duration-sec", type=float, default=6.0, help="Slice duration in seconds")
    parser.add_argument(
        "--manifest",
        default="data/audio_manifest.json",
        help="Path to audio_manifest.json to append ingested specs",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    specs: list[AudioConditioningSpec] = []

    if args.source_type == "local":
        if not args.local_path:
            raise SystemExit("--local-path is required when --source-type=local")
        src = Path(args.local_path)
        t0 = args.start_sec if args.start_sec is not None else find_active_segment_start(src, args.duration_sec)
        spec = ingest_audio_file(
            src_audio=src,
            out_dir=out_dir,
            clip_id=args.clip_id or _slugify(src.stem, 32),
            subgenre=args.subgenre,
            start_sec=t0,
            duration_sec=args.duration_sec,
        )
        specs.append(spec)

    elif args.source_type == "archive":
        if args.item_id:
            specs.append(
                ingest_archive_item(
                    identifier=args.item_id,
                    out_dir=out_dir,
                    subgenre=args.subgenre,
                    clip_id=args.clip_id,
                    start_sec=args.start_sec,
                    duration_sec=args.duration_sec,
                )
            )
        else:
            docs = search_archive_cc_techno(query=args.query, rows=max(args.count * 3, 6))
            for doc in docs:
                if len(specs) >= args.count:
                    break
                ident = doc.get("identifier")
                if not ident:
                    continue
                try:
                    spec = ingest_archive_item(
                        identifier=ident,
                        out_dir=out_dir,
                        subgenre=args.subgenre,
                        start_sec=args.start_sec,
                        duration_sec=args.duration_sec,
                    )
                    specs.append(spec)
                except Exception as exc:
                    print(f"[archive skip {ident}] {exc}")

    elif args.source_type == "audius":
        if args.item_id:
            specs.append(
                ingest_audius_track(
                    track_id=args.item_id,
                    out_dir=out_dir,
                    subgenre=args.subgenre,
                    clip_id=args.clip_id,
                    start_sec=args.start_sec,
                    duration_sec=args.duration_sec,
                )
            )
        else:
            tracks = search_audius_techno(query=args.query, limit=max(args.count * 3, 6))
            for tr in tracks:
                if len(specs) >= args.count:
                    break
                tid = tr.get("id")
                if not tid:
                    continue
                try:
                    spec = ingest_audius_track(
                        track_id=tid,
                        out_dir=out_dir,
                        subgenre=args.subgenre,
                        start_sec=args.start_sec,
                        duration_sec=args.duration_sec,
                    )
                    specs.append(spec)
                except Exception as exc:
                    print(f"[audius skip {tid}] {exc}")

    if specs and args.manifest:
        update_audio_manifest(Path(args.manifest), specs)

    print(json.dumps([s.model_dump() for s in specs], indent=2))


if __name__ == "__main__":
    main()
