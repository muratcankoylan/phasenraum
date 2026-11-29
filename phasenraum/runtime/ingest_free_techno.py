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
import ipaddress
import json
import re
import socket
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from phasenraum.runtime.ingest_soundcloud import (
    ingest_audio_file,
    is_permissive_cc_license,
    validate_clip_id,
)
from phasenraum.schema import AudioConditioningSpec, TechnoSubgenre

USER_AGENT = "Phasenraum/0.2 (open-source audio-visual research; https://github.com/phasenraum)"
ARCHIVE_SEARCH_URL = "https://archive.org/advancedsearch.php"
AUDIUS_API_BASE = "https://api.audius.co/v1"
AUDIO_EXTS = (".flac", ".wav", ".mp3", ".ogg", ".m4a")
MAX_DOWNLOAD_BYTES = 60_000_000
MAX_JSON_BYTES = 8_000_000
SAFE_ITEM_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
LUCENE_SPECIAL_RE = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')


def _validate_item_id(item_id: str, name: str) -> str:
    if (
        not isinstance(item_id, str)
        or not SAFE_ITEM_ID_RE.fullmatch(item_id)
        or ".." in item_id
        or item_id in (".", "..")
    ):
        raise ValueError(f"Invalid {name}: {item_id!r}")
    return item_id


def _validate_archive_filename(filename: str) -> list[str]:
    if not filename or "\x00" in filename or "\\" in filename or filename.startswith("/"):
        raise ValueError(f"Unsafe Archive filename: {filename!r}")
    parts = filename.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Unsafe Archive path segments: {filename!r}")
    return parts


def _assert_public_https_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError(f"Only https:// URLs with explicit hostnames are allowed, got: {url!r}")
    host = parsed.hostname
    port = parsed.port or 443
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Failed to resolve hostname {host!r}: {exc}") from exc
    if not infos:
        raise ValueError(f"No IP addresses resolved for hostname {host!r}")
    for info in infos:
        ip_str = info[4][0]
        ip = ipaddress.ip_address(ip_str)
        if not ip.is_global:
            raise ValueError(f"Refusing request to non-public IP {ip_str} for host {host!r}")


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        abs_url = urllib.parse.urljoin(req.full_url, newurl)
        _assert_public_https_url(abs_url)
        return super().redirect_request(req, fp, code, msg, headers, abs_url)


_SAFE_OPENER = urllib.request.build_opener(_SafeRedirectHandler())


def _http_get_json(url: str, timeout: float = 30.0) -> dict[str, Any]:
    _assert_public_https_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with _SAFE_OPENER.open(req, timeout=timeout) as resp:
        data = resp.read(MAX_JSON_BYTES + 1)
        if len(data) > MAX_JSON_BYTES:
            raise ValueError(f"JSON response exceeded {MAX_JSON_BYTES} bytes limit")
        return json.loads(data.decode("utf-8"))


def _http_download(url: str, dst: Path, timeout: float = 90.0, max_bytes: int = MAX_DOWNLOAD_BYTES) -> None:
    _assert_public_https_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    total = 0
    with _SAFE_OPENER.open(req, timeout=timeout) as resp, dst.open("wb") as f:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"Download exceeded maximum allowed size of {max_bytes} bytes")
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
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, timeout=60)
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


def _escape_lucene_query(query: str) -> str:
    tokens = [LUCENE_SPECIAL_RE.sub(r"\\\1", tok) for tok in query.strip().split() if tok]
    filtered = [t for t in tokens if t.upper() not in {"AND", "OR", "NOT"}]
    return " ".join(filtered) or "techno"


def _extract_archive_license(item_meta: dict[str, Any]) -> str:
    raw = item_meta.get("licenseurl") or item_meta.get("license") or ""
    if isinstance(raw, list):
        return str(raw[0]) if raw else ""
    return str(raw)


def search_archive_cc_techno(query: str = "dub techno", rows: int = 10) -> list[dict[str, Any]]:
    """Query Internet Archive `collection:netlabels` for Creative Commons underground techno releases."""
    safe_q = _escape_lucene_query(query)
    q = f"collection:netlabels AND mediatype:audio AND licenseurl:*creativecommons.org* AND ({safe_q})"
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
    ident = _validate_item_id(identifier, "archive identifier")
    encoded_ident = urllib.parse.quote(ident, safe="")
    meta = _http_get_json(f"https://archive.org/metadata/{encoded_ident}")
    item_meta = meta.get("metadata", {})
    lic = _extract_archive_license(item_meta)
    if not is_permissive_cc_license(lic):
        raise ValueError(
            f"Archive item '{ident}' lacks a permissive Creative Commons license (CC-BY / CC-BY-SA / CC0): {lic!r}"
        )

    files = meta.get("files", [])
    # Prefer MP3 (fast download, reliable ffmpeg decode) then OGG/FLAC/WAV; avoid tiny samples or huge full DJ mixes
    candidates: list[tuple[int, dict[str, Any]]] = []
    for f in files:
        name = str(f.get("name", ""))
        lower = name.lower()
        if not any(lower.endswith(ext) for ext in AUDIO_EXTS):
            continue
        if "_64kb" in lower or ("vbr" in lower and lower.endswith(".m3u")):
            continue
        try:
            _validate_archive_filename(name)
        except ValueError:
            continue
        size = int(f.get("size") or 0)
        if size < 400_000 or size > MAX_DOWNLOAD_BYTES:
            continue
        ext_rank = 0 if lower.endswith(".mp3") else (1 if lower.endswith(".ogg") else 2)
        candidates.append((ext_rank, f))

    if not candidates:
        raise RuntimeError(f"No suitable audio files found in Internet Archive item '{ident}'")
    candidates.sort(key=lambda x: (x[0], int(x[1].get("size") or 0)))
    chosen_file = candidates[0][1]["name"]
    chosen_parts = _validate_archive_filename(chosen_file)
    encoded_file = "/".join(urllib.parse.quote(p, safe="") for p in chosen_parts)
    dl_url = f"https://archive.org/download/{encoded_ident}/{encoded_file}"
    cid = validate_clip_id(clip_id) if clip_id is not None else validate_clip_id(f"ia_{_slugify(ident, 28)}")

    with tempfile.TemporaryDirectory(prefix="phasenraum_ia_") as tmp:
        tmp_root = Path(tmp).resolve()
        safe_leaf = _slugify(Path(chosen_parts[-1]).stem, 40) + Path(chosen_parts[-1]).suffix.lower()
        raw_path = (tmp_root / safe_leaf).resolve()
        if not raw_path.is_relative_to(tmp_root):
            raise ValueError(f"Resolved Archive temp path escapes temp dir: {raw_path}")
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
            source_url=f"https://archive.org/details/{encoded_ident}",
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
    tid = _validate_item_id(track_id, "audius track_id")
    encoded_tid = urllib.parse.quote(tid, safe="")
    meta = _http_get_json(f"{AUDIUS_API_BASE}/tracks/{encoded_tid}").get("data", {})
    title = str(meta.get("title") or tid)
    lic = str(meta.get("license") or "Audius Stream (personal/eval)")
    stream_url = f"{AUDIUS_API_BASE}/tracks/{encoded_tid}/stream"
    safe_tid_suffix = _slugify(tid, 10)
    cid = (
        validate_clip_id(clip_id)
        if clip_id is not None
        else validate_clip_id(f"audius_{_slugify(title, 22)}_{safe_tid_suffix}")
    )
    permalink = str(meta.get("permalink") or "")
    source_url = f"https://audius.co{permalink}" if permalink.startswith("/") else f"https://audius.co/tracks/{encoded_tid}"

    with tempfile.TemporaryDirectory(prefix="phasenraum_audius_") as tmp:
        tmp_root = Path(tmp).resolve()
        raw_path = (tmp_root / f"{safe_tid_suffix}.mp3").resolve()
        if not raw_path.is_relative_to(tmp_root):
            raise ValueError(f"Resolved Audius temp path escapes temp dir: {raw_path}")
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
            source_url=source_url,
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
