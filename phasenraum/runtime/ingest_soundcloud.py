"""SoundCloud & local techno audio ingestion CLI.

Supports:
1. Local WAV/MP3/FLAC slicing into 6.0s 44.1kHz stereo PCM WAV loops.
2. SoundCloud URL ingest via yt-dlp + ffmpeg (with explicit license auditing:
   --require-cc enforces Creative Commons license metadata for training datasets).
3. Generates paired Mel-Spectrogram + Onset Envelope PNG and compact acoustic JSON
   so Inkling-2-Mini (Vision + Text) can condition cleanly on audio tracks.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import urllib.parse
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy.signal import stft

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from phasenraum.runtime.gpu_renderer import run_audio_worker
from phasenraum.schema import AudioConditioningSpec, TechnoSubgenre
from phasenraum.scorers.dsp_metrics import _read_wav_mono, evaluate_techno_dsp

ALLOWED_CC_LICENSES = {
    "cc-by",
    "cc-by-sa",
    "cc0",
    "public-domain",
    "public domain",
    "creative commons attribution",
    "creative commons attribution-sharealike",
}
ALLOWED_SOUNDCLOUD_HOSTS = {
    "soundcloud.com",
    "www.soundcloud.com",
    "m.soundcloud.com",
    "on.soundcloud.com",
}
SAFE_CLIP_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def validate_clip_id(clip_id: str) -> str:
    if not isinstance(clip_id, str) or not SAFE_CLIP_ID_RE.fullmatch(clip_id):
        raise ValueError(f"Invalid clip_id {clip_id!r}: must match {SAFE_CLIP_ID_RE.pattern}")
    return clip_id


def is_permissive_cc_license(license_str: str) -> bool:
    """Strict allowlist check: accepts CC-BY, CC-BY-SA, CC0, Public Domain; rejects NC/ND."""
    norm = re.sub(r"\s+", " ", (license_str or "").strip().lower())
    if norm in ALLOWED_CC_LICENSES:
        return True
    # Also accept canonical CC URLs without NC/ND restrictions
    if norm.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(norm)
        host = (parsed.hostname or "").lower()
        if host in {"creativecommons.org", "www.creativecommons.org"}:
            return parsed.path.startswith(
                ("/licenses/by/", "/licenses/by-sa/", "/publicdomain/zero/", "/publicdomain/mark/")
            )
    return False


def _render_conditioning_spectrogram(wav_path: Path, frames: list[dict[str, Any]], out_png: Path) -> None:
    y, sr = _read_wav_mono(wav_path)
    freqs, times_s, zxx = stft(y, fs=sr, nperseg=1024, noverlap=512)
    db = 20.0 * np.log10(np.abs(zxx) + 1e-6)
    max_bin = np.searchsorted(freqs, 12000.0)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 4.8), dpi=100, facecolor="#0b0d11")
    try:
        for ax in (ax1, ax2):
            ax.set_facecolor("#10141b")
            ax.tick_params(colors="#c9d1d9", labelsize=8)
            for sp in ax.spines.values():
                sp.set_color("#2b323c")

        ax1.pcolormesh(times_s, freqs[:max_bin], db[:max_bin], shading="auto", cmap="inferno", vmin=-75, vmax=-8)
        ax1.set_yscale("symlog", linthresh=120)
        ax1.set_ylabel("Hz", color="#dce3ea", fontsize=8)
        ax1.set_title("Input Techno Track: Log-Frequency Spectrogram", color="#f0f4f8", fontsize=9)

        t = np.array([f["t"] for f in frames], dtype=np.float32)
        ax2.plot(t, [f["sub"] for f in frames], color="#38bdf8", lw=1.3, label="Sub (20-110Hz)")
        ax2.plot(t, [f["low_mid"] for f in frames], color="#a78bfa", lw=1.0, label="LowMid")
        ax2.plot(t, [f["high_mid"] for f in frames], color="#f59e0b", lw=1.0, label="HighMid")
        ax2.plot(t, [f["high"] for f in frames], color="#34d399", lw=1.0, label="High (2.6-12kHz)")
        ax2.set_xlabel("Time (s)", color="#dce3ea", fontsize=8)
        ax2.set_ylabel("Band Energy", color="#dce3ea", fontsize=8)
        ax2.legend(loc="upper right", ncol=2, fontsize=7, facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3")

        plt.tight_layout()
        fig.savefig(out_png, dpi=100, facecolor=fig.get_facecolor())
    finally:
        plt.close(fig)


def slice_to_wav(src_audio: Path, dst_wav: Path, start_sec: float = 0.0, duration_sec: float = 6.0) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{start_sec:.2f}",
        "-t",
        f"{duration_sec:.2f}",
        "-i",
        str(src_audio),
        "-ar",
        "44100",
        "-ac",
        "2",
        "-c:a",
        "pcm_s16le",
        str(dst_wav),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode('utf-8', errors='replace')[-400:]}")


def ingest_audio_file(
    src_audio: Path,
    out_dir: Path,
    clip_id: str,
    subgenre: TechnoSubgenre = "hypnotic_minimal",
    start_sec: float = 0.0,
    duration_sec: float = 6.0,
    license_str: str = "CC0",
    source_url: str | None = None,
) -> AudioConditioningSpec:
    cid = validate_clip_id(clip_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = out_dir.resolve()
    wav_path = (base_dir / f"{cid}.wav").resolve()
    png_path = (base_dir / f"{cid}_spec.png").resolve()
    meta_path = (base_dir / f"{cid}.json").resolve()
    for p in (wav_path, png_path, meta_path):
        if not p.is_relative_to(base_dir):
            raise ValueError(f"Output path escapes out_dir: {p}")

    slice_to_wav(src_audio, wav_path, start_sec=start_sec, duration_sec=duration_sec)
    dsp = evaluate_techno_dsp(wav_path)
    bpm = dsp.estimated_bpm if 118.0 <= dsp.estimated_bpm <= 156.0 else 134.0

    worker_res = run_audio_worker(
        {"command": "analyze_wav", "wav_path": str(wav_path), "bpm": bpm, "duration_sec": duration_sec}
    )
    if not worker_res.get("ok"):
        raise RuntimeError(f"Audio worker analysis failed: {worker_res.get('error')}")
    frames = worker_res["frames"]
    _render_conditioning_spectrogram(wav_path, frames, png_path)

    onset_times = [
        round(f["t"], 3)
        for i, f in enumerate(frames)
        if f["onset"] > 0.45 and (i == 0 or f["onset"] >= frames[i - 1]["onset"])
    ][:24]

    summary: dict[str, Any] = {
        "estimated_bpm": round(bpm, 2),
        "rms_dbfs": dsp.rms_dbfs,
        "peak_dbfs": dsp.peak_dbfs,
        "crest_factor_db": dsp.crest_factor_db,
        "sub_energy_ratio": dsp.sub_energy_ratio,
        "mid_energy_ratio": dsp.mid_energy_ratio,
        "high_energy_ratio": dsp.high_energy_ratio,
        "beat_autocorr_peak": dsp.beat_autocorr_peak,
        "mean_centroid_norm": round(float(np.mean([f["centroid"] for f in frames])), 4),
        "peak_onset_times_s": onset_times,
    }

    spec = AudioConditioningSpec(
        clip_id=clip_id,
        wav_path=str(wav_path),
        spectrogram_png_path=str(png_path),
        bpm=round(bpm, 2),
        subgenre=subgenre,
        license=license_str,
        source_url=source_url,
        summary=summary,
    )
    meta_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    return spec


def ingest_soundcloud_url(
    url: str,
    out_dir: Path,
    clip_id: str,
    subgenre: TechnoSubgenre = "hypnotic_minimal",
    start_sec: float = 30.0,
    duration_sec: float = 6.0,
    require_cc: bool = True,
) -> AudioConditioningSpec:
    """Download SoundCloud track via yt-dlp, verify CC license if required, slice and featurize."""
    validate_clip_id(clip_id)
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or host not in ALLOWED_SOUNDCLOUD_HOSTS:
        raise ValueError(f"SoundCloud URL must use https:// on an allowed SoundCloud host, got: {url!r}")

    info_proc = subprocess.run(
        ["yt-dlp", "--dump-single-json", "--no-playlist", "--proto", "https", "--", url],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=60,
    )
    if info_proc.returncode != 0:
        raise RuntimeError(
            "yt-dlp metadata lookup failed (install via `uv sync --extra audio-ingest`): "
            + info_proc.stderr.decode("utf-8", errors="replace")[-400:]
        )
    info = json.loads(info_proc.stdout.decode("utf-8"))
    lic = str(info.get("license") or "all-rights-reserved")
    if require_cc and not is_permissive_cc_license(lic):
        raise ValueError(
            f"Track license '{lic}' is not a permissive Creative Commons license (CC-BY / CC-BY-SA / CC0). "
            "Pass --allow-personal-non-cc only for local inference testing (never for shared training datasets)."
        )

    with tempfile.TemporaryDirectory(prefix="phasenraum_sc_") as tmp:
        raw_out = Path(tmp) / "track.%(ext)s"
        dl_proc = subprocess.run(
            [
                "yt-dlp",
                "-x",
                "--audio-format",
                "wav",
                "--max-filesize",
                "60M",
                "--proto",
                "https",
                "-o",
                str(raw_out),
                "--no-playlist",
                "--",
                url,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=120,
        )
        if dl_proc.returncode != 0:
            raise RuntimeError(f"yt-dlp download failed: {dl_proc.stderr.decode('utf-8', errors='replace')[-400:]}")
        wavs = list(Path(tmp).glob("*.wav"))
        if not wavs:
            raise RuntimeError("yt-dlp did not emit a WAV file")
        return ingest_audio_file(
            src_audio=wavs[0],
            out_dir=out_dir,
            clip_id=clip_id,
            subgenre=subgenre,
            start_sec=start_sec,
            duration_sec=duration_sec,
            license_str=lic,
            source_url=url,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="PHASENRAUM SoundCloud & Local Techno Audio Ingest")
    parser.add_argument("--source", required=True, help="Local WAV/MP3/FLAC path or SoundCloud URL")
    parser.add_argument("--clip-id", required=True, help="Output clip identifier")
    parser.add_argument("--out-dir", default="data/audio_slices", help="Output directory")
    parser.add_argument("--subgenre", default="hypnotic_minimal", help="Techno subgenre tag")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Slice start offset in seconds")
    parser.add_argument("--duration-sec", type=float, default=6.0, help="Slice duration in seconds")
    parser.add_argument(
        "--allow-personal-non-cc",
        action="store_true",
        help="Allow non-CC SoundCloud URL for local personal inference testing only",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.source.startswith(("http://", "https://")):
        spec = ingest_soundcloud_url(
            url=args.source,
            out_dir=out_dir,
            clip_id=args.clip_id,
            subgenre=args.subgenre,
            start_sec=args.start_sec,
            duration_sec=args.duration_sec,
            require_cc=not args.allow_personal_non_cc,
        )
    else:
        spec = ingest_audio_file(
            src_audio=Path(args.source),
            out_dir=out_dir,
            clip_id=args.clip_id,
            subgenre=args.subgenre,
            start_sec=args.start_sec,
            duration_sec=args.duration_sec,
        )
    print(spec.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
