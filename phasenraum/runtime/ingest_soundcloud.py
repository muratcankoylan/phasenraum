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
import subprocess
import tempfile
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

CC_LICENSE_TOKENS = ("cc-by", "cc-by-sa", "cc0", "creative commons", "public domain")


def _render_conditioning_spectrogram(wav_path: Path, frames: list[dict[str, Any]], out_png: Path) -> None:
    y, sr = _read_wav_mono(wav_path)
    freqs, times_s, zxx = stft(y, fs=sr, nperseg=1024, noverlap=512)
    db = 20.0 * np.log10(np.abs(zxx) + 1e-6)
    max_bin = np.searchsorted(freqs, 12000.0)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 4.8), dpi=100, facecolor="#0b0d11")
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
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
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
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_path = out_dir / f"{clip_id}.wav"
    png_path = out_dir / f"{clip_id}_spec.png"
    meta_path = out_dir / f"{clip_id}.json"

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
    info_proc = subprocess.run(
        ["yt-dlp", "--dump-single-json", "--no-playlist", url],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if info_proc.returncode != 0:
        raise RuntimeError(
            "yt-dlp metadata lookup failed (install via `uv sync --extra audio-ingest`): "
            + info_proc.stderr.decode("utf-8", errors="replace")[-400:]
        )
    info = json.loads(info_proc.stdout.decode("utf-8"))
    lic = str(info.get("license") or "all-rights-reserved")
    if require_cc and not any(tok in lic.lower() for tok in CC_LICENSE_TOKENS):
        raise ValueError(
            f"Track license '{lic}' is not Creative Commons. Pass --allow-personal-non-cc "
            "only for local inference testing (never for shared training datasets)."
        )

    with tempfile.TemporaryDirectory(prefix="phasenraum_sc_") as tmp:
        raw_out = Path(tmp) / "track.%(ext)s"
        dl_proc = subprocess.run(
            ["yt-dlp", "-x", "--audio-format", "wav", "-o", str(raw_out), "--no-playlist", url],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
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
