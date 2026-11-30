"""Full-song acoustic deconstruction, chapter segmentation, and visual score-sheet generator.

Turns any uploaded or dataset MP3/WAV/OGG/FLAC track into:
- Dense 10 Hz acoustic timelines (HPSS harmonic/percussive, 4-band log-mel, kick envelope,
  onset flux, spectral centroid, RMS energy)
- 4 to 7 musically segmented song chapters (`intro`, `groove`, `build`, `drop`, `breakdown`,
  `climax`, `outro`) with exact timestamps and relative energy ranks
- A 1024x512 dark visual-acoustic score sheet PNG (full log-mel spectrogram + HPSS curves +
  chapter markers) so Vision+Text Inkling-2-Mini sees the full song structure at once
- Representative 6-second WAV slices (`intro`, `drop`, `breakdown`) for native audio listening
  by Inkling-Small during RL judging
"""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import librosa
import matplotlib
import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from phasenraum.v2.schema import AudioChapter, ChapterRole, SongAudioProfile  # noqa: E402


def _decode_audio_mono(audio_path: Path, sr: int = 22050, max_duration_sec: float = 600.0) -> tuple[np.ndarray, int]:
    """Decode any audio format (MP3/M4A/WAV/OGG/FLAC) robustly to mono float32."""
    # Native fast path for libsndfile-supported formats (works even without ffmpeg installed)
    if audio_path.suffix.lower() in {".wav", ".flac", ".ogg"}:
        try:
            info = sf.info(str(audio_path))
            max_frames = int(max_duration_sec * info.samplerate)
            y, actual_sr = sf.read(str(audio_path), frames=max_frames, dtype="float32", always_2d=False)
            if y.ndim > 1:
                y = y.mean(axis=1)
            y = np.asarray(y, dtype=np.float32)
            if int(actual_sr) != sr and y.size > 0:
                y = librosa.resample(y, orig_sr=int(actual_sr), target_sr=sr).astype(np.float32)
                actual_sr = sr
            return y, int(actual_sr)
        except Exception:
            pass

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_wav = Path(tf.name)
    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(audio_path),
            "-t",
            f"{max_duration_sec:.2f}",
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-f",
            "wav",
            "-acodec",
            "pcm_f32le",
            str(tmp_wav),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        y, actual_sr = sf.read(str(tmp_wav), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        return np.asarray(y, dtype=np.float32), int(actual_sr)
    finally:
        tmp_wav.unlink(missing_ok=True)


def _robust_norm(x: np.ndarray, lo_pct: float = 5.0, hi_pct: float = 97.0) -> np.ndarray:
    if x.size == 0:
        return x
    lo = float(np.percentile(x, lo_pct))
    hi = float(np.percentile(x, hi_pct))
    if hi - lo < 1e-7:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _resample_curve(arr: np.ndarray, times_src: np.ndarray, times_dst: np.ndarray) -> np.ndarray:
    if arr.size == 0 or times_src.size == 0:
        return np.zeros_like(times_dst, dtype=np.float32)
    return np.interp(times_dst, times_src, arr).astype(np.float32)


def _segment_chapters(
    duration_sec: float,
    energy: np.ndarray,
    sub: np.ndarray,
    kick_env: np.ndarray,
    harmonic: np.ndarray,
    percussive: np.ndarray,
    centroid: np.ndarray,
    onset: np.ndarray,
    fps: float,
) -> list[AudioChapter]:
    """Segment a full track into 4 to 7 musically meaningful narrative chapters."""
    n = len(energy)
    if duration_sec < 24.0 or n < 30:
        # Short test/demo clip: clean 4-part arc
        n_ch = 4
        bounds = np.linspace(0.0, duration_sec, n_ch + 1).tolist()
    else:
        # Compute macro novelty curve from smoothed energy, sub-bass, harmonic, and brightness shifts
        sigma = max(12.0, min(45.0, duration_sec * fps * 0.025))
        e_sm = gaussian_filter1d(energy, sigma=sigma)
        s_sm = gaussian_filter1d(sub, sigma=sigma)
        h_sm = gaussian_filter1d(harmonic, sigma=sigma)
        c_sm = gaussian_filter1d(centroid, sigma=sigma)

        novelty = (
            1.4 * np.abs(np.gradient(e_sm))
            + 1.2 * np.abs(np.gradient(s_sm))
            + 0.7 * np.abs(np.gradient(h_sm))
            + 0.6 * np.abs(np.gradient(c_sm))
        )
        novelty = gaussian_filter1d(novelty, sigma=max(4.0, sigma * 0.35))

        # Target 5 to 7 chapters depending on length (e.g., 3min -> 5-6, 7min -> 7)
        target_chapters = 5 if duration_sec < 180 else (6 if duration_sec < 340 else 7)
        min_gap_sec = max(14.0, duration_sec / (target_chapters + 2.5))
        min_dist = max(10, int(min_gap_sec * fps))

        # Mask extreme edges so intro/outro chapters stay substantive
        edge_pad = max(10, int(min(18.0, duration_sec * 0.08) * fps))
        nov_masked = novelty.copy()
        nov_masked[:edge_pad] = 0.0
        nov_masked[max(edge_pad, n - edge_pad) :] = 0.0

        peaks, props = find_peaks(nov_masked, distance=min_dist, prominence=float(np.std(nov_masked) * 0.25))
        if len(peaks) > target_chapters - 1:
            order = np.argsort(props["prominences"])[-(target_chapters - 1) :]
            peaks = np.sort(peaks[order])
        elif len(peaks) < 3:
            # Fallback to evenly spaced interior boundaries nudged to local novelty maxima
            interior = np.linspace(duration_sec * 0.14, duration_sec * 0.86, target_chapters - 1)
            nudged = []
            win = max(5, int(6.0 * fps))
            for ts in interior:
                c_idx = int(ts * fps)
                lo = max(edge_pad, c_idx - win)
                hi = min(n - edge_pad, c_idx + win)
                best = lo + int(np.argmax(nov_masked[lo:hi])) if hi > lo else c_idx
                nudged.append(best)
            peaks = np.unique(np.sort(np.asarray(nudged, dtype=int)))

        bounds = [0.0] + [round(float(p) / fps, 2) for p in peaks] + [round(float(duration_sec), 2)]

    # Deduplicate any degenerate micro-segments while preserving >=3 chapters on short clips (>=2.5s)
    min_seg = max(0.4, min(3.5, duration_sec * 0.18)) if duration_sec < 24.0 else max(3.5, duration_sec * 0.05)
    clean_bounds = [bounds[0]]
    for b in bounds[1:-1]:
        if b - clean_bounds[-1] >= min_seg and (bounds[-1] - b) >= min_seg:
            clean_bounds.append(b)
    clean_bounds.append(bounds[-1])
    if len(clean_bounds) < 4:
        clean_bounds = [round(float(x), 3) for x in np.linspace(0.0, float(duration_sec), 5)]

    raw_stats: list[dict[str, float]] = []
    for i in range(len(clean_bounds) - 1):
        t0, t1 = clean_bounds[i], clean_bounds[i + 1]
        i0 = max(0, min(n - 1, int(t0 * fps)))
        i1 = max(i0 + 1, min(n, int(t1 * fps)))
        e_seg = energy[i0:i1]
        s_seg = sub[i0:i1]
        k_seg = kick_env[i0:i1]
        h_seg = harmonic[i0:i1]
        p_seg = percussive[i0:i1]
        c_seg = centroid[i0:i1]
        o_seg = onset[i0:i1]

        e_mean = float(np.mean(e_seg))
        e_peak = float(np.percentile(e_seg, 92))
        s_mean = float(np.mean(s_seg))
        k_punch = float(np.percentile(k_seg, 85))
        h_mean = float(np.mean(h_seg))
        p_mean = float(np.mean(p_seg))
        h_ratio = float(h_mean / max(1e-5, h_mean + p_mean))
        bright = float(np.mean(c_seg))
        o_dens = float(np.mean(o_seg))
        # Energy slope within chapter (positive = build)
        slope = float(np.mean(e_seg[len(e_seg) // 2 :]) - np.mean(e_seg[: max(1, len(e_seg) // 2)]))
        raw_stats.append(
            {
                "t_start": t0,
                "t_end": t1,
                "energy_mean": e_mean,
                "energy_peak": e_peak,
                "sub_mean": s_mean,
                "kick_punch": k_punch,
                "harmonic_ratio": h_ratio,
                "brightness": bright,
                "onset_density": o_dens,
                "slope": slope,
            }
        )

    # Rank energies across chapters to assign musically coherent roles
    energies = [st["energy_mean"] for st in raw_stats]
    e_min, e_max = min(energies), max(energies)
    peak_idx = int(np.argmax(energies))
    n_ch = len(raw_stats)

    chapters: list[AudioChapter] = []
    for i, st in enumerate(raw_stats):
        rank = (st["energy_mean"] - e_min) / max(1e-5, e_max - e_min)
        role: ChapterRole
        if i == 0 and rank < 0.72:
            role = "intro"
        elif i == n_ch - 1 and rank < 0.72:
            role = "outro"
        elif i == peak_idx:
            role = "climax" if i >= n_ch // 2 else "drop"
        elif rank >= 0.68:
            role = "drop" if st["kick_punch"] >= 0.45 else "climax"
        elif rank <= 0.38 and 0 < i < n_ch - 1:
            role = "breakdown"
        elif st["slope"] > 0.06 and i < n_ch - 1:
            role = "build"
        else:
            role = "groove"

        chapters.append(
            AudioChapter(
                index=i,
                t_start=round(st["t_start"], 2),
                t_end=round(st["t_end"], 2),
                role=role,
                energy_mean=round(float(np.clip(st["energy_mean"], 0.0, 1.0)), 4),
                energy_peak=round(float(np.clip(st["energy_peak"], 0.0, 1.0)), 4),
                sub_mean=round(float(np.clip(st["sub_mean"], 0.0, 1.0)), 4),
                kick_punch=round(float(np.clip(st["kick_punch"], 0.0, 1.0)), 4),
                harmonic_ratio=round(float(np.clip(st["harmonic_ratio"], 0.0, 1.0)), 4),
                brightness=round(float(np.clip(st["brightness"], 0.0, 1.0)), 4),
                onset_density=round(float(np.clip(st["onset_density"], 0.0, 1.0)), 4),
                energy_rank=round(float(np.clip(rank, 0.0, 1.0)), 4),
            )
        )
    return chapters


def _render_score_sheet_png(
    mel_db: np.ndarray,
    times_t: np.ndarray,
    profile: SongAudioProfile,
    out_png: Path,
) -> Path:
    """Render a 1024x512 dark visual-acoustic score sheet for Inkling-2-Mini conditioning."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(10.24, 5.12),
        dpi=100,
        gridspec_kw={"height_ratios": [1.35, 1.0]},
        facecolor="#07090d",
    )

    # Panel 1: Full-song Log-Mel Spectrogram
    ax1.set_facecolor("#07090d")
    ax1.imshow(
        mel_db,
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=[0.0, profile.duration_sec, 0.0, float(mel_db.shape[0])],
    )
    ax1.set_ylabel("Mel Bands", fontsize=8, color="#9fb0c4")
    ax1.set_title(
        f"{profile.title}  |  {profile.bpm:.1f} BPM  |  {profile.duration_sec:.1f}s  |  {len(profile.chapters)} Chapters",
        fontsize=9.5,
        color="#eef3f8",
        pad=6,
    )
    ax1.set_yticks([])

    for ch in profile.chapters:
        ax1.axvline(ch.t_start, color="#d8e3ee", linestyle="--", linewidth=0.9, alpha=0.65)
        mid = 0.5 * (ch.t_start + ch.t_end)
        ax1.text(
            mid,
            mel_db.shape[0] * 0.90,
            f"CH{ch.index + 1} {ch.role.upper()}",
            color="#f5e7c4",
            fontsize=7.5,
            ha="center",
            va="top",
            bbox={"facecolor": "#07090d", "alpha": 0.65, "edgecolor": "none", "pad": 1.5},
        )

    # Panel 2: HPSS Harmonic / Percussive / Sub / Brightness curves across full song
    ax2.set_facecolor("#0b0f16")
    ax2.grid(color="#1d2430", linewidth=0.5, alpha=0.8)
    ax2.plot(times_t, profile.energy, color="#e8edf2", linewidth=1.6, label="Energy", alpha=0.92)
    ax2.plot(times_t, profile.sub, color="#ef5350", linewidth=1.2, label="Sub / Kick", alpha=0.88)
    ax2.plot(times_t, profile.harmonic, color="#f2c14e", linewidth=1.2, label="Harmonic Pad", alpha=0.88)
    ax2.plot(times_t, profile.centroid, color="#5eead4", linewidth=1.0, label="Brightness", alpha=0.80)
    for ch in profile.chapters:
        ax2.axvline(ch.t_start, color="#d8e3ee", linestyle="--", linewidth=0.8, alpha=0.5)
    ax2.set_xlim(0.0, profile.duration_sec)
    ax2.set_ylim(-0.02, 1.05)
    ax2.set_xlabel("Song Time (seconds)", fontsize=8, color="#9fb0c4")
    ax2.set_ylabel("Normalized [0..1]", fontsize=8, color="#9fb0c4")
    ax2.legend(loc="upper right", fontsize=7.5, ncol=4, frameon=False)

    fig.tight_layout(pad=0.8)
    fig.savefig(str(out_png), dpi=100, facecolor="#07090d")
    plt.close(fig)
    return out_png


def _export_representative_slices(
    y: np.ndarray,
    sr: int,
    chapters: list[AudioChapter],
    out_dir: Path,
    slice_sec: float = 6.0,
) -> dict[str, str]:
    """Export 6s WAV excerpts from Intro, Peak Drop/Climax, and Breakdown for Inkling-Small native listening."""
    out_dir.mkdir(parents=True, exist_ok=True)
    clips: dict[str, str] = {}
    if y.size < sr:
        return clips

    def _pick_chapter(prefer_roles: tuple[str, ...], fallback_idx: int) -> AudioChapter:
        for ch in chapters:
            if ch.role in prefer_roles:
                return ch
        return chapters[max(0, min(len(chapters) - 1, fallback_idx))]

    peak_idx = int(np.argmax([c.energy_mean for c in chapters]))
    low_idx = int(np.argmin([c.energy_mean for c in chapters[1:-1]])) + 1 if len(chapters) > 2 else 0
    targets = {
        "intro": chapters[0],
        "drop": _pick_chapter(("drop", "climax"), peak_idx),
        "breakdown": _pick_chapter(("breakdown", "outro"), low_idx),
    }
    n_samples = int(slice_sec * sr)
    for tag, ch in targets.items():
        mid = 0.5 * (ch.t_start + ch.t_end)
        start_s = max(0, int((mid - slice_sec * 0.5) * sr))
        end_s = min(len(y), start_s + n_samples)
        seg = y[start_s:end_s]
        if seg.size < sr:
            continue
        fp = out_dir / f"slice_{tag}.wav"
        sf.write(str(fp), seg, sr, subtype="PCM_16")
        clips[tag] = str(fp)
    return clips


def analyze_full_song(
    audio_path: str | Path,
    *,
    out_dir: str | Path | None = None,
    song_id: str | None = None,
    title: str | None = None,
    fps_timeline: float = 10.0,
    export_slices: bool = True,
    max_duration_sec: float = 600.0,
) -> SongAudioProfile:
    """Analyze any full-length MP3/WAV/OGG/FLAC track into a complete SongAudioProfile."""
    ap = Path(audio_path).resolve()
    if not ap.exists():
        raise FileNotFoundError(f"Audio file not found: {ap}")

    y, sr = _decode_audio_mono(ap, sr=22050, max_duration_sec=max_duration_sec)
    duration_sec = float(len(y) / sr)
    if duration_sec < 2.5:
        raise ValueError(f"Audio clip too short ({duration_sec:.2f}s): {ap}")

    hop = 512
    # HPSS separation: isolates harmonic pads/melodies from percussive drums/kicks
    y_harm, y_perc = librosa.effects.hpss(y, margin=1.5)

    # STFT power spectrogram for 4 frequency bands
    stft_mag = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

    def _band_mean(f_lo: float, f_hi: float) -> np.ndarray:
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if not np.any(mask):
            return np.zeros(stft_mag.shape[1], dtype=np.float32)
        return np.log1p(np.mean(stft_mag[mask, :], axis=0)).astype(np.float32)

    raw_sub = _band_mean(20.0, 110.0)
    raw_low_mid = _band_mean(110.0, 420.0)
    raw_high_mid = _band_mean(420.0, 2600.0)
    raw_high = _band_mean(2600.0, 11000.0)

    rms_tot = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
    rms_harm = librosa.feature.rms(y=y_harm, frame_length=2048, hop_length=hop)[0]
    rms_perc = librosa.feature.rms(y=y_perc, frame_length=2048, hop_length=hop)[0]
    centroid_hz = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=2048, hop_length=hop)[0]
    onset_env = librosa.onset.onset_strength(y=y_perc, sr=sr, hop_length=hop)

    # Tempo & beat tracking (constrain techno/electronic octave cleanly into [85..165] BPM)
    tempo_raw, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=hop)
    bpm = float(np.atleast_1d(tempo_raw)[0])
    if not np.isfinite(bpm) or bpm <= 1.0:
        bpm = 128.0
    while bpm < 85.0:
        bpm *= 2.0
    while bpm > 165.0:
        bpm *= 0.5
    beat_times = [round(float(t), 3) for t in librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)]

    # Kick envelope: percussive sub-bass smoothed with crisp attack/decay
    stft_perc = np.abs(librosa.stft(y_perc, n_fft=2048, hop_length=hop)) ** 2
    sub_mask = (freqs >= 25.0) & (freqs < 120.0)
    raw_kick = np.log1p(np.mean(stft_perc[sub_mask, :], axis=0)) if np.any(sub_mask) else raw_sub
    kick_n = _robust_norm(raw_kick, 15.0, 98.5)
    # Fast attack, musical release (~120ms)
    kick_env_src = np.zeros_like(kick_n)
    prev = 0.0
    for i, val in enumerate(kick_n):
        prev = max(float(val), prev * 0.78)
        kick_env_src[i] = prev

    # Normalize curves cleanly
    n_frames = len(rms_tot)
    times_src = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop)
    n_out = max(10, int(round(duration_sec * fps_timeline)))
    times_dst = np.linspace(0.0, duration_sec, n_out, dtype=np.float32)

    sub_c = _resample_curve(_robust_norm(raw_sub), times_src, times_dst)
    low_mid_c = _resample_curve(_robust_norm(raw_low_mid), times_src, times_dst)
    high_mid_c = _resample_curve(_robust_norm(raw_high_mid), times_src, times_dst)
    high_c = _resample_curve(_robust_norm(raw_high), times_src, times_dst)
    energy_c = _resample_curve(_robust_norm(rms_tot), times_src, times_dst)
    kick_c = _resample_curve(kick_env_src, times_src, times_dst)
    onset_c = _resample_curve(_robust_norm(onset_env, 10.0, 98.0), times_src[: len(onset_env)], times_dst)
    harm_c = _resample_curve(_robust_norm(rms_harm), times_src, times_dst)
    perc_c = _resample_curve(_robust_norm(rms_perc), times_src, times_dst)
    cent_c = _resample_curve(_robust_norm(centroid_hz), times_src, times_dst)

    chapters = _segment_chapters(
        duration_sec=duration_sec,
        energy=energy_c,
        sub=sub_c,
        kick_env=kick_c,
        harmonic=harm_c,
        percussive=perc_c,
        centroid=cent_c,
        onset=onset_c,
        fps=fps_timeline,
    )

    sid = song_id or f"song_{hashlib.sha1(str(ap).encode()).hexdigest()[:10]}"
    clean_title = title or ap.stem.replace("_", " ").replace("-", " ").strip()[:80]

    profile = SongAudioProfile(
        song_id=sid,
        title=clean_title or sid,
        audio_path=str(ap),
        duration_sec=round(duration_sec, 2),
        bpm=round(bpm, 2),
        fps_timeline=fps_timeline,
        sub=[round(float(v), 4) for v in sub_c],
        low_mid=[round(float(v), 4) for v in low_mid_c],
        high_mid=[round(float(v), 4) for v in high_mid_c],
        high=[round(float(v), 4) for v in high_c],
        energy=[round(float(v), 4) for v in energy_c],
        kick_env=[round(float(v), 4) for v in kick_c],
        onset=[round(float(v), 4) for v in onset_c],
        harmonic=[round(float(v), 4) for v in harm_c],
        percussive=[round(float(v), 4) for v in perc_c],
        centroid=[round(float(v), 4) for v in cent_c],
        beat_times=beat_times[:2000],
        chapters=chapters,
    )

    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        # Compact mel spectrogram (64 bands, downsampled cleanly along time)
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=1024, n_mels=64, fmin=25, fmax=10000)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        if mel_db.shape[1] > 900:
            idx = np.linspace(0, mel_db.shape[1] - 1, 900).astype(int)
            mel_db = mel_db[:, idx]
        sheet_path = _render_score_sheet_png(mel_db, times_dst, profile, od / f"{sid}_score_sheet.png")
        profile.score_sheet_png_path = str(sheet_path)
        if export_slices:
            profile.representative_clips = _export_representative_slices(y, sr, chapters, od / f"{sid}_slices")

    return profile


def format_chapters_for_prompt(profile: SongAudioProfile) -> str:
    """Format exact acoustic chapter telemetry into a concise prompt table for Inkling-2-Mini."""
    lines = [
        f"TRACK: {profile.title} | DURATION: {profile.duration_sec:.1f}s | BPM: {profile.bpm:.1f}",
        "DETECTED MUSICAL CHAPTERS (use these exact timestamps for continuous visual morphing):",
    ]
    for ch in profile.chapters:
        lines.append(
            f"  CH{ch.index + 1} [{ch.t_start:6.1f}s - {ch.t_end:6.1f}s] role={ch.role:<9} "
            f"energy={ch.energy_mean:.2f} (rank={ch.energy_rank:.2f}) "
            f"sub={ch.sub_mean:.2f} kick={ch.kick_punch:.2f} "
            f"harmonic={ch.harmonic_ratio:.2f} bright={ch.brightness:.2f} onset={ch.onset_density:.2f}"
        )
    return "\n".join(lines)
