"""Full-song acoustic, timbral, and 3-panel visual-acoustic score-sheet analyzer for PHASENRAUM v3."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phasenraum.v2.audio_analyzer import (
    _decode_audio_mono,
    _resample_curve,
    _robust_norm as _norm01,
    _segment_chapters,
)
from phasenraum.v3.schema import V3SongProfile

# Krumhansl-Schmuckler major & minor pitch-class profiles for fast key/mode estimation
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float32)
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float32)
_KEY_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")


def _estimate_key(chroma_mean: np.ndarray) -> str:
    if chroma_mean.size != 12 or float(np.std(chroma_mean)) < 1e-6:
        return "C minor"
    best_score = -2.0
    best_name = "C minor"
    for shift in range(12):
        maj = np.roll(_KS_MAJOR, shift)
        mnr = np.roll(_KS_MINOR, shift)
        c_maj = float(np.corrcoef(chroma_mean, maj)[0, 1])
        c_mnr = float(np.corrcoef(chroma_mean, mnr)[0, 1])
        if np.isfinite(c_maj) and c_maj > best_score:
            best_score = c_maj
            best_name = f"{_KEY_NAMES[shift]} major"
        if np.isfinite(c_mnr) and c_mnr > best_score:
            best_score = c_mnr
            best_name = f"{_KEY_NAMES[shift]} minor"
    return best_name


def _render_v3_score_sheet(
    out_path: Path,
    *,
    title: str,
    genre: str,
    bpm: float,
    key_est: str,
    duration_sec: float,
    mel_db: np.ndarray,
    chroma_drop: np.ndarray,
    drop_start: float,
    drop_end: float,
    times: np.ndarray,
    harmonic: np.ndarray,
    percussive: np.ndarray,
    sub: np.ndarray,
    centroid: np.ndarray,
    kick_env: np.ndarray,
    onset: np.ndarray,
    chapters: list[Any],
    timbre_summary: str = "",
) -> Path:
    """Render 1024x640 3-panel Multi-View Visual-Acoustic Score Sheet for Turn-1 perception."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")
    fig, (ax1, ax2, ax3) = plt.subplots(
        3,
        1,
        figsize=(10.24, 6.40),
        dpi=100,
        gridspec_kw={"height_ratios": [1.25, 0.90, 0.95]},
        facecolor="#07090d",
    )

    # Panel 1: Full-song Log-Mel Spectrogram + chapter boundaries
    ax1.imshow(
        mel_db,
        aspect="auto",
        origin="lower",
        extent=[0.0, duration_sec, 0.0, 1.0],
        cmap="magma",
        interpolation="bilinear",
    )
    ax1.set_yticks([])
    ax1.set_ylabel("MEL", fontsize=8, color="#cbd5e1")
    header = f"PHASENRAUM v3 SCORE SHEET | {title[:42]} | {genre.upper()} | {bpm:.1f} BPM | {key_est} | {int(duration_sec // 60)}:{int(duration_sec % 60):02d}"
    if timbre_summary:
        header += f" | {timbre_summary[:48]}"
    ax1.set_title(header, fontsize=8.5, color="#f3ead8", pad=5)
    for ch in chapters:
        if ch.t_start > 0.5:
            ax1.axvline(ch.t_start, color="#f2c14e", linestyle="--", linewidth=1.0, alpha=0.85)
        mid = 0.5 * (ch.t_start + ch.t_end)
        ax1.text(
            mid,
            0.91,
            f"CH{ch.index + 1}:{ch.role.upper()}",
            ha="center",
            va="top",
            fontsize=7.2,
            color="#fff7e6",
            bbox={"facecolor": "#07090d", "alpha": 0.72, "edgecolor": "#f2c14e", "lw": 0.5, "pad": 1.3},
        )
    ax1.set_xlim(0.0, duration_sec)

    # Panel 2: Full-song HPSS Harmonic vs Percussive + Sub + Brightness
    ax2.set_facecolor("#0c1016")
    ax2.grid(color="#1d2532", linewidth=0.5)
    ax2.fill_between(times, 0, percussive, color="#ef5350", alpha=0.28, label="Percussive")
    ax2.fill_between(times, 0, harmonic, color="#38bdf8", alpha=0.25, label="Harmonic")
    ax2.plot(times, sub, color="#f59e0b", linewidth=1.2, label="Sub")
    ax2.plot(times, centroid, color="#e2e8f0", linewidth=0.9, alpha=0.75, label="Brightness")
    ax2.axvspan(drop_start, drop_end, color="#f43f5e", alpha=0.14)
    for ch in chapters:
        if ch.t_start > 0.5:
            ax2.axvline(ch.t_start, color="#f2c14e", linestyle="--", linewidth=0.75, alpha=0.55)
    ax2.set_xlim(0.0, duration_sec)
    ax2.set_ylim(-0.02, 1.08)
    ax2.set_ylabel("ARC", fontsize=8, color="#cbd5e1")
    ax2.legend(loc="upper right", ncol=4, fontsize=7, frameon=False)

    # Panel 3: Zoomed 4s Peak Drop Micro-Rhythm Chromagram + Kick/Onset Transients
    ax3.imshow(
        chroma_drop,
        aspect="auto",
        origin="lower",
        extent=[drop_start, drop_end, 0.0, 1.0],
        cmap="viridis",
        alpha=0.82,
        interpolation="nearest",
    )
    mask = (times >= drop_start) & (times <= drop_end)
    if np.any(mask):
        ax3.plot(times[mask], kick_env[mask], color="#ff4d6d", linewidth=1.6, label="Kick Env")
        ax3.plot(times[mask], onset[mask], color="#fef08a", linewidth=1.1, alpha=0.9, label="Onset Spike")
    ax3.set_xlim(drop_start, drop_end)
    ax3.set_ylim(0.0, 1.05)
    ax3.set_ylabel("DROP CHROMA", fontsize=7.5, color="#cbd5e1")
    ax3.set_xlabel(f"Peak Drop Micro-Rhythm Zoom ({drop_start:.1f}s - {drop_end:.1f}s): Pitch Chroma + Kick/Onset Transients", fontsize=7.8, color="#cbd5e1")
    ax3.legend(loc="upper right", ncol=2, fontsize=7, frameon=False)

    fig.tight_layout(pad=0.55)
    fig.savefig(str(out_path), dpi=100, facecolor="#07090d")
    plt.close(fig)
    return out_path


def analyze_v3_song(
    audio_path: str | Path,
    *,
    out_dir: str | Path,
    song_id: str | None = None,
    title: str | None = None,
    artist: str = "Unknown",
    genre: str = "electronic",
    license_str: str = "",
    source_url: str = "",
    fps: float = 10.0,
    max_duration_sec: float = 420.0,
    export_slices: bool = True,
    timbre_tags: dict[str, list[tuple[str, float]]] | None = None,
) -> V3SongProfile:
    """Decode full-length track, extract 10 Hz envelopes + chapters + 3-panel score sheet + WAV slices."""
    audio_path = Path(audio_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sr = 22050
    y, sr = _decode_audio_mono(audio_path, sr=sr, max_duration_sec=max_duration_sec)
    duration_sec = float(len(y) / sr)
    if duration_sec < 2.5:
        raise ValueError(f"Audio track too short ({duration_sec:.2f}s): {audio_path}")

    hop = 512
    S_power = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop)) ** 2
    S_harm, S_perc = librosa.decompose.hpss(S_power, margin=2.0)

    n_frames = S_power.shape[1]
    src_times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop)

    mel_basis = librosa.filters.mel(sr=sr, n_fft=2048, n_mels=64, fmin=24.0, fmax=11000.0)
    mel_spec = mel_basis @ S_power
    mel_db = librosa.power_to_db(mel_spec + 1e-10, ref=np.max)

    # Pitch chromagram for key estimation and zoomed drop micro-rhythm visualization
    chroma = librosa.feature.chroma_stft(S=S_power, sr=sr, hop_length=hop)
    chroma_mean = np.mean(chroma, axis=1)
    key_est = _estimate_key(chroma_mean)

    sub_raw = np.sqrt(np.mean(mel_spec[0:8], axis=0))
    low_mid_raw = np.sqrt(np.mean(mel_spec[8:22], axis=0))
    high_mid_raw = np.sqrt(np.mean(mel_spec[22:44], axis=0))
    high_raw = np.sqrt(np.mean(mel_spec[44:64], axis=0))

    rms_raw = librosa.feature.rms(S=np.sqrt(S_power), frame_length=2048, hop_length=hop)[0]
    rms_db = 20.0 * np.log10(np.maximum(rms_raw, 1e-6))
    dynamic_range_db = round(float(np.percentile(rms_db, 95) - np.percentile(rms_db, 10)), 2)

    harm_raw = np.sqrt(np.mean(S_harm, axis=0))
    perc_raw = np.sqrt(np.mean(S_perc, axis=0))
    perc_ratio = round(float(np.mean(perc_raw) / max(1e-6, float(np.mean(perc_raw) + np.mean(harm_raw)))), 3)

    cent_raw = librosa.feature.spectral_centroid(S=np.sqrt(S_power), sr=sr)[0]
    onset_raw = librosa.onset.onset_strength(S=librosa.power_to_db(S_perc + 1e-10), sr=sr, hop_length=hop)
    kick_raw = np.maximum(0.0, np.diff(sub_raw, prepend=sub_raw[0])) * 2.2 + sub_raw * 0.45

    try:
        tempo_arr = librosa.feature.tempo(onset_envelope=onset_raw, sr=sr, hop_length=hop)
        bpm = float(tempo_arr[0]) if tempo_arr.size else 124.0
        while bpm < 70.0:
            bpm *= 2.0
        while bpm > 185.0:
            bpm /= 2.0
        bpm = round(max(60.0, min(185.0, bpm)), 1)
    except Exception:
        bpm = 124.0

    n_dst = max(30, int(round(duration_sec * fps)))
    times_dst = np.linspace(0.0, duration_sec, n_dst, dtype=np.float32)

    sub = _norm01(_resample_curve(sub_raw, src_times, times_dst))
    low_mid = _norm01(_resample_curve(low_mid_raw, src_times, times_dst))
    high_mid = _norm01(_resample_curve(high_mid_raw, src_times, times_dst))
    high = _norm01(_resample_curve(high_raw, src_times, times_dst))
    energy = _norm01(_resample_curve(rms_raw, src_times, times_dst))
    harmonic = _norm01(_resample_curve(harm_raw, src_times, times_dst))
    percussive = _norm01(_resample_curve(perc_raw, src_times, times_dst))
    centroid = _norm01(_resample_curve(cent_raw, src_times, times_dst))
    onset = _norm01(_resample_curve(onset_raw, src_times, times_dst))
    kick_env = _norm01(_resample_curve(kick_raw, src_times, times_dst))

    from scipy.ndimage import gaussian_filter1d

    section_energy = _norm01(gaussian_filter1d(energy, sigma=max(8.0, fps * 4.0)))
    chapters = _segment_chapters(
        duration_sec, energy, sub, kick_env, harmonic, percussive, centroid, onset, fps=fps
    )

    peak_ch = max(chapters, key=lambda c: c.energy_mean)
    drop_mid = 0.5 * (peak_ch.t_start + peak_ch.t_end)
    drop_win = min(4.0, duration_sec * 0.45)
    drop_start = max(0.0, min(duration_sec - drop_win, drop_mid - 0.5 * drop_win))
    drop_end = min(duration_sec, drop_start + drop_win)
    c_i0 = max(0, min(n_frames - 2, int(np.searchsorted(src_times, drop_start))))
    c_i1 = max(c_i0 + 2, min(n_frames, int(np.searchsorted(src_times, drop_end))))
    chroma_drop = chroma[:, c_i0:c_i1]

    sid = song_id or audio_path.stem
    stitle = title or audio_path.stem.replace("_", " ").replace("-", " ").strip()

    rep_clips: dict[str, str] = {}
    if export_slices:
        slices_dir = out_dir / "slices"
        slices_dir.mkdir(parents=True, exist_ok=True)
        clip_len = min(6.0, max(2.0, duration_sec * 0.25))
        chosen: dict[str, float] = {
            "intro": min(max(0.0, chapters[0].t_start + 1.0), max(0.0, duration_sec - clip_len)),
            "drop": max(0.0, min(duration_sec - clip_len, drop_mid - 0.5 * clip_len)),
        }
        mid_chs = chapters[1:-1] if len(chapters) > 2 else chapters
        brk = min(mid_chs, key=lambda c: c.energy_mean)
        chosen["breakdown"] = max(0.0, min(duration_sec - clip_len, 0.5 * (brk.t_start + brk.t_end) - 0.5 * clip_len))
        for role, ts in chosen.items():
            s0 = int(ts * sr)
            s1 = min(len(y), s0 + int(clip_len * sr))
            seg = y[s0:s1]
            seg16 = librosa.resample(seg, orig_sr=sr, target_sr=16000) if len(seg) > 100 else seg
            wav_p = slices_dir / f"{sid}_{role}.wav"
            sf.write(str(wav_p), seg16, 16000, subtype="PCM_16")
            rep_clips[role] = str(wav_p.resolve())

    t_tags = timbre_tags or {}
    t_summary = ""
    if t_tags.get("drop"):
        t_summary = ", ".join(k for k, _ in t_tags["drop"][:3])

    sheet_path = _render_v3_score_sheet(
        out_dir / f"{sid}_score_sheet.png",
        title=stitle,
        genre=genre,
        bpm=bpm,
        key_est=key_est,
        duration_sec=duration_sec,
        mel_db=mel_db,
        chroma_drop=chroma_drop,
        drop_start=drop_start,
        drop_end=drop_end,
        times=times_dst,
        harmonic=harmonic,
        percussive=percussive,
        sub=sub,
        centroid=centroid,
        kick_env=kick_env,
        onset=onset,
        chapters=chapters,
        timbre_summary=t_summary,
    )

    def _rlist(arr: np.ndarray) -> list[float]:
        return [round(float(x), 4) for x in arr.tolist()]

    return V3SongProfile(
        song_id=sid,
        title=stitle,
        artist=artist,
        genre=genre,
        license=license_str,
        source_url=source_url,
        audio_path=str(audio_path),
        duration_sec=round(duration_sec, 2),
        bpm=bpm,
        key_estimate=key_est,
        dynamic_range_db=dynamic_range_db,
        percussive_ratio=perc_ratio,
        fps=fps,
        chapters=chapters,
        timbre_tags=t_tags,
        times=[round(float(x), 3) for x in times_dst.tolist()],
        sub=_rlist(sub),
        low_mid=_rlist(low_mid),
        high_mid=_rlist(high_mid),
        high=_rlist(high),
        energy=_rlist(energy),
        kick_env=_rlist(kick_env),
        onset=_rlist(onset),
        harmonic=_rlist(harmonic),
        percussive=_rlist(percussive),
        centroid=_rlist(centroid),
        section_energy=_rlist(section_energy),
        score_sheet_png_path=str(sheet_path.resolve()),
        representative_clips=rep_clips,
    )


def format_v3_profile_for_prompt(profile: V3SongProfile) -> str:
    """Compact acoustic, timbral, and structural chapter briefing for Turn 1."""
    lines = [
        f"SONG: {profile.title} | ARTIST: {profile.artist} | GENRE: {profile.genre.upper()}",
        (
            f"ACOUSTICS: {profile.bpm:.1f} BPM | KEY: {profile.key_estimate} | "
            f"DURATION: {profile.duration_sec:.1f}s | DYN_RANGE: {profile.dynamic_range_db:.1f} dB | "
            f"PERCUSSIVE_RATIO: {profile.percussive_ratio:.2f}"
        ),
    ]
    if profile.timbre_tags:
        t_parts = []
        for sec in ("intro", "drop", "breakdown"):
            tags = profile.timbre_tags.get(sec)
            if tags:
                t_parts.append(f"{sec}=[{', '.join(f'{k}:{v:.2f}' for k, v in tags[:4])}]")
        if t_parts:
            lines.append("LAION-CLAP TIMBRE PROFILE: " + " | ".join(t_parts))
    lines.append(f"DETECTED CHAPTERS ({len(profile.chapters)}):")
    for ch in profile.chapters:
        lines.append(
            f"- CH{ch.index + 1} [{ch.role.upper()}] {ch.t_start:.1f}s -> {ch.t_end:.1f}s "
            f"| energy={ch.energy_mean:.2f} (peak {ch.energy_peak:.2f}) | sub={ch.sub_mean:.2f} "
            f"| kick={ch.kick_punch:.2f} | harmonic={ch.harmonic_ratio:.2f} | bright={ch.brightness:.2f} "
            f"| onset={ch.onset_density:.2f}"
        )
    return "\n".join(lines)
