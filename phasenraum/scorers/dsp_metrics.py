"""Deterministic techno DSP health metrics and cross-modal audio-visual sync verifiers."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import stft

from phasenraum.schema import DspTelemetry, VisualSyncTelemetry


def _read_wav_mono(wav_path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        n_ch = wf.getnchannels()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)
    return data, sr


def _band_score(val: float, lo: float, hi: float, margin: float) -> float:
    if lo <= val <= hi:
        return 1.0
    if val < lo:
        return float(np.clip(1.0 - (lo - val) / max(margin, 1e-6), 0.0, 1.0))
    return float(np.clip(1.0 - (val - hi) / max(margin, 1e-6), 0.0, 1.0))


def evaluate_techno_dsp(wav_path: str | Path, target_bpm: float = 134.0) -> DspTelemetry:
    """Compute deterministic techno audio health metrics on a 16-bit WAV file."""
    y, sr = _read_wav_mono(wav_path)
    reasons: list[str] = []

    if y.size < sr * 2 or not np.all(np.isfinite(y)):
        return DspTelemetry(passed=False, reasons=["Audio shorter than 2s or contains NaN/Inf"])

    dc_offset = float(np.abs(np.mean(y)))
    y_centered = y - np.mean(y)
    rms = float(np.sqrt(np.mean(y_centered**2) + 1e-12))
    peak = float(np.max(np.abs(y_centered)) + 1e-12)
    rms_dbfs = float(20.0 * np.log10(rms))
    peak_dbfs = float(20.0 * np.log10(peak))
    crest_db = float(peak_dbfs - rms_dbfs)

    if rms_dbfs < -42.0:
        reasons.append(f"Audio effectively silent (RMS {rms_dbfs:.1f} dBFS)")
    if dc_offset > 0.04:
        reasons.append(f"Excessive DC offset ({dc_offset:.3f})")

    # STFT spectral analysis
    freqs, times, zxx = stft(y_centered, fs=sr, nperseg=1024, noverlap=512)
    mag_raw = np.abs(zxx)
    power = mag_raw**2

    # Compute spectral flatness EXCLUSIVELY on active frames (blocks silence-padded sine bypass)
    audible_mask = (freqs >= 30) & (freqs <= 12000)
    frame_power = np.sum(power[audible_mask], axis=0)
    max_fp = float(np.max(frame_power)) if frame_power.size else 0.0
    active_mask = frame_power > max(max_fp * 1e-4, 1e-12)
    active_frac = float(np.mean(active_mask)) if frame_power.size else 0.0
    if active_frac < 0.35:
        reasons.append(f"Audio mostly silent (active_frame_fraction={active_frac:.2f})")

    mag_aud = np.maximum(mag_raw[audible_mask][:, active_mask] if np.any(active_mask) else mag_raw[audible_mask], 1e-10)
    geo_mean = np.exp(np.mean(np.log(mag_aud), axis=0))
    arith_mean = np.mean(mag_aud, axis=0)
    flatness = float(np.median(geo_mean / np.maximum(arith_mean, 1e-10)))

    # Club frequency balance ratios
    total_pow = float(np.sum(power) + 1e-12)
    sub_mask = (freqs >= 20) & (freqs < 120)
    mid_mask = (freqs >= 120) & (freqs < 2500)
    high_mask = (freqs >= 2500) & (freqs < 12000)
    sub_ratio = float(np.sum(power[sub_mask]) / total_pow)
    mid_ratio = float(np.sum(power[mid_mask]) / total_pow)
    high_ratio = float(np.sum(power[high_mask]) / total_pow)

    # Onset flux envelope & BPM autocorrelation in techno window [118..154 BPM]
    mag = mag_raw + 1e-10
    flux = np.maximum(0.0, np.diff(np.log1p(mag * 40.0), axis=1)).sum(axis=0)
    flux_centered = flux - np.mean(flux)
    flux_norm = float(np.dot(flux_centered, flux_centered) + 1e-12)
    frame_rate = sr / 512.0  # ~86.13 Hz

    ac = np.correlate(flux_centered, flux_centered, mode="full")[len(flux_centered) - 1 :]
    ac = ac / flux_norm

    min_lag = max(1, int(round(frame_rate * 60.0 / 154.0)))
    max_lag = min(len(ac) - 1, int(round(frame_rate * 60.0 / 118.0)))
    if max_lag > min_lag:
        window_ac = ac[min_lag : max_lag + 1]
        best_idx = int(np.argmax(window_ac))
        best_lag = min_lag + best_idx
        beat_autocorr = float(np.clip(window_ac[best_idx], 0.0, 1.0))
        est_bpm = float(60.0 * frame_rate / best_lag)
    else:
        beat_autocorr = 0.0
        est_bpm = 0.0

    # Bar-level phrase evolution (compare 1-second spectral profiles across duration)
    n_secs = max(2, int(len(y_centered) // sr))
    sec_profiles = []
    frames_per_sec = max(1, mag.shape[1] // n_secs)
    for s in range(n_secs):
        sl = mag[:, s * frames_per_sec : (s + 1) * frames_per_sec]
        if sl.shape[1] > 0:
            prof = np.mean(sl, axis=1)
            prof = prof / (np.linalg.norm(prof) + 1e-8)
            sec_profiles.append(prof)
    if len(sec_profiles) >= 2:
        diffs = [
            float(1.0 - np.dot(sec_profiles[i], sec_profiles[i + 1]))
            for i in range(len(sec_profiles) - 1)
        ]
        mean_evo = float(np.mean(diffs))
        bar_evo_score = _band_score(mean_evo, 0.008, 0.30, 0.012)
    else:
        bar_evo_score = 0.0

    # Reject pure single-tone sine drones or pure white noise via hard checks
    if flatness < 0.0025:
        reasons.append(f"Audio too tonal/single-sine (spectral flatness {flatness:.4f})")
    if flatness > 0.55:
        reasons.append(f"Audio too noise-like/harsh (spectral flatness {flatness:.3f})")
    if crest_db < 3.4:
        reasons.append(f"Audio brickwalled/flat drone (crest factor {crest_db:.2f} dB)")

    # Composite techno DSP health score in [0, 1]
    s_headroom = _band_score(peak_dbfs, -7.5, -0.3, 6.0) * _band_score(rms_dbfs, -22.0, -6.5, 10.0)
    s_crest = _band_score(crest_db, 5.5, 19.0, 4.0)
    s_flat = _band_score(flatness, 0.006, 0.38, 0.08)
    s_sub = _band_score(sub_ratio, 0.12, 0.86, 0.12)
    s_non_sub = _band_score(mid_ratio + high_ratio, 0.12, 0.88, 0.12)
    s_groove = float(np.clip(beat_autocorr / 0.35, 0.0, 1.0))
    bpm_err = min(abs(est_bpm - target_bpm), abs(est_bpm - target_bpm * 0.5), abs(est_bpm - target_bpm * 2.0))
    s_bpm = float(np.clip(1.0 - bpm_err / 18.0, 0.0, 1.0)) if est_bpm > 0 else 0.0

    dsp_health = (
        0.18 * s_headroom
        + 0.16 * s_crest
        + 0.18 * s_flat
        + 0.14 * (0.5 * s_sub + 0.5 * s_non_sub)
        + 0.16 * s_groove
        + 0.08 * s_bpm
        + 0.10 * bar_evo_score
    )

    passed = len(reasons) == 0
    return DspTelemetry(
        passed=passed,
        reasons=reasons,
        rms_dbfs=round(rms_dbfs, 2),
        peak_dbfs=round(peak_dbfs, 2),
        dc_offset=round(dc_offset, 4),
        crest_factor_db=round(crest_db, 2),
        spectral_flatness=round(flatness, 4),
        sub_energy_ratio=round(sub_ratio, 4),
        mid_energy_ratio=round(mid_ratio, 4),
        high_energy_ratio=round(high_ratio, 4),
        estimated_bpm=round(est_bpm, 2),
        beat_autocorr_peak=round(beat_autocorr, 4),
        bar_evolution_score=round(bar_evo_score, 4),
        dsp_health_score=round(float(np.clip(dsp_health, 0.0, 1.0)) if passed else 0.0, 4),
    )


def _max_lag_corr(a: np.ndarray, b: np.ndarray, max_lag: int = 3) -> tuple[float, int]:
    """Normalized cross-correlation peak within +-max_lag frames (+-100ms at 30fps)."""
    if len(a) < 10 or len(b) < 10:
        return 0.0, 0
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    sa = float(np.std(a0))
    sb = float(np.std(b0))
    if sa < 1e-6 or sb < 1e-6:
        return 0.0, 0
    best_r = 0.0
    best_lag = 0
    n = min(len(a0), len(b0))
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            x = a0[: n - lag]
            y = b0[lag:n]
        else:
            x = a0[-lag:n]
            y = b0[: n + lag]
        if len(x) < 8:
            continue
        r = float(np.dot(x, y) / (len(x) * sa * sb + 1e-10))
        if r > best_r:
            best_r = r
            best_lag = lag
    return float(np.clip(best_r, 0.0, 1.0)), best_lag


def _channel_strobe_score(sig: np.ndarray, fps: float = 30.0) -> float:
    """Detect photosensitive flashes (3-15 Hz) via both multi-lag alternation and FFT flash amplitude."""
    if sig.size < 12:
        return 0.0
    d1 = np.diff(sig)
    # Period-2 (15 Hz) rapid sign flip
    alt1 = (d1[:-1] * d1[1:] < -0.009) & (np.abs(d1[:-1]) > 0.095) & (np.abs(d1[1:]) > 0.095)
    r_alt1 = float(np.sum(alt1)) / max(1, len(d1) - 1)
    # Period-4 (7.5 Hz) lag-2 sign flip (e.g. 2 frames bright, 2 frames dark)
    d2 = sig[2:] - sig[:-2]
    alt2 = (d2[:-2] * d2[2:] < -0.012) & (np.abs(d2[:-2]) > 0.11) & (np.abs(d2[2:]) > 0.11)
    r_alt2 = float(np.sum(alt2)) / max(1, len(d2) - 2)
    # Single-frame extreme flash jump
    extreme = float(np.mean(np.abs(d1) > 0.25))
    # 4.5-15 Hz sustained sinusoidal/square flash amplitude (RMS amplitude > 0.085 in seizure band)
    x = sig - np.mean(sig)
    spec = np.abs(np.fft.rfft(x)) / max(1, len(x))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fps)
    seizure_band = (freqs >= 4.5) & (freqs <= 15.0)
    band_rms = float(np.sqrt(np.sum(2.0 * (spec[seizure_band] ** 2)))) if np.any(seizure_band) else 0.0
    r_fft = float(np.clip((band_rms - 0.075) / 0.10, 0.0, 1.0))
    return float(max(r_alt1, r_alt2, extreme, r_fft))


def evaluate_visual_sync(
    audio_frames: list[dict[str, Any]],
    visual_series: dict[str, np.ndarray],
    spatial_variance: float,
    radial_depth_score: float,
    silent_l1_diff: float,
    swapped_audio_l1_diff: float,
    param_l1_diffs: list[float],
) -> VisualSyncTelemetry:
    """Compute spatially grounded cross-modal sync, multi-band strobe anti-cheat, and param editability."""
    reasons: list[str] = []

    if spatial_variance < 1e-4:
        reasons.append(f"Rendered frames are blank/solid color (spatial_variance={spatial_variance:.6f})")

    # Spatial motion (mean-luminance-centered) and spatial edge energy block uniform-tint hacks
    v_flow = visual_series["motion_l1"]
    v_edge = visual_series["edge_energy"]
    v_lum = visual_series["mean_lum"]
    raw_motion = visual_series.get("raw_motion_l1", v_flow)

    temporal_delta_mean = float(np.mean(v_flow)) if v_flow.size else 0.0
    max_frame_l1 = float(np.max(raw_motion)) if raw_motion.size else 0.0

    # Multi-channel & spatial-quadrant strobe anti-cheat (3-15 Hz + isoluminant RGB + split-screen)
    strobe_candidates = [_channel_strobe_score(v_lum)]
    mean_rgb = visual_series.get("mean_rgb")
    if mean_rgb is not None and mean_rgb.ndim == 2 and mean_rgb.shape[1] == 3:
        for ch in range(3):
            strobe_candidates.append(_channel_strobe_score(mean_rgb[:, ch]))
    quad_lum = visual_series.get("quad_lum")
    if quad_lum is not None and quad_lum.ndim == 2:
        for q in range(quad_lum.shape[1]):
            strobe_candidates.append(_channel_strobe_score(quad_lum[:, q]))
    strobe_ratio = float(max(strobe_candidates))

    audio_signals = {
        "energy": np.array([f["energy"] for f in audio_frames], dtype=np.float32),
        "sub": np.array([f["sub"] for f in audio_frames], dtype=np.float32),
        "low_mid": np.array([f["low_mid"] for f in audio_frames], dtype=np.float32),
        "high_mid": np.array([f["high_mid"] for f in audio_frames], dtype=np.float32),
        "high": np.array([f["high"] for f in audio_frames], dtype=np.float32),
        "onset": np.array([f["onset"] for f in audio_frames], dtype=np.float32),
        "kick_env": np.array([f["kick_env"] for f in audio_frames], dtype=np.float32),
    }
    # Strictly spatial targets (raw global luminance v_lum excluded to prevent flat brightness-tint hacks)
    visual_targets = [v_flow, v_edge]

    start = min(4, max(0, len(v_flow) - 12))
    best_r = 0.0
    best_band = ""
    best_lag = 0
    for band_name, a_sig in audio_signals.items():
        for v_sig in visual_targets:
            n = min(len(a_sig), len(v_sig))
            r, lag = _max_lag_corr(a_sig[start:n], v_sig[start:n], max_lag=3)
            if r > best_r:
                best_r = r
                best_band = band_name
                best_lag = lag

    # Counterfactual anti-metronome check (computed on mean-centered spatial frames)
    cf_ok = (silent_l1_diff >= 0.03) and (swapped_audio_l1_diff >= 0.02)
    cf_mult = 1.0 if cf_ok else 0.0
    if not cf_ok:
        reasons.append(
            f"Failed counterfactual audio reactivity (silent_diff={silent_l1_diff:.4f}, "
            f"swapped_diff={swapped_audio_l1_diff:.4f})"
        )

    strobe_mult = 1.0
    if strobe_ratio > 0.35 or max_frame_l1 > 0.50:
        strobe_mult = 0.15
        reasons.append(
            f"Strobe anti-cheat triggered (strobe_ratio={strobe_ratio:.3f}, max_frame_l1={max_frame_l1:.3f})"
        )

    motion_score = _band_score(temporal_delta_mean, 0.008, 0.16, 0.008)
    raw_sync = 0.72 * best_r + 0.18 * motion_score + 0.10 * radial_depth_score
    av_sync_score = float(np.clip(raw_sync * cf_mult * strobe_mult, 0.0, 1.0))

    valid_perts = [0.015 <= d <= 0.55 for d in param_l1_diffs]
    param_valid = len(param_l1_diffs) > 0 and all(valid_perts)
    if param_l1_diffs:
        per_scores = [_band_score(d, 0.03, 0.32, 0.03) for d in param_l1_diffs]
        param_edit_score = float(np.mean(per_scores))
    else:
        param_edit_score = 0.0

    passed = (spatial_variance >= 1e-4) and cf_ok and (strobe_mult > 0.5)
    return VisualSyncTelemetry(
        passed=passed,
        reasons=reasons,
        spatial_variance=round(float(spatial_variance), 5),
        temporal_delta_mean=round(temporal_delta_mean, 5),
        max_frame_l1=round(max_frame_l1, 5),
        strobe_ratio=round(strobe_ratio, 4),
        radial_depth_score=round(float(radial_depth_score), 4),
        best_band_xcorr=round(best_r, 4),
        best_band_name=best_band,
        best_lag_frames=best_lag,
        silent_l1_diff=round(float(silent_l1_diff), 4),
        swapped_audio_l1_diff=round(float(swapped_audio_l1_diff), 4),
        counterfactual_multiplier=cf_mult,
        param_perturbation_valid=param_valid,
        param_l1_diffs=[round(float(d), 4) for d in param_l1_diffs],
        av_sync_score=round(av_sync_score, 4),
        param_edit_score=round(param_edit_score, 4),
    )
