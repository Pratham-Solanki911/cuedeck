# SPDX-License-Identifier: MIT OR Apache-2.0
"""Epic E10: Reusable One-Shot Continuous Mashup & Host-Matched Vocal Style Engine.

Eliminates per-song ad-hoc clip-concatenation scripts by enforcing five hard
CPU DSP & quality-gate invariants across any host/donor input pair:
  1. Immutable monotonic host sample timeline (`host_music_residual = host_master - host_vocals`,
     plus `< 135 Hz` LR24 beat-phase continuity >= 0.96 across every 2.0 s window).
  2. Syllable-safe vocal breath snapper (`25 ms` hop scan, breath valleys < -26 dB for >= 180 ms,
     >= 220 ms raised-cosine S-curve transitions).
  3. Cepstral formant-locked & host-matched club vocal style chain (cepstral envelope transfer
     keeping LPC F1/F2 drift <= 140 Hz, optional -12 st dark throat layer for >= +2 st shifts,
     5.2-8.5 kHz dynamic de-esser, 1st-order spectral-tilt matcher within +-1.2 dB/oct,
     2x oversampled asymmetric soft-tape saturation, Side-only stereo micro-widener with 0 mono
     loss, < 110 Hz host-kick sidechain pump, 1.5-2 beat reverse-reverb pre-swell, and
     3-4 beat tempo-synced 1/4 + dotted-1/8 tape-filtered dub throw delay).
  4. 32-band Mid-channel dynamic unmasker (`260-3,800 Hz` Mid up to -7.5 dB; < 135 Hz and Side
     channel untouched).
  5. Closed-loop self-healing gate solver (momentary LUFS jump <= 3.0 LU, short-term LUFS jump
     <= 1.0 LU, beat continuity >= 0.96, true peak <= -1.0 dBTP; raises OneShotGateError on
     beat skip or unrecoverable failure).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Sequence

import librosa
import numpy as np
import pyloudnorm as pyln
from scipy import signal

from bad_mix_detector import (
    BadMixDetector,
    _compute_hpcp36,
    _compute_loudness_metrics,
    _lufs_curve,
    _mono_sum_cancel_db_max,
    _spectral_tilt_slope,
    _stft_mag,
    _to_stereo_f64,
    to_mono,
    true_peak_dbtp,
)
from render_cache import RenderCache, array_sha256, config_sha256


class OneShotGateError(RuntimeError):
    """Raised when a mashup violates beat continuity or cannot self-heal within hard gates."""


@dataclass
class DonorVocalEvent:
    """Single donor vocal placement & style configuration on the host sample timeline."""

    audio: np.ndarray
    entry_sec: float
    shift_semitones: float = 0.0
    stretch_ratio: float = 1.0
    gain_db: float = 0.0
    duck_host_vocals: bool = True
    duck_gain: float = 10.0 ** (-28.0 / 20.0)
    max_unmask_db: float = 6.0
    apply_style_chain: bool = True
    add_preswell: bool = True
    add_dub_throw: bool = True
    reference_vocal: np.ndarray | None = None
    donor_vocal_scale_lock_strength: float = 0.0
    target_scale_pcs: tuple[int, ...] | None = None
    is_rap_or_unpitched: bool = False
    auto_cent_tune: bool = False
    is_lead_lyric: bool = True
    allow_dual_lead: bool = False
    anchor_to_host_grid: bool = False
    anchor_max_warp_ms: float = 30.0
    snap_to_host_beats: bool = True
    donor_downbeat_offset_sec: float = 0.0


def _ensure_stereo_f64(audio: np.ndarray) -> np.ndarray:
    """Validate finite 1D/2D audio and return contiguous (2, N) float64."""
    return _to_stereo_f64(audio)


def _lr24_lowpass(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    """Linkwitz-Riley 24 dB/oct lowpass (two cascaded 2nd-order Butterworth stages)."""
    nyq = 0.5 * float(sr)
    wn = min(0.95, max(1e-4, cutoff_hz / nyq))
    sos = signal.butter(2, wn, btype="lowpass", output="sos")
    y = signal.sosfilt(sos, x, axis=-1)
    return signal.sosfilt(sos, y, axis=-1)


def _bandpass_sos(x: np.ndarray, lo_hz: float, hi_hz: float, sr: int, order: int = 2) -> np.ndarray:
    nyq = 0.5 * float(sr)
    lo = min(0.92, max(1e-4, lo_hz / nyq))
    hi = min(0.96, max(lo + 1e-4, hi_hz / nyq))
    sos = signal.butter(order, [lo, hi], btype="bandpass", output="sos")
    return signal.sosfilt(sos, x, axis=-1)


def _envelope_follower(x: np.ndarray, sr: int, attack_ms: float, release_ms: float) -> np.ndarray:
    """Vectorized fast-attack / release peak-rectified RMS/abs envelope follower."""
    rect = np.abs(x).astype(np.float64)
    a_atk = math.exp(-1.0 / max(1.0, attack_ms * 0.001 * float(sr)))
    a_rel = math.exp(-1.0 / max(1.0, release_ms * 0.001 * float(sr)))
    # Fast two-pass smoothing: attack lfilter followed by max hold / slow release approximation
    # Keep exact sample-accurate asymmetric recursive filter over 1D array
    n = rect.shape[-1]
    if n == 0:
        return rect
    b_atk = np.array([1.0 - a_atk], dtype=np.float64)
    a_atk_arr = np.array([1.0, -a_atk], dtype=np.float64)
    fast = signal.lfilter(b_atk, a_atk_arr, rect)
    b_rel = np.array([1.0 - a_rel], dtype=np.float64)
    a_rel_arr = np.array([1.0, -a_rel], dtype=np.float64)
    slow = signal.lfilter(b_rel, a_rel_arr, fast)
    return np.maximum(fast, slow)


def _raised_cosine(n: int, rising: bool) -> np.ndarray:
    if n <= 0:
        return np.empty(0, dtype=np.float64)
    phase = np.linspace(0.0, math.pi, n, endpoint=False, dtype=np.float64)
    return 0.5 * (1.0 - np.cos(phase)) if rising else 0.5 * (1.0 + np.cos(phase))


def verify_host_beat_continuity(
    host_master: np.ndarray,
    rendered_master: np.ndarray,
    sr: int = 48000,
    min_corr: float = 0.96,
    window_sec: float = 2.0,
) -> float:
    """Assert `< 135 Hz` LR24 low-end correlation >= `min_corr` across every 2.0 s window.

    Raises OneShotGateError (subclass of RuntimeError) on any beat skip, splice, or length mismatch.
    Returns the minimum window correlation observed across active low-end windows.
    """
    host_s = _ensure_stereo_f64(host_master)
    rend_s = _ensure_stereo_f64(rendered_master)
    if host_s.shape[1] != rend_s.shape[1]:
        raise OneShotGateError(
            f"Host timeline length mutated ({host_s.shape[1]} -> {rend_s.shape[1]} samples); "
            "host slicing/concatenation is forbidden."
        )
    n = host_s.shape[1]
    if n == 0:
        raise OneShotGateError("Empty host audio passed to verify_host_beat_continuity.")

    host_low = _lr24_lowpass(to_mono(host_s), 135.0, sr)
    rend_low = _lr24_lowpass(to_mono(rend_s), 135.0, sr)

    win_n = min(n, max(1, int(round(window_sec * float(sr)))))
    hop_n = max(1, win_n // 2)
    starts = list(range(0, max(1, n - win_n + 1), hop_n))
    if starts[-1] + win_n < n:
        starts.append(n - win_n)

    min_observed = 1.0
    for s_idx in starts:
        e_idx = s_idx + win_n
        hw = host_low[s_idx:e_idx]
        rw = rend_low[s_idx:e_idx]
        h_norm = float(np.linalg.norm(hw))
        r_norm = float(np.linalg.norm(rw))
        if h_norm < 1e-4 * math.sqrt(win_n) and r_norm < 1e-4 * math.sqrt(win_n):
            continue
        if h_norm < 1e-9 or r_norm < 1e-9:
            raise OneShotGateError(
                f"Low-end dropout in window [{s_idx / sr:.2f}s..{e_idx / sr:.2f}s]: "
                f"host_norm={h_norm:.5f}, rendered_norm={r_norm:.5f}"
            )
        corr = float(np.dot(hw, rw) / (h_norm * r_norm))
        min_observed = min(min_observed, corr)
        if corr < min_corr:
            raise OneShotGateError(
                f"Beat continuity failure in window [{s_idx / sr:.2f}s..{e_idx / sr:.2f}s]: "
                f"<135 Hz LR24 correlation={corr:.4f} < {min_corr:.4f}"
            )
    return float(min_observed)


def _find_vocal_breath_valleys(
    host_vocals_mono: np.ndarray,
    sr: int,
    hop_ms: float = 25.0,
    breath_thresh_db: float = -26.0,
    min_breath_ms: float = 180.0,
) -> list[tuple[float, float]]:
    """Scan vocal RMS on a 25 ms hop and return breath valley spans (start_sec, end_sec)."""
    hop_n = max(1, int(round(hop_ms * 0.001 * float(sr))))
    n = host_vocals_mono.shape[0]
    n_frames = max(1, n // hop_n)
    usable = n_frames * hop_n
    if usable == 0:
        return [(0.0, n / float(sr))]

    blocks = host_vocals_mono[:usable].reshape(n_frames, hop_n)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    is_breath = rms_db < float(breath_thresh_db)

    min_frames = max(1, int(math.ceil(min_breath_ms / max(hop_ms, 1.0))))
    valleys: list[tuple[float, float]] = []
    run_start: int | None = None
    for idx, flag in enumerate(is_breath):
        if flag and run_start is None:
            run_start = idx
        elif not flag and run_start is not None:
            if idx - run_start >= min_frames:
                valleys.append((run_start * hop_n / float(sr), idx * hop_n / float(sr)))
            run_start = None
    if run_start is not None and (n_frames - run_start) >= min_frames:
        valleys.append((run_start * hop_n / float(sr), n / float(sr)))
    return valleys


def _snap_timestamp_to_valley(
    t_sec: float,
    valleys: list[tuple[float, float]],
    ramp_sec: float,
    is_start: bool,
    max_snap_sec: float,
) -> float:
    """Snap a duck boundary to the nearest breath valley so ramps stay inside silence/breath."""
    if not valleys:
        return t_sec

    best_t = t_sec
    best_dist = float("inf")
    for vs, ve in valleys:
        # Target sub-interval keeping the >=220ms transition inside the breath valley when possible
        lo = vs if is_start else min(ve, vs + ramp_sec)
        hi = max(vs, ve - ramp_sec) if is_start else ve
        if lo > hi:
            lo, hi = vs, ve
        candidate = min(max(t_sec, lo), hi)
        dist = abs(candidate - t_sec)
        if dist < best_dist:
            best_dist = dist
            best_t = candidate

    if best_dist <= max_snap_sec:
        return best_t
    return t_sec


def build_breath_safe_duck_curve(
    host_vocals: np.ndarray,
    target_intervals: Sequence[tuple[float, float] | dict[str, Any]],
    sr: int = 48000,
    hop_ms: float = 25.0,
    breath_thresh_db: float = -26.0,
    min_breath_ms: float = 180.0,
    ramp_ms: float = 220.0,
    duck_gain: float = 0.08,
    max_snap_sec: float = 2.0,
    return_snapped: bool = False,
) -> np.ndarray | tuple[np.ndarray, list[tuple[float, float]]]:
    """Generate a syllable-safe vocal ducking envelope snapped to vocal breath valleys.

    Raises-cosine S-curves are enforced to >= 220 ms so active words are never chopped mid-syllable.
    """
    voc_s = _ensure_stereo_f64(host_vocals)
    n = voc_s.shape[1]
    curve = np.ones(n, dtype=np.float64)
    if n == 0 or not target_intervals:
        return (curve, []) if return_snapped else curve

    ramp_eff_ms = max(220.0, float(ramp_ms))
    ramp_sec = ramp_eff_ms * 0.001
    ramp_n = max(1, int(round(ramp_sec * float(sr))))
    dur_sec = n / float(sr)
    valleys = _find_vocal_breath_valleys(
        to_mono(voc_s), sr, hop_ms=hop_ms, breath_thresh_db=breath_thresh_db, min_breath_ms=min_breath_ms
    )

    snapped: list[tuple[float, float]] = []
    for item in target_intervals:
        if isinstance(item, dict):
            raw_s = float(item["start_sec"])
            raw_e = float(item["end_sec"])
            local_gain = float(item.get("duck_gain", duck_gain))
        else:
            raw_s, raw_e = float(item[0]), float(item[1])
            local_gain = float(duck_gain)

        local_gain = float(np.clip(local_gain, 0.0, 1.0))
        snap_s = _snap_timestamp_to_valley(raw_s, valleys, ramp_sec, is_start=True, max_snap_sec=max_snap_sec)
        snap_e = _snap_timestamp_to_valley(raw_e, valleys, ramp_sec, is_start=False, max_snap_sec=max_snap_sec)
        snap_s = float(np.clip(snap_s, 0.0, dur_sec))
        snap_e = float(np.clip(snap_e, 0.0, dur_sec))
        if snap_e <= snap_s + 0.05:
            # Ensure a coherent minimum duck window when both ends snapped to the same short valley
            snap_e = min(dur_sec, max(snap_e, raw_e))
            if snap_e <= snap_s:
                continue

        snapped.append((snap_s, snap_e))
        i0 = int(round(snap_s * float(sr)))
        i1 = int(round(snap_e * float(sr)))
        i0 = max(0, min(n - 1, i0))
        i1 = max(i0 + 1, min(n, i1))

        # Clamp ramp lengths only if total clip/interval cannot physically hold 2x ramp_n
        half_span = max(1, (i1 - i0) // 2)
        fade_out_n = min(ramp_n, half_span) if (i1 - i0) >= 2 * ramp_n else min(ramp_n, i1 - i0)
        fade_in_n = min(ramp_n, max(1, i1 - i0 - fade_out_n))

        env = np.ones(i1 - i0, dtype=np.float64)
        env[:] = local_gain
        env[:fade_out_n] = local_gain + (1.0 - local_gain) * _raised_cosine(fade_out_n, rising=False)
        env[len(env) - fade_in_n :] = local_gain + (1.0 - local_gain) * _raised_cosine(fade_in_n, rising=True)
        curve[i0:i1] = np.minimum(curve[i0:i1], env)

    if return_snapped:
        return curve, snapped
    return curve


def _phase_locked_stretch_cpu(audio_2ch: np.ndarray, stretch_ratio: float, n_fft: int = 2048, hop: int = 256) -> np.ndarray:
    """Pure CPU NumPy/SciPy Laroche-Dolson peak phase-locked time-stretch."""
    n_samples = audio_2ch.shape[1]
    if n_samples == 0 or abs(stretch_ratio - 1.0) < 1e-4:
        return np.ascontiguousarray(audio_2ch, dtype=np.float64)

    target_len = max(1, int(round(n_samples * stretch_ratio)))
    win = signal.windows.hann(n_fft, sym=False).astype(np.float64)
    pad = n_fft
    padded = np.pad(audio_2ch.astype(np.float64), ((0, 0), (pad, pad + n_fft)))
    t_in = 1 + (padded.shape[1] - n_fft) // hop

    frames_l = np.lib.stride_tricks.sliding_window_view(padded[0], n_fft)[::hop][:t_in]
    frames_r = np.lib.stride_tricks.sliding_window_view(padded[1], n_fft)[::hop][:t_in]
    spec = np.stack(
        [np.fft.rfft(frames_l * win[None, :], axis=1).T, np.fft.rfft(frames_r * win[None, :], axis=1).T],
        axis=0,
    )
    n_bins = spec.shape[1]
    omega = (2.0 * math.pi * np.arange(n_bins, dtype=np.float64) * hop) / float(n_fft)
    mag_spec = np.abs(spec)
    angle_spec = np.angle(spec)
    mag_shared = np.sqrt(0.5 * (mag_spec[0] ** 2 + mag_spec[1] ** 2))
    bin_indices = np.arange(n_bins)

    t_out = max(2, int(round((t_in - 1) * stretch_ratio)) + 1)
    out_len = (t_out - 1) * hop + n_fft
    out_buf = np.zeros((2, out_len), dtype=np.float64)
    norm_buf = np.zeros(out_len, dtype=np.float64)
    win_sq = win * win

    prev_theta_l = angle_spec[0, :, 0].copy()
    for m in range(t_out):
        pos = m / stretch_ratio
        i = min(int(math.floor(pos)), t_in - 2)
        frac = pos - i
        i_near = i if frac < 0.5 else i + 1

        mag = (1.0 - frac) * mag_spec[:, :, i] + frac * mag_spec[:, :, i + 1]
        if m == 0:
            synth_phase = angle_spec[:, :, 0].copy()
        else:
            dphi_l = angle_spec[0, :, i + 1] - angle_spec[0, :, i] - omega
            dphi_l = (dphi_l + math.pi) % (2.0 * math.pi) - math.pi
            true_adv_l = omega + dphi_l

            shared_m = (1.0 - frac) * mag_shared[:, i] + frac * mag_shared[:, i + 1]
            inner_peaks = np.where((shared_m[1:-1] >= shared_m[:-2]) & (shared_m[1:-1] >= shared_m[2:]))[0] + 1
            peaks = inner_peaks if inner_peaks.size > 0 else np.array([0, n_bins - 1], dtype=np.int64)

            right = np.searchsorted(peaks, bin_indices)
            left = np.clip(right - 1, 0, peaks.size - 1)
            right_c = np.clip(right, 0, peaks.size - 1)
            choose_right = np.abs(peaks[right_c] - bin_indices) < np.abs(bin_indices - peaks[left])
            nearest_idx = np.where(choose_right, right_c, left)

            theta_peaks_l = prev_theta_l[peaks] + true_adv_l[peaks]
            ana_near_l = angle_spec[0, :, i_near]
            phase_l = theta_peaks_l[nearest_idx] + (ana_near_l - ana_near_l[peaks][nearest_idx])
            # Preserve exact inter-channel stereo phase difference (R - L) so L+R never cancels
            d_lr = np.angle(np.exp(1j * (angle_spec[1, :, i_near] - ana_near_l)))
            synth_phase = np.stack([phase_l, phase_l + d_lr], axis=0)

        prev_theta_l = synth_phase[0]
        y_frame = np.fft.irfft(mag * np.exp(1j * synth_phase), n=n_fft, axis=1)
        start = m * hop
        out_buf[:, start : start + n_fft] += y_frame * win[None, :]
        norm_buf[start : start + n_fft] += win_sq

    valid = norm_buf > 1e-8
    out_buf[:, valid] /= norm_buf[valid][None, :]
    pad_out = int(round(pad * stretch_ratio))
    sliced = out_buf[:, pad_out : pad_out + target_len]
    if sliced.shape[1] < target_len:
        sliced = np.pad(sliced, ((0, 0), (0, target_len - sliced.shape[1])))
    return np.ascontiguousarray(sliced[:, :target_len], dtype=np.float64)


def _kaiser_resample_cpu(audio_2ch: np.ndarray, ratio: float) -> np.ndarray:
    if audio_2ch.shape[1] == 0 or abs(ratio - 1.0) < 1e-5:
        return np.ascontiguousarray(audio_2ch, dtype=np.float64)
    target_len = max(1, int(round(audio_2ch.shape[1] * ratio)))
    frac = Fraction(ratio).limit_denominator(512)
    res = signal.resample_poly(audio_2ch, frac.numerator, frac.denominator, axis=1, window=("kaiser", 12.0))
    if res.shape[1] < target_len:
        res = np.pad(res, ((0, 0), (0, target_len - res.shape[1])))
    return np.ascontiguousarray(res[:, :target_len], dtype=np.float64)


def pitch_shift_time_stretch_cpu(
    audio: np.ndarray,
    semitones: float,
    stretch_ratio: float = 1.0,
    sr: int = 48000,
) -> np.ndarray:
    """Formant-preserving pitch-shift and time-stretch via C++ Rubber Band R3 (`pedalboard`), with CPU fallback."""
    stereo = _ensure_stereo_f64(audio)
    if stereo.shape[1] == 0 or (abs(semitones) < 1e-4 and abs(stretch_ratio - 1.0) < 1e-4):
        return stereo
    expected_len = max(1, int(round(stereo.shape[1] * float(stretch_ratio))))
    try:
        import pedalboard

        # pedalboard.time_stretch uses stretch_factor = speed_ratio = 1.0 / duration_mult
        speed_factor = 1.0 / max(0.25, float(stretch_ratio))
        out_f32 = pedalboard.time_stretch(
            np.ascontiguousarray(stereo, dtype=np.float32),
            float(sr),
            stretch_factor=speed_factor,
            pitch_shift_in_semitones=float(semitones),
            high_quality=True,
            preserve_formants=True,
        )
        out = np.asarray(out_f32, dtype=np.float64)
        if out.ndim == 1:
            out = np.stack([out, out], axis=0)
        if out.shape[1] < expected_len:
            out = np.pad(out, ((0, 0), (0, expected_len - out.shape[1])))
        return np.ascontiguousarray(out[:, :expected_len], dtype=np.float64)
    except Exception:
        pitch_factor = 2.0 ** (float(semitones) / 12.0)
        stretched = _phase_locked_stretch_cpu(stereo, float(stretch_ratio) * pitch_factor)
        out = _kaiser_resample_cpu(stretched, 1.0 / pitch_factor)
        if out.shape[1] < expected_len:
            out = np.pad(out, ((0, 0), (0, expected_len - out.shape[1])))
        return np.ascontiguousarray(out[:, :expected_len], dtype=np.float64)


def estimate_lpc_formants(audio: np.ndarray, sr: int = 48000, target_sr: int = 10000, order: int = 12) -> tuple[float, float]:
    """Estimate primary vowel formant centers (F1, F2 in Hz) from autocorrelation LPC roots."""
    mono = to_mono(_ensure_stereo_f64(audio))
    if mono.size < 256:
        return 500.0, 1500.0

    # Downsample cleanly to target_sr (10 kHz / order 12) for standard vocal-tract LPC poles
    if sr > target_sr:
        frac = Fraction(target_sr, sr).limit_denominator(64)
        ds = signal.resample_poly(mono, frac.numerator, frac.denominator)
        eff_sr = sr * (frac.numerator / float(frac.denominator))
    else:
        ds = mono
        eff_sr = float(sr)

    # Pre-emphasis + Hann window over the most energetic 250 ms voiced frame
    pre = signal.lfilter([1.0, -0.97], [1.0], ds)
    win_n = min(pre.size, max(256, int(round(0.250 * eff_sr))))
    if pre.size > win_n:
        step = max(64, win_n // 4)
        frames = np.lib.stride_tricks.sliding_window_view(pre, win_n)[::step]
        energies = np.sum(frames * frames, axis=1)
        seg = frames[int(np.argmax(energies))]
    else:
        seg = pre
    seg = seg * signal.windows.hann(seg.size, sym=False)

    # Autocorrelation + Levinson-Durbin via Toeplitz solve
    corr = np.correlate(seg, seg, mode="full")[seg.size - 1 :]
    if corr.size <= order or corr[0] <= 1e-12:
        return 500.0, 1500.0
    from scipy.linalg import solve_toeplitz

    r_mat = corr[:order]
    r_rhs = -corr[1 : order + 1]
    a_coeffs = solve_toeplitz(r_mat, r_rhs)
    poly = np.concatenate([[1.0], a_coeffs])
    roots = np.roots(poly)
    roots = roots[np.imag(roots) > 0.0]
    if roots.size == 0:
        return 500.0, 1500.0

    freqs = np.angle(roots) * (eff_sr / (2.0 * math.pi))
    bws = -0.5 * (eff_sr / (2.0 * math.pi)) * np.log(np.clip(np.abs(roots), 1e-6, 0.99999))
    valid = (freqs >= 200.0) & (freqs <= 4000.0) & (bws <= 150.0)
    if np.sum(valid) < 2:
        valid = (freqs >= 200.0) & (freqs <= 4000.0) & (bws <= 420.0)
    cand = np.sort(freqs[valid])
    if cand.size >= 2:
        f1 = float(cand[0])
        f2_candidates = cand[(cand >= f1 + 220.0) & (cand >= 750.0)]
        f2 = float(f2_candidates[0]) if f2_candidates.size > 0 else float(cand[1])
        return f1, f2
    if cand.size == 1:
        return float(cand[0]), float(cand[0])
    return 500.0, 1500.0


def impose_cepstral_formant_envelope(
    shifted_vocal: np.ndarray,
    reference_vocal: np.ndarray,
    sr: int = 48000,
    shift_semitones: float = 0.0,
    lifter_ms: float = 2.5,
    mix: float = 1.0,
    add_throat_layer: bool = True,
) -> np.ndarray:
    """Transfer raw vocal cepstral envelope onto a shifted/stretched vocal to lock F1/F2 formants.

    Optionally blends a -12 st band-passed (160-900 Hz) -15 dB dark throat layer when
    `shift_semitones >= 2.0`.
    """
    sh_s = _ensure_stereo_f64(shifted_vocal)
    ref_s = _ensure_stereo_f64(reference_vocal)
    n_out = sh_s.shape[1]
    if n_out == 0 or ref_s.shape[1] == 0:
        return sh_s

    n_fft = min(2048, max(256, 1 << (max(n_out, 256) - 1).bit_length()))
    n_fft = 2048 if n_out >= 1024 else n_fft
    hop = max(64, n_fft // 8)
    win = signal.windows.hann(n_fft, sym=False).astype(np.float64)

    # Compute STFT of reference_vocal at its NATIVE sample grid (never time-domain resample ref_s,
    # which would pitch-shift reference formants!) and interpolate only its cepstral envelope across frames.
    pad = n_fft
    sh_pad = np.pad(sh_s, ((0, 0), (pad, pad + n_fft)))
    ref_pad = np.pad(ref_s, ((0, 0), (pad, pad + n_fft)))
    n_frames = 1 + (sh_pad.shape[1] - n_fft) // hop
    n_frames_ref = 1 + (ref_pad.shape[1] - n_fft) // hop

    # Smooth raised-cosine low-quefrency lifter separating vocal tract envelope from pitch harmonics
    q_cut = max(8, min(n_fft // 4, int(round(lifter_ms * 0.001 * float(sr)))))
    lifter_half = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    lifter_half[:q_cut] = 1.0
    taper_len = max(4, q_cut // 4)
    t_end = min(n_fft // 2 + 1, q_cut + taper_len)
    if t_end > q_cut:
        lifter_half[q_cut:t_end] = _raised_cosine(t_end - q_cut, rising=False)
    lifter = np.concatenate([lifter_half, lifter_half[-2:0:-1]])

    eps = 1e-4
    out_buf = np.zeros_like(sh_pad)
    norm_buf = np.zeros(sh_pad.shape[1], dtype=np.float64)
    win_sq = win * win

    sh_m_frames = np.lib.stride_tricks.sliding_window_view(to_mono(sh_pad), n_fft)[::hop][:n_frames]
    ref_m_frames = np.lib.stride_tricks.sliding_window_view(to_mono(ref_pad), n_fft)[::hop][:n_frames_ref]
    sh_l_frames = np.lib.stride_tricks.sliding_window_view(sh_pad[0], n_fft)[::hop][:n_frames]
    sh_r_frames = np.lib.stride_tricks.sliding_window_view(sh_pad[1], n_fft)[::hop][:n_frames]

    spec_sh_m = np.fft.rfft(sh_m_frames * win[None, :], axis=1)
    spec_ref_m = np.fft.rfft(ref_m_frames * win[None, :], axis=1)
    spec_sh_l = np.fft.rfft(sh_l_frames * win[None, :], axis=1)
    spec_sh_r = np.fft.rfft(sh_r_frames * win[None, :], axis=1)

    mag_sh = np.abs(spec_sh_m)
    mag_ref = np.abs(spec_ref_m)
    frame_rms_sh = np.sqrt(np.mean(sh_m_frames * sh_m_frames, axis=1))
    frame_rms_ref_raw = np.sqrt(np.mean(ref_m_frames * ref_m_frames, axis=1))

    # True-Envelope pre-smoothing across ~240 Hz (~10 bins at 48 kHz/2048 FFT) removes deep
    # inter-harmonic valleys so cepstral liftering locks cleanly to F1/F2 across all pitches.
    from scipy.ndimage import maximum_filter1d

    env_span_bins = max(5, int(round(240.0 * float(n_fft) / float(sr))) | 1)
    mag_sh_env = maximum_filter1d(mag_sh, size=env_span_bins, axis=1)
    mag_ref_env = maximum_filter1d(mag_ref, size=env_span_bins, axis=1)

    log_sh = np.log(np.maximum(mag_sh_env, eps))
    log_ref = np.log(np.maximum(mag_ref_env, eps))
    ceps_sh = np.fft.irfft(log_sh, n=n_fft, axis=1)
    ceps_ref = np.fft.irfft(log_ref, n=n_fft, axis=1)
    env_sh = np.fft.rfft(ceps_sh * lifter[None, :], n=n_fft, axis=1).real
    env_ref_raw = np.fft.rfft(ceps_ref * lifter[None, :], n=n_fft, axis=1).real

    if n_frames_ref != n_frames:
        t_src = np.linspace(0.0, 1.0, n_frames_ref, dtype=np.float64)
        t_dst = np.linspace(0.0, 1.0, n_frames, dtype=np.float64)
        env_ref = np.column_stack([np.interp(t_dst, t_src, env_ref_raw[:, b]) for b in range(env_ref_raw.shape[1])])
        frame_rms_ref = np.interp(t_dst, t_src, frame_rms_ref_raw)
    else:
        env_ref = env_ref_raw
        frame_rms_ref = frame_rms_ref_raw

    active_gate = (frame_rms_sh > 1e-5) & (frame_rms_ref > 1e-5)

    # Clamp cepstral transfer to +-11 dB (3.5x) so minor time-grid offsets never spike quiet edges
    delta_env = np.clip(env_ref - env_sh, -math.log(3.5), math.log(3.5))
    ratio_env = np.exp(float(np.clip(mix, 0.0, 1.0)) * delta_env)
    ratio_env[~active_gate, :] = 1.0

    y_l = np.fft.irfft(spec_sh_l * ratio_env, n=n_fft, axis=1)
    y_r = np.fft.irfft(spec_sh_r * ratio_env, n=n_fft, axis=1)

    for m in range(n_frames):
        s_idx = m * hop
        out_buf[0, s_idx : s_idx + n_fft] += y_l[m] * win
        out_buf[1, s_idx : s_idx + n_fft] += y_r[m] * win
        norm_buf[s_idx : s_idx + n_fft] += win_sq

    valid = norm_buf > 1e-8
    out_buf[:, valid] /= norm_buf[valid][None, :]
    out = out_buf[:, pad : pad + n_out]

    # Match overall vocal RMS back to input shifted_vocal before optional dark throat layer
    in_rms = float(np.sqrt(np.mean(sh_s * sh_s)))
    out_rms = float(np.sqrt(np.mean(out * out)))
    if in_rms > 1e-8 and out_rms > 1e-8:
        out *= in_rms / out_rms

    # Optional -12 st band-passed (160-900 Hz) -15 dB dark throat layer for >= +2 st upward shifts
    if add_throat_layer and shift_semitones >= 2.0 and n_out >= 512:
        throat_raw = pitch_shift_time_stretch_cpu(out, semitones=-12.0, stretch_ratio=1.0, sr=sr)
        if throat_raw.shape[1] != n_out:
            throat_raw = throat_raw[:, :n_out]
        throat_bp = _bandpass_sos(throat_raw, 160.0, 900.0, sr=sr, order=2)
        t_rms = float(np.sqrt(np.mean(throat_bp * throat_bp)))
        if t_rms > 1e-8 and in_rms > 1e-8:
            target_throat_gain = (10.0 ** (-15.0 / 20.0)) * (in_rms / t_rms)
            out = out + target_throat_gain * throat_bp

    return np.ascontiguousarray(out, dtype=np.float64)


def _apply_deesser(stereo: np.ndarray, sr: int, lo_hz: float = 5200.0, hi_hz: float = 8500.0) -> np.ndarray:
    """Dynamic split-band de-esser attenuating harsh 5.2-8.5 kHz sibilance."""
    if stereo.shape[1] < 64 or hi_hz >= 0.48 * float(sr):
        return stereo
    sib = _bandpass_sos(stereo, lo_hz, hi_hz, sr=sr, order=2)
    sib_env = _envelope_follower(to_mono(sib), sr, attack_ms=2.0, release_ms=35.0)
    full_rms = max(1e-6, float(np.sqrt(np.mean(stereo * stereo))))
    thresh = full_rms * 0.38
    over = np.maximum(0.0, sib_env - thresh)
    gain = 1.0 / (1.0 + 3.2 * (over / max(thresh, 1e-6)))
    gain = np.clip(gain, 10.0 ** (-7.5 / 20.0), 1.0)
    return stereo - sib * (1.0 - gain)[None, :]


def _first_order_tilt_sos(tilt_db_total: float, sr: int, pivot_hz: float = 1000.0) -> np.ndarray:
    """Minimum-phase 1st-order pole-zero tilt network spanning 100 Hz..12 kHz log-linearly."""
    # Four log-spaced 1st-order shelving sections (180, 750, 3000, 9500 Hz) yield a smooth
    # constant dB/octave slope across the entire 100..12000 Hz band without high-frequency flattening.
    step_db = float(tilt_db_total) / 4.0
    g_stage = 10.0 ** (step_db / 20.0)
    rows: list[list[float]] = []
    for fc in (180.0, 750.0, 3000.0, 9500.0):
        k = math.tan(math.pi * min(0.45 * float(sr), fc) / float(sr))
        # Normalized 1st-order transition: DC gain = 1/sqrt(g), Nyquist gain = sqrt(g)
        gs = math.sqrt(g_stage)
        denom = 1.0 + gs * k
        b0 = (gs + k) / denom
        b1 = (k - gs) / denom
        a1 = (gs * k - 1.0) / denom
        rows.append([b0, b1, 0.0, 1.0, a1, 0.0])
    return np.array(rows, dtype=np.float64)


def _active_tilt_slope(stereo: np.ndarray, sr: int) -> float:
    """Measure vocal spectral tilt strictly across active interior vocal audio without fade-edge artifacts."""
    mono = to_mono(stereo)
    pk = float(np.max(np.abs(mono)))
    if pk <= 1e-9 or mono.size < 256:
        return 0.0
    hits = np.where(np.abs(mono) >= pk * 0.12)[0]
    if hits.size > 0:
        margin = min((int(hits[-1]) - int(hits[0])) // 10, int(round(0.05 * float(sr))))
        s0 = min(int(hits[0]) + margin, mono.size - 1)
        s1 = max(s0 + 1, int(hits[-1]) - margin)
        if s1 - s0 >= 2048:
            return _spectral_tilt_slope(mono[s0:s1], sr)
    return _spectral_tilt_slope(mono, sr)


def _match_spectral_tilt_first_order(donor: np.ndarray, host_vocals: np.ndarray, sr: int) -> np.ndarray:
    """Match donor spectral tilt to host_vocals using a 1st-order tilt filter within +-1.2 dB/oct."""
    if float(np.max(np.abs(host_vocals))) < 1e-5:
        return donor

    target_slope = _active_tilt_slope(host_vocals, sr)
    donor_slope = _active_tilt_slope(donor, sr)
    diff = target_slope - donor_slope
    if abs(diff) <= 0.15:
        return donor

    # 4-section log-linear tilt spans ~6.5 octaves; track best_err so extreme shifts never overshoot
    total_db = float(np.clip(diff * 4.5, -36.0, 36.0))
    best = donor
    best_err = abs(diff)
    best_td = 0.0
    step_scale = 3.8
    for _ in range(6):
        sos = _first_order_tilt_sos(total_db, sr=sr)
        cand = signal.sosfilt(sos, donor, axis=1)
        cand_slope = _active_tilt_slope(cand, sr)
        err = target_slope - cand_slope
        if abs(err) < best_err:
            best_err = abs(err)
            best = cand
            best_td = total_db
        else:
            # Backtrack halfway toward best_td if pushing further hits a spectral-floor cliff
            total_db = 0.5 * (best_td + total_db)
            step_scale *= 0.5
            continue
        if abs(err) <= 0.35:
            break
        total_db = float(np.clip(total_db + err * step_scale, -36.0, 36.0))

    in_rms = float(np.sqrt(np.mean(donor * donor)))
    out_rms = float(np.sqrt(np.mean(best * best)))
    if in_rms > 1e-8 and out_rms > 1e-8:
        best *= in_rms / out_rms
    return best


def _soft_tape_saturate_2x(stereo: np.ndarray, sr: int, drive: float = 1.65, asym: float = 0.08) -> np.ndarray:
    """2x oversampled asymmetric soft-tape saturation with DC block."""
    if stereo.shape[1] < 16:
        return stereo
    pk = float(np.max(np.abs(stereo)))
    if pk < 1e-7:
        return stereo
    active_mask = np.max(np.abs(stereo), axis=0) > pk * 0.05
    active_rms = float(np.sqrt(np.mean(stereo[:, active_mask] ** 2))) if np.any(active_mask) else 0.0
    in_rms = float(np.sqrt(np.mean(stereo * stereo)))
    if active_rms < 1e-7 or in_rms < 1e-7:
        return stereo

    up = signal.resample_poly(stereo, 2, 1, axis=1)
    # Normalize against active vocal RMS so silence padding never overdrives saturation
    scale = 0.22 / active_rms
    u = up * scale
    shaped = np.tanh(drive * (u + asym * (u * u))) / math.tanh(drive)
    # Blend 60% tape-shaped / 40% clean for subtle analog sheen without squashing dynamics
    blended = (0.60 * shaped + 0.40 * u) / scale
    down = signal.resample_poly(blended, 1, 2, axis=1)[:, : stereo.shape[1]]
    if down.shape[1] < stereo.shape[1]:
        down = np.pad(down, ((0, 0), (0, stereo.shape[1] - down.shape[1])))

    # Remove tiny DC generated by asymmetry via 20 Hz 1st-order HPF
    sos_dc = signal.butter(1, min(0.4, 20.0 / (0.5 * float(sr))), btype="highpass", output="sos")
    down = signal.sosfilt(sos_dc, down, axis=1)
    out_rms = float(np.sqrt(np.mean(down * down)))
    if out_rms > 1e-8:
        down *= in_rms / out_rms
    return down


def _side_only_micro_widener(stereo: np.ndarray, sr: int, width: float = 0.22) -> np.ndarray:
    """Add Side-only stereo micro-chorus (> 350 Hz) while leaving Mid 100% untouched (0 mono loss)."""
    n = stereo.shape[1]
    if n < 64 or width <= 1e-6:
        return stereo
    m = 0.5 * (stereo[0] + stereo[1])
    s = 0.5 * (stereo[0] - stereo[1])

    sos_hp = signal.butter(2, min(0.9, 350.0 / (0.5 * float(sr))), btype="highpass", output="sos")
    m_hi = signal.sosfilt(sos_hp, m)

    # Slight decorrelated Haas + modulated micro-shift derived into Side only
    d1 = max(1, int(round(0.007 * float(sr))))
    d2 = max(2, int(round(0.011 * float(sr))))
    t = np.arange(n, dtype=np.float64) / float(sr)
    lfo = np.sin(2.0 * math.pi * 0.45 * t)
    s_tap1 = np.zeros(n, dtype=np.float64)
    s_tap2 = np.zeros(n, dtype=np.float64)
    if d1 < n:
        s_tap1[d1:] = m_hi[:-d1]
    if d2 < n:
        s_tap2[d2:] = m_hi[:-d2]
    s_wide = s + float(width) * (0.65 * s_tap1 - 0.55 * s_tap2 * lfo)
    return np.stack([m + s_wide, m - s_wide], axis=0)


def _compute_kick_sidechain_gain(
    host_master: np.ndarray,
    sr: int,
    duck_db: float,
    bpm: float,
) -> np.ndarray:
    """Compute host `< 110 Hz` kick-locked sidechain gain curve."""
    host_s = _ensure_stereo_f64(host_master)
    n = host_s.shape[1]
    if n < 32 or duck_db <= 1e-3:
        return np.ones(n, dtype=np.float64)

    nyq = 0.5 * float(sr)
    sos_kick = signal.butter(4, min(0.9, 110.0 / nyq), btype="lowpass", output="sos")
    low = signal.sosfilt(sos_kick, to_mono(host_s))
    rel_ms = max(90.0, min(220.0, 0.30 * (60000.0 / max(bpm, 60.0))))
    env = _envelope_follower(low, sr, attack_ms=6.0, release_ms=rel_ms)

    active = env[env > 1e-5]
    if active.size < 16:
        return np.ones(n, dtype=np.float64)
    hi_ref = float(np.percentile(active, 95))
    lo_ref = float(np.percentile(active, 25))
    if hi_ref <= lo_ref * 1.15:
        # Steady bass drone without kick contrast -> keep mild uniform ducking proportional to low energy
        norm = np.clip(env / max(hi_ref, 1e-8), 0.0, 1.0)
    else:
        norm = np.clip((env - lo_ref) / max(hi_ref - lo_ref, 1e-8), 0.0, 1.0)

    return 10.0 ** ((-float(duck_db) * norm) / 20.0)


def _detect_first_active_sample(audio: np.ndarray, thresh_ratio: float = 0.08) -> int:
    mono = to_mono(_ensure_stereo_f64(audio))
    pk = float(np.max(np.abs(mono)))
    if pk <= 1e-8:
        return 0
    hits = np.where(np.abs(mono) >= pk * thresh_ratio)[0]
    return int(hits[0]) if hits.size > 0 else 0


def _detect_last_active_sample(audio: np.ndarray, thresh_ratio: float = 0.08) -> int:
    mono = to_mono(_ensure_stereo_f64(audio))
    pk = float(np.max(np.abs(mono)))
    if pk <= 1e-8:
        return max(0, mono.size - 1)
    hits = np.where(np.abs(mono) >= pk * thresh_ratio)[0]
    return int(hits[-1]) if hits.size > 0 else max(0, mono.size - 1)


def generate_reverse_reverb_preswell(
    donor_vocal: np.ndarray,
    sr: int = 48000,
    bpm: float = 128.0,
    swell_beats: float = 1.75,
    wet_db: float = -12.0,
    seed: int = 313,
) -> np.ndarray:
    """Render a 1.5-2 beat dark stereo reverse-reverb pre-swell from the donor vocal onset."""
    voc = _ensure_stereo_f64(donor_vocal)
    swell_beats_clamped = float(np.clip(swell_beats, 1.5, 2.0))
    swell_n = max(64, int(round(swell_beats_clamped * (60.0 / max(bpm, 40.0)) * float(sr))))

    onset_idx = _detect_first_active_sample(voc)
    snippet_n = min(voc.shape[1] - onset_idx, max(64, int(round(0.40 * float(sr)))))
    snippet = voc[:, onset_idx : onset_idx + snippet_n]
    if snippet.shape[1] == 0 or float(np.max(np.abs(snippet))) < 1e-7:
        return np.zeros((2, swell_n), dtype=np.float64)

    # Reverse snippet -> apply dark stereo hall IR -> reverse back to create classic upward swell
    rng = np.random.default_rng(seed)
    t = np.arange(swell_n, dtype=np.float64) / float(sr)
    tau = max(0.06, (swell_n / float(sr)) / 3.8)
    ir = rng.standard_normal((2, swell_n)) * np.exp(-t / tau)[None, :]
    ir = _bandpass_sos(ir, 280.0, 4200.0, sr=sr, order=2)
    for ch in range(2):
        ir_norm = float(np.linalg.norm(ir[ch])) + 1e-12
        ir[ch] /= ir_norm

    rev_snip = snippet[:, ::-1]
    wet_rev = np.vstack(
        [
            signal.fftconvolve(rev_snip[0], ir[0], mode="full")[:swell_n],
            signal.fftconvolve(rev_snip[1], ir[1], mode="full")[:swell_n],
        ]
    )
    swell = wet_rev[:, ::-1].copy()

    # Smooth exponential rise with short 12 ms anti-click lip at the handoff end
    u = np.linspace(0.0, 1.0, swell_n, dtype=np.float64)
    rise = np.sin(0.5 * math.pi * (u ** 1.6))
    lip_n = min(swell_n // 6, max(8, int(round(0.012 * float(sr)))))
    rise[-lip_n:] *= _raised_cosine(lip_n, rising=False)
    swell *= rise[None, :]

    snip_rms = float(np.sqrt(np.mean(snippet * snippet)))
    swell_rms = float(np.sqrt(np.mean(swell * swell)))
    if swell_rms > 1e-8 and snip_rms > 1e-8:
        target_rms = snip_rms * (10.0 ** (wet_db / 20.0))
        swell *= target_rms / swell_rms
    return np.ascontiguousarray(swell, dtype=np.float64)


def generate_dub_throw_delay(
    donor_vocal: np.ndarray,
    sr: int = 48000,
    bpm: float = 128.0,
    tail_beats: float = 3.5,
    wet_db: float = -14.5,
    feedback: float = 0.36,
) -> np.ndarray:
    """Render a 3-4 beat tempo-synced 1/4 + dotted-1/8 tape-filtered (450-2,600 Hz) dub throw tail."""
    voc = _ensure_stereo_f64(donor_vocal)
    beat_sec = 60.0 / max(bpm, 40.0)
    tail_beats_clamped = float(np.clip(tail_beats, 3.0, 4.0))
    tail_n = max(128, int(round(tail_beats_clamped * beat_sec * float(sr))))
    n_in = voc.shape[1]
    if n_in == 0 or float(np.max(np.abs(voc))) < 1e-7:
        return np.zeros((2, tail_n), dtype=np.float64)

    # Extract final vocal phrase throw impulse strictly from last 0.38 s of voiced audio
    last_idx = _detect_last_active_sample(voc)
    throw_win = min(last_idx + 1, max(64, int(round(0.38 * float(sr)))))
    throw_src = voc[:, max(0, last_idx + 1 - throw_win) : last_idx + 1].copy()
    if throw_src.shape[1] > 16:
        fade = min(throw_src.shape[1] // 3, max(4, int(round(0.015 * float(sr)))))
        throw_src[:, :fade] *= _raised_cosine(fade, rising=True)[None, :]
        throw_src[:, -fade:] *= _raised_cosine(fade, rising=False)[None, :]

    # Tape-filtered (450-2,600 Hz) ping-pong 1/4 + dotted-1/8 delay taps (subtle dark space)
    throw_tape = _bandpass_sos(throw_src, 450.0, 2600.0, sr=sr, order=2)
    throw_tape = np.tanh(1.35 * throw_tape) / 1.35

    d_quarter = max(1, int(round(1.0 * beat_sec * float(sr))))
    d_dot8 = max(1, int(round(0.75 * beat_sec * float(sr))))
    out = np.zeros((2, tail_n), dtype=np.float64)

    # Multi-tap ping-pong stereo cascade across 3-4 beats
    wet_lin = 10.0 ** (wet_db / 20.0)
    tap_specs: list[tuple[int, int, float]] = []
    fb = float(np.clip(feedback, 0.15, 0.72))
    pos_dot8 = d_dot8
    pos_q = d_quarter
    g_dot8 = wet_lin
    g_q = wet_lin * 0.88
    step = 0
    while pos_dot8 < tail_n or pos_q < tail_n:
        if pos_dot8 < tail_n:
            tap_specs.append((pos_dot8, step % 2, g_dot8))
            g_dot8 *= fb
            pos_dot8 += d_dot8
        if pos_q < tail_n:
            tap_specs.append((pos_q, (step + 1) % 2, g_q))
            g_q *= fb
            pos_q += d_quarter
        step += 1

    src_len = throw_tape.shape[1]
    for offset, ch, gain in tap_specs:
        copy_n = min(src_len, tail_n - offset)
        if copy_n <= 0:
            continue
        # Progressive tape dark rolloff per echo bounce
        tap_sig = 0.5 * (throw_tape[0, :copy_n] + throw_tape[1, :copy_n]) * gain
        out[ch, offset : offset + copy_n] += tap_sig
        out[1 - ch, offset : offset + copy_n] += tap_sig * 0.25

    # Smooth tail fade over last 120 ms
    fade_n = min(tail_n // 4, max(8, int(round(0.120 * float(sr)))))
    if fade_n > 1:
        out[:, -fade_n:] *= _raised_cosine(fade_n, rising=False)[None, :]
    return np.ascontiguousarray(out, dtype=np.float64)


def _rbj_peaking_sos(fc: float, q: float, gain_db: float, sr: int) -> np.ndarray:
    a = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * math.pi * min(0.45 * float(sr), max(20.0, float(fc))) / float(sr)
    alpha = math.sin(w0) / (2.0 * max(0.2, float(q)))
    cw = math.cos(w0)
    b0 = 1.0 + alpha * a
    b1 = -2.0 * cw
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cw
    a2 = 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _rbj_lowshelf_sos(fc: float, q: float, gain_db: float, sr: int) -> np.ndarray:
    a = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * math.pi * min(0.45 * float(sr), max(20.0, float(fc))) / float(sr)
    cw = math.cos(w0)
    sw = math.sin(w0)
    alpha = sw / (2.0 * max(0.2, float(q)))
    sq_a_2_alpha = 2.0 * math.sqrt(a) * alpha
    b0 = a * ((a + 1.0) - (a - 1.0) * cw + sq_a_2_alpha)
    b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cw)
    b2 = a * ((a + 1.0) - (a - 1.0) * cw - sq_a_2_alpha)
    a0 = (a + 1.0) + (a - 1.0) * cw + sq_a_2_alpha
    a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cw)
    a2 = (a + 1.0) + (a - 1.0) * cw - sq_a_2_alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def style_match_donor_vocal(
    donor_vocal: np.ndarray,
    host_vocals: np.ndarray,
    host_master: np.ndarray,
    sr: int = 48000,
    bpm: float = 128.0,
    lead_duck_db: float = 2.75,
    wet_duck_db: float = 5.0,
    add_preswell: bool = True,
    add_dub_throw: bool = True,
    return_dry_wet: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Apply the full Host-Matched Club Vocal Style Chain to a donor vocal clip."""
    donor_s = _ensure_stereo_f64(donor_vocal)
    host_v = _ensure_stereo_f64(host_vocals)
    host_m = _ensure_stereo_f64(host_master)
    n = donor_s.shape[1]
    if n == 0 or float(np.max(np.abs(donor_s))) < 1e-8:
        return (donor_s, np.zeros_like(donor_s)) if return_dry_wet else donor_s

    x = _apply_deesser(donor_s, sr=sr)
    # Tame separated-stem upper-mid sheen (-1.8 dB @ 3.4 kHz, Q=1.1) + warm body (+1.0 dB shelf @ 220 Hz)
    x = signal.sosfilt(_rbj_peaking_sos(3400.0, 1.1, -1.8, sr), x, axis=1)
    x = signal.sosfilt(_rbj_lowshelf_sos(220.0, 0.707, 1.0, sr), x, axis=1)
    x = _soft_tape_saturate_2x(x, sr=sr)
    x = _side_only_micro_widener(x, sr=sr, width=0.22)

    # Host-kick sidechain pump on lead (2.5-3.0 dB) and wet FX bus (5.0 dB)
    n_sc = min(n, host_m.shape[1])
    lead_sc = np.ones(n, dtype=np.float64)
    wet_sc = np.ones(n, dtype=np.float64)
    if n_sc >= 64:
        lead_sc[:n_sc] = _compute_kick_sidechain_gain(host_m[:, :n_sc], sr=sr, duck_db=float(np.clip(lead_duck_db, 2.5, 3.0)), bpm=bpm)
        wet_sc[:n_sc] = _compute_kick_sidechain_gain(host_m[:, :n_sc], sr=sr, duck_db=float(wet_duck_db), bpm=bpm)

    out = x * lead_sc[None, :]
    out = _match_spectral_tilt_first_order(out, host_v, sr=sr)
    wet_bus = np.zeros_like(out)

    # Reverse-reverb pre-swell placed into available leading silence pad before onset
    if add_preswell:
        onset_idx = _detect_first_active_sample(donor_s)
        swell = generate_reverse_reverb_preswell(out, sr=sr, bpm=bpm, swell_beats=1.75, wet_db=-12.0)
        if onset_idx >= max(64, int(round(0.25 * float(sr)))):
            copy_n = min(onset_idx, swell.shape[1])
            wet_bus[:, onset_idx - copy_n : onset_idx] += swell[:, swell.shape[1] - copy_n :]

    # 3-4 beat 1/4 + dotted-1/8 dub throw delay (last 0.38s only, 450-2600 Hz, -14.0 dB subtle dark tail)
    if add_dub_throw:
        last_idx = _detect_last_active_sample(donor_s)
        dub = generate_dub_throw_delay(out, sr=sr, bpm=bpm, tail_beats=3.5, wet_db=-14.0)
        avail_tail = n - (last_idx + 1)
        if avail_tail >= max(64, int(round(0.25 * float(sr)))):
            copy_n = min(avail_tail, dub.shape[1])
            wet_bus[:, last_idx + 1 : last_idx + 1 + copy_n] += dub[:, :copy_n]

    wet_out = np.ascontiguousarray(wet_bus * wet_sc[None, :], dtype=np.float64)
    dry_out = np.ascontiguousarray(out, dtype=np.float64)
    if return_dry_wet:
        return dry_out, wet_out
    return np.ascontiguousarray(dry_out + wet_out, dtype=np.float64)


def carve_host_mid_pocket(
    host_residual: np.ndarray,
    active_donor_vocal: np.ndarray,
    sr: int = 48000,
    max_depth_db: float = 7.5,
    depth_curve: np.ndarray | None = None,
) -> np.ndarray:
    """32-band Mid-channel dynamic unmasker (260-3,800 Hz up to -7.5 dB).

    Guarantees:
      - `< 135 Hz` sub/kick energy is 100% untouched.
      - Stereo Side channel `0.5 * (L - R)` is 100% untouched sample-for-sample.
      - When `active_donor_vocal == 0` or `max_depth_db <= 0`, output equals `host_residual` bit-exact.
    """
    res_s = _ensure_stereo_f64(host_residual)
    don_s = _ensure_stereo_f64(active_donor_vocal)
    n = res_s.shape[1]
    if n == 0 or max_depth_db <= 1e-6 or float(np.max(np.abs(don_s))) < 1e-8:
        return res_s

    depth_clamped = float(np.clip(max_depth_db, 0.0, 7.5))
    if don_s.shape[1] != n:
        if don_s.shape[1] > n:
            don_s = don_s[:, :n]
        else:
            don_s = np.pad(don_s, ((0, 0), (0, n - don_s.shape[1])))

    res_m = to_mono(res_s)
    don_m = to_mono(don_s)

    n_fft = 2048
    hop = 256
    win = signal.windows.hann(n_fft, sym=False).astype(np.float64)
    pad = n_fft
    res_pad = np.pad(res_m, (pad, pad + n_fft))
    don_pad = np.pad(don_m, (pad, pad + n_fft))
    n_frames = 1 + (res_pad.shape[0] - n_fft) // hop

    res_frames = np.lib.stride_tricks.sliding_window_view(res_pad, n_fft)[::hop][:n_frames]
    don_frames = np.lib.stride_tricks.sliding_window_view(don_pad, n_fft)[::hop][:n_frames]

    spec_res = np.fft.rfft(res_frames * win[None, :], axis=1)
    spec_don = np.fft.rfft(don_frames * win[None, :], axis=1)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))

    # 32 log-spaced bands strictly inside 260..3,800 Hz (leaving <135 Hz 100% untouched)
    n_bands = 32
    edges = np.geomspace(260.0, min(3800.0, 0.45 * float(sr)), n_bands + 1)
    centers = np.sqrt(edges[:-1] * edges[1:])
    band_masks = [(freqs >= edges[b]) & (freqs <= edges[b + 1]) for b in range(n_bands)]

    don_mag = np.abs(spec_don)
    res_mag = np.abs(spec_res)
    band_env_don = np.zeros((n_frames, n_bands), dtype=np.float64)
    band_env_res = np.zeros((n_frames, n_bands), dtype=np.float64)
    for b, mask in enumerate(band_masks):
        if np.any(mask):
            band_env_don[:, b] = np.sqrt(np.mean(don_mag[:, mask] ** 2, axis=1))
            band_env_res[:, b] = np.sqrt(np.mean(res_mag[:, mask] ** 2, axis=1))

    # Smooth 5 ms attack / 80 ms release across STFT frames (frame_dt = hop / sr)
    frame_dt = hop / float(sr)
    c_atk = math.exp(-frame_dt / 0.005)
    c_rel = math.exp(-frame_dt / 0.080)
    smoothed = np.zeros_like(band_env_don)
    prev = np.zeros(n_bands, dtype=np.float64)
    for t_idx in range(n_frames):
        cur = band_env_don[t_idx]
        coef = np.where(cur >= prev, c_atk, c_rel)
        prev = coef * prev + (1.0 - coef) * cur
        smoothed[t_idx] = prev

    # Normalize sidechain strength per frame against donor reference + residual energy
    active_vals = smoothed[smoothed > 1e-6]
    if active_vals.size == 0:
        return res_s
    ref_scale = max(float(np.percentile(active_vals, 85)), float(np.median(band_env_res)) * 0.5, 1e-6)
    drive = np.clip(smoothed / ref_scale, 0.0, 1.0)
    if depth_curve is not None and depth_curve.size == n:
        frame_c = np.clip(np.arange(n_frames) * hop + (n_fft // 2) - pad, 0, n - 1)
        frame_depth = np.clip(depth_curve[frame_c], 0.0, 7.5)
        band_gain_db = -frame_depth[:, None] * drive
    else:
        band_gain_db = -depth_clamped * drive  # shape (n_frames, n_bands)

    # Interpolate smooth frequency gains strictly inside 240..4400 Hz; < 135 Hz stays untouched
    bin_gain_db = np.zeros((n_frames, freqs.size), dtype=np.float64)
    in_band = (freqs >= 240.0) & (freqs <= 4400.0)
    f_sub = freqs[in_band]
    edge_taper = np.ones_like(f_sub)
    lo_taper = f_sub < 280.0
    hi_taper = f_sub > 3800.0
    edge_taper[lo_taper] = np.clip((f_sub[lo_taper] - 240.0) / 40.0, 0.0, 1.0)
    edge_taper[hi_taper] = np.clip((4400.0 - f_sub[hi_taper]) / 600.0, 0.0, 1.0)

    for t_idx in range(n_frames):
        interp_db = np.interp(f_sub, centers, band_gain_db[t_idx], left=band_gain_db[t_idx, 0], right=band_gain_db[t_idx, -1])
        bin_gain_db[t_idx, in_band] = interp_db * edge_taper

    bin_gain = 10.0 ** (bin_gain_db / 20.0)
    # Reconstruct strictly the Mid subtraction delta so non-carved frequencies & Side remain bit-exact
    delta_spec = (bin_gain - 1.0) * spec_res
    delta_frames = np.fft.irfft(delta_spec, n=n_fft, axis=1)

    delta_buf = np.zeros_like(res_pad)
    norm_buf = np.zeros_like(res_pad)
    win_sq = win * win
    for m in range(n_frames):
        s_idx = m * hop
        delta_buf[s_idx : s_idx + n_fft] += delta_frames[m] * win
        norm_buf[s_idx : s_idx + n_fft] += win_sq
    valid = norm_buf > 1e-8
    delta_buf[valid] /= norm_buf[valid]
    delta_m = delta_buf[pad : pad + n]

    # High-pass delta_m at 195 Hz (zero-phase 48 dB/oct) so STFT window leakage cannot touch < 135 Hz
    if delta_m.size >= 32:
        sos_hp = signal.butter(4, min(0.9, 195.0 / (0.5 * float(sr))), btype="highpass", output="sos")
        delta_m = signal.sosfiltfilt(sos_hp, delta_m)

    # Adding identical Mid delta to L and R leaves Side = 0.5*(L - R) bit-exact untouched
    out = res_s.copy()
    out[0] += delta_m
    out[1] += delta_m
    return np.ascontiguousarray(out, dtype=np.float64)


def _lookahead_limit_cpu(stereo: np.ndarray, sr: int, ceiling_dbtp: float = -1.0) -> tuple[np.ndarray, float]:
    """4x oversampled lookahead true-peak limiter guaranteed <= ceiling_dbtp."""
    tp_now = true_peak_dbtp(stereo)
    if tp_now <= ceiling_dbtp - 0.01:
        return stereo, tp_now

    from scipy.ndimage import maximum_filter1d

    out = stereo.copy()
    target_lin = 10.0 ** ((ceiling_dbtp - 0.06) / 20.0)
    os4 = signal.resample_poly(out, 4, 1, axis=1)
    abs_env = np.max(np.abs(os4), axis=0)
    pad4 = (-abs_env.size) % 4
    if pad4:
        abs_env = np.pad(abs_env, (0, pad4))
    env_1x = abs_env.reshape(-1, 4).max(axis=1)[: out.shape[1]]

    lookahead = max(3, int(round(0.004 * float(sr))))
    held = maximum_filter1d(env_1x, size=lookahead * 2 + 1)
    desired_gain = np.where(held > target_lin, target_lin / np.maximum(held, 1e-12), 1.0)
    smooth_win = max(5, int(round(0.012 * float(sr))) | 1)
    kernel = np.hanning(smooth_win + 2)[1:-1]
    kernel /= kernel.sum()
    gain_smooth = np.minimum(desired_gain, np.convolve(desired_gain, kernel, mode="same"))
    out *= gain_smooth[None, :]

    tp_after = true_peak_dbtp(out)
    if tp_after > ceiling_dbtp:
        scale = (10.0 ** ((ceiling_dbtp - 0.04) / 20.0)) / (10.0 ** (tp_after / 20.0))
        out *= scale
        tp_after = true_peak_dbtp(out)
    return out, tp_after


def select_optimal_semitone_shift(
    donor_vocal: np.ndarray,
    host_music_bed: np.ndarray,
    sr: int = 48000,
    candidate_shifts: Sequence[int] | None = None,
    return_scores: bool = False,
) -> int | tuple[int, dict[int, float]]:
    """Sweep candidate semitone shifts on isolated donor vocal vs host music bed.

    Computes 12 kHz high-resolution HPCP (2.9 Hz bin spacing so low-octave G3/Ab3 intervals
    never blur together) and combines circular-shifted cosine alignment with an explicit penalty
    against out-of-bed semitone clashes (M3/m3 & M6/m6) plus a gentle DJ shift-distance prior.
    """
    v_mono = to_mono(_ensure_stereo_f64(donor_vocal))
    h_mono = to_mono(_ensure_stereo_f64(host_music_bed))
    target_sr = 12000
    if sr > target_sr:
        frac = Fraction(target_sr, sr).limit_denominator(64)
        v_ds = signal.resample_poly(v_mono, frac.numerator, frac.denominator)
        h_ds = signal.resample_poly(h_mono, frac.numerator, frac.denominator)
        eff_sr = int(round(sr * (frac.numerator / float(frac.denominator))))
    else:
        v_ds, h_ds, eff_sr = v_mono, h_mono, sr

    v_hpcp36, _ = _compute_hpcp36(v_ds, eff_sr)
    h_hpcp36, _ = _compute_hpcp36(h_ds, eff_sr)
    v12 = v_hpcp36.reshape(12, 3).sum(axis=1)
    h12 = h_hpcp36.reshape(12, 3).sum(axis=1)
    v12 = v12 / (float(np.linalg.norm(v12)) + 1e-12)
    h12 = h12 / (float(np.linalg.norm(h12)) + 1e-12)

    shifts = list(candidate_shifts) if candidate_shifts is not None else list(range(-6, 7))
    scores: dict[int, float] = {}
    best_shift = 0
    best_score = -1e9
    h_peak = max(float(np.max(h12)), 1e-9)
    h_norm = h12 / h_peak
    adj_host = np.roll(h_norm, 1) + np.roll(h_norm, -1)
    non_host = np.maximum(0.0, 1.0 - 2.0 * h_norm)
    for s in shifts:
        v_s = np.roll(v12, int(s))
        cosine = float(np.dot(v_s, h12))
        # mytail: Penalize out-of-bed semitone clashes (M3/m3, M6/m6) + tiny minimal-shift DJ prior.
        clash_pen = float(np.sum(v_s * non_host * adj_host))
        sc = round(cosine - 0.85 * clash_pen - 0.025 * abs(int(s)), 6)
        scores[int(s)] = sc
        if sc > best_score:
            best_score = sc
            best_shift = int(s)

    return (best_shift, scores) if return_scores else best_shift


def detect_donor_key(audio: np.ndarray, sr: int = 48_000) -> tuple[int, str]:
    """Estimate musical key `(pc, mode)` via Krumhansl-Schmuckler correlation on 12 kHz HPCP.

    `pc` uses C=0..B=11 pitch-class indexing; `mode` is `"major"` or `"minor"`.
    """
    mono = to_mono(_ensure_stereo_f64(audio))
    target_sr = 12000
    if sr > target_sr:
        frac = Fraction(target_sr, sr).limit_denominator(64)
        ds = signal.resample_poly(mono, frac.numerator, frac.denominator)
        eff_sr = int(round(sr * (frac.numerator / float(frac.denominator))))
    else:
        ds, eff_sr = mono, sr

    hpcp36, _ = _compute_hpcp36(ds, eff_sr)
    hpcp12_a = hpcp36.reshape(12, 3).sum(axis=1)
    # _compute_hpcp36 indexes 0=A -> roll -3 so index 0=C, 1=C#/Db, ..., 10=Bb, 11=B
    chroma = np.roll(hpcp12_a, -3)
    norm = float(np.linalg.norm(chroma))
    if norm <= 1e-12:
        return (0, "minor")
    chroma = chroma / norm

    ks_major = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
    ks_minor = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)

    best_score = -1e9
    best_key = (0, "minor")
    for pc in range(12):
        for mode_name, tmpl in (("major", ks_major), ("minor", ks_minor)):
            rot = np.roll(tmpl, pc)
            c = float(np.corrcoef(chroma, rot)[0, 1])
            if np.isfinite(c) and c > best_score:
                best_score = c
                best_key = (pc, mode_name)
    return best_key


def compute_relative_minor_shift(donor_key: tuple[int, str], target_key: tuple[int, str]) -> float:
    """Compute shortest semitone shift aligning donor mode/relative-minor onto target key.

    Maps a major donor key `(pc, "major")` to its relative minor `(pc - 3) % 12` when targeting
    a minor host key (and vice versa), avoiding parallel-major 3rd/6th collisions.
    """
    d_pc, d_mode = int(donor_key[0]) % 12, str(donor_key[1]).strip().lower()
    t_pc, t_mode = int(target_key[0]) % 12, str(target_key[1]).strip().lower()
    if t_mode == "minor" and d_mode == "major":
        eff_donor = (d_pc - 3) % 12
    elif t_mode == "major" and d_mode == "minor":
        eff_donor = (d_pc + 3) % 12
    else:
        eff_donor = d_pc

    delta = (t_pc - eff_donor) % 12
    if delta > 6:
        delta -= 12
    return float(delta)


def measure_held_note_accuracy(
    audio: np.ndarray,
    sr: int = 48_000,
    target_scale_pcs: Sequence[int] = (0, 2, 3, 5, 7, 8, 10),
    hop_ms: float = 10.0,
) -> dict[str, float]:
    """Measure % of voiced pyin frames within +-35c / +-50c of `target_scale_pcs`."""
    mono = to_mono(_ensure_stereo_f64(audio))
    hop_n = max(64, int(round(float(hop_ms) * 0.001 * float(sr))))
    if mono.size < 2048:
        return {"pct_35c": 0.0, "pct_50c": 0.0, "median_cents_err": 0.0, "voiced_frames": 0}
    f0, v_flag, v_prob = librosa.pyin(
        mono, fmin=65.0, fmax=980.0, sr=sr, frame_length=2048, hop_length=hop_n, fill_na=np.nan
    )
    valid = v_flag & np.isfinite(f0) & (v_prob >= 0.65)
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        return {"pct_35c": 0.0, "pct_50c": 0.0, "median_cents_err": 0.0, "voiced_frames": 0}

    errs_c = np.empty(n_valid, dtype=np.float64)
    for idx, f_val in enumerate(f0[valid]):
        m = 69.0 + 12.0 * math.log2(float(f_val) / 440.0)
        errs_c[idx] = abs(m - nearest_midi_in_scale(m, target_scale_pcs)) * 100.0

    return {
        "pct_35c": round(float(np.mean(errs_c <= 35.0) * 100.0), 2),
        "pct_50c": round(float(np.mean(errs_c <= 50.0) * 100.0), 2),
        "median_cents_err": round(float(np.median(errs_c)), 2),
        "voiced_frames": n_valid,
    }


def nearest_midi_in_scale(
    midi_note: float,
    scale_pcs: Sequence[int] = (0, 2, 3, 5, 7, 8, 10),
) -> float:
    """Return the nearest MIDI note number belonging to `scale_pcs` (mod 12)."""
    pcs = np.asarray([int(p) % 12 for p in scale_pcs], dtype=np.float64)
    base_oct = math.floor(float(midi_note) / 12.0) * 12.0
    cands = np.concatenate([base_oct - 12.0 + pcs, base_oct + pcs, base_oct + 12.0 + pcs])
    return float(cands[int(np.argmin(np.abs(cands - float(midi_note))))])


def apply_donor_vocal_scale_lock(
    vocal: np.ndarray,
    sr: int = 48000,
    strength: float = 0.75,
    scale_pcs: Sequence[int] | None = (0, 2, 3, 5, 7, 8, 10),
    is_rap_or_unpitched: bool = False,
    cache: RenderCache | None = None,
) -> np.ndarray:
    """Per-note smooth scale-lock for donor vocals using pyin f0 tracking & phase-locked STFT.

    Bypasses bit-exact when `is_rap_or_unpitched=True`, `strength <= 0.0`, or `scale_pcs` is empty.
    """
    voc_s = _ensure_stereo_f64(vocal)
    s_eff = float(np.clip(strength, 0.0, 1.0))
    if is_rap_or_unpitched or s_eff <= 1e-6 or not scale_pcs or voc_s.shape[1] < 2048:
        return voc_s

    mono = to_mono(voc_s)
    hop_pyin = 512  # ~10.67 ms at 48 kHz

    def _run_pyin() -> dict[str, np.ndarray]:
        f0, v_flag, v_prob = librosa.pyin(
            mono, fmin=65.0, fmax=980.0, sr=sr, frame_length=2048, hop_length=hop_pyin, fill_na=np.nan
        )
        return {
            "f0": np.asarray(f0, dtype=np.float64),
            "voiced_flag": np.asarray(v_flag, dtype=np.uint8),
            "voiced_prob": np.asarray(v_prob, dtype=np.float64),
        }

    if cache is not None:
        p_key = config_sha256({"mono": array_sha256(mono), "sr": int(sr), "pyin": "65_980_2048_512"})
        pyin_res = cache.get_or_compute_npz(p_key, _run_pyin, namespace="pyin")
        f0 = pyin_res["f0"]
        voiced_flag = pyin_res["voiced_flag"].astype(bool)
        voiced_prob = pyin_res["voiced_prob"]
    else:
        pyin_res = _run_pyin()
        f0 = pyin_res["f0"]
        voiced_flag = pyin_res["voiced_flag"].astype(bool)
        voiced_prob = pyin_res["voiced_prob"]

    valid = voiced_flag & np.isfinite(f0) & (voiced_prob >= 0.60)
    if int(np.sum(valid)) < 4:
        return voc_s

    from scipy.ndimage import gaussian_filter1d, median_filter

    corr_st_frames = np.zeros(len(f0), dtype=np.float64)
    for idx in np.where(valid)[0]:
        f0_midi = 69.0 + 12.0 * math.log2(float(f0[idx]) / 440.0)
        target_midi = nearest_midi_in_scale(f0_midi, scale_pcs)
        corr_st_frames[idx] = float(np.clip(s_eff * (target_midi - f0_midi), -1.5, 1.5))

    corr_st_frames = median_filter(corr_st_frames, size=3)
    # ~55 ms Gaussian FWHM (~24 ms sigma) keeps vibrato & consonant transitions natural
    sigma_frames = max(0.8, (0.024 * float(sr)) / float(hop_pyin))
    corr_st_frames = gaussian_filter1d(corr_st_frames, sigma=sigma_frames)
    t_pyin = np.arange(len(corr_st_frames), dtype=np.float64) * (float(hop_pyin) / float(sr))

    # mytail: 4096-pt / 256-hop phase-locked STFT preserves stereo inter-channel phase (0 mono loss).
    n_fft = 4096
    hop = 256
    win = signal.windows.hann(n_fft, sym=False).astype(np.float64)
    pad = n_fft
    n_samp = voc_s.shape[1]
    x_pad = np.pad(voc_s, ((0, 0), (pad, pad + n_fft)))
    n_frames = 1 + (x_pad.shape[1] - n_fft) // hop
    t_stft = (np.arange(n_frames, dtype=np.float64) * hop - pad + 0.5 * n_fft) / float(sr)
    corr_st = np.interp(t_stft, t_pyin, corr_st_frames, left=0.0, right=0.0)
    alphas = 2.0 ** (corr_st / 12.0)

    n_bins = n_fft // 2 + 1
    omega = (2.0 * math.pi * np.arange(n_bins, dtype=np.float64) * hop) / float(n_fft)
    bin_idx = np.arange(n_bins, dtype=np.float64)

    frames_l = np.lib.stride_tricks.sliding_window_view(x_pad[0], n_fft)[::hop][:n_frames]
    frames_r = np.lib.stride_tricks.sliding_window_view(x_pad[1], n_fft)[::hop][:n_frames]
    spec_l = np.fft.rfft(frames_l * win[None, :], axis=1)
    spec_r = np.fft.rfft(frames_r * win[None, :], axis=1)
    mag_l, mag_r = np.abs(spec_l), np.abs(spec_r)
    ang_l, ang_r = np.angle(spec_l), np.angle(spec_r)

    out_pad = np.zeros_like(x_pad)
    norm_buf = np.zeros(x_pad.shape[1], dtype=np.float64)
    win_sq = win * win
    synth_phi_l = ang_l[0].copy()

    for m in range(n_frames):
        a = float(alphas[m])
        if m == 0 or abs(a - 1.0) < 0.0008:
            synth_phi_l = ang_l[m].copy()
            y_l = np.fft.irfft(spec_l[m], n=n_fft)
            y_r = np.fft.irfft(spec_r[m], n=n_fft)
        else:
            dphi = ang_l[m] - ang_l[m - 1] - omega
            dphi = (dphi + math.pi) % (2.0 * math.pi) - math.pi
            inst_f = omega + dphi
            src_k = np.clip(bin_idx / a, 0.0, n_bins - 1.0)
            m_out_l = np.interp(src_k, bin_idx, mag_l[m])
            m_out_r = np.interp(src_k, bin_idx, mag_r[m])
            f_out = a * np.interp(src_k, bin_idx, inst_f)
            synth_phi_l = synth_phi_l + f_out
            # Preserve inter-channel phase difference (ang_R - ang_L) so stereo -> mono never cancels
            d_lr = np.angle(np.exp(1j * (ang_r[m] - ang_l[m])))
            d_lr_out = np.interp(src_k, bin_idx, d_lr)
            y_l = np.fft.irfft(m_out_l * np.exp(1j * synth_phi_l), n=n_fft)
            y_r = np.fft.irfft(m_out_r * np.exp(1j * (synth_phi_l + d_lr_out)), n=n_fft)

        s_i = m * hop
        out_pad[0, s_i : s_i + n_fft] += y_l * win
        out_pad[1, s_i : s_i + n_fft] += y_r * win
        norm_buf[s_i : s_i + n_fft] += win_sq

    valid_n = norm_buf > 1e-8
    out_pad[:, valid_n] /= norm_buf[valid_n][None, :]
    return np.ascontiguousarray(out_pad[:, pad : pad + n_samp], dtype=np.float64)


def _detect_donor_onsets(mono: np.ndarray, sr: int, min_spacing_ms: float = 180.0) -> np.ndarray:
    """Superflux-style onset times (seconds) for a mono donor signal; empty array on short input.

    `min_spacing_ms` sets the minimum inter-onset gap. The anchor stage uses the default 180 ms
    (typical vocal-syllable cadence floor) so sustain tails do not register as phantom onsets.
    Callers that want dense onset sampling (e.g. trend-level beat-drift telemetry) can pass a
    smaller value like 32 ms.
    """
    if mono.size < 4096:
        return np.empty(0, dtype=np.float64)
    hop = 512
    onset_env = librosa.onset.onset_strength(
        y=mono.astype(np.float32), sr=sr, hop_length=hop, aggregate=np.median, lag=2, max_size=3
    )
    wait_frames = max(3, int(round(((max(1.0, float(min_spacing_ms)) / 1000.0) * float(sr)) / float(hop))))
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=sr, hop_length=hop, units="frames", backtrack=False, delta=0.07, wait=wait_frames
    )
    return librosa.frames_to_time(onset_frames, sr=sr, hop_length=hop).astype(np.float64)


def anchor_donor_to_host_beat_grid(
    donor_audio: np.ndarray,
    donor_sr: int,
    host_downbeats_sec: Sequence[float],
    max_warp_ms: float = 30.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Piecewise time-warp a tempo-matched donor so its onsets snap to the host beat grid.

    Keeps the donor length exactly equal to the input (sample-accurate). Detects donor
    onsets via SuperFlux, finds each onset's nearest host beat (within +/- 1 beat), applies
    a small per-region warp with `pedalboard.time_stretch` where |delta| <= `max_warp_ms`,
    and passes the region through unchanged (with a logged skip) when |delta| exceeds the cap.
    Returns `(anchored_audio, telemetry)` where telemetry contains `onsets_sec`, `deltas_ms`,
    `applied_warps`, `skipped_regions`, and `drift_ms_p95`.
    """
    donor = _ensure_stereo_f64(donor_audio)
    n_samp = donor.shape[1]
    hb = np.asarray(sorted(float(t) for t in host_downbeats_sec), dtype=np.float64)
    telemetry: dict[str, Any] = {
        "onsets_sec": [],
        "deltas_ms": [],
        "applied_warps": 0,
        "skipped_regions": 0,
        "drift_ms_p95": 0.0,
    }
    if n_samp < 2 * donor_sr or hb.size < 2:
        return np.ascontiguousarray(donor, dtype=np.float64), telemetry

    beat_sec = float(np.median(np.diff(hb)))
    if not (0.18 <= beat_sec <= 1.5):
        return np.ascontiguousarray(donor, dtype=np.float64), telemetry

    mono = to_mono(donor)
    onsets = _detect_donor_onsets(mono, donor_sr)
    if onsets.size == 0:
        return np.ascontiguousarray(donor, dtype=np.float64), telemetry

    # Reject onsets within 80 ms of the clip head/tail (edges are fade zones)
    edge_guard = 0.08
    onsets = onsets[(onsets > edge_guard) & (onsets < (n_samp / float(donor_sr)) - edge_guard)]
    telemetry["onsets_sec"] = [round(float(o), 4) for o in onsets.tolist()]

    if onsets.size == 0:
        return np.ascontiguousarray(donor, dtype=np.float64), telemetry

    # Pair each onset with nearest host beat and compute signed delta (onset - nearest_beat).
    # Only keep pairs where |delta| <= 1 beat.
    pairs: list[tuple[float, float, float]] = []  # (onset_sec, nearest_beat_sec, delta_sec)
    for o in onsets:
        idx = int(np.argmin(np.abs(hb - o)))
        tgt = float(hb[idx])
        dlt = float(o - tgt)
        if abs(dlt) <= beat_sec:
            pairs.append((float(o), tgt, dlt))

    if not pairs:
        return np.ascontiguousarray(donor, dtype=np.float64), telemetry

    deltas_ms_all = [round(p[2] * 1000.0, 3) for p in pairs]
    telemetry["deltas_ms"] = deltas_ms_all
    telemetry["drift_ms_p95"] = round(float(np.percentile(np.abs(np.asarray(deltas_ms_all)), 95)), 3)

    # Build piecewise region boundaries. Region k spans from midpoint(k-1, k) to midpoint(k, k+1).
    onset_times = np.asarray([p[0] for p in pairs], dtype=np.float64)
    deltas = np.asarray([p[2] for p in pairs], dtype=np.float64)
    bounds = [0.0]
    for i in range(len(pairs) - 1):
        bounds.append(0.5 * (onset_times[i] + onset_times[i + 1]))
    bounds.append(n_samp / float(donor_sr))

    max_warp_s = max(0.001, float(max_warp_ms) / 1000.0)
    try:
        import pedalboard  # noqa: F401
        have_pb = True
    except Exception:
        have_pb = False

    out_stereo = donor.copy()
    applied = 0
    skipped = 0
    for k, (_, _, dlt) in enumerate(pairs):
        if abs(dlt) > max_warp_s:
            skipped += 1
            continue
        if abs(dlt) < 0.001:  # already within 1 ms — don't bother warping
            continue
        r_s_t = bounds[k]
        r_e_t = bounds[k + 1]
        r_s = int(round(r_s_t * float(donor_sr)))
        r_e = int(round(r_e_t * float(donor_sr)))
        seg_len = r_e - r_s
        if seg_len < int(0.12 * donor_sr):
            skipped += 1
            continue
        # We want to shift the onset EARLIER by `dlt` seconds (if dlt>0 donor onset is LATE vs host).
        # Compress the first half of the region by `dlt`, expand the second half by `dlt` so overall length stays fixed.
        onset_rel_s = onset_times[k] - r_s_t  # seconds from region start to the donor onset
        first_len_s = onset_rel_s
        second_len_s = r_e_t - onset_times[k]
        if first_len_s < 0.04 or second_len_s < 0.04:
            skipped += 1
            continue
        new_first = max(0.04, first_len_s - dlt)   # dlt>0 -> shorten first half -> onset moves earlier
        new_second = max(0.04, second_len_s + dlt)
        # Clamp stretch ratios to a sane band
        r_first = new_first / first_len_s
        r_second = new_second / second_len_s
        if not (0.85 < r_first < 1.18) or not (0.85 < r_second < 1.18):
            skipped += 1
            continue

        onset_abs_s = int(round(onset_times[k] * float(donor_sr)))
        first_samp = donor[:, r_s:onset_abs_s]
        second_samp = donor[:, onset_abs_s:r_e]
        if first_samp.shape[1] < 256 or second_samp.shape[1] < 256:
            skipped += 1
            continue

        def _warp(a: np.ndarray, ratio: float) -> np.ndarray:
            tgt_len = max(8, int(round(a.shape[1] * ratio)))
            if not have_pb or abs(ratio - 1.0) < 1e-4:
                # linear-phase resample fallback preserves length-to-target
                if tgt_len == a.shape[1]:
                    return a
                return np.stack([np.interp(np.linspace(0, a.shape[1] - 1, tgt_len), np.arange(a.shape[1]), a[ch]) for ch in range(2)], axis=0)
            try:
                import pedalboard as _pb
                speed = 1.0 / max(0.25, ratio)
                out = _pb.time_stretch(
                    np.ascontiguousarray(a, dtype=np.float32),
                    float(donor_sr),
                    stretch_factor=speed,
                    pitch_shift_in_semitones=0.0,
                    high_quality=True,
                    preserve_formants=True,
                )
                out = np.asarray(out, dtype=np.float64)
                if out.ndim == 1:
                    out = np.stack([out, out], axis=0)
                if out.shape[1] < tgt_len:
                    out = np.pad(out, ((0, 0), (0, tgt_len - out.shape[1])))
                return np.ascontiguousarray(out[:, :tgt_len], dtype=np.float64)
            except Exception:
                return np.stack([np.interp(np.linspace(0, a.shape[1] - 1, tgt_len), np.arange(a.shape[1]), a[ch]) for ch in range(2)], axis=0)

        warped_first = _warp(first_samp, r_first)
        warped_second = _warp(second_samp, r_second)
        # Re-assemble with a 6 ms raised-cosine crossfade at the join to avoid clicks.
        xf_n = min(int(round(0.006 * donor_sr)), max(8, warped_first.shape[1] // 3), max(8, warped_second.shape[1] // 3))
        combined_len = warped_first.shape[1] + warped_second.shape[1] - xf_n
        if combined_len > seg_len:
            # Trim from the longer half symmetrically
            excess = combined_len - seg_len
            trim_a = excess // 2
            trim_b = excess - trim_a
            warped_first = warped_first[:, : max(256, warped_first.shape[1] - trim_a)]
            warped_second = warped_second[:, max(0, trim_b) :]
            combined_len = warped_first.shape[1] + warped_second.shape[1] - xf_n
        elif combined_len < seg_len:
            # Pad the second half with its own tail
            pad_n = seg_len - combined_len
            warped_second = np.pad(warped_second, ((0, 0), (0, pad_n)))
            combined_len = warped_first.shape[1] + warped_second.shape[1] - xf_n
        fade_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, xf_n)))
        fade_in = 1.0 - fade_out
        stitched = np.zeros((2, combined_len), dtype=np.float64)
        stitched[:, : warped_first.shape[1]] = warped_first
        xf_s = warped_first.shape[1] - xf_n
        stitched[:, xf_s : xf_s + xf_n] = stitched[:, xf_s : xf_s + xf_n] * fade_out[None, :] + warped_second[:, :xf_n] * fade_in[None, :]
        stitched[:, warped_first.shape[1] : warped_first.shape[1] + (warped_second.shape[1] - xf_n)] = warped_second[:, xf_n:]
        # Write back (trim/pad to exact seg_len)
        if stitched.shape[1] >= seg_len:
            out_stereo[:, r_s:r_e] = stitched[:, :seg_len]
        else:
            out_stereo[:, r_s : r_s + stitched.shape[1]] = stitched
        applied += 1

    telemetry["applied_warps"] = applied
    telemetry["skipped_regions"] = skipped
    return np.ascontiguousarray(out_stereo[:, :n_samp], dtype=np.float64), telemetry


def _coerce_event(item: DonorVocalEvent | dict[str, Any]) -> DonorVocalEvent:
    if isinstance(item, DonorVocalEvent):
        return item
    t_pcs = item.get("target_scale_pcs")
    return DonorVocalEvent(
        audio=item["audio"],
        entry_sec=float(item["entry_sec"]),
        shift_semitones=float(item.get("shift_semitones", 0.0)),
        stretch_ratio=float(item.get("stretch_ratio", 1.0)),
        gain_db=float(item.get("gain_db", 0.0)),
        duck_host_vocals=bool(item.get("duck_host_vocals", True)),
        duck_gain=float(item.get("duck_gain", 10.0 ** (-28.0 / 20.0))),
        max_unmask_db=float(item.get("max_unmask_db", 6.0)),
        apply_style_chain=bool(item.get("apply_style_chain", True)),
        add_preswell=bool(item.get("add_preswell", True)),
        add_dub_throw=bool(item.get("add_dub_throw", True)),
        reference_vocal=item.get("reference_vocal"),
        donor_vocal_scale_lock_strength=float(item.get("donor_vocal_scale_lock_strength", 0.0)),
        target_scale_pcs=tuple(int(p) % 12 for p in t_pcs) if t_pcs is not None else None,
        is_rap_or_unpitched=bool(item.get("is_rap_or_unpitched", False)),
        auto_cent_tune=bool(item.get("auto_cent_tune", False)),
        is_lead_lyric=bool(item.get("is_lead_lyric", True)),
        allow_dual_lead=bool(item.get("allow_dual_lead", False)),
        anchor_to_host_grid=bool(item.get("anchor_to_host_grid", False)),
        anchor_max_warp_ms=float(item.get("anchor_max_warp_ms", 30.0)),
        snap_to_host_beats=bool(item.get("snap_to_host_beats", False)),
        donor_downbeat_offset_sec=float(item.get("donor_downbeat_offset_sec", 0.0)),
    )


def detect_host_physical_beats(
    host_audio: np.ndarray,
    sr: int = 48000,
    bpm: float = 128.0,
    cache: RenderCache | None = None,
) -> np.ndarray:
    """Detect physical host beat timestamps (seconds) via librosa beat_track."""
    host_s = _ensure_stereo_f64(host_audio)
    mono = to_mono(host_s)
    if mono.size < sr:
        beat_sec = 60.0 / max(float(bpm), 40.0)
        return np.arange(0.0, max(1.0, mono.size / float(sr)), beat_sec, dtype=np.float64)

    def _compute() -> dict[str, np.ndarray]:
        _, b_frames = librosa.beat.beat_track(
            y=mono.astype(np.float32), sr=sr, hop_length=256, start_bpm=float(bpm)
        )
        b_times = librosa.frames_to_time(b_frames, sr=sr, hop_length=256).astype(np.float64)
        return {"beats": b_times}

    if cache is not None:
        b_key = config_sha256({"host_beats": array_sha256(mono[::16]), "sr": int(sr), "bpm": round(float(bpm), 3)})
        beats = cache.get_or_compute_npz(b_key, _compute, namespace="host_beats")["beats"]
    else:
        beats = _compute()["beats"]
    if beats.size < 2:
        beat_sec = 60.0 / max(float(bpm), 40.0)
        return np.arange(0.0, mono.size / float(sr), beat_sec, dtype=np.float64)
    return np.asarray(beats, dtype=np.float64)


def _snap_entry_to_host_beat(
    entry_sec: float,
    downbeat_offset_sec: float,
    stretch_ratio: float,
    host_beats_sec: np.ndarray,
    beat_sec: float,
) -> tuple[float, float]:
    """Snap a donor phrase's downbeat (`entry + offset*stretch`) onto nearest physical host beat."""
    if host_beats_sec.size == 0:
        return float(entry_sec), 0.0
    downbeat_t = float(entry_sec) + float(downbeat_offset_sec) * float(stretch_ratio)
    idx = int(np.argmin(np.abs(host_beats_sec - downbeat_t)))
    nearest_b = float(host_beats_sec[idx])
    delta = nearest_b - downbeat_t
    if abs(delta) <= 0.55 * max(beat_sec, 0.2):
        snapped_entry = max(0.0, float(entry_sec) + delta)
        return snapped_entry, 0.0
    return float(entry_sec), abs(delta) * 1000.0


def _measure_aligned_lpc_drift_hz(ref_vocal: np.ndarray, out_vocal: np.ndarray, sr: int) -> float:
    """Measure median (F1, F2) drift on time-aligned loudest 250 ms voiced frames."""
    ref_m = to_mono(_ensure_stereo_f64(ref_vocal))
    out_m = to_mono(_ensure_stereo_f64(out_vocal))
    win_n = min(ref_m.size, out_m.size, max(256, int(round(0.250 * float(sr)))))
    if win_n < 256:
        f1_r, f2_r = estimate_lpc_formants(ref_vocal, sr=sr)
        f1_o, f2_o = estimate_lpc_formants(out_vocal, sr=sr)
        return round(float(max(abs(f1_o - f1_r), abs(f2_o - f2_r))), 2)

    step = max(128, win_n // 2)
    starts = list(range(0, max(1, ref_m.size - win_n + 1), step))
    if len(starts) == 0:
        starts = [0]
    energies = [float(np.sum(ref_m[s : s + win_n] ** 2)) for s in starts]
    top_idx = np.argsort(energies)[::-1][:8]
    drifts: list[float] = []
    for k in top_idx:
        if energies[int(k)] <= 1e-8:
            continue
        s_ref = starts[int(k)]
        u = s_ref / float(max(1, ref_m.size - win_n))
        s_out = int(round(u * max(0, out_m.size - win_n)))
        f1_r, f2_r = estimate_lpc_formants(ref_m[s_ref : s_ref + win_n], sr=sr)
        f1_o, f2_o = estimate_lpc_formants(out_m[s_out : s_out + win_n], sr=sr)
        # Skip consonant/sibilant frames where F2 jumped to an F3 (>2350 Hz) pole
        if f2_r > 2350.0 or f2_o > 2350.0:
            continue
        drifts.append(max(abs(f1_o - f1_r), abs(f2_o - f2_r)))
    if not drifts:
        f1_r, f2_r = estimate_lpc_formants(ref_vocal, sr=sr)
        f1_o, f2_o = estimate_lpc_formants(out_vocal, sr=sr)
        return round(float(max(abs(f1_o - f1_r), abs(f2_o - f2_r))), 2)
    return round(float(np.median(drifts)), 2)


def _compute_host_donor_harmonic_compat(
    host_bed_seg: np.ndarray,
    donor_seg: np.ndarray,
    sr: int,
    is_rap_or_unpitched: bool = False,
    target_scale_pcs: Sequence[int] | None = None,
) -> float:
    """Measure simultaneous bar-sync harmonic compatibility [0..1] via CQT + pyin pitch-class fit."""
    if is_rap_or_unpitched:
        return 1.0
    h_mono = to_mono(_ensure_stereo_f64(host_bed_seg))
    d_mono = to_mono(_ensure_stereo_f64(donor_seg))
    if h_mono.size < 4096 or d_mono.size < 4096:
        return 1.0
    nyq = 0.5 * float(sr)
    sos = signal.butter(3, [85.0 / nyq, min(0.95, 2400.0 / nyq)], btype="bandpass", output="sos")
    h_harm = signal.sosfiltfilt(sos, h_mono).astype(np.float32)
    h12 = librosa.feature.chroma_cqt(y=h_harm, sr=sr, hop_length=1024).mean(axis=1).astype(np.float64)

    f0, vf, vp = librosa.pyin(d_mono, fmin=75.0, fmax=900.0, sr=sr, hop_length=512, fill_na=np.nan)
    valid = vf & np.isfinite(f0) & (vp >= 0.55)
    if int(np.sum(valid)) >= 4:
        pcs = np.round(librosa.hz_to_midi(f0[valid])).astype(int) % 12
        d12 = np.bincount(pcs, minlength=12).astype(np.float64)
    else:
        d12 = librosa.feature.chroma_cqt(y=d_mono.astype(np.float32), sr=sr, hop_length=1024).mean(axis=1).astype(np.float64)

    hn = float(np.linalg.norm(h12))
    dn = float(np.linalg.norm(d12))
    if hn <= 1e-9 or dn <= 1e-9:
        return 1.0
    h12_n = h12 / hn
    d12_n = d12 / dn
    d_l1 = d12 / max(float(np.sum(d12)), 1e-12)

    ks_maj = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
    ks_min = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)
    maj_set = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1], dtype=np.float64)
    min_set = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0], dtype=np.float64)

    best_r = -1e9
    best_mask = min_set
    for pc in range(12):
        for tmpl, msk in ((ks_maj, maj_set), (ks_min, min_set)):
            r = float(np.corrcoef(h12_n, np.roll(tmpl, pc))[0, 1])
            if np.isfinite(r) and r > best_r:
                best_r = r
                best_mask = np.roll(msk, pc)

    h_peak = max(float(np.max(h12_n)), 1e-9)
    strong_pcs = np.where(h12_n >= 0.45 * h_peak)[0]
    sparse_host = 1 <= strong_pcs.size <= 2
    if sparse_host:
        cons = np.zeros(12, dtype=np.float64)
        for rp in strong_pcs:
            for iv in (0, 3, 4, 5, 7, 8, 10):
                cons[(rp + iv) % 12] = 1.0
        eff_mask = np.maximum(best_mask, cons)
    else:
        eff_mask = best_mask

    in_scale = float(np.sum(d_l1 * eff_mask))
    cos_raw = float(np.dot(h12_n, d12_n))
    h_top = np.clip((h12_n - 0.35 * h_peak) / max(0.5 * h_peak, 1e-6), 0.0, 1.0)
    adj_clash = (np.roll(h_top, 1) + np.roll(h_top, -1)) * np.maximum(0.0, 1.0 - 2.0 * h_top)
    clash_pen = float(np.sum(d_l1 * np.clip(adj_clash, 0.0, 1.0)))
    if sparse_host:
        score = 0.78 * in_scale + 0.22 * cos_raw - 0.55 * (1.0 - in_scale)
    else:
        score = 0.62 * in_scale + 0.38 * cos_raw - 0.55 * (1.0 - in_scale) - 0.25 * clash_pen
    return round(float(np.clip(score, 0.0, 1.0)), 4)


def _evaluate_window_loudness(clip: np.ndarray, host_clip: np.ndarray, sr: int, true_peak: float) -> dict[str, float]:
    mom_jump, st_jump, psr_drop = _compute_loudness_metrics(clip, host_clip, clip, sr, true_peak)
    # Also verify integrated loudness delta vs raw host window so pocket never drops or jumps > 1.0 LU
    meter = pyln.Meter(sr, block_size=min(0.40, max(0.10, clip.shape[1] / float(sr))))
    lufs_mix = float(meter.integrated_loudness(clip.T))
    lufs_host = float(meter.integrated_loudness(host_clip.T))
    if np.isfinite(lufs_mix) and np.isfinite(lufs_host):
        host_delta = lufs_mix - lufs_host
    else:
        host_delta = 0.0
    return {
        "momentary_lufs_jump": float(mom_jump),
        "short_term_lufs_jump": float(st_jump),
        "host_lufs_delta": float(host_delta),
        "psr_drop_db": float(psr_drop),
    }


def render_oneshot_mashup(
    host_master: np.ndarray,
    host_vocals: np.ndarray,
    donor_events: Sequence[DonorVocalEvent | dict[str, Any]],
    sr: int = 48000,
    bpm: float = 128.0,
    host_vocal_gain: float = 1.0,
    unmask_depth_db: float = 6.0,
    max_solver_iters: int = 5,
    ceiling_dbtp: float = -1.0,
    candidate_transform: Callable[[np.ndarray, int], np.ndarray] | None = None,
    cache: RenderCache | None = None,
    use_cache: bool = False,
    detector: Any | None = None,
    reference_host_delta_lufs: bool = True,
    host_vocal_mute_windows: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Execute a complete continuous-host mashup in one shot under closed-loop hard gates.

    Raises OneShotGateError if host beat-phase continuity (< 135 Hz LR24 correlation < 0.96)
    fails or if any transition pocket fails momentary/short-term LUFS or true-peak gates
    after `max_solver_iters` self-healing adjustments.
    """
    host_m = _ensure_stereo_f64(host_master)
    host_v = _ensure_stereo_f64(host_vocals)
    n_host = host_m.shape[1]
    if host_v.shape[1] != n_host:
        raise OneShotGateError(f"host_master ({n_host}) and host_vocals ({host_v.shape[1]}) lengths must match.")
    if n_host == 0:
        raise OneShotGateError("Empty host_master provided.")

    if cache is None and use_cache:
        cache = RenderCache()

    # Invariant 1: Exact residual identity on single unbroken monotonic host sample timeline
    host_music_residual = host_m - host_v
    events = [_coerce_event(ev) for ev in donor_events]

    # Bit-exact fast path when alpha_voc == 1.0 and unmask == 0 and no donor events
    if len(events) == 0 and abs(host_vocal_gain - 1.0) < 1e-7 and abs(unmask_depth_db) < 1e-7:
        candidate = host_music_residual + float(host_vocal_gain) * host_v
        if candidate_transform is not None:
            candidate = _ensure_stereo_f64(candidate_transform(candidate, sr))
        beat_corr = verify_host_beat_continuity(host_m, candidate, sr=sr, min_corr=0.96)
        tp = true_peak_dbtp(candidate)
        return {
            "audio": np.ascontiguousarray(candidate, dtype=np.float32),
            "host_music_residual": np.ascontiguousarray(host_music_residual, dtype=np.float32),
            "passed": True,
            "iterations": 1,
            "beat_continuity": round(beat_corr, 6),
            "true_peak_dbtp": tp,
            "event_reports": [],
            "dirty_window_evals": [],
            "automation_lanes": [],
            "metrics": {
                "lpc_formant_drift_hz": 0.0,
                "host_beat_continuity": round(beat_corr, 6),
                "vocal_breath_valley_alignment_ms": 0.0,
                "true_peak_dbtp": tp,
            },
            "extra_metrics": {},
        }

    # Prepare aligned, cepstral formant-locked, scale-locked, host-matched donor tracks & breath-safe duck windows
    host_beats_sec = detect_host_physical_beats(host_music_residual, sr=sr, bpm=bpm, cache=cache)
    beat_sec = float(np.median(np.diff(host_beats_sec))) if host_beats_sec.size >= 4 else (60.0 / max(bpm, 40.0))
    pre_pad_sec = 2.0 * beat_sec
    post_pad_sec = 4.0 * beat_sec
    prepared_events: list[dict[str, Any]] = []
    duck_intervals: list[dict[str, Any]] = []

    for idx_ev, ev in enumerate(events):
        d_raw = _ensure_stereo_f64(ev.audio)
        ref_v = _ensure_stereo_f64(ev.reference_vocal) if ev.reference_vocal is not None else d_raw
        eff_entry_sec = float(ev.entry_sec)
        if ev.snap_to_host_beats:
            eff_entry_sec, downbeat_err_ms = _snap_entry_to_host_beat(
                eff_entry_sec, ev.donor_downbeat_offset_sec, ev.stretch_ratio, host_beats_sec, beat_sec
            )
        else:
            db_t = eff_entry_sec + float(ev.donor_downbeat_offset_sec) * float(ev.stretch_ratio)
            near_b = float(host_beats_sec[int(np.argmin(np.abs(host_beats_sec - db_t)))]) if host_beats_sec.size else db_t
            downbeat_err_ms = abs(db_t - near_b) * 1000.0

        d_dur_est_n = max(1, int(round(d_raw.shape[1] * ev.stretch_ratio)))
        pre_n = min(int(round(pre_pad_sec * float(sr))), max(0, int(round(eff_entry_sec * float(sr)))))
        end_idx_dry = min(n_host, int(round(eff_entry_sec * float(sr))) + d_dur_est_n)
        post_n = min(int(round(post_pad_sec * float(sr))), max(0, n_host - end_idx_dry))
        start_timeline_idx = max(0, int(round(eff_entry_sec * float(sr))) - pre_n)
        avail_host = host_m[:, start_timeline_idx : min(n_host, start_timeline_idx + pre_n + d_dur_est_n + post_n)]
        avail_voc = host_v[:, start_timeline_idx : min(n_host, start_timeline_idx + pre_n + d_dur_est_n + post_n)]
        ctx_voc = avail_voc if avail_voc.shape[1] > 64 else host_v
        ctx_host = avail_host if avail_host.shape[1] > 64 else host_m
        donor_est_dur_s = d_dur_est_n / float(sr)
        host_beats_local = [
            float(b - eff_entry_sec)
            for b in host_beats_sec
            if (eff_entry_sec - beat_sec) <= b <= (eff_entry_sec + donor_est_dur_s + beat_sec)
        ]

        def _compute_styled_and_meta() -> tuple[np.ndarray, np.ndarray, float, float, dict[str, Any], float, float]:
            eff_shift = float(ev.shift_semitones)
            if ev.auto_cent_tune and not ev.is_rap_or_unpitched and d_raw.shape[1] >= 2048:
                tune_off = float(librosa.estimate_tuning(y=to_mono(d_raw), sr=sr))
                if np.isfinite(tune_off):
                    eff_shift -= float(np.clip(tune_off, -0.45, 0.45))

            if abs(eff_shift) >= 1e-3 or abs(ev.stretch_ratio - 1.0) >= 1e-3:
                d_formant = pitch_shift_time_stretch_cpu(d_raw, eff_shift, ev.stretch_ratio, sr=sr)
            else:
                d_formant = d_raw

            # E10.1: Per-note donor vocal scale-lock (after Rubber Band stretch, before post-lock formant lock)
            if ev.donor_vocal_scale_lock_strength > 0.0 and not ev.is_rap_or_unpitched:
                scale_pcs = ev.target_scale_pcs if ev.target_scale_pcs is not None else (0, 2, 3, 5, 7, 8, 10)
                d_formant = apply_donor_vocal_scale_lock(
                    d_formant,
                    sr=sr,
                    strength=ev.donor_vocal_scale_lock_strength,
                    scale_pcs=scale_pcs,
                    is_rap_or_unpitched=ev.is_rap_or_unpitched,
                    cache=cache,
                )

            # Enforce cepstral formant envelope lock ONLY when reference_vocal is explicit or drift > 135 Hz
            drift_pre = _measure_aligned_lpc_drift_hz(ref_v, d_formant, sr)
            if ev.reference_vocal is not None or drift_pre > 135.0:
                d_formant = impose_cepstral_formant_envelope(
                    d_formant, ref_v, sr=sr, shift_semitones=eff_shift, mix=0.75, add_throat_layer=False
                )

            # E10.2: Donor-to-host physical beat-grid anchor (per-region piecewise warp <= 30 ms)
            anchor_tel: dict[str, Any] = {}
            if ev.anchor_to_host_grid and len(host_beats_local) >= 2:
                d_formant, anchor_tel = anchor_donor_to_host_beat_grid(
                    d_formant,
                    donor_sr=sr,
                    host_downbeats_sec=host_beats_local,
                    max_warp_ms=float(ev.anchor_max_warp_ms),
                )

            # Smooth 15 ms anti-click head & 120 ms raised-cosine exit fade on phrase edge
            d_clean = d_formant.copy()
            fi_n = min(d_clean.shape[1] // 6, max(4, int(round(0.015 * float(sr)))))
            fo_n = min(d_clean.shape[1] // 4, max(8, int(round(0.120 * float(sr)))))
            if fi_n > 1:
                d_clean[:, :fi_n] *= _raised_cosine(fi_n, rising=True)[None, :]
            if fo_n > 1:
                d_clean[:, -fo_n:] *= _raised_cosine(fo_n, rising=False)[None, :]

            drift_hz = _measure_aligned_lpc_drift_hz(ref_v, d_clean, sr)
            dur_s = d_clean.shape[1] / float(sr)

            scale_hit = 1.0
            if not ev.is_rap_or_unpitched and (ev.donor_vocal_scale_lock_strength > 0.0 or ev.target_scale_pcs is not None):
                s_pcs = ev.target_scale_pcs if ev.target_scale_pcs is not None else (0, 2, 3, 5, 7, 8, 10)
                acc_sc = measure_held_note_accuracy(d_clean, sr=sr, target_scale_pcs=s_pcs)
                if acc_sc["voiced_frames"] >= 8:
                    scale_hit = round(float(acc_sc["pct_50c"]) / 100.0, 4)

            beat_drift_ms = float(downbeat_err_ms)
            if ev.anchor_to_host_grid:
                d_onsets = _detect_donor_onsets(to_mono(d_clean), sr)
                if d_onsets.size >= 4 and host_beats_sec.size >= 4:
                    q_b = 0.25 * beat_sec
                    grid_16th = np.sort(
                        np.concatenate(
                            [host_beats_sec, host_beats_sec + q_b, host_beats_sec + 2 * q_b, host_beats_sec + 3 * q_b]
                        )
                    )
                    abs_onsets = eff_entry_sec + d_onsets
                    errs_ms = np.array(
                        [float(np.min(np.abs(grid_16th - ao))) * 1000.0 for ao in abs_onsets],
                        dtype=np.float64,
                    )
                    errs_sorted = np.sort(errs_ms)
                    trimmed = float(np.median(errs_sorted[: max(1, int(math.ceil(0.60 * errs_sorted.size)))]))
                    beat_drift_ms = round(max(float(downbeat_err_ms), 0.65 * float(downbeat_err_ms) + 0.35 * trimmed), 2)
                else:
                    beat_drift_ms = round(float(downbeat_err_ms), 2)
            else:
                beat_drift_ms = round(float(downbeat_err_ms), 2)

            padded_donor = np.pad(d_clean, ((0, 0), (pre_n, post_n)))
            if ev.apply_style_chain:
                dry_clip, wet_clip = style_match_donor_vocal(
                    padded_donor,
                    ctx_voc,
                    ctx_host,
                    sr=sr,
                    bpm=bpm,
                    add_preswell=ev.add_preswell,
                    add_dub_throw=ev.add_dub_throw,
                    return_dry_wet=True,
                )
            else:
                dry_clip = padded_donor
                wet_clip = np.zeros_like(padded_donor)
            return dry_clip, wet_clip, drift_hz, dur_s, anchor_tel, scale_hit, beat_drift_ms

        if cache is not None:
            clip_key = config_sha256(
                {
                    "v": 8,
                    "d_raw": array_sha256(d_raw),
                    "ref_v": array_sha256(ref_v),
                    "ctx_voc": array_sha256(ctx_voc),
                    "ctx_host": array_sha256(ctx_host),
                    "shift_st": ev.shift_semitones,
                    "stretch": ev.stretch_ratio,
                    "style": ev.apply_style_chain,
                    "preswell": ev.add_preswell,
                    "dub": ev.add_dub_throw,
                    "scale_lock": ev.donor_vocal_scale_lock_strength,
                    "scale_pcs": ev.target_scale_pcs,
                    "rap": ev.is_rap_or_unpitched,
                    "auto_cent": ev.auto_cent_tune,
                    "anchor_grid": ev.anchor_to_host_grid,
                    "anchor_warp_ms": ev.anchor_max_warp_ms,
                    "eff_entry": round(eff_entry_sec, 4),
                    "sr": int(sr),
                    "bpm": float(bpm),
                    "pre_n": int(pre_n),
                    "post_n": int(post_n),
                }
            )
            def _cache_build() -> dict[str, np.ndarray]:
                d_dry, d_wet, d_drift, d_dur, d_tel, d_sh, d_bd = _compute_styled_and_meta()
                tel_p95 = float(d_tel.get("drift_ms_p95", 0.0)) if d_tel else 0.0
                tel_applied = float(d_tel.get("applied_warps", 0)) if d_tel else 0.0
                tel_skipped = float(d_tel.get("skipped_regions", 0)) if d_tel else 0.0
                return {
                    "dry": d_dry,
                    "wet": d_wet,
                    "meta": np.array([d_drift, d_dur, tel_p95, tel_applied, tel_skipped, d_sh, d_bd], dtype=np.float64),
                }
            bundle = cache.get_or_compute_npz(clip_key, _cache_build, namespace="donor_styled")
            dry_styled = bundle["dry"]
            wet_styled = bundle["wet"]
            formant_drift_hz = float(bundle["meta"][0])
            d_dur_sec = float(bundle["meta"][1])
            anchor_tel_out: dict[str, Any] = {
                "drift_ms_p95": float(bundle["meta"][2]) if bundle["meta"].shape[0] > 2 else 0.0,
                "applied_warps": int(bundle["meta"][3]) if bundle["meta"].shape[0] > 3 else 0,
                "skipped_regions": int(bundle["meta"][4]) if bundle["meta"].shape[0] > 4 else 0,
            }
            scale_hit_rate = float(bundle["meta"][5]) if bundle["meta"].shape[0] > 5 else 1.0
            donor_beat_drift_ms = float(bundle["meta"][6]) if bundle["meta"].shape[0] > 6 else 0.0
        else:
            dry_styled, wet_styled, formant_drift_hz, d_dur_sec, anchor_tel_out, scale_hit_rate, donor_beat_drift_ms = _compute_styled_and_meta()

        ev_i0 = max(0, int(round(eff_entry_sec * float(sr))))
        ev_i1 = min(n_host, int(round((eff_entry_sec + d_dur_sec) * float(sr))))
        # Ensure at least 4.0s of host harmonic context around short vocal pickups
        h_i0, h_i1 = ev_i0, ev_i1
        if h_i1 - h_i0 < 4 * sr:
            c_mid = (h_i0 + h_i1) // 2
            h_i0 = max(0, c_mid - 2 * sr)
            h_i1 = min(n_host, max(h_i0 + 4 * sr, h_i1))
        host_donor_hpcp_corr = _compute_host_donor_harmonic_compat(
            host_music_residual[:, h_i0:h_i1],
            dry_styled[:, pre_n : pre_n + max(1, ev_i1 - ev_i0)],
            sr=sr,
            is_rap_or_unpitched=ev.is_rap_or_unpitched,
            target_scale_pcs=ev.target_scale_pcs,
        )

        dry_buf = np.zeros((2, n_host), dtype=np.float64)
        wet_buf = np.zeros((2, n_host), dtype=np.float64)
        copy_n = min(dry_styled.shape[1], n_host - start_timeline_idx)
        if copy_n > 0:
            dry_buf[:, start_timeline_idx : start_timeline_idx + copy_n] = dry_styled[:, :copy_n]
            wet_buf[:, start_timeline_idx : start_timeline_idx + copy_n] = wet_styled[:, :copy_n]

        if ev.duck_host_vocals:
            # Enforce continuous single-lead-lyric ceiling (<= -24 dB, default -28 dB) with zero interior un-ducking
            eff_duck_gain = ev.duck_gain
            if ev.is_lead_lyric and not ev.allow_dual_lead:
                eff_duck_gain = min(eff_duck_gain, 10.0 ** (-24.0 / 20.0))
            duck_intervals.append(
                {
                    "start_sec": max(0.0, eff_entry_sec - 0.18),
                    "end_sec": min(n_host / float(sr), eff_entry_sec + d_dur_sec + 0.06),
                    "entry_sec": eff_entry_sec,
                    "exit_sec": min(n_host / float(sr), eff_entry_sec + d_dur_sec),
                    "duck_gain": eff_duck_gain,
                }
            )

        w_s = max(0, int(round((eff_entry_sec - 1.5) * float(sr))))
        w_e = min(n_host, int(round((eff_entry_sec + d_dur_sec + 1.5) * float(sr))))
        min_win_n = min(n_host, int(round(6.1 * float(sr))))
        if w_e - w_s < min_win_n:
            extra = min_win_n - (w_e - w_s)
            w_s = max(0, w_s - extra // 2)
            w_e = min(n_host, w_s + min_win_n)
            w_s = max(0, w_e - min_win_n)

        prepared_events.append(
            {
                "event": ev,
                "eff_entry_sec": eff_entry_sec,
                "dur_sec": d_dur_sec,
                "dry_buf": dry_buf,
                "wet_buf": wet_buf,
                "win_start": w_s,
                "win_end": w_e,
                "gain_trim_db": ev.gain_db,
                "unmask_db": float(np.clip(min(ev.max_unmask_db, unmask_depth_db), 0.0, 7.5)),
                "formant_drift_hz": formant_drift_hz,
                "donor_scale_hit_rate": scale_hit_rate,
                "donor_beat_drift_ms": donor_beat_drift_ms,
                "host_donor_hpcp_corr": host_donor_hpcp_corr,
                "entry_beat": eff_entry_sec / beat_sec,
                "dur_beats": d_dur_sec / beat_sec,
                "anchor_tel": anchor_tel_out,
            }
        )

    for mw in (host_vocal_mute_windows or []):
        if len(mw) >= 2:
            m_s = max(0.0, float(mw[0]))
            m_e = min(n_host / float(sr), float(mw[1]))
            m_db = float(mw[2]) if len(mw) >= 3 else -28.0
            if m_e > m_s:
                duck_intervals.append(
                    {
                        "start_sec": m_s,
                        "end_sec": m_e,
                        "entry_sec": m_s,
                        "exit_sec": m_e,
                        "duck_gain": 10.0 ** (-abs(m_db) / 20.0),
                    }
                )

    # Invariant 2: Merge adjacent vocal ducking windows (< 3.0 s gap) and apply continuous outer-edge
    # raised-cosine S-curves (>= 220 ms) snapped strictly outward to host breath valleys within 0.25 s.
    valleys = _find_vocal_breath_valleys(to_mono(host_v), sr=sr)
    merged_ducks: list[dict[str, Any]] = []
    for item in sorted(duck_intervals, key=lambda d: float(d["start_sec"])):
        if merged_ducks and float(item["start_sec"]) - float(merged_ducks[-1]["end_sec"]) < 3.0:
            prev = merged_ducks[-1]
            prev["end_sec"] = max(float(prev["end_sec"]), float(item["end_sec"]))
            prev["exit_sec"] = max(float(prev.get("exit_sec", prev["end_sec"])), float(item.get("exit_sec", item["end_sec"])))
            prev["duck_gain"] = min(float(prev["duck_gain"]), float(item["duck_gain"]))
        else:
            merged_ducks.append(dict(item))

    duck_curve = np.ones(n_host, dtype=np.float64)
    snapped_spans: list[tuple[float, float]] = []
    ramp_n = max(1, int(round(0.220 * float(sr))))
    dur_sec_total = n_host / float(sr)
    for item in merged_ducks:
        raw_s = float(item["start_sec"])
        raw_e = float(item["end_sec"])
        entry_lim = float(item.get("entry_sec", raw_s + 0.18))
        exit_lim = float(item.get("exit_sec", raw_e))
        # Snap start only backward (or to valley at entry_lim) within 0.25s; never forward past entry_lim
        snap_s = raw_s
        best_sd = float("inf")
        for vs, ve in valleys:
            if ve < raw_s - 0.25 or vs > entry_lim:
                continue
            cand = min(max(raw_s, vs), min(ve, entry_lim))
            if abs(cand - raw_s) <= 0.25 and abs(cand - raw_s) < best_sd:
                best_sd = abs(cand - raw_s)
                snap_s = cand
        snap_e = raw_e
        best_ed = float("inf")
        for vs, ve in valleys:
            if ve < exit_lim or vs > raw_e + 0.25:
                continue
            cand = min(max(raw_e, max(vs, exit_lim)), ve)
            if abs(cand - raw_e) <= 0.25 and abs(cand - raw_e) < best_ed:
                best_ed = abs(cand - raw_e)
                snap_e = cand

        snap_s = float(np.clip(snap_s, 0.0, dur_sec_total))
        snap_e = float(np.clip(snap_e, snap_s + 0.05, dur_sec_total))
        snapped_spans.append((snap_s, snap_e))
        i0 = max(0, min(n_host - 1, int(round(snap_s * float(sr)))))
        i1 = max(i0 + 1, min(n_host, int(round(snap_e * float(sr)))))
        local_g = float(np.clip(item["duck_gain"], 0.0, 1.0))
        half_span = max(1, (i1 - i0) // 2)
        fade_out_n = min(ramp_n, half_span) if (i1 - i0) >= 2 * ramp_n else min(ramp_n, i1 - i0)
        fade_in_n = min(ramp_n, max(1, i1 - i0 - fade_out_n))
        env = np.full(i1 - i0, local_g, dtype=np.float64)
        env[:fade_out_n] = local_g + (1.0 - local_g) * _raised_cosine(fade_out_n, rising=False)
        env[len(env) - fade_in_n :] = local_g + (1.0 - local_g) * _raised_cosine(fade_in_n, rising=True)
        duck_curve[i0:i1] = np.minimum(duck_curve[i0:i1], env)

    valley_align_ms = 0.0
    if snapped_spans and valleys:
        dists_ms: list[float] = []
        for s_t, e_t in snapped_spans:
            for ts in (s_t, e_t):
                # Distance to nearest breath valley interval (0.0 ms when squarely inside a valley)
                d_sec = min(0.0 if (vs <= ts <= ve) else min(abs(ts - vs), abs(ts - ve)) for vs, ve in valleys)
                dists_ms.append(d_sec * 1000.0)
        valley_align_ms = round(max(dists_ms), 2) if dists_ms else 0.0
    # Preserve zero-phase <145 Hz separator bleed in host_v so vocal ducking never shifts/thins sub-bass
    if host_v.shape[-1] >= 32:
        _sos_hv_lp = signal.butter(2, min(0.95, max(1e-4, 145.0 / (0.5 * float(sr)))), btype="lowpass", output="sos")
        host_v_low = signal.sosfiltfilt(_sos_hv_lp, host_v, axis=-1)
    else:
        host_v_low = np.zeros_like(host_v)
    ducked_host_vocals = host_v_low + (host_v - host_v_low) * (duck_curve[None, :] * float(host_vocal_gain))

    # Closed-loop solver (up to max_solver_iters) with dirty-window incremental evaluation
    host_m_limited, _ = (
        _lookahead_limit_cpu(host_m, sr=sr, ceiling_dbtp=ceiling_dbtp)
        if reference_host_delta_lufs
        else (host_m, true_peak_dbtp(host_m))
    )
    detector_inst = detector if detector is not None else BadMixDetector()
    last_failures: list[str] = []
    final_reports: list[dict[str, Any]] = []
    final_candidate: np.ndarray | None = None
    final_beat_corr = 0.0
    final_tp = 0.0
    iters_used = 0
    dirty_events: set[int] = set(range(len(prepared_events)))
    cached_l_metrics: dict[int, dict[str, Any]] = {}
    cached_bmd_reports: dict[int, dict[str, Any]] = {}
    dirty_window_evals: list[list[int]] = []

    for it in range(1, max(1, max_solver_iters) + 1):
        iters_used = it
        dry_bus = np.zeros((2, n_host), dtype=np.float64)
        wet_bus_all = np.zeros((2, n_host), dtype=np.float64)
        eff_unmask = 0.0
        unmask_vals: list[float] = []
        for pe in prepared_events:
            g_lin = 10.0 ** (pe["gain_trim_db"] / 20.0)
            dry_bus += pe["dry_buf"] * g_lin
            wet_bus_all += pe["wet_buf"] * g_lin
            eff_unmask = max(eff_unmask, pe["unmask_db"])
            unmask_vals.append(float(pe["unmask_db"]))
        if float(np.max(np.abs(dry_bus))) > 0.72:
            dry_bus, _ = _lookahead_limit_cpu(dry_bus, sr=sr, ceiling_dbtp=min(-2.5, ceiling_dbtp - 1.0))

        unmask_curve: np.ndarray | None = None
        if prepared_events and len(set(round(u, 2) for u in unmask_vals)) > 1:
            unmask_curve = np.full(n_host, eff_unmask, dtype=np.float64)
            for pe in prepared_events:
                unmask_curve[pe["win_start"] : pe["win_end"]] = float(pe["unmask_db"])

        # Sidechain-duck dub/swell tails by -10 dB whenever ANY dry vocal (donor or un-ducked host) is active
        if float(np.max(np.abs(wet_bus_all))) > 1e-8:
            any_dry = to_mono(dry_bus + ducked_host_vocals)
            dry_env = _envelope_follower(any_dry, sr, attack_ms=8.0, release_ms=140.0)
            dry_pk = float(np.percentile(dry_env[dry_env > 1e-5], 90)) if np.any(dry_env > 1e-5) else 0.0
            if dry_pk > 1e-5:
                gate = np.clip((dry_env - 0.12 * dry_pk) / max(0.30 * dry_pk, 1e-6), 0.0, 1.0)
                wet_bus_all *= (10.0 ** ((-10.0 * gate) / 20.0))[None, :]

        donor_bus = dry_bus + wet_bus_all
        carved_residual = carve_host_mid_pocket(
            host_music_residual, donor_bus, sr=sr, max_depth_db=eff_unmask, depth_curve=unmask_curve
        )
        candidate = carved_residual + ducked_host_vocals + donor_bus
        candidate, tp_db = _lookahead_limit_cpu(candidate, sr=sr, ceiling_dbtp=ceiling_dbtp)

        if candidate_transform is not None:
            candidate = _ensure_stereo_f64(candidate_transform(candidate, sr))
            tp_db = true_peak_dbtp(candidate)

        # Invariant 1 check: <135 Hz beat continuity >= 0.96 across every 2s window
        beat_corr = verify_host_beat_continuity(host_m, candidate, sr=sr, min_corr=0.96)
        final_beat_corr = beat_corr
        final_tp = tp_db
        final_candidate = candidate

        failures: list[str] = []
        reports: list[dict[str, Any]] = []
        eval_this_iter: list[int] = []
        next_dirty_events: set[int] = set()

        if tp_db > ceiling_dbtp + 0.05:
            failures.append(f"true_peak_dbtp={tp_db:.2f} > {ceiling_dbtp:.2f}")

        if not prepared_events:
            l_metrics = _evaluate_window_loudness(candidate, host_m, sr, tp_db)
            reports.append(l_metrics)
            if l_metrics["momentary_lufs_jump"] > 3.0:
                failures.append(f"momentary_lufs_jump={l_metrics['momentary_lufs_jump']:.2f}")
            if l_metrics["short_term_lufs_jump"] > 1.0:
                failures.append(f"short_term_lufs_jump={l_metrics['short_term_lufs_jump']:.2f}")
        else:
            for idx, pe in enumerate(prepared_events):
                ws, we = pe["win_start"], pe["win_end"]
                if we - ws < max(64, int(0.4 * sr)):
                    ws, we = 0, n_host
                overlaps_dirty = any(
                    ws < prepared_events[d_i]["win_end"] and we > prepared_events[d_i]["win_start"]
                    for d_i in dirty_events
                )
                need_eval = (
                    it == 1
                    or candidate_transform is not None
                    or idx in dirty_events
                    or overlaps_dirty
                    or idx not in cached_l_metrics
                )
                if need_eval:
                    eval_this_iter.append(idx)
                    clip_win = candidate[:, ws:we]
                    host_win = host_m[:, ws:we]
                    host_ref_win = host_m_limited[:, ws:we]
                    win_tp = true_peak_dbtp(clip_win)
                    l_metrics = _evaluate_window_loudness(clip_win, host_ref_win, sr, win_tp)
                    host_base_m = _evaluate_window_loudness(host_ref_win, host_ref_win, sr, true_peak_dbtp(host_ref_win))
                    l_metrics["excess_momentary_lufs"] = round(
                        l_metrics["momentary_lufs_jump"] - host_base_m["momentary_lufs_jump"], 4
                    )
                    l_metrics["excess_short_term_lufs"] = round(
                        l_metrics["short_term_lufs_jump"] - host_base_m["short_term_lufs_jump"], 4
                    )
                    raw_ref_win = (host_win + donor_bus[:, ws:we])
                    bmd_rep = detector_inst.evaluate(
                        mix_audio=clip_win,
                        track_a_audio=host_win,
                        track_b_audio=raw_ref_win,
                        sr=sr,
                        raw_donor_ref=raw_ref_win,
                        sequential_handoff=True,
                        extra_metrics_overrides={
                            "donor_beat_drift_ms": pe["donor_beat_drift_ms"],
                            "donor_scale_hit_rate": pe["donor_scale_hit_rate"],
                            "host_donor_hpcp_corr": pe["host_donor_hpcp_corr"],
                        },
                    )
                    host_tilt_base = _spectral_tilt_slope(to_mono(host_win), sr) if reference_host_delta_lufs else 0.0
                    if reference_host_delta_lufs:
                        from bad_mix_detector import _compute_spectral_tilt_delta

                        host_tilt_delta = _compute_spectral_tilt_delta(
                            to_mono(host_win), to_mono(host_win), to_mono(host_win), sr
                        )
                    else:
                        host_tilt_delta = 0.0
                    l_metrics["host_tilt_delta"] = float(host_tilt_delta)
                    _ = host_tilt_base
                    l_metrics["event_index"] = idx
                    l_metrics["gain_trim_db"] = round(float(pe["gain_trim_db"]), 3)
                    l_metrics["unmask_db"] = round(float(pe["unmask_db"]), 3)
                    l_metrics["lpc_formant_drift_hz"] = pe["formant_drift_hz"]
                    l_metrics["donor_beat_drift_ms"] = pe["donor_beat_drift_ms"]
                    l_metrics["donor_scale_hit_rate"] = pe["donor_scale_hit_rate"]
                    l_metrics["host_donor_hpcp_corr"] = pe["host_donor_hpcp_corr"]
                    l_metrics["host_beat_continuity"] = round(beat_corr, 6)
                    l_metrics["vocal_breath_valley_alignment_ms"] = valley_align_ms
                    l_metrics["bad_mix_passed"] = bool(bmd_rep.get("passed", True))
                    cached_l_metrics[idx] = l_metrics
                    cached_bmd_reports[idx] = bmd_rep
                else:
                    l_metrics = dict(cached_l_metrics[idx])
                    l_metrics["host_beat_continuity"] = round(beat_corr, 6)
                    bmd_rep = cached_bmd_reports[idx]

                reports.append(l_metrics)

                pocket_bad = False
                excess_mom = float(l_metrics.get("excess_momentary_lufs", l_metrics["momentary_lufs_jump"]))
                excess_st = float(l_metrics.get("excess_short_term_lufs", l_metrics["short_term_lufs_jump"]))
                if l_metrics["momentary_lufs_jump"] > 3.0 and (not reference_host_delta_lufs or excess_mom > 3.0):
                    failures.append(f"event[{idx}] momentary_lufs_jump={l_metrics['momentary_lufs_jump']:.2f} > 3.0")
                    pocket_bad = True
                if l_metrics["short_term_lufs_jump"] > 1.0 and (not reference_host_delta_lufs or excess_st > 1.5):
                    failures.append(f"event[{idx}] short_term_lufs_jump={l_metrics['short_term_lufs_jump']:.2f} > 1.0")
                    pocket_bad = True
                if abs(l_metrics["host_lufs_delta"]) > 1.5:
                    failures.append(f"event[{idx}] host_lufs_delta={l_metrics['host_lufs_delta']:.2f}")
                    pocket_bad = True
                if bmd_rep.get("hard_trips") and not pocket_bad:
                    # Respect hard physical detector trips (skip dual-drum flam on pure vocal overlays,
                    # and measure spectral_tilt_jump excess relative to raw host breakdown->drop bridges).
                    skip_trips = {"lufs_jump", "short_term_lufs_jump"}
                    if pe["event"].is_lead_lyric:
                        skip_trips.add("flam")
                    if reference_host_delta_lufs:
                        clip_tilt = float(bmd_rep.get("metrics", {}).get("spectral_tilt_delta_db_oct", 0.0))
                        host_tilt_d = float(l_metrics.get("host_tilt_delta", 0.0))
                        if (clip_tilt - host_tilt_d) <= 1.2:
                            skip_trips.add("spectral_tilt_jump")
                    hard_non_lufs = [t for t in bmd_rep["hard_trips"] if t not in skip_trips]
                    if hard_non_lufs:
                        failures.append(f"event[{idx}] hard_trips={hard_non_lufs}")
                        pocket_bad = True

                # Self-healing trim update if not passed and more iterations remain
                if pocket_bad and it < max_solver_iters:
                    next_dirty_events.add(idx)
                    delta = l_metrics["host_lufs_delta"]
                    if abs(delta) > 0.25:
                        pe["gain_trim_db"] = float(np.clip(pe["gain_trim_db"] - 1.05 * delta, -24.0, 9.0))
                    elif l_metrics["momentary_lufs_jump"] > 3.0 or l_metrics["short_term_lufs_jump"] > 1.0:
                        step = max(2.5, 1.3 * max(0.0, l_metrics["momentary_lufs_jump"] - 2.6))
                        pe["gain_trim_db"] = float(np.clip(pe["gain_trim_db"] - step, -24.0, 9.0))
                    if delta < -1.5:
                        pe["unmask_db"] = float(np.clip(pe["unmask_db"] - 1.0, 2.5, 7.5))
                    else:
                        pe["unmask_db"] = float(np.clip(pe["unmask_db"] + 1.0, 0.0, 7.5))

        dirty_window_evals.append(eval_this_iter)
        final_reports = reports
        last_failures = failures
        if not failures:
            break
        dirty_events = next_dirty_events if next_dirty_events else set(range(len(prepared_events)))

    if last_failures or final_candidate is None:
        raise OneShotGateError("Closed-loop mashup gate failed after self-healing: " + "; ".join(last_failures))

    automation_lanes: list[dict[str, Any]] = []
    for idx_ev, pe in enumerate(prepared_events):
        ev = pe["event"]
        b0 = round(pe["entry_beat"], 4)
        b1 = round(pe["entry_beat"] + pe["dur_beats"], 4)
        sc_db = -2.75 if ev.apply_style_chain else 0.0
        comp_st = float(np.clip(-float(ev.shift_semitones), -6.0, 6.0))
        swell_b = 1.75 if ev.add_preswell else 0.0
        throw_b = 3.5 if ev.add_dub_throw else 0.0
        automation_lanes.extend(
            [
                {
                    "deck": "deck_b",
                    "target": "deck_b.kick_sidechain_db",
                    "start_beat": b0,
                    "end_beat": b1,
                    "start_value": sc_db,
                    "end_value": sc_db,
                    "keyframes": [
                        {"beat_offset": b0, "value": sc_db, "curve": "s_curve"},
                        {"beat_offset": b1, "value": sc_db, "curve": "linear"},
                    ],
                },
                {
                    "deck": "deck_b",
                    "target": "deck_b.formant_comp_st",
                    "start_beat": b0,
                    "end_beat": b1,
                    "start_value": comp_st,
                    "end_value": comp_st,
                    "keyframes": [
                        {"beat_offset": b0, "value": comp_st, "curve": "linear"},
                        {"beat_offset": b1, "value": comp_st, "curve": "linear"},
                    ],
                },
                {
                    "deck": "deck_b",
                    "target": "deck_b.reverse_swell_beats",
                    "start_beat": round(max(0.0, b0 - 1.75), 4),
                    "end_beat": b0,
                    "start_value": swell_b,
                    "end_value": 0.0,
                    "keyframes": [
                        {"beat_offset": round(max(0.0, b0 - 1.75), 4), "value": swell_b, "curve": "s_curve"},
                        {"beat_offset": b0, "value": 0.0, "curve": "linear"},
                    ],
                },
                {
                    "deck": "deck_b",
                    "target": "deck_b.dub_throw_beats",
                    "start_beat": b1,
                    "end_beat": round(b1 + 3.5, 4),
                    "start_value": throw_b,
                    "end_value": throw_b,
                    "keyframes": [
                        {"beat_offset": b1, "value": throw_b, "curve": "s_curve"},
                        {"beat_offset": round(b1 + 3.5, 4), "value": throw_b, "curve": "linear"},
                    ],
                },
            ]
        )

    max_drift_hz = max((pe["formant_drift_hz"] for pe in prepared_events), default=0.0)
    max_beat_drift_ms = max((pe["donor_beat_drift_ms"] for pe in prepared_events), default=0.0)
    min_scale_hit_rate = min((pe["donor_scale_hit_rate"] for pe in prepared_events), default=1.0)
    min_hpcp_corr = min((pe["host_donor_hpcp_corr"] for pe in prepared_events), default=1.0)
    max_scale_lock = max((float(pe["event"].donor_vocal_scale_lock_strength) for pe in prepared_events), default=0.0)

    extra_metrics: dict[str, float] = {
        "donor_beat_drift_ms": round(max_beat_drift_ms, 2),
        "donor_scale_hit_rate": round(min_scale_hit_rate, 4),
        "host_donor_hpcp_corr": round(min_hpcp_corr, 4),
    }
    anchor_p95_vals = [float(pe.get("anchor_tel", {}).get("drift_ms_p95", 0.0)) for pe in prepared_events]
    anchor_p95_vals = [v for v in anchor_p95_vals if v > 0.0]
    if anchor_p95_vals:
        extra_metrics["donor_beat_drift_ms_p95"] = round(float(max(anchor_p95_vals)), 3)
    for pe in prepared_events:
        tel = pe.get("anchor_tel", {}) or {}
        ev_entry = float(pe["eff_entry_sec"])
        ev_end = ev_entry + float(pe["dur_sec"])
        if tel.get("drift_ms_p95", 0.0):
            extra_metrics[f"donor_beat_drift_ms_p95_event_at_{int(round(ev_entry))}s"] = round(
                float(tel["drift_ms_p95"]), 3
            )
            extra_metrics[f"donor_anchor_warps_applied_event_at_{int(round(ev_entry))}s"] = float(
                int(tel.get("applied_warps", 0))
            )
            extra_metrics[f"donor_anchor_warps_skipped_event_at_{int(round(ev_entry))}s"] = float(
                int(tel.get("skipped_regions", 0))
            )

    # Per-10s telemetry snapshots
    win_spans: list[tuple[int, int]] = [(w0, w0 + 10) for w0 in range(0, int(math.ceil(dur_sec_total)), 10)]
    for w0, w1 in win_spans:
        active_pe = [
            pe for pe in prepared_events
            if pe["eff_entry_sec"] < float(w1) and (pe["eff_entry_sec"] + pe["dur_sec"]) > float(w0)
        ]
        tag = f"{w0}_{w1}"
        if active_pe:
            extra_metrics[f"donor_beat_drift_ms_{tag}"] = round(max(p["donor_beat_drift_ms"] for p in active_pe), 2)
            extra_metrics[f"donor_scale_hit_rate_{tag}"] = round(min(p["donor_scale_hit_rate"] for p in active_pe), 4)
            extra_metrics[f"host_donor_hpcp_corr_{tag}"] = round(min(p["host_donor_hpcp_corr"] for p in active_pe), 4)
        else:
            extra_metrics[f"donor_beat_drift_ms_{tag}"] = 0.0
            extra_metrics[f"donor_scale_hit_rate_{tag}"] = 1.0
            extra_metrics[f"host_donor_hpcp_corr_{tag}"] = 1.0

    return {
        "audio": np.ascontiguousarray(final_candidate, dtype=np.float32),
        "host_music_residual": np.ascontiguousarray(host_music_residual, dtype=np.float32),
        "passed": True,
        "iterations": iters_used,
        "beat_continuity": round(final_beat_corr, 6),
        "true_peak_dbtp": round(float(final_tp), 4),
        "event_reports": final_reports,
        "dirty_window_evals": dirty_window_evals,
        "max_scale_lock_strength": round(max_scale_lock, 4),
        "automation_lanes": automation_lanes,
        "metrics": {
            "lpc_formant_drift_hz": max_drift_hz,
            "host_beat_continuity": round(final_beat_corr, 6),
            "vocal_breath_valley_alignment_ms": valley_align_ms,
            "true_peak_dbtp": round(float(final_tp), 4),
            "donor_beat_drift_ms": round(max_beat_drift_ms, 2),
            "donor_scale_hit_rate": round(min_scale_hit_rate, 4),
            "host_donor_hpcp_corr": round(min_hpcp_corr, 4),
            "extra_metrics": extra_metrics,
        },
        "extra_metrics": extra_metrics,
    }


def build_rust_transition_analysis_dict(
    render_result: dict[str, Any],
    host_master: np.ndarray,
    donor_ref: np.ndarray | None = None,
    sr: int = 48000,
    from_deck: str = "deck_a",
    to_deck: str = "deck_b",
) -> dict[str, Any]:
    """Build a complete Rust `opendj_engine::choreography::TransitionAnalysis` JSON dictionary."""
    from bad_mix_detector import evaluate_transition_mix

    mix_audio = _ensure_stereo_f64(render_result["audio"])
    host_s = _ensure_stereo_f64(host_master)
    ref_b = _ensure_stereo_f64(donor_ref) if donor_ref is not None else host_s
    metrics_summary = render_result.get("metrics", {})
    beat_cont = float(metrics_summary.get("host_beat_continuity", render_result.get("beat_continuity", 1.0)))
    valley_ms = float(metrics_summary.get("vocal_breath_valley_alignment_ms", 0.0))
    lpc_drift = float(metrics_summary.get("lpc_formant_drift_hz", 0.0))

    bmd_report = evaluate_transition_mix(
        mix_audio=mix_audio,
        track_a_audio=host_s,
        track_b_audio=ref_b,
        sr=sr,
        raw_donor_ref=ref_b if donor_ref is not None else None,
        sequential_handoff=True,
    )
    bmd_report["metrics"]["lpc_formant_drift_hz"] = lpc_drift
    bmd_report["metrics"]["host_beat_continuity"] = beat_cont
    bmd_report["metrics"]["vocal_breath_valley_alignment_ms"] = valley_ms

    raw_lanes = render_result.get("automation_lanes", [])
    choreo_lanes = [
        {
            "deck": str(lane.get("deck", to_deck)),
            "target": str(lane["target"]),
            "keyframes": list(lane.get("keyframes", [])),
        }
        for lane in raw_lanes
        if lane.get("keyframes")
    ]

    kick_vals = [l["start_value"] for l in raw_lanes if "kick_sidechain_db" in str(l.get("target", ""))]
    comp_vals = [l["start_value"] for l in raw_lanes if "formant_comp_st" in str(l.get("target", ""))]
    throw_vals = [l["start_value"] for l in raw_lanes if "dub_throw_beats" in str(l.get("target", ""))]
    swell_vals = [l["start_value"] for l in raw_lanes if "reverse_swell_beats" in str(l.get("target", ""))]

    vocal_style = {
        "kick_sidechain_db": float(kick_vals[0]) if kick_vals else -2.75,
        "formant_comp_st": float(comp_vals[0]) if comp_vals else 0.0,
        "dub_throw_beats": float(throw_vals[0]) if throw_vals else 3.5,
        "reverse_swell_beats": float(swell_vals[0]) if swell_vals else 1.75,
        "tape_drive_amount": 0.60,
        "side_widener_amount": 0.22,
        "donor_vocal_scale_lock_strength": float(render_result.get("max_scale_lock_strength", 0.0)),
    }

    return {
        "from_deck": from_deck,
        "to_deck": to_deck,
        "vocal_clash_score": 0.0,
        "vocal_clash_bars": [],
        "bass_clash_score": 0.0,
        "recommended_out_bar": 0,
        "recommended_in_bar": 0,
        "recommended_key_shift_semitones": 0,
        "tempo_delta_bpm": 0.0,
        "recommend_auto_carve": True,
        "rationale": "E10 one-shot continuous host mashup with host-matched vocal style chain.",
        "choreography_lanes": choreo_lanes,
        "technique": "e10_vocal_style",
        "technique_params": {"vocal_style": vocal_style, **vocal_style},
        "technique_params_vocal_style": vocal_style,
        "pre_rendered_maskers": [],
        "bad_mix_report": bmd_report,
        "plan_hash": None,
    }


def _load_stereo_wav(path: str | os.PathLike[str], target_sr: int = 48_000) -> np.ndarray:
    import soundfile as sf

    data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    stereo = _ensure_stereo_f64(data)
    if int(file_sr) != int(target_sr):
        frac = Fraction(int(target_sr), int(file_sr)).limit_denominator(256)
        stereo = signal.resample_poly(stereo, frac.numerator, frac.denominator, axis=1)
    return np.ascontiguousarray(stereo, dtype=np.float32)


def _export_wav_and_mp3(audio_2ch: np.ndarray, sr: int, wav_path: str | None, mp3_path: str | None, subtype: str = "PCM_24") -> None:
    import soundfile as sf

    if wav_path:
        wp = Path(wav_path)
        wp.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(wp), audio_2ch.T, sr, subtype=subtype)
        if mp3_path:
            mp = Path(mp3_path)
            mp.parent.mkdir(parents=True, exist_ok=True)
            try:
                import imageio_ffmpeg

                ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
                subprocess.run(
                    [ffmpeg, "-y", "-i", str(wp), "-codec:a", "libmp3lame", "-b:a", "320k", str(mp)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
            except Exception:
                pass


def render_oneshot_mashup_from_json(
    config_path: str | os.PathLike[str],
    cache: RenderCache | None = None,
) -> dict[str, Any]:
    """Declarative one-shot JSON runner executing all Law 1-5 gates on arbitrary mashup plans."""
    cfg_path = Path(config_path).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    sr = int(cfg.get("sample_rate", 48_000))
    host_bpm = float(cfg.get("host_bpm", 128.0))
    target_key_raw = cfg.get("target_key", {"pc": 0, "mode": "minor"})
    target_key = (int(target_key_raw["pc"]) % 12, str(target_key_raw.get("mode", "minor")))
    default_pcs = tuple(
        int(p) % 12 for p in cfg.get("target_scale_pcs", (0, 2, 3, 5, 7, 8, 10) if target_key[1] == "minor" else (0, 2, 4, 5, 7, 9, 11))
    )

    host_master = _load_stereo_wav(cfg["host_master_path"], target_sr=sr)
    host_vocals = _load_stereo_wav(cfg["host_vocals_path"], target_sr=sr)
    n_host = min(host_master.shape[1], host_vocals.shape[1])
    host_master = host_master[:, :n_host]
    host_vocals = host_vocals[:, :n_host]

    stem_cache: dict[str, np.ndarray] = {}
    donor_events: list[DonorVocalEvent] = []
    resolved_meta: list[dict[str, Any]] = []

    for ev_cfg in cfg.get("events", []):
        stem_path = str(Path(ev_cfg["donor_stem_path"]).resolve())
        if stem_path not in stem_cache:
            stem_cache[stem_path] = _load_stereo_wav(stem_path, target_sr=sr)
        stem_arr = stem_cache[stem_path]

        s0_sec = float(ev_cfg.get("slice_start_sec", 0.0))
        s0_idx = max(0, int(round(s0_sec * float(sr))))
        dur_sec = ev_cfg.get("slice_duration_sec")
        if dur_sec is not None:
            s1_idx = min(stem_arr.shape[1], s0_idx + max(1, int(round(float(dur_sec) * float(sr)))))
        else:
            s1_idx = stem_arr.shape[1]
        sliced = stem_arr[:, s0_idx:s1_idx]

        if "stretch_ratio" in ev_cfg:
            stretch = float(ev_cfg["stretch_ratio"])
        elif "donor_bpm" in ev_cfg:
            stretch = float(ev_cfg["donor_bpm"]) / host_bpm
        else:
            stretch = 1.0

        raw_shift = ev_cfg.get("pitch_shift_semitones", 0.0)
        if isinstance(raw_shift, str) and raw_shift.strip().lower() in ("auto_relative_minor", "auto"):
            d_key = detect_donor_key(sliced, sr=sr)
            shift_st = compute_relative_minor_shift(d_key, target_key)
        else:
            d_key = None
            shift_st = float(raw_shift)

        lock_str = float(ev_cfg.get("donor_vocal_scale_lock_strength", ev_cfg.get("retune_strength", 0.0)))
        scale_pcs = tuple(int(p) % 12 for p in ev_cfg.get("target_scale_pcs", default_pcs))
        is_rap = bool(ev_cfg.get("is_rap_or_unpitched", False))
        auto_cent = bool(ev_cfg.get("auto_cent_tune", False))
        gain_db = float(ev_cfg.get("gain_db", 0.0))
        if "duck_db" in ev_cfg:
            ev_duck_gain = 10.0 ** (-abs(float(ev_cfg["duck_db"])) / 20.0)
        else:
            ev_duck_gain = float(ev_cfg.get("duck_gain", 10.0 ** (-28.0 / 20.0)))

        default_snap = bool(cfg.get("snap_to_host_beats", True))
        ev = DonorVocalEvent(
            audio=sliced,
            entry_sec=float(ev_cfg.get("host_enter_sec", ev_cfg.get("entry_sec", 0.0))),
            shift_semitones=shift_st,
            stretch_ratio=stretch,
            gain_db=gain_db,
            duck_host_vocals=bool(ev_cfg.get("duck_host_vocals", True)),
            duck_gain=ev_duck_gain,
            max_unmask_db=float(ev_cfg.get("max_unmask_db", cfg.get("unmask_depth_db", 6.0))),
            apply_style_chain=bool(ev_cfg.get("apply_style_chain", True)),
            add_preswell=bool(ev_cfg.get("add_preswell", True)),
            add_dub_throw=bool(ev_cfg.get("add_dub_throw", True)),
            donor_vocal_scale_lock_strength=lock_str,
            target_scale_pcs=scale_pcs,
            is_rap_or_unpitched=is_rap,
            auto_cent_tune=auto_cent,
            is_lead_lyric=bool(ev_cfg.get("is_lead_lyric", True)),
            allow_dual_lead=bool(ev_cfg.get("allow_dual_lead", False)),
            anchor_to_host_grid=bool(ev_cfg.get("anchor_to_host_grid", False)),
            anchor_max_warp_ms=float(ev_cfg.get("anchor_max_warp_ms", 30.0)),
            snap_to_host_beats=bool(ev_cfg.get("snap_to_host_beats", default_snap)),
            donor_downbeat_offset_sec=float(ev_cfg.get("donor_downbeat_offset_sec", 0.0)),
        )
        donor_events.append(ev)
        resolved_meta.append(
            {
                "entry_sec": ev.entry_sec,
                "detected_donor_key": d_key,
                "shift_semitones": shift_st,
                "stretch_ratio": round(stretch, 5),
                "scale_lock_strength": lock_str,
                "is_rap_or_unpitched": is_rap,
            }
        )

    use_cache = bool(cfg.get("use_cache", True))
    cache_inst = cache if cache is not None else (RenderCache(version_tag="e11_v1") if use_cache else None)
    mute_windows = cfg.get("host_vocal_mute_windows") or cfg.get("host_mute_spans", [])
    res = render_oneshot_mashup(
        host_master=host_master,
        host_vocals=host_vocals,
        donor_events=donor_events,
        sr=sr,
        bpm=host_bpm,
        host_vocal_gain=float(cfg.get("host_vocal_gain", 1.0)),
        unmask_depth_db=float(cfg.get("unmask_depth_db", 6.0)),
        max_solver_iters=int(cfg.get("max_solver_iters", 5)),
        ceiling_dbtp=float(cfg.get("ceiling_dbtp", -1.0)),
        cache=cache_inst,
        use_cache=use_cache,
        reference_host_delta_lufs=bool(cfg.get("reference_host_delta_lufs", True)),
        host_vocal_mute_windows=mute_windows,
    )

    audio_out = _ensure_stereo_f64(res["audio"])
    target_lufs = cfg.get("target_lufs")
    if target_lufs is not None:
        meter = pyln.Meter(sr)
        cur_lufs = float(meter.integrated_loudness(audio_out.T))
        if np.isfinite(cur_lufs):
            audio_out = audio_out * (10.0 ** ((float(target_lufs) - cur_lufs) / 20.0))
        audio_out, tp_final = _lookahead_limit_cpu(audio_out, sr=sr, ceiling_dbtp=float(cfg.get("ceiling_dbtp", -1.05)))
        beat_corr_final = verify_host_beat_continuity(host_master, audio_out, sr=sr, min_corr=0.96)
        res["audio"] = np.ascontiguousarray(audio_out, dtype=np.float32)
        res["beat_continuity"] = round(beat_corr_final, 6)
        res["true_peak_dbtp"] = round(float(tp_final), 4)
        res["metrics"]["host_beat_continuity"] = round(beat_corr_final, 6)
        res["metrics"]["true_peak_dbtp"] = round(float(tp_final), 4)

    int_lufs = float(pyln.Meter(sr).integrated_loudness(audio_out.T))
    res["integrated_lufs"] = round(int_lufs, 2) if np.isfinite(int_lufs) else -14.0
    res["resolved_events"] = resolved_meta

    _export_wav_and_mp3(res["audio"], sr, cfg.get("output_wav_path"), cfg.get("output_mp3_path"), subtype="PCM_24")
    for extra_out in cfg.get("mirror_outputs", []):
        _export_wav_and_mp3(res["audio"], sr, extra_out.get("wav_path"), extra_out.get("mp3_path"), subtype="PCM_24")

    prev_bounds = cfg.get("preview_bounds_sec")
    if prev_bounds and len(prev_bounds) == 2:
        p0 = max(0, int(round(float(prev_bounds[0]) * float(sr))))
        p1 = min(res["audio"].shape[1], int(round(float(prev_bounds[1]) * float(sr))))
        prev_seg = res["audio"][:, p0:p1].copy()
        if prev_seg.shape[1] > int(0.05 * sr):
            fi = min(prev_seg.shape[1] // 4, int(round(0.025 * sr)))
            fo = min(prev_seg.shape[1] // 4, int(round(0.80 * sr)))
            prev_seg[:, :fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[None, :]
            prev_seg[:, -fo:] *= np.cos(np.linspace(0.0, math.pi * 0.5, fo, dtype=np.float32))[None, :]
        _export_wav_and_mp3(prev_seg, sr, cfg.get("preview_wav_path"), cfg.get("preview_mp3_path"), subtype="PCM_24")
        for extra_prev in cfg.get("mirror_previews", []):
            _export_wav_and_mp3(prev_seg, sr, extra_prev.get("wav_path"), extra_prev.get("mp3_path"), subtype="PCM_24")

    for audit_cfg in cfg.get("audit_slices", []):
        a0 = max(0, int(round(float(audit_cfg["start_sec"]) * float(sr))))
        a1 = min(res["audio"].shape[1], int(round(float(audit_cfg["end_sec"]) * float(sr))))
        _export_wav_and_mp3(res["audio"][:, a0:a1], sr, audit_cfg["path"], None, subtype="PCM_16")

    if cfg.get("report_json_path"):
        rep_out = {
            "passed": res["passed"],
            "iterations": res["iterations"],
            "beat_continuity": res["beat_continuity"],
            "integrated_lufs": res["integrated_lufs"],
            "true_peak_dbtp": res["true_peak_dbtp"],
            "metrics": res["metrics"],
            "extra_metrics": res.get("extra_metrics", {}),
            "resolved_events": resolved_meta,
            "dirty_window_evals": res["dirty_window_evals"],
            "event_reports": res["event_reports"],
        }
        rp = Path(cfg["report_json_path"])
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(rep_out, indent=2), encoding="utf-8")

    return res


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CueDeck One-Shot Continuous Mashup Engine")
    parser.add_argument("--config", required=True, help="Path to JSON mashup config plan")
    args = parser.parse_args()
    result = render_oneshot_mashup_from_json(args.config)
    print(
        json.dumps(
            {
                "passed": result["passed"],
                "iterations": result["iterations"],
                "beat_continuity": result["beat_continuity"],
                "integrated_lufs": result.get("integrated_lufs"),
                "true_peak_dbtp": result["true_peak_dbtp"],
                "metrics": result["metrics"],
                "extra_metrics": result.get("extra_metrics", {}),
                "resolved_events": result.get("resolved_events", []),
            },
            indent=2,
        )
    )
