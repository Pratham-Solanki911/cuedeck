# SPDX-License-Identifier: MIT OR Apache-2.0
"""E6 Bad-Mix Detector implementing the E8 v0.2 15-metric quality gate.

Evaluates a rendered DJ transition mix against its concurrent outgoing (Track A)
and incoming (Track B) references plus optional raw donor reference, returning
the exact `BadMixReport` JSON schema locked in `E8 v0.2`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pyloudnorm as pyln
from scipy import ndimage, signal
from scipy.fft import dct

REQUIRED_WEIGHTS: dict[str, float] = {
    "sethares_roughness_excess_90p": 0.09,
    "hpcp_correlation": 0.09,
    "tonnetz_distance": 0.07,
    "flam_count": 0.11,
    "mfcc_mahalanobis": 0.07,
    "spectral_tilt_delta_db_oct": 0.06,
    "momentary_lufs_jump": 0.08,
    "short_term_lufs_jump": 0.07,
    "true_peak_dbtp": 0.06,
    "psr_drop_db": 0.05,
    "iacc_delta": 0.05,
    "mono_sum_cancel_db_max": 0.06,
    "groove_crosscorr": 0.05,
    "swing_ratio_delta": 0.04,
    "harsh_to_warm_db_delta": 0.05,
}
OPTIONAL_JUDGE_WEIGHTS: dict[str, float] = {
    "cocola_score": 0.05,
    "mert_cosine": 0.04,
    "audiobox_content_enjoyment_delta": 0.04,
}


def _to_stereo_f64(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input audio contains NaN or Inf samples.")
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0)
    if arr.ndim == 2:
        if arr.shape[0] <= 2 and arr.shape[1] > 2:
            if arr.shape[0] == 1:
                return np.vstack([arr, arr])
            return np.ascontiguousarray(arr[:2, :])
        if arr.shape[1] <= 2 and arr.shape[0] > 2:
            if arr.shape[1] == 1:
                return np.stack([arr[:, 0], arr[:, 0]], axis=0)
            return np.ascontiguousarray(arr[:, :2].T)
        if arr.shape[0] == 2:
            return np.ascontiguousarray(arr)
        return np.ascontiguousarray(arr[:2, :])
    raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")


def _mono(stereo: np.ndarray) -> np.ndarray:
    return 0.5 * (stereo[0] + stereo[1])


def _stft_mag(mono: np.ndarray, sr: int, n_fft: int = 2048, hop: int = 512) -> tuple[np.ndarray, np.ndarray]:
    n_fft_eff = min(n_fft, max(256, len(mono)))
    if n_fft_eff % 2 != 0:
        n_fft_eff -= 1
    hop_eff = min(hop, max(64, n_fft_eff // 4))
    freqs, _, zxx = signal.stft(
        mono, fs=sr, nperseg=n_fft_eff, noverlap=n_fft_eff - hop_eff, window="hann", boundary=None, padded=False
    )
    if zxx.shape[1] == 0:
        spec = np.abs(np.fft.rfft(mono, n=n_fft_eff))[:, None]
        freqs = np.fft.rfftfreq(n_fft_eff, d=1.0 / sr)
        return freqs, spec
    return freqs, np.abs(zxx)


def _frame_sethares_roughness(freqs: np.ndarray, mag: np.ndarray, top_k: int = 12) -> np.ndarray:
    """Vassilakis (2008) / Sethares (1993) sensory roughness per STFT frame."""
    n_frames = mag.shape[1]
    rough = np.zeros(n_frames, dtype=np.float64)
    valid_bins = (freqs >= 30.0) & (freqs <= 14000.0)
    f_sub = freqs[valid_bins]
    m_sub = mag[valid_bins, :]
    if f_sub.size < 3:
        return rough

    for t in range(n_frames):
        col = m_sub[:, t]
        col_max = float(np.max(col))
        if col_max <= 1e-9:
            continue
        peaks, _ = signal.find_peaks(col, height=col_max * 0.015, distance=2)
        if peaks.size < 2:
            continue
        if peaks.size > top_k:
            peaks = peaks[np.argsort(col[peaks])[-top_k:]]
        pf = f_sub[peaks]
        pa = col[peaks] / (col_max + 1e-12)
        f_min = np.minimum(pf[:, None], pf[None, :])
        df = np.abs(pf[:, None] - pf[None, :])
        s = 0.24 / (0.0207 * f_min + 18.96)
        x = s * df
        g = np.exp(-3.5 * x) - np.exp(-5.75 * x)
        a_sum = pa[:, None] + pa[None, :] + 1e-12
        a_min = np.minimum(pa[:, None], pa[None, :])
        # Vassilakis (2007/2008) X-form roughness weighting with 3.11 amplitude-modulation exponent
        w = ((pa[:, None] * pa[None, :]) ** 0.1) * 0.5 * ((2.0 * a_min / a_sum) ** 3.11)
        upper = np.triu_indices(peaks.size, k=1)
        rough[t] = float(np.sum(w[upper] * np.maximum(0.0, g[upper])))
    return rough


def _compute_sethares_excess(mix_m: np.ndarray, a_m: np.ndarray, b_m: np.ndarray, sr: int) -> float:
    n_fft = max(512, int(round(0.046 * sr)))
    if n_fft % 2 != 0:
        n_fft += 1
    hop = max(128, n_fft // 4)
    n_min = min(mix_m.size, a_m.size, b_m.size)
    f_m, mag_mix = _stft_mag(mix_m[:n_min], sr, n_fft=n_fft, hop=hop)
    _, mag_a = _stft_mag(a_m[:n_min], sr, n_fft=n_fft, hop=hop)
    _, mag_b = _stft_mag(b_m[:n_min], sr, n_fft=n_fft, hop=hop)

    r_mix = _frame_sethares_roughness(f_m, mag_mix)
    r_a = _frame_sethares_roughness(f_m, mag_a)
    r_b = _frame_sethares_roughness(f_m, mag_b)

    ref_pool = np.concatenate([r_a[r_a > 0], r_b[r_b > 0]])
    baseline = float(np.median(ref_pool)) if ref_pool.size > 0 else 0.0
    denom = max(baseline, 0.08)
    excess = np.maximum(0.0, r_mix - np.maximum(r_a, r_b)) / denom
    return round(float(np.percentile(excess, 90)), 4)


def _compute_hpcp36(mono: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """36-bin Harmonic Pitch Class Profile + spectral flatness tonal indicator."""
    freqs, mag = _stft_mag(mono, sr, n_fft=4096, hop=1024)
    mask = (freqs >= 65.0) & (freqs <= 2600.0)
    f_band = freqs[mask]
    m_band = mag[mask, :]
    if f_band.size == 0 or m_band.size == 0:
        return np.zeros(36, dtype=np.float64), 1.0

    # Spectral flatness over pitched band to distinguish pitched material from pure noise/drums
    power = np.mean(m_band**2, axis=1) + 1e-18
    flatness = float(np.exp(np.mean(np.log(power))) / (np.mean(power) + 1e-18))

    # Peak-picked framewise HPCP with cosine^2 weighting around 36 bins (1/3 semitone)
    bin_pos = 36.0 * np.mod(np.log2(f_band / 440.0) + 10.0, 1.0)
    hpcp = np.zeros(36, dtype=np.float64)
    mag_mean = np.sqrt(power)
    peaks, _ = signal.find_peaks(mag_mean, height=float(np.max(mag_mean)) * 0.02, distance=1)
    if peaks.size == 0:
        peaks = np.arange(f_band.size)
    for idx in peaks:
        p = bin_pos[idx]
        w_e = float(mag_mean[idx] ** 2)
        for b in range(36):
            d = abs(((p - b + 18.0) % 36.0) - 18.0)
            if d < 1.5:
                hpcp[b] += w_e * (math.cos((math.pi * d) / 3.0) ** 2)

    norm = float(np.linalg.norm(hpcp))
    if norm > 1e-12:
        hpcp /= norm
    return hpcp, flatness


def _tonnetz_from_hpcp36(hpcp36: np.ndarray) -> np.ndarray:
    c12 = hpcp36.reshape(12, 3).sum(axis=1)
    # Shift so bin 0=C (from A=0 -> A=9 in C-major order; relative rotation invariant in L2!)
    s = float(np.sum(c12))
    if s <= 1e-12:
        return np.zeros(6, dtype=np.float64)
    c12 = c12 / s
    k = np.arange(12, dtype=np.float64)
    phi5 = (7.0 * math.pi / 6.0) * k
    phi_m3 = (3.0 * math.pi / 2.0) * k
    phi_M3 = (2.0 * math.pi / 3.0) * k
    return np.array(
        [
            float(np.sum(c12 * np.sin(phi5))),
            float(np.sum(c12 * np.cos(phi5))),
            float(np.sum(c12 * np.sin(phi_m3))),
            float(np.sum(c12 * np.cos(phi_m3))),
            0.5 * float(np.sum(c12 * np.sin(phi_M3))),
            0.5 * float(np.sum(c12 * np.cos(phi_M3))),
        ],
        dtype=np.float64,
    )


def _superflux_onsets(mono: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Böck & Widmer (DAFx 2013) SuperFlux onset detection function & peak timestamps (sec)."""
    hop = max(128, int(round(0.005 * sr)))  # ~5ms resolution for 5-40ms flam sensitivity
    n_fft = 2048
    freqs, mag = _stft_mag(mono, sr, n_fft=n_fft, hop=hop)
    if mag.shape[1] < 6:
        return np.array([], dtype=np.float64), np.zeros(mag.shape[1], dtype=np.float64)

    # Logarithmic frequency-filtered bins (30 Hz .. 16 kHz, ~100 bands)
    n_bands = 96
    edges = np.geomspace(30.0, min(16000.0, 0.48 * sr), n_bands + 1)
    fb = np.zeros((n_bands, freqs.size), dtype=np.float64)
    for m in range(n_bands):
        lo, hi = edges[m], edges[m + 1]
        sel = (freqs >= lo) & (freqs <= hi)
        if not np.any(sel):
            nearest = int(np.argmin(np.abs(freqs - 0.5 * (lo + hi))))
            fb[m, nearest] = 1.0
        else:
            fb[m, sel] = 1.0 / float(np.sum(sel))

    spec_log = np.log10(1.0 + 10.0 * (fb @ mag))
    max_filt = ndimage.maximum_filter1d(spec_log, size=3, axis=0)
    lag = 2
    diff = np.zeros_like(spec_log)
    diff[:, lag:] = np.maximum(0.0, spec_log[:, lag:] - max_filt[:, :-lag])
    sf = np.sum(diff, axis=0)
    if float(np.max(sf)) <= 1e-9:
        return np.array([], dtype=np.float64), sf

    # Local adaptive peak picking (minimum distance 1 frame ~5.3 ms at 48 kHz so 6-10 ms flams are caught)
    win = max(5, int(round(0.100 * sr / hop)) | 1)
    loc_med = ndimage.median_filter(sf, size=win)
    thresh = np.maximum(loc_med + 0.14 * float(np.max(sf)), 0.12 * float(np.max(sf)))
    peaks, _ = signal.find_peaks(sf, height=thresh, distance=1)
    times = peaks.astype(np.float64) * (hop / float(sr))
    return times, sf


def _count_close_pairs(times: np.ndarray, lo_sec: float = 0.005, hi_sec: float = 0.040) -> int:
    if times.size < 2:
        return 0
    cnt = 0
    for i in range(times.size - 1):
        dt = times[i + 1] - times[i]
        if lo_sec <= dt <= hi_sec:
            cnt += 1
    return cnt


def _compute_flam_count(mix_m: np.ndarray, a_m: np.ndarray, b_m: np.ndarray, sr: int) -> int:
    t_mix, _ = _superflux_onsets(mix_m, sr)
    t_a, _ = _superflux_onsets(a_m, sr)
    t_b, _ = _superflux_onsets(b_m, sr)
    mix_pairs = _count_close_pairs(t_mix, 0.005, 0.040)
    ref_pairs = max(_count_close_pairs(t_a, 0.005, 0.045), _count_close_pairs(t_b, 0.005, 0.045))
    return max(0, int(mix_pairs - ref_pairs))


def _mel_filterbank(freqs: np.ndarray, sr: int, n_mels: int = 26) -> np.ndarray:
    hz_to_mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel_to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    m_pts = np.linspace(hz_to_mel(40.0), hz_to_mel(min(16000.0, 0.48 * sr)), n_mels + 2)
    h_pts = mel_to_hz(m_pts)
    fb = np.zeros((n_mels, freqs.size), dtype=np.float64)
    for m in range(1, n_mels + 1):
        l, c, r = h_pts[m - 1], h_pts[m], h_pts[m + 1]
        up = (freqs - l) / max(c - l, 1e-6)
        dn = (r - freqs) / max(r - c, 1e-6)
        fb[m - 1] = np.maximum(0.0, np.minimum(up, dn))
    return fb


def _mfcc_frames(mono: np.ndarray, sr: int, n_mfcc: int = 13) -> np.ndarray:
    freqs, mag = _stft_mag(mono, sr, n_fft=2048, hop=512)
    fb = _mel_filterbank(freqs, sr, n_mels=26)
    mel_p = np.maximum(fb @ (mag**2), 1e-12)
    log_mel = np.log(mel_p)
    ceps = dct(log_mel, type=2, axis=0, norm="ortho")[:n_mfcc, :]
    return ceps


def _compute_mfcc_mahalanobis(mix_m: np.ndarray, a_m: np.ndarray, b_m: np.ndarray, sr: int) -> float:
    c_mix = _mfcc_frames(mix_m, sr)
    if c_mix.shape[1] < 4:
        return 0.0
    mid = c_mix.shape[1] // 2
    c1, c2 = c_mix[:, :mid], c_mix[:, mid:]
    mu1, mu2 = np.mean(c1, axis=1), np.mean(c2, axis=1)
    c_ref = np.concatenate([_mfcc_frames(a_m, sr), _mfcc_frames(b_m, sr)], axis=1)
    var = np.maximum(np.var(c_ref, axis=1), 1.0)
    dist = math.sqrt(float(np.mean(((mu1 - mu2) ** 2) / var)))
    return round(dist, 4)


def _spectral_tilt_slope(mono: np.ndarray, sr: int) -> float:
    freqs, mag = _stft_mag(mono, sr, n_fft=4096, hop=1024)
    mask = (freqs >= 100.0) & (freqs <= min(12000.0, 0.45 * sr))
    f_b = freqs[mask]
    p_b = np.mean(mag[mask, :] ** 2, axis=1)
    active = p_b > float(np.max(p_b)) * 1e-5
    if np.sum(active) < 8:
        return 0.0
    x = np.log2(f_b[active])
    y = 10.0 * np.log10(p_b[active] + 1e-15)
    slope, _ = np.polyfit(x, y, 1)
    return float(slope)


def _compute_spectral_tilt_delta(mix_m: np.ndarray, a_m: np.ndarray, b_m: np.ndarray, sr: int) -> float:
    mid = mix_m.size // 2
    if mid < 1024:
        return 0.0
    s1 = _spectral_tilt_slope(mix_m[:mid], sr)
    s2 = _spectral_tilt_slope(mix_m[mid:], sr)
    sa = _spectral_tilt_slope(a_m, sr)
    sb = _spectral_tilt_slope(b_m, sr)
    return round(max(abs(s2 - s1), abs(0.5 * (s1 + s2) - 0.5 * (sa + sb))), 4)


def _lufs_curve(stereo: np.ndarray, sr: int, win_sec: float, step_sec: float) -> np.ndarray:
    """Sliding-window ITU-R BS.1770-4 gated loudness curve (400 ms Momentary / 3.0 s Short-term)."""
    meter = pyln.Meter(sr, block_size=min(win_sec, stereo.shape[1] / float(sr)))
    win_n = max(1, int(round(win_sec * sr)))
    step_n = max(1, int(round(step_sec * sr)))
    if stereo.shape[1] <= win_n:
        val = float(meter.integrated_loudness(stereo.T))
        return np.array([val], dtype=np.float64) if np.isfinite(val) else np.array([], dtype=np.float64)
    vals: list[float] = []
    for pos in range(0, stereo.shape[1] - win_n + 1, step_n):
        blk = stereo[:, pos : pos + win_n].T
        if float(np.sqrt(np.mean(blk * blk))) < 1e-5:
            continue
        val = float(meter.integrated_loudness(blk))
        if np.isfinite(val) and val > -60.0:
            vals.append(val)
    return np.asarray(vals, dtype=np.float64)


def _compute_loudness_metrics(
    mix_s: np.ndarray, a_s: np.ndarray, b_s: np.ndarray, sr: int, true_peak: float
) -> tuple[float, float, float]:
    mom = _lufs_curve(mix_s, sr, win_sec=0.40, step_sec=0.10)
    if mom.size >= 5:
        mom_jump = float(np.max(np.abs(mom[4:] - mom[:-4])))
    elif mom.size >= 2:
        mom_jump = float(np.max(np.abs(np.diff(mom))))
    else:
        mom_jump = 0.0

    # Short-term BS.1770-4 (3.0s, gracefully adapted to half-clip when clip < 6.0s)
    dur = mix_s.shape[1] / float(sr)
    st_win = 3.0 if dur >= 6.0 else max(0.8, 0.45 * dur)
    st_mix = _lufs_curve(mix_s, sr, win_sec=st_win, step_sec=max(0.25, st_win * 0.25))
    if st_mix.size >= 2:
        # Compare early active short-term loudness vs late active short-term loudness + max step
        mid_idx = max(1, st_mix.size // 2)
        st_jump = max(
            abs(float(np.mean(st_mix[mid_idx:])) - float(np.mean(st_mix[:mid_idx]))),
            float(np.max(np.abs(np.diff(st_mix)))),
        )
    else:
        st_jump = 0.0

    meter_full = pyln.Meter(sr, block_size=min(0.40, max(0.10, mix_s.shape[1] / float(sr))))
    lufs_a = float(meter_full.integrated_loudness(a_s.T))
    lufs_b = float(meter_full.integrated_loudness(b_s.T))
    lufs_mix = float(meter_full.integrated_loudness(mix_s.T))
    tp_a = _true_peak_dbtp(a_s)
    tp_b = _true_peak_dbtp(b_s)
    psr_a = tp_a - lufs_a if np.isfinite(lufs_a) else 10.0
    psr_b = tp_b - lufs_b if np.isfinite(lufs_b) else 10.0
    st_max = float(np.max(st_mix)) if st_mix.size > 0 else lufs_mix
    psr_mix = true_peak - st_max if np.isfinite(st_max) else min(psr_a, psr_b)
    psr_drop = max(0.0, min(psr_a, psr_b) - psr_mix)
    return round(mom_jump, 4), round(st_jump, 4), round(psr_drop, 4)


def _true_peak_dbtp(stereo: np.ndarray) -> float:
    os4 = signal.resample_poly(stereo, 4, 1, axis=1)
    pk = float(np.max(np.abs(os4)))
    return round(20.0 * math.log10(max(pk, 1e-12)), 4)


def _erb_iacc(stereo: np.ndarray, sr: int) -> float:
    """24-band ERB-spaced inter-channel cross-correlation max_{|tau|<=1ms}."""
    n = stereo.shape[1]
    if n < 256:
        return 1.0
    spec_l = np.fft.rfft(stereo[0])
    spec_r = np.fft.rfft(stereo[1])
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    edges = np.geomspace(80.0, min(16000.0, 0.48 * sr), 25)
    max_lag = max(1, int(round(0.001 * sr)))
    vals: list[float] = []
    weights: list[float] = []
    for b in range(24):
        mask = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if not np.any(mask):
            continue
        el = float(np.sum(np.abs(spec_l[mask]) ** 2))
        er = float(np.sum(np.abs(spec_r[mask]) ** 2))
        denom = math.sqrt(el * er)
        if denom <= 1e-12:
            continue
        cross = np.zeros_like(spec_l)
        cross[mask] = spec_l[mask] * np.conj(spec_r[mask])
        xc = np.fft.irfft(cross, n=n)
        window = np.concatenate([xc[: max_lag + 1], xc[-max_lag:]])
        # Parseval scaling factor between DFT sum and irfft
        iacc_b = float(np.max(np.abs(window))) * (n * 0.5) / denom
        vals.append(min(1.0, iacc_b))
        weights.append(denom)
    if not vals:
        return 1.0
    w_arr = np.asarray(weights, dtype=np.float64)
    return float(np.sum(np.asarray(vals) * w_arr) / (np.sum(w_arr) + 1e-12))


def _mono_sum_cancel_db_max(stereo: np.ndarray, sr: int) -> float:
    """Worst active band mono-sum energy drop 10*log10(E_mono_norm / E_stereo)."""
    n = stereo.shape[1]
    if n < 256:
        return 0.0
    spec_l = np.fft.rfft(stereo[0])
    spec_r = np.fft.rfft(stereo[1])
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    spec_m = (spec_l + spec_r) / math.sqrt(2.0)
    tot_e = float(np.sum(0.5 * (np.abs(spec_l) ** 2 + np.abs(spec_r) ** 2))) + 1e-12
    edges = np.geomspace(60.0, min(12000.0, 0.48 * sr), 13)
    worst = 3.0
    found = False
    for b in range(12):
        mask = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if not np.any(mask):
            continue
        e_st = float(np.sum(0.5 * (np.abs(spec_l[mask]) ** 2 + np.abs(spec_r[mask]) ** 2)))
        if e_st < tot_e * 1e-4:
            continue
        e_mn = float(np.sum(np.abs(spec_m[mask]) ** 2))
        db = 10.0 * math.log10((e_mn + 1e-18) / (e_st + 1e-18))
        worst = min(worst, db)
        found = True
    return round(min(0.0, worst) if found else 0.0, 4)


def _compute_groove_and_swing(a_m: np.ndarray, b_m: np.ndarray, sr: int) -> tuple[float, float, bool]:
    ta, sfa = _superflux_onsets(a_m, sr)
    tb, sfb = _superflux_onsets(b_m, sr)
    dual_drums = ta.size >= 4 and tb.size >= 4
    if not dual_drums:
        return 1.0, 0.0, False

    min_len = min(sfa.size, sfb.size)
    if min_len < 16:
        return 1.0, 0.0, False
    hop = max(128, int(round(0.005 * sr)))
    max_lag = max(1, int(round(0.012 * sr / hop)))
    best_corr = -1.0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            x, y = sfa[lag:min_len], sfb[: min_len - lag]
        else:
            x, y = sfa[: min_len + lag], sfb[-lag:min_len]
        c = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
        best_corr = max(best_corr, c)

    def _swing_ratio(times: np.ndarray) -> float:
        ioi = np.diff(times)
        ioi = ioi[(ioi >= 0.08) & (ioi <= 1.2)]
        if ioi.size < 4:
            return 1.0
        even_ioi = ioi[0::2]
        odd_ioi = ioi[1::2]
        return float(np.median(odd_ioi) / (np.median(even_ioi) + 1e-9))

    swing_delta = abs(_swing_ratio(ta) - _swing_ratio(tb))
    return round(max(0.0, best_corr), 4), round(swing_delta, 4), True


def _harsh_to_warm_db(mono: np.ndarray, sr: int) -> float:
    freqs, mag = _stft_mag(mono, sr, n_fft=4096, hop=1024)
    p = np.mean(mag**2, axis=1)
    warm = float(np.sum(p[(freqs >= 150.0) & (freqs <= 600.0)]))
    harsh = float(np.sum(p[(freqs >= 1500.0) & (freqs <= 3800.0)]))
    return 10.0 * math.log10(harsh + 1e-12) - 10.0 * math.log10(warm + 1e-12)


def _lpc_formant_drift_hz(a_m: np.ndarray, b_m: np.ndarray, sr: int) -> float:
    """Lightweight autocorrelation LPC proxy for formant spectral centroid drift."""
    def _centroid_hz(m: np.ndarray) -> float:
        freqs, mag = _stft_mag(m, sr, n_fft=2048, hop=1024)
        mask = (freqs >= 250.0) & (freqs <= 4000.0)
        p = np.mean(mag[mask, :] ** 2, axis=1)
        return float(np.sum(freqs[mask] * p) / (np.sum(p) + 1e-12))

    return round(abs(_centroid_hz(b_m) - _centroid_hz(a_m)), 2)


def evaluate_transition_mix(
    mix_audio: np.ndarray,
    track_a_audio: np.ndarray,
    track_b_audio: np.ndarray,
    sr: int,
    raw_donor_ref: np.ndarray | None = None,
    enable_neural_judges: bool = False,
    sequential_handoff: bool = False,
    extra_metrics_overrides: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate a DJ transition clip and emit an `E8 v0.2` `BadMixReport` dictionary."""
    mix_s = _to_stereo_f64(mix_audio)
    a_s = _to_stereo_f64(track_a_audio)
    b_s = _to_stereo_f64(track_b_audio)
    mix_m, a_m, b_m = _mono(mix_s), _mono(a_s), _mono(b_s)

    sethares_excess = _compute_sethares_excess(mix_m, a_m, b_m, sr)

    hpcp_a, flat_a = _compute_hpcp36(a_m, sr)
    hpcp_b, flat_b = _compute_hpcp36(b_m, sr)
    pitched_both = (flat_a < 0.45) and (flat_b < 0.45) and (float(np.linalg.norm(hpcp_a)) > 0.1) and (
        float(np.linalg.norm(hpcp_b)) > 0.1
    )
    if pitched_both:
        hpcp_corr = round(float(np.clip(np.dot(hpcp_a, hpcp_b), -1.0, 1.0)), 4)
        tonnetz_dist = round(float(np.linalg.norm(_tonnetz_from_hpcp36(hpcp_a) - _tonnetz_from_hpcp36(hpcp_b))), 4)
    else:
        hpcp_corr = 1.0
        tonnetz_dist = 0.0

    flam_count = _compute_flam_count(mix_m, a_m, b_m, sr)
    mfcc_mahal = _compute_mfcc_mahalanobis(mix_m, a_m, b_m, sr)
    tilt_delta = _compute_spectral_tilt_delta(mix_m, a_m, b_m, sr)
    true_peak = _true_peak_dbtp(mix_s)
    mom_jump, st_jump, psr_drop = _compute_loudness_metrics(mix_s, a_s, b_s, sr, true_peak)

    iacc_mix = _erb_iacc(mix_s, sr)
    iacc_ref = 0.5 * (_erb_iacc(a_s, sr) + _erb_iacc(b_s, sr))
    iacc_delta = round(abs(iacc_mix - iacc_ref), 4)

    mono_cancel = _mono_sum_cancel_db_max(mix_s, sr)
    groove_corr, swing_delta, dual_drums = _compute_groove_and_swing(a_m, b_m, sr)

    ref_m = _mono(_to_stereo_f64(raw_donor_ref)) if raw_donor_ref is not None else np.concatenate([a_m, b_m])
    h2w_delta = round(_harsh_to_warm_db(mix_m, sr) - _harsh_to_warm_db(ref_m, sr), 4)

    # Optional neural judges remain None unless explicitly enabled with local weights
    cocola_score: float | None = None
    mert_cosine: float | None = None
    audiobox_delta: float | None = None
    if enable_neural_judges:
        # Hook reserved for optional local checkpoints; stays None when absent.
        cocola_score = None
        mert_cosine = None
        audiobox_delta = None

    metrics: dict[str, Any] = {
        "sethares_roughness_excess_90p": float(sethares_excess),
        "hpcp_correlation": float(hpcp_corr),
        "tonnetz_distance": float(tonnetz_dist),
        "flam_count": int(flam_count),
        "mfcc_mahalanobis": float(mfcc_mahal),
        "spectral_tilt_delta_db_oct": float(tilt_delta),
        "momentary_lufs_jump": float(mom_jump),
        "short_term_lufs_jump": float(st_jump),
        "true_peak_dbtp": float(true_peak),
        "psr_drop_db": float(psr_drop),
        "iacc_delta": float(iacc_delta),
        "mono_sum_cancel_db_max": float(mono_cancel),
        "groove_crosscorr": float(groove_corr),
        "swing_ratio_delta": float(swing_delta),
        "harsh_to_warm_db_delta": float(h2w_delta),
        "cocola_score": cocola_score,
        "mert_cosine": mert_cosine,
        "audiobox_content_enjoyment_delta": audiobox_delta,
    }

    # Physical trip gates & standardized penalty contributions (threshold -> z = 2.8)
    hard_trips: list[str] = []
    z_scores: dict[str, float] = {}

    def _check_upper(key: str, val: float, thresh: float, trip_name: str, enabled: bool = True) -> None:
        z = (max(0.0, val) / thresh) * 2.8 if enabled and thresh > 0 else 0.0
        z_scores[key] = z
        if enabled and (val > thresh):
            hard_trips.append(trip_name)

    def _check_lower(key: str, val: float, thresh: float, span: float, trip_name: str, enabled: bool = True) -> None:
        z = (max(0.0, 1.0 - val) / max(span, 1e-6)) * 2.8 if enabled else 0.0
        z_scores[key] = z
        if enabled and (val < thresh):
            hard_trips.append(trip_name)

    # When sequential_handoff=True (e.g. riser_freeze_colddrop / drum_reset_bar),
    # outgoing A and incoming B do not stack concurrently, so skip concurrent-only
    # harmonic/swing clash penalties while enforcing all rendered transition gates.
    concurrent_harmonic = pitched_both and not sequential_handoff
    concurrent_groove = dual_drums and not sequential_handoff

    _check_upper("sethares_roughness_excess_90p", sethares_excess, 1.8, "sethares_roughness")
    _check_lower("hpcp_correlation", hpcp_corr, 0.55, 0.45, "harmonic_clash", enabled=concurrent_harmonic)
    _check_upper("tonnetz_distance", tonnetz_dist, 1.2, "tonnetz_clash", enabled=concurrent_harmonic)

    z_scores["flam_count"] = (float(flam_count) / 2.0) * 2.8
    if flam_count >= 2:
        hard_trips.append("flam")

    _check_upper("mfcc_mahalanobis", mfcc_mahal, 3.0, "timbre_jump")
    _check_upper("spectral_tilt_delta_db_oct", tilt_delta, 2.0, "spectral_tilt_jump")
    _check_upper("momentary_lufs_jump", mom_jump, 3.0, "lufs_jump")
    _check_upper("short_term_lufs_jump", st_jump, 1.0, "short_term_lufs_jump")

    tp_excess = max(0.0, true_peak - (-0.95))
    z_scores["true_peak_dbtp"] = (tp_excess / 0.5) * 2.8 if tp_excess > 0 else 0.0
    if true_peak > -0.95:
        hard_trips.append("true_peak_clip")

    _check_upper("psr_drop_db", psr_drop, 4.0, "psr_crush")
    _check_upper("iacc_delta", iacc_delta, 0.40, "iacc_collapse")

    cancel_excess = max(0.0, -3.0 - mono_cancel)
    z_scores["mono_sum_cancel_db_max"] = 2.8 + cancel_excess if mono_cancel < -3.0 else max(0.0, (-mono_cancel) / 3.0) * 1.4
    if mono_cancel < -3.0:
        hard_trips.append("mono_phase_cancel")

    _check_lower("groove_crosscorr", groove_corr, 0.55, 0.45, "groove_clash", enabled=concurrent_groove)
    _check_upper("swing_ratio_delta", swing_delta, 0.08, "swing_clash", enabled=concurrent_groove)
    _check_upper("harsh_to_warm_db_delta", h2w_delta, 1.5, "nokia_bandpass_spike")

    # Renormalize weights across active metrics (missing optionals excluded from sum)
    active_weights = dict(REQUIRED_WEIGHTS)
    for k, w in OPTIONAL_JUDGE_WEIGHTS.items():
        if metrics[k] is not None:
            active_weights[k] = w
            z_scores[k] = 0.0
    w_sum = sum(active_weights.values())
    penalty = sum((w / w_sum) * z_scores[k] for k, w in active_weights.items())
    penalty_r = round(float(penalty), 4)

    extra_metrics: dict[str, float] = {
        "lpc_formant_drift_hz": _lpc_formant_drift_hz(a_m, b_m, sr),
        "dual_drum_overlap": 1.0 if (dual_drums and not sequential_handoff) else 0.0,
        "sequential_handoff": 1.0 if sequential_handoff else 0.0,
    }
    if extra_metrics_overrides:
        for ek, ev in extra_metrics_overrides.items():
            if ev is not None and np.isfinite(float(ev)):
                extra_metrics[str(ek)] = round(float(ev), 4)

    if "donor_beat_drift_ms" in extra_metrics and extra_metrics["donor_beat_drift_ms"] > 45.0:
        hard_trips.append("donor_beat_drift")
    if "donor_scale_hit_rate" in extra_metrics and extra_metrics["donor_scale_hit_rate"] < 0.72:
        hard_trips.append("donor_scale_off_key")
    if "host_donor_hpcp_corr" in extra_metrics and extra_metrics["host_donor_hpcp_corr"] < 0.50:
        hard_trips.append("host_donor_harmonic_clash")

    metrics["extra_metrics"] = dict(extra_metrics)

    passed = bool(penalty_r <= 1.5 and len(hard_trips) == 0)
    return {
        "passed": passed,
        "penalty": penalty_r,
        "hard_trips": hard_trips,
        "metrics": metrics,
    }


class BadMixDetector:
    """Object-oriented facade over `evaluate_transition_mix` for sidecar callers."""

    def evaluate(
        self,
        mix_audio: np.ndarray,
        track_a_audio: np.ndarray,
        track_b_audio: np.ndarray,
        sr: int,
        raw_donor_ref: np.ndarray | None = None,
        enable_neural_judges: bool = False,
        sequential_handoff: bool = False,
        extra_metrics_overrides: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        return evaluate_transition_mix(
            mix_audio=mix_audio,
            track_a_audio=track_a_audio,
            track_b_audio=track_b_audio,
            sr=sr,
            raw_donor_ref=raw_donor_ref,
            enable_neural_judges=enable_neural_judges,
            sequential_handoff=sequential_handoff,
            extra_metrics_overrides=extra_metrics_overrides,
        )


# Public aliases for sibling DSP modules (`oneshot_mashup_engine.py`, `render_cache.py`)
to_mono = _mono
true_peak_dbtp = _true_peak_dbtp
