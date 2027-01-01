# SPDX-License-Identifier: MIT OR Apache-2.0
"""Epic E12: 100% Pure Closed-Form Indian Classical Sur-Taal Math Engine.

Implements deterministic Raga & Tala Shastra mathematical invariants over NumPy,
SciPy, Librosa, and `render_cache.py` (zero neural black-box scorers):
  - Law T1 (`analyze_track_sur_taal`): `< 150 Hz` kick transients, 4-beat `Sam`,
    per-bar `theka_lock` & `is_alap`, per-bar `adhara_swara`, and breath-bounded
    vocal phrase segmentation with `mukhra_offset_sec` & `sam_anchor_sec`.
  - Laws T2, S1-S4, & E1 (`audit_mashup_sur_taal`): 5 uncheatable hard vetoes
    (`ALAP_VIOLATION`, `SAM_TAAL_DRIFT`, `VIVADI_SWARA_CLASH`, `NYASA_SUR_DRIFT`
    / `VADI_SAMVADI`, `SYLLABLE_CHOP` / `DUAL_GAYAK_BLEED`).
  - Bellman DP Mashup Solver (`build_verified_mashup`): evaluates every candidate
    `(host_sam_bar, donor_phrase)` against all 5 vetoes before rendering via
    `oneshot_mashup_engine.py`, then audits the rendered WAV.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import librosa
import numpy as np
import soundfile as sf
from scipy import signal

from bad_mix_detector import _to_stereo_f64, to_mono
from oneshot_mashup_engine import (
    OneShotGateError,
    _compute_host_donor_harmonic_compat,
    apply_donor_vocal_scale_lock,
    compute_relative_minor_shift,
    detect_donor_key,
    nearest_midi_in_scale,
    pitch_shift_time_stretch_cpu,
    render_oneshot_mashup_from_json,
)
from render_cache import RenderCache, config_sha256, default_cache_dir, file_sha256
from raga_grammar_engine import (
    RAGA_BHAIRAV,
    RAGA_CORPUS as ALL_RAGAS,
    RAGA_YAMAN,
    RAGA_ASAVARI,
    TALA_CORPUS as ALL_TALAS,
    check_mashup_grammar,
    classify_vocal_profile,
    extract_pitch_class_profile,
    match_raga,
    match_tala,
    search_best_transposition,
)

ANALYSIS_SR = 48_000
CHROMA_SR = 12_000
PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
VIVADI_INTERVALS = frozenset({1, 6, 11})
CONSONANT_INTERVALS = frozenset({0, 3, 4, 5, 7, 8, 9, 10})
MINOR_SCALE_PCS = (0, 2, 3, 5, 7, 8, 10)
MAJOR_SCALE_PCS = (0, 2, 4, 5, 7, 9, 11)


class SurTaalRefusalError(RuntimeError):
    """Raised when no valid Sur-Taal schedule covers all required donors."""

    def __init__(
        self,
        message: str,
        *,
        missing_donors: Sequence[str] | None = None,
        pair_refusals: Sequence[dict[str, Any]] | None = None,
        compatible_subsets: Sequence[dict[str, Any]] | None = None,
        error_code: str = "SUR_TAAL_APPLES_AND_ORANGES_REFUSAL",
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.missing_donors = list(missing_donors or [])
        self.pair_refusals = list(pair_refusals or [])
        self.compatible_subsets = list(compatible_subsets or [])


RAP_STRETCH_MIN = 0.92
RAP_STRETCH_MAX = 1.08
RAP_MAX_PITCH_SHIFT_ST = 2.0
MELODIC_STRETCH_MIN = 0.82
MELODIC_STRETCH_MAX = 1.28
MELODIC_MAX_PITCH_SHIFT_ST = 4.0
NYASA_MIN_SCALE_HIT_RATE = 0.72
STEM_BLEED_MAX_RATIO = 0.38
STEM_BLEED_MIN_GROOVE_CORR = 0.55
STEM_BLEED_MAX_SWING_DELTA = 0.08
LEAD_BAND_LO_HZ = 850.0
LEAD_BAND_HI_HZ = 3800.0


def _is_rap_dominant(
    vocal_type: str | None,
    vocal_profile: dict[str, Any] | None = None,
    ev_cfg: dict[str, Any] | None = None,
) -> bool:
    """Return True for spoken/percussive rap or rap-dominant mixed donors."""
    if ev_cfg is not None and bool(ev_cfg.get("is_rap_or_unpitched", False)):
        return True
    vt = str(vocal_type or "").strip().lower()
    if vt in ("rap_speech", "rap"):
        return True
    if vt == "mixed" and vocal_profile is not None:
        if float(vocal_profile.get("pyin_voiced_frac", 0.5)) < 0.45 and float(vocal_profile.get("syllable_rate_hz", 0.0)) >= 4.0:
            return True
    return False


def _compute_polyphonic_chroma_stats(
    mono_seg: np.ndarray,
    sr: int,
    shift_st: float = 0.0,
    scale_lock_strength: float = 0.0,
    target_pcs: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute active-frame polyphonic 12-bin chroma, Nyasa scale hit rate, and active PCs."""
    if mono_seg.size < 2048:
        return {
            "chroma_12": [1.0 / 12.0] * 12,
            "nyasa_scale_hit_rate": 1.0,
            "dominant_pc": 0,
            "active_pcs": [],
            "offending_pcs": [],
        }

    hop = 512
    frames = librosa.util.frame(mono_seg.astype(np.float64), frame_length=2048, hop_length=hop)
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=0) + 1e-18))
    act_mask = rms_db > -38.0
    if not np.any(act_mask):
        return {
            "chroma_12": [1.0 / 12.0] * 12,
            "nyasa_scale_hit_rate": 1.0,
            "dominant_pc": 0,
            "active_pcs": [],
            "offending_pcs": [],
        }

    cqt = librosa.feature.chroma_cqt(y=mono_seg.astype(np.float32), sr=sr, hop_length=hop).astype(np.float64)
    m_len = min(cqt.shape[1], act_mask.size)
    c_act = cqt[:, :m_len][:, act_mask[:m_len]]
    c_mean = np.mean(c_act, axis=1) if c_act.size > 0 else np.mean(cqt, axis=1)
    c_pow = np.maximum(c_mean, 0.0) ** 2
    int_shift = int(round(float(shift_st)))
    c_shifted = np.roll(c_pow, int_shift)
    tot = float(np.sum(c_shifted))
    if tot <= 1e-12:
        c_norm = np.full(12, 1.0 / 12.0, dtype=np.float64)
    else:
        c_norm = c_shifted / tot

    # Soft scale-lock projection on chroma when scale lock is active
    if scale_lock_strength > 0.0 and target_pcs:
        t_set = {int(p) % 12 for p in target_pcs}
        s_eff = float(np.clip(scale_lock_strength, 0.0, 1.0)) * 0.45
        adjusted = c_norm.copy()
        for pc in range(12):
            if pc not in t_set and adjusted[pc] > 0.0:
                nearest_p = min(t_set, key=lambda tp: min((tp - pc) % 12, (pc - tp) % 12))
                moved = adjusted[pc] * s_eff
                adjusted[pc] -= moved
                adjusted[nearest_p] += moved
        c_norm = adjusted / max(float(np.sum(adjusted)), 1e-12)

    t_set = {int(p) % 12 for p in target_pcs} if target_pcs else set(range(12))
    nyasa_rate = float(sum(c_norm[p] for p in t_set))
    dom_pc = int(np.argmax(c_norm))
    dom_val = float(c_norm[dom_pc])
    active_pcs = [
        p for p in range(12)
        if c_norm[p] >= (max(0.08, 0.22 * dom_val) if ((p - dom_pc) % 12 in (1, 11)) else 0.08)
    ]
    offending_pcs = [p for p in active_pcs if p not in t_set]
    return {
        "chroma_12": [round(float(x), 5) for x in c_norm],
        "nyasa_scale_hit_rate": round(nyasa_rate, 4),
        "dominant_pc": dom_pc,
        "active_pcs": active_pcs,
        "offending_pcs": offending_pcs,
    }


def _compute_stem_percussion_bleed(
    vocal_mono: np.ndarray,
    sr: int,
    host_beat_times: np.ndarray | None = None,
    host_perc_mono: np.ndarray | None = None,
    beats_per_bar: int = 4,
    is_rap_stem: bool = False,
    host_swing_override: float | None = None,
) -> dict[str, Any]:
    """Measure HPSS percussive bleed ratio, swing ratio, and beat-sync groove correlation G."""
    if vocal_mono.size < 4096:
        return {
            "percussive_bleed_ratio": 0.0,
            "groove_corr": 1.0,
            "swing_ratio": 0.5,
            "swing_mismatch": 0.0,
            "is_bleeding_clash": False,
        }

    # Cap analysis window at 36 s evenly sampled for fast deterministic runtime on full stems
    dur = vocal_mono.size / float(sr)
    if dur > 36.0 and host_beat_times is None:
        win_n = int(round(12.0 * float(sr)))
        chunks = []
        for frac_pos in (0.20, 0.50, 0.78):
            i0 = max(0, min(vocal_mono.size - win_n, int(round(vocal_mono.size * frac_pos - 0.5 * win_n))))
            seg = vocal_mono[i0 : i0 + win_n]
            if float(np.sqrt(np.mean(seg * seg))) > 1e-3:
                chunks.append(seg)
        y_eval = np.concatenate(chunks) if chunks else vocal_mono[:win_n]
    else:
        y_eval = vocal_mono

    harm, perc = librosa.effects.hpss(y_eval.astype(np.float32), margin=2.0)
    hop_hp = 512
    h_fr = librosa.util.frame(harm, frame_length=2048, hop_length=hop_hp)
    p_fr = librosa.util.frame(perc, frame_length=2048, hop_length=hop_hp)
    y_fr = librosa.util.frame(y_eval.astype(np.float32), frame_length=2048, hop_length=hop_hp)
    rms_y = np.sqrt(np.mean(y_fr * y_fr, axis=0) + 1e-12)
    p95 = float(np.percentile(rms_y, 95)) if rms_y.size > 0 else 1e-3
    act = rms_y >= max(1e-3, 0.12 * p95)
    if not np.any(act):
        return {
            "percussive_bleed_ratio": 0.0,
            "groove_corr": 1.0,
            "swing_ratio": 0.5,
            "swing_mismatch": 0.0,
            "is_bleeding_clash": False,
        }

    h_rms = float(np.sqrt(np.mean(h_fr[:, act] ** 2) + 1e-12))
    p_rms = float(np.sqrt(np.mean(p_fr[:, act] ** 2) + 1e-12))
    bleed_ratio = float(p_rms / max(h_rms + p_rms, 1e-12))
    if is_rap_stem and bleed_ratio > STEM_BLEED_MAX_RATIO:
        # Unpitched rap consonants sit in 300-3,400 Hz; require out-of-speech drum/clap bands (<250 Hz kick or >3,500 Hz clap/hat)
        n_fft_p = int(min(131072, max(4096, 1 << int(math.ceil(math.log2(max(4096, perc.size)))))))
        p_spec = np.abs(np.fft.rfft(perc.astype(np.float64)[:n_fft_p])) ** 2
        freqs_p = np.fft.rfftfreq(n_fft_p, 1.0 / float(sr))
        tot_pe = float(np.sum(p_spec))
        drum_pe = float(np.sum(p_spec[(freqs_p < 250.0) | (freqs_p > 3500.0)])) if tot_pe > 1e-12 else 0.0
        if (drum_pe / max(tot_pe, 1e-12)) < 0.20:
            bleed_ratio = min(bleed_ratio, 0.30)

    # Measure swing and beat-sync correlation G against host beat grid (or stem's own beat grid)
    from collision_matrix import _swing_ratio as _cm_swing_ratio

    perc_f64 = perc.astype(np.float64)
    if host_beat_times is not None and host_beat_times.size >= 3:
        beats_ref = np.asarray(host_beat_times, dtype=np.float64)
    else:
        _, b_fr = librosa.beat.beat_track(y=y_eval.astype(np.float32), sr=sr, units="time")
        beats_ref = np.asarray(b_fr, dtype=np.float64)

    stem_swing = float(_cm_swing_ratio(perc_f64, sr, beats_ref)) if beats_ref.size >= 3 else 0.5
    if host_swing_override is not None:
        host_swing = float(host_swing_override)
    elif host_perc_mono is not None and host_perc_mono.size >= 4096 and beats_ref.size >= 3:
        host_swing = float(_cm_swing_ratio(host_perc_mono, sr, beats_ref))
    else:
        host_swing = 0.5
    swing_mismatch = abs(stem_swing - host_swing)

    groove_corr = 1.0
    if host_beat_times is not None and host_beat_times.size >= 3 and bleed_ratio > 0.20:
        hop_g = 256
        o_perc = librosa.onset.onset_strength(y=perc.astype(np.float32), sr=sr, hop_length=hop_g).astype(np.float64)
        n_o = o_perc.size
        if n_o >= 16:
            hop_sec = hop_g / float(sr)
            grid_env = np.zeros(n_o, dtype=np.float64)
            sigma_f = max(1.0, 0.015 / hop_sec)
            rad = int(math.ceil(3.0 * sigma_f))
            # Build duple host grid (beats + straight 8th subdivisions)
            for bi in range(beats_ref.size):
                bt = float(beats_ref[bi])
                for sub_off, w_sub in ((0.0, 1.0), (0.5, 0.65)):
                    if sub_off > 0.0 and bi + 1 >= beats_ref.size:
                        continue
                    t_sub = bt if sub_off == 0.0 else 0.5 * (bt + float(beats_ref[bi + 1]))
                    center_f = int(round(t_sub / hop_sec))
                    for df in range(-rad, rad + 1):
                        fi = center_f + df
                        if 0 <= fi < n_o:
                            grid_env[fi] = max(grid_env[fi], w_sub * math.exp(-0.5 * (df / sigma_f) ** 2))

            # Evaluate over active percussive envelope frames so silent rest bars never dilute G
            p_act_mask = o_perc > (0.05 * float(np.max(o_perc)))
            idx_act = np.where(p_act_mask)[0]
            if idx_act.size >= 8:
                i_lo = max(0, int(idx_act[0]))
                i_hi = min(n_o, int(idx_act[-1]) + 1)
                op_sub = o_perc[i_lo:i_hi]
                gr_sub = grid_env[i_lo:i_hi]
                max_lag = max(1, int(round(0.015 * float(sr) / hop_g)))
                best_g = 0.0
                for lag in range(-max_lag, max_lag + 1):
                    if lag >= 0:
                        xs, ys = op_sub[lag:], gr_sub[: op_sub.size - lag]
                    else:
                        xs, ys = op_sub[: op_sub.size + lag], gr_sub[-lag:]
                    denom = float(np.linalg.norm(xs) * np.linalg.norm(ys))
                    if denom > 1e-9:
                        best_g = max(best_g, float(np.dot(xs, ys) / denom))
                groove_corr = float(np.clip(best_g, 0.0, 1.0))

    # Also check meter mismatch when stem runs as standalone without host_beat_times
    is_clash = bool(
        bleed_ratio > STEM_BLEED_MAX_RATIO
        and (groove_corr < STEM_BLEED_MIN_GROOVE_CORR or swing_mismatch > STEM_BLEED_MAX_SWING_DELTA)
    )
    _ = beats_per_bar
    return {
        "percussive_bleed_ratio": round(bleed_ratio, 4),
        "groove_corr": round(groove_corr, 4),
        "swing_ratio": round(stem_swing, 4),
        "swing_mismatch": round(swing_mismatch, 4),
        "is_bleeding_clash": is_clash,
    }


def _scale_pcs_for_key(key: tuple[int, str] | dict[str, Any]) -> tuple[int, ...]:
    if isinstance(key, dict):
        pc = int(key.get("pc", 0)) % 12
        mode = str(key.get("mode", "minor")).strip().lower()
    else:
        pc = int(key[0]) % 12
        mode = str(key[1]).strip().lower()
    base = MAJOR_SCALE_PCS if mode == "major" else MINOR_SCALE_PCS
    return tuple(sorted((pc + iv) % 12 for iv in base))


def _load_audio_48k(path: str | os.PathLike[str], target_sr: int = ANALYSIS_SR) -> tuple[np.ndarray, int]:
    data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    stereo = _to_stereo_f64(data)
    if int(file_sr) != int(target_sr):
        frac = Fraction(int(target_sr), int(file_sr)).limit_denominator(256)
        stereo = signal.resample_poly(stereo, frac.numerator, frac.denominator, axis=1)
    return np.ascontiguousarray(stereo, dtype=np.float64), int(target_sr)


def _downsample_12k(mono: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    if sr == CHROMA_SR:
        return mono, sr
    frac = Fraction(CHROMA_SR, sr).limit_denominator(64)
    ds = signal.resample_poly(mono, frac.numerator, frac.denominator)
    eff_sr = int(round(sr * (frac.numerator / float(frac.denominator))))
    return np.ascontiguousarray(ds, dtype=np.float64), eff_sr


def _bandpass_sos(x: np.ndarray, lo_hz: float, hi_hz: float, sr: int, order: int = 2) -> np.ndarray:
    nyq = 0.5 * float(sr)
    lo = min(0.92, max(1e-4, lo_hz / nyq))
    hi = min(0.96, max(lo + 1e-4, hi_hz / nyq))
    sos = signal.butter(order, [lo, hi], btype="bandpass", output="sos")
    return signal.sosfilt(sos, x, axis=-1)


def _detect_low_kick_envelope(
    mono: np.ndarray, sr: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract `< 150 Hz` linear kick onset flux (10 ms hop) and physical kick peak timestamps."""
    hop_n = max(1, int(round(0.010 * float(sr))))  # 10 ms hop (480 at 48 kHz)
    win_n = max(hop_n, int(round(0.030 * float(sr))))  # 30 ms window
    low_sig = _bandpass_sos(mono, 28.0, 150.0, sr, order=2)

    n = low_sig.shape[0]
    n_frames = max(1, (n - win_n) // hop_n + 1)
    if n < win_n:
        low_pad = np.pad(low_sig, (0, win_n - n))
        frames = low_pad[None, :]
    else:
        frames = np.lib.stride_tricks.sliding_window_view(low_sig, win_n)[::hop_n][:n_frames]

    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-18)
    # Linear attack delta cleanly separates percussive kicks from steady sub-bass synth swells
    kick_flux = np.zeros_like(rms)
    if rms.size > 1:
        kick_flux[1:] = np.maximum(0.0, rms[1:] - rms[:-1])

    times_sec = (np.arange(kick_flux.size, dtype=np.float64) * hop_n + 0.5 * win_n) / float(sr)

    # Calibrate relative to track's 92nd-percentile kick attack & low-band peak so drumless
    # Alap synth swells (< 0.40x drum-kick energy) never false-trigger as locked kicks
    pos = kick_flux[kick_flux > 1e-4]
    p92_flux = float(np.percentile(pos, 92)) if pos.size >= 16 else 0.0
    p92_amp = float(np.percentile(np.abs(low_sig), 99)) if low_sig.size > 0 else 0.0
    flux_thresh = max(0.015, 0.42 * p92_flux)
    amp_thresh = max(0.020, 0.42 * p92_amp)

    min_dist = max(1, int(round(0.22 / 0.010)))
    peaks, _ = signal.find_peaks(
        kick_flux, height=flux_thresh, distance=min_dist, prominence=0.5 * flux_thresh
    )

    valid_kicks: list[float] = []
    half_win = int(round(0.025 * float(sr)))
    bg_win = int(round(0.140 * float(sr)))
    for pk in peaks:
        center = int(round(times_sec[pk] * float(sr)))
        s0 = max(0, center - half_win)
        s1 = min(n, center + half_win)
        pk_amp = float(np.max(np.abs(low_sig[s0:s1]))) if s1 > s0 else 0.0
        b0 = max(0, center - bg_win)
        b1 = min(n, center + bg_win)
        med_abs = float(np.median(np.abs(low_sig[b0:b1]))) if b1 > b0 else 0.0
        crest = pk_amp / max(med_abs, 1e-5)
        # Steady sine/saw riser has crest ~1.41; percussive kick has sharp attack crest >= 1.95
        if pk_amp >= amp_thresh and crest >= 1.95:
            valid_kicks.append(float(times_sec[pk]))

    return kick_flux, times_sec, np.asarray(valid_kicks, dtype=np.float64), low_sig


def _snap_to_nearest_kick(t: float, kicks: np.ndarray, tol_sec: float = 0.045) -> tuple[float, bool]:
    if kicks.size == 0:
        return float(t), False
    idx = int(np.argmin(np.abs(kicks - t)))
    k_t = float(kicks[idx])
    if abs(k_t - t) <= tol_sec:
        return k_t, True
    return float(t), False


def _estimate_tempo_and_beats(
    mono: np.ndarray,
    sr: int,
    kick_flux: np.ndarray,
    flux_times: np.ndarray,
    kicks: np.ndarray,
    bpm_hint: float | None,
) -> tuple[float, np.ndarray]:
    """Estimate BPM and 4-beat-aligned physical beat timestamps snapped within +-45 ms."""
    dur_sec = mono.shape[0] / float(sr)
    hop_n = max(1, int(round(0.010 * float(sr))))

    perc_env = librosa.onset.onset_strength(y=mono.astype(np.float32), sr=sr, hop_length=hop_n)
    m_len = min(kick_flux.size, perc_env.size)
    k_norm = kick_flux[:m_len] / max(float(np.max(kick_flux[:m_len])), 1e-9)
    p_norm = perc_env[:m_len] / max(float(np.max(perc_env[:m_len])), 1e-9)
    comb_env = 0.70 * k_norm + 0.30 * p_norm

    start_bpm = float(bpm_hint) if (bpm_hint and bpm_hint > 40.0) else 120.0
    if dur_sec >= 2.0 and float(np.max(comb_env)) > 1e-6:
        tempo_raw, beat_frames = librosa.beat.beat_track(
            onset_envelope=comb_env,
            sr=sr,
            hop_length=hop_n,
            start_bpm=start_bpm,
            tightness=160.0 if bpm_hint else 100.0,
        )
        tempo_val = float(np.atleast_1d(tempo_raw)[0])
        if bpm_hint and bpm_hint > 40.0 and tempo_val > 10.0:
            cands = [tempo_val, tempo_val * 2.0, tempo_val * 0.5]
            tempo_val = min(cands, key=lambda c: abs(c - float(bpm_hint)))
            # Keep bpm_hint if librosa stayed within 2.5% (avoids half-frame quantization jitter)
            if abs(tempo_val - float(bpm_hint)) / float(bpm_hint) < 0.025:
                tempo_val = float(bpm_hint)
        elif tempo_val <= 40.0:
            tempo_val = start_bpm
        elif bpm_hint is None and dur_sec >= 6.0:
            # Resolve 3/4 dotted-quarter subharmonic traps (e.g. 103.5 vs 138-140 BPM) via Tempogram + kick coherence
            tgram = librosa.feature.tempogram(onset_envelope=comb_env, sr=sr, hop_length=hop_n)
            tempi = librosa.tempo_frequencies(tgram.shape[0], sr=sr, hop_length=hop_n)
            tg_mean = np.mean(tgram, axis=1)
            mask_rng = (tempi >= 68.0) & (tempi <= 175.0)
            if np.any(mask_rng):
                tg_top = float(tempi[mask_rng][int(np.argmax(tg_mean[mask_rng]))])
                cands_u = [tempo_val, tempo_val * (4.0 / 3.0), tempo_val * 0.75, tempo_val * 2.0, tempo_val * 0.5, tg_top]
                cands_ok = [c for c in cands_u if 68.0 <= c <= 175.0]
                if cands_ok:
                    def _bpm_score(b_cand: float) -> float:
                        tg_idx = int(np.argmin(np.abs(tempi - b_cand)))
                        tg_sc = float(tg_mean[tg_idx] / max(float(np.max(tg_mean[mask_rng])), 1e-9))
                        bs_c = 60.0 / b_cand
                        if kicks.size >= 4:
                            ph = 2.0 * math.pi * (np.mod(kicks, bs_c) / bs_c)
                            coh = math.hypot(float(np.mean(np.cos(ph))), float(np.mean(np.sin(ph))))
                        else:
                            coh = 0.5
                        return 0.68 * tg_sc + 0.32 * coh
                    best_c = max(cands_ok, key=_bpm_score)
                    if _bpm_score(best_c) > _bpm_score(tempo_val) + 0.04:
                        tempo_val = float(best_c)
        raw_beats = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_n).astype(np.float64)
    else:
        tempo_val = start_bpm
        raw_beats = np.empty(0, dtype=np.float64)

    beat_sec = 60.0 / max(tempo_val, 40.0)

    # Fit steady grid anchor phase against kicks (preferring kicks) or raw_beats
    anchors = kicks if kicks.size >= 4 else raw_beats
    if anchors.size >= 2:
        phases = np.mod(anchors, beat_sec)
        # Circular mean on [0, beat_sec)
        ang = 2.0 * math.pi * (phases / beat_sec)
        mean_ang = math.atan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang))))
        if mean_ang < 0.0:
            mean_ang += 2.0 * math.pi
        phase0 = (mean_ang / (2.0 * math.pi)) * beat_sec
    else:
        phase0 = 0.0

    grid = np.arange(phase0, max(phase0 + beat_sec, dur_sec + 0.01), beat_sec, dtype=np.float64)
    grid = grid[(grid >= 0.0) & (grid < dur_sec)]
    if grid.size == 0:
        grid = np.array([0.0], dtype=np.float64)
    return float(tempo_val), grid


def _compute_stft_features_12k(
    residual_12k: np.ndarray, eff_sr: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute 12 kHz STFT magnitudes for full residual (bass) and harmonic HPSS (mid)."""
    harm_12k, _ = librosa.effects.hpss(residual_12k.astype(np.float32), margin=2.0)
    n_fft = 4096
    hop = 512  # ~42.67 ms
    n_fft_eff = min(n_fft, max(256, int(residual_12k.size)))
    if n_fft_eff % 2 != 0:
        n_fft_eff -= 1
    hop_eff = min(hop, max(64, n_fft_eff // 4))

    freqs, times, z_full = signal.stft(
        residual_12k, fs=eff_sr, nperseg=n_fft_eff, noverlap=n_fft_eff - hop_eff, window="hann", boundary=None, padded=False
    )
    _, _, z_harm = signal.stft(
        harm_12k.astype(np.float64), fs=eff_sr, nperseg=n_fft_eff, noverlap=n_fft_eff - hop_eff, window="hann", boundary=None, padded=False
    )
    if z_full.shape[1] == 0:
        mag_full = np.abs(np.fft.rfft(residual_12k, n=n_fft_eff))[:, None]
        mag_harm = np.abs(np.fft.rfft(harm_12k.astype(np.float64), n=n_fft_eff))[:, None]
        freqs = np.fft.rfftfreq(n_fft_eff, d=1.0 / eff_sr)
        times = np.array([0.0], dtype=np.float64)
        return freqs, times, mag_full, mag_harm
    return freqs, times, np.abs(z_full), np.abs(z_harm)


def _compute_adhara_swara_window(
    freqs: np.ndarray,
    times: np.ndarray,
    mag_full: np.ndarray,
    mag_harm: np.ndarray,
    t0: float,
    t1: float,
) -> dict[str, Any]:
    """Compute bass_root_pc (30-185 Hz) and mid_chroma_db (185-3400 Hz harmonic) for [t0, t1)."""
    idx = np.where((times >= t0) & (times < t1))[0]
    if idx.size == 0:
        nearest = int(np.argmin(np.abs(times - 0.5 * (t0 + t1)))) if times.size > 0 else 0
        idx = np.array([nearest], dtype=int)

    p_full = np.mean(mag_full[:, idx] ** 2, axis=1)
    p_harm = np.mean(mag_harm[:, idx] ** 2, axis=1)

    # Bass 40-185 Hz (harmonic HPSS excludes percussive 808 kick thump pitch-bends)
    bass_mask = (freqs >= 40.0) & (freqs <= 185.0)
    bass_root_pc: int | None = None
    if np.any(bass_mask):
        b_pwr = p_harm[bass_mask]
        if float(np.sum(b_pwr)) > 1e-7:
            b_freqs = freqs[bass_mask]
            b_pcs = np.round(69.0 + 12.0 * np.log2(np.maximum(b_freqs, 1.0) / 440.0)).astype(int) % 12
            b_chroma = np.bincount(b_pcs, weights=b_pwr, minlength=12).astype(np.float64)
            b_pk = float(np.max(b_chroma))
            b_med = float(np.median(b_chroma))
            if b_pk > 1e-8 and b_pk >= 1.8 * max(b_med, 1e-12):
                bass_root_pc = int(np.argmax(b_chroma))

    # Mid 185-3400 Hz harmonic chroma
    mid_mask = (freqs >= 185.0) & (freqs <= 3400.0)
    mid_chroma = np.zeros(12, dtype=np.float64)
    flatness = 1.0
    if np.any(mid_mask):
        m_pwr = p_harm[mid_mask]
        m_freqs = freqs[mid_mask]
        m_pcs = np.round(69.0 + 12.0 * np.log2(np.maximum(m_freqs, 1.0) / 440.0)).astype(int) % 12
        mid_chroma = np.bincount(m_pcs, weights=m_pwr, minlength=12).astype(np.float64)
        # Spectral flatness on full-res mid power spectrum
        p_nz = np.maximum(p_full[mid_mask], 1e-18)
        arith = float(np.mean(p_nz))
        geom = float(np.exp(np.mean(np.log(p_nz))))
        flatness = float(np.clip(geom / max(arith, 1e-18), 0.0, 1.0))

    pk = float(np.max(mid_chroma))
    if pk <= 1e-15:
        return {
            "bass_root_pc": bass_root_pc,
            "mid_chroma_db": [-60.0] * 12,
            "mid_harmonic_prominence_db": 0.0,
            "mid_spectral_flatness": round(flatness, 4),
            "mid_peak_pc": None,
        }

    mid_db = [round(float(10.0 * math.log10(max(v, 1e-18) / pk)), 2) for v in mid_chroma]
    med = float(np.median(mid_chroma))
    prom_db = round(float(10.0 * math.log10(pk / max(med, 1e-18))), 2)
    return {
        "bass_root_pc": bass_root_pc,
        "mid_chroma_db": mid_db,
        "mid_harmonic_prominence_db": prom_db,
        "mid_spectral_flatness": round(flatness, 4),
        "mid_peak_pc": int(np.argmax(mid_chroma)),
    }


def _extract_breath_bounded_phrases(
    vocal_mono: np.ndarray,
    sr: int,
    bpm_hint: float | None = None,
) -> dict[str, Any]:
    """Segment vocal stem ONLY inside real silence valleys (rms < -34 dB for >= 150 ms)."""
    hop_n = max(1, int(round(0.010 * float(sr))))  # 10 ms
    win_n = max(hop_n, int(round(0.025 * float(sr))))  # 25 ms
    n = vocal_mono.shape[0]
    dur_sec = n / float(sr)
    if n < win_n:
        return {"detected_key": [0, "minor"], "bpm": float(bpm_hint or 120.0), "phrases": []}

    frames = np.lib.stride_tricks.sliding_window_view(vocal_mono, win_n)[::hop_n]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-18)
    rms_db = 20.0 * np.log10(rms)
    times = (np.arange(rms_db.size, dtype=np.float64) * hop_n + 0.5 * win_n) / float(sr)

    active_vals = rms_db[rms_db > -65.0]
    p95_db = float(np.percentile(active_vals, 95)) if active_vals.size > 0 else -20.0
    sil_thresh = min(-34.0, p95_db - 24.0)
    is_sil = rms_db < sil_thresh
    min_sil_frames = max(1, int(math.ceil(0.150 / 0.010)))

    valleys: list[tuple[float, float]] = []
    run_s: int | None = None
    for idx, flag in enumerate(is_sil):
        if flag and run_s is None:
            run_s = idx
        elif not flag and run_s is not None:
            if idx - run_s >= min_sil_frames:
                valleys.append((float(times[run_s]), float(times[idx - 1])))
            run_s = None
    if run_s is not None and (is_sil.size - run_s) >= min_sil_frames:
        valleys.append((float(times[run_s]), dur_sec))

    # Active vocal segments between valleys (place cuts safely inside silence valley for 120ms edge clearance)
    islands: list[tuple[float, float]] = []
    cursor = 0.0
    prev_v: tuple[float, float] | None = None
    for vs, ve in valleys:
        if vs - cursor >= 0.25:
            if cursor > 0.0 and prev_v is not None:
                v_pad_s = min(0.11, max(0.065, 0.45 * (prev_v[1] - prev_v[0])))
                cut_s = max(prev_v[0] + 0.02, cursor - v_pad_s)
            else:
                cut_s = 0.0
            v_pad_e = min(0.11, max(0.065, 0.45 * (ve - vs)))
            cut_e = min(dur_sec, min(ve - 0.02, vs + v_pad_e))
            if cut_e > cut_s + 0.25:
                islands.append((cut_s, cut_e))
        prev_v = (vs, ve)
        cursor = ve
    if dur_sec - cursor >= 0.25:
        if cursor > 0.0 and prev_v is not None:
            v_pad_s = min(0.11, max(0.065, 0.45 * (prev_v[1] - prev_v[0])))
            cut_s = max(prev_v[0] + 0.02, cursor - v_pad_s)
        else:
            cut_s = 0.0
        islands.append((cut_s, dur_sec))

    # Estimate donor BPM from vocal onset flux
    onset_env = librosa.onset.onset_strength(y=vocal_mono.astype(np.float32), sr=sr, hop_length=hop_n)
    start_bpm = float(bpm_hint) if (bpm_hint and bpm_hint > 40.0) else 120.0
    if dur_sec >= 3.0 and float(np.max(onset_env)) > 1e-6:
        t_raw, _ = librosa.beat.beat_track(
            onset_envelope=onset_env, sr=sr, hop_length=hop_n, start_bpm=start_bpm, tightness=140.0 if bpm_hint else 90.0
        )
        v_bpm = float(np.atleast_1d(t_raw)[0])
        if bpm_hint and bpm_hint > 40.0 and v_bpm > 10.0:
            v_bpm = min([v_bpm, v_bpm * 2.0, v_bpm * 0.5], key=lambda c: abs(c - float(bpm_hint)))
            if abs(v_bpm - float(bpm_hint)) / float(bpm_hint) < 0.03:
                v_bpm = float(bpm_hint)
        elif v_bpm <= 40.0:
            v_bpm = start_bpm
    else:
        v_bpm = start_bpm
    beat_sec = 60.0 / max(v_bpm, 40.0)

    # Detect accented vocal onsets
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=sr, hop_length=hop_n, backtrack=False, units="frames"
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=hop_n).astype(np.float64)
    onset_strengths = onset_env[onset_frames] if onset_frames.size > 0 else np.empty(0, dtype=np.float64)

    # Precompute 25-dim acoustic signature, delta-MFCC articulation, and 2.5-7kHz consonant energy
    feat_hop = 2048
    voc_f32 = vocal_mono.astype(np.float32)
    voc_chroma = librosa.feature.chroma_stft(y=voc_f32, sr=sr, hop_length=feat_hop, n_fft=4096).astype(np.float64)
    voc_mfcc = librosa.feature.mfcc(y=voc_f32, sr=sr, n_mfcc=13, hop_length=feat_hop, n_fft=4096).astype(np.float64)
    voc_dmfcc = librosa.feature.delta(voc_mfcc) if voc_mfcc.shape[1] >= 9 else np.zeros_like(voc_mfcc)
    feat_times = librosa.frames_to_time(np.arange(voc_chroma.shape[1]), sr=sr, hop_length=feat_hop)
    cons_sig = _bandpass_sos(vocal_mono, 2500.0, 7000.0, sr, order=2)
    cons_frames = np.lib.stride_tricks.sliding_window_view(cons_sig, win_n)[::hop_n] if n >= win_n else cons_sig[None, :]
    cons_rms = np.sqrt(np.mean(cons_frames * cons_frames, axis=1) + 1e-18)

    def _acoustic_and_sahitya_feats(a_sec: float, b_sec: float) -> tuple[list[float], list[float], float, float]:
        f_mask = (feat_times >= a_sec) & (feat_times <= b_sec)
        if not np.any(f_mask):
            return [0.0] * 25, [0.0] * 36, 0.0, 0.0
        t_idx = np.clip(np.round(feat_times[f_mask] / 0.010).astype(int), 0, max(0, rms_db.size - 1))
        act_sub = rms_db[t_idx] > sil_thresh
        c_sub = voc_chroma[:, f_mask]
        m_sub = voc_mfcc[:, f_mask]
        d_sub = voc_dmfcc[:, f_mask]
        if np.any(act_sub):
            c_sub = c_sub[:, act_sub]
            m_sub = m_sub[:, act_sub]
            d_sub = d_sub[:, act_sub]
        c_vec = np.mean(c_sub, axis=1)
        c_vec = c_vec / max(float(np.linalg.norm(c_vec)), 1e-9)
        m_shape = np.mean(m_sub[1:13, :], axis=1) if m_sub.shape[0] >= 13 else np.mean(m_sub, axis=1)
        m_shape = m_shape / max(float(np.linalg.norm(m_shape)), 1e-9)
        art = float(np.mean(np.std(d_sub, axis=1))) if d_sub.shape[1] >= 4 else 0.0
        art_norm = min(1.0, art / 8.0)
        sig = np.concatenate([0.7071 * c_vec, 0.65 * m_shape, np.array([0.28 * art_norm])])
        sig = sig / max(float(np.linalg.norm(sig)), 1e-9)

        n_c = c_sub.shape[1]
        if n_c >= 3:
            thirds = np.array_split(c_sub, 3, axis=1)
            c3 = np.concatenate([np.mean(th, axis=1) for th in thirds])
            c3 = c3 / max(float(np.linalg.norm(c3)), 1e-9)
        else:
            c3 = np.concatenate([c_vec, c_vec, c_vec]) / math.sqrt(3.0)

        t_mask = (times >= a_sec) & (times <= b_sec)
        c_act = cons_rms[t_mask & (rms_db > sil_thresh)] if np.any(t_mask) else np.empty(0)
        cons_cv = float(np.std(c_act) / max(float(np.mean(c_act)), 1e-9)) if c_act.size >= 8 else 0.0
        return [round(float(x), 4) for x in sig], [round(float(x), 4) for x in c3], round(art, 4), round(cons_cv, 3)

    # Build continuous valley-bounded spans + pre-Sam mukhra walkbacks + hypermetrical 8/12/16-bar windows
    cut_starts = sorted({round(a, 4) for a, _ in islands})
    cut_ends = sorted({round(b, 4) for _, b in islands})
    raw_spans: list[tuple[float, float, float | None, bool]] = [(a, b, None, False) for a, b in islands]
    for i in range(len(islands)):
        s0 = islands[i][0]
        # Walk back up to 1.85 s when a preceding island is a short pre-Sam pickup before islands[i]
        muk_s0: float | None = None
        if i >= 1 and (s0 - islands[i - 1][1]) <= 0.65 and (s0 - islands[i - 1][0]) <= 1.85:
            muk_s0 = islands[i - 1][0]
        for j in range(i + 1, len(islands)):
            s1 = islands[j][1]
            span_bars = (s1 - s0) / (4.0 * beat_sec)
            if 1.5 <= span_bars <= 18.0:
                raw_spans.append((s0, s1, None, False))
                if muk_s0 is not None:
                    raw_spans.append((muk_s0, s1, s0, False))
            if span_bars > 18.0:
                break

    # Precompute 120 ms centered RMS for silence-safe breath valley snapping
    win_120_k = max(1, int(round(0.120 / 0.010)))
    rms_lin_10 = np.sqrt(np.mean(frames * frames, axis=1) + 1e-18)
    kernel_12 = np.ones(win_120_k, dtype=np.float64) / float(win_120_k)
    rms120_db = 20.0 * np.log10(np.sqrt(np.convolve(rms_lin_10 * rms_lin_10, kernel_12, mode="same") + 1e-18))

    # _extract_hypermetrical_bar_phrases: fit donor Sam grid & scan 8/12/16-bar windows with >=35% vocal activity
    if onset_times.size >= 4 and dur_sec >= 8.0 * beat_sec:
        ph_on = np.mod(onset_times, beat_sec)
        ang_o = 2.0 * math.pi * (ph_on / beat_sec)
        m_ang = math.atan2(
            float(np.sum(onset_strengths * np.sin(ang_o))),
            float(np.sum(onset_strengths * np.cos(ang_o))),
        )
        if m_ang < 0.0:
            m_ang += 2.0 * math.pi
        v_beat0 = (m_ang / (2.0 * math.pi)) * beat_sec
        v_beats = np.arange(v_beat0, dur_sec, beat_sec, dtype=np.float64)
        bar_ph_sc = np.zeros(4, dtype=np.float64)
        for p in range(4):
            for bt in v_beats[p::4]:
                fi = int(np.clip(round(bt / 0.010), 0, max(0, onset_env.size - 1)))
                bar_ph_sc[p] += float(np.max(onset_env[max(0, fi - 4) : min(onset_env.size, fi + 5)]))
        best_bp = int(np.argmax(bar_ph_sc))
        d_first_sam = float(v_beats[best_bp]) if v_beats.size > best_bp else 0.0
        while d_first_sam - 4.0 * beat_sec >= 0.0:
            d_first_sam -= 4.0 * beat_sec
        d_bar_starts = np.arange(d_first_sam, dur_sec, 4.0 * beat_sec, dtype=np.float64)

        def _deepest_valley_time(t_lo: float, t_hi: float) -> tuple[float, float] | None:
            m_v = (times >= max(0.0, t_lo)) & (times <= min(dur_sec, t_hi))
            if not np.any(m_v):
                return None
            sub_t = times[m_v]
            sub_db = rms120_db[m_v]
            idx_min = int(np.argmin(sub_db))
            return float(sub_t[idx_min]), float(sub_db[idx_min])

        step_bars = 2 if d_bar_starts.size <= 120 else 4
        for i_b in range(0, len(d_bar_starts), step_bars):
            tb0 = float(d_bar_starts[i_b])
            for target_b in (4, 8, 12, 16):
                tb1 = tb0 + float(target_b) * 4.0 * beat_sec
                if tb1 > dur_sec + 0.5 * beat_sec:
                    continue
                seg_m = (times >= tb0) & (times <= min(dur_sec, tb1))
                if not np.any(seg_m):
                    continue
                act_ratio = float(np.mean(rms_db[seg_m] > max(-36.0, sil_thresh)))
                if act_ratio < 0.35:
                    continue
                v_start = _deepest_valley_time(tb0 - 2.0 * beat_sec, tb0 + 0.5 * beat_sec)
                v_end = _deepest_valley_time(tb1 - 0.75 * beat_sec, tb1 + 1.0 * beat_sec)
                if v_start is None or v_end is None:
                    continue
                hs0, h_sdb = v_start
                hs1, h_edb = v_end
                if hs1 - hs0 < 4.0 * beat_sec:
                    continue
                if h_sdb > -26.0 or h_edb > -26.0:
                    continue
                # Downbeat is tb0 if hs0 captured a pre-Sam mukhra pickup, otherwise first onset after hs0
                db_hint = tb0 if (0.0 <= tb0 - hs0 <= 2.2 * beat_sec) else None
                raw_spans.append((hs0, hs1, db_hint, True))

    # Deduplicate and score each breath-bounded / hypermetrical phrase
    seen_spans: set[tuple[int, int]] = set()
    phrases: list[dict[str, Any]] = []
    global_key = detect_donor_key(vocal_mono, sr=sr)

    def _rms_edge(t_center: float, is_start: bool) -> float:
        if is_start:
            i0 = max(0, int(round((t_center - 0.035) * float(sr))))
            i1 = min(n, int(round((t_center + 0.005) * float(sr))))
        else:
            i0 = max(0, int(round((t_center - 0.005) * float(sr))))
            i1 = min(n, int(round((t_center + 0.035) * float(sr))))
        if i1 <= i0:
            return -90.0
        r = float(np.sqrt(np.mean(vocal_mono[i0:i1] ** 2) + 1e-18))
        return 20.0 * math.log10(r)

    for s0, s1, db_hint, is_hyper in raw_spans:
        key_pair = (int(round(s0 * 100)), int(round(s1 * 100)))
        if key_pair in seen_spans:
            continue
        seen_spans.add(key_pair)
        dur = s1 - s0
        if dur < 1.2:
            continue

        seg_frames_mask = (times >= s0) & (times <= s1)
        voiced_vals = rms_db[seg_frames_mask & (rms_db > sil_thresh)]
        if voiced_vals.size < 10:
            continue
        med_voiced_db = float(np.median(voiced_vals))
        act_ratio_seg = float(np.mean(rms_db[seg_frames_mask] > max(-36.0, sil_thresh))) if np.any(seg_frames_mask) else 0.0

        start_edge_db = _rms_edge(s0, is_start=True)
        end_edge_db = _rms_edge(s1, is_start=False)
        # Enforce strict breath-valley boundary check
        if start_edge_db > -26.0 and start_edge_db > med_voiced_db - 14.0:
            continue
        if end_edge_db > -26.0 and end_edge_db > med_voiced_db - 14.0:
            continue

        # Identify stressed Sam anchor inside [s0, min(s1, s0 + 2.5 * beat_sec)]
        ons_mask = (onset_times >= s0) & (onset_times <= min(s1, s0 + 2.5 * beat_sec))
        local_ons = onset_times[ons_mask]
        local_str = onset_strengths[ons_mask]
        if db_hint is not None and s0 <= db_hint <= s0 + 2.2 * beat_sec:
            sam_anchor = float(db_hint)
        elif local_ons.size > 0:
            first_on = float(local_ons[0])
            def _post_rms(t_o: float) -> float:
                a0 = max(0, int(round(t_o * float(sr))))
                a1 = min(n, a0 + int(round(0.180 * float(sr))))
                return float(np.sqrt(np.mean(vocal_mono[a0:a1] ** 2) + 1e-18)) if a1 > a0 else 0.0

            post_rms = np.array([_post_rms(float(t_o)) for t_o in local_ons], dtype=np.float64)
            sam_scores = local_str * (0.5 + 0.5 * (post_rms / max(float(np.max(post_rms)), 1e-9)))
            best_idx = int(np.argmax(sam_scores))
            best_on = float(local_ons[best_idx])
            if (best_on - first_on) >= 0.35 * beat_sec and sam_scores[best_idx] >= 0.92 * sam_scores[0]:
                sam_anchor = best_on
            else:
                sam_anchor = first_on
        else:
            sam_anchor = s0
        mukhra = float(np.clip(sam_anchor - s0, 0.0, min(dur * 0.45, 2.5 * beat_sec)))
        body_dur = dur - mukhra
        raw_bars = body_dur / (4.0 * beat_sec)
        std_bars = min((2, 4, 8, 12, 16), key=lambda b: abs(raw_bars - float(b)))
        if raw_bars < float(std_bars) - 0.36 or raw_bars > float(std_bars) + 0.16:
            continue

        phr_pk_db = float(np.percentile(voiced_vals, 95))
        peak_act_mask = seg_frames_mask & (rms_db >= max(sil_thresh, phr_pk_db - 14.0))
        act_dur_sec = max(0.5, float(np.sum(peak_act_mask)) * 0.010)
        phr_on_mask = (onset_times >= s0) & (onset_times <= s1)
        phr_ons = onset_times[phr_on_mask]
        if phr_ons.size > 0:
            on_tidx = np.clip(np.round(phr_ons / 0.010).astype(int), 0, max(0, rms_db.size - 1))
            n_phr_onsets = int(np.sum(rms_db[on_tidx] >= max(sil_thresh, phr_pk_db - 14.0)))
        else:
            n_phr_onsets = 0
        syll_rate_hz = round(n_phr_onsets / act_dur_sec, 3)
        sig_25d, contour_36d, mfcc_art, cons_cv = _acoustic_and_sahitya_feats(s0, s1)

        phrases.append(
            {
                "slice_start_sec": round(s0, 4),
                "slice_end_sec": round(s1, 4),
                "slice_duration_sec": round(dur, 4),
                "sam_anchor_sec": round(sam_anchor, 4),
                "mukhra_offset_sec": round(mukhra, 4),
                "body_bars": int(std_bars),
                "raw_body_bars": round(raw_bars, 3),
                "is_hypermetrical": bool(is_hyper),
                "active_ratio": round(act_ratio_seg, 3),
                "syllable_rate_hz": syll_rate_hz,
                "n_syllables": n_phr_onsets,
                "cons_cv": cons_cv,
                "mfcc_articulation": mfcc_art,
                "acoustic_sig_25d": sig_25d,
                "contour_sig_36d": contour_36d,
                "detected_key": {"pc": int(global_key[0]), "mode": str(global_key[1]), "name": f"{PITCH_NAMES[int(global_key[0]) % 12]} {global_key[1]}"},
                "start_edge_rms_db": round(start_edge_db, 2),
                "end_edge_rms_db": round(end_edge_db, 2),
                "median_voiced_rms_db": round(med_voiced_db, 2),
            }
        )

    phrases.sort(key=lambda p: (p["slice_start_sec"], -p["body_bars"]))
    _ = (cut_starts, cut_ends)
    return {
        "detected_key": {"pc": int(global_key[0]), "mode": str(global_key[1]), "name": f"{PITCH_NAMES[int(global_key[0]) % 12]} {global_key[1]}"},
        "bpm": round(float(v_bpm), 4),
        "valleys": [[round(vs, 4), round(ve, 4)] for vs, ve in valleys],
        "phrases": phrases,
    }


def analyze_track_sur_taal(
    track_path: str | os.PathLike[str],
    vocals_path: str | os.PathLike[str] | None = None,
    bpm_hint: float | None = None,
    is_vocal_stem: bool | None = None,
    cache: RenderCache | None = None,
) -> dict[str, Any]:
    """Law T1: Extract `< 150 Hz` kicks, 4-beat `Sam`, `theka_lock`, `is_alap`, `adhara_swara`, and vocal phrases."""
    t_path = Path(track_path).resolve()
    if not t_path.exists():
        raise FileNotFoundError(f"track_path not found: {t_path}")
    cache_inst = cache if cache is not None else RenderCache(version_tag="sur_taal_v1")
    v_path = Path(vocals_path).resolve() if vocals_path else None
    if v_path is not None and not v_path.exists():
        raise FileNotFoundError(f"vocals_path not found: {v_path}")
    if v_path is None and is_vocal_stem is not True:
        v_path = _auto_separate_vocals_cached(t_path, cache_inst)

    c_key = config_sha256(
        {
            "fn": "analyze_track_sur_taal_v15",
            "track_sha": file_sha256(t_path),
            "vocals_sha": file_sha256(v_path) if v_path is not None else None,
            "bpm_hint": round(float(bpm_hint), 4) if bpm_hint else None,
            "is_vocal_stem": is_vocal_stem,
        }
    )

    def _compute() -> dict[str, Any]:
        master_s, sr = _load_audio_48k(t_path, target_sr=ANALYSIS_SR)
        master_m = to_mono(master_s)
        dur_sec = master_m.shape[0] / float(sr)

        if v_path is not None:
            voc_s, _ = _load_audio_48k(v_path, target_sr=sr)
            n_min = min(master_s.shape[1], voc_s.shape[1])
            master_m = master_m[:n_min]
            voc_m = to_mono(voc_s[:, :n_min])
            residual_m = master_m - voc_m
            dur_sec = n_min / float(sr)
        else:
            voc_m = None
            residual_m = master_m

        kick_flux, flux_times, kicks, low_sig = _detect_low_kick_envelope(master_m, sr)
        bpm, beat_grid = _estimate_tempo_and_beats(master_m, sr, kick_flux, flux_times, kicks, bpm_hint)
        beat_sec = 60.0 / max(bpm, 40.0)

        # Snap grid beats to physical `< 150 Hz` kicks within +-45 ms
        snapped_beats: list[float] = []
        kick_hits: list[bool] = []
        for b in beat_grid:
            sb, hit = _snap_to_nearest_kick(float(b), kicks, tol_sec=0.045)
            snapped_beats.append(sb)
            kick_hits.append(hit)

        # 4-beat Sam phase detection (0..3)
        perc_env = librosa.onset.onset_strength(y=master_m.astype(np.float32), sr=sr, hop_length=480)
        phase_scores = np.zeros(4, dtype=np.float64)
        for p in range(4):
            idxs = range(p, len(beat_grid), 4)
            score = 0.0
            for idx in idxs:
                bt = float(beat_grid[idx])
                f_idx = int(np.clip(round(bt / 0.010), 0, max(0, kick_flux.size - 1)))
                lo_f = max(0, f_idx - 4)
                hi_f = min(kick_flux.size, f_idx + 5)
                k_pk = float(np.max(kick_flux[lo_f:hi_f])) if hi_f > lo_f else 0.0
                p_pk = float(np.max(perc_env[lo_f:min(perc_env.size, hi_f)])) if perc_env.size > lo_f else 0.0
                score += k_pk + 0.6 * p_pk
            phase_scores[p] = score
        # Break near-ties in 4-on-the-floor loops toward Beat 0 (t ~ 0)
        best_p = 0
        for p in range(1, 4):
            if phase_scores[p] > phase_scores[best_p] * 1.02:
                best_p = p
        sam_phase = int(best_p)

        # Backfill bar start timestamps cleanly so bars cover from t~0 through end
        first_sam = float(beat_grid[sam_phase]) if len(beat_grid) > sam_phase else 0.0
        while first_sam - 4.0 * beat_sec >= -0.05:
            first_sam -= 4.0 * beat_sec
        if first_sam < 0.0 and abs(first_sam) > 0.25 * beat_sec:
            first_sam += 4.0 * beat_sec
        first_sam = max(0.0, first_sam)

        bar_starts: list[float] = []
        cur = first_sam
        while cur + 0.5 * beat_sec < dur_sec:
            bar_starts.append(cur)
            cur += 4.0 * beat_sec

        # Skip expensive HPSS & per-bar residual STFT on isolated vocal stems
        treat_as_vocal_fast = bool(is_vocal_stem) or (
            is_vocal_stem is None and kicks.size == 0 and voc_m is None and float(np.sqrt(np.mean(master_m ** 2))) > 1e-4
        )
        if not treat_as_vocal_fast:
            res_12k, eff_sr = _downsample_12k(residual_m, sr)
            freqs, s_times, mag_full, mag_harm = _compute_stft_features_12k(res_12k, eff_sr)
            res_mid_bp = _bandpass_sos(residual_m, 180.0, 2400.0, sr, order=2)
            res_lead_bp = _bandpass_sos(residual_m, LEAD_BAND_LO_HZ, LEAD_BAND_HI_HZ, sr, order=2)
        else:
            freqs = s_times = mag_full = mag_harm = res_mid_bp = res_lead_bp = None

        # First pass per-bar kick impulses for 75th-percentile drum calibration
        raw_bar_data: list[dict[str, Any]] = []
        drum_impulses: list[float] = []
        for b_idx, g_sam in enumerate(bar_starts):
            g_end = min(dur_sec, g_sam + 4.0 * beat_sec)
            sam_snapped, sam_has_kick = _snap_to_nearest_kick(g_sam, kicks, tol_sec=0.045)
            bar_kicks = kicks[(kicks >= g_sam - 0.045) & (kicks < g_end - 0.045)]
            n_kicks = int(bar_kicks.size)

            f0 = int(np.clip(round(g_sam / 0.010), 0, max(0, kick_flux.size - 1)))
            f1 = int(np.clip(round(g_end / 0.010), f0 + 1, kick_flux.size))
            env_bar = kick_flux[f0:f1]

            # Impulse strength around detected kicks
            if n_kicks > 0:
                k_amps = []
                for kt in bar_kicks:
                    kf = int(np.clip(round(kt / 0.010), 0, kick_flux.size - 1))
                    k_amps.append(float(np.max(kick_flux[max(0, kf - 2) : min(kick_flux.size, kf + 3)])))
                k_amps.sort(reverse=True)
                bar_imp = float(sum(k_amps[:4]))
            else:
                bar_imp = 0.0
            if n_kicks >= 2:
                drum_impulses.append(bar_imp)

            # Periodic kick autocorrelation across 0.5x..2.0x beat (captures straight 4/4 AND syncopated patterns)
            ac_strength = 0.0
            lag_1b = max(4, int(round(beat_sec / 0.010)))
            if env_bar.size > lag_1b + 4 and float(np.std(env_bar)) > 1e-6:
                eb = env_bar - float(np.mean(env_bar))
                denom = float(np.dot(eb, eb))
                if denom > 1e-9:
                    best_ac = 0.0
                    for mult in (0.5, 1.0, 1.5, 2.0):
                        lag_c = max(3, int(round(mult * lag_1b)))
                        lo_l = max(2, int(round(0.85 * lag_c)))
                        hi_l = min(env_bar.size - 2, int(round(1.15 * lag_c)))
                        for lag in range(lo_l, hi_l + 1):
                            num = float(np.dot(eb[:-lag], eb[lag:]))
                            best_ac = max(best_ac, num / denom)
                    ac_strength = float(np.clip(best_ac, 0.0, 1.0))

            # Syncopation-aware tempo jitter against 16th-note subdivisions + Sam downbeat anchor
            grid_4 = np.array([g_sam + k * beat_sec for k in range(4)], dtype=np.float64)
            grid_16 = np.array([g_sam + k * 0.25 * beat_sec for k in range(16)], dtype=np.float64)
            if n_kicks > 0:
                sub_errs = [float(np.min(np.abs(grid_16 - float(kt)))) for kt in bar_kicks]
                med_jit = float(np.median(sub_errs))
                jitter_pen = min(0.35, max(0.0, med_jit - 0.035) / max(0.12 * beat_sec, 1e-3) * 0.25)
                if sam_has_kick and n_kicks >= 3 and med_jit <= 0.045:
                    ac_strength = max(ac_strength, 0.55)
            else:
                jitter_pen = 0.0

            beats_4 = [_snap_to_nearest_kick(float(gb), kicks, tol_sec=0.045)[0] for gb in grid_4]
            raw_bar_data.append(
                {
                    "bar_index": b_idx,
                    "grid_sam_sec": round(g_sam, 4),
                    "sam_sec": round(sam_snapped, 4),
                    "end_sec": round(g_end, 4),
                    "beats_sec": [round(x, 4) for x in beats_4],
                    "sam_snapped_to_kick": sam_has_kick,
                    "n_low_kicks": n_kicks,
                    "bar_imp": bar_imp,
                    "ac_strength": ac_strength,
                    "jitter_pen": jitter_pen,
                }
            )

        p75_imp = float(np.percentile(drum_impulses, 75)) if drum_impulses else 0.25
        p75_imp = max(p75_imp, 0.08)

        bars: list[dict[str, Any]] = []
        raw_theka_vals: list[float] = []
        for item in raw_bar_data:
            n_kicks = item["n_low_kicks"]
            if n_kicks == 0:
                theka_lock = 0.0
            else:
                rel_crest = min(1.0, item["bar_imp"] / p75_imp)
                coverage = min(1.0, n_kicks / 3.0)
                theka_lock = float(
                    np.clip((0.45 * item["ac_strength"] + 0.55 * rel_crest) * coverage - item["jitter_pen"], 0.0, 1.0)
                )
            raw_theka_vals.append(theka_lock)

        # Preserve Sam-locked 2-3 kick groove bars (n_kicks>=2 & Sam kick present) inside locked drops
        for idx_rb, item in enumerate(raw_bar_data):
            theka_lock = raw_theka_vals[idx_rb]
            n_kicks = item["n_low_kicks"]
            if (
                theka_lock < 0.45
                and n_kicks >= 2
                and item["sam_snapped_to_kick"]
                and item["jitter_pen"] <= 0.08
            ):
                prev_ok = idx_rb > 0 and raw_theka_vals[idx_rb - 1] >= 0.60
                next_ok = (idx_rb + 1 < len(raw_bar_data)) and raw_theka_vals[idx_rb + 1] >= 0.45
                if prev_ok or next_ok:
                    theka_lock = max(theka_lock, 0.48)
            is_alap = bool(theka_lock < 0.45 or n_kicks == 0)
            if freqs is not None:
                adhara = _compute_adhara_swara_window(
                    freqs, s_times, mag_full, mag_harm, item["grid_sam_sec"], item["end_sec"]
                )
                m0 = max(0, int(round(item["grid_sam_sec"] * float(sr))))
                m1 = min(res_mid_bp.size, int(round(item["end_sec"] * float(sr))))
                mid_rms_db = (
                    20.0 * math.log10(float(np.sqrt(np.mean(res_mid_bp[m0:m1] ** 2) + 1e-18)))
                    if m1 > m0
                    else -90.0
                )
                adhara["mid_rms_db"] = round(mid_rms_db, 2)
                lead_m0 = max(0, int(round(item["grid_sam_sec"] * float(sr))))
                lead_m1 = min(res_lead_bp.size, int(round(item["end_sec"] * float(sr))))
                full_rms_db = (
                    20.0 * math.log10(float(np.sqrt(np.mean(residual_m[lead_m0:lead_m1] ** 2) + 1e-18)))
                    if lead_m1 > lead_m0
                    else -90.0
                )
                mid_lead_rms_db = (
                    20.0 * math.log10(float(np.sqrt(np.mean(res_lead_bp[lead_m0:lead_m1] ** 2) + 1e-18)))
                    if lead_m1 > lead_m0
                    else -90.0
                )
                lead_mask = (freqs >= LEAD_BAND_LO_HZ) & (freqs <= LEAD_BAND_HI_HZ)
                stft_idx = np.where((s_times >= item["grid_sam_sec"]) & (s_times < item["end_sec"]))[0]
                if np.any(lead_mask) and stft_idx.size > 0:
                    ph_lead = mag_harm[lead_mask][:, stft_idx] ** 2
                    med_bins = np.maximum(np.median(ph_lead, axis=0), 1e-18)
                    lead_crest_db = float(
                        np.percentile(10.0 * np.log10(np.max(ph_lead, axis=0) / med_bins + 1e-18), 75)
                    )
                else:
                    lead_crest_db = 0.0
                adhara["mid_850_3800_rms_db"] = round(mid_lead_rms_db, 2)
                adhara["lead_rel_full_db"] = round(mid_lead_rms_db - full_rms_db, 2)
                adhara["lead_crest_db"] = round(lead_crest_db, 2)
            else:
                adhara = {
                    "bass_root_pc": None,
                    "mid_chroma_db": [-60.0] * 12,
                    "mid_harmonic_prominence_db": 0.0,
                    "mid_spectral_flatness": 1.0,
                    "mid_peak_pc": None,
                    "mid_rms_db": -90.0,
                    "mid_850_3800_rms_db": -90.0,
                    "lead_rel_full_db": -90.0,
                    "lead_crest_db": 0.0,
                }
            bars.append(
                {
                    "bar_index": item["bar_index"],
                    "sam_sec": item["sam_sec"],
                    "grid_sam_sec": item["grid_sam_sec"],
                    "end_sec": item["end_sec"],
                    "beats_sec": item["beats_sec"],
                    "sam_snapped_to_kick": item["sam_snapped_to_kick"],
                    "n_low_kicks": n_kicks,
                    "theka_lock": round(theka_lock, 4),
                    "is_alap": is_alap,
                    "has_instrumental_lead": False,
                    "adhara_swara": adhara,
                }
            )

        if not treat_as_vocal_fast and bars:
            lead_vals = [float(b["adhara_swara"].get("mid_850_3800_rms_db", -90.0)) for b in bars]
            active_leads = [v for v in lead_vals if v > -55.0]
            track_med_lead_db = float(np.median(active_leads)) if active_leads else -40.0
            for b_item in bars:
                ad_l = b_item["adhara_swara"]
                l_db = float(ad_l.get("mid_850_3800_rms_db", -90.0))
                rel_full = float(ad_l.get("lead_rel_full_db", -90.0))
                rel_med = l_db - track_med_lead_db
                crest = float(ad_l.get("lead_crest_db", 0.0))
                ad_l["lead_rel_median_db"] = round(rel_med, 2)
                b_item["has_instrumental_lead"] = bool(
                    l_db >= -22.5 and crest >= 20.0 and (rel_full >= -10.0 or rel_med >= 3.5)
                )

        # Track key from harmonic residual across locked bars (prefer scale energy coverage over Krumhansl 5th-bias)
        locked_bars = [b for b in bars if not b["is_alap"]]
        target_bars = locked_bars if locked_bars else bars
        if (not treat_as_vocal_fast) and target_bars:
            mid_agg = np.zeros(12, dtype=np.float64)
            bass_agg = np.zeros(12, dtype=np.float64)
            for tb in target_bars:
                ad = tb["adhara_swara"]
                mid_agg += 10.0 ** (np.asarray(ad["mid_chroma_db"], dtype=np.float64) / 10.0)
                if ad["bass_root_pc"] is not None:
                    bass_agg[int(ad["bass_root_pc"]) % 12] += 1.0
            m_sum = float(np.sum(mid_agg))
            if m_sum > 1e-9:
                m_norm = mid_agg / m_sum
                b_norm = bass_agg / max(float(np.sum(bass_agg)), 1.0)
                best_sc = -1e9
                res_key = (0, "minor")
                for pc_cand in range(12):
                    for mode_name, ivs in (("minor", MINOR_SCALE_PCS), ("major", MAJOR_SCALE_PCS)):
                        pcs_cand = [(pc_cand + iv) % 12 for iv in ivs]
                        in_sc = float(sum(m_norm[p] for p in pcs_cand))
                        # Pure scale coverage with gentle tonic tie-break (avoids Pa-5th drone flip)
                        ton = float(m_norm[pc_cand] + 0.25 * b_norm[pc_cand])
                        sc = in_sc + 0.03 * ton
                        if sc > best_sc:
                            best_sc = sc
                            res_key = (pc_cand, mode_name)
            else:
                res_key = detect_donor_key(residual_m, sr=sr)
        elif not treat_as_vocal_fast:
            res_key = detect_donor_key(residual_m, sr=sr)
        else:
            res_key = (0, "minor")

        # Mark non-diatonic chromatic modulation bars (e.g. tritone F# synth siren on C minor track)
        track_scale_set = set(_scale_pcs_for_key(res_key))
        for b_item in bars:
            ad_b = b_item["adhara_swara"]
            m_lin = 10.0 ** (np.asarray(ad_b["mid_chroma_db"], dtype=np.float64) / 10.0)
            m_tot = float(np.sum(m_lin))
            out_ratio = float(sum(m_lin[pc] for pc in range(12) if pc not in track_scale_set) / m_tot) if m_tot > 1e-12 else 0.0
            dom_pc = ad_b.get("mid_peak_pc")
            prom_db = float(ad_b.get("mid_harmonic_prominence_db", 0.0))
            m_rms = float(ad_b.get("mid_rms_db", -90.0))
            is_viv_mod = bool(
                (not treat_as_vocal_fast)
                and m_rms > -28.0
                and prom_db >= 3.0
                and (out_ratio > 0.28 or (dom_pc is not None and int(dom_pc) % 12 not in track_scale_set))
            )
            b_item["bar_out_of_raga_ratio"] = round(out_ratio, 4)
            b_item["is_vivadi_modulation_bar"] = is_viv_mod

        # Vocal phrase extraction when vocals_path is given OR input is a vocal stem
        treat_as_vocal = bool(is_vocal_stem) or (voc_m is not None) or (
            is_vocal_stem is None and kicks.size == 0 and float(np.sqrt(np.mean(master_m ** 2))) > 1e-4
        )
        vocal_analysis: dict[str, Any] | None = None
        if voc_m is not None:
            vocal_analysis = _extract_breath_bounded_phrases(voc_m, sr=sr, bpm_hint=bpm_hint or bpm)
        elif treat_as_vocal:
            vocal_analysis = _extract_breath_bounded_phrases(master_m, sr=sr, bpm_hint=bpm_hint)

        # Symbolic Raga/Tala match via raga_grammar_engine
        if (not treat_as_vocal_fast) and target_bars:
            sym_pc_agg = np.zeros(12, dtype=np.float64)
            for tb in target_bars:
                sym_pc_agg += 10.0 ** (np.asarray(tb["adhara_swara"]["mid_chroma_db"], dtype=np.float64) / 10.0)
            s_tot = float(np.sum(sym_pc_agg))
            sym_weights = {i: float(sym_pc_agg[i] / s_tot) for i in range(12)} if s_tot > 1e-12 else {i: 1.0 / 12.0 for i in range(12)}
            sym_tonic = int(res_key[0]) % 12
        else:
            prof = extract_pitch_class_profile(str(t_path))
            sym_weights = prof["pc_weights"]
            sym_tonic = int(vocal_analysis["detected_key"]["pc"]) % 12 if vocal_analysis else int(prof["tonic_pc"]) % 12

        sym_raga = match_raga(sym_weights, sym_tonic, ALL_RAGAS)
        beat_accents: list[float] = []
        for bt in snapped_beats:
            fi_b = int(np.clip(round(float(bt) / 0.010), 0, max(0, kick_flux.size - 1)))
            lo_b = max(0, fi_b - 4)
            hi_b = min(kick_flux.size, fi_b + 5)
            k_v = float(np.max(kick_flux[lo_b:hi_b])) if hi_b > lo_b else 0.0
            p_v = float(np.max(perc_env[lo_b:min(perc_env.size, hi_b)])) if perc_env.size > lo_b else 0.0
            beat_accents.append(k_v + 0.35 * p_v)
        sym_tala = match_tala(snapped_beats, ALL_TALAS, accent_weights=beat_accents)
        sym_scale_pcs = sorted(int((p + sym_tonic) % 12) for p in sym_raga["best_raga"].western_approx_pc_from_sa)

        vocal_profile: dict[str, Any] | None = None
        bleed_stats: dict[str, Any] | None = None
        if v_path is not None or treat_as_vocal:
            vocal_profile = classify_vocal_profile(str(v_path or t_path), sr_hint=sr)
            bleed_sig = voc_m if voc_m is not None else master_m
            is_rap_ana = _is_rap_dominant(str(vocal_profile.get("vocal_type", "pitched_hook")), vocal_profile)
            bleed_stats = _compute_stem_percussion_bleed(bleed_sig, sr=sr, is_rap_stem=is_rap_ana)

        out: dict[str, Any] = {
            "track_path": str(t_path),
            "vocals_path": str(v_path) if v_path is not None else None,
            "duration_sec": round(dur_sec, 4),
            "sample_rate": sr,
            "bpm": round(float(bpm), 4),
            "beat_sec": round(float(beat_sec), 6),
            "n_low_kicks_total": int(kicks.size),
            "beats_sec": [round(float(x), 4) for x in snapped_beats],
            "detected_key": {
                "pc": int(res_key[0]),
                "mode": str(res_key[1]),
                "name": f"{PITCH_NAMES[int(res_key[0]) % 12]} {res_key[1]}",
            },
            "detected_raga": sym_raga["best_raga"].name,
            "detected_tala": sym_tala["best_tala"].name,
            "symbolic_raga_tala": {
                "raga": sym_raga["best_raga"].name,
                "raga_confidence": round(float(sym_raga["confidence"]), 4),
                "tala": sym_tala["best_tala"].name,
                "tala_confidence": round(float(sym_tala["confidence"]), 4),
                "tonic_pc": int(sym_tonic),
                "scale_pcs": sym_scale_pcs,
            },
            "alap_bar_count": sum(1 for b in bars if b["is_alap"]),
            "theka_locked_bar_count": sum(1 for b in bars if not b["is_alap"]),
            "instrumental_lead_bar_count": sum(1 for b in bars if b.get("has_instrumental_lead", False)),
            "bars": bars,
        }
        if vocal_profile is not None:
            out["vocal_type"] = vocal_profile["vocal_type"]
            out["vocal_profile"] = vocal_profile
        if bleed_stats is not None:
            out["percussive_bleed_ratio"] = bleed_stats["percussive_bleed_ratio"]
            out["stem_swing_ratio"] = bleed_stats["swing_ratio"]
        if vocal_analysis is not None:
            out["vocal_phrases"] = vocal_analysis["phrases"]
            out["vocal_valleys"] = vocal_analysis["valleys"]
            out["vocal_bpm"] = vocal_analysis["bpm"]
            out["vocal_detected_key"] = vocal_analysis["detected_key"]
            if is_vocal_stem or (voc_m is None and kicks.size == 0):
                out["detected_key"] = vocal_analysis["detected_key"]
        return out

    return cache_inst.get_or_compute_json(c_key, _compute, namespace="sur_taal_analyze")


def _extract_nyasa_plateaus(
    mono_vocal: np.ndarray,
    sr: int,
    t_offset_sec: float = 0.0,
) -> list[dict[str, Any]]:
    """Extract stationary Nyasa vocal plateaus (`pyin` prob >= 0.60, >= 160 ms, |df0/dt| < 20c/20ms)."""
    hop_n = 512  # ~10.67 ms at 48 kHz
    if mono_vocal.size < 2048:
        return []
    f0, v_flag, v_prob = librosa.pyin(
        mono_vocal, fmin=65.0, fmax=980.0, sr=sr, frame_length=2048, hop_length=hop_n, fill_na=np.nan
    )
    valid = v_flag & np.isfinite(f0) & (v_prob >= 0.60)
    if int(np.sum(valid)) < 8:
        return []

    midi = np.full(f0.shape, np.nan, dtype=np.float64)
    midi[valid] = 69.0 + 12.0 * np.log2(f0[valid] / 440.0)
    hop_sec = hop_n / float(sr)
    # 20 ms derivative bound -> |delta_midi_cents| < 20.0 * (hop_sec / 0.020) per step (or < 20c over 2 hops ~ 21.3 ms)
    max_step_cents_2hop = 20.0

    stationary = np.zeros(f0.size, dtype=bool)
    for i in range(f0.size):
        if not valid[i]:
            continue
        prev_ok = True
        if i >= 2 and valid[i - 2]:
            prev_ok = abs(midi[i] - midi[i - 2]) * 100.0 < max_step_cents_2hop
        elif i >= 1 and valid[i - 1]:
            prev_ok = abs(midi[i] - midi[i - 1]) * 100.0 < max_step_cents_2hop
        next_ok = True
        if i + 2 < f0.size and valid[i + 2]:
            next_ok = abs(midi[i + 2] - midi[i]) * 100.0 < max_step_cents_2hop
        elif i + 1 < f0.size and valid[i + 1]:
            next_ok = abs(midi[i + 1] - midi[i]) * 100.0 < max_step_cents_2hop
        stationary[i] = prev_ok and next_ok

    min_frames = max(1, int(math.ceil(0.160 / hop_sec)))  # >= 160 ms
    plateaus: list[dict[str, Any]] = []
    run_s: int | None = None
    for i, flag in enumerate(stationary):
        if flag and run_s is None:
            run_s = i
        elif not flag and run_s is not None:
            if i - run_s >= min_frames:
                seg_midi = midi[run_s:i]
                med_m = float(np.median(seg_midi))
                plateaus.append(
                    {
                        "start_sec": round(t_offset_sec + run_s * hop_sec, 4),
                        "end_sec": round(t_offset_sec + i * hop_sec, 4),
                        "duration_sec": round((i - run_s) * hop_sec, 4),
                        "median_midi": round(med_m, 3),
                        "pitch_class": int(round(med_m)) % 12,
                        "frame_midis": seg_midi.tolist(),
                        "frame_times": [t_offset_sec + k * hop_sec for k in range(run_s, i)],
                    }
                )
            run_s = None
    if run_s is not None and (stationary.size - run_s) >= min_frames:
        seg_midi = midi[run_s:]
        med_m = float(np.median(seg_midi))
        plateaus.append(
            {
                "start_sec": round(t_offset_sec + run_s * hop_sec, 4),
                "end_sec": round(t_offset_sec + stationary.size * hop_sec, 4),
                "duration_sec": round((stationary.size - run_s) * hop_sec, 4),
                "median_midi": round(med_m, 3),
                "pitch_class": int(round(med_m)) % 12,
                "frame_midis": seg_midi.tolist(),
                "frame_times": [t_offset_sec + k * hop_sec for k in range(run_s, stationary.size)],
            }
        )
    return plateaus


def _precompute_strong_mid_grid(
    res_freqs: np.ndarray,
    res_times: np.ndarray,
    res_mag_full: np.ndarray,
    res_mag_harm: np.ndarray,
    dur_sec: float,
    step_sec: float = 0.125,
    win_sec: float = 0.25,
) -> tuple[float, list[int]]:
    """Precompute bitmasks of prominent harmonic mid pitch classes per 0.125 s step."""
    n_steps = max(1, int(math.ceil(dur_sec / step_sec)))
    masks = [0] * n_steps
    for idx in range(n_steps):
        t0 = idx * step_sec
        ad = _compute_adhara_swara_window(
            res_freqs, res_times, res_mag_full, res_mag_harm, t0, t0 + win_sec
        )
        if float(ad["mid_harmonic_prominence_db"]) >= 4.5 and float(ad["mid_spectral_flatness"]) < 0.28:
            m = 0
            for p_bed, db_val in enumerate(ad["mid_chroma_db"]):
                if float(db_val) >= -4.5:
                    m |= (1 << p_bed)
            masks[idx] = m
    return step_sec, masks


def _check_vivadi_against_bed(
    plateaus: list[dict[str, Any]],
    host_bars: list[dict[str, Any]],
    res_freqs: np.ndarray,
    res_times: np.ndarray,
    res_mag_full: np.ndarray,
    res_mag_harm: np.ndarray,
    precomputed_grid: tuple[float, list[int]] | None = None,
    scale_pcs: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    """Detect sustained Vivadi (minor 2nd / tritone) clashes against harmonic host mid tones."""
    clashes: list[dict[str, Any]] = []
    if not plateaus or not host_bars:
        return clashes

    scale_set = {int(p) % 12 for p in scale_pcs} if scale_pcs else None

    # Precompute per-bar strong mid PC bitmask once
    bar_masks: list[tuple[float, float, int]] = []
    for b in host_bars:
        ad = b["adhara_swara"]
        bm = 0
        if float(ad["mid_harmonic_prominence_db"]) >= 4.5 and float(ad["mid_spectral_flatness"]) < 0.28:
            for p_bed, db_val in enumerate(ad["mid_chroma_db"]):
                if float(db_val) >= -4.5:
                    bm |= (1 << p_bed)
        bar_masks.append((float(b["grid_sam_sec"]), float(b["end_sec"]), bm))

    if precomputed_grid is not None:
        step_sec, sub_masks = precomputed_grid
    else:
        step_sec, sub_masks = _precompute_strong_mid_grid(
            res_freqs, res_times, res_mag_full, res_mag_harm, float(host_bars[-1]["end_sec"])
        )

    for plat in plateaus:
        p_vocal = int(plat["pitch_class"]) % 12
        vivadi_mask = sum((1 << ((p_vocal - iv) % 12)) for iv in VIVADI_INTERVALS)
        tritone_bit = 1 << ((p_vocal + 6) % 12)
        t0 = float(plat["start_sec"])
        t1 = float(plat["end_sec"])
        cur = t0
        clash_run_start: float | None = None
        clash_bed_mask = 0
        clash_is_hard = False

        def _min_dur_for_hit(bed_m: int, hard_flag: bool) -> float:
            if hard_flag:
                return 0.25 - 1e-6
            if scale_set is not None and (p_vocal in scale_set):
                bed_pcs = [p for p in range(12) if bed_m & (1 << p)]
                if bed_pcs and all(bp in scale_set for bp in bed_pcs):
                    return 0.65 - 1e-6
            return 0.25 - 1e-6

        while cur < t1 - 0.05:
            g_idx = min(len(sub_masks) - 1, max(0, int(cur / step_sec)))
            sub_m = sub_masks[g_idx]
            mid_t = min(t1, cur + 0.125)
            bar_m = 0
            for bs, be, bm in bar_masks:
                if bs <= mid_t < be:
                    bar_m = bm
                    break

            hit_m = (sub_m | bar_m) & vivadi_mask
            if hit_m:
                if clash_run_start is None:
                    clash_run_start = cur
                clash_bed_mask |= hit_m
                if (hit_m & tritone_bit) or (scale_set is not None and ((p_vocal not in scale_set) or any(((hit_m & (1 << p)) and (p not in scale_set)) for p in range(12)))):
                    clash_is_hard = True
            else:
                if clash_run_start is not None and (cur - clash_run_start) >= _min_dur_for_hit(clash_bed_mask, clash_is_hard):
                    clashes.append(
                        {
                            "start_sec": round(clash_run_start, 3),
                            "end_sec": round(cur, 3),
                            "duration_sec": round(cur - clash_run_start, 3),
                            "vocal_pc": PITCH_NAMES[p_vocal],
                            "bed_pcs": [PITCH_NAMES[p] for p in range(12) if clash_bed_mask & (1 << p)],
                        }
                    )
                clash_run_start = None
                clash_bed_mask = 0
                clash_is_hard = False
            cur += step_sec

        if clash_run_start is not None and (t1 - clash_run_start) >= _min_dur_for_hit(clash_bed_mask, clash_is_hard):
            clashes.append(
                {
                    "start_sec": round(clash_run_start, 3),
                    "end_sec": round(t1, 3),
                    "duration_sec": round(t1 - clash_run_start, 3),
                    "vocal_pc": PITCH_NAMES[p_vocal],
                    "bed_pcs": [PITCH_NAMES[p] for p in range(12) if clash_bed_mask & (1 << p)],
                }
            )
    return clashes


def _prepare_warped_donor_for_audit(
    donor_stem_path: Path,
    ev_cfg: dict[str, Any],
    host_bpm: float,
    sr: int = ANALYSIS_SR,
) -> tuple[np.ndarray, float, float, float, float]:
    """Load, slice, time-stretch, pitch-shift, and optionally scale-lock donor event for auditing."""
    from oneshot_mashup_engine import apply_donor_vocal_scale_lock, pitch_shift_time_stretch_cpu

    stem_s, _ = _load_audio_48k(donor_stem_path, target_sr=sr)
    s0 = float(ev_cfg.get("slice_start_sec", 0.0))
    i0 = max(0, int(round(s0 * float(sr))))
    dur_cfg = ev_cfg.get("slice_duration_sec")
    i1 = min(stem_s.shape[1], i0 + max(1, int(round(float(dur_cfg) * float(sr))))) if dur_cfg is not None else stem_s.shape[1]
    sliced = stem_s[:, i0:i1]

    if "stretch_ratio" in ev_cfg:
        stretch = float(ev_cfg["stretch_ratio"])
    elif "donor_bpm" in ev_cfg:
        stretch = float(ev_cfg["donor_bpm"]) / max(host_bpm, 40.0)
    else:
        stretch = 1.0

    raw_shift = ev_cfg.get("pitch_shift_semitones", 0.0)
    shift_st = float(raw_shift) if not isinstance(raw_shift, str) else 0.0
    is_rap = bool(ev_cfg.get("is_rap_or_unpitched", False))
    lock_str = float(ev_cfg.get("donor_vocal_scale_lock_strength", ev_cfg.get("retune_strength", 0.0)))
    t_pcs = tuple(int(p) % 12 for p in ev_cfg.get("target_scale_pcs", MINOR_SCALE_PCS))

    if abs(shift_st) >= 1e-3 or abs(stretch - 1.0) >= 1e-3:
        warped = pitch_shift_time_stretch_cpu(sliced, shift_st, stretch, sr=sr)
    else:
        warped = sliced

    if lock_str > 0.0 and not is_rap:
        warped = apply_donor_vocal_scale_lock(warped, sr=sr, strength=lock_str, scale_pcs=t_pcs, is_rap_or_unpitched=False)

    # Edge RMS on raw slice boundaries (35 ms outside -> 5 ms inside cut point)
    raw_m = to_mono(stem_s)
    def _edge_db(t_c: float, is_start: bool) -> float:
        if is_start:
            a = max(0, int(round((t_c - 0.035) * float(sr))))
            b = min(raw_m.size, int(round((t_c + 0.005) * float(sr))))
        else:
            a = max(0, int(round((t_c - 0.005) * float(sr))))
            b = min(raw_m.size, int(round((t_c + 0.035) * float(sr))))
        if b <= a:
            return -90.0
        return 20.0 * math.log10(float(np.sqrt(np.mean(raw_m[a:b] ** 2) + 1e-18)))

    def _centered_120ms_db(t_c: float) -> float:
        a = max(0, int(round((t_c - 0.060) * float(sr))))
        b = min(raw_m.size, int(round((t_c + 0.060) * float(sr))))
        if b <= a:
            return -90.0
        return 20.0 * math.log10(float(np.sqrt(np.mean(raw_m[a:b] ** 2) + 1e-18)))

    sl_m = to_mono(sliced)
    hop_n = int(round(0.010 * float(sr)))
    if sl_m.size >= hop_n * 2:
        blks = sl_m[: (sl_m.size // hop_n) * hop_n].reshape(-1, hop_n)
        rdb = 20.0 * np.log10(np.sqrt(np.mean(blks * blks, axis=1) + 1e-18))
        act = rdb[rdb > -45.0]
        med_voiced_db = float(np.median(act)) if act.size > 0 else -30.0
    else:
        med_voiced_db = -30.0

    edge_db = max(_edge_db(s0, is_start=True), _edge_db(i1 / float(sr), is_start=False))
    mukhra_120_db = max(_centered_120ms_db(s0), _centered_120ms_db(i1 / float(sr)))
    return to_mono(warped), stretch, edge_db, med_voiced_db, mukhra_120_db


def audit_mashup_sur_taal(
    mashup_wav_path: str | os.PathLike[str] | None,
    plan_json_path: str | os.PathLike[str] | None = None,
    host_master_path: str | os.PathLike[str] | None = None,
    host_vocals_path: str | os.PathLike[str] | None = None,
    cache: RenderCache | None = None,
    expected_donors: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Laws T2, S1-S4, & E1: Audit rendered mashup WAV + plan JSON against all 5 hard vetoes."""
    plan: dict[str, Any] = {}
    if plan_json_path is not None:
        p_path = Path(plan_json_path).resolve()
        if not p_path.exists():
            raise FileNotFoundError(f"plan_json_path not found: {p_path}")
        plan = json.loads(p_path.read_text(encoding="utf-8-sig"))

    h_master = Path(host_master_path or plan["host_master_path"]).resolve()
    h_vocals_raw = host_vocals_path or plan.get("host_vocals_path")
    h_vocals = Path(h_vocals_raw).resolve() if h_vocals_raw else _auto_separate_vocals_cached(h_master, cache)
    host_bpm_hint = float(plan["host_bpm"]) if plan.get("host_bpm") else None

    host_analysis = analyze_track_sur_taal(h_master, h_vocals, bpm_hint=host_bpm_hint, cache=cache)
    host_bars = host_analysis["bars"]
    host_bpm = float(host_analysis["bpm"])
    beat_sec = 60.0 / max(host_bpm, 40.0)
    target_pcs = tuple(int(p) % 12 for p in plan.get("target_scale_pcs", _scale_pcs_for_key(host_analysis["detected_key"])))
    default_tonic_pc = int(plan.get("target_key", host_analysis["detected_key"]).get("pc", 0)) % 12

    master_s, sr = _load_audio_48k(h_master, target_sr=ANALYSIS_SR)
    master_m = to_mono(master_s)
    if h_vocals is not None and h_vocals.exists():
        voc_s, _ = _load_audio_48k(h_vocals, target_sr=sr)
        n_h = min(master_s.shape[1], voc_s.shape[1])
        master_m = master_m[:n_h]
        host_voc_m = to_mono(voc_s[:, :n_h])
        residual_m = master_m - host_voc_m
    else:
        n_h = master_s.shape[1]
        host_voc_m = None
        residual_m = master_m

    mix_m: np.ndarray | None = None
    if mashup_wav_path is not None and Path(mashup_wav_path).exists():
        mix_s, _ = _load_audio_48k(mashup_wav_path, target_sr=sr)
        n_m = min(n_h, mix_s.shape[1])
        mix_m = to_mono(mix_s[:, :n_m])
        residual_m = residual_m[:n_m]
        master_m = master_m[:n_m]
        if host_voc_m is not None:
            host_voc_m = host_voc_m[:n_m]

    res_12k, eff_sr = _downsample_12k(residual_m, sr)
    res_freqs, res_times, res_mag_full, res_mag_harm = _compute_stft_features_12k(res_12k, eff_sr)
    precomp_grid = _precompute_strong_mid_grid(
        res_freqs, res_times, res_mag_full, res_mag_harm, float(host_bars[-1]["end_sec"]) if host_bars else 1.0
    )

    violations: list[dict[str, Any]] = []
    event_audits: list[dict[str, Any]] = []
    raw_mute_spans: list[tuple[float, float, float, float]] = []
    all_nyasa_total = 0
    all_nyasa_hits = 0
    all_downbeat_total = 0
    all_downbeat_cons = 0

    events_cfg = list(plan.get("events", []))
    host_beats_arr = np.asarray(host_analysis["beats_sec"], dtype=np.float64)
    host_sams_arr = np.asarray([float(b["sam_sec"]) for b in host_bars], dtype=np.float64)
    host_talis_arr = np.sort(
        np.concatenate([np.asarray([float(b["sam_sec"]), float(b["beats_sec"][2])], dtype=np.float64) for b in host_bars])
    ) if host_bars else host_beats_arr

    host_raga_name = str(host_analysis.get("symbolic_raga_tala", {}).get("raga", "Asavari"))
    host_tala_name = str(host_analysis.get("symbolic_raga_tala", {}).get("tala", "Teental"))
    host_raga_obj = next((r for r in ALL_RAGAS if r.name == host_raga_name), RAGA_ASAVARI)
    host_tala_obj = next((t for t in ALL_TALAS if t.name == host_tala_name), ALL_TALAS[0])

    # 1. Audit each declarative event (plus actual rendered vocal signal when mix_m exists)
    for idx_ev, ev in enumerate(events_cfg):
        ev_name = str(ev.get("name", f"event_{idx_ev}"))
        entry_sec = float(ev.get("host_enter_sec", ev.get("entry_sec", 0.0)))
        is_rap = bool(ev.get("is_rap_or_unpitched", False))
        is_lead = bool(ev.get("is_lead_lyric", True))
        allow_dual = bool(ev.get("allow_dual_lead", False))
        ev_pcs = tuple(int(p) % 12 for p in ev.get("target_scale_pcs", target_pcs))
        donor_path = Path(ev["donor_stem_path"]).resolve()

        if donor_path.exists():
            warped_m, stretch, edge_db, med_voiced_db, mukhra_120_db = _prepare_warped_donor_for_audit(
                donor_path, ev, host_bpm=host_bpm, sr=sr
            )
            dur_sec = warped_m.size / float(sr)
        else:
            stretch = float(ev.get("stretch_ratio", float(ev.get("donor_bpm", host_bpm)) / host_bpm))
            dur_sec = float(ev.get("slice_duration_sec", 4.0)) * stretch
            warped_m = np.zeros(max(1, int(round(dur_sec * sr))), dtype=np.float64)
            edge_db, med_voiced_db, mukhra_120_db = -90.0, -30.0, -90.0

        mukhra_sec = float(ev.get("donor_downbeat_offset_sec", ev.get("mukhra_offset_sec", 0.0))) * stretch
        body_dur_sec = max(0.0, dur_sec - mukhra_sec)
        body_beats = body_dur_sec / beat_sec
        is_pickup_only = bool(ev.get("is_pickup_only", body_beats < 3.0))

        # Replicate engine beat-snap if snap_to_host_beats is enabled
        eff_entry = entry_sec
        if bool(ev.get("snap_to_host_beats", True)) and host_beats_arr.size > 0:
            db_t = entry_sec + mukhra_sec
            near_b = float(host_beats_arr[int(np.argmin(np.abs(host_beats_arr - db_t)))])
            if abs(near_b - db_t) <= 0.55 * beat_sec:
                eff_entry = max(0.0, entry_sec + (near_b - db_t))

        donor_sam_sec = eff_entry + mukhra_sec
        end_sec = eff_entry + dur_sec

        donor_shift_st = float(ev.get("pitch_shift_semitones", 0.0)) if not isinstance(ev.get("pitch_shift_semitones", 0.0), str) else 0.0
        ev_vtype = str(ev.get("vocal_type", "")).strip().lower()
        ev_is_rap_dom = is_rap or ev_vtype in ("rap_speech", "rap")
        tempo_ratio_ev = 1.0 / max(stretch, 1e-6)
        if ev_is_rap_dom:
            if not (RAP_STRETCH_MIN <= tempo_ratio_ev <= RAP_STRETCH_MAX) or abs(donor_shift_st) > RAP_MAX_PITCH_SHIFT_ST:
                violations.append(
                    {
                        "code": "RAP_STRETCH_EXCEEDED",
                        "severity": "HARD",
                        "event": ev_name,
                        "tempo_ratio": round(tempo_ratio_ev, 4),
                        "pitch_shift_semitones": round(donor_shift_st, 2),
                        "detail": (
                            f"{ev_name} rap tempo_ratio={tempo_ratio_ev:.3f} or shift={donor_shift_st:+.2f}st "
                            f"violates [{RAP_STRETCH_MIN}, {RAP_STRETCH_MAX}] / [-{RAP_MAX_PITCH_SHIFT_ST}, +{RAP_MAX_PITCH_SHIFT_ST}]st"
                        ),
                    }
                )
        else:
            if not (MELODIC_STRETCH_MIN <= tempo_ratio_ev <= MELODIC_STRETCH_MAX) or abs(donor_shift_st) > MELODIC_MAX_PITCH_SHIFT_ST:
                violations.append(
                    {
                        "code": "MELODIC_STRETCH_EXCEEDED",
                        "severity": "HARD",
                        "event": ev_name,
                        "tempo_ratio": round(tempo_ratio_ev, 4),
                        "pitch_shift_semitones": round(donor_shift_st, 2),
                        "detail": (
                            f"{ev_name} melodic tempo_ratio={tempo_ratio_ev:.3f} or shift={donor_shift_st:+.2f}st "
                            f"violates [{MELODIC_STRETCH_MIN}, {MELODIC_STRETCH_MAX}] / [-{MELODIC_MAX_PITCH_SHIFT_ST}, +{MELODIC_MAX_PITCH_SHIFT_ST}]st"
                        ),
                    }
                )

        # Veto 1: ALAP_VIOLATION
        overlapped_bars = [
            b for b in host_bars
            if min(end_sec, b["end_sec"]) - max(eff_entry, b["grid_sam_sec"]) >= 0.35 * (b["end_sec"] - b["grid_sam_sec"])
        ]
        # Invariant: INSTRUMENTAL_LEAD_COLLISION (850-3,800 Hz Mid foreground lead solo protection)
        lead_bars_hit = [int(b["bar_index"]) for b in overlapped_bars if b.get("has_instrumental_lead", False)]
        if is_lead and lead_bars_hit:
            violations.append(
                {
                    "code": "INSTRUMENTAL_LEAD_COLLISION",
                    "severity": "HARD",
                    "event": ev_name,
                    "bar_indices": lead_bars_hit,
                    "start_sec": round(eff_entry, 3),
                    "end_sec": round(end_sec, 3),
                    "detail": f"{ev_name} places lead vocals over foreground 850-3,800 Hz instrumental lead solo in bar(s) {lead_bars_hit}",
                }
            )
        # Invariant: STEM_PERCUSSION_BLEED (HPSS percussive bleed > 0.38 AND off-grid/swing clash)
        if donor_path.exists() and warped_m.size >= 4096:
            win_beats = host_beats_arr[(host_beats_arr >= eff_entry - 0.1) & (host_beats_arr <= end_sec + 0.1)]
            h_i0 = max(0, int(round(eff_entry * float(sr))))
            h_i1 = min(residual_m.size, int(round(end_sec * float(sr))))
            host_seg_res = residual_m[h_i0:h_i1] if h_i1 > h_i0 else None
            bleed_ev = _compute_stem_percussion_bleed(
                warped_m,
                sr=sr,
                host_beat_times=win_beats if win_beats.size >= 3 else None,
                host_perc_mono=host_seg_res,
                is_rap_stem=ev_is_rap_dom,
            )
            if bleed_ev["is_bleeding_clash"]:
                violations.append(
                    {
                        "code": "STEM_PERCUSSION_BLEED",
                        "severity": "HARD",
                        "event": ev_name,
                        "percussive_bleed_ratio": bleed_ev["percussive_bleed_ratio"],
                        "groove_corr": bleed_ev["groove_corr"],
                        "swing_mismatch": bleed_ev["swing_mismatch"],
                        "detail": (
                            f"{ev_name} carries heavy percussion bleed ({bleed_ev['percussive_bleed_ratio']:.2f} > {STEM_BLEED_MAX_RATIO}) "
                            f"clashing off-grid (G={bleed_ev['groove_corr']:.2f}, swing_delta={bleed_ev['swing_mismatch']:.3f})"
                        ),
                    }
                )
        max_consec_alap = 0
        cur_alap = 0
        alap_bar_idxs: list[int] = []
        for b in overlapped_bars:
            if b["is_alap"]:
                cur_alap += 1
                alap_bar_idxs.append(int(b["bar_index"]))
                max_consec_alap = max(max_consec_alap, cur_alap)
            else:
                cur_alap = 0
        if (not is_pickup_only) and max_consec_alap >= 2:
            violations.append(
                {
                    "code": "ALAP_VIOLATION",
                    "event": ev_name,
                    "start_sec": round(eff_entry, 3),
                    "end_sec": round(end_sec, 3),
                    "consecutive_alap_bars": max_consec_alap,
                    "bar_indices": alap_bar_idxs,
                    "detail": f"{ev_name} spans {max_consec_alap} consecutive drumless Alap bars ({eff_entry:.2f}s..{end_sec:.2f}s)",
                }
            )

        # Veto 2: SAM_TAAL_DRIFT
        sam_err_ms = (
            float(np.min(np.abs(host_sams_arr - donor_sam_sec))) * 1000.0
            if host_sams_arr.size > 0
            else 0.0
        )
        tali_err_ms = (
            float(np.min(np.abs(host_talis_arr - donor_sam_sec))) * 1000.0
            if host_talis_arr.size > 0
            else 0.0
        )
        # Body phrase duration modularity: accept N-bar phrases [4N - 1.5, 4N + 0.6] beats
        # (natural breath tail at bar end), reject odd mid-bar fragments like 3.35 bars / 13.42 beats
        nearest_bar_beats = max(4.0, round(body_beats / 4.0) * 4.0)
        frag_bad = (body_beats < 3.5) or (body_beats < nearest_bar_beats - 1.55) or (body_beats > nearest_bar_beats + 0.65)

        # Interior onset beat drift
        hop_on = 512
        if warped_m.size >= 2048:
            o_env = librosa.onset.onset_strength(y=warped_m.astype(np.float32), sr=sr, hop_length=hop_on)
            o_fr = librosa.onset.onset_detect(onset_envelope=o_env, sr=sr, hop_length=hop_on, units="frames")
            d_onsets = librosa.frames_to_time(o_fr, sr=sr, hop_length=hop_on)
        else:
            d_onsets = np.empty(0, dtype=np.float64)

        if d_onsets.size >= 4 and host_beats_arr.size >= 2:
            # 16th-note / 8th-note host grid
            q = 0.25 * beat_sec
            grid_16 = np.sort(
                np.concatenate([host_beats_arr, host_beats_arr + q, host_beats_arr + 2.0 * q, host_beats_arr + 3.0 * q])
            )
            abs_on = eff_entry + d_onsets
            errs = np.array([float(np.min(np.abs(grid_16 - t))) * 1000.0 for t in abs_on], dtype=np.float64)
            interior_drift_ms = float(np.median(errs))
        else:
            interior_drift_ms = sam_err_ms

        sam_limit_ms = 35.0
        # Sam / strong Tali beat (Beat 1 or Beat 3 in 4-beat cycle) within <= 35.0 ms
        phase_err_to_check = min(sam_err_ms, tali_err_ms)
        if phase_err_to_check > sam_limit_ms or interior_drift_ms > 55.0 or ((not is_pickup_only) and frag_bad):
            violations.append(
                {
                    "code": "SAM_TAAL_DRIFT",
                    "event": ev_name,
                    "start_sec": round(eff_entry, 3),
                    "sam_phase_error_ms": round(sam_err_ms, 2),
                    "tali_phase_error_ms": round(tali_err_ms, 2),
                    "donor_beat_drift_ms": round(interior_drift_ms, 2),
                    "body_beats": round(body_beats, 3),
                    "detail": (
                        f"sam_err={sam_err_ms:.1f}ms, interior_drift={interior_drift_ms:.1f}ms, "
                        f"body_beats={body_beats:.2f} at {eff_entry:.2f}s"
                    ),
                }
            )

        # Veto 3 & 4: VIVADI_SWARA_CLASH, NYASA_SUR_DRIFT, VADI_SAMVADI
        # Prefer actual rendered mix vocal diff when mix_m is available AND aligns with donor window,
        # also inspect warped_m so unrendered plans and donor plateaus are audited deterministically.
        sig_for_nyasa = warped_m
        t_off_nyasa = eff_entry
        if mix_m is not None:
            i0_m = max(0, int(round(eff_entry * float(sr))))
            i1_m = min(mix_m.size, int(round(end_sec * float(sr))))
            if i1_m - i0_m >= 2048:
                mix_voc_seg = mix_m[i0_m:i1_m] - residual_m[i0_m:i1_m]
                if float(np.sqrt(np.mean(mix_voc_seg ** 2))) > 1e-3:
                    sig_for_nyasa = mix_voc_seg
                    t_off_nyasa = i0_m / float(sr)

        plateaus = [] if is_rap else _extract_nyasa_plateaus(sig_for_nyasa, sr=sr, t_offset_sec=t_off_nyasa)
        vivadi_clashes = _check_vivadi_against_bed(
            plateaus, host_bars, res_freqs, res_times, res_mag_full, res_mag_harm, precomputed_grid=precomp_grid, scale_pcs=ev_pcs
        )
        if vivadi_clashes:
            violations.append(
                {
                    "code": "VIVADI_SWARA_CLASH",
                    "event": ev_name,
                    "clashes": vivadi_clashes,
                    "detail": f"{ev_name} sustained Vivadi clash ({vivadi_clashes[0]['vocal_pc']} vs {vivadi_clashes[0]['bed_pcs']}) at {vivadi_clashes[0]['start_sec']}s",
                }
            )
        elif not is_rap:
            # HOST_MODULATION_VIVADI_BAR check against target_scale_pcs (catches staccato/chanted pitched vocals over tritone/out-of-raga synth bars)
            ev_scale_set = set(ev_pcs)
            mod_bars_hit: list[dict[str, Any]] = []
            for ob in overlapped_bars:
                ad_ob = ob["adhara_swara"]
                m_lin_ob = 10.0 ** (np.asarray(ad_ob["mid_chroma_db"], dtype=np.float64) / 10.0)
                m_tot_ob = float(np.sum(m_lin_ob))
                out_r_ob = float(sum(m_lin_ob[pc] for pc in range(12) if pc not in ev_scale_set) / m_tot_ob) if m_tot_ob > 1e-12 else 0.0
                dom_ob = ad_ob.get("mid_peak_pc")
                prom_ob = float(ad_ob.get("mid_harmonic_prominence_db", 0.0))
                m_rms_ob = float(ad_ob.get("mid_rms_db", -90.0))
                if m_rms_ob > -28.0 and prom_ob >= 3.0 and (out_r_ob > 0.28 or (dom_ob is not None and int(dom_ob) % 12 not in ev_scale_set)):
                    mod_bars_hit.append(
                        {
                            "bar_index": int(ob["bar_index"]),
                            "start_sec": float(ob["grid_sam_sec"]),
                            "out_of_raga_ratio": round(out_r_ob, 4),
                            "dominant_pc": PITCH_NAMES[int(dom_ob) % 12] if dom_ob is not None else None,
                        }
                    )
            if mod_bars_hit:
                violations.append(
                    {
                        "code": "VIVADI_SWARA_CLASH",
                        "event": ev_name,
                        "clashes": mod_bars_hit,
                        "detail": f"{ev_name} overlaps {len(mod_bars_hit)} non-raga host modulation bar(s) at {mod_bars_hit[0]['start_sec']}s (dom={mod_bars_hit[0]['dominant_pc']}, out_ratio={mod_bars_hit[0]['out_of_raga_ratio']})",
                    }
                )

        # Nyasa scale hit rate & Vadi-Samvadi downbeat ratio
        nyasa_total = 0
        nyasa_hits = 0
        db_total = 0
        db_cons = 0
        if not is_rap and plateaus:
            downbeats = host_talis_arr if host_talis_arr.size > 0 else host_beats_arr
            for plat in plateaus:
                f_midis = plat["frame_midis"]
                f_times = plat["frame_times"]
                for m_val, ft in zip(f_midis, f_times):
                    nyasa_total += 1
                    err_c = abs(m_val - nearest_midi_in_scale(m_val, ev_pcs)) * 100.0
                    if err_c <= 45.0:
                        nyasa_hits += 1
                    # Downbeat check (+-150 ms of Tali Beat 1 or Beat 3)
                    if downbeats.size > 0 and float(np.min(np.abs(downbeats - ft))) <= 0.150:
                        db_total += 1
                        bar_at_t = min(
                            host_bars,
                            key=lambda b: 0.0 if b["grid_sam_sec"] <= ft < b["end_sec"] else min(abs(ft - b["grid_sam_sec"]), abs(ft - b["end_sec"])),
                        ) if host_bars else None
                        ref_pc = bar_at_t["adhara_swara"]["bass_root_pc"] if bar_at_t else None
                        if ref_pc is None:
                            ref_pc = default_tonic_pc
                        pc = int(round(m_val)) % 12
                        is_cons = ((pc - int(ref_pc)) % 12) in CONSONANT_INTERVALS
                        if not is_cons and int(ref_pc) != default_tonic_pc:
                            is_cons = ((pc - int(default_tonic_pc)) % 12) in CONSONANT_INTERVALS
                        if is_cons:
                            db_cons += 1

        all_nyasa_total += nyasa_total
        all_nyasa_hits += nyasa_hits
        all_downbeat_total += db_total
        all_downbeat_cons += db_cons

        ev_nyasa_rate = (nyasa_hits / nyasa_total) if nyasa_total > 0 else 1.0
        ev_vadi_rate = (db_cons / db_total) if db_total > 0 else 1.0
        if (not is_rap) and nyasa_total >= 10 and ev_nyasa_rate < 0.75:
            violations.append(
                {
                    "code": "NYASA_SUR_DRIFT",
                    "event": ev_name,
                    "nyasa_scale_hit_rate": round(ev_nyasa_rate, 4),
                    "detail": f"{ev_name} nyasa_scale_hit_rate={ev_nyasa_rate:.3f} < 0.75",
                }
            )
        if (not is_rap) and db_total >= 4 and ev_vadi_rate < 0.68:
            violations.append(
                {
                    "code": "VADI_SAMVADI_DRIFT",
                    "event": ev_name,
                    "vadi_samvadi_downbeat_ratio": round(ev_vadi_rate, 4),
                    "detail": f"{ev_name} vadi_samvadi_downbeat_ratio={ev_vadi_rate:.3f} < 0.68",
                }
            )

        # Veto 5: SYLLABLE_CHOP, MUKHRA_SYLLABLE_CHOP & DUAL_GAYAK_BLEED
        if donor_path.exists() and edge_db > -26.0 and edge_db > (med_voiced_db - 14.0):
            violations.append(
                {
                    "code": "SYLLABLE_CHOP",
                    "event": ev_name,
                    "edge_rms_db": round(edge_db, 2),
                    "median_voiced_rms_db": round(med_voiced_db, 2),
                    "detail": f"{ev_name} slice edge RMS={edge_db:.1f} dB exceeds -26 dB & -14 dB below voiced median ({med_voiced_db:.1f} dB)",
                }
            )
        if donor_path.exists() and mukhra_120_db > -26.0:
            violations.append(
                {
                    "code": "MUKHRA_SYLLABLE_CHOP",
                    "severity": "HARD",
                    "event": ev_name,
                    "mukhra_120ms_edge_db": round(mukhra_120_db, 2),
                    "detail": f"{ev_name} 120ms edge window RMS={mukhra_120_db:.1f} dB > -26.0 dB (chopped Mukhra/syllable edge)",
                }
            )

        if bool(ev.get("duck_host_vocals", True)):
            raw_mute_spans.append((max(0.0, eff_entry - 0.18), end_sec + 0.06, eff_entry, end_sec))

        if is_lead and not allow_dual:
            duck_enabled = bool(ev.get("duck_host_vocals", True))
            duck_db_val = abs(float(ev.get("duck_db", 28.0)))
            host_voc_active = False
            if host_voc_m is not None:
                i0_h = max(0, int(round(eff_entry * float(sr))))
                i1_h = min(host_voc_m.size, int(round(end_sec * float(sr))))
                if i1_h > i0_h:
                    hv_rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(host_voc_m[i0_h:i1_h] ** 2) + 1e-18)))
                    host_voc_active = hv_rms_db > -34.0
            if host_voc_active and ((not duck_enabled) or duck_db_val < 18.0):
                violations.append(
                    {
                        "code": "DUAL_GAYAK_BLEED",
                        "event": ev_name,
                        "duck_host_vocals": duck_enabled,
                        "duck_db": round(duck_db_val, 2),
                        "detail": f"{ev_name} active host vocals not ducked >= 18 dB (duck_db={duck_db_val:.1f} dB)",
                    }
                )

        # Symbolic raga/tala grammar check (raga_grammar_engine) on local window + polyphonic choir guard
        if overlapped_bars:
            loc_agg = np.zeros(12, dtype=np.float64)
            for ob in overlapped_bars:
                loc_agg += 10.0 ** (np.asarray(ob["adhara_swara"]["mid_chroma_db"], dtype=np.float64) / 10.0)
            loc_sum = float(np.sum(loc_agg))
            loc_weights = {i: float(loc_agg[i] / loc_sum) for i in range(12)} if loc_sum > 1e-12 else {i: 1.0 / 12.0 for i in range(12)}
            loc_raga_match = match_raga(loc_weights, default_tonic_pc, ALL_RAGAS)
            loc_host_raga = loc_raga_match["best_raga"]
            # Break Asavari/Bhairavi ties on triad-only beds ({0,3,7}) toward natural minor (Asavari)
            # unless b2 (komal Re) is genuinely prominent in the local bed
            b2_pc = (default_tonic_pc + 1) % 12
            if loc_host_raga.name == "Bhairavi" and loc_weights.get(b2_pc, 0.0) < 0.08 and set(ev_pcs) == set((default_tonic_pc + iv) % 12 for iv in MINOR_SCALE_PCS):
                loc_host_raga = RAGA_ASAVARI
        else:
            loc_host_raga = host_raga_obj

        # Polyphonic chroma check closes the 0.0 st choir loophole even when monophonic pyin produces < 10 frames
        poly_chroma = (
            _compute_polyphonic_chroma_stats(sig_for_nyasa, sr=sr, shift_st=0.0, scale_lock_strength=0.0, target_pcs=ev_pcs)
            if (not ev_is_rap_dom and sig_for_nyasa.size >= 2048)
            else None
        )
        if poly_chroma is not None:
            poly_nyasa_rate = float(poly_chroma["nyasa_scale_hit_rate"])
            if nyasa_total == 0:
                ev_nyasa_rate = poly_nyasa_rate
            else:
                ev_nyasa_rate = min(ev_nyasa_rate, poly_nyasa_rate)
            if poly_nyasa_rate < NYASA_MIN_SCALE_HIT_RATE or abs(donor_shift_st) > MELODIC_MAX_PITCH_SHIFT_ST:
                violations.append(
                    {
                        "code": "CHOIR_VIVADI_KEY_CLASH",
                        "severity": "HARD",
                        "event": ev_name,
                        "nyasa_scale_hit_rate": round(poly_nyasa_rate, 4),
                        "pitch_shift_semitones": round(donor_shift_st, 2),
                        "offending_pcs": poly_chroma["offending_pcs"],
                        "detail": (
                            f"{ev_name} out-of-key melodic/choir clash: chroma nyasa_scale_hit_rate={poly_nyasa_rate:.3f} "
                            f"(< {NYASA_MIN_SCALE_HIT_RATE}), offending_pcs={poly_chroma['offending_pcs']}, shift={donor_shift_st:+.2f}st"
                        ),
                    }
                )

        # Donor post-shift raga & tonic projected from actual sung plateaus OR polyphonic chroma
        if plateaus:
            d_w = np.zeros(12, dtype=np.float64)
            for pl in plateaus:
                d_w[int(pl["pitch_class"]) % 12] += float(pl["duration_sec"])
            dw_sum = float(np.sum(d_w))
            d_weights = {i: float(d_w[i] / dw_sum) for i in range(12)} if dw_sum > 1e-12 else {i: 1.0 / 12.0 for i in range(12)}
            donor_raga_obj = match_raga(d_weights, default_tonic_pc, ALL_RAGAS)["best_raga"]
            donor_tonic_proj = default_tonic_pc
        elif poly_chroma is not None and poly_chroma["active_pcs"]:
            d_weights = {i: float(poly_chroma["chroma_12"][i]) for i in range(12)}
            donor_tonic_proj = (
                default_tonic_pc
                if poly_chroma["nyasa_scale_hit_rate"] >= NYASA_MIN_SCALE_HIT_RATE
                else int(poly_chroma["dominant_pc"])
            )
            donor_raga_obj = match_raga(d_weights, donor_tonic_proj, ALL_RAGAS)["best_raga"]
        else:
            donor_raga_obj = loc_host_raga
            donor_tonic_proj = default_tonic_pc

        # Beat-in-bar index (1 = Sam; 2..4 = off-Sam / mid-vibhag)
        if phase_err_to_check <= sam_limit_ms:
            enter_beat_1idx = 1
        elif host_sams_arr.size > 0:
            prev_sams = host_sams_arr[host_sams_arr <= donor_sam_sec + 0.035]
            ref_sam = float(prev_sams[-1]) if prev_sams.size > 0 else float(host_sams_arr[0])
            off_beats = max(1, int(round((donor_sam_sec - ref_sam) / beat_sec)) % 4)
            enter_beat_1idx = 1 + off_beats
        else:
            enter_beat_1idx = 1

        sym_violations = check_mashup_grammar(
            host_raga=loc_host_raga,
            host_tala=host_tala_obj,
            donor_raga=donor_raga_obj,
            donor_tala=host_tala_obj,
            donor_enters_at_beat=enter_beat_1idx,
            host_tonic_pc=default_tonic_pc,
            donor_tonic_pc=donor_tonic_proj,
            allow_adhara_sa_search=False,
        )
        # Filter symbolic VIV-001/VIV-002 to pitch classes actually present in donor plateaus or polyphonic chroma
        if plateaus:
            sung_pcs: set[int] | None = {int(pl["pitch_class"]) % 12 for pl in plateaus}
        elif poly_chroma is not None and poly_chroma["active_pcs"]:
            sung_pcs = {int(p) % 12 for p in poly_chroma["active_pcs"]}
        else:
            sung_pcs = None
        for sv in sym_violations:
            if sv.severity == "HARD":
                if sv.rule_id == "SAM-001" and is_pickup_only:
                    continue
                if sv.rule_id in ("VIV-001", "VIV-002") and sung_pcs is not None:
                    offending = set(sv.evidence.get("offending_pcs", []))
                    if sv.rule_id == "VIV-001" and not (offending & sung_pcs):
                        continue
                    if sv.rule_id == "VIV-002" and len(sung_pcs) < 4:
                        continue
                    if not ev_is_rap_dom and not any(v.get("code") == "CHOIR_VIVADI_KEY_CLASH" for v in violations):
                        violations.append(
                            {
                                "code": "CHOIR_VIVADI_KEY_CLASH",
                                "severity": "HARD",
                                "event": ev_name,
                                "start_sec": round(eff_entry, 3),
                                "detail": sv.description,
                                "evidence": sv.evidence,
                            }
                        )
                violations.append(
                    {
                        "code": sv.rule_id,
                        "severity": "HARD",
                        "event": ev_name,
                        "start_sec": round(eff_entry, 3),
                        "detail": sv.description,
                        "evidence": sv.evidence,
                    }
                )

        ev_syll_hz = 0.0
        if donor_path.exists() and warped_m.size >= 2048:
            o_ev = librosa.onset.onset_strength(y=warped_m.astype(np.float32), sr=sr, hop_length=512)
            o_fr_ev = librosa.onset.onset_detect(onset_envelope=o_ev, sr=sr, hop_length=512, units="frames")
            h_w = 512
            w_rms = np.array([
                float(np.sqrt(np.mean(warped_m[k : k + h_w] ** 2) + 1e-18))
                for k in range(0, max(1, warped_m.size - h_w + 1), h_w)
            ])
            w_act_sec = max(0.5, float(np.sum(20.0 * np.log10(w_rms) > -36.0)) * (h_w / float(sr)))
            ev_syll_hz = round(float(o_fr_ev.size) / w_act_sec, 3)

        event_audits.append(
            {
                "name": ev_name,
                "eff_entry_sec": round(eff_entry, 4),
                "donor_sam_sec": round(donor_sam_sec, 4),
                "end_sec": round(end_sec, 4),
                "body_beats": round(body_beats, 3),
                "is_pickup_only": is_pickup_only,
                "syllable_rate_hz": ev_syll_hz,
                "sam_phase_error_ms": round(sam_err_ms, 2),
                "tali_phase_error_ms": round(tali_err_ms, 2),
                "donor_beat_drift_ms": round(interior_drift_ms, 2),
                "consecutive_alap_bars": max_consec_alap,
                "vivadi_clash_count": len(vivadi_clashes),
                "nyasa_scale_hit_rate": round(ev_nyasa_rate, 4),
                "vadi_samvadi_downbeat_ratio": round(ev_vadi_rate, 4),
                "edge_rms_db": round(edge_db, 2),
                "mukhra_120ms_edge_db": round(mukhra_120_db, 2),
            }
        )

    # ORPHAN_HOST_CHOP: verify merged mute spans (after oneshot's +-0.25s breath-valley snap) start & release inside breath valleys
    for mw in (plan.get("host_vocal_mute_windows") or plan.get("host_mute_spans") or []):
        if isinstance(mw, (list, tuple)) and len(mw) >= 2:
            ms_w, me_w = float(mw[0]), float(mw[1])
            if me_w > ms_w:
                raw_mute_spans.append((ms_w, me_w, ms_w + 0.18, me_w))
    if host_voc_m is not None and raw_mute_spans:
        from oneshot_mashup_engine import _find_vocal_breath_valleys as _audit_valleys

        hv_valleys_aud = _audit_valleys(host_voc_m, sr=sr)
        merged_mutes: list[list[float]] = []
        for s_m, e_m, ent_l, ex_l in sorted(raw_mute_spans):
            if merged_mutes and s_m - merged_mutes[-1][1] < 3.0:
                merged_mutes[-1][1] = max(merged_mutes[-1][1], e_m)
                merged_mutes[-1][3] = max(merged_mutes[-1][3], ex_l)
            else:
                merged_mutes.append([s_m, e_m, ent_l, ex_l])
        dur_hv = host_voc_m.size / float(sr)
        for ms_w, me_w, ent_l, ex_l in merged_mutes:
            snap_s = ms_w
            best_sd = float("inf")
            for vs, ve in hv_valleys_aud:
                if ve < ms_w - 0.25 or vs > ent_l:
                    continue
                cand = min(max(ms_w, vs), min(ve, ent_l))
                if abs(cand - ms_w) <= 0.25 and abs(cand - ms_w) < best_sd:
                    best_sd = abs(cand - ms_w)
                    snap_s = cand
            snap_e = me_w
            best_ed = float("inf")
            for vs, ve in hv_valleys_aud:
                if ve < ex_l or vs > me_w + 0.25:
                    continue
                cand = min(max(me_w, max(vs, ex_l)), ve)
                if abs(cand - me_w) <= 0.25 and abs(cand - me_w) < best_ed:
                    best_ed = abs(cand - me_w)
                    snap_e = cand

            for edge_lbl, t_edge in (("start", snap_s), ("release", snap_e)):
                if t_edge <= 0.30 or t_edge >= dur_hv - 0.30:
                    continue
                i0_o = max(0, int(round((t_edge - 0.080) * float(sr))))
                i1_o = min(host_voc_m.size, int(round((t_edge + 0.080) * float(sr))))
                if i1_o > i0_o:
                    e_db = 20.0 * math.log10(float(np.sqrt(np.mean(host_voc_m[i0_o:i1_o] ** 2) + 1e-18)))
                    if e_db > -25.0:
                        violations.append(
                            {
                                "code": "ORPHAN_HOST_CHOP",
                                "severity": "HARD",
                                "edge": edge_lbl,
                                "time_sec": round(t_edge, 3),
                                "host_vocals_rms_db": round(e_db, 2),
                                "detail": f"Host vocal mute {edge_lbl} at {t_edge:.2f}s cuts active speech ({e_db:.1f} dB > -25.0 dB)",
                            }
                        )

    # 2. Signal-only fallback check when no plan_json is passed (audits raw rendered WAV vs host)
    if not events_cfg and mix_m is not None:
        voc_only_m = mix_m - residual_m
        plateaus = _extract_nyasa_plateaus(voc_only_m, sr=sr, t_offset_sec=0.0)
        vivadi_clashes = _check_vivadi_against_bed(
            plateaus, host_bars, res_freqs, res_times, res_mag_full, res_mag_harm, precomputed_grid=precomp_grid, scale_pcs=ev_pcs
        )
        if vivadi_clashes:
            violations.append(
                {
                    "code": "VIVADI_SWARA_CLASH",
                    "event": "rendered_mix",
                    "clashes": vivadi_clashes,
                    "detail": f"Sustained Vivadi clash ({vivadi_clashes[0]['vocal_pc']} vs {vivadi_clashes[0]['bed_pcs']}) at {vivadi_clashes[0]['start_sec']}s",
                }
            )
        # Check >=2 consecutive Alap bars carrying strong added vocal
        consec = 0
        run_bars: list[int] = []
        for b in host_bars:
            if b["is_alap"]:
                s0 = max(0, int(round(b["grid_sam_sec"] * float(sr))))
                s1 = min(voc_only_m.size, int(round(b["end_sec"] * float(sr))))
                if s1 > s0:
                    add_v = mix_m[s0:s1] - master_m[s0:s1]
                    if float(np.sqrt(np.mean(add_v ** 2))) > 0.04:
                        consec += 1
                        run_bars.append(int(b["bar_index"]))
                        if consec >= 2:
                            violations.append(
                                {
                                    "code": "ALAP_VIOLATION",
                                    "event": "rendered_mix",
                                    "bar_indices": list(run_bars),
                                    "detail": f"Added rhythmic vocal across {consec} consecutive Alap bars",
                                }
                            )
                            break
                    else:
                        consec = 0
                        run_bars.clear()
            else:
                consec = 0
                run_bars.clear()

    global_nyasa = (all_nyasa_hits / all_nyasa_total) if all_nyasa_total > 0 else 1.0
    global_vadi = (all_downbeat_cons / all_downbeat_total) if all_downbeat_total > 0 else 1.0
    if all_nyasa_total >= 10 and global_nyasa < 0.75 and not any(v["code"] == "NYASA_SUR_DRIFT" for v in violations):
        violations.append(
            {
                "code": "NYASA_SUR_DRIFT",
                "event": "global",
                "nyasa_scale_hit_rate": round(global_nyasa, 4),
                "detail": f"Global nyasa_scale_hit_rate={global_nyasa:.3f} < 0.75",
            }
        )
    if all_downbeat_total >= 4 and global_vadi < 0.68 and not any(v["code"] == "VADI_SAMVADI_DRIFT" for v in violations):
        violations.append(
            {
                "code": "VADI_SAMVADI_DRIFT",
                "event": "global",
                "vadi_samvadi_downbeat_ratio": round(global_vadi, 4),
                "detail": f"Global vadi_samvadi_downbeat_ratio={global_vadi:.3f} < 0.68",
            }
        )

    if expected_donors:
        ev_names_lower = [str(e.get("name", "")).lower() for e in events_cfg]
        ev_stems_lower = [Path(str(e.get("donor_stem_path", ""))).name.lower() for e in events_cfg]
        for exp_d in expected_donors:
            tok = str(exp_d).strip().lower()
            if not tok:
                continue
            covered = any((tok in en) or (tok in es) for en, es in zip(ev_names_lower, ev_stems_lower))
            if not covered:
                violations.append(
                    {
                        "code": "DONOR_COVERAGE_MISSING",
                        "severity": "HARD",
                        "donor": str(exp_d),
                        "detail": f"Expected donor '{exp_d}' has 0 events in mashup schedule.",
                    }
                )

    passed = len(violations) == 0
    max_sam_err = max((e["sam_phase_error_ms"] for e in event_audits), default=0.0)
    max_drift = max((e["donor_beat_drift_ms"] for e in event_audits), default=0.0)
    score_100 = 100.0
    score_100 -= min(40.0, max_sam_err * 0.25 + max(0.0, max_drift - 15.0) * 0.3)
    score_100 -= max(0.0, (1.0 - global_nyasa) * 50.0)
    score_100 -= max(0.0, (1.0 - global_vadi) * 30.0)
    score_100 -= 25.0 * len(violations)
    score_100 = round(float(np.clip(score_100, 0.0, 100.0)), 2)

    return {
        "passed": passed,
        "score_100": score_100,
        "violations": violations,
        "window_telemetry": {
            "host_bpm": round(host_bpm, 4),
            "host_key": host_analysis["detected_key"],
            "total_bars": len(host_bars),
            "alap_bars": host_analysis["alap_bar_count"],
            "theka_locked_bars": host_analysis["theka_locked_bar_count"],
            "nyasa_scale_hit_rate": round(global_nyasa, 4),
            "vadi_samvadi_downbeat_ratio": round(global_vadi, 4),
            "max_sam_phase_error_ms": round(max_sam_err, 2),
            "max_donor_beat_drift_ms": round(max_drift, 2),
        },
        "event_audits": event_audits,
    }


def _extract_stem_pyin_cached(
    stem_mono: np.ndarray,
    stem_path: Path,
    sr: int,
    cache: RenderCache,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute or load cached pyin (f0, voiced_flag, voiced_prob) for a full donor vocal stem."""
    hop_n = 512
    c_key = config_sha256({"fn": "stem_pyin_v1", "sha": file_sha256(stem_path), "sr": int(sr), "hop": hop_n})

    def _run() -> dict[str, np.ndarray]:
        f0, vf, vp = librosa.pyin(
            stem_mono, fmin=65.0, fmax=980.0, sr=sr, frame_length=2048, hop_length=hop_n, fill_na=np.nan
        )
        return {
            "f0": np.asarray(f0, dtype=np.float64),
            "vf": np.asarray(vf, dtype=np.uint8),
            "vp": np.asarray(vp, dtype=np.float64),
        }

    bundle = cache.get_or_compute_npz(c_key, _run, namespace="sur_taal_pyin")
    return bundle["f0"], bundle["vf"].astype(bool), bundle["vp"]


def _plateaus_from_pyin_slice(
    f0: np.ndarray,
    vf: np.ndarray,
    vp: np.ndarray,
    s0_sec: float,
    s1_sec: float,
    stretch: float,
    shift_st: float,
    scale_lock_strength: float,
    target_pcs: Sequence[int],
    sr: int,
) -> list[dict[str, Any]]:
    """Fast closed-form Nyasa plateau projection from cached stem pyin slice."""
    hop_sec = 512.0 / float(sr)
    i0 = max(0, int(round(s0_sec / hop_sec)))
    i1 = min(f0.size, int(round(s1_sec / hop_sec)))
    if i1 - i0 < 8:
        return []
    f0_s = f0[i0:i1]
    valid = vf[i0:i1] & np.isfinite(f0_s) & (vp[i0:i1] >= 0.60)
    if int(np.sum(valid)) < 8:
        return []

    midi = np.full(f0_s.shape, np.nan, dtype=np.float64)
    midi[valid] = 69.0 + 12.0 * np.log2(f0_s[valid] / 440.0) + float(shift_st)
    if scale_lock_strength > 0.0 and target_pcs:
        s_eff = float(np.clip(scale_lock_strength, 0.0, 1.0))
        for k in np.where(valid)[0]:
            tgt_m = nearest_midi_in_scale(float(midi[k]), target_pcs)
            midi[k] = float(midi[k]) + float(np.clip(s_eff * (tgt_m - float(midi[k])), -1.5, 1.5))

    stationary = np.zeros(f0_s.size, dtype=bool)
    for i in range(f0_s.size):
        if not valid[i]:
            continue
        p_ok = abs(midi[i] - midi[i - 2]) * 100.0 < 20.0 if (i >= 2 and valid[i - 2]) else True
        n_ok = abs(midi[i + 2] - midi[i]) * 100.0 < 20.0 if (i + 2 < f0_s.size and valid[i + 2]) else True
        stationary[i] = p_ok and n_ok

    eff_hop = hop_sec * float(stretch)
    min_frames = max(1, int(math.ceil(0.160 / max(eff_hop, 1e-4))))
    plateaus: list[dict[str, Any]] = []
    run_s: int | None = None
    for i, flag in enumerate(stationary):
        if flag and run_s is None:
            run_s = i
        elif not flag and run_s is not None:
            if i - run_s >= min_frames:
                seg_m = midi[run_s:i]
                med_m = float(np.median(seg_m))
                plateaus.append(
                    {
                        "start_sec": round(run_s * eff_hop, 4),
                        "end_sec": round(i * eff_hop, 4),
                        "duration_sec": round((i - run_s) * eff_hop, 4),
                        "median_midi": round(med_m, 3),
                        "pitch_class": int(round(med_m)) % 12,
                        "frame_midis": seg_m.tolist(),
                        "frame_times": [k * eff_hop for k in range(run_s, i)],
                    }
                )
            run_s = None
    if run_s is not None and (stationary.size - run_s) >= min_frames:
        seg_m = midi[run_s:]
        med_m = float(np.median(seg_m))
        plateaus.append(
            {
                "start_sec": round(run_s * eff_hop, 4),
                "end_sec": round(stationary.size * eff_hop, 4),
                "duration_sec": round((stationary.size - run_s) * eff_hop, 4),
                "median_midi": round(med_m, 3),
                "pitch_class": int(round(med_m)) % 12,
                "frame_midis": seg_m.tolist(),
                "frame_times": [k * eff_hop for k in range(run_s, stationary.size)],
            }
        )
    return plateaus


def _auto_find_host_vocals(host_master_path: Path) -> Path | None:
    stem = host_master_path.stem
    candidates = [
        host_master_path.with_name(f"{stem}_vocals.wav"),
        host_master_path.with_name(f"{stem}_vocals_roformer.wav"),
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _auto_separate_vocals_cached(
    audio_path: Path,
    cache_inst: RenderCache | None = None,
) -> Path | None:
    """Resolve sibling vocal stem or separate via local HTDemucs into `<render-cache>/stems/`."""
    existing = _auto_find_host_vocals(audio_path)
    if existing is not None:
        return existing

    stem_dir = default_cache_dir() / "stems"
    stem_dir.mkdir(parents=True, exist_ok=True)
    cached_voc = stem_dir / f"{file_sha256(audio_path)[:24]}_vocals.wav"
    if cached_voc.exists() and cached_voc.stat().st_size > 4096:
        return cached_voc

    if os.environ.get("CUEDECK_DISABLE_AUTO_SEPARATE") == "1":
        return None

    try:
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except Exception:
        return None

    if not os.environ.get("TORCH_HOME"):
        overdub_home = os.environ.get("CUEDECK_OVERDUB_HOME")
        if not overdub_home:
            if sys.platform == "win32":
                base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
                overdub_home = str(base / "CueDeck" / "neural-overdub")
            elif sys.platform == "darwin":
                overdub_home = str(Path.home() / "Library" / "Application Support" / "CueDeck" / "neural-overdub")
            else:
                overdub_home = str(Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share")) / "CueDeck" / "neural-overdub")
        torch_home = Path(overdub_home) / "models" / "torch"
        if torch_home.exists():
            os.environ["TORCH_HOME"] = str(torch_home)

    audio_s, sr = _load_audio_48k(audio_path, target_sr=ANALYSIS_SR)
    # Check physical kick density first so isolated vocal stems never get re-separated
    _, _, kicks, _ = _detect_low_kick_envelope(to_mono(audio_s), sr)
    if kicks.size < 4:
        return None

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    model = get_model("htdemucs")
    demucs_sr = int(model.samplerate)
    model.to(device)
    model.eval()
    try:
        if sr != demucs_sr:
            frac = Fraction(demucs_sr, sr).limit_denominator(256)
            mix_d = signal.resample_poly(audio_s, frac.numerator, frac.denominator, axis=1)
        else:
            mix_d = audio_s
        mix_t = torch.from_numpy(np.ascontiguousarray(mix_d, dtype=np.float32)).unsqueeze(0).to(device)
        with torch.no_grad():
            stems_t = apply_model(model, mix_t, shifts=1, split=True, overlap=0.25, progress=False)
        voc_idx = model.sources.index("vocals")
        voc_d = stems_t[0, voc_idx].detach().cpu().numpy().astype(np.float64)
    finally:
        if device.type == "cuda":
            model.to("cpu")
            torch.cuda.empty_cache()

    if demucs_sr != ANALYSIS_SR:
        frac_out = Fraction(ANALYSIS_SR, demucs_sr).limit_denominator(256)
        voc_48k = signal.resample_poly(voc_d, frac_out.numerator, frac_out.denominator, axis=1)
    else:
        voc_48k = voc_d
    if voc_48k.shape[1] > audio_s.shape[1]:
        voc_48k = voc_48k[:, : audio_s.shape[1]]
    elif voc_48k.shape[1] < audio_s.shape[1]:
        voc_48k = np.pad(voc_48k, ((0, 0), (0, audio_s.shape[1] - voc_48k.shape[1])))

    tmp_out = stem_dir / f".{cached_voc.name}.{os.getpid()}.tmp.wav"
    sf.write(str(tmp_out), np.ascontiguousarray(voc_48k.T, dtype=np.float32), ANALYSIS_SR, subtype="PCM_24")
    os.replace(tmp_out, cached_voc)
    _ = cache_inst
    return cached_voc


def _build_verified_mashup_single_host(cfg: dict[str, Any], cache_inst: RenderCache) -> dict[str, Any]:
    """Single-host pure-math Bellman DP solver + one-shot renderer + Sur-Taal mathematical audit."""
    h_master = Path(cfg["host_master_path"]).resolve()
    h_voc_raw = cfg.get("host_vocals_path")
    h_voc = Path(h_voc_raw).resolve() if h_voc_raw else _auto_separate_vocals_cached(h_master, cache_inst)
    host_bpm_hint = float(cfg["host_bpm"]) if cfg.get("host_bpm") else None

    host_analysis = analyze_track_sur_taal(h_master, h_voc, bpm_hint=host_bpm_hint, cache=cache_inst)
    host_bars = host_analysis["bars"]
    host_bpm = float(host_analysis["bpm"])
    beat_sec = float(host_analysis["beat_sec"])

    t_key_cfg = cfg.get("target_key")
    if t_key_cfg:
        target_key = (int(t_key_cfg["pc"]) % 12, str(t_key_cfg.get("mode", "minor")).lower())
    else:
        dk = host_analysis["detected_key"]
        target_key = (int(dk["pc"]) % 12, str(dk["mode"]).lower())
    target_pcs = tuple(int(p) % 12 for p in cfg.get("target_scale_pcs", _scale_pcs_for_key(target_key)))

    # Load host residual once for fine Vivadi window scanning
    hm_s, sr = _load_audio_48k(h_master, target_sr=ANALYSIS_SR)
    hm_m = to_mono(hm_s)
    if h_voc is not None and h_voc.exists():
        hv_s, _ = _load_audio_48k(h_voc, target_sr=sr)
        n_h = min(hm_s.shape[1], hv_s.shape[1])
        hm_m = hm_m[:n_h]
        hv_m = to_mono(hv_s[:, :n_h])
        res_m = hm_m - hv_m
    else:
        n_h = hm_s.shape[1]
        hv_m = None
        res_m = hm_m

    hv_valleys_pre: list[tuple[float, float]] = []
    if hv_m is not None:
        from oneshot_mashup_engine import _find_vocal_breath_valleys as _fv_valleys

        hv_valleys_pre = _fv_valleys(hv_m, sr=sr)

    def _hv_160_ok_at(tc_chk: float) -> bool:
        if hv_m is None or tc_chk <= 0.30 or tc_chk >= (n_h / float(sr)) - 0.30:
            return True
        a0_c = max(0, int(round((tc_chk - 0.080) * float(sr))))
        a1_c = min(hv_m.size, int(round((tc_chk + 0.080) * float(sr))))
        if a1_c <= a0_c:
            return True
        return 20.0 * math.log10(float(np.sqrt(np.mean(hv_m[a0_c:a1_c] ** 2) + 1e-18))) <= -25.5

    def _sim_snap_mute_s(ms_raw: float, ent_lim: float) -> float:
        sn = ms_raw
        bd = float("inf")
        for vs_i, ve_i in hv_valleys_pre:
            if ve_i < ms_raw - 0.25 or vs_i > ent_lim:
                continue
            c_i = min(max(ms_raw, vs_i), min(ve_i, ent_lim))
            if abs(c_i - ms_raw) <= 0.25 and abs(c_i - ms_raw) < bd:
                bd = abs(c_i - ms_raw)
                sn = c_i
        return sn

    def _sim_snap_mute_e(me_raw: float, ex_lim: float) -> float:
        sn = me_raw
        bd = float("inf")
        for vs_i, ve_i in hv_valleys_pre:
            if ve_i < ex_lim or vs_i > me_raw + 0.25:
                continue
            c_i = min(max(me_raw, max(vs_i, ex_lim)), ve_i)
            if abs(c_i - me_raw) <= 0.25 and abs(c_i - me_raw) < bd:
                bd = abs(c_i - me_raw)
                sn = c_i
        return sn

    donor_specs = list(cfg.get("donor_specs", []))
    n_donors_req = len(donor_specs)
    is_k3_plus = n_donors_req >= 3

    # Host opening Sthayi protection & continuous vocal paragraph bounds
    n_bars_total = len(host_bars)
    if n_bars_total >= 40:
        default_intro = max(8, 20 - 6 * (n_donors_req - 2)) if is_k3_plus else 20
        min_host_intro_bars = int(cfg.get("min_host_intro_bars", default_intro))
        if hv_m is not None and (not is_k3_plus or cfg.get("min_host_intro_bars") is None):
            # Advance to a >=0.35s host vocal breath valley after the host's first verse
            hop_hv = int(round(0.010 * float(sr)))
            hv_blk = hv_m[: (hv_m.size // hop_hv) * hop_hv].reshape(-1, hop_hv)
            hv_db = 20.0 * np.log10(np.sqrt(np.mean(hv_blk * hv_blk, axis=1) + 1e-18))
            b_lo_i = max(4, default_intro - 4)
            b_hi_i = min(n_bars_total - 1, default_intro + 6)
            t_min_intro = float(host_bars[min(n_bars_total - 1, b_lo_i)]["grid_sam_sec"])
            t_max_intro = float(host_bars[b_hi_i]["grid_sam_sec"])
            i_lo = max(0, int(round(t_min_intro / 0.010)))
            i_hi = min(hv_db.size, int(round(t_max_intro / 0.010)))
            if i_hi - i_lo >= 35:
                quiet = hv_db[i_lo:i_hi] < -30.0
                run_q = 0
                found_t: float | None = None
                for k_q, qf in enumerate(quiet):
                    run_q = (run_q + 1) if qf else 0
                    if run_q >= 35:
                        found_t = (i_lo + k_q) * 0.010
                        break
                if found_t is not None:
                    b_after = sum(1 for hb in host_bars if float(hb["sam_sec"]) < found_t)
                    min_host_intro_bars = max(min_host_intro_bars, b_after)
    else:
        min_host_intro_bars = int(cfg.get("min_host_intro_bars", 1))
    outro_reserve_bars = int(cfg.get("outro_reserve_bars", 4 if is_k3_plus else 6))

    # Re-evaluate bar_out_of_raga_ratio against caller's target_pcs
    target_pcs_set = set(target_pcs)
    for hb_item in host_bars:
        ad_hb = hb_item["adhara_swara"]
        ml_hb = 10.0 ** (np.asarray(ad_hb["mid_chroma_db"], dtype=np.float64) / 10.0)
        mt_hb = float(np.sum(ml_hb))
        or_hb = float(sum(ml_hb[pc] for pc in range(12) if pc not in target_pcs_set) / mt_hb) if mt_hb > 1e-12 else 0.0
        dp_hb = ad_hb.get("mid_peak_pc")
        pr_hb = float(ad_hb.get("mid_harmonic_prominence_db", 0.0))
        mr_hb = float(ad_hb.get("mid_rms_db", -90.0))
        hb_item["target_vivadi_mod_bar"] = bool(
            mr_hb > -28.0
            and pr_hb >= 3.0
            and (or_hb > 0.28 or (dp_hb is not None and int(dp_hb) % 12 not in target_pcs_set))
        )
    res_12k, eff_sr = _downsample_12k(res_m, sr)
    res_freqs, res_times, res_mag_full, res_mag_harm = _compute_stft_features_12k(res_12k, eff_sr)
    precomp_grid = _precompute_strong_mid_grid(
        res_freqs, res_times, res_mag_full, res_mag_harm, float(host_bars[-1]["end_sec"]) if host_bars else 1.0
    )

    # Precompute 12-bin CQT chroma once for fast host-donor harmonic compatibility scoring
    nyq_h = 0.5 * float(sr)
    sos_h = signal.butter(3, [85.0 / nyq_h, min(0.95, 2400.0 / nyq_h)], btype="bandpass", output="sos")
    res_bp = signal.sosfiltfilt(sos_h, res_m).astype(np.float32)
    host_cqt = librosa.feature.chroma_cqt(y=res_bp, sr=sr, hop_length=1024).astype(np.float64)
    cqt_hop_sec = 1024.0 / float(sr)
    ks_maj = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
    ks_min = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)
    maj_set = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1], dtype=np.float64)
    min_set = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0], dtype=np.float64)
    # Full-band harmonic HPCP (90-3200 Hz) across locked bars for 12-shift donor sweep
    locked_only = [hb for hb in host_bars if not hb["is_alap"]] or host_bars
    host_hpcp_full = np.zeros(12, dtype=np.float64)
    for hb in locked_only:
        host_hpcp_full += 10.0 ** (np.asarray(hb["adhara_swara"]["mid_chroma_db"], dtype=np.float64) / 10.0)
    nyq_hp = 0.5 * float(sr)
    sos_90 = signal.butter(3, [90.0 / nyq_hp, min(0.95, 3200.0 / nyq_hp)], btype="bandpass", output="sos")
    res_90_hpcp = np.mean(
        librosa.feature.chroma_cqt(y=signal.sosfiltfilt(sos_90, res_m).astype(np.float32), sr=sr, hop_length=1024),
        axis=1,
    ).astype(np.float64)
    host_hpcp_vec = 0.65 * (host_hpcp_full / max(float(np.sum(host_hpcp_full)), 1e-12)) + 0.35 * (
        res_90_hpcp / max(float(np.sum(res_90_hpcp)), 1e-12)
    )
    h_hpcp_n = host_hpcp_vec / max(float(np.linalg.norm(host_hpcp_vec)), 1e-12)
    h_hpcp_l1 = host_hpcp_vec / max(float(np.sum(host_hpcp_vec)), 1e-12)
    h_hpcp_pk = max(float(np.max(h_hpcp_l1)), 1e-9)
    h_strong = np.clip((h_hpcp_l1 - 0.35 * h_hpcp_pk) / max(0.5 * h_hpcp_pk, 1e-6), 0.0, 1.0)
    h_viv_pen = np.clip(np.roll(h_strong, 1) + np.roll(h_strong, -1) + 0.8 * np.roll(h_strong, 6), 0.0, 1.5)

    candidate_events: list[dict[str, Any]] = []
    donor_refusal_reasons: dict[str, dict[str, Any]] = {}

    def _record_donor_refusal(name: str, code: str, detail: str) -> None:
        if name not in donor_refusal_reasons:
            donor_refusal_reasons[name] = {"donor": name, "code": code, "detail": detail}

    def _global_adhara_sa_shift(
        d_key_tup: tuple[int, str],
        pinned: float | None,
        v_type: str = "pitched_hook",
        is_rap_dom: bool = False,
    ) -> list[float]:
        """Inviolable Adhara-Sa Global Tonic Lock with strict formant-safe bounds by vocal_type."""
        if pinned is not None:
            p_val = float(pinned)
            if is_rap_dom and abs(p_val) > RAP_MAX_PITCH_SHIFT_ST:
                return []
            if (not is_rap_dom) and abs(p_val) > MELODIC_MAX_PITCH_SHIFT_ST:
                return []
            return [p_val]
        rel_shift = float(compute_relative_minor_shift(d_key_tup, target_key))
        while rel_shift < -5.0:
            rel_shift += 12.0
        while rel_shift > 6.0:
            rel_shift -= 12.0
        if is_rap_dom or v_type == "rap_speech":
            return [rel_shift if abs(rel_shift) <= RAP_MAX_PITCH_SHIFT_ST else 0.0]
        max_st = 3.0 if v_type == "mixed" else MELODIC_MAX_PITCH_SHIFT_ST
        # Never silently clip an out-of-range shift (e.g. +6 -> +4) or bypass with 0.0 st;
        # emit valid shifts inside [-max_st, +max_st] so polyphonic chroma/Vivadi gates verify exact fit.
        cands: list[float] = []
        if abs(rel_shift) <= max_st:
            cands.append(rel_shift)
        if 0.0 not in cands:
            cands.append(0.0)
        return cands

    host_non_lead_locked = sum(
        1 for hb in host_bars if (not hb["is_alap"]) and (not hb.get("has_instrumental_lead", False))
    )

    from collision_matrix import _swing_ratio as _cm_swing_ratio
    host_beats_arr_once = np.asarray(host_analysis.get("beats_sec", []), dtype=np.float64)
    host_swing_once = (
        float(_cm_swing_ratio(res_m, sr, host_beats_arr_once))
        if res_m.size >= 4096 and host_beats_arr_once.size >= 3
        else 0.5
    )

    for d_idx, d_spec in enumerate(donor_specs):
        d_name = str(d_spec.get("name", f"donor_{d_idx}"))
        stem_raw = d_spec.get("stem_path") or d_spec.get("track_path")
        if not stem_raw:
            raise ValueError(f"Donor {d_name} missing stem_path/track_path")
        d_path = Path(stem_raw).resolve()
        if not bool(d_spec.get("is_vocal_stem", False)):
            auto_d_voc = _auto_separate_vocals_cached(d_path, cache_inst)
            if auto_d_voc is not None:
                d_path = auto_d_voc
        d_bpm_hint = float(d_spec["bpm"]) if d_spec.get("bpm") else None
        d_analysis = analyze_track_sur_taal(d_path, bpm_hint=d_bpm_hint, is_vocal_stem=True, cache=cache_inst)
        # Auto-classify Choir / Melodic / Mixed / Rap unless caller explicitly sets role or is_rap_or_unpitched
        role_forced = str(d_spec.get("role", "")).strip().lower()
        v_prof = d_analysis.get("vocal_profile")
        if "is_rap_or_unpitched" in d_spec:
            is_rap = bool(d_spec["is_rap_or_unpitched"])
            v_type = "rap_speech" if is_rap else str(d_analysis.get("vocal_type", "pitched_hook"))
        elif role_forced == "rap":
            is_rap = True
            v_type = "rap_speech"
        elif role_forced in ("sung", "choir", "pitched", "pitched_hook", "mixed"):
            is_rap = False
            v_type = "choir" if role_forced == "choir" else ("mixed" if role_forced == "mixed" else "pitched_hook")
        else:
            v_type = str(d_analysis.get("vocal_type", "pitched_hook"))
            is_rap = _is_rap_dominant(v_type, v_prof)

        d_bpm = float(d_bpm_hint or d_analysis.get("vocal_bpm") or d_analysis["bpm"])
        stretch = d_bpm / max(host_bpm, 40.0)
        tempo_ratio = host_bpm / max(d_bpm, 40.0)
        if is_rap:
            if not (RAP_STRETCH_MIN <= tempo_ratio <= RAP_STRETCH_MAX):
                _record_donor_refusal(
                    d_name,
                    "RAP_STRETCH_EXCEEDED",
                    f"{d_name} ({v_type}, {d_bpm:.1f} BPM) tempo_ratio={tempo_ratio:.3f} vs host {host_bpm:.1f} BPM outside [{RAP_STRETCH_MIN}, {RAP_STRETCH_MAX}]",
                )
                continue
        else:
            if not (MELODIC_STRETCH_MIN <= tempo_ratio <= MELODIC_STRETCH_MAX):
                _record_donor_refusal(
                    d_name,
                    "MELODIC_STRETCH_EXCEEDED",
                    f"{d_name} ({v_type}, {d_bpm:.1f} BPM) tempo_ratio={tempo_ratio:.3f} vs host {host_bpm:.1f} BPM outside [{MELODIC_STRETCH_MIN}, {MELODIC_STRETCH_MAX}]",
                )
                continue
        if host_non_lead_locked < 2:
            _record_donor_refusal(
                d_name,
                "INSTRUMENTAL_LEAD_COLLISION",
                f"Host lacks >=2 non-lead Theka-locked bars ({host_non_lead_locked} available)",
            )
            continue

        phrases = list(d_analysis.get("vocal_phrases", []))
        # Allow explicit seed phrases if caller supplied curated clean cuts
        for ex in d_spec.get("seed_phrases", []):
            phrases.append(ex)

        # SWARA_SAHITYA_DENSITY: prefer articulated lyric phrases (syllable_rate_hz >= 1.35) over wordless vocalise
        pref_start = d_spec.get("preferred_slice_start_sec")
        pref_bars = d_spec.get("preferred_body_bars")
        has_sahitya_strict = (not is_rap) and any(
            float(p.get("syllable_rate_hz", 0.0)) >= 1.35 and float(p.get("mfcc_articulation", 0.0)) >= 0.9
            for p in phrases
        )
        has_sahitya_rate = (not is_rap) and any(float(p.get("syllable_rate_hz", 0.0)) >= 1.35 for p in phrases)
        sahitya_phrases = [
            p for p in phrases
            if (not has_sahitya_rate)
            or (
                float(p.get("syllable_rate_hz", 0.0)) >= 1.35
                and ((not has_sahitya_strict) or float(p.get("mfcc_articulation", 0.0)) >= 0.9)
            )
        ]
        if not sahitya_phrases:
            sahitya_phrases = list(phrases)
        has_macro_phrases = any(int(p.get("body_bars", 0)) >= 4 for p in sahitya_phrases)
        sorted_p = sorted(
            sahitya_phrases,
            key=lambda p: (
                0 if (pref_start is not None and abs(float(p["slice_start_sec"]) - float(pref_start)) < 1.0) else 1,
                0 if (pref_bars is not None and int(p.get("body_bars", 0)) == int(pref_bars)) else 1,
                -float(p.get("active_ratio", 0.5)),
                abs(min(4.0, float(p.get("syllable_rate_hz", 0.0))) - 3.3),
                abs(float(p.get("raw_body_bars", 0.0)) - float(p.get("body_bars", 0))),
            ),
        )
        ranked_phrases: list[dict[str, Any]] = []
        bar_quotas = ((8, 16), (12, 6), (16, 4), (4, 14))
        for q_bars, q_lim in bar_quotas:
            q_cnt = 0
            q_starts: list[float] = []
            for p in sorted_p:
                if int(p.get("body_bars", 0)) != q_bars:
                    continue
                s_cur = float(p["slice_start_sec"])
                if any(abs(s_cur - prev_s) < 5.0 for prev_s in q_starts):
                    continue
                ranked_phrases.append(p)
                q_starts.append(s_cur)
                q_cnt += 1
                if q_cnt >= q_lim:
                    break
        if not has_macro_phrases:
            for p in sorted_p:
                if p not in ranked_phrases:
                    ranked_phrases.append(p)
                if len(ranked_phrases) >= 16:
                    break

        d_stem_s, _ = _load_audio_48k(d_path, target_sr=sr)
        d_stem_m = to_mono(d_stem_s)
        # Lead-Vocal Foreground Level & Continuity Gate (eliminates quiet -35 dB outro whispers & half-silent ad-libs)
        hop_fg = max(1, int(round(0.050 * float(sr))))
        blks_fg = d_stem_m[: (d_stem_m.size // hop_fg) * hop_fg].reshape(-1, hop_fg) if d_stem_m.size >= hop_fg else d_stem_m[None, :]
        db50_fg = 20.0 * np.log10(np.sqrt(np.mean(blks_fg * blks_fg, axis=1) + 1e-18))
        act_fg = db50_fg[db50_fg > -50.0]
        stem_lead_p90_db = float(np.percentile(act_fg, 90)) if act_fg.size >= 8 else -20.0
        fg_filtered: list[dict[str, Any]] = []
        for phr_c in sorted_p:
            i0_fg = max(0, int(float(phr_c["slice_start_sec"]) / 0.050))
            i1_fg = min(db50_fg.size, int(float(phr_c["slice_end_sec"]) / 0.050))
            sub_fg = db50_fg[i0_fg:i1_fg]
            if sub_fg.size < 4:
                continue
            mid_fg = sub_fg.size // 2
            dc_fg = float(np.mean(sub_fg >= stem_lead_p90_db - 16.0))
            dc1_fg = float(np.mean(sub_fg[:mid_fg] >= stem_lead_p90_db - 16.0))
            dc2_fg = float(np.mean(sub_fg[mid_fg:] >= stem_lead_p90_db - 16.0))
            act_sub_fg = sub_fg[sub_fg > -50.0]
            med_act_fg = float(np.median(act_sub_fg)) if act_sub_fg.size > 0 else -90.0
            if med_act_fg >= (stem_lead_p90_db - 10.0) and dc_fg >= 0.48 and dc1_fg >= 0.35 and dc2_fg >= 0.35:
                fg_filtered.append(phr_c)
        if fg_filtered:
            ranked_phrases = []
            for q_bars, q_lim in bar_quotas:
                q_cnt = 0
                q_starts = []
                for p in fg_filtered:
                    if int(p.get("body_bars", 0)) != q_bars:
                        continue
                    s_cur = float(p["slice_start_sec"])
                    if any(abs(s_cur - prev_s) < 5.0 for prev_s in q_starts):
                        continue
                    ranked_phrases.append(p)
                    q_starts.append(s_cur)
                    q_cnt += 1
                    if q_cnt >= q_lim:
                        break
            if not ranked_phrases:
                ranked_phrases = fg_filtered[:16]
        stem_f0, stem_vf, stem_vp = (
            (np.empty(0), np.empty(0, dtype=bool), np.empty(0))
            if is_rap
            else _extract_stem_pyin_cached(d_stem_m, d_path, sr=sr, cache=cache_inst)
        )

        def _raw_edge_db(t_c: float, is_start: bool) -> float:
            a = max(0, int(round((t_c - (0.035 if is_start else 0.005)) * float(sr))))
            b = min(d_stem_m.size, int(round((t_c + (0.005 if is_start else 0.035)) * float(sr))))
            if b <= a:
                return -90.0
            return 20.0 * math.log10(float(np.sqrt(np.mean(d_stem_m[a:b] ** 2) + 1e-18)))

        d_key_global = (int(d_analysis["detected_key"]["pc"]) % 12, str(d_analysis["detected_key"]["mode"]))
        pinned_shift = float(d_spec["pitch_shift_semitones"]) if d_spec.get("pitch_shift_semitones") is not None else None
        donor_shifts = _global_adhara_sa_shift(d_key_global, pinned_shift, v_type=v_type, is_rap_dom=is_rap)
        if not donor_shifts:
            _record_donor_refusal(
                d_name,
                "RAP_STRETCH_EXCEEDED" if is_rap else "CHOIR_VIVADI_KEY_CLASH",
                f"{d_name} pitch shift {pinned_shift}st exceeds safe bounds",
            )
            continue

        for p_idx, phr in enumerate(ranked_phrases):
            s0 = float(phr["slice_start_sec"])
            s1 = float(phr["slice_end_sec"])
            dur_s = float(phr.get("slice_duration_sec", s1 - s0))
            mukhra = float(phr.get("mukhra_offset_sec", 0.0))
            body_bars = int(phr.get("body_bars", max(2, round((dur_s - mukhra) * stretch / (4.0 * beat_sec)))))
            if body_bars < 2:
                continue

            edge_db = max(_raw_edge_db(s0, True), _raw_edge_db(s1, False))
            med_v_db = float(phr.get("median_voiced_rms_db", -24.0))
            if edge_db > -26.0 and edge_db > med_v_db - 14.0:
                continue
            # Musical polish: reject whispered/ultra-quiet intros (< -26 dBFS) that sink window LUFS
            if med_v_db < -26.0:
                continue

            # Pre-check interior syllable onset drift against uniform 16th-note grid (<= 45.0 ms)
            s_i0 = max(0, int(round(s0 * float(sr))))
            s_i1 = min(d_stem_m.size, int(round(s1 * float(sr))))
            seg_m = d_stem_m[s_i0:s_i1]
            if seg_m.size >= 2048:
                o_e = librosa.onset.onset_strength(y=seg_m.astype(np.float32), sr=sr, hop_length=512)
                o_f = librosa.onset.onset_detect(onset_envelope=o_e, sr=sr, hop_length=512, units="frames")
                d_ons = librosa.frames_to_time(o_f, sr=sr, hop_length=512) * stretch
                if d_ons.size >= 4:
                    q_b = 0.25 * beat_sec
                    rel_ons = d_ons - (mukhra * stretch)
                    errs_ms = np.abs(rel_ons - np.round(rel_ons / q_b) * q_b) * 1000.0
                    if float(np.median(errs_ms)) > 55.0:
                        continue

            if v_type == "rap_speech":
                lock_str = 0.0
            elif v_type == "choir":
                lock_str = min(0.35, float(d_spec.get("scale_lock_strength", 0.30)))
            elif v_type == "mixed":
                lock_str = min(0.45, float(d_spec.get("scale_lock_strength", 0.40)))
            else:
                lock_str = float(d_spec.get("scale_lock_strength", 0.75))

            # Pre-check HPSS percussion bleed ONCE per phrase (outside shift_st & bar loops)
            slice_bleed = (
                _compute_stem_percussion_bleed(seg_m, sr=sr, is_rap_stem=is_rap)
                if seg_m.size >= 4096
                else {"percussive_bleed_ratio": 0.0, "is_bleeding_clash": False}
            )
            has_heavy_bleed = float(slice_bleed["percussive_bleed_ratio"]) > STEM_BLEED_MAX_RATIO
            if has_heavy_bleed:
                if bool(slice_bleed["is_bleeding_clash"]):
                    _record_donor_refusal(
                        d_name,
                        "STEM_PERCUSSION_BLEED",
                        f"{d_name} percussion bleed={slice_bleed['percussive_bleed_ratio']:.2f} > {STEM_BLEED_MAX_RATIO} with swing mismatch={slice_bleed.get('swing_mismatch', 0.0):.3f}",
                    )
                    continue
                warped_chk = (
                    pitch_shift_time_stretch_cpu(np.stack([seg_m, seg_m], axis=0), 0.0, stretch, sr=sr)[0]
                    if abs(stretch - 1.0) >= 1e-3
                    else seg_m
                )
                warped_dur_c = warped_chk.size / float(sr)
                first_b = (mukhra * stretch) % beat_sec
                n_b_chk = max(0, int(math.floor((warped_dur_c - first_b) / beat_sec)) + 1)
                local_beats = first_b + np.arange(n_b_chk, dtype=np.float64) * beat_sec
                bleed_win = _compute_stem_percussion_bleed(
                    warped_chk,
                    sr=sr,
                    host_beat_times=local_beats if local_beats.size >= 3 else None,
                    host_swing_override=host_swing_once,
                    is_rap_stem=is_rap,
                )
                if bleed_win["is_bleeding_clash"]:
                    _record_donor_refusal(
                        d_name,
                        "STEM_PERCUSSION_BLEED",
                        f"{d_name} bleed={bleed_win['percussive_bleed_ratio']:.2f}, G={bleed_win['groove_corr']:.2f}, swing_delta={bleed_win['swing_mismatch']:.3f}",
                    )
                    continue

            # Compute unshifted polyphonic chroma ONCE per phrase (roll O(1) per shift_st)
            base_poly_c = (
                _compute_polyphonic_chroma_stats(seg_m, sr=sr, shift_st=0.0, scale_lock_strength=0.0, target_pcs=None)
                if (not is_rap and seg_m.size >= 2048)
                else None
            )

            for shift_st in donor_shifts:
                plateaus = (
                    []
                    if is_rap
                    else _plateaus_from_pyin_slice(
                        stem_f0, stem_vf, stem_vp, s0, s1, stretch, shift_st, lock_str, target_pcs, sr
                    )
                )
                voiced_pitch_ratio = 0.0
                if not is_rap and stem_f0.size > 0:
                    hop_p = 512.0 / float(sr)
                    pi0 = max(0, int(round(s0 / hop_p)))
                    pi1 = min(stem_f0.size, int(round(s1 / hop_p)))
                    v_sub = stem_vf[pi0:pi1] & np.isfinite(stem_f0[pi0:pi1]) & (stem_vp[pi0:pi1] >= 0.55)
                    voiced_pitch_ratio = float(np.sum(v_sub)) / float(max(1, pi1 - pi0))
                    if int(np.sum(v_sub)) >= 4:
                        m_vals = 69.0 + 12.0 * np.log2(stem_f0[pi0:pi1][v_sub] / 440.0) + float(shift_st)
                        if lock_str > 0.0 and target_pcs:
                            m_vals = np.array([m + float(np.clip(lock_str * (nearest_midi_in_scale(float(m), target_pcs) - m), -1.5, 1.5)) for m in m_vals])
                        d_pcs_hist = np.bincount(np.round(m_vals).astype(int) % 12, minlength=12).astype(np.float64)
                    else:
                        d_pcs_hist = np.ones(12, dtype=np.float64)
                else:
                    d_pcs_hist = np.ones(12, dtype=np.float64)

                ny_tot, ny_hit = 0, 0
                for pl in plateaus:
                    for mv in pl["frame_midis"]:
                        ny_tot += 1
                        if abs(mv - nearest_midi_in_scale(mv, target_pcs)) * 100.0 <= 45.0:
                            ny_hit += 1
                if (not is_rap) and ny_tot >= 10 and (ny_hit / ny_tot) < NYASA_MIN_SCALE_HIT_RATE:
                    _record_donor_refusal(
                        d_name,
                        "CHOIR_VIVADI_KEY_CLASH",
                        f"{d_name} monophonic nyasa_scale_hit_rate={ny_hit/max(1,ny_tot):.3f} < {NYASA_MIN_SCALE_HIT_RATE}",
                    )
                    continue

                # Polyphonic chroma check closes the 0.0 st choir loophole even when monophonic pyin < 10 frames
                if base_poly_c is not None:
                    c_arr = np.roll(np.asarray(base_poly_c["chroma_12"], dtype=np.float64), int(round(float(shift_st))))
                    if lock_str > 0.0 and target_pcs:
                        t_set_p = {int(p) % 12 for p in target_pcs}
                        s_eff_p = float(np.clip(lock_str, 0.0, 1.0)) * 0.45
                        adj_p = c_arr.copy()
                        for pc_i in range(12):
                            if pc_i not in t_set_p and adj_p[pc_i] > 0.0:
                                np_i = min(t_set_p, key=lambda tp: min((tp - pc_i) % 12, (pc_i - tp) % 12))
                                mv_i = adj_p[pc_i] * s_eff_p
                                adj_p[pc_i] -= mv_i
                                adj_p[np_i] += mv_i
                        c_arr = adj_p / max(float(np.sum(adj_p)), 1e-12)
                    t_set_p = {int(p) % 12 for p in target_pcs} if target_pcs else set(range(12))
                    poly_nyasa = float(sum(c_arr[p] for p in t_set_p))
                    dom_pc_p = int(np.argmax(c_arr))
                    dom_val_p = float(c_arr[dom_pc_p])
                    poly_active = [
                        p for p in range(12)
                        if c_arr[p] >= (max(0.08, 0.22 * dom_val_p) if ((p - dom_pc_p) % 12 in (1, 11)) else 0.08)
                    ]
                    poly_offend = [p for p in poly_active if p not in t_set_p]
                    poly_c = {
                        "chroma_12": c_arr.tolist(),
                        "nyasa_scale_hit_rate": round(poly_nyasa, 4),
                        "dominant_pc": int(np.argmax(c_arr)),
                        "active_pcs": poly_active,
                        "offending_pcs": poly_offend,
                    }
                    if float(poly_c["nyasa_scale_hit_rate"]) < NYASA_MIN_SCALE_HIT_RATE:
                        _record_donor_refusal(
                            d_name,
                            "CHOIR_VIVADI_KEY_CLASH",
                            f"{d_name} polyphonic nyasa_scale_hit_rate={poly_c['nyasa_scale_hit_rate']:.3f} < {NYASA_MIN_SCALE_HIT_RATE} at shift={shift_st:+.1f}st (offending={poly_c['offending_pcs']})",
                        )
                        continue
                    # Symbolic VIV-001/002 guard against host target_key at applied shift (no silent Adhara-Sa bypass)
                    d_w_poly = {i: float(poly_c["chroma_12"][i]) for i in range(12)}
                    d_ton_proj = int(target_key[0]) if poly_c["nyasa_scale_hit_rate"] >= NYASA_MIN_SCALE_HIT_RATE else int(poly_c["dominant_pc"])
                    d_raga_poly = match_raga(d_w_poly, d_ton_proj, ALL_RAGAS)["best_raga"]
                    h_raga_tgt = RAGA_ASAVARI if str(target_key[1]) == "minor" else RAGA_YAMAN
                    sym_poly_errs = check_mashup_grammar(
                        host_raga=h_raga_tgt,
                        host_tala=ALL_TALAS[0],
                        donor_raga=d_raga_poly,
                        donor_tala=ALL_TALAS[0],
                        donor_enters_at_beat=1,
                        host_tonic_pc=int(target_key[0]),
                        donor_tonic_pc=d_ton_proj,
                        allow_adhara_sa_search=False,
                    )
                    active_set = {int(p) % 12 for p in poly_c["active_pcs"]}
                    if any(
                        sv.severity == "HARD"
                        and (
                            (sv.rule_id == "VIV-001" and (not active_set or bool(set(sv.evidence.get("offending_pcs", [])) & active_set)))
                            or (sv.rule_id == "VIV-002" and len(active_set) >= 4)
                        )
                        for sv in sym_poly_errs
                    ):
                        _record_donor_refusal(
                            d_name,
                            "CHOIR_VIVADI_KEY_CLASH",
                            f"{d_name} symbolic Vivadi clash at shift={shift_st:+.1f}st",
                        )
                        continue

                for b_start in range(max(1, min_host_intro_bars), max(1, len(host_bars) - body_bars + 1)):
                    b_end = b_start + body_bars
                    if b_end > len(host_bars):
                        break
                    if len(host_bars) >= 48 and b_end > len(host_bars) - outro_reserve_bars:
                        continue
                    sam_t = float(host_bars[b_start]["sam_sec"])
                    entry_t = sam_t - mukhra * stretch
                    end_t = entry_t + dur_s * stretch
                    if entry_t < 1.0 or end_t > (n_h / float(sr)) - 1.5:
                        continue

                    # Check bars overlapped >= 35% of a bar by [entry_t, end_t] (allows 0.5 s pre-Sam mukhra into Sam bar)
                    span_bars = host_bars[b_start:b_end]
                    ov_bars = [
                        hb for hb in host_bars
                        if min(end_t, float(hb["end_sec"])) - max(entry_t, float(hb["grid_sam_sec"]))
                        >= 0.35 * (float(hb["end_sec"]) - float(hb["grid_sam_sec"]))
                    ]
                    if not ov_bars:
                        ov_bars = span_bars
                    # Skip immediate 0-kick Alap -> Drop seams (triggers momentary_lufs_jump > 3.0 at entry)
                    if b_start >= 1 and host_bars[b_start - 1]["is_alap"] and int(host_bars[b_start - 1].get("n_low_kicks", 0)) < 2:
                        continue
                    pre_bar_is_alap = bool(b_start >= 1 and host_bars[b_start - 1]["is_alap"])
                    # Allow at most 1 edge bar with is_alap if it has >=2 physical kicks (never >=2 consec or 0-kick bars)
                    alap_ov = [hb for hb in ov_bars if hb["is_alap"]]
                    if len(alap_ov) > 1 or any(int(hb.get("n_low_kicks", 0)) < 2 for hb in alap_ov):
                        continue
                    if any(hb.get("target_vivadi_mod_bar", False) for hb in ov_bars):
                        continue
                    if any(hb.get("has_instrumental_lead", False) for hb in ov_bars):
                        _record_donor_refusal(
                            d_name,
                            "INSTRUMENTAL_LEAD_COLLISION",
                            f"{d_name} overlaps foreground 850-3,800 Hz instrumental lead solo",
                        )
                        continue

                    # Host Sentence-Boundary (Virama) Law & tail collision check when host vocals stem exists
                    tail_pad_needed = False
                    virama_bonus = 0.0
                    if hv_m is not None:
                        def _hv_rms_db(tc: float, lo_o: float, hi_o: float) -> float:
                            a0 = max(0, int(round((tc + lo_o) * float(sr))))
                            a1 = min(hv_m.size, int(round((tc + hi_o) * float(sr))))
                            return 20.0 * math.log10(float(np.sqrt(np.mean(hv_m[a0:a1] ** 2) + 1e-18))) if a1 > a0 else -90.0

                        def _hv_max_50ms_db(tc: float, lo_o: float, hi_o: float) -> float:
                            a0 = max(0, int(round((tc + lo_o) * float(sr))))
                            a1 = min(hv_m.size, int(round((tc + hi_o) * float(sr))))
                            win = max(1, int(round(0.050 * float(sr))))
                            if a1 - a0 < win:
                                return _hv_rms_db(tc, lo_o, hi_o)
                            blks = hv_m[a0 : a0 + ((a1 - a0) // win) * win].reshape(-1, win)
                            return float(np.max(20.0 * np.log10(np.sqrt(np.mean(blks * blks, axis=1) + 1e-18))))

                        hv_start_db = _hv_rms_db(entry_t, -0.12, 0.12)
                        hv_end_db = _hv_rms_db(end_t, -0.25, 0.15)
                        tail_pad_needed = hv_end_db > -26.0

                        hv_entry_win_max = _hv_max_50ms_db(entry_t, -0.25, 0.15)
                        hv_end_win_max = _hv_max_50ms_db(end_t, -0.15, 0.25)
                        if hv_entry_win_max > -26.0:
                            virama_bonus -= 16.0
                            # Extra penalty for cutting an orphaned host vocal phrase that just started after a gap
                            pre_quiet_db = _hv_rms_db(entry_t, -4.5, -2.5)
                            pre_active_db = _hv_rms_db(entry_t, -2.2, -0.25)
                            if pre_quiet_db < -30.0 and pre_active_db > -26.0:
                                virama_bonus -= 12.0
                            # Penalize entering mid-verse when no clean host breath valley exists within 6.5 s
                            if hv_m is not None:
                                has_near_v = any((entry_t - 6.5) <= vv[1] and vv[0] < (entry_t - 0.10) for vv in hv_valleys_pre)
                                if not has_near_v:
                                    virama_bonus -= 18.0
                        else:
                            virama_bonus += 10.0
                        if hv_end_win_max > -26.0:
                            virama_bonus -= 14.0
                        else:
                            virama_bonus += 8.0

                        # Hard ORPHAN_HOST_CHOP feasibility guard: match audit's exact merged start & release snaps
                        ms_base = max(0.0, entry_t - 0.18)
                        ok_start = _hv_160_ok_at(_sim_snap_mute_s(ms_base, entry_t)) or any(
                            _hv_160_ok_at(
                                _sim_snap_mute_s(
                                    max(0.0, max(vv[0] + 0.05, min(vv[1] - 0.08, 0.5 * (vv[0] + vv[1])))),
                                    entry_t,
                                )
                            )
                            for vv in hv_valleys_pre
                            if (entry_t - 12.5) <= vv[1]
                            and vv[0] < (entry_t - 0.10)
                            and max(0.0, max(vv[0] + 0.05, min(vv[1] - 0.08, 0.5 * (vv[0] + vv[1])))) < ms_base
                        )
                        me_base = end_t + 0.06
                        ok_end = _hv_160_ok_at(_sim_snap_mute_e(me_base, end_t)) or any(
                            _hv_160_ok_at(
                                _sim_snap_mute_e(
                                    max(vv[0] + 0.05, min(vv[1] - 0.05, 0.5 * (vv[0] + vv[1]))),
                                    end_t,
                                )
                            )
                            for vv in hv_valleys_pre
                            if vv[1] > (end_t + 0.05)
                            and vv[0] <= (end_t + 7.5)
                            and max(vv[0] + 0.05, min(vv[1] - 0.05, 0.5 * (vv[0] + vv[1]))) >= me_base
                        )
                        if not (ok_start and ok_end):
                            continue

                    shifted_plateaus = [
                        {**pl, "start_sec": pl["start_sec"] + entry_t, "end_sec": pl["end_sec"] + entry_t}
                        for pl in plateaus
                    ]
                    clashes = _check_vivadi_against_bed(
                        shifted_plateaus, host_bars, res_freqs, res_times, res_mag_full, res_mag_harm, precomputed_grid=precomp_grid, scale_pcs=target_pcs
                    )
                    if clashes:
                        continue

                    db_tot, db_cons = 0, 0
                    if not is_rap and shifted_plateaus:
                        tal_arr = np.sort(
                            np.concatenate(
                                [np.asarray([float(b["sam_sec"]), float(b["beats_sec"][2])]) for b in span_bars]
                            )
                        )
                        for pl, sh_pl in zip(plateaus, shifted_plateaus):
                            for mv, ft in zip(pl["frame_midis"], [t + entry_t for t in pl["frame_times"]]):
                                if float(np.min(np.abs(tal_arr - ft))) <= 0.150:
                                    db_tot += 1
                                    bar_at_t = min(
                                        span_bars,
                                        key=lambda b: 0.0 if b["grid_sam_sec"] <= ft < b["end_sec"] else min(abs(ft - b["grid_sam_sec"]), abs(ft - b["end_sec"])),
                                    )
                                    rpc = bar_at_t["adhara_swara"]["bass_root_pc"]
                                    if rpc is None:
                                        rpc = target_key[0]
                                    pc_v = int(round(mv)) % 12
                                    ok_v = ((pc_v - int(rpc)) % 12) in CONSONANT_INTERVALS
                                    if not ok_v and int(rpc) != int(target_key[0]):
                                        ok_v = ((pc_v - int(target_key[0])) % 12) in CONSONANT_INTERVALS
                                    if ok_v:
                                        db_cons += 1
                    if (not is_rap) and db_tot >= 4 and (db_cons / db_tot) < 0.68:
                        continue

                    if not is_rap and shifted_plateaus:
                        loc_agg_b = np.zeros(12, dtype=np.float64)
                        for sb_item in span_bars:
                            loc_agg_b += 10.0 ** (np.asarray(sb_item["adhara_swara"]["mid_chroma_db"], dtype=np.float64) / 10.0)
                        ls_b = float(np.sum(loc_agg_b))
                        lw_b = {i: float(loc_agg_b[i] / ls_b) for i in range(12)} if ls_b > 1e-12 else {i: 1.0 / 12.0 for i in range(12)}
                        loc_h_raga = match_raga(lw_b, int(target_key[0]), ALL_RAGAS)["best_raga"]
                        if loc_h_raga.name == "Bhairavi" and lw_b.get((int(target_key[0]) + 1) % 12, 0.0) < 0.08:
                            loc_h_raga = RAGA_ASAVARI
                        dw_b = np.zeros(12, dtype=np.float64)
                        for pl_b in shifted_plateaus:
                            dw_b[int(pl_b["pitch_class"]) % 12] += float(pl_b["duration_sec"])
                        dws_b = float(np.sum(dw_b))
                        dw_dict = {i: float(dw_b[i] / dws_b) for i in range(12)} if dws_b > 1e-12 else {i: 1.0 / 12.0 for i in range(12)}
                        loc_d_raga = match_raga(dw_dict, int(target_key[0]), ALL_RAGAS)["best_raga"]
                        sym_tala_obj = ALL_TALAS[0]
                        sym_errs = check_mashup_grammar(
                            host_raga=loc_h_raga,
                            host_tala=sym_tala_obj,
                            donor_raga=loc_d_raga,
                            donor_tala=sym_tala_obj,
                            donor_enters_at_beat=1,
                            host_tonic_pc=int(target_key[0]),
                            donor_tonic_pc=int(target_key[0]),
                        )
                        sung_pcs_b = {int(pl_b["pitch_class"]) % 12 for pl_b in shifted_plateaus}
                        hard_sym = [
                            sv for sv in sym_errs
                            if sv.severity == "HARD"
                            and not (sv.rule_id == "VIV-001" and not (set(sv.evidence.get("offending_pcs", [])) & sung_pcs_b))
                        ]
                        if hard_sym:
                            continue

                    h_compat = 1.0
                    if not is_rap and float(np.linalg.norm(d_pcs_hist)) > 1e-9:
                        c0 = max(0, int(round(entry_t / cqt_hop_sec)))
                        c1 = min(host_cqt.shape[1], max(c0 + 4, int(round(end_t / cqt_hop_sec))))
                        h12 = host_cqt[:, c0:c1].mean(axis=1)
                        hn = float(np.linalg.norm(h12))
                        dn = float(np.linalg.norm(d_pcs_hist))
                        if hn > 1e-9:
                            h12_n = h12 / hn
                            d12_n = d_pcs_hist / dn
                            d_l1 = d_pcs_hist / max(float(np.sum(d_pcs_hist)), 1e-12)
                            best_r, best_msk = -1e9, min_set
                            for pc_k in range(12):
                                for tmpl_k, msk_k in ((ks_maj, maj_set), (ks_min, min_set)):
                                    r_k = float(np.corrcoef(h12_n, np.roll(tmpl_k, pc_k))[0, 1])
                                    if np.isfinite(r_k) and r_k > best_r:
                                        best_r, best_msk = r_k, np.roll(msk_k, pc_k)
                            h_pk = max(float(np.max(h12_n)), 1e-9)
                            in_sc = float(np.sum(d_l1 * np.maximum(best_msk, 0.0)))
                            cos_r = float(np.dot(h12_n, d12_n))
                            h_top = np.clip((h12_n - 0.35 * h_pk) / max(0.5 * h_pk, 1e-6), 0.0, 1.0)
                            adj_cl = (np.roll(h_top, 1) + np.roll(h_top, -1)) * np.maximum(0.0, 1.0 - 2.0 * h_top)
                            cl_pen = float(np.sum(d_l1 * np.clip(adj_cl, 0.0, 1.0)))
                            h_compat = 0.62 * in_sc + 0.38 * cos_r - 0.55 * (1.0 - in_sc) - 0.25 * cl_pen
                            if h_compat < 0.50:
                                continue

                    mean_theka = float(np.mean([hb["theka_lock"] for hb in span_bars]))
                    mean_mid_rms_db = float(np.mean([float(hb["adhara_swara"].get("mid_rms_db", -24.0)) for hb in span_bars]))
                    base_gain_db = float(d_spec.get("gain_db", -1.0))
                    if mean_mid_rms_db > -20.5:
                        # Foreground intelligibility SNR target: +3.5 dB above mid-band residual energy (dense drop synths)
                        snr_gain = float(np.clip((mean_mid_rms_db + 3.5) - med_v_db, max(base_gain_db, 1.5), 3.0))
                    else:
                        snr_gain = base_gain_db
                    ny_rate = (ny_hit / ny_tot) if ny_tot > 0 else 1.0
                    vd_rate = (db_cons / db_tot) if db_tot > 0 else 1.0
                    syll_hz = float(phr.get("syllable_rate_hz", 0.0))
                    mfcc_art_v = float(phr.get("mfcc_articulation", 0.0))
                    act_r_v = float(phr.get("active_ratio", 0.5))
                    # Flat Sahitya pass plateau (>= 1.35 Hz, capped at 3.5 Hz) + melodic Swara sustain reward
                    sahitya_bonus = (
                        2.5 * min(3.5, syll_hz)
                        + 0.5 * min(4.0, mfcc_art_v)
                        + 8.0 * max(0.0, act_r_v - 0.55)
                        + (0.0 if is_rap else (42.0 * voiced_pitch_ratio + 2.0 * min(12, len(plateaus))))
                    )
                    # Macro-phrasing reward: strongly favor 8..16 bar spotlights over 4-bar micro-chops
                    macro_bonus = (3.0 * float(body_bars) + 16.0) if (8 <= body_bars <= 16) else (0.0 if body_bars >= 4 else -18.0)
                    intro_bonus = 4.0 if entry_t >= 34.0 else 0.0
                    tail_pen = -3.5 if tail_pad_needed else 0.0
                    score = (
                        body_bars * (2.5 + 1.5 * mean_theka + 1.5 * ny_rate + 1.0 * vd_rate)
                        + h_compat * 8.0
                        + macro_bonus
                        + sahitya_bonus
                        + virama_bonus
                        + intro_bonus
                        + tail_pen
                        - 6.0
                    )
                    if pref_start is not None and abs(s0 - float(pref_start)) < 1.0:
                        score += 6.0

                    # Suppress tail dub throw if host vocals wake up within 1.5 s after donor exit
                    hv_soon_active = False
                    if hv_m is not None:
                        a0_s = max(0, int(round(end_t * float(sr))))
                        a1_s = min(hv_m.size, int(round((end_t + 1.5) * float(sr))))
                        if a1_s > a0_s:
                            win_s = max(1, int(round(0.050 * float(sr))))
                            if a1_s - a0_s >= win_s:
                                blks_s = hv_m[a0_s : a0_s + ((a1_s - a0_s) // win_s) * win_s].reshape(-1, win_s)
                                hv_soon_active = float(np.max(20.0 * np.log10(np.sqrt(np.mean(blks_s * blks_s, axis=1) + 1e-18)))) > -26.0

                    sig_25 = phr.get("acoustic_sig_25d") or [0.0] * 25
                    cont_36 = phr.get("contour_sig_36d") or [0.0] * 36
                    candidate_events.append(
                        {
                            "donor_idx": d_idx,
                            "donor_name": d_name,
                            "phrase_uid": f"{d_idx}:{round(s0, 2)}:{round(s1, 2)}",
                            "src_span": (round(s0, 3), round(s1, 3)),
                            "body_bars": int(body_bars),
                            "end_sec_est": round(end_t, 4),
                            "tail_pad_needed": bool(tail_pad_needed or hv_soon_active),
                            "acoustic_sig_25d": sig_25,
                            "contour_sig_36d": cont_36,
                            "start_bar": b_start,
                            "end_bar": b_end,
                            "shift_st": shift_st,
                            "score": round(score, 4),
                            "event_cfg": {
                                "name": f"{d_name}_p{p_idx}_b{b_start}_s{int(round(shift_st))}",
                                "donor_stem_path": str(d_path),
                                "slice_start_sec": round(s0, 4),
                                "slice_duration_sec": round(dur_s, 4),
                                "host_enter_sec": round(entry_t, 4),
                                "donor_downbeat_offset_sec": round(mukhra, 4),
                                "snap_to_host_beats": True,
                                "anchor_to_host_grid": not is_rap,
                                "donor_bpm": round(d_bpm, 4),
                                "pitch_shift_semitones": round(shift_st, 2),
                                "auto_cent_tune": (not is_rap) and v_type != "choir",
                                "vocal_type": v_type,
                                "is_rap_or_unpitched": is_rap,
                                "donor_vocal_scale_lock_strength": round(lock_str, 3),
                                "target_scale_pcs": list(target_pcs),
                                "duck_host_vocals": True,
                                "duck_db": -42.0,
                                "gain_db": round(snr_gain, 2),
                                "max_unmask_db": float(cfg.get("unmask_depth_db", 5.5)),
                                "apply_style_chain": True,
                                "add_preswell": not pre_bar_is_alap,
                                "add_dub_throw": not hv_soon_active,
                                "is_lead_lyric": True,
                            },
                        }
                    )

    # Lazy exact pre-DP gate matching oneshot_mashup_engine (post-warp + scale-lock)
    # Only warps/scale-locks DP-selected candidates so CPU cost stays O(#chosen) instead of O(#all_phrases).
    res_stereo_2ch = np.stack([res_m, res_m], axis=0)
    stem_audio_cache: dict[str, np.ndarray] = {}
    warped_phrase_cache: dict[str, np.ndarray] = {}
    exact_hpcp_cache: dict[str, float] = {}

    def _passes_exact_hpcp(ce_item: dict[str, Any]) -> bool:
        ev_c = ce_item["event_cfg"]
        if ev_c["is_rap_or_unpitched"]:
            return True
        c_key = f"{ev_c['name']}"
        if c_key in exact_hpcp_cache:
            return exact_hpcp_cache[c_key] >= 0.56
        puid = f"{ce_item['phrase_uid']}:{round(float(ce_item.get('shift_st', 0.0)), 2)}"
        if puid not in warped_phrase_cache:
            s_path = str(ev_c["donor_stem_path"])
            if s_path not in stem_audio_cache:
                stem_audio_cache[s_path], _ = _load_audio_48k(s_path, target_sr=sr)
            ds_arr = stem_audio_cache[s_path]
            i0_w = max(0, int(round(float(ev_c["slice_start_sec"]) * float(sr))))
            i1_w = min(ds_arr.shape[1], i0_w + max(1, int(round(float(ev_c["slice_duration_sec"]) * float(sr)))))
            w_arr = pitch_shift_time_stretch_cpu(
                ds_arr[:, i0_w:i1_w],
                float(ev_c["pitch_shift_semitones"]),
                float(ev_c["donor_bpm"]) / max(host_bpm, 40.0),
                sr=sr,
            )
            lk_s = float(ev_c.get("donor_vocal_scale_lock_strength", 0.0))
            if lk_s > 0.0:
                w_arr = apply_donor_vocal_scale_lock(
                    w_arr, sr=sr, strength=lk_s, scale_pcs=target_pcs, is_rap_or_unpitched=False, cache=cache_inst
                )
            warped_phrase_cache[puid] = w_arr
        w_seg = warped_phrase_cache[puid]
        h0 = max(0, int(round(float(ev_c["host_enter_sec"]) * float(sr))))
        h1 = min(n_h, h0 + w_seg.shape[1])
        val = 1.0
        if h1 - h0 >= 4096:
            val = _compute_host_donor_harmonic_compat(
                res_stereo_2ch[:, h0:h1],
                w_seg[:, : h1 - h0],
                sr=sr,
                target_scale_pcs=target_pcs,
            )
        exact_hpcp_cache[c_key] = float(val)
        return val >= 0.56

    n_bars = len(host_bars)
    max_donors = min(len(donor_specs), 6)
    default_gap = 4 if is_k3_plus else 6
    min_gap_bars = int(cfg.get("min_gap_bars", default_gap if n_bars >= 48 else 2))
    is_macro_track = n_bars >= 48

    # Cluster phrases per donor by (25-dim MFCC[1:13]+chroma > 0.90) AND (36-dim melody contour > 0.90)
    donor_phrase_sigs: dict[int, list[tuple[str, np.ndarray, np.ndarray]]] = {}
    for ce_item in candidate_events:
        di = int(ce_item["donor_idx"])
        puid = str(ce_item["phrase_uid"])
        lst = donor_phrase_sigs.setdefault(di, [])
        if not any(x[0] == puid for x in lst):
            arr_s = np.asarray(ce_item.get("acoustic_sig_25d", [0.0] * 25), dtype=np.float64)
            nrm_s = float(np.linalg.norm(arr_s))
            arr_c = np.asarray(ce_item.get("contour_sig_36d", [0.0] * 36), dtype=np.float64)
            nrm_c = float(np.linalg.norm(arr_c))
            lst.append((puid, (arr_s / nrm_s) if nrm_s > 1e-9 else arr_s, (arr_c / nrm_c) if nrm_c > 1e-9 else arr_c))

    phrase_cluster_id: dict[str, int] = {}
    for di, items in donor_phrase_sigs.items():
        reps: list[tuple[np.ndarray, np.ndarray]] = []
        for puid, vec, cvec in items:
            assigned = -1
            for cid, (rvec, rcvec) in enumerate(reps):
                if float(np.dot(vec, rvec)) > 0.85 and float(np.dot(cvec, rcvec)) > 0.85:
                    assigned = cid
                    break
            if assigned < 0:
                assigned = len(reps)
                reps.append((vec, cvec))
            phrase_cluster_id[puid] = assigned

    # If a donor has valid >=8-bar candidates on this track, drop <8-bar micro-chops for that donor
    donors_with_8bar = {
        int(ce_item["donor_idx"])
        for ce_item in candidate_events
        if int(ce_item.get("body_bars", 0)) >= 8
    }

    def _solve_bellman_dp(cands: list[dict[str, Any]], allow_fallback_4bar: bool = False) -> list[dict[str, Any]]:
        usable_cands = [
            c for c in cands
            if allow_fallback_4bar
            or is_k3_plus
            or (int(c["donor_idx"]) not in donors_with_8bar)
            or (int(c.get("body_bars", 0)) >= 8)
        ]
        if not usable_cands:
            usable_cands = list(cands)

        by_end: dict[int, list[dict[str, Any]]] = {}
        for ce_item in usable_cands:
            by_end.setdefault(int(ce_item["end_bar"]), []).append(ce_item)

        # State per (bar, donor_mask): beam tracking acoustic cluster dedup, donor bar counts,
        # 8-bar spotlight flags, and raw donor source-time spans (ZERO_SUBSLICE_REPEAT).
        # Entry: (score, events_list, used_clusters, donor_counts, donor_bars, has_8bar_flags, src_spans)
        zero_t = tuple(0 for _ in range(max(1, max_donors)))
        zero_b = tuple(False for _ in range(max(1, max_donors)))
        beam_dp: dict[
            tuple[int, int],
            list[tuple[float, list[dict[str, Any]], frozenset[tuple[int, int]], tuple[int, ...], tuple[int, ...], tuple[bool, ...], tuple[tuple[int, float, float], ...]]],
        ] = {
            (0, 0): [(0.0, [], frozenset(), zero_t, zero_t, zero_b, ())]
        }

        def _push_state(key: tuple[int, int], st: tuple[float, list[dict[str, Any]], frozenset[tuple[int, int]], tuple[int, ...], tuple[int, ...], tuple[bool, ...], tuple[tuple[int, float, float], ...]]) -> None:
            lst = beam_dp.setdefault(key, [])
            sig_k = (st[2], st[3], st[5])
            for idx_e, ex in enumerate(lst):
                if (ex[2], ex[3], ex[5]) == sig_k:
                    if st[0] > ex[0]:
                        lst[idx_e] = st
                    return
            lst.append(st)
            if len(lst) > 10:
                lst.sort(key=lambda x: -x[0])
                del lst[10:]

        max_ev_total = max(4, max_donors + 1) if (is_macro_track and is_k3_plus) else (4 if is_macro_track else 8)
        max_ev_per_donor = 2 if is_macro_track else 4

        for b in range(1, n_bars + 1):
            for (pb, mask), states in list(beam_dp.items()):
                if pb == b - 1:
                    for st in states:
                        _push_state((b, mask), st)

            for ce_item in by_end.get(b, []):
                sb = int(ce_item["start_bar"])
                prev_b = max(0, sb - min_gap_bars)
                di = int(ce_item["donor_idx"]) % max(1, max_donors)
                d_bit = 1 << di
                p_uid = str(ce_item["phrase_uid"])
                c_tok = (di, phrase_cluster_id.get(p_uid, 0))
                b_bars = int(ce_item.get("body_bars", 4))
                s0_src, s1_src = ce_item.get("src_span", (float(ce_item["event_cfg"]["slice_start_sec"]), float(ce_item["event_cfg"]["slice_start_sec"]) + float(ce_item["event_cfg"]["slice_duration_sec"])))
                for mask in range(1 << max(1, max_donors)):
                    prev_states = beam_dp.get((prev_b, mask), [])
                    for prev in prev_states:
                        if len(prev[1]) >= max_ev_total:
                            continue
                        if prev[3][di] >= max_ev_per_donor:
                            continue
                        if c_tok in prev[2]:
                            continue
                        # ZERO_SUBSLICE_REPEAT: reject overlapping donor source timestamps from same donor
                        if any(pdi == di and max(s0_src, ps0) < min(s1_src, ps1) - 0.5 for pdi, ps0, ps1 in prev[6]):
                            continue
                        new_mask = mask | d_bit
                        new_cnts = list(prev[3])
                        new_cnts[di] += 1
                        new_bars = list(prev[4])
                        new_bars[di] += b_bars
                        new_h8 = list(prev[5])
                        if b_bars >= 8:
                            new_h8[di] = True
                        div_bonus = 14.0 if (mask & d_bit) == 0 else -2.0
                        cand_score = prev[0] + float(ce_item["score"]) + div_bonus
                        _push_state(
                            (b, new_mask),
                            (cand_score, prev[1] + [ce_item["event_cfg"]], prev[2] | {c_tok}, tuple(new_cnts), tuple(new_bars), tuple(new_h8), prev[6] + ((di, float(s0_src), float(s1_src)),)),
                        )

        full_mask = (1 << max_donors) - 1 if max_donors >= 2 else (1 if max_donors == 1 else 0)
        full_states = beam_dp.get((n_bars, full_mask), [])

        def _balanced_score(st: tuple[float, list[dict[str, Any]], frozenset[tuple[int, int]], tuple[int, ...], tuple[int, ...], tuple[bool, ...], tuple[tuple[int, float, float], ...]]) -> float:
            tot_b = max(1, sum(st[4]))
            shares = [sb / float(tot_b) for sb in st[4]]
            min_bars_req = 4 if is_k3_plus else 8
            bal_ok = (max_donors < 2) or (not is_macro_track) or (min(st[4][:max_donors]) >= min_bars_req and max(shares[:max_donors]) <= 0.65)
            h8_bonus = (20.0 if is_k3_plus else 35.0) * sum(1 for d in range(max_donors) if (d in donors_with_8bar) and st[5][d])
            return st[0] + h8_bonus + (50.0 if bal_ok else -20.0 * max(0.0, max(shares[:max_donors]) - 0.65))

        if full_states:
            if max_donors >= 2 and is_macro_track and not is_k3_plus:
                strict_8bar = [
                    st for st in full_states
                    if min(st[4][:max_donors]) >= 8
                    and (max(st[4][:max_donors]) / float(max(1, sum(st[4])))) <= 0.65
                    and all((d not in donors_with_8bar) or st[5][d] for d in range(max_donors))
                ]
                if strict_8bar:
                    return max(strict_8bar, key=_balanced_score)[1]
                strict_bal = [
                    st for st in full_states
                    if min(st[4][:max_donors]) >= 8 and (max(st[4][:max_donors]) / float(max(1, sum(st[4])))) <= 0.65
                ]
                if strict_bal:
                    return max(strict_bal, key=_balanced_score)[1]
            return max(full_states, key=_balanced_score)[1]

        if not allow_fallback_4bar and donors_with_8bar:
            return _solve_bellman_dp(cands, allow_fallback_4bar=True)

        if max_donors >= 1:
            all_end = [st_pair for (eb, em), sts in beam_dp.items() if eb == n_bars for st_pair in ((em, st) for st in sts)]
            best_partial = max(
                all_end,
                key=lambda kv: (bin(kv[0]).count("1"), kv[1][0]),
                default=(0, (0.0, [], frozenset(), zero_t, zero_t, zero_b, ())),
            )
            cov_mask = best_partial[0]
            missing = [
                str(donor_specs[i].get("name", f"donor_{i}"))
                for i in range(max_donors)
                if not (cov_mask & (1 << i))
            ]
            if missing or max_donors == 1:
                if not missing:
                    missing = [str(donor_specs[0].get("name", "donor_0"))]
                reasons_list = [
                    donor_refusal_reasons.get(
                        m,
                        {"donor": m, "code": "SUR_TAAL_NO_VALID_SLOT", "detail": f"No valid Sur-Taal slot found for {m}"},
                    )
                    for m in missing
                ]
                raise SurTaalRefusalError(
                    f"Cannot cover all donors in Sur-Taal schedule; missing={missing}",
                    missing_donors=missing,
                    pair_refusals=reasons_list,
                )

        all_end = [st for (eb, _), sts in beam_dp.items() if eb == n_bars for st in sts]
        return max(all_end, key=lambda s: s[0])[1] if all_end else []

    cand_by_name = {str(c["event_cfg"]["name"]): c for c in candidate_events}
    filtered_candidates = list(candidate_events)
    chosen_events: list[dict[str, Any]] = []
    for _hpcp_iter in range(16):
        chosen_events = _solve_bellman_dp(filtered_candidates)
        if not bool(cfg.get("render", True)):
            break
        bad_hpcp = {
            str(ev_c["name"])
            for ev_c in chosen_events
            if str(ev_c["name"]) in cand_by_name and not _passes_exact_hpcp(cand_by_name[str(ev_c["name"])])
        }
        if not bad_hpcp:
            break
        filtered_candidates = [c for c in filtered_candidates if str(c["event_cfg"]["name"]) not in bad_hpcp]

    # Orphaned Host-Sentence Boundary Law (-42 dB mutes anchored at breath-valley centers)
    mute_windows: list[list[float]] = []
    hv_valleys = hv_valleys_pre

    def _valley_near(t_target: float, max_dist: float = 0.35) -> float | None:
        best_c: float | None = None
        best_d = max_dist
        for vs, ve in hv_valleys:
            if vs <= t_target <= ve:
                return 0.5 * (vs + ve)
            d = min(abs(t_target - vs), abs(t_target - ve))
            if d <= best_d:
                best_d = d
                best_c = 0.5 * (vs + ve)
        return best_c

    def _build_mute_windows(ev_list: list[dict[str, Any]]) -> list[list[float]]:
        out_mutes: list[list[float]] = []
        for ev_chosen in ev_list:
            ce_ref = cand_by_name.get(str(ev_chosen["name"]))
            if not ce_ref:
                continue
            ev_enter_t = float(ev_chosen["host_enter_sec"])
            ev_end_t = float(ce_ref["end_sec_est"])
            if hv_m is not None:
                ms_base_ev = max(0.0, ev_enter_t - 0.18)
                base_s_ok = _hv_160_ok_at(_sim_snap_mute_s(ms_base_ev, ev_enter_t))
                near_in = _valley_near(ms_base_ev, max_dist=0.35) if base_s_ok else None
                if near_in is not None and near_in < ev_enter_t + 0.02 and (near_in <= ms_base_ev or base_s_ok):
                    out_mutes.append([round(max(0.0, near_in), 3), round(ev_enter_t + 0.05, 3), -42.0])
                elif not base_s_ok:
                    prec_ok = [
                        v
                        for v in hv_valleys
                        if (ev_enter_t - 6.5) <= v[1]
                        and v[0] < (ev_enter_t - 0.10)
                        and max(0.0, max(v[0] + 0.05, min(v[1] - 0.08, 0.5 * (v[0] + v[1])))) < ms_base_ev
                        and _hv_160_ok_at(
                            _sim_snap_mute_s(max(0.0, max(v[0] + 0.05, min(v[1] - 0.08, 0.5 * (v[0] + v[1])))), ev_enter_t)
                        )
                    ]
                    if not prec_ok:
                        prec_ok = [
                            v
                            for v in hv_valleys
                            if (ev_enter_t - 12.5) <= v[1]
                            and v[0] < (ev_enter_t - 0.10)
                            and max(0.0, max(v[0] + 0.05, min(v[1] - 0.08, 0.5 * (v[0] + v[1])))) < ms_base_ev
                            and _hv_160_ok_at(
                                _sim_snap_mute_s(max(0.0, max(v[0] + 0.05, min(v[1] - 0.08, 0.5 * (v[0] + v[1])))), ev_enter_t)
                            )
                        ]
                    if prec_ok:
                        vs_p, ve_p = prec_ok[-1]
                        v_center = max(vs_p + 0.05, min(ve_p - 0.08, 0.5 * (vs_p + ve_p)))
                        out_mutes.append([round(max(0.0, v_center), 3), round(ev_enter_t + 0.05, 3), -42.0])

                me_base_ev = ev_end_t + 0.06
                base_e_ok = _hv_160_ok_at(_sim_snap_mute_e(me_base_ev, ev_end_t))
                a_ex0 = max(0, int(round((ev_end_t - 0.15) * float(sr))))
                a_ex1 = min(hv_m.size, int(round((ev_end_t + 0.80) * float(sr))))
                ex_active = (
                    20.0 * math.log10(float(np.sqrt(np.mean(hv_m[a_ex0:a_ex1] ** 2) + 1e-18))) > -28.0
                    if a_ex1 > a_ex0
                    else False
                )
                near_out = _valley_near(me_base_ev, max_dist=0.35) if base_e_ok else None
                if (not ex_active) and base_e_ok and near_out is not None and near_out >= me_base_ev:
                    out_mutes.append([round(ev_end_t - 0.05, 3), round(near_out, 3), -42.0])
                elif ex_active or not base_e_ok:
                    foll_ok = [
                        v
                        for v in hv_valleys
                        if v[1] > (ev_end_t + 0.05)
                        and v[0] <= (ev_end_t + 7.5)
                        and (v[1] - v[0]) >= 0.22
                        and max(v[0] + 0.05, min(v[1] - 0.05, 0.5 * (v[0] + v[1]))) >= me_base_ev
                        and _hv_160_ok_at(
                            _sim_snap_mute_e(max(v[0] + 0.05, min(v[1] - 0.05, 0.5 * (v[0] + v[1]))), ev_end_t)
                        )
                    ]
                    if not foll_ok:
                        foll_ok = [
                            v
                            for v in hv_valleys
                            if v[1] > (ev_end_t + 0.05)
                            and v[0] <= (ev_end_t + 7.5)
                            and max(v[0] + 0.05, min(v[1] - 0.05, 0.5 * (v[0] + v[1]))) >= me_base_ev
                            and _hv_160_ok_at(
                                _sim_snap_mute_e(max(v[0] + 0.05, min(v[1] - 0.05, 0.5 * (v[0] + v[1]))), ev_end_t)
                            )
                        ]
                    if foll_ok:
                        vs_f, ve_f = foll_ok[0]
                        v_center_f = max(vs_f + 0.05, min(ve_f - 0.05, 0.5 * (vs_f + ve_f)))
                        out_mutes.append([round(max(0.0, ev_end_t - 0.05), 3), round(v_center_f, 3), -42.0])
                    elif ce_ref.get("tail_pad_needed"):
                        end_cap = min((n_h / float(sr)) - 0.1, ev_end_t + 1.4)
                        if end_cap > ev_end_t + 0.05:
                            out_mutes.append([round(ev_end_t - 0.05, 3), round(end_cap, 3), -42.0])
        return out_mutes

    mute_windows = _build_mute_windows(chosen_events)

    plan_out_path = Path(cfg.get("plan_output_path") or (h_master.parent / f"{h_master.stem}_sur_taal_plan.json")).resolve()
    plan_payload: dict[str, Any] = {
        "sample_rate": sr,
        "host_bpm": round(host_bpm, 5),
        "target_key": {"pc": int(target_key[0]), "mode": str(target_key[1])},
        "target_scale_pcs": list(target_pcs),
        "host_master_path": str(h_master),
        "host_vocals_path": str(h_voc) if h_voc is not None else "",
        "host_vocal_gain": float(cfg.get("host_vocal_gain", 1.0)),
        "unmask_depth_db": float(cfg.get("unmask_depth_db", 5.5)),
        "target_lufs": float(cfg.get("target_lufs", -14.0)),
        "ceiling_dbtp": float(cfg.get("ceiling_dbtp", -1.25)),
        "use_cache": bool(cfg.get("use_cache", True)),
        "max_solver_iters": int(cfg.get("max_solver_iters", 5)),
        "reference_host_delta_lufs": True,
        "snap_to_host_beats": True,
        "host_vocal_mute_windows": mute_windows,
        "events": chosen_events,
    }
    for k in (
        "output_wav_path",
        "output_mp3_path",
        "mirror_outputs",
        "preview_bounds_sec",
        "preview_wav_path",
        "preview_mp3_path",
        "mirror_previews",
        "audit_slices",
        "report_json_path",
    ):
        if k in cfg and cfg[k] is not None:
            plan_payload[k] = cfg[k]

    plan_out_path.parent.mkdir(parents=True, exist_ok=True)
    plan_out_path.write_text(json.dumps(plan_payload, indent=2), encoding="utf-8")

    def _cleanup_rendered_outputs() -> None:
        for out_k in ("output_wav_path", "output_mp3_path", "preview_wav_path", "preview_mp3_path"):
            p_raw = plan_payload.get(out_k)
            if p_raw:
                try:
                    Path(str(p_raw)).unlink(missing_ok=True)
                except OSError:
                    pass

    render_res: dict[str, Any] | None = None
    audit_res: dict[str, Any]
    if bool(cfg.get("render", True)) and plan_payload.get("output_wav_path"):
        import re

        bad_names: set[str] = set()
        for _attempt in range(6):
            try:
                render_res = render_oneshot_mashup_from_json(plan_out_path, cache=cache_inst)
                break
            except OneShotGateError as exc:
                bad_idxs = {int(m) for m in re.findall(r"event\[(\d+)\]", str(exc))}
                if not bad_idxs or _attempt == 5:
                    _cleanup_rendered_outputs()
                    raise SurTaalRefusalError(
                        f"Rendered mashup failed OneShotGateError without relaxing Sur-Taal laws: {exc}",
                        missing_donors=[str(d.get("name", f"donor_{i}")) for i, d in enumerate(donor_specs)],
                        pair_refusals=[{"donor": "render_gate", "code": "ONESHOT_GATE_REFUSAL", "detail": str(exc)}],
                    ) from exc
                for i in bad_idxs:
                    if 0 <= i < len(chosen_events):
                        bad_names.add(str(chosen_events[i]["name"]))
                pruned = [c for c in filtered_candidates if str(c["event_cfg"]["name"]) not in bad_names]
                chosen_events = _solve_bellman_dp(pruned)
                if not chosen_events:
                    _cleanup_rendered_outputs()
                    raise SurTaalRefusalError(
                        f"No feasible Sur-Taal events left after gate pruning: {exc}",
                        missing_donors=[str(d.get("name", f"donor_{i}")) for i, d in enumerate(donor_specs)],
                    ) from exc
                plan_payload["events"] = chosen_events
                plan_payload["host_vocal_mute_windows"] = _build_mute_windows(chosen_events)
                plan_out_path.write_text(json.dumps(plan_payload, indent=2), encoding="utf-8")
        audit_res = audit_mashup_sur_taal(
            plan_payload["output_wav_path"],
            plan_json_path=plan_out_path,
            host_master_path=h_master,
            host_vocals_path=h_voc,
            cache=cache_inst,
            expected_donors=[str(d.get("name", f"donor_{i}")) for i, d in enumerate(donor_specs)],
        )
        if not audit_res["passed"]:
            _cleanup_rendered_outputs()
            raise SurTaalRefusalError(
                f"Post-render Sur-Taal audit refused mashup: {audit_res['violations']}",
                missing_donors=[str(d.get("name", f"donor_{i}")) for i, d in enumerate(donor_specs)],
                pair_refusals=list(audit_res["violations"]),
            )
    else:
        audit_res = audit_mashup_sur_taal(
            None,
            plan_json_path=plan_out_path,
            host_master_path=h_master,
            host_vocals_path=h_voc,
            cache=cache_inst,
            expected_donors=[str(d.get("name", f"donor_{i}")) for i, d in enumerate(donor_specs)],
        )
        if not audit_res["passed"]:
            raise SurTaalRefusalError(
                f"Dry-run Sur-Taal audit refused mashup: {audit_res['violations']}",
                missing_donors=[str(d.get("name", f"donor_{i}")) for i, d in enumerate(donor_specs)],
                pair_refusals=list(audit_res["violations"]),
            )

    return {
        "ok": True,
        "refused": False,
        "plan_path": str(plan_out_path),
        "output_wav_path": plan_payload.get("output_wav_path"),
        "output_mp3_path": plan_payload.get("output_mp3_path"),
        "chosen_events_count": len(chosen_events),
        "chosen_events": chosen_events,
        "render_summary": {
            "passed": render_res["passed"],
            "beat_continuity": render_res["beat_continuity"],
            "integrated_lufs": render_res.get("integrated_lufs"),
            "true_peak_dbtp": render_res["true_peak_dbtp"],
        }
        if render_res is not None
        else None,
        "sur_taal_audit": audit_res,
    }


def _evaluate_pairwise_compatibility(
    entries: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate 2-track pairwise compatibility under Sur-Taal laws (stretch, Raga/Vivadi, Tala, bleed, lead)."""
    compatible_subsets: list[dict[str, Any]] = []
    pair_refusals: list[dict[str, Any]] = []

    def _check_directed(h_ent: dict[str, Any], d_ent: dict[str, Any]) -> tuple[bool, list[dict[str, Any]], dict[str, Any]]:
        h_bpm = float(h_ent["bpm"])
        d_bpm = float(d_ent["bpm"])
        tempo_ratio = h_bpm / max(d_bpm, 1e-6)
        d_is_rap = bool(d_ent["is_rap"])
        d_vtype = str(d_ent["vocal_type"])
        reasons: list[dict[str, Any]] = []

        if int(d_ent.get("vocal_phrase_count", 1)) == 0:
            reasons.append(
                {
                    "code": "NO_DONOR_VOCALS",
                    "detail": f"{d_ent['name']} has 0 vocal phrases to donate to {h_ent['name']}",
                }
            )

        if d_is_rap:
            if not (RAP_STRETCH_MIN <= tempo_ratio <= RAP_STRETCH_MAX):
                reasons.append(
                    {
                        "code": "RAP_STRETCH_EXCEEDED",
                        "detail": (
                            f"{d_ent['name']} ({d_vtype}, {d_bpm:.1f} BPM) -> {h_ent['name']} ({h_bpm:.1f} BPM) "
                            f"tempo_ratio={tempo_ratio:.3f} outside [{RAP_STRETCH_MIN}, {RAP_STRETCH_MAX}]"
                        ),
                    }
                )
        else:
            if not (MELODIC_STRETCH_MIN <= tempo_ratio <= MELODIC_STRETCH_MAX):
                reasons.append(
                    {
                        "code": "MELODIC_STRETCH_EXCEEDED",
                        "detail": (
                            f"{d_ent['name']} ({d_vtype}, {d_bpm:.1f} BPM) -> {h_ent['name']} ({h_bpm:.1f} BPM) "
                            f"tempo_ratio={tempo_ratio:.3f} outside [{MELODIC_STRETCH_MIN}, {MELODIC_STRETCH_MAX}]"
                        ),
                    }
                )

        if int(h_ent.get("non_lead_locked_bars", 0)) < 2:
            reasons.append(
                {
                    "code": "INSTRUMENTAL_LEAD_COLLISION",
                    "detail": f"Host {h_ent['name']} has <2 non-lead Theka-locked bars ({h_ent.get('non_lead_locked_bars', 0)})",
                }
            )

        d_bleed = float(d_ent.get("percussive_bleed_ratio", 0.0))
        d_swing = float(d_ent.get("stem_swing_ratio", 0.5))
        h_swing = float(h_ent.get("stem_swing_ratio", 0.5))
        swing_delta = abs(d_swing - h_swing)
        h_tala_obj = next((t for t in ALL_TALAS if t.name == str(h_ent.get("detected_tala", "Teental"))), ALL_TALAS[0])
        d_tala_obj = next((t for t in ALL_TALAS if t.name == str(d_ent.get("detected_tala", "Teental"))), ALL_TALAS[0])
        if d_bleed > STEM_BLEED_MAX_RATIO and (swing_delta > STEM_BLEED_MAX_SWING_DELTA or h_tala_obj.beats_per_cycle != d_tala_obj.beats_per_cycle and math.gcd(h_tala_obj.beats_per_cycle, d_tala_obj.beats_per_cycle) < 4):
            reasons.append(
                {
                    "code": "STEM_PERCUSSION_BLEED",
                    "detail": (
                        f"{d_ent['name']} carries percussion bleed ({d_bleed:.2f} > {STEM_BLEED_MAX_RATIO}) "
                        f"incompatible with {h_ent['name']} (swing_delta={swing_delta:.3f})"
                    ),
                }
            )

        h_raga_obj = next((r for r in ALL_RAGAS if r.name == str(h_ent.get("detected_raga", "Asavari"))), RAGA_ASAVARI)
        d_raga_obj = next((r for r in ALL_RAGAS if r.name == str(d_ent.get("detected_raga", "Asavari"))), RAGA_ASAVARI)
        h_pc = int(h_ent.get("tonic_pc", 0)) % 12
        d_pc = int(d_ent.get("tonic_pc", 0)) % 12
        max_st = int(RAP_MAX_PITCH_SHIFT_ST if d_is_rap else MELODIC_MAX_PITCH_SHIFT_ST)
        tala_errs = [
            v for v in check_mashup_grammar(
                host_raga=h_raga_obj,
                host_tala=h_tala_obj,
                donor_raga=d_raga_obj,
                donor_tala=d_tala_obj,
                host_tonic_pc=h_pc,
                donor_tonic_pc=d_pc,
                allow_adhara_sa_search=False,
            )
            if v.severity == "HARD" and v.rule_id == "TALA-001"
        ]
        for tv in tala_errs:
            reasons.append({"code": tv.rule_id, "detail": tv.description})

        best_shift = 0
        if not d_is_rap:
            search = search_best_transposition(
                host_raga=h_raga_obj,
                donor_raga=d_raga_obj,
                host_tonic_pc=h_pc,
                donor_tonic_pc=d_pc,
                max_semitones=max_st,
            )
            best_shift = int(search["best_shift_semitones"])
            if int(search["best_hard_count"]) > 0:
                reasons.append(
                    {
                        "code": "CHOIR_VIVADI_KEY_CLASH",
                        "detail": (
                            f"{d_ent['name']} ({d_raga_obj.name}@{PITCH_NAMES[d_pc]}) has Vivadi clash against "
                            f"{h_ent['name']} ({h_raga_obj.name}@{PITCH_NAMES[h_pc]}) within [-{max_st}, +{max_st}]st"
                        ),
                    }
                )

        meta = {
            "host": h_ent["name"],
            "donor": d_ent["name"],
            "tempo_ratio": round(tempo_ratio, 4),
            "shift_semitones": best_shift,
        }
        return len(reasons) == 0, reasons, meta

    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            ei, ej = entries[i], entries[j]
            ok_ij, r_ij, m_ij = _check_directed(ei, ej)
            ok_ji, r_ji, m_ji = _check_directed(ej, ei)
            if ok_ij or ok_ji:
                chosen = m_ij if ok_ij else m_ji
                compatible_subsets.append(
                    {
                        "tracks": [ei["name"], ej["name"]],
                        "host": chosen["host"],
                        "donor": chosen["donor"],
                        "tempo_ratio": chosen["tempo_ratio"],
                        "shift_semitones": chosen["shift_semitones"],
                    }
                )
            else:
                pair_refusals.append(
                    {
                        "pair": [ei["name"], ej["name"]],
                        "directions": [
                            {"host": ei["name"], "donor": ej["name"], "reasons": r_ij},
                            {"host": ej["name"], "donor": ei["name"], "reasons": r_ji},
                        ],
                    }
                )

    return compatible_subsets, pair_refusals


def _build_refusal_response(
    exc: SurTaalRefusalError,
    compatible_subsets: Sequence[dict[str, Any]] | None = None,
    pair_refusals: Sequence[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    merged_refusals = list(pair_refusals) if pair_refusals is not None else list(exc.pair_refusals)
    if not merged_refusals and exc.pair_refusals:
        merged_refusals = list(exc.pair_refusals)
    merged_subsets = list(compatible_subsets) if compatible_subsets is not None else list(exc.compatible_subsets)
    payload: dict[str, Any] = {
        "ok": False,
        "refused": True,
        "error_code": exc.error_code or "SUR_TAAL_APPLES_AND_ORANGES_REFUSAL",
        "message": str(exc),
        "missing_donors": list(exc.missing_donors),
        "pair_refusals": merged_refusals,
        "compatible_subsets": merged_subsets,
        "sur_taal_audit": {
            "passed": False,
            "score_100": 0.0,
            "violations": merged_refusals,
        },
    }
    if extra:
        payload.update(extra)
    return payload


def build_verified_mashup(config_or_args: dict[str, Any] | str | os.PathLike[str], cache: RenderCache | None = None) -> dict[str, Any]:
    """Pure-math Bellman DP solver + auto host selection (`track_pool`) + Sur-Taal mathematical audit."""
    if isinstance(config_or_args, (str, os.PathLike)):
        cfg = json.loads(Path(config_or_args).read_text(encoding="utf-8-sig"))
    else:
        cfg = dict(config_or_args)

    cache_inst = cache if cache is not None else RenderCache(version_tag="sur_taal_v1")
    track_pool = list(cfg.get("track_pool", []))
    auto_host = bool(cfg.get("auto_select_host", False)) or (len(track_pool) >= 2 and not cfg.get("host_master_path"))

    if not auto_host or len(track_pool) < 2:
        try:
            return _build_verified_mashup_single_host(cfg, cache_inst)
        except SurTaalRefusalError as exc:
            # Build pairwise subset diagnostics when multiple donors or host+donor were supplied
            pair_entries: list[dict[str, Any]] = []
            try:
                h_master_p = Path(str(cfg["host_master_path"])).resolve()
                h_voc_raw = cfg.get("host_vocals_path")
                h_voc_p = Path(str(h_voc_raw)).resolve() if h_voc_raw else _auto_find_host_vocals(h_master_p)
                h_bpm_h = float(cfg["host_bpm"]) if cfg.get("host_bpm") else None
                h_ana = analyze_track_sur_taal(h_master_p, h_voc_p, bpm_hint=h_bpm_h, cache=cache_inst)
                pair_entries.append(
                    {
                        "name": h_master_p.stem,
                        "bpm": float(h_bpm_h or h_ana["bpm"]),
                        "is_rap": False,
                        "vocal_type": str(h_ana.get("vocal_type", "pitched_hook")),
                        "detected_raga": h_ana.get("detected_raga", "Asavari"),
                        "detected_tala": h_ana.get("detected_tala", "Teental"),
                        "tonic_pc": int(h_ana["detected_key"]["pc"]),
                        "non_lead_locked_bars": sum(
                            1 for hb in h_ana["bars"] if (not hb["is_alap"]) and (not hb.get("has_instrumental_lead", False))
                        ),
                        "vocal_phrase_count": len(h_ana.get("vocal_phrases", [])),
                        "percussive_bleed_ratio": float(h_ana.get("percussive_bleed_ratio", 0.0)),
                        "stem_swing_ratio": float(h_ana.get("stem_swing_ratio", 0.5)),
                    }
                )
                for idx_d, ds in enumerate(cfg.get("donor_specs", [])):
                    st_raw = ds.get("stem_path") or ds.get("track_path")
                    if not st_raw:
                        continue
                    dp = Path(str(st_raw)).resolve()
                    db_h = float(ds["bpm"]) if ds.get("bpm") else None
                    da = analyze_track_sur_taal(dp, bpm_hint=db_h, is_vocal_stem=True, cache=cache_inst)
                    vt = str(ds.get("role") or da.get("vocal_type", "pitched_hook"))
                    is_r = bool(ds.get("is_rap_or_unpitched", _is_rap_dominant(vt, da.get("vocal_profile"))))
                    pair_entries.append(
                        {
                            "name": str(ds.get("name", f"donor_{idx_d}")),
                            "bpm": float(db_h or da.get("vocal_bpm") or da["bpm"]),
                            "is_rap": is_r,
                            "vocal_type": vt,
                            "detected_raga": da.get("detected_raga", "Asavari"),
                            "detected_tala": da.get("detected_tala", "Teental"),
                            "tonic_pc": int(da["detected_key"]["pc"]),
                            "non_lead_locked_bars": 0,
                            "vocal_phrase_count": len(da.get("vocal_phrases", [])),
                            "percussive_bleed_ratio": float(da.get("percussive_bleed_ratio", 0.0)),
                            "stem_swing_ratio": float(da.get("stem_swing_ratio", 0.5)),
                        }
                    )
            except Exception:
                pair_entries = []
            comp_sub, p_refs = _evaluate_pairwise_compatibility(pair_entries) if len(pair_entries) >= 2 else ([], [])
            return _build_refusal_response(exc, compatible_subsets=comp_sub, pair_refusals=p_refs or exc.pair_refusals)

    # Auto-Host Selection: evaluate all N host permutations via pure-math dry DP before rendering
    pool_analyses: list[tuple[dict[str, Any], dict[str, Any]]] = []
    pair_entries_pool: list[dict[str, Any]] = []
    for idx_t, tr in enumerate(track_pool):
        t_name = str(tr.get("name") or Path(str(tr["master_path"])).stem or f"track_{idx_t}")
        m_p = Path(str(tr["master_path"])).resolve()
        v_p_raw = tr.get("vocals_path")
        v_p = Path(str(v_p_raw)).resolve() if v_p_raw else _auto_separate_vocals_cached(m_p, cache_inst)
        b_hint = float(tr["bpm"]) if tr.get("bpm") else None
        ana = analyze_track_sur_taal(m_p, v_p, bpm_hint=b_hint, cache=cache_inst)
        role_tr = str(tr.get("role") or "").strip().lower()
        v_type_tr = (
            "rap_speech"
            if role_tr == "rap"
            else (role_tr if role_tr in ("choir", "mixed", "pitched_hook") else str(ana.get("vocal_type", "pitched_hook")))
        )
        is_rap_tr = True if role_tr == "rap" else (False if role_tr in ("sung", "choir", "pitched", "pitched_hook") else _is_rap_dominant(v_type_tr, ana.get("vocal_profile")))
        eff_bpm = float(b_hint or ana["bpm"])
        non_lead_locked = sum(
            1 for hb in ana["bars"] if (not hb["is_alap"]) and (not hb.get("has_instrumental_lead", False))
        )
        pool_analyses.append(
            (
                {
                    "name": t_name,
                    "master_path": str(m_p),
                    "vocals_path": str(v_p) if v_p is not None else "",
                    "bpm": eff_bpm,
                    "detected_key": ana["detected_key"],
                    "theka_locked_bars": int(ana.get("theka_locked_bar_count", 0)),
                    "non_lead_locked_bars": non_lead_locked,
                    "gain_db": float(tr.get("gain_db", 0.0)),
                    "role": tr.get("role"),
                    "is_rap": is_rap_tr,
                    "vocal_type": v_type_tr,
                },
                ana,
            )
        )
        pair_entries_pool.append(
            {
                "name": t_name,
                "bpm": eff_bpm,
                "is_rap": is_rap_tr,
                "vocal_type": v_type_tr,
                "detected_raga": ana.get("detected_raga", "Asavari"),
                "detected_tala": ana.get("detected_tala", "Teental"),
                "tonic_pc": int(ana["detected_key"]["pc"]),
                "non_lead_locked_bars": non_lead_locked,
                "vocal_phrase_count": len(ana.get("vocal_phrases", [])),
                "percussive_bleed_ratio": float(ana.get("percussive_bleed_ratio", 0.0)),
                "stem_swing_ratio": float(ana.get("stem_swing_ratio", 0.5)),
            }
        )

    evaluated: list[dict[str, Any]] = []
    feasible: list[tuple[float, dict[str, Any]]] = []
    dry_plan_paths: list[Path] = []
    for h_idx, (h_meta, _) in enumerate(pool_analyses):
        h_bpm = float(h_meta["bpm"])
        donors = [
            {
                "name": d_meta["name"],
                "stem_path": d_meta["vocals_path"] or d_meta["master_path"],
                "bpm": d_meta["bpm"],
                "is_rap_or_unpitched": bool(d_meta["is_rap"]),
                **({"gain_db": d_meta["gain_db"]} if d_meta.get("gain_db") else {}),
                **({"role": d_meta["role"]} if d_meta.get("role") else {}),
            }
            for d_i, (d_meta, _) in enumerate(pool_analyses)
            if d_i != h_idx
        ]
        bad_stretches = []
        for d in donors:
            tr_val = h_bpm / max(float(d["bpm"]), 40.0)
            if d["is_rap_or_unpitched"]:
                if not (RAP_STRETCH_MIN <= tr_val <= RAP_STRETCH_MAX):
                    bad_stretches.append((d["name"], tr_val, "RAP_STRETCH_EXCEEDED"))
            else:
                if not (MELODIC_STRETCH_MIN <= tr_val <= MELODIC_STRETCH_MAX):
                    bad_stretches.append((d["name"], tr_val, "MELODIC_STRETCH_EXCEEDED"))
        worst_ratio = max(max(float(d["bpm"]) / h_bpm, h_bpm / float(d["bpm"])) for d in donors)
        if bad_stretches:
            evaluated.append(
                {
                    "host_name": h_meta["name"],
                    "host_bpm": h_bpm,
                    "worst_tempo_ratio": round(worst_ratio, 4),
                    "ok": False,
                    "reason": f"{bad_stretches[0][2]}: {bad_stretches[0][0]} tempo_ratio={bad_stretches[0][1]:.3f}",
                }
            )
            continue

        dry_plan_p = Path(
            cfg.get("plan_output_path")
            or (Path(h_meta["master_path"]).parent / f"_dry_{h_meta['name']}.json")
        ).with_name(f"_dry_{h_meta['name']}_plan.json")
        dry_plan_paths.append(dry_plan_p)
        dry_cfg = {
            **cfg,
            "host_master_path": h_meta["master_path"],
            "host_vocals_path": h_meta["vocals_path"],
            "host_bpm": h_bpm,
            "target_key": cfg.get("target_key") or {"pc": h_meta["detected_key"]["pc"], "mode": h_meta["detected_key"]["mode"]},
            "donor_specs": donors,
            "render": False,
            "plan_output_path": str(dry_plan_p),
        }
        try:
            dry_res = _build_verified_mashup_single_host(dry_cfg, cache_inst)
            aud = dry_res["sur_taal_audit"]
            sc = float(aud["score_100"]) + 5.0 * float(h_meta["theka_locked_bars"] / 50.0) - 25.0 * max(0.0, worst_ratio - 1.15)
            evaluated.append(
                {
                    "host_name": h_meta["name"],
                    "host_bpm": h_bpm,
                    "worst_tempo_ratio": round(worst_ratio, 4),
                    "ok": bool(dry_res["ok"]),
                    "score_100": aud["score_100"],
                    "rank_score": round(sc, 3),
                    "chosen_events_count": dry_res["chosen_events_count"],
                    "violations": aud["violations"],
                }
            )
            if dry_res["ok"]:
                feasible.append((sc, {
                    "name": h_meta["name"],
                    "host_master_path": h_meta["master_path"],
                    "host_vocals_path": h_meta["vocals_path"],
                    "host_bpm": h_bpm,
                    "target_key": cfg.get("target_key") or {"pc": h_meta["detected_key"]["pc"], "mode": h_meta["detected_key"]["mode"]},
                    "donor_specs": donors,
                }))
        except SurTaalRefusalError as exc:
            evaluated.append({"host_name": h_meta["name"], "host_bpm": h_bpm, "worst_tempo_ratio": round(worst_ratio, 4), "ok": False, "reason": str(exc)})

    for dp_tmp in dry_plan_paths:
        try:
            dp_tmp.unlink(missing_ok=True)
        except OSError:
            pass

    if not feasible:
        comp_sub, p_refs = _evaluate_pairwise_compatibility(pair_entries_pool)
        all_names = [e["name"] for e in pair_entries_pool]
        ref_exc = SurTaalRefusalError(
            f"Sur-Taal refused track_pool mashup: no 0-violation host schedule covers all {len(all_names)} tracks.",
            missing_donors=all_names,
            pair_refusals=p_refs,
            compatible_subsets=comp_sub,
        )
        return _build_refusal_response(
            ref_exc,
            compatible_subsets=comp_sub,
            pair_refusals=p_refs,
            extra={"host_candidates_evaluated": evaluated},
        )

    feasible.sort(key=lambda pair: -pair[0])
    last_err: Exception | None = None
    for _, win_spec in feasible:
        final_cfg = {
            **cfg,
            "host_master_path": win_spec["host_master_path"],
            "host_vocals_path": win_spec["host_vocals_path"],
            "host_bpm": win_spec["host_bpm"],
            "target_key": win_spec["target_key"],
            "donor_specs": win_spec["donor_specs"],
        }
        try:
            final_res = _build_verified_mashup_single_host(final_cfg, cache_inst)
            final_res["selected_host_name"] = win_spec["name"]
            final_res["host_candidates_evaluated"] = evaluated
            return final_res
        except (OneShotGateError, SurTaalRefusalError) as exc:
            last_err = exc
            continue

    comp_sub, p_refs = _evaluate_pairwise_compatibility(pair_entries_pool)
    ref_exc = (
        last_err
        if isinstance(last_err, SurTaalRefusalError)
        else SurTaalRefusalError(
            f"Sur-Taal refused track_pool mashup: {last_err}",
            missing_donors=[e["name"] for e in pair_entries_pool],
        )
    )
    return _build_refusal_response(
        ref_exc,
        compatible_subsets=comp_sub,
        pair_refusals=p_refs,
        extra={"host_candidates_evaluated": evaluated},
    )


def _load_json_arg(raw: str) -> dict[str, Any]:
    p = Path(raw)
    if p.exists() and p.is_file():
        return json.loads(p.read_text(encoding="utf-8-sig"))
    return json.loads(raw)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CueDeck Sur-Taal Pure-Math Engine (E12)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for cmd_name in ("analyze", "audit", "build"):
        sp = sub.add_parser(cmd_name)
        sp.add_argument("--json", required=True, help="JSON string or path to JSON args file")

    args = parser.parse_args(argv)
    payload = _load_json_arg(args.json)

    if args.cmd == "analyze":
        res = analyze_track_sur_taal(
            track_path=payload["track_path"],
            vocals_path=payload.get("vocals_path"),
            bpm_hint=payload.get("bpm_hint"),
            is_vocal_stem=payload.get("is_vocal_stem"),
        )
    elif args.cmd == "audit":
        res = audit_mashup_sur_taal(
            mashup_wav_path=payload.get("mashup_wav_path"),
            plan_json_path=payload.get("plan_json_path"),
            host_master_path=payload.get("host_master_path"),
            host_vocals_path=payload.get("host_vocals_path"),
        )
    else:
        res = build_verified_mashup(payload)

    sys.stdout.write(json.dumps(res, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
