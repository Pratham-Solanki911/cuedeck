# SPDX-License-Identifier: MIT OR Apache-2.0
"""E3 Separate-Less Policy & On-Demand Audio Restoration (Apollo MSR / MIT Fallback)."""

from __future__ import annotations

import importlib
import logging
import math
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal
from scipy.ndimage import median_filter

logger = logging.getLogger(__name__)

APOLLO_REPO_ID = "JusperLee/Apollo"
APOLLO_ARXIV = "arXiv:2409.08514"
APOLLO_LICENSE_TAG = "CC-BY-SA-4.0 (optional user-local download, never bundled)"

R4_LOW_PERC_DELTA_DB_THRESH = -14.0
R4_SUSTAINED_RATIO_THRESH = 0.70
MAX_TOTAL_WARM_BOOST_DB = 4.0
MAX_TOTAL_DERING_CUT_DB = 7.5


def default_models_dir() -> Path:
    override = os.environ.get("CUEDECK_OVERDUB_HOME")
    if override:
        base = Path(override)
    elif sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
        base = base / "CueDeck" / "neural-overdub"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "CueDeck" / "neural-overdub"
    else:
        xdg_data = os.environ.get("XDG_DATA_HOME")
        base = (Path(xdg_data) if xdg_data else (Path.home() / ".local" / "share")) / "CueDeck" / "neural-overdub"
    return base / "models"


def _to_stereo_f32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0)
    if arr.ndim == 2:
        if arr.shape[0] <= 2 and arr.shape[1] > 2:
            return np.stack([arr[0], arr[0]], axis=0) if arr.shape[0] == 1 else np.ascontiguousarray(arr[:2, :])
        if arr.shape[1] <= 2 and arr.shape[0] > 2:
            return np.stack([arr[:, 0], arr[:, 0]], axis=0) if arr.shape[1] == 1 else np.ascontiguousarray(arr[:, :2].T)
        return np.ascontiguousarray(arr[:2, :])
    raise ValueError(f"Expected 1D/2D audio, got {arr.shape}")


def _rms_db(x: np.ndarray) -> float:
    return 20.0 * math.log10(float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-12)))


def harsh_to_warm_db(audio: np.ndarray, sr: int) -> float:
    mono = _to_stereo_f32(audio).mean(axis=0).astype(np.float64)
    n_fft = min(8192, max(512, mono.size))
    if n_fft % 2 != 0:
        n_fft -= 1
    freqs, _, zxx = signal.stft(mono, fs=sr, nperseg=n_fft, noverlap=n_fft // 2, window="hann")
    p = np.mean(np.abs(zxx) ** 2, axis=1)
    warm = float(np.sum(p[(freqs >= 150.0) & (freqs <= 600.0)]))
    harsh = float(np.sum(p[(freqs >= 1500.0) & (freqs <= 3800.0)]))
    return 10.0 * math.log10(harsh + 1e-12) - 10.0 * math.log10(warm + 1e-12)


def _zero_phase_peaking(x: np.ndarray, sr: int, freq_hz: float, q: float, gain_db: float) -> np.ndarray:
    if abs(gain_db) < 1e-3 or x.shape[1] < 64:
        return x
    half_db = 0.5 * gain_db
    a = 10.0 ** (half_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / float(sr)
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)
    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    return signal.sosfiltfilt(sos, x.astype(np.float64), axis=-1).astype(np.float32)


def _vocal_syllabic_score(audio: np.ndarray, sr: int) -> float:
    """Estimate speech/singing 3-7 Hz syllabic modulation energy in 300-3400 Hz band."""
    mono = _to_stereo_f32(audio).mean(axis=0).astype(np.float64)
    if mono.size < int(0.5 * sr):
        return 0.0
    sos = signal.butter(3, [300.0 / (0.5 * sr), min(0.95, 3400.0 / (0.5 * sr))], btype="bandpass", output="sos")
    band = signal.sosfiltfilt(sos, mono)
    hop = max(64, int(round(0.010 * sr)))  # 100 Hz envelope rate
    n_frm = band.size // hop
    if n_frm < 16:
        return 0.0
    env = np.sqrt(np.mean(band[: n_frm * hop].reshape(n_frm, hop) ** 2, axis=1) + 1e-12)
    env -= np.mean(env)
    f_env = np.fft.rfftfreq(env.size, d=hop / float(sr))
    p_env = np.abs(np.fft.rfft(env)) ** 2
    tot = float(np.sum(p_env)) + 1e-12
    syl = float(np.sum(p_env[(f_env >= 3.0) & (f_env <= 7.0)]))
    return round(syl / tot, 4)


def _impulsive_low_perc_rms_db(mono: np.ndarray, sr: int) -> float:
    """Measure impulsive <150 Hz percussive transient RMS above a 150 ms local median floor.

    Slow-moving sub-bass drones and cello beds stay close to the local median floor,
    whereas acoustic/electronic kick transients spike >10 dB within <120 ms.
    """
    sos_low = signal.butter(4, 150.0 / (0.5 * sr), btype="lowpass", output="sos")
    low_band = signal.sosfiltfilt(sos_low, mono)
    hop = max(128, int(round(0.010 * sr)))
    n_frm = mono.size // hop
    if n_frm < 8:
        return _rms_db(low_band)
    low_env = np.sqrt(np.mean(low_band[: n_frm * hop].reshape(n_frm, hop) ** 2, axis=1) + 1e-12)
    local_floor = median_filter(low_env, size=min(15, n_frm | 1))
    low_trans = np.maximum(0.0, low_env - local_floor)
    return 20.0 * math.log10(float(np.sqrt(np.mean(low_trans**2) + 1e-12)))


def _sustained_mid_high_ratio(mono: np.ndarray, sr: int) -> float:
    """Wiener-masked HPSS harmonic energy share in the 220-4500 Hz orchestral/vocal band."""
    n_fft = min(4096, max(512, mono.size))
    if n_fft % 2 != 0:
        n_fft -= 1
    freqs, _, zxx = signal.stft(mono, fs=sr, nperseg=n_fft, noverlap=3 * (n_fft // 4), window="hann")
    mag = np.abs(zxx)
    mid_mask = (freqs >= 220.0) & (freqs <= 4500.0)
    mag_mid = mag[mid_mask, :]
    if mag_mid.shape[1] < 5:
        return 0.5
    kt = min(15, mag_mid.shape[1] | 1)
    kf = min(15, mag_mid.shape[0] | 1)
    harm = median_filter(mag_mid, size=(1, kt))
    perc = median_filter(mag_mid, size=(kf, 1))
    h2 = harm**2
    p2 = perc**2
    mask_h = h2 / (h2 + p2 + 1e-12)
    e_h = float(np.sum((mag_mid * mask_h) ** 2))
    e_p = float(np.sum((mag_mid * (1.0 - mask_h)) ** 2))
    return e_h / (e_h + e_p + 1e-12)


def decide_separation_policy(
    audio: np.ndarray,
    sr: int,
    intent: str = "overdub",
    precomputed_stems: dict[str, np.ndarray] | None = None,
    gate_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Enforce Separate-Less policy, Gate R4 (exposed solo), and vocal-free sum_other_plus_vocals.

    Upstream Gate Contract:
      - Gates R1 (swing JND 0.08), R2 (tempo stretch ratio in [0.80, 1.35]), and
        R3 (downbeat-PC collision) are enforced upstream by Epic E2 (`collision_matrix.py`).
        Passing a refused `gate_report` (`r1_refused`, `r2_refused`, `r3_refused`, or
        `allow_stack == False`) short-circuits separation immediately.
      - Epic E3 owns Gate R4 (exposed sustained solo detection calibrated at
        `low_perc_delta_db < -14.0` dB AND `sustained_mid_high_ratio > 0.70` — exposed
        orchestral solos keep impulsive kick energy >14 dB below full RMS, while
        beat-driven mixes stay within -4 to -11 dB) plus the +/-2.0 st acoustic pitch cap.
    """
    if gate_report is not None:
        upstream_refused = bool(
            gate_report.get("r1_refused")
            or gate_report.get("r2_refused")
            or gate_report.get("r3_refused")
            or (gate_report.get("allow_stack") is False)
        )
        if upstream_refused:
            return {
                "separate": False,
                "r4_exposed_solo": False,
                "upstream_gate_refused": True,
                "strategy": "transition_required_by_upstream_gate",
                "sum_other_plus_vocals": False,
                "max_pitch_shift_st": 0.0,
                "reason": "Upstream E2 gate (R1/R2/R3) refused concurrent stacking; switch to DJ transition",
            }

    intent_norm = intent.strip().lower()
    if intent_norm == "full_eq_swap":
        return {
            "separate": False,
            "r4_exposed_solo": False,
            "upstream_gate_refused": False,
            "strategy": "raw_lr24_master",
            "sum_other_plus_vocals": False,
            "max_pitch_shift_st": 0.0,
            "reason": "LR24 isolator beats stem separation",
        }

    stereo = _to_stereo_f32(audio)
    full_rms = _rms_db(stereo)
    mono = stereo.mean(axis=0).astype(np.float64)

    # Measure impulsive low-band percussion and HPSS sustained harmonic ratio consistently
    # whether precomputed Demucs drums are supplied or operating directly on raw audio.
    if precomputed_stems and "drums" in precomputed_stems:
        drums_mono = _to_stereo_f32(precomputed_stems["drums"]).mean(axis=0).astype(np.float64)
        low_perc_rms = max(_impulsive_low_perc_rms_db(drums_mono, sr), _rms_db(drums_mono) - 3.0)
    else:
        low_perc_rms = _impulsive_low_perc_rms_db(mono, sr)
    sustained_ratio = _sustained_mid_high_ratio(mono, sr)

    low_perc_delta = low_perc_rms - full_rms
    r4_exposed = bool(sustained_ratio > R4_SUSTAINED_RATIO_THRESH and low_perc_delta < R4_LOW_PERC_DELTA_DB_THRESH)
    if r4_exposed:
        return {
            "separate": False,
            "r4_exposed_solo": True,
            "upstream_gate_refused": False,
            "strategy": "raw_48khz_master_ab_cut",
            "sum_other_plus_vocals": False,
            "max_pitch_shift_st": 0.0,
            "sustained_mid_high_ratio": round(float(sustained_ratio), 4),
            "low_perc_delta_db": round(float(low_perc_delta), 2),
            "reason": "Gate R4: exposed solo instrument lacks heavy drums; raw master beats U-Net separation",
        }

    if precomputed_stems and "vocals" in precomputed_stems and "other" in precomputed_stems:
        voc_score = _vocal_syllabic_score(precomputed_stems["vocals"], sr)
    else:
        voc_score = _vocal_syllabic_score(stereo, sr)
    sum_other_plus_vocals = bool(voc_score < 0.22)

    return {
        "separate": True,
        "r4_exposed_solo": False,
        "upstream_gate_refused": False,
        "strategy": "htdemucs_other_plus_vocals" if sum_other_plus_vocals else "htdemucs_standard",
        "sum_other_plus_vocals": sum_other_plus_vocals,
        "max_pitch_shift_st": 2.0,
        "sustained_mid_high_ratio": round(float(sustained_ratio), 4),
        "low_perc_delta_db": round(float(low_perc_delta), 2),
        "vocal_syllabic_score": voc_score,
        "reason": "Heavy percussive accompaniment requires separation",
    }


def _apollo_checkpoint_path(cache_dir: Path) -> Path | None:
    apollo_dir = cache_dir / "apollo"
    if not apollo_dir.is_dir():
        return None
    for ext in ("*.ckpt", "*.pt", "*.pth", "*.safetensors"):
        matches = sorted(apollo_dir.rglob(ext))
        if matches:
            return matches[0]
    return None


def _try_apollo_restore(stereo: np.ndarray, sr: int, ckpt_path: Path) -> tuple[np.ndarray, bool, str, str | None]:
    """Optional hook for user-local JusperLee/Apollo (arXiv:2409.08514, CC-BY-SA-4.0) inference."""
    try:
        apollo_mod = importlib.import_module("apollo")
        restore_fn = getattr(apollo_mod, "restore_audio", None)
        if callable(restore_fn):
            out = restore_fn(stereo, sr, checkpoint=str(ckpt_path))
            return _to_stereo_f32(out), True, "apollo_local_checkpoint", None
        warn_msg = "Apollo module loaded without callable restore_audio"
    except Exception as exc:
        warn_msg = f"{type(exc).__name__}: {exc}"
    logger.warning("Apollo restore failed (%s): %s", ckpt_path, warn_msg)
    warnings.warn(f"Apollo restore failed ({ckpt_path}): {warn_msg}", RuntimeWarning, stacklevel=2)
    return stereo, False, "apollo_restore_failed_using_mit_fallback", warn_msg


def _mit_multiband_restore(
    stereo: np.ndarray, sr: int, raw_donor_audio: np.ndarray | None
) -> tuple[np.ndarray, dict[str, Any]]:
    """100% MIT Multi-Band De-Ringing & Spectral-Tilt Restorer."""
    out = stereo.copy()
    target_h2w = harsh_to_warm_db(raw_donor_audio, sr) if raw_donor_audio is not None else -9.5

    total_warm_boost = 0.0
    total_ring_cut = 0.0
    for _ in range(4):
        cur_h2w = harsh_to_warm_db(out, sr)
        excess_db = cur_h2w - target_h2w
        if excess_db <= 0.5:
            break
        warm_rem = MAX_TOTAL_WARM_BOOST_DB - total_warm_boost
        cut_rem = MAX_TOTAL_DERING_CUT_DB - total_ring_cut
        if warm_rem <= 1e-3 and cut_rem <= 1e-3:
            break
        warm_step = min(warm_rem, 1.8, max(0.0, 0.35 * excess_db))
        cut_step = min(cut_rem, 3.2, max(0.6, 0.75 * excess_db))
        if warm_step > 1e-3:
            out = _zero_phase_peaking(out, sr, 230.0, 0.65, +warm_step)
            total_warm_boost += warm_step
        if cut_step > 1e-3:
            out = _zero_phase_peaking(out, sr, 2350.0, 0.65, -cut_step)
            out = _zero_phase_peaking(out, sr, 1700.0, 0.80, -0.40 * cut_step)
            out = _zero_phase_peaking(out, sr, 3300.0, 0.80, -0.40 * cut_step)
            total_ring_cut += cut_step

    # Sign-symmetric odd-order harmonic air restoration > 8 kHz when U-Net band-limited;
    # odd-order saturation avoids DC offset, and >8 kHz HPF strips low/DC sidebands cleanly.
    air_restored = False
    if raw_donor_audio is not None and sr >= 24000:
        ref = _to_stereo_f32(raw_donor_audio)
        sos_hi = signal.butter(3, 8000.0 / (0.5 * sr), btype="highpass", output="sos")
        hi_ref = _rms_db(signal.sosfiltfilt(sos_hi, ref))
        hi_out = _rms_db(signal.sosfiltfilt(sos_hi, out))
        if hi_ref - hi_out > 6.0 and out.shape[1] >= 128:
            sos_mid = signal.butter(3, [2500.0 / (0.5 * sr), 6500.0 / (0.5 * sr)], btype="bandpass", output="sos")
            src = signal.sosfiltfilt(sos_mid, out)
            harm = np.tanh(src * 1.8) - 0.5 * src * np.abs(src)
            air = signal.sosfiltfilt(sos_hi, harm)
            air_gain = min(0.14, 10.0 ** ((hi_ref - hi_out - 9.0) / 20.0) * 0.05)
            out = out + air.astype(np.float32) * air_gain
            air_restored = True

    final_h2w = harsh_to_warm_db(out, sr)
    return out, {
        "warm_boost_db": round(total_warm_boost, 2),
        "deringing_cut_db": round(total_ring_cut, 2),
        "air_exciter_applied": air_restored,
        "harsh_to_warm_db_before": round(harsh_to_warm_db(stereo, sr), 2),
        "harsh_to_warm_db_after": round(final_h2w, 2),
        "harsh_to_warm_db_delta": round(final_h2w - target_h2w, 2),
    }


def restore_separated_stem(
    stem_audio: np.ndarray,
    sr: int,
    raw_donor_audio: np.ndarray | None = None,
    model_cache_dir: str | Path | None = None,
    allow_apollo_download: bool = False,
    pitch_shift_st: float = 0.0,
    stretch_ratio: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Restore U-Net stem quality with optional Apollo MSR hook or 100% MIT restorer."""
    out = _to_stereo_f32(stem_audio)
    cache_dir = Path(model_cache_dir).expanduser().resolve() if model_cache_dir else default_models_dir()

    if abs(pitch_shift_st) > 2.0:
        raise ValueError(f"Pitch shift {pitch_shift_st:+.2f} st exceeds safe +/-2.0 st acoustic formant limit")
    if abs(pitch_shift_st) > 1e-4 or abs(stretch_ratio - 1.0) > 1e-4:
        try:
            import pedalboard
        except ImportError as exc:
            raise RuntimeError(
                "Pitch-shifting requires Spotify pedalboard (`pip install pedalboard`)."
            ) from exc

        out = pedalboard.time_stretch(
            out,
            sr,
            stretch_factor=float(stretch_ratio),
            pitch_shift_in_semitones=float(pitch_shift_st),
            high_quality=True,
            transient_mode="smooth",
            transient_detector="soft",
            preserve_formants=True,
        ).astype(np.float32)

    ckpt_path = _apollo_checkpoint_path(cache_dir)
    apollo_used = False
    apollo_status = "not_installed_using_mit_restorer"
    apollo_warning: str | None = None
    if ckpt_path is not None:
        out, apollo_used, apollo_status, apollo_warning = _try_apollo_restore(out, sr, ckpt_path)
    elif allow_apollo_download:
        apollo_status = "download_deferred_to_setup_using_mit_restorer"

    out, dsp_meta = _mit_multiband_restore(out, sr, raw_donor_audio)

    # Brickwall safety ceiling <= -1.0 dBTP
    os4 = signal.resample_poly(out.astype(np.float64), 4, 1, axis=1)
    tp = float(np.max(np.abs(os4)))
    ceil = 10.0 ** (-1.0 / 20.0)
    if tp > ceil:
        out = (out * (ceil / tp)).astype(np.float32)

    meta: dict[str, Any] = {
        "backend": "apollo_plus_mit" if apollo_used else "mit_multiband_restorer",
        "apollo": {
            "repo_id": APOLLO_REPO_ID,
            "paper": APOLLO_ARXIV,
            "license": APOLLO_LICENSE_TAG,
            "checkpoint_found": ckpt_path is not None,
            "status": apollo_status,
            "cache_dir": str(cache_dir / "apollo"),
        },
        "preserve_formants": True,
        "pitch_shift_st": float(pitch_shift_st),
        "stretch_ratio": float(stretch_ratio),
        **dsp_meta,
    }
    if apollo_warning is not None:
        meta["apollo_warning"] = apollo_warning
    return out, meta
