# SPDX-License-Identifier: MIT OR Apache-2.0
"""
CueDeck E2 - Downbeat Pitch-Class Collision Matrix.

Role-asymmetric, bar-level collision gating for modal / non-Western harmony
where Camelot / major-minor Krumhansl templates fail (e.g. Phrygian Dominant
vs Harmonic Minor vs Dorian).

Primitive: downbeat HPCP argmax per bar for LEAD vs BED; refuse if their
PCs form {b2<->2, 3<->b3, b7<->7} intervals on simultaneous downbeats.

Pipeline:
  1. Beat/downbeat extraction (beat_this -> librosa fallback).
  2. 36-bin HPCP (cos^2-weighted) -> 12-bin chroma, L2 norm, per downbeat.
  3. SPD fingerprint for modal_hint.
  4. Bass-f0 pedal tracker (librosa.pyin, 25-180 Hz).
  5. R1 swing gate (sub-beat offbeat onset position; |delta| > 0.08 -> refuse).
  6. R2 tempo gate (ratio outside [0.80, 1.35] -> refuse).
  7. R3 downbeat-PC collision matrix (>=3 shared PCs & 0 collisions required).
  8. R4 exposed-solo delegated to E3 (stem_restoration.decide_separation_policy).
  9. Role asymmetry: score(a_lead_b_bed) != score(b_lead_a_bed) returned.
 10. 12-semitone bed-shift sweep: best scoring shift returned for downstream
     pitch_match_deck_b hint.

Budget: <15 s CPU for an 8-bar overlap (~16 s audio each side).
"""
from __future__ import annotations

import logging
import math
from typing import List, Optional, Tuple

import numpy as np
import scipy.signal as _sps

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Collision interval set (mod-12): b2<->2 == {1, 11}; 3<->b3 == {1, 11};
# b7<->7 == {1, 11}. All three collapse to interval class 1 (semitone).
# ---------------------------------------------------------------------------
_COLLISION_INTERVALS = {1, 11}


# ===========================================================================
# 1. Beat & downbeat extraction
# ===========================================================================

def _extract_beats(
    audio: np.ndarray, sr: int, beats_per_bar: int
) -> Tuple[np.ndarray, np.ndarray, float, str]:
    """Return (beat_times_s, downbeat_times_s, tempo_bpm, source_tag)."""
    import librosa

    try:
        from beat_this.inference import Audio2Beats  # type: ignore

        model = Audio2Beats(checkpoint_path="final0", device="cpu", dbn=False)
        mono = librosa.to_mono(audio) if audio.ndim > 1 else audio
        beats, downbeats = model(mono.astype(np.float32), sr)
        if len(beats) >= 4:
            if len(downbeats) < 2:
                downbeats = beats[::beats_per_bar]
            iois = np.diff(beats)
            tempo = 60.0 / float(np.median(iois))
            return np.asarray(beats), np.asarray(downbeats), tempo, "beat_this"
    except Exception:
        pass

    tempo, beat_frames = librosa.beat.beat_track(y=audio, sr=sr, units="time")
    beats = np.asarray(beat_frames, dtype=float)
    if len(beats) < 2:
        dur = len(audio) / float(sr)
        tempo = 120.0
        step = 60.0 / tempo
        beats = np.arange(0.0, dur, step)
    downbeats = beats[::beats_per_bar]
    tempo_bpm = float(np.atleast_1d(tempo)[0])
    return beats, downbeats, tempo_bpm, "librosa"


# ===========================================================================
# 2. HPCP (Harte / Gomez 36-bin -> 12-bin chroma)
# ===========================================================================

_HPCP_BINS = 36
_HPCP_F_REF = 440.0


def _hpcp_from_frame(
    audio_frame: np.ndarray, sr: int,
    f_min: float = 100.0, f_max: float = 5000.0,
    peak_floor_db: float = -40.0,
) -> np.ndarray:
    """Return a 12-bin, L2-normed chroma vector from a 36-bin HPCP."""
    if audio_frame.size < 32:
        return np.zeros(12, dtype=np.float32)
    w = np.hanning(len(audio_frame))
    x = audio_frame.astype(np.float64) * w
    nfft = int(2 ** math.ceil(math.log2(max(2048, len(x) * 2))))
    X = np.fft.rfft(x, n=nfft)
    mag = np.abs(X)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)

    band = (freqs >= f_min) & (freqs <= f_max)
    mag = mag[band]
    freqs = freqs[band]
    if mag.size == 0 or mag.max() <= 0:
        return np.zeros(12, dtype=np.float32)

    mag_db = 20.0 * np.log10(mag + 1e-12)
    floor = mag_db.max() + peak_floor_db
    peaks, _ = _sps.find_peaks(mag_db, height=floor)
    if peaks.size == 0:
        return np.zeros(12, dtype=np.float32)

    hpcp = np.zeros(_HPCP_BINS, dtype=np.float64)
    for p in peaks:
        f = freqs[p]
        if f <= 0:
            continue
        semis_from_a4 = 12.0 * math.log2(f / _HPCP_F_REF)
        pc_cont = (semis_from_a4 + 9.0) % 12.0
        bin_cont = pc_cont * (_HPCP_BINS / 12.0)
        for d in range(-2, 3):
            b = int(round(bin_cont + d)) % _HPCP_BINS
            dist_semi = abs(((b - bin_cont + 18) % 36) - 18) / 3.0
            if dist_semi >= 0.5:
                continue
            w_cos = math.cos(math.pi * dist_semi) ** 2
            hpcp[b] += mag[p] * w_cos

    chroma = hpcp.reshape(12, 3).sum(axis=1)
    n = np.linalg.norm(chroma)
    if n > 0:
        chroma = chroma / n
    return chroma.astype(np.float32)


def _downbeat_hpcps(
    audio: np.ndarray, sr: int,
    downbeat_times: np.ndarray, beat_period_s: float,
) -> np.ndarray:
    """Return array of shape (n_downbeats, 12) with one chroma per downbeat."""
    out = []
    n = len(audio)
    win = max(1, int(beat_period_s * sr))
    for t in downbeat_times:
        start = int(t * sr)
        if start >= n:
            break
        end = min(n, start + win)
        frame = audio[start:end]
        out.append(_hpcp_from_frame(frame, sr))
    if not out:
        return np.zeros((0, 12), dtype=np.float32)
    return np.stack(out, axis=0)


def _full_track_chroma_mean(audio: np.ndarray, sr: int) -> np.ndarray:
    """Average 12-bin chroma over the whole track (for scale-PC inference)."""
    import librosa

    y = librosa.to_mono(audio) if audio.ndim > 1 else audio
    try:
        C = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=2048)
    except Exception:
        C = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=2048)
    mean = C.mean(axis=1)
    n = np.linalg.norm(mean)
    return (mean / n).astype(np.float32) if n > 0 else mean.astype(np.float32)


# ===========================================================================
# 3. SPD (Sequential Pitch Distribution) - modal fingerprint
# ===========================================================================

def _spd_features(audio: np.ndarray, sr: int) -> Tuple[np.ndarray, str]:
    """Return (spd_12, modal_hint)."""
    import librosa

    y = librosa.to_mono(audio) if audio.ndim > 1 else audio
    try:
        f0, _, _ = librosa.pyin(
            y, fmin=65.0, fmax=2000.0, sr=sr, frame_length=2048,
        )
        f0 = f0[~np.isnan(f0)]
    except Exception:
        f0 = np.array([])
    if f0.size < 16:
        return np.zeros(12, dtype=np.float32), "unknown"

    semis = 12.0 * np.log2(f0 / _HPCP_F_REF) + 9.0
    pcs = np.mod(np.round(semis).astype(int), 12)
    hist = np.bincount(pcs, minlength=12).astype(np.float32)
    s = hist.sum()
    if s > 0:
        hist = hist / s

    top2 = np.argsort(hist)[::-1][:2]
    adj = abs(int(top2[0]) - int(top2[1])) in (1, 11)
    hint = "non_western" if (hist[top2[0]] >= 0.14 and hist[top2[1]] >= 0.14 and not adj) else "tonal"
    return hist, hint


# ===========================================================================
# 4. Bass-f0 pedal tracker 25-180 Hz
# ===========================================================================

def _bass_pedal_hz(
    audio: np.ndarray, sr: int,
    downbeat_times: np.ndarray,
) -> Optional[float]:
    """Return modal F0 Hz if a sustained bass pedal covers >60% of bars."""
    import librosa

    y = librosa.to_mono(audio) if audio.ndim > 1 else audio
    nyq = sr / 2.0
    try:
        sos = _sps.butter(4, 180.0 / nyq, btype="lowpass", output="sos")
        yl = _sps.sosfilt(sos, y)
    except Exception:
        yl = y

    try:
        f0, voiced, _ = librosa.pyin(
            yl.astype(np.float32), fmin=25.0, fmax=180.0, sr=sr,
            frame_length=4096,
        )
    except Exception:
        return None
    if f0 is None or np.all(np.isnan(f0)):
        return None

    good = f0[~np.isnan(f0)]
    if good.size < 8:
        return None
    rounded = np.round(good).astype(int)
    vals, counts = np.unique(rounded, return_counts=True)
    modal = int(vals[np.argmax(counts)])
    frac = float(np.mean(np.abs(good - modal) <= 2.0))
    if frac < 0.60:
        return None
    near = good[np.abs(good - modal) <= 2.0]
    return float(np.mean(near))


# ===========================================================================
# 5. R1 swing gate (SUB-BEAT offbeat onset position, hop=256)
# ===========================================================================

def _swing_ratio(audio: np.ndarray, sr: int, beats: np.ndarray) -> float:
    """Median offbeat onset position within [0.25, 0.75] of each beat interval.

    `beats` are quarter-note timestamps in seconds (from beat_this or librosa).
    Returns the median sub-beat position of the strongest onset found in the
    middle half of each beat. 0.50 = straight (onset at exact midpoint);
    ~0.667 = 2:1 triplet swing. Returns 0.5 when no reliable offbeat onsets
    are available (treated as 'straight' for R1 gating).

    Rationale: beat_this returns ~quarter-note beats that are near-equispaced
    in both straight and swung material, so IOI-ratio swing detection fails
    (observed inter-beat delta ~1.4e-15 s on real audio). Swing manifests as
    the position of the offbeat onset INSIDE each beat, not between beats.
    """
    import librosa

    if beats is None or len(beats) < 2 or audio is None or audio.size < 256:
        return 0.5

    y = librosa.to_mono(audio) if audio.ndim > 1 else audio
    hop_length = 256
    onset_env = librosa.onset.onset_strength(
        y=y.astype(np.float32), sr=sr, hop_length=hop_length
    )
    hop_sec = hop_length / float(sr)
    if onset_env.size == 0:
        return 0.5

    ratios: List[float] = []
    for i in range(len(beats) - 1):
        t_start = float(beats[i])
        t_end = float(beats[i + 1])
        beat_dur = t_end - t_start
        if beat_dur <= 0.0:
            continue
        lo = int((t_start + 0.25 * beat_dur) / hop_sec)
        hi = int((t_start + 0.75 * beat_dur) / hop_sec)
        if hi <= lo or lo < 0 or hi > onset_env.size:
            continue
        window = onset_env[lo:hi]
        if window.size == 0 or float(np.max(window)) < 1e-6:
            continue
        peak_hop = lo + int(np.argmax(window))
        peak_time = peak_hop * hop_sec
        position = (peak_time - t_start) / beat_dur
        if 0.2 <= position <= 0.8:
            ratios.append(float(position))

    if not ratios:
        return 0.5
    return float(np.median(ratios))


# ===========================================================================
# 7. R3 collision matrix
# ===========================================================================

def _scale_pcs_from_chroma(chroma: np.ndarray, top_k: int = 7) -> List[int]:
    """Return the top-K pitch classes (by mean chroma) - the 'scale PCs'."""
    if chroma.size == 0:
        return []
    idx = np.argsort(chroma)[::-1][:top_k]
    return sorted(int(i) for i in idx)


def _collision_pair_label(lead_pc: int, bed_pc: int) -> Optional[str]:
    """If (lead_pc, bed_pc) implies a classic collision, return a label."""
    interval = (bed_pc - lead_pc) % 12
    if interval not in _COLLISION_INTERVALS:
        return None
    return f"semitone_clash:{lead_pc}->{bed_pc}"


def _role_score(
    lead_down_pcs: List[int], bed_down_pcs: List[int],
    lead_scale_pcs: List[int],
) -> float:
    """Score in [0, 1]: bed downbeats sitting inside lead's scale PCs,
    penalized by any semitone collision on simultaneous downbeats.
    """
    n = min(len(lead_down_pcs), len(bed_down_pcs))
    if n == 0:
        return 0.0
    in_scale = 0
    collisions = 0
    for i in range(n):
        if bed_down_pcs[i] in lead_scale_pcs:
            in_scale += 1
        if _collision_pair_label(lead_down_pcs[i], bed_down_pcs[i]) is not None:
            collisions += 1
    base = in_scale / n
    penalty = 0.25 * (collisions / n)
    return max(0.0, base - penalty)


# ===========================================================================
# 8. R4 exposed-solo delegation (import-REQUIRED, no silent swallowing)
# ===========================================================================

def _r4_delegated(
    audio_a, sr_a, audio_b, sr_b, intent: str = "motif_overlay",
) -> bool:
    """Delegate to stem_restoration.decide_separation_policy using its real
    signature `(audio, sr, intent='overdub')`. Returns True only if BOTH
    tracks are free of exposed-solo flag. ImportError propagates - do NOT
    swallow it; the caller should surface a clean 'R4 cannot be decided'
    rather than fake a pass.
    """
    from stem_restoration import decide_separation_policy  # propagate ImportError

    res_a = decide_separation_policy(audio_a, sr_a, intent=intent)
    res_b = decide_separation_policy(audio_b, sr_b, intent=intent)
    return not (bool(res_a.get("r4_exposed_solo")) or bool(res_b.get("r4_exposed_solo")))


# ===========================================================================
# Public API
# ===========================================================================

def compute_collision_matrix(
    audio_a: np.ndarray, sr_a: int,
    audio_b: np.ndarray, sr_b: int,
    overlap_start_beat_a: float = 0.0,
    overlap_start_beat_b: float = 0.0,
    overlap_bars: int = 8,
    beats_per_bar: int = 4,
    role: str = "a_lead_b_bed",
    r4_exposed_solo_passed: Optional[bool] = None,
    intent: str = "motif_overlay",
) -> dict:
    """See module docstring and E2 spec. Returns a dict of gates + metrics."""
    if role not in ("a_lead_b_bed", "b_lead_a_bed"):
        raise ValueError(f"role must be 'a_lead_b_bed' or 'b_lead_a_bed', got {role!r}")

    # --- 1. Beats / downbeats -----------------------------------------------
    beats_a, downs_a, tempo_a, src_a = _extract_beats(audio_a, sr_a, beats_per_bar)
    beats_b, downs_b, tempo_b, src_b = _extract_beats(audio_b, sr_b, beats_per_bar)

    beat_period_a = 60.0 / tempo_a if tempo_a > 0 else 0.5
    beat_period_b = 60.0 / tempo_b if tempo_b > 0 else 0.5

    def _clip(downs: np.ndarray, start_beat: float, period: float) -> np.ndarray:
        if len(downs) == 0:
            return downs
        start_t = start_beat * period
        return downs[downs >= start_t - 1e-6][:overlap_bars]

    ov_downs_a = _clip(downs_a, overlap_start_beat_a, beat_period_a)
    ov_downs_b = _clip(downs_b, overlap_start_beat_b, beat_period_b)

    # --- 2. HPCPs per downbeat + full-track mean chroma ---------------------
    hpcps_a = _downbeat_hpcps(audio_a, sr_a, ov_downs_a, beat_period_a)
    hpcps_b = _downbeat_hpcps(audio_b, sr_b, ov_downs_b, beat_period_b)
    down_pcs_a = [int(np.argmax(h)) if h.sum() > 0 else -1 for h in hpcps_a]
    down_pcs_b = [int(np.argmax(h)) if h.sum() > 0 else -1 for h in hpcps_b]

    mean_chroma_a = _full_track_chroma_mean(audio_a, sr_a)
    mean_chroma_b = _full_track_chroma_mean(audio_b, sr_b)
    scale_pcs_a = _scale_pcs_from_chroma(mean_chroma_a)
    scale_pcs_b = _scale_pcs_from_chroma(mean_chroma_b)

    # --- 3. SPD features ----------------------------------------------------
    _, modal_hint_a = _spd_features(audio_a, sr_a)
    _, modal_hint_b = _spd_features(audio_b, sr_b)

    # --- 4. Bass-f0 pedal ---------------------------------------------------
    if role == "a_lead_b_bed":
        pedal = _bass_pedal_hz(audio_a, sr_a, ov_downs_a)
    else:
        pedal = _bass_pedal_hz(audio_b, sr_b, ov_downs_b)

    # --- 5. R1 swing gate (sub-beat offbeat onset position) -----------------
    sw_a = _swing_ratio(audio_a, sr_a, beats_a)
    sw_b = _swing_ratio(audio_b, sr_b, beats_b)
    sw_delta = abs(sw_a - sw_b)
    r1 = sw_delta <= 0.08

    # --- 6. R2 tempo gate ---------------------------------------------------
    tempo_ratio = tempo_b / tempo_a if tempo_a > 0 else float("inf")
    r2 = 0.80 <= tempo_ratio <= 1.35

    # --- 7. R3 collision matrix ---------------------------------------------
    if role == "a_lead_b_bed":
        lead_down_pcs, bed_down_pcs = down_pcs_a, down_pcs_b
        lead_scale_pcs = scale_pcs_a
    else:
        lead_down_pcs, bed_down_pcs = down_pcs_b, down_pcs_a
        lead_scale_pcs = scale_pcs_b

    shared_per_bar: List[List[int]] = []
    collisions_per_bar: List[List[Tuple[str, int, int]]] = []
    shared_pc_set: set = set()
    total_collisions = 0
    n_pairs = min(len(lead_down_pcs), len(bed_down_pcs))
    for i in range(n_pairs):
        lp, bp = lead_down_pcs[i], bed_down_pcs[i]
        shared_this: List[int] = []
        coll_this: List[Tuple[str, int, int]] = []
        if lp >= 0 and bp >= 0 and lp == bp:
            shared_this.append(lp)
            shared_pc_set.add(lp)
        lbl = _collision_pair_label(lp, bp) if (lp >= 0 and bp >= 0) else None
        if lbl is not None:
            coll_this.append((lbl, lp, bp))
            total_collisions += 1
        shared_per_bar.append(shared_this)
        collisions_per_bar.append(coll_this)

    r3 = (len(shared_pc_set) >= 3) and (total_collisions == 0)

    # --- 8. R4 delegation ---------------------------------------------------
    if r4_exposed_solo_passed is not None:
        r4 = bool(r4_exposed_solo_passed)
    else:
        r4 = _r4_delegated(audio_a, sr_a, audio_b, sr_b, intent=intent)

    all_pass = bool(r1 and r2 and r3 and r4)

    # --- 9. Role asymmetric scores ------------------------------------------
    score_a_lead = _role_score(down_pcs_a, down_pcs_b, scale_pcs_a)
    score_b_lead = _role_score(down_pcs_b, down_pcs_a, scale_pcs_b)

    # --- 10. 12-semitone bed-shift sweep -----------------------------------
    # Rotate BED's downbeat PCs by `shift` semitones and recompute the role
    # score; return the best shift + score so a downstream caller can decide
    # whether a pitch_match_deck_b nudge is worth the formant cost.
    best_shift = 0
    best_shift_score = float("-inf")
    for shift in range(12):
        rolled_bed = [(pc + shift) % 12 if pc >= 0 else pc for pc in bed_down_pcs]
        s = _role_score(lead_down_pcs, rolled_bed, lead_scale_pcs)
        if s > best_shift_score:
            best_shift_score = s
            best_shift = shift

    # --- refusal reason -----------------------------------------------------
    reason = None
    if not r1:
        reason = f"R1_swing_delta={sw_delta:.3f}>0.08"
    elif not r2:
        reason = f"R2_tempo_ratio={tempo_ratio:.3f}_outside[0.80,1.35]"
    elif not r3:
        reason = (
            f"R3_shared_pcs={len(shared_pc_set)}<3_or_collisions={total_collisions}>0"
        )
    elif not r4:
        reason = "R4_exposed_solo_fail"

    return {
        "r1_swing_gate": bool(r1),
        "r2_tempo_gate": bool(r2),
        "r3_collision_gate": bool(r3),
        "r4_exposed_solo_gate": bool(r4),
        "all_gates_pass": all_pass,
        "downbeat_shared_pcs": shared_per_bar,
        "downbeat_collisions": collisions_per_bar,
        "role_asymmetric_scores": {
            "a_lead_b_bed": float(score_a_lead),
            "b_lead_a_bed": float(score_b_lead),
        },
        "best_semitone_shift": int(best_shift),
        "best_shift_score": float(best_shift_score),
        "metrics": {
            "swing_ratio_a": float(sw_a),
            "swing_ratio_b": float(sw_b),
            "swing_ratio_delta": float(sw_delta),
            "tempo_a_bpm": float(tempo_a),
            "tempo_b_bpm": float(tempo_b),
            "tempo_ratio": float(tempo_ratio),
            "shared_downbeat_pc_count": int(len(shared_pc_set)),
            "collision_count": int(total_collisions),
            "bass_f0_pedal_hz": (float(pedal) if pedal is not None else None),
            "modal_hint_a": modal_hint_a,
            "modal_hint_b": modal_hint_b,
            "beat_source_a": src_a,
            "beat_source_b": src_b,
            "scale_pcs_a": scale_pcs_a,
            "scale_pcs_b": scale_pcs_b,
            "downbeat_pcs_a": down_pcs_a,
            "downbeat_pcs_b": down_pcs_b,
        },
        "refusal_reason": reason,
    }


__all__ = ["compute_collision_matrix"]
