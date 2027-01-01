# SPDX-License-Identifier: MIT OR Apache-2.0
"""CueDeck transition-technique planner (E7).

Routes a measured key/BPM gap plus upstream E2/E3/E6 analysis results into
one of seven transition techniques, emitting a JSON blob shaped for the
E8 v0.2 ``TransitionPlan`` / Rust ``TransitionAnalysis`` schema.

Selection ladder (Q2b research table, first match wins):
    r4_exposed_solo AND |k|>2  -> riser_freeze_colddrop (nothing to reset to)
    r4_exposed_solo            -> drum_reset_bar
    abs(swing_delta) > 0.08    -> drum_reset_bar
    collision_count > 0        -> drum_reset_bar
    |k| <= 2, tempo% <= 6      -> eq_swap
    |k| <= 2, 6 < tempo% <= 12 -> varispeed
    |k| <= 2, tempo% > 12      -> halftime_pivot
    2 < |k| <= 5               -> pedal_drone
    |k| >  5 (incl. tritone)   -> riser_freeze_colddrop
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

SCHEMA_VERSION = "cddp-automation/0.1"

TECHNIQUES = (
    "eq_swap",
    "varispeed",
    "halftime_pivot",
    "drum_reset_bar",
    "pedal_drone",
    "riser_freeze_colddrop",
    "motif_overlay",
)

_PC_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")

# Reference fundamentals for the pedal drone octave stack. The previous bug
# anchored on 55 Hz (A1) with PC=0 -> that placed PC=0 on A instead of C.
# Correct anchors: C1 = 32.703196 Hz, C2 = 65.406391 Hz. The pedal is
# rendered as C1(PC), C2(PC), C3(PC) so PC=0 -> C/C/C and PC=5 -> F/F/F.
_C1_HZ = 32.703196
_C2_HZ = 65.406391

# -INF sentinel used in lane keyframes for EQ cuts. Rust `ParamLane::clamp_safe`
# on EqLowDb/EqMidDb/EqHighDb preserves negative infinity, but JSON cannot
# serialize `-inf`, so we emit a finite -40 dB "effective -inf" floor.
_EQ_FLOOR_DB = -40.0

# Opposite deck lookup for crossfade lanes (outgoing on `anchor`, incoming on next).
_NEXT_DECK = {
    "DeckA": "DeckB",
    "DeckB": "DeckA",
    "DeckC": "DeckD",
    "DeckD": "DeckC",
}


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def _masker_dir(override_dir: Optional[Path | str] = None) -> Path:
    if override_dir is not None:
        out = Path(override_dir)
        out.mkdir(parents=True, exist_ok=True)
        return out
    env_dir = os.environ.get("CUEDECK_MASKER_DIR")
    if env_dir:
        out = Path(env_dir)
        out.mkdir(parents=True, exist_ok=True)
        return out
    base = os.environ.get("LOCALAPPDATA")
    if not base:
        base = str(Path.home() / "AppData" / "Local")
    out = Path(base) / "CueDeck" / "maskers"
    out.mkdir(parents=True, exist_ok=True)
    return out


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def _wrap_semitones(delta_st: float) -> float:
    """Signed shortest semitone distance, wrapped to [-6, 6]."""
    return ((float(delta_st) + 6.0) % 12.0) - 6.0


def _tempo_gap_pct(a: float, b: float) -> float:
    lo = min(float(a), float(b))
    if lo <= 0.0:
        raise ValueError(f"non-positive BPM: a={a} b={b}")
    return abs(float(b) - float(a)) / lo * 100.0


def _seconds_per_beat(bpm: float) -> float:
    return 60.0 / float(bpm)


# ---------------------------------------------------------------------------
# WAV synthesis
# ---------------------------------------------------------------------------

def _write_wav(path: Path, samples: np.ndarray, sr: int) -> None:
    samples = np.clip(samples, -1.0, 1.0).astype(np.float32, copy=False)
    sf.write(str(path), samples, sr, subtype="PCM_16")
    if not path.exists() or path.stat().st_size == 0:
        raise IOError(f"masker WAV write failed: {path}")


def _render_pedal_drone(
    dest_pc: int,
    tempo_bpm: float = 120.0,
    length_beats: float = 8.0,
    plan_id: str = "test",
    label: str = "pedal_drone",
    sr: int = 48000,
    return_samples: bool = False,
    masker_dir: Optional[Path | str] = None,
) -> Any:
    """Sine stack at destination PC + 2 harmonic octaves with slow AM.

    Anchors on C1 = 32.703 Hz: PC=0 -> C (32.7/65.4/130.8 Hz),
    PC=5 -> F (43.65/87.31/174.62 Hz), etc.

    Returns the WAV Path by default; when `return_samples=True` returns
    (samples, sr) for in-memory FFT testing without touching disk.
    """
    dest_pc = int(dest_pc) % 12
    f0_low = _C1_HZ * (2.0 ** (dest_pc / 12.0))          # fundamental, C1-anchored
    f0_oct = _C2_HZ * (2.0 ** (dest_pc / 12.0))          # 1st octave up
    f0_2oct = 2.0 * f0_oct                               # 2nd octave up
    dur = float(length_beats) * _seconds_per_beat(tempo_bpm)
    n = int(round(sr * dur))
    if n <= 0:
        n = 1
    t = np.arange(n, dtype=np.float64) / sr
    y = (
        0.55 * np.sin(2 * math.pi * f0_low * t)
        + 0.30 * np.sin(2 * math.pi * f0_oct * t)
        + 0.15 * np.sin(2 * math.pi * f0_2oct * t)
    )
    am = 1.0 + 0.12 * np.sin(2 * math.pi * 0.25 * t)      # 0.25 Hz tremolo
    y = y * am
    env = np.ones_like(y)
    ar = min(int(0.02 * sr), n // 4)
    if ar > 0:
        env[:ar] = np.linspace(0.0, 1.0, ar)
        env[-ar:] = np.linspace(1.0, 0.0, ar)
    y = y * env * 0.7

    if return_samples:
        return y.astype(np.float32), sr

    path = _masker_dir(masker_dir) / f"{label}_{plan_id}.wav"
    _write_wav(path, y, sr)
    return path


def _render_white_noise_riser(
    bars: int, tempo_bpm: float, beats_per_bar: int,
    plan_id: str, label: str, sr: int = 48000,
    masker_dir: Optional[Path | str] = None,
) -> Path:
    dur = bars * beats_per_bar * _seconds_per_beat(tempo_bpm)
    n = int(round(sr * dur))
    rng = np.random.default_rng(0xC0DEDEAD)
    noise = rng.standard_normal(n).astype(np.float64)

    cutoffs = np.geomspace(200.0, 8000.0, n)
    y = np.empty(n, dtype=np.float64)
    prev = 0.0
    two_pi = 2.0 * math.pi
    dt = 1.0 / sr
    for i in range(n):
        rc = 1.0 / (two_pi * cutoffs[i])
        alpha = dt / (rc + dt)
        prev = prev + alpha * (noise[i] - prev)
        y[i] = prev

    peak = np.max(np.abs(y)) or 1.0
    y = y / peak
    ramp = np.linspace(0.0, 1.0, n) ** 2
    y = y * ramp * 0.9
    path = _masker_dir(masker_dir) / f"{label}_{plan_id}.wav"
    _write_wav(path, y, sr)
    return path


def _render_reverb_tail_freeze(
    beats: float, tempo_bpm: float, plan_id: str, label: str, sr: int = 48000,
    masker_dir: Optional[Path | str] = None,
) -> Path:
    dur = beats * _seconds_per_beat(tempo_bpm)
    n = int(round(sr * dur))
    rng = np.random.default_rng(0xFEEDFACE)
    white = rng.standard_normal(n).astype(np.float64)
    pink = np.cumsum(white)
    pink = pink - np.mean(pink)
    peak = np.max(np.abs(pink)) or 1.0
    pink = pink / peak
    env = np.linspace(1.0, 0.0, n) ** 1.5
    y = pink * env * 0.8
    path = _masker_dir(masker_dir) / f"{label}_{plan_id}.wav"
    _write_wav(path, y, sr)
    return path


# ---------------------------------------------------------------------------
# Decision ladder
# ---------------------------------------------------------------------------

def _select_technique(
    key_delta_mod: float,
    tempo_gap_pct: float,
    r4_exposed_solo: bool,
    swing_delta: float,
    collision_count: int,
) -> str:
    # HIGH #5: R4 + large key gap -> riser (drum-reset makes no sense on a
    # drumless solo plus a 4+-semitone jump).
    if r4_exposed_solo and abs(float(key_delta_mod)) > 2.0:
        return "riser_freeze_colddrop"
    if r4_exposed_solo:
        return "drum_reset_bar"
    if abs(float(swing_delta)) > 0.08:
        return "drum_reset_bar"
    if int(collision_count) > 0:
        return "drum_reset_bar"

    abs_k = abs(float(key_delta_mod))
    if abs_k <= 2.0:
        if tempo_gap_pct <= 6.0:
            return "eq_swap"
        if tempo_gap_pct <= 12.0:
            return "varispeed"
        return "halftime_pivot"
    if abs_k <= 5.0:
        return "pedal_drone"
    return "riser_freeze_colddrop"


# ---------------------------------------------------------------------------
# Lane builders
# ---------------------------------------------------------------------------

def _kf(beat_offset: float, value: float, curve: str = "linear") -> Dict[str, Any]:
    return {"beat_offset": float(beat_offset), "value": float(value), "curve": curve}


def _lane(deck: str, target: str, keyframes: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {"deck": deck, "target": target, "keyframes": keyframes}


def _build_lanes_eq_swap(
    outgoing: str, incoming: str, fade_bars: int, beats_per_bar: int,
) -> List[Dict[str, Any]]:
    total = float(fade_bars * beats_per_bar)
    # Staggered high/mid/low cut on outgoing; inverse (low/mid/high in) on incoming.
    # Boundary points scaled to total length so caller can override fade_bars.
    def _t(frac: float) -> float:
        return round(total * frac, 6)
    lanes = [
        _lane(outgoing, "fader", [_kf(0.0, 1.0, "s_curve"), _kf(total, 0.0, "s_curve")]),
        _lane(incoming, "fader", [_kf(0.0, 0.0, "s_curve"), _kf(total, 1.0, "s_curve")]),
        # Outgoing EQ cuts: high (0 -> 1/4), mid (1/4 -> 5/8), low (5/8 -> 1).
        _lane(outgoing, "eq_high_db", [_kf(_t(0.0), 0.0, "linear"), _kf(_t(0.25), _EQ_FLOOR_DB, "linear")]),
        _lane(outgoing, "eq_mid_db",  [_kf(_t(0.25), 0.0, "linear"), _kf(_t(0.625), _EQ_FLOOR_DB, "linear")]),
        _lane(outgoing, "eq_low_db",  [_kf(_t(0.625), 0.0, "linear"), _kf(total, _EQ_FLOOR_DB, "linear")]),
        # Incoming EQ opens: low (0 -> 3/8), mid (3/8 -> 3/4), high (3/4 -> 1).
        _lane(incoming, "eq_low_db",  [_kf(0.0, _EQ_FLOOR_DB, "linear"), _kf(_t(0.375), 0.0, "linear")]),
        _lane(incoming, "eq_mid_db",  [_kf(_t(0.375), _EQ_FLOOR_DB, "linear"), _kf(_t(0.75), 0.0, "linear")]),
        _lane(incoming, "eq_high_db", [_kf(_t(0.75), _EQ_FLOOR_DB, "linear"), _kf(total, 0.0, "linear")]),
        # Shared-room dynamic unmask: triangular 0 -> 4.5 -> 0 over middle half.
        _lane(outgoing, "unmask_depth_db", [_kf(_t(0.25), 0.0, "linear"), _kf(_t(0.5), 4.5, "linear"), _kf(_t(0.75), 0.0, "linear")]),
        _lane(incoming, "unmask_depth_db", [_kf(_t(0.25), 0.0, "linear"), _kf(_t(0.5), 4.5, "linear"), _kf(_t(0.75), 0.0, "linear")]),
        _lane(outgoing, "room_send_db",    [_kf(_t(0.25), -120.0, "linear"), _kf(_t(0.5), -18.0, "linear"), _kf(_t(0.75), -120.0, "linear")]),
        _lane(incoming, "room_send_db",    [_kf(_t(0.25), -120.0, "linear"), _kf(_t(0.5), -18.0, "linear"), _kf(_t(0.75), -120.0, "linear")]),
    ]
    return lanes


def _build_lanes_varispeed(
    outgoing: str, incoming: str, ramp_beats: float,
    tempo_a: float, tempo_b: float,
) -> List[Dict[str, Any]]:
    target_ratio = float(tempo_b) / float(tempo_a) if tempo_a > 0 else 1.0
    # clamp ratio to ParamLane::PitchRatio safe range [0.5, 2.0]
    target_ratio = max(0.5, min(2.0, target_ratio))
    lanes = [
        _lane(outgoing, "pitch_ratio", [_kf(0.0, 1.0, "s_curve"), _kf(ramp_beats, target_ratio, "s_curve")]),
        _lane(outgoing, "filter", [_kf(0.0, 0.0, "linear"), _kf(ramp_beats / 2.0, 0.5, "linear"), _kf(ramp_beats, 0.0, "linear")]),
        _lane(incoming, "filter", [_kf(0.0, 0.0, "linear"), _kf(ramp_beats / 2.0, 0.5, "linear"), _kf(ramp_beats, 0.0, "linear")]),
        _lane(outgoing, "fader", [_kf(0.0, 1.0, "s_curve"), _kf(ramp_beats, 0.0, "s_curve")]),
        _lane(incoming, "fader", [_kf(0.0, 0.0, "s_curve"), _kf(ramp_beats, 1.0, "s_curve")]),
    ]
    return lanes


def _build_lanes_halftime_pivot(outgoing: str, incoming: str) -> List[Dict[str, Any]]:
    # 1-beat lead-in: drop outgoing drums + bass; incoming opens filter.
    # At beat 1 (pivot downbeat): hard cut (1-frame fader swap).
    lanes = [
        _lane(outgoing, "stem_drums", [_kf(0.0, 1.0, "linear"), _kf(1.0, 0.0, "linear")]),
        _lane(outgoing, "stem_bass",  [_kf(0.0, 1.0, "linear"), _kf(1.0, 0.0, "linear")]),
        _lane(incoming, "filter",     [_kf(0.0, 0.5, "linear"), _kf(1.0, 0.0, "linear")]),
        # Hard-cut fader swap at pivot downbeat (duration clamped to 0.01 beats by Rust)
        _lane(outgoing, "fader", [_kf(1.0, 1.0, "linear"), _kf(1.01, 0.0, "linear")]),
        _lane(incoming, "fader", [_kf(1.0, 0.0, "linear"), _kf(1.01, 1.0, "linear")]),
    ]
    return lanes


def _build_lanes_drum_reset(
    outgoing: str, incoming: str, beats_per_bar: int,
) -> List[Dict[str, Any]]:
    bar = float(beats_per_bar)
    # For 1 bar: outgoing keeps drums but kills bass/vocals/other.
    # Hard cut at end of bar. No fader crossfade.
    lanes = [
        _lane(outgoing, "stem_bass",   [_kf(0.0, 1.0, "linear"), _kf(0.01, 0.0, "linear")]),
        _lane(outgoing, "stem_vocals", [_kf(0.0, 1.0, "linear"), _kf(0.01, 0.0, "linear")]),
        _lane(outgoing, "stem_other",  [_kf(0.0, 1.0, "linear"), _kf(0.01, 0.0, "linear")]),
        _lane(outgoing, "stem_drums",  [_kf(0.0, 1.0, "linear"), _kf(bar, 1.0, "linear")]),
        _lane(outgoing, "fader", [_kf(bar, 1.0, "linear"), _kf(bar + 0.01, 0.0, "linear")]),
        _lane(incoming, "fader", [_kf(bar, 0.0, "linear"), _kf(bar + 0.01, 1.0, "linear")]),
    ]
    return lanes


def _build_lanes_pedal_drone(
    outgoing: str, incoming: str, beats_per_bar: int, duration_bars: int,
) -> List[Dict[str, Any]]:
    total = float(duration_bars * beats_per_bar)
    half = total / 2.0
    lanes = [
        # Outgoing: HPF rises to make room for pedal; fader ducks slow (not off).
        _lane(outgoing, "filter", [_kf(0.0, 0.0, "s_curve"), _kf(total, 0.6, "s_curve")]),
        _lane(outgoing, "fader",  [_kf(0.0, 1.0, "s_curve"), _kf(total, 0.2, "s_curve")]),
        # Incoming: S-curve in.
        _lane(incoming, "fader",  [_kf(0.0, 0.0, "s_curve"), _kf(total, 1.0, "s_curve")]),
        # Shared room: triangular -120 -> -6 -> -24 so both sit in the pedal's room.
        _lane(outgoing, "room_send_db", [_kf(0.0, -120.0, "linear"), _kf(half, -6.0, "linear"), _kf(total, -24.0, "linear")]),
        _lane(incoming, "room_send_db", [_kf(0.0, -120.0, "linear"), _kf(half, -6.0, "linear"), _kf(total, -24.0, "linear")]),
    ]
    return lanes


def _build_lanes_riser_colddrop(
    outgoing: str, incoming: str, beats_per_bar: int,
    riser_bars: int, freeze_beats: float, silence_beats: float,
) -> List[Dict[str, Any]]:
    riser_end = float(riser_bars * beats_per_bar)
    freeze_end = riser_end + float(freeze_beats)
    drop_beat = freeze_end + float(silence_beats)
    lanes = [
        # Riser phase: HPF climbs to the sky, fader ducks.
        _lane(outgoing, "filter", [_kf(0.0, 0.0, "exponential"), _kf(riser_end, 0.8, "exponential")]),
        _lane(outgoing, "fader",  [_kf(0.0, 1.0, "exponential"), _kf(riser_end, 0.3, "exponential")]),
        # Freeze tail: outgoing ducks to zero; room open.
        _lane(outgoing, "fader",       [_kf(riser_end, 0.3, "linear"), _kf(freeze_end, 0.0, "linear")]),
        _lane(outgoing, "room_send_db", [_kf(riser_end, -6.0, "linear"), _kf(freeze_end, 0.0, "linear")]),
        # Silence gap: incoming held at 0.
        _lane(incoming, "fader", [_kf(0.0, 0.0, "linear"), _kf(drop_beat, 0.0, "linear")]),
        # Cold drop: 1-frame slam to full on incoming, filter reset.
        _lane(incoming, "fader",  [_kf(drop_beat, 0.0, "linear"), _kf(drop_beat + 0.01, 1.0, "linear")]),
        _lane(incoming, "filter", [_kf(drop_beat, 0.0, "linear"), _kf(drop_beat + 0.01, 0.0, "linear")]),
    ]
    return lanes


# ---------------------------------------------------------------------------
# technique_params + maskers + lanes
# ---------------------------------------------------------------------------

def _build_params_maskers_lanes(
    technique: str,
    key_delta_mod: float,
    outgoing_root_pc: int,
    dest_root_pc: Optional[int],
    tempo_a_bpm: float,
    tempo_b_bpm: float,
    plan_id: str,
    anchor_deck: str,
    beats_per_bar: int,
    masker_dir: Optional[Path | str] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    outgoing = anchor_deck
    incoming = _NEXT_DECK.get(anchor_deck, "DeckB")

    if technique == "eq_swap":
        params: Dict[str, Any] = {"fade_bars": 16}
        lanes = _build_lanes_eq_swap(outgoing, incoming, params["fade_bars"], beats_per_bar)
        return params, [], lanes

    if technique == "varispeed":
        direction = "down" if key_delta_mod < 0 else "up"
        ramp_beats = 8.0
        params = {"ramp_bars": 8, "pitch_direction": direction}
        lanes = _build_lanes_varispeed(outgoing, incoming, ramp_beats, tempo_a_bpm, tempo_b_bpm)
        return params, [], lanes

    if technique == "halftime_pivot":
        params = {"pivot_point": "downbeat"}
        lanes = _build_lanes_halftime_pivot(outgoing, incoming)
        return params, [], lanes

    if technique == "drum_reset_bar":
        params = {"drum_only_bars": 1}
        lanes = _build_lanes_drum_reset(outgoing, incoming, beats_per_bar)
        return params, [], lanes

    if technique == "pedal_drone":
        # BLOCKER #3(a): destination PC is OUTGOING_ROOT + KEY_DELTA (mod 12),
        # NOT the raw delta.
        if dest_root_pc is None:
            dest_pc = (int(outgoing_root_pc) + int(round(key_delta_mod))) % 12
        else:
            dest_pc = int(dest_root_pc) % 12
        pc_name = _PC_NAMES[dest_pc]
        label = f"pedal_drone_{pc_name}"
        length_beats = 8.0
        wav_path = _render_pedal_drone(
            dest_pc=dest_pc,
            tempo_bpm=tempo_b_bpm,
            length_beats=length_beats,
            plan_id=plan_id,
            label=label,
            masker_dir=masker_dir,
        )
        duration_bars = 2
        params = {
            "pedal_pitch_class": dest_pc,
            "duration_bars": duration_bars,
            "filter_sweep": True,
        }
        masker = {
            "deck": anchor_deck,
            "slot": 4,
            "wav_path": str(wav_path),
            "start_beat_offset": 0.0,
            "length_beats": length_beats,
            "gain": 0.4,
            "room_send_db": -6.0,
            "label": label,
            "instrument": "pedal_pitch_drone",
        }
        lanes = _build_lanes_pedal_drone(outgoing, incoming, beats_per_bar, duration_bars)
        return params, [masker], lanes

    if technique == "riser_freeze_colddrop":
        riser_bars = 4
        freeze_beats = 2.0
        silence_beats = 0.5
        riser_label = "white_noise_riser"
        freeze_label = "reverb_tail_freeze"
        riser_path = _render_white_noise_riser(
            bars=riser_bars, tempo_bpm=tempo_a_bpm, beats_per_bar=beats_per_bar,
            plan_id=plan_id, label=riser_label, masker_dir=masker_dir,
        )
        freeze_path = _render_reverb_tail_freeze(
            beats=freeze_beats, tempo_bpm=tempo_a_bpm,
            plan_id=plan_id, label=freeze_label, masker_dir=masker_dir,
        )
        params = {
            "riser_bars": riser_bars,
            "freeze_tail_beats": freeze_beats,
            "silence_beats": silence_beats,
        }
        maskers = [
            {
                "deck": anchor_deck, "slot": 4, "wav_path": str(riser_path),
                "start_beat_offset": 0.0,
                "length_beats": float(riser_bars * beats_per_bar),
                "gain": 0.6, "room_send_db": -3.0,
                "label": riser_label, "instrument": "white_noise_riser",
            },
            {
                "deck": anchor_deck, "slot": 5, "wav_path": str(freeze_path),
                "start_beat_offset": float(riser_bars * beats_per_bar),
                "length_beats": freeze_beats,
                "gain": 0.4, "room_send_db": 0.0,
                "label": freeze_label, "instrument": "reverb_tail_freeze",
            },
        ]
        lanes = _build_lanes_riser_colddrop(
            outgoing, incoming, beats_per_bar,
            riser_bars, freeze_beats, silence_beats,
        )
        return params, maskers, lanes

    if technique == "motif_overlay":
        # Planner emits only maskers + schema envelope for user-initiated overlays.
        return {}, [], []

    raise ValueError(f"unknown technique: {technique}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def plan_transition(
    key_delta_st: float,
    tempo_a_bpm: float,
    tempo_b_bpm: float,
    r4_exposed_solo: bool,
    swing_delta: float,
    collision_count: int,
    plan_id: str,
    anchor_deck: str,
    anchor_bar: int,
    beats_per_bar: int = 4,
    outgoing_root_pc: int = 0,
    dest_root_pc: Optional[int] = None,
    masker_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Select the transition technique and emit an E8 v0.2 TransitionPlan dict."""
    if anchor_deck not in ("DeckA", "DeckB", "DeckC", "DeckD"):
        raise ValueError(f"anchor_deck must be DeckA..DeckD, got {anchor_deck!r}")
    if beats_per_bar <= 0:
        raise ValueError(f"beats_per_bar must be positive, got {beats_per_bar}")

    key_delta_mod = _wrap_semitones(key_delta_st)
    tempo_gap = _tempo_gap_pct(tempo_a_bpm, tempo_b_bpm)

    technique = _select_technique(
        key_delta_mod=key_delta_mod,
        tempo_gap_pct=tempo_gap,
        r4_exposed_solo=r4_exposed_solo,
        swing_delta=swing_delta,
        collision_count=collision_count,
    )

    params, maskers, lanes = _build_params_maskers_lanes(
        technique=technique,
        key_delta_mod=key_delta_mod,
        outgoing_root_pc=outgoing_root_pc,
        dest_root_pc=dest_root_pc,
        tempo_a_bpm=tempo_a_bpm,
        tempo_b_bpm=tempo_b_bpm,
        plan_id=plan_id,
        anchor_deck=anchor_deck,
        beats_per_bar=beats_per_bar,
        masker_dir=masker_dir,
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "plan_id": plan_id,
        "anchor_deck": anchor_deck,
        "anchor_bar": int(anchor_bar),
        "technique": technique,
        "technique_params": params,
        "lanes": lanes,
        "pre_rendered_maskers": maskers,
        "bad_mix_report": None,
        "plan_hash": None,
    }
