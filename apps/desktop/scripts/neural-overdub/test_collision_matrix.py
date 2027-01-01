# SPDX-License-Identifier: MIT OR Apache-2.0
"""Unit tests for collision_matrix.compute_collision_matrix.

Two tiers:
  - `test_synthetic_*` - synthetic click/tone fixtures (fast; no external audio).
  - `test_e2_integration_*` - optional real-audio regressions driven by env vars
    `CUEDECK_TEST_TRACK_A_WAV` and `CUEDECK_TEST_SOLO_WAV`. If unset, they skip
    cleanly (never silent). These tests catch bugs synthetic fixtures cannot
    (R4 delegation signature, sub-beat swing detection on real quarter-note
    beat grids).
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from collision_matrix import compute_collision_matrix  # noqa: E402
import collision_matrix as cm  # noqa: E402


SR = 22050


# ---------------------------------------------------------------------------
# Synthetic signal helpers.
# ---------------------------------------------------------------------------

def _pc_to_freq(pc: int, octave: int = 4) -> float:
    midi = 12 * (octave + 1) + pc
    return 440.0 * (2 ** ((midi - 69) / 12.0))


def _click(duration_s: float, sr: int = SR) -> np.ndarray:
    n = int(duration_s * sr)
    y = np.zeros(n, dtype=np.float32)
    k = min(n, int(0.004 * sr))
    env = np.exp(-np.linspace(0, 8, k))
    y[:k] = env.astype(np.float32)
    return y


def _tone(freq: float, duration_s: float, sr: int = SR, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(duration_s * sr)) / sr
    y = amp * np.sin(2 * np.pi * freq * t).astype(np.float32)
    env_n = min(len(y), int(0.01 * sr))
    env = np.linspace(0, 1, env_n)
    y[:env_n] *= env
    y[-env_n:] *= env[::-1]
    return y


def _build_track(pcs_per_beat, beat_period_s, sr=SR, with_click=True,
                 octave=4, tone_amp=0.4, extra_tones_per_beat=None):
    parts = []
    for i, pc in enumerate(pcs_per_beat):
        tone = _tone(_pc_to_freq(pc, octave), beat_period_s, sr, amp=tone_amp)
        if with_click:
            cl = _click(beat_period_s, sr)
            if len(cl) < len(tone):
                cl = np.pad(cl, (0, len(tone) - len(cl)))
            tone = tone + cl[: len(tone)]
        if extra_tones_per_beat is not None:
            extras = extra_tones_per_beat[i] if i < len(extra_tones_per_beat) else []
            for epc in extras:
                tone = tone + _tone(_pc_to_freq(epc, octave), beat_period_s, sr, amp=tone_amp * 0.6)
        parts.append(tone.astype(np.float32))
    y = np.concatenate(parts)
    peak = np.max(np.abs(y)) + 1e-9
    return (y / peak * 0.9).astype(np.float32)


# ---------------------------------------------------------------------------
# Real-audio fixture loader (LOUD skip on missing).
# ---------------------------------------------------------------------------

def _load_real_audio(env_var: str, start_s: float = 0.0, length_s: float = 0.0):
    """Load `<env_var>` WAV path (segment [start_s, start_s + length_s]).

    Returns (audio_mono_f32, sr) or raises unittest.SkipTest cleanly if the
    env var is unset or the referenced audio file does not exist.
    """
    path = os.environ.get(env_var)
    if not path:
        raise unittest.SkipTest(
            f"Optional local audio fixture {env_var} not set; skipping real-audio integration test."
        )
    if not os.path.exists(path):
        raise unittest.SkipTest(
            f"Optional local audio fixture missing at {path} ({env_var})."
        )
    import soundfile as sf
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1).astype(np.float32)
    if length_s > 0.0:
        s = int(start_s * sr)
        e = int((start_s + length_s) * sr)
        audio = audio[s:e]
    return audio, int(sr)


# ---------------------------------------------------------------------------
# SYNTHETIC tests (fast, no I/O).
# ---------------------------------------------------------------------------

class TestCollisionMatrixSynthetic(unittest.TestCase):

    def test_synthetic_identical_tracks_pass_all_gates(self):
        pcs = [0, 2, 4, 5, 7, 9, 11, 0] * 4
        beat_period = 0.5
        a = _build_track(pcs, beat_period)
        b = a.copy()
        res = compute_collision_matrix(
            a, SR, b, SR,
            overlap_bars=8, beats_per_bar=4,
            role="a_lead_b_bed",
            r4_exposed_solo_passed=True,
        )
        self.assertTrue(res["r1_swing_gate"], f"swing delta={res['metrics']['swing_ratio_delta']}")
        self.assertTrue(res["r2_tempo_gate"], f"tempo ratio={res['metrics']['tempo_ratio']}")
        self.assertEqual(res["metrics"]["collision_count"], 0, res["downbeat_collisions"])
        self.assertTrue(res["r3_collision_gate"])
        self.assertTrue(res["all_gates_pass"], res.get("refusal_reason"))

    def test_synthetic_minor_second_downbeat_collides(self):
        pcs_a = [0] * 32
        pcs_b = [1] * 32
        beat_period = 0.5
        a = _build_track(pcs_a, beat_period)
        b = _build_track(pcs_b, beat_period)
        res = compute_collision_matrix(
            a, SR, b, SR,
            overlap_bars=8, beats_per_bar=4,
            role="a_lead_b_bed",
            r4_exposed_solo_passed=True,
        )
        self.assertFalse(res["r3_collision_gate"])
        self.assertGreaterEqual(res["metrics"]["collision_count"], 8)

    def test_synthetic_large_tempo_gap_refuses(self):
        bp_a = 60.0 / 90.0
        bp_b = 60.0 / 130.0
        pcs = [0, 2, 4, 5] * 8
        a = _build_track(pcs, bp_a)
        b = _build_track(pcs, bp_b)
        res = compute_collision_matrix(
            a, SR, b, SR,
            overlap_bars=8, beats_per_bar=4,
            role="a_lead_b_bed",
            r4_exposed_solo_passed=True,
        )
        self.assertFalse(res["r2_tempo_gate"])
        self.assertFalse(res["all_gates_pass"])

    def test_synthetic_role_asymmetry(self):
        beat_period = 0.5
        pcs_a = [0, 4, 7, 4] * 8
        pcs_b = [0] * 32
        a = _build_track(pcs_a, beat_period)
        b = _build_track(pcs_b, beat_period)
        res = compute_collision_matrix(
            a, SR, b, SR,
            overlap_bars=8, beats_per_bar=4,
            role="a_lead_b_bed",
            r4_exposed_solo_passed=True,
        )
        s_ab = res["role_asymmetric_scores"]["a_lead_b_bed"]
        s_ba = res["role_asymmetric_scores"]["b_lead_a_bed"]
        self.assertNotAlmostEqual(s_ab, s_ba, places=3)

    def test_synthetic_bass_pedal_detected(self):
        rng = np.random.default_rng(42)
        duration_s = 6.0
        t = np.arange(int(duration_s * SR)) / SR
        drone = 0.5 * np.sin(2 * np.pi * 55.0 * t).astype(np.float32)
        beat_period = 0.5
        upper = _build_track([int(rng.integers(0, 12)) for _ in range(12)],
                             beat_period, octave=5, tone_amp=0.25)
        n = min(len(drone), len(upper))
        y_a = (drone[:n] + upper[:n]).astype(np.float32)
        y_b = y_a.copy()
        res = compute_collision_matrix(
            y_a, SR, y_b, SR,
            overlap_bars=4, beats_per_bar=4,
            role="a_lead_b_bed",
            r4_exposed_solo_passed=True,
        )
        pedal = res["metrics"]["bass_f0_pedal_hz"]
        self.assertIsNotNone(pedal)
        self.assertAlmostEqual(pedal, 55.0, delta=2.0)

    def test_synthetic_best_semitone_shift_present(self):
        """Sanity: 12-semitone sweep returns an int shift and a finite score."""
        pcs = [0, 2, 4, 5, 7, 9, 11, 0] * 4
        beat_period = 0.5
        a = _build_track(pcs, beat_period)
        b = _build_track(pcs, beat_period)
        res = compute_collision_matrix(
            a, SR, b, SR,
            overlap_bars=8, beats_per_bar=4,
            role="a_lead_b_bed",
            r4_exposed_solo_passed=True,
        )
        self.assertIn("best_semitone_shift", res)
        self.assertIn("best_shift_score", res)
        self.assertIsInstance(res["best_semitone_shift"], int)
        self.assertGreaterEqual(res["best_semitone_shift"], 0)
        self.assertLess(res["best_semitone_shift"], 12)
        self.assertTrue(np.isfinite(res["best_shift_score"]))


# ---------------------------------------------------------------------------
# REAL-AUDIO integration tests (BLOCKER #2, HIGH #6 anchors).
# ---------------------------------------------------------------------------

class TestCollisionMatrixIntegration(unittest.TestCase):
    """Regression tests against real audio. These are the tests that would
    have caught the BLOCKERs Carbon flagged.
    """

    def test_e2_integration_r4_exposed_solo_blocks_stack(self):
        """BLOCKER #2 anchor: an exposed solo outro (139.8-148.8s) in
        CUEDECK_TEST_SOLO_WAV must fail R4 -> the stack must be refused."""
        solo_audio, sr_solo = _load_real_audio("CUEDECK_TEST_SOLO_WAV", start_s=139.8, length_s=9.0)
        # Build a drum-backed "bed" from an earlier section (0-9 s) of the solo donor track.
        # The point is to verify that when audio_a is an exposed solo, the R4
        # delegation correctly returns False (gate failed) rather than silently
        # swallowing an AttributeError and defaulting to True.
        bed_audio, _ = _load_real_audio("CUEDECK_TEST_SOLO_WAV", start_s=0.0, length_s=9.0)

        res = compute_collision_matrix(
            solo_audio, sr_solo, bed_audio, sr_solo,
            overlap_bars=4, beats_per_bar=4,
            role="a_lead_b_bed",
            # DO NOT pass r4_exposed_solo_passed - we want the delegated path
            # that calls stem_restoration.decide_separation_policy. Setting
            # it to None forces the real delegation.
            r4_exposed_solo_passed=None,
            intent="motif_overlay",
        )
        # Previously: _r4_delegated crashed with AttributeError (passing
        # audio_b as the `intent` str), the bare except swallowed it, and R4
        # falsely passed. Now: the exposed-solo clip must flip R4 to False.
        self.assertFalse(
            res["r4_exposed_solo_gate"],
            msg=(
                f"R4 gate falsely passed on exposed-solo outro. "
                f"Expected r4_exposed_solo_gate=False (stack refused), got True. "
                f"refusal_reason={res.get('refusal_reason')!r}"
            ),
        )
        self.assertFalse(res["all_gates_pass"])

    def test_e2_integration_swing_detector_real_tracks(self):
        """HIGH #6 regression anchor: _swing_ratio must consume AUDIO onsets,
        not just quarter-note beat IOIs.

        The old IOI-based detector fed on `beats` only and returned ratios
        differing by ~1.4e-15 on real audio because beat_this emits
        near-equispaced quarter-note beats regardless of feel. The new
        implementation reads audio onset strength in the middle half of
        each beat and returns the median sub-beat position.

        What we assert on real audio (CUEDECK_TEST_SOLO_WAV vs CUEDECK_TEST_TRACK_A_WAV):
          1. Both outputs lie in [0.25, 0.75] (sub-beat range, not nonsense).
          2. At least one output is strictly != 0.5 (the degenerate default
             returned when no onsets were found - proves the audio path
             ran and found real sub-beat onsets, not that the whole
             detector fell back to its 0.5 safety default).
          3. |delta| strictly exceeds 1e-6 (proves this is NOT the old
             detector's ~1.4e-15 output - the regression anchor).
        """
        solo_track, sr_s = _load_real_audio("CUEDECK_TEST_SOLO_WAV", start_s=0.0, length_s=30.0)
        track_a, sr_a = _load_real_audio("CUEDECK_TEST_TRACK_A_WAV", start_s=0.0, length_s=30.0)

        beats_s, _, _, _ = cm._extract_beats(solo_track, sr_s, beats_per_bar=4)
        beats_a, _, _, _ = cm._extract_beats(track_a, sr_a, beats_per_bar=4)

        sw_solo = cm._swing_ratio(solo_track, sr_s, beats_s)
        sw_track_a = cm._swing_ratio(track_a, sr_a, beats_a)

        # 1. Sub-beat range sanity.
        self.assertTrue(
            0.25 <= sw_solo <= 0.75,
            msg=f"solo fixture swing={sw_solo:.4f} outside [0.25, 0.75]",
        )
        self.assertTrue(
            0.25 <= sw_track_a <= 0.75,
            msg=f"track_a fixture swing={sw_track_a:.4f} outside [0.25, 0.75]",
        )
        # 2. Audio path ran (detector not stuck at 0.5 fallback for both).
        self.assertFalse(
            (abs(sw_solo - 0.5) < 1e-9) and (abs(sw_track_a - 0.5) < 1e-9),
            msg=(
                f"Both tracks returned 0.5 (the no-onset fallback); the "
                f"sub-beat onset path never found anything. solo={sw_solo}, "
                f"track_a={sw_track_a}."
            ),
        )
        # 3. Delta is far above the ~1.4e-15 the old detector produced.
        delta = abs(sw_track_a - sw_solo)
        self.assertGreater(
            delta, 1e-6,
            msg=(
                f"Swing |delta|={delta:.3e} is in the floating-point-noise "
                f"range the old IOI detector produced. solo={sw_solo:.4f}, "
                f"track_a={sw_track_a:.4f}. Sub-beat detector regression anchor."
            ),
        )


if __name__ == "__main__":
    unittest.main()
