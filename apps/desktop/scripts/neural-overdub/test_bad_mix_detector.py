# SPDX-License-Identifier: MIT OR Apache-2.0
"""Unit tests for E6 Bad-Mix Detector (E8 v0.2 BadMixReport schema & failure modes)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import signal

WORKER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKER_DIR))

import bad_mix_detector as bmd  # noqa: E402

SR = 48000

REQUIRED_METRIC_KEYS = {
    "sethares_roughness_excess_90p",
    "hpcp_correlation",
    "tonnetz_distance",
    "flam_count",
    "mfcc_mahalanobis",
    "spectral_tilt_delta_db_oct",
    "momentary_lufs_jump",
    "short_term_lufs_jump",
    "true_peak_dbtp",
    "psr_drop_db",
    "iacc_delta",
    "mono_sum_cancel_db_max",
    "groove_crosscorr",
    "swing_ratio_delta",
    "harsh_to_warm_db_delta",
    "cocola_score",
    "mert_cosine",
    "audiobox_content_enjoyment_delta",
    "extra_metrics",
}


def _make_harmonic_bed(freqs_hz: list[float], dur_sec: float = 4.0, amp: float = 0.16) -> np.ndarray:
    n = int(round(dur_sec * SR))
    t = np.arange(n, dtype=np.float64) / float(SR)
    sig = np.zeros(n, dtype=np.float64)
    for idx, f0 in enumerate(freqs_hz):
        w = 1.0 / (1.0 + 0.35 * idx)
        sig += w * (
            0.70 * np.sin(2.0 * np.pi * f0 * t)
            + 0.22 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
            + 0.10 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
        )
    sig = (sig / (np.max(np.abs(sig)) + 1e-12)) * amp
    return np.stack([sig, sig * 0.96], axis=0)


def _make_kick_train(beat_times: list[float], dur_sec: float = 4.0, amp: float = 0.45) -> np.ndarray:
    n = int(round(dur_sec * SR))
    out = np.zeros(n, dtype=np.float64)
    k_len = int(round(0.08 * SR))
    kt = np.arange(k_len, dtype=np.float64) / float(SR)
    f_inst = 55.0 + 95.0 * np.exp(-kt / 0.015)
    kick = np.sin(2.0 * np.pi * np.cumsum(f_inst) / float(SR)) * np.exp(-kt / 0.025) * amp
    for bt in beat_times:
        pos = int(round(bt * SR))
        end = min(n, pos + k_len)
        if end > pos:
            out[pos:end] += kick[: end - pos]
    return np.stack([out, out], axis=0)


class TestBadMixDetector(unittest.TestCase):
    def test_clean_equal_power_blend_passes(self) -> None:
        dur = 4.0
        beats = [0.25 + 0.5 * i for i in range(7)]
        pad_a = _make_harmonic_bed([220.0, 261.63, 329.63], dur_sec=dur, amp=0.14)
        pad_b = _make_harmonic_bed([220.0, 261.63, 329.63], dur_sec=dur, amp=0.14)
        kicks = _make_kick_train(beats, dur_sec=dur, amp=0.35)
        track_a = pad_a + kicks
        track_b = pad_b + kicks
        t = np.linspace(0.0, 1.0, track_a.shape[1], dtype=np.float64)[None, :]
        w_a = np.cos(0.5 * np.pi * t)
        w_b = np.sin(0.5 * np.pi * t)
        mix = track_a * w_a + track_b * w_b

        report = bmd.evaluate_transition_mix(mix, track_a, track_b, SR)
        decoded = json.loads(json.dumps(report))
        self.assertEqual(set(decoded.keys()), {"passed", "penalty", "hard_trips", "metrics"})
        self.assertEqual(set(decoded["metrics"].keys()), REQUIRED_METRIC_KEYS)
        self.assertIsNone(decoded["metrics"]["cocola_score"])
        self.assertIsNone(decoded["metrics"]["mert_cosine"])
        self.assertIsNone(decoded["metrics"]["audiobox_content_enjoyment_delta"])
        self.assertIn("lpc_formant_drift_hz", decoded["metrics"]["extra_metrics"])
        self.assertIn("dual_drum_overlap", decoded["metrics"]["extra_metrics"])
        self.assertLessEqual(decoded["metrics"]["mono_sum_cancel_db_max"], 0.0)
        self.assertTrue(decoded["passed"], f"Clean mix failed unexpectedly: {decoded}")
        self.assertLessEqual(decoded["penalty"], 1.5)
        self.assertEqual(decoded["hard_trips"], [])

    def test_22ms_double_kick_flam_trips(self) -> None:
        dur = 4.0
        beats_a = [0.25 + 0.5 * i for i in range(7)]
        beats_b = [t + 0.022 for t in beats_a]
        track_a = _make_kick_train(beats_a, dur_sec=dur, amp=0.34) + _make_harmonic_bed([220.0, 329.63], dur_sec=dur, amp=0.08)
        track_b = _make_kick_train(beats_b, dur_sec=dur, amp=0.34) + _make_harmonic_bed([220.0, 329.63], dur_sec=dur, amp=0.08)
        mix = 0.55 * track_a + 0.55 * track_b

        report = bmd.evaluate_transition_mix(mix, track_a, track_b, SR)
        self.assertFalse(report["passed"])
        self.assertIn("flam", report["hard_trips"], f"Expected 'flam' trip, got {report}")
        self.assertGreaterEqual(report["metrics"]["flam_count"], 2)

    def test_nokia_bandpass_spike_trips(self) -> None:
        dur = 4.0
        raw_ref = _make_harmonic_bed([196.0, 293.66, 392.0], dur_sec=dur, amp=0.18)
        sos_hp = signal.butter(4, 520.0 / (0.5 * SR), btype="highpass", output="sos")
        thinned = signal.sosfiltfilt(sos_hp, raw_ref, axis=-1)
        n = raw_ref.shape[1]
        t = np.arange(n, dtype=np.float64) / float(SR)
        ring_2k5 = 0.20 * np.sin(2.0 * np.pi * 2500.0 * t)
        mix = thinned + np.stack([ring_2k5, ring_2k5], axis=0)

        report = bmd.evaluate_transition_mix(mix, raw_ref, raw_ref, SR, raw_donor_ref=raw_ref)
        self.assertFalse(report["passed"])
        self.assertIn("nokia_bandpass_spike", report["hard_trips"], f"Expected nokia_bandpass_spike, got {report}")
        self.assertGreater(report["metrics"]["harsh_to_warm_db_delta"], 1.5)

    def test_minor_second_harmonic_collision_trips(self) -> None:
        dur = 4.0
        track_a = _make_harmonic_bed([293.66, 440.0], dur_sec=dur, amp=0.18)
        track_b = _make_harmonic_bed([311.13, 466.16], dur_sec=dur, amp=0.18)
        mix = 0.55 * track_a + 0.55 * track_b

        report = bmd.evaluate_transition_mix(mix, track_a, track_b, SR)
        self.assertFalse(report["passed"])
        self.assertTrue(
            any(tag in report["hard_trips"] for tag in ("sethares_roughness", "harmonic_clash", "tonnetz_clash")),
            f"Expected harmonic/roughness clash trip, got {report}",
        )

    def test_lufs_jump_4_5db_trips(self) -> None:
        dur = 8.0
        base = _make_harmonic_bed([220.0, 261.63, 329.63], dur_sec=dur, amp=0.12)
        track_a = base.copy()
        track_b = base * (10.0 ** (4.5 / 20.0))
        mix = base.copy()
        mid = mix.shape[1] // 2
        mix[:, mid:] *= 10.0 ** (4.5 / 20.0)

        report = bmd.evaluate_transition_mix(mix, track_a, track_b, SR)
        self.assertFalse(report["passed"])
        self.assertTrue(
            any(tag in report["hard_trips"] for tag in ("lufs_jump", "short_term_lufs_jump")),
            f"Expected loudness jump trip, got {report}",
        )
        self.assertGreater(report["metrics"]["momentary_lufs_jump"], 3.0)

    def test_inverted_phase_cancellation_trips(self) -> None:
        dur = 4.0
        mono = _make_harmonic_bed([220.0, 329.63], dur_sec=dur, amp=0.18)[0]
        track_a = np.stack([mono, mono], axis=0)
        track_b = np.stack([mono, mono], axis=0)
        mix_inverted = np.stack([mono, -mono], axis=0)

        report = bmd.evaluate_transition_mix(mix_inverted, track_a, track_b, SR)
        self.assertFalse(report["passed"])
        self.assertIn("mono_phase_cancel", report["hard_trips"], f"Expected mono_phase_cancel, got {report}")
        self.assertLess(report["metrics"]["mono_sum_cancel_db_max"], -3.0)

    def test_non_finite_audio_raises_value_error(self) -> None:
        clean = np.zeros((2, 4096), dtype=np.float64)
        bad = clean.copy()
        bad[0, 128] = np.nan
        with self.assertRaises(ValueError):
            bmd.evaluate_transition_mix(bad, clean, clean, SR)
        bad_inf = clean.copy()
        bad_inf[1, 64] = np.inf
        with self.assertRaises(ValueError):
            bmd.evaluate_transition_mix(clean, bad_inf, clean, SR)

    def test_sequential_handoff_skips_concurrent_clashes_but_enforces_lufs_and_flam(self) -> None:
        dur = 4.0
        # Broadband harmonic pads in D4 vs D#4 (minor-2nd apart) with matching spectral tilt
        track_a = _make_harmonic_bed([146.83, 220.0, 293.66, 440.0, 587.33, 880.0], dur_sec=dur, amp=0.16)
        track_b = _make_harmonic_bed([155.56, 233.08, 311.13, 466.16, 622.25, 932.33], dur_sec=dur, amp=0.16)
        # Sequential non-overlapping handoff across the midpoint with 40ms smooth seam
        n = track_a.shape[1]
        mid = n // 2
        xf = int(round(0.04 * SR))
        seq_mix = np.zeros_like(track_a)
        seq_mix[:, :mid] = track_a[:, :mid]
        seq_mix[:, mid:] = track_b[:, mid:]
        w = np.linspace(0.0, 1.0, xf, dtype=np.float64)[None, :]
        seq_mix[:, mid - xf // 2 : mid - xf // 2 + xf] = (
            track_a[:, mid - xf // 2 : mid - xf // 2 + xf] * (1.0 - w)
            + track_b[:, mid - xf // 2 : mid - xf // 2 + xf] * w
        )
        detector = bmd.BadMixDetector()
        rep_seq = detector.evaluate(seq_mix, track_a, track_b, SR, sequential_handoff=True)
        self.assertTrue(rep_seq["passed"], f"Sequential handoff should pass without concurrent clash trips: {rep_seq}")
        self.assertEqual(rep_seq["hard_trips"], [])
        self.assertEqual(rep_seq["metrics"]["extra_metrics"]["dual_drum_overlap"], 0.0)

        # Loudness jump must STILL trip even when sequential_handoff=True
        seq_loud = seq_mix.copy()
        seq_loud[:, mid:] *= 10.0 ** (4.5 / 20.0)
        rep_loud = detector.evaluate(seq_loud, track_a, track_b, SR, sequential_handoff=True)
        self.assertFalse(rep_loud["passed"])
        self.assertTrue(any(t in rep_loud["hard_trips"] for t in ("lufs_jump", "short_term_lufs_jump")))


if __name__ == "__main__":
    unittest.main()
