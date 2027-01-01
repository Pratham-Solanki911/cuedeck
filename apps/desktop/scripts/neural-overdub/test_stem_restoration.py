# SPDX-License-Identifier: MIT OR Apache-2.0
"""Unit tests for E3 Separate-Less Policy & Multi-Band Stem Restoration."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

WORKER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKER_DIR))

import stem_restoration as sr_mod  # noqa: E402

SR = 48000


class TestStemRestoration(unittest.TestCase):
    def test_full_eq_swap_skips_separation(self) -> None:
        t = np.arange(SR * 2, dtype=np.float32) / SR
        audio = np.stack([0.2 * np.sin(2.0 * np.pi * 220.0 * t)] * 2, axis=0)
        pol = sr_mod.decide_separation_policy(audio, SR, intent="full_eq_swap")
        self.assertFalse(pol["separate"])
        self.assertEqual(pol["strategy"], "raw_lr24_master")

    def test_upstream_r1_r3_gate_refusal_short_circuits(self) -> None:
        t = np.arange(SR * 2, dtype=np.float32) / SR
        audio = np.stack([0.2 * np.sin(2.0 * np.pi * 220.0 * t)] * 2, axis=0)
        pol = sr_mod.decide_separation_policy(
            audio,
            SR,
            intent="overdub",
            gate_report={"r3_refused": True, "allow_stack": False},
        )
        self.assertFalse(pol["separate"])
        self.assertTrue(pol["upstream_gate_refused"])
        self.assertEqual(pol["strategy"], "transition_required_by_upstream_gate")

    def test_r4_exposed_solo_gate_synthetic(self) -> None:
        t = np.arange(SR * 4, dtype=np.float32) / SR
        vib = 0.0008 * np.sin(2.0 * np.pi * 5.5 * t)
        f0 = 349.23
        violin = (
            0.30 * np.sin(2.0 * np.pi * f0 * (t + vib))
            + 0.16 * np.sin(2.0 * np.pi * 2.0 * f0 * (t + vib))
            + 0.09 * np.sin(2.0 * np.pi * 3.0 * f0 * (t + vib))
        ).astype(np.float32)
        solo_stereo = np.stack([violin, violin], axis=0)
        pol_syn = sr_mod.decide_separation_policy(solo_stereo, SR, intent="motif_overlay")
        self.assertFalse(pol_syn["separate"], f"Expected R4 skip on exposed violin, got {pol_syn}")
        self.assertTrue(pol_syn["r4_exposed_solo"])
        self.assertEqual(pol_syn["strategy"], "raw_48khz_master_ab_cut")
        self.assertEqual(pol_syn["max_pitch_shift_st"], 0.0)

    def test_real_exposed_solo_outro_fires_r4(self) -> None:
        solo_wav = os.environ.get("CUEDECK_TEST_SOLO_WAV")
        if not solo_wav:
            self.skipTest(
                "Optional local audio fixture not in open-source git tree; set CUEDECK_TEST_SOLO_WAV to run"
            )
        solo_path = Path(solo_wav)
        if not solo_path.is_file():
            self.skipTest(f"Optional fixture missing at {solo_path}")
        data, sr_file = sf.read(
            str(solo_path), start=int(139.8 * SR), frames=int(9.0 * SR), dtype="float32", always_2d=True
        )
        pol_real = sr_mod.decide_separation_policy(data.T, sr_file, intent="motif_overlay")
        self.assertFalse(pol_real["separate"], f"Expected R4 on exposed solo outro 139.8-148.8s, got {pol_real}")
        self.assertTrue(pol_real["r4_exposed_solo"])

    def test_instrumental_bgm_sets_sum_other_plus_vocals(self) -> None:
        dur = 3.0
        n = int(SR * dur)
        t = np.arange(n, dtype=np.float32) / SR
        sig = 0.14 * np.sin(2.0 * np.pi * 349.23 * t)
        k_len = int(0.08 * SR)
        kt = np.arange(k_len, dtype=np.float32) / SR
        kick = 0.60 * np.sin(2.0 * np.pi * (55.0 + 90.0 * np.exp(-kt / 0.015)) * kt) * np.exp(-kt / 0.025)
        for idx in range(6):
            pos = int(idx * 0.5 * SR)
            sig[pos : pos + k_len] += kick[: min(k_len, n - pos)]
        bgm = np.stack([sig, sig], axis=0)
        pol = sr_mod.decide_separation_policy(bgm, SR, intent="overdub")
        self.assertTrue(pol["separate"], f"Heavy drum BGM should separate: {pol}")
        self.assertTrue(pol["sum_other_plus_vocals"])

    def test_restore_separated_stem_cures_nasal_ringtone_spike(self) -> None:
        n = int(SR * 4.0)
        t = np.arange(n, dtype=np.float64) / float(SR)
        raw = (
            0.34 * np.sin(2.0 * np.pi * 220.0 * t)
            + 0.24 * np.sin(2.0 * np.pi * 440.0 * t)
            + 0.14 * np.sin(2.0 * np.pi * 880.0 * t)
            + 0.05 * np.sin(2.0 * np.pi * 2200.0 * t)
            + 0.02 * np.sin(2.0 * np.pi * 9500.0 * t)
        )
        raw_st = np.stack([raw, raw], axis=0).astype(np.float32)

        # Degrade into realistic +6 dB nasal bandpass: thin <280 Hz warmth, add +2.4 kHz spike, roll off >8.2 kHz
        sos_hp = signal.butter(2, 280.0 / (0.5 * SR), btype="highpass", output="sos")
        sos_lp = signal.butter(4, 8200.0 / (0.5 * SR), btype="lowpass", output="sos")
        degraded = signal.sosfiltfilt(sos_lp, signal.sosfiltfilt(sos_hp, raw_st, axis=-1), axis=-1)
        spike = 0.11 * np.sin(2.0 * np.pi * 2400.0 * t)
        degraded = (degraded + np.stack([spike, spike], axis=0)).astype(np.float32)

        before_delta = sr_mod.harsh_to_warm_db(degraded, SR) - sr_mod.harsh_to_warm_db(raw_st, SR)
        self.assertGreater(before_delta, 4.5, f"Fixture must start degraded (>+4.5 dB), got {before_delta}")

        restored, meta = sr_mod.restore_separated_stem(degraded, SR, raw_donor_audio=raw_st, pitch_shift_st=1.0)
        self.assertEqual(restored.shape, degraded.shape)
        self.assertFalse(np.isnan(restored).any())
        self.assertTrue(meta["preserve_formants"])
        self.assertIn("CC-BY-SA-4.0", meta["apollo"]["license"])
        self.assertLessEqual(meta["harsh_to_warm_db_delta"], 1.0, f"Restored delta still too harsh: {meta}")
        self.assertLessEqual(meta["warm_boost_db"], sr_mod.MAX_TOTAL_WARM_BOOST_DB)
        self.assertLessEqual(meta["deringing_cut_db"], sr_mod.MAX_TOTAL_DERING_CUT_DB)

        with self.assertRaises(ValueError):
            sr_mod.restore_separated_stem(degraded, SR, pitch_shift_st=-4.0)

    def test_apollo_checkpoint_failure_emits_diagnostic_warning(self) -> None:
        t = np.arange(SR * 2, dtype=np.float32) / SR
        audio = np.stack([0.1 * np.sin(2.0 * np.pi * 220.0 * t)] * 2, axis=0)
        with tempfile.TemporaryDirectory() as tmp:
            apollo_dir = Path(tmp) / "apollo"
            apollo_dir.mkdir(parents=True)
            (apollo_dir / "dummy.ckpt").write_bytes(b"corrupt")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _, meta = sr_mod.restore_separated_stem(audio, SR, model_cache_dir=tmp)
            self.assertEqual(meta["apollo"]["status"], "apollo_restore_failed_using_mit_fallback")
            self.assertIn("apollo_warning", meta)
            self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))


if __name__ == "__main__":
    unittest.main()
