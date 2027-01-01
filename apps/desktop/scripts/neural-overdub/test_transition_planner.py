# SPDX-License-Identifier: MIT OR Apache-2.0
"""Unit tests for the E7 transition planner.

Two tiers:
  - `test_synthetic_*`  - schema + ladder regressions on canned inputs.
  - `test_e7_integration_*` - empirical regressions (FFT of the pedal drone,
    lane completeness per technique, R4+large-key ladder, varispeed +
    halftime_pivot lane coverage). These are the tests Carbon's auditor
    said would have caught the BLOCKERs the synthetic suite rubber-stamped.
"""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from transition_planner import (
    SCHEMA_VERSION,
    TECHNIQUES,
    _render_pedal_drone,
    plan_transition,
)

TRANSITION_PLAN_KEYS = {
    "schema_version",
    "plan_id",
    "anchor_deck",
    "anchor_bar",
    "technique",
    "technique_params",
    "lanes",
    "pre_rendered_maskers",
    "bad_mix_report",
    "plan_hash",
}

VALID_CURVES = {"linear", "s_curve", "equal_power_in", "equal_power_cut", "exponential"}


def _base_kwargs(**overrides):
    kw = dict(
        key_delta_st=0.0,
        tempo_a_bpm=128.0,
        tempo_b_bpm=128.0,
        r4_exposed_solo=False,
        swing_delta=0.0,
        collision_count=0,
        plan_id="test-plan",
        anchor_deck="DeckA",
        anchor_bar=16,
        beats_per_bar=4,
    )
    kw.update(overrides)
    return kw


def _assert_lane_shape(tc: unittest.TestCase, lane, technique: str):
    tc.assertIn("deck", lane, f"[{technique}] lane missing 'deck': {lane}")
    tc.assertIn("target", lane, f"[{technique}] lane missing 'target': {lane}")
    tc.assertIn("keyframes", lane, f"[{technique}] lane missing 'keyframes': {lane}")
    tc.assertIn(lane["deck"], ("DeckA", "DeckB", "DeckC", "DeckD"),
                f"[{technique}] bad deck: {lane['deck']}")
    tc.assertIsInstance(lane["target"], str)
    tc.assertGreater(len(lane["target"]), 0)
    tc.assertIsInstance(lane["keyframes"], list)
    tc.assertGreater(len(lane["keyframes"]), 0,
                     f"[{technique}] lane {lane['target']} has empty keyframes")
    for kf in lane["keyframes"]:
        tc.assertIn("beat_offset", kf)
        tc.assertIn("value", kf)
        tc.assertIn("curve", kf)
        tc.assertIsInstance(kf["beat_offset"], float)
        tc.assertIsInstance(kf["value"], float)
        tc.assertIn(kf["curve"], VALID_CURVES,
                    f"[{technique}] curve {kf['curve']!r} not in {VALID_CURVES}")


# ---------------------------------------------------------------------------
# SYNTHETIC tier - schema + ladder on canned inputs.
# ---------------------------------------------------------------------------

class TransitionPlannerSyntheticTests(unittest.TestCase):

    def test_synthetic_small_key_small_tempo_picks_eq_swap(self):
        plan = plan_transition(**_base_kwargs(
            key_delta_st=1.0,
            tempo_a_bpm=128.0,
            tempo_b_bpm=131.84,
            plan_id="t1-eqswap",
        ))
        self.assertEqual(plan["technique"], "eq_swap")
        self.assertEqual(plan["technique_params"], {"fade_bars": 16})
        self.assertEqual(plan["pre_rendered_maskers"], [])

    def test_synthetic_large_key_picks_pedal_drone(self):
        plan = plan_transition(**_base_kwargs(
            key_delta_st=4.0,
            tempo_a_bpm=120.0,
            tempo_b_bpm=122.4,
            plan_id="t2-pedal",
        ))
        self.assertEqual(plan["technique"], "pedal_drone")
        self.assertEqual(len(plan["pre_rendered_maskers"]), 1)
        masker = plan["pre_rendered_maskers"][0]
        self.assertEqual(masker["slot"], 4)
        self.assertEqual(masker["instrument"], "pedal_pitch_drone")
        self.assertIn("pedal_pitch_class", plan["technique_params"])

    def test_synthetic_tritone_picks_riser_freeze_colddrop(self):
        plan = plan_transition(**_base_kwargs(
            key_delta_st=6.0,
            tempo_a_bpm=128.0,
            tempo_b_bpm=140.8,
            plan_id="t3-riser",
        ))
        self.assertEqual(plan["technique"], "riser_freeze_colddrop")
        self.assertEqual(len(plan["pre_rendered_maskers"]), 2)
        slots = sorted(m["slot"] for m in plan["pre_rendered_maskers"])
        self.assertEqual(slots, [4, 5])

    def test_synthetic_exposed_solo_forces_drum_reset(self):
        """Exposed solo + small key gap -> drum_reset_bar (HIGH #5 path 1)."""
        plan = plan_transition(**_base_kwargs(
            key_delta_st=1.0,
            tempo_a_bpm=128.0,
            tempo_b_bpm=128.0,
            r4_exposed_solo=True,
            plan_id="t4-solo",
        ))
        self.assertEqual(plan["technique"], "drum_reset_bar")
        self.assertEqual(plan["technique_params"], {"drum_only_bars": 1})
        self.assertEqual(plan["pre_rendered_maskers"], [])

    def test_synthetic_collision_count_forces_drum_reset(self):
        plan = plan_transition(**_base_kwargs(
            key_delta_st=0.0,
            tempo_a_bpm=128.0,
            tempo_b_bpm=128.0,
            collision_count=2,
            plan_id="t5-collide",
        ))
        self.assertEqual(plan["technique"], "drum_reset_bar")

    def test_synthetic_swing_mismatch_forces_drum_reset(self):
        plan = plan_transition(**_base_kwargs(
            key_delta_st=0.0,
            tempo_a_bpm=128.0,
            tempo_b_bpm=128.0,
            swing_delta=0.15,
            plan_id="t6-swing",
        ))
        self.assertEqual(plan["technique"], "drum_reset_bar")

    def test_synthetic_pre_rendered_masker_wav_exists(self):
        plan = plan_transition(**_base_kwargs(
            key_delta_st=4.0,
            tempo_a_bpm=120.0,
            tempo_b_bpm=122.4,
            plan_id="t7-wav",
        ))
        self.assertEqual(plan["technique"], "pedal_drone")
        masker = plan["pre_rendered_maskers"][0]
        wav_path = Path(masker["wav_path"])
        self.assertTrue(wav_path.exists(), f"missing WAV: {wav_path}")
        self.assertGreater(wav_path.stat().st_size, 0)
        info = sf.info(str(wav_path))
        self.assertEqual(info.samplerate, 48000)

    def test_synthetic_schema_round_trip_matches_e8_v0_2(self):
        plan = plan_transition(**_base_kwargs(
            key_delta_st=1.0,
            tempo_a_bpm=128.0,
            tempo_b_bpm=131.84,
            plan_id="t8-schema",
        ))
        payload = json.loads(json.dumps(plan))
        self.assertEqual(set(payload.keys()), TRANSITION_PLAN_KEYS)
        self.assertEqual(payload["schema_version"], SCHEMA_VERSION)
        self.assertIn(payload["technique"], TECHNIQUES)
        self.assertIsInstance(payload["technique_params"], dict)
        self.assertIsInstance(payload["pre_rendered_maskers"], list)
        self.assertIsInstance(payload["lanes"], list)


# ---------------------------------------------------------------------------
# INTEGRATION tier - the tests that would have caught the BLOCKERs.
# ---------------------------------------------------------------------------

def _fft_dominant_hz(samples: np.ndarray, sr: int, f_lo: float, f_hi: float) -> float:
    """Return frequency (Hz) of the peak magnitude in [f_lo, f_hi]."""
    n = samples.size
    # Zero-pad so bin resolution is <= 0.5 Hz (we need ±1 Hz precision).
    nfft = 1
    while nfft < n or sr / nfft > 0.5:
        nfft *= 2
    X = np.fft.rfft(samples.astype(np.float64), n=nfft)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    mag = np.abs(X)
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(mask):
        return float("nan")
    sub_mag = mag[mask]
    sub_freqs = freqs[mask]
    return float(sub_freqs[int(np.argmax(sub_mag))])


class TransitionPlannerIntegrationTests(unittest.TestCase):
    """BLOCKER #3, #4, HIGH #5 and lane-coverage anchors."""

    # ------ BLOCKER #3: pedal-drone pitch anchor ---------------------------

    def test_e7_integration_pedal_drone_f_fundamental_fft(self):
        """FFT of _render_pedal_drone(dest_pc=5) must show peaks at F1~43.65Hz
        and F2~87.31Hz (±1 Hz). The old code anchored on A1=55Hz with
        PC=5 -> rendered a G#/A-ish drone labelled 'F' - a 9-semitone miss."""
        samples, sr = _render_pedal_drone(
            dest_pc=5, tempo_bpm=120.0, length_beats=16.0, return_samples=True,
        )
        self.assertEqual(sr, 48000)
        # F1 = 43.65395 Hz, F2 = 87.30706 Hz, F3 = 174.6141 Hz
        f1 = _fft_dominant_hz(samples, sr, 30.0, 60.0)
        f2 = _fft_dominant_hz(samples, sr, 70.0, 110.0)
        self.assertAlmostEqual(f1, 43.654, delta=1.0,
                               msg=f"F1 peak = {f1:.3f} Hz, expected 43.654 Hz (+/-1)")
        self.assertAlmostEqual(f2, 87.307, delta=1.0,
                               msg=f"F2 peak = {f2:.3f} Hz, expected 87.307 Hz (+/-1)")

    def test_e7_integration_pedal_drone_csharp_fundamental_fft(self):
        """dest_pc=1 -> C#1 ~ 34.648 Hz, C#2 ~ 69.296 Hz. Previously rendered
        at ~58.27 Hz (A1 * 2^(1/12)) - 9 semitones sharp of C#."""
        samples, sr = _render_pedal_drone(
            dest_pc=1, tempo_bpm=120.0, length_beats=16.0, return_samples=True,
        )
        f1 = _fft_dominant_hz(samples, sr, 25.0, 50.0)
        f2 = _fft_dominant_hz(samples, sr, 55.0, 85.0)
        self.assertAlmostEqual(f1, 34.648, delta=1.0,
                               msg=f"C#1 peak = {f1:.3f} Hz, expected 34.648 Hz (+/-1)")
        self.assertAlmostEqual(f2, 69.296, delta=1.0,
                               msg=f"C#2 peak = {f2:.3f} Hz, expected 69.296 Hz (+/-1)")

    def test_e7_integration_pedal_drone_dest_pc_math_not_raw_delta(self):
        """BLOCKER #3(a): When outgoing_root_pc=1 (C#) and key_delta=+4,
        destination must be PC 5 (F), NOT PC 4 (E)."""
        plan = plan_transition(**_base_kwargs(
            key_delta_st=4.0,
            tempo_a_bpm=120.0,
            tempo_b_bpm=122.4,
            plan_id="t-pc-math",
            outgoing_root_pc=1,  # outgoing in C#
        ))
        self.assertEqual(plan["technique"], "pedal_drone")
        self.assertEqual(
            plan["technique_params"]["pedal_pitch_class"], 5,
            msg=(
                "Destination PC must be (outgoing_root + delta) mod 12, not the "
                "raw delta. outgoing=C#(1), delta=+4 -> F(5). "
                f"Got {plan['technique_params']['pedal_pitch_class']}."
            ),
        )

    # ------ BLOCKER #4: lanes populated per technique ----------------------

    def test_e7_integration_lanes_populated_per_technique(self):
        """All 7 techniques except motif_overlay must emit >0 lanes with
        well-formed keyframes. motif_overlay is explicitly empty (user-driven)."""
        cases = [
            # (technique_label, kwargs, expect_lanes_nonempty)
            ("eq_swap",              dict(key_delta_st=1.0, tempo_a_bpm=128.0, tempo_b_bpm=131.84), True),
            ("varispeed",            dict(key_delta_st=1.0, tempo_a_bpm=100.0, tempo_b_bpm=109.0), True),
            ("halftime_pivot",      dict(key_delta_st=0.0, tempo_a_bpm=70.0,  tempo_b_bpm=140.0), True),
            ("drum_reset_bar",      dict(key_delta_st=0.0, tempo_a_bpm=128.0, tempo_b_bpm=128.0, swing_delta=0.2), True),
            ("pedal_drone",         dict(key_delta_st=4.0, tempo_a_bpm=120.0, tempo_b_bpm=122.4), True),
            ("riser_freeze_colddrop", dict(key_delta_st=6.0, tempo_a_bpm=128.0, tempo_b_bpm=140.8), True),
        ]
        for label, overrides, expect_nonempty in cases:
            plan = plan_transition(**_base_kwargs(plan_id=f"lanes-{label}", **overrides))
            self.assertEqual(plan["technique"], label, f"wrong technique for {label}")
            lanes = plan["lanes"]
            if expect_nonempty:
                self.assertGreater(len(lanes), 0, f"[{label}] lanes=[] (BLOCKER #4)")
            for lane in lanes:
                _assert_lane_shape(self, lane, label)

    # ------ HIGH #5: R4 + large key ladder branch --------------------------

    def test_e7_integration_r4_plus_large_key_picks_riser(self):
        plan_big = plan_transition(**_base_kwargs(
            key_delta_st=4.0,
            r4_exposed_solo=True,
            plan_id="t-r4-largekey",
        ))
        self.assertEqual(
            plan_big["technique"], "riser_freeze_colddrop",
            msg="R4+|k|>2 must route to riser_freeze_colddrop, not drum_reset_bar",
        )
        plan_small = plan_transition(**_base_kwargs(
            key_delta_st=1.0,
            r4_exposed_solo=True,
            plan_id="t-r4-smallkey",
        ))
        self.assertEqual(
            plan_small["technique"], "drum_reset_bar",
            msg="R4+|k|<=2 must still route to drum_reset_bar",
        )

    # ------ Missing-coverage gaps: varispeed + halftime_pivot lanes --------

    def test_e7_integration_varispeed_lanes(self):
        plan = plan_transition(**_base_kwargs(
            key_delta_st=1.0,
            tempo_a_bpm=100.0,
            tempo_b_bpm=109.0,  # 9% gap -> varispeed
            plan_id="t-vari",
        ))
        self.assertEqual(plan["technique"], "varispeed")
        targets = {lane["target"] for lane in plan["lanes"]}
        # pitch_ratio lane is the defining feature of varispeed.
        self.assertIn("pitch_ratio", targets,
                      msg=f"varispeed lanes missing pitch_ratio: {sorted(targets)}")
        self.assertIn("fader", targets)
        # Verify the pitch_ratio lane targets tempo_b/tempo_a and lies in [0.5, 2.0].
        for lane in plan["lanes"]:
            if lane["target"] == "pitch_ratio":
                last = lane["keyframes"][-1]
                self.assertAlmostEqual(last["value"], 109.0 / 100.0, delta=1e-3)
                self.assertGreaterEqual(last["value"], 0.5)
                self.assertLessEqual(last["value"], 2.0)

    def test_e7_integration_halftime_pivot_lanes(self):
        plan = plan_transition(**_base_kwargs(
            key_delta_st=0.0,
            tempo_a_bpm=70.0,
            tempo_b_bpm=140.0,
            plan_id="t-halftime",
        ))
        self.assertEqual(plan["technique"], "halftime_pivot")
        targets = {lane["target"] for lane in plan["lanes"]}
        # Halftime drops drums + bass on the outgoing deck at the pivot.
        self.assertIn("stem_drums", targets,
                      msg=f"halftime lanes missing stem_drums: {sorted(targets)}")
        self.assertIn("stem_bass", targets)
        self.assertIn("fader", targets)

    # ------ Lane value-range safety sanity (ParamLane::clamp_safe) ---------

    def test_e7_integration_lane_values_within_clamp_safe_ranges(self):
        """Every lane keyframe emitted must sit inside the Rust
        ParamLane::clamp_safe hardware-safe range so the Rust side never has
        to silently clip our intent."""
        ranges = {
            "fader": (0.0, 1.0),
            "stem_drums": (0.0, 1.0),
            "stem_bass": (0.0, 1.0),
            "stem_vocals": (0.0, 1.0),
            "stem_other": (0.0, 1.0),
            "dub_echo_send": (0.0, 1.0),
            "filter": (-1.0, 1.0),
            "pitch_ratio": (0.5, 2.0),
            "unmask_depth_db": (0.0, 6.0),
            "room_send_db": (-120.0, 0.0),
            "tilt_db_per_oct": (-3.0, 3.0),
            "eq_low_db": (float("-inf"), 6.0),
            "eq_mid_db": (float("-inf"), 6.0),
            "eq_high_db": (float("-inf"), 6.0),
            "trim_db": (-12.0, 6.0),
        }
        cases = [
            dict(key_delta_st=1.0, tempo_a_bpm=128.0, tempo_b_bpm=131.84, plan_id="clamp-eqswap"),
            dict(key_delta_st=1.0, tempo_a_bpm=100.0, tempo_b_bpm=109.0, plan_id="clamp-vari"),
            dict(key_delta_st=0.0, tempo_a_bpm=70.0, tempo_b_bpm=140.0, plan_id="clamp-half"),
            dict(key_delta_st=0.0, tempo_a_bpm=128.0, tempo_b_bpm=128.0, swing_delta=0.2, plan_id="clamp-drum"),
            dict(key_delta_st=4.0, tempo_a_bpm=120.0, tempo_b_bpm=122.4, plan_id="clamp-pedal"),
            dict(key_delta_st=6.0, tempo_a_bpm=128.0, tempo_b_bpm=140.8, plan_id="clamp-riser"),
        ]
        for case in cases:
            plan = plan_transition(**_base_kwargs(**case))
            tech = plan["technique"]
            for lane in plan["lanes"]:
                tgt = lane["target"]
                if tgt not in ranges:
                    continue
                lo, hi = ranges[tgt]
                for kf in lane["keyframes"]:
                    v = kf["value"]
                    self.assertTrue(
                        lo <= v <= hi,
                        msg=f"[{tech}/{tgt}] value {v} outside [{lo}, {hi}] (unsafe for Rust clamp_safe)",
                    )


if __name__ == "__main__":
    unittest.main()
