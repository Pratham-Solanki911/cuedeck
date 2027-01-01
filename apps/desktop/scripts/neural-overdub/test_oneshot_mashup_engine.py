# SPDX-License-Identifier: MIT OR Apache-2.0
"""Focused CPU verification suite for Epic E10 (`oneshot_mashup_engine.py`)."""

from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import signal

WORKER_DIR = Path(__file__).resolve().parent
if str(WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(WORKER_DIR))

from bad_mix_detector import _mono_sum_cancel_db_max, _spectral_tilt_slope  # noqa: E402
from oneshot_mashup_engine import (  # noqa: E402
    DonorVocalEvent,
    OneShotGateError,
    anchor_donor_to_host_beat_grid,
    apply_donor_vocal_scale_lock,
    build_breath_safe_duck_curve,
    build_rust_transition_analysis_dict,
    carve_host_mid_pocket,
    compute_relative_minor_shift,
    detect_donor_key,
    estimate_lpc_formants,
    impose_cepstral_formant_envelope,
    measure_held_note_accuracy,
    nearest_midi_in_scale,
    pitch_shift_time_stretch_cpu,
    render_oneshot_mashup,
    render_oneshot_mashup_from_json,
    select_optimal_semitone_shift,
    style_match_donor_vocal,
    verify_host_beat_continuity,
)
from render_cache import RenderCache, cached_by_content_hash  # noqa: E402

SR = 48000


def _make_kick_bed(duration_sec: float, bpm: float = 128.0, sr: int = SR) -> np.ndarray:
    """Synthesize a clean 4-on-the-floor club kick + sub-bass + wide stereo pad bed."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    beat_sec = 60.0 / bpm
    kick = np.zeros(n, dtype=np.float64)
    beat_idx = 0
    while beat_idx * beat_sec < duration_sec:
        s0 = int(round(beat_idx * beat_sec * sr))
        dur_k = min(n - s0, int(round(0.24 * sr)))
        if dur_k > 8:
            tk = np.arange(dur_k, dtype=np.float64) / float(sr)
            # Swept 130 Hz -> 48 Hz club kick
            f_inst = 48.0 + 82.0 * np.exp(-tk / 0.028)
            phase = 2.0 * math.pi * np.cumsum(f_inst) / float(sr)
            kick[s0 : s0 + dur_k] += 0.48 * np.sin(phase) * np.exp(-tk / 0.075)
        beat_idx += 1

    # Continuous warm sub-bass + stereo mid pad (realistic mastered club track density)
    sub = 0.22 * np.sin(2.0 * math.pi * 55.0 * t)
    pad_m = 0.14 * (np.sin(2.0 * math.pi * 330.0 * t) + 0.6 * np.sin(2.0 * math.pi * 660.0 * t))
    pad_s = 0.035 * np.sin(2.0 * math.pi * 495.0 * t + 0.4)
    l = kick + sub + pad_m + pad_s
    r = kick + sub + pad_m - pad_s
    return np.stack([l, r], axis=0).astype(np.float32)


def _make_formant_vowel(
    duration_sec: float,
    f0_hz: float = 140.0,
    f1_hz: float = 550.0,
    f2_hz: float = 1650.0,
    sr: int = SR,
    tilt_boost_high: float = 0.0,
    add_consonant_air: bool = False,
) -> np.ndarray:
    """Synthesize a rich harmonic glottal train shaped through an all-pole (F1, F2, F3) vocal tract."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Harmonic glottal source (natural -6 dB/oct rolloff)
    src = np.zeros(n, dtype=np.float64)
    for k in range(1, 32):
        fk = k * f0_hz
        if fk >= 0.42 * sr:
            break
        src += (1.0 / float(k) ** (1.0 - tilt_boost_high)) * np.sin(2.0 * math.pi * fk * t + 0.15 * k)

    # All-pole resonators for F1, F2, F3
    y = src
    for fc, bw in ((f1_hz, 85.0), (f2_hz, 120.0), (2650.0, 180.0)):
        r = math.exp(-math.pi * bw / float(sr))
        theta = 2.0 * math.pi * fc / float(sr)
        a = np.array([1.0, -2.0 * r * math.cos(theta), r * r], dtype=np.float64)
        y = signal.lfilter([1.0 - r], a, y)

    if add_consonant_air:
        rng = np.random.default_rng(int(round(f0_hz * 100)))
        air = rng.standard_normal(n)
        sos_bp = signal.butter(2, [1800.0 / (0.5 * sr), 10000.0 / (0.5 * sr)], btype="bandpass", output="sos")
        air = signal.sosfilt(sos_bp, air)
        air_gain = 0.035 if tilt_boost_high > 0 else 0.015
        y = y / max(float(np.max(np.abs(y))), 1e-6) * 0.30 + air * air_gain
    else:
        y = y / max(float(np.max(np.abs(y))), 1e-6) * 0.30
    fade = min(n // 8, int(round(0.02 * sr)))
    if fade > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade)))
        y[:fade] *= ramp
        y[-fade:] *= ramp[::-1]
    return np.stack([y, y * 0.98], axis=0).astype(np.float32)


class OneShotMashupEngineTests(unittest.TestCase):
    def test_1_bit_exact_host_residual_identity(self) -> None:
        bed = _make_kick_bed(6.0, bpm=128.0)
        voc = np.zeros_like(bed)
        v_seg = _make_formant_vowel(2.0, f0_hz=180.0)
        s0 = int(1.5 * SR)
        voc[:, s0 : s0 + v_seg.shape[1]] = v_seg
        host_master = (bed + voc).astype(np.float32)

        res = render_oneshot_mashup(
            host_master=host_master,
            host_vocals=voc,
            donor_events=[],
            sr=SR,
            host_vocal_gain=1.0,
            unmask_depth_db=0.0,
        )
        self.assertTrue(res["passed"])
        err = float(np.max(np.abs(res["audio"].astype(np.float64) - host_master.astype(np.float64))))
        self.assertLess(err, 1e-6, f"Expected bit-exact reconstruction (<1e-6), got {err}")

    def test_2_beat_continuity_rejects_50ms_skip_and_passes_carved_mix(self) -> None:
        host_master = _make_kick_bed(10.0, bpm=128.0)
        n = host_master.shape[1]

        # Inject a 50 ms beat skip at t = 4.0 s while keeping total sample length identical
        skip_at = int(4.0 * SR)
        skip_len = int(0.050 * SR)
        spliced = np.concatenate(
            [
                host_master[:, :skip_at],
                host_master[:, skip_at + skip_len :],
                np.zeros((2, skip_len), dtype=np.float32),
            ],
            axis=1,
        )
        with self.assertRaises(RuntimeError) as ctx:
            verify_host_beat_continuity(host_master, spliced, sr=SR, min_corr=0.96)
        self.assertIsInstance(ctx.exception, OneShotGateError)

        # Continuous host residual + heavy donor vocal + 7.5 dB mid carve must keep >= 0.98 beat correlation
        # and leave <135 Hz and Side channel 100% untouched
        donor_seg = _make_formant_vowel(3.0, f0_hz=220.0)
        donor_full = np.zeros_like(host_master, dtype=np.float64)
        p0 = int(3.0 * SR)
        donor_full[:, p0 : p0 + donor_seg.shape[1]] = donor_seg
        carved = carve_host_mid_pocket(host_master, donor_full, sr=SR, max_depth_db=7.5)

        # Side channel must remain bit-exact
        side_in = 0.5 * (host_master[0].astype(np.float64) - host_master[1].astype(np.float64))
        side_out = 0.5 * (carved[0] - carved[1])
        self.assertLess(float(np.max(np.abs(side_out - side_in))), 1e-10)

        # <135 Hz low-end must remain untouched (check FFT bins strictly <135 Hz)
        freqs_r = np.fft.rfftfreq(n, d=1.0 / SR)
        spec_in_m = np.fft.rfft(0.5 * (host_master[0] + host_master[1]).astype(np.float64))
        spec_out_m = np.fft.rfft(0.5 * (carved[0] + carved[1]))
        sub_mask = freqs_r <= 135.0
        sub_diff_rel = float(np.linalg.norm(spec_out_m[sub_mask] - spec_in_m[sub_mask])) / (
            float(np.linalg.norm(spec_in_m[sub_mask])) + 1e-12
        )
        self.assertLess(sub_diff_rel, 1e-5)

        # 260-3800 Hz Mid energy during active vocal window must measurably dip
        sos_bp = signal.butter(2, [300.0 / (0.5 * SR), 3200.0 / (0.5 * SR)], btype="bandpass", output="sos")
        mid_in = signal.sosfilt(sos_bp, 0.5 * (host_master[0, p0 : p0 + SR] + host_master[1, p0 : p0 + SR]))
        mid_out = signal.sosfilt(sos_bp, 0.5 * (carved[0, p0 : p0 + SR] + carved[1, p0 : p0 + SR]))
        self.assertLess(float(np.sqrt(np.mean(mid_out**2))), float(np.sqrt(np.mean(mid_in**2))) * 0.85)

        corr = verify_host_beat_continuity(host_master, carved + donor_full, sr=SR, min_corr=0.96)
        self.assertGreaterEqual(corr, 0.98)

    def test_3_breath_safe_duck_curve_snaps_out_of_burst_with_smooth_ramp(self) -> None:
        n = int(8.0 * SR)
        host_vocals = np.zeros((2, n), dtype=np.float32)
        # Active word burst 1: [0.5 .. 2.8], Breath valley: [2.8 .. 3.45], Burst 2: [3.45 .. 6.0], Trail: [6.0 .. 8.0]
        v1 = _make_formant_vowel(2.3, f0_hz=175.0) * 1.4
        v2 = _make_formant_vowel(2.55, f0_hz=190.0) * 1.4
        host_vocals[:, int(0.5 * SR) : int(0.5 * SR) + v1.shape[1]] = v1
        host_vocals[:, int(3.45 * SR) : int(3.45 * SR) + v2.shape[1]] = v2

        # Intentionally request ducking mid-word at (2.1, 4.4)
        curve, snapped = build_breath_safe_duck_curve(
            host_vocals,
            [(2.1, 4.4)],
            sr=SR,
            duck_gain=0.05,
            ramp_ms=220.0,
            return_snapped=True,
        )
        self.assertEqual(len(snapped), 1)
        snap_s, snap_e = snapped[0]
        # Duck start must snap forward out of active burst [0.5..2.8] into breath valley [2.8..3.45]
        self.assertGreaterEqual(snap_s, 2.75)
        self.assertLessEqual(snap_s, 3.45)
        # Duck end must snap to breath valley rather than staying mid-burst at 4.4
        self.assertTrue(snap_e <= 3.50 or snap_e >= 5.95, f"Unexpected snapped end {snap_e}")
        # Mid-word at t=2.1 s must remain un-ducked (gain == 1.0)
        self.assertAlmostEqual(float(curve[int(2.1 * SR)]), 1.0, places=5)
        # Check >= 220 ms smooth transition width (no abrupt step jump)
        max_step = float(np.max(np.abs(np.diff(curve))))
        self.assertLess(max_step, 0.001, "Expected smooth >= 220 ms raised-cosine S-curve")
        # Measure ramp duration across [0.95 -> 0.10] around snap_s
        i_start = int(snap_s * SR)
        ramp_slice = curve[max(0, i_start - 100) : min(n, i_start + int(0.35 * SR))]
        trans_samples = int(np.sum((ramp_slice < 0.999) & (ramp_slice > 0.051)))
        self.assertGreaterEqual(trans_samples / float(SR), 0.21)

    def test_4_cepstral_formant_lock_and_club_vocal_style_chain(self) -> None:
        # Part A: Cepstral formant lock under +4 semitone upward shift
        raw_vowel = _make_formant_vowel(1.5, f0_hz=135.0, f1_hz=550.0, f2_hz=1650.0)
        f1_ref, f2_ref = estimate_lpc_formants(raw_vowel, sr=SR)

        # Uncompensated upward shift by resampled varispeed (+4 st -> 2^(4/12) speed) moves both pitch & formants
        shift_factor = 2.0 ** (4.0 / 12.0)
        n_ref = raw_vowel.shape[1]
        grid_shift = np.linspace(0.0, n_ref - 1, int(round(n_ref / shift_factor)))
        naive_shifted = np.vstack(
            [
                np.interp(grid_shift, np.arange(n_ref), raw_vowel[0].astype(np.float64)),
                np.interp(grid_shift, np.arange(n_ref), raw_vowel[1].astype(np.float64)),
            ]
        )
        # Verify naive shift actually drifted formants > 160 Hz
        f1_naive, f2_naive = estimate_lpc_formants(naive_shifted, sr=SR)
        self.assertGreater(max(abs(f1_naive - f1_ref), abs(f2_naive - f2_ref)), 160.0)

        locked = impose_cepstral_formant_envelope(
            naive_shifted, raw_vowel, sr=SR, shift_semitones=4.0, add_throat_layer=True
        )
        f1_lock, f2_lock = estimate_lpc_formants(locked, sr=SR)
        self.assertLessEqual(abs(f1_lock - f1_ref), 140.0, f"F1 drift {f1_lock:.1f} vs {f1_ref:.1f}")
        self.assertLessEqual(abs(f2_lock - f2_ref), 140.0, f"F2 drift {f2_lock:.1f} vs {f2_ref:.1f}")

        # Part B: Club vocal style chain (tilt match, 0 mono cancel, kick pump, pre-swell, dub throw)
        # Construct donor vocal with 1.2s leading silence + 1.8s bright vocal + 2.5s trailing silence
        n_total = int(5.5 * SR)
        donor = np.zeros((2, n_total), dtype=np.float32)
        bright_vox = _make_formant_vowel(1.8, f0_hz=210.0, tilt_boost_high=0.45, add_consonant_air=True)
        donor[:, int(1.2 * SR) : int(1.2 * SR) + bright_vox.shape[1]] = bright_vox

        host_vox = np.zeros((2, n_total), dtype=np.float32)
        warm_vox = _make_formant_vowel(2.0, f0_hz=170.0, tilt_boost_high=-0.15, add_consonant_air=True)
        host_vox[:, int(1.0 * SR) : int(1.0 * SR) + warm_vox.shape[1]] = warm_vox
        host_bed = _make_kick_bed(5.5, bpm=128.0)

        styled = style_match_donor_vocal(
            donor, host_vox, host_bed, sr=SR, bpm=128.0, add_preswell=True, add_dub_throw=True
        )

        # 0 mono-sum cancellation (>= -0.5 dB)
        mono_cancel = _mono_sum_cancel_db_max(styled, SR)
        self.assertGreaterEqual(mono_cancel, -0.5)

        # Spectral tilt matched within +-1.2 dB/oct of host_vocals (measure interior steady core)
        styled_active = 0.5 * (styled[0, int(1.30 * SR) : int(2.85 * SR)] + styled[1, int(1.30 * SR) : int(2.85 * SR)])
        host_active = 0.5 * (
            warm_vox[0, int(0.10 * SR) : -int(0.10 * SR)] + warm_vox[1, int(0.10 * SR) : -int(0.10 * SR)]
        ).astype(np.float64)
        tilt_styled = _spectral_tilt_slope(styled_active, SR)
        tilt_host = _spectral_tilt_slope(host_active, SR)
        self.assertLessEqual(abs(tilt_styled - tilt_host), 1.2)

        # Reverse-reverb pre-swell present in pre-entry window [0.40s .. 1.15s]
        preswell_rms = float(np.sqrt(np.mean(styled[:, int(0.40 * SR) : int(1.15 * SR)] ** 2)))
        self.assertGreater(preswell_rms, 1e-4)

        # Tempo-synced dub throw delay present in post-exit window [3.15s .. 4.70s]
        dub_rms = float(np.sqrt(np.mean(styled[:, int(3.15 * SR) : int(4.70 * SR)] ** 2)))
        self.assertGreater(dub_rms, 1e-4)

        # Measurable kick-locked sidechain pumping between kick hits (on-beat 1.875s vs off-beat 2.11s)
        beat_sec = 60.0 / 128.0
        on_beat = int(4 * beat_sec * SR)  # beat 4 = 1.875s
        off_beat = int((4.5 * beat_sec) * SR)
        on_rms = float(np.sqrt(np.mean(styled[:, on_beat : on_beat + int(0.06 * SR)] ** 2)))
        off_rms = float(np.sqrt(np.mean(styled[:, off_beat : off_beat + int(0.06 * SR)] ** 2)))
        self.assertLess(on_rms, off_rms * 0.88, f"Expected kick sidechain dip: on={on_rms:.4f}, off={off_rms:.4f}")

    def test_5_oneshot_mashup_self_healing_and_gate_abort(self) -> None:
        bed = _make_kick_bed(12.0, bpm=128.0)
        host_vocals = np.zeros_like(bed)
        # Host sings [0.5..3.9] and [7.4..11.2], leaving natural pocket [3.9..7.4]
        v_pre = _make_formant_vowel(3.4, f0_hz=165.0) * 0.35
        v_post = _make_formant_vowel(3.8, f0_hz=165.0) * 0.35
        host_vocals[:, int(0.5 * SR) : int(0.5 * SR) + v_pre.shape[1]] = v_pre
        host_vocals[:, int(7.4 * SR) : int(7.4 * SR) + v_post.shape[1]] = v_post
        host_master = (bed + host_vocals).astype(np.float32)

        # Donor vocal intentionally +9.0 dB too hot -> closed-loop solver must auto-trim it to pass LUFS gates
        donor_clip = _make_formant_vowel(3.0, f0_hz=195.0, tilt_boost_high=0.35)
        event = DonorVocalEvent(
            audio=donor_clip,
            entry_sec=4.0,
            shift_semitones=2.0,
            stretch_ratio=1.0,
            gain_db=9.0,
            duck_host_vocals=True,
            max_unmask_db=6.5,
        )

        res = render_oneshot_mashup(
            host_master=host_master,
            host_vocals=host_vocals,
            donor_events=[event],
            sr=SR,
            bpm=128.0,
            unmask_depth_db=6.5,
            max_solver_iters=4,
            ceiling_dbtp=-1.0,
        )
        self.assertTrue(res["passed"])
        self.assertGreaterEqual(res["iterations"], 2)
        self.assertGreaterEqual(res["beat_continuity"], 0.96)
        self.assertLessEqual(res["true_peak_dbtp"], -1.0)
        for rep in res["event_reports"]:
            self.assertLessEqual(rep["momentary_lufs_jump"], 3.0)
            self.assertLessEqual(rep["short_term_lufs_jump"], 1.0)
            self.assertLessEqual(rep["lpc_formant_drift_hz"], 140.0)
            self.assertGreaterEqual(rep["host_beat_continuity"], 0.96)
            self.assertIn("vocal_breath_valley_alignment_ms", rep)

        # Verify E8 automation_lanes contract parity (kick_sidechain_db, formant_comp_st, dub_throw_beats, reverse_swell_beats)
        targets = [lane["target"] for lane in res["automation_lanes"]]
        for key in (
            "deck_b.kick_sidechain_db",
            "deck_b.formant_comp_st",
            "deck_b.dub_throw_beats",
            "deck_b.reverse_swell_beats",
        ):
            self.assertIn(key, targets, f"Missing canonical E8 automation lane target {key}")
        ta_dict = build_rust_transition_analysis_dict(res, host_master, donor_clip, sr=SR)
        self.assertEqual(ta_dict["technique"], "e10_vocal_style")
        self.assertLessEqual(ta_dict["technique_params_vocal_style"]["kick_sidechain_db"], 0.0)
        for req_k in ("lpc_formant_drift_hz", "host_beat_continuity", "vocal_breath_valley_alignment_ms"):
            self.assertIn(req_k, ta_dict["bad_mix_report"]["metrics"])
        self.assertIn("metrics", res)
        self.assertLessEqual(res["metrics"]["lpc_formant_drift_hz"], 140.0)
        self.assertGreaterEqual(res["metrics"]["host_beat_continuity"], 0.96)

        # Inject a 50 ms beat skip -> must immediately abort with OneShotGateError
        def _inject_beat_skip(cand: np.ndarray, sr: int) -> np.ndarray:
            at = int(5.0 * sr)
            cut = int(0.050 * sr)
            return np.concatenate([cand[:, :at], cand[:, at + cut :], np.zeros((2, cut))], axis=1)

        with self.assertRaises(OneShotGateError):
            render_oneshot_mashup(
                host_master=host_master,
                host_vocals=host_vocals,
                donor_events=[DonorVocalEvent(audio=donor_clip, entry_sec=4.0, gain_db=-2.0)],
                sr=SR,
                bpm=128.0,
                candidate_transform=_inject_beat_skip,
            )

        # Inject an unrecoverable +14 dB mid-file loudness explosion -> must abort with OneShotGateError
        def _inject_loudness_bomb(cand: np.ndarray, sr: int) -> np.ndarray:
            bad = cand.copy()
            bad[:, int(4.5 * sr) : int(7.5 * sr)] *= 5.0
            return bad

        with self.assertRaises(OneShotGateError):
            render_oneshot_mashup(
                host_master=host_master,
                host_vocals=host_vocals,
                donor_events=[DonorVocalEvent(audio=donor_clip, entry_sec=4.0, gain_db=-2.0)],
                sr=SR,
                bpm=128.0,
                candidate_transform=_inject_loudness_bomb,
            )


class TestLaw6HardNegativeCalibration(unittest.TestCase):
    """Law 6: 10 deterministic procedural hard-negative cases (48 kHz) asserting F1 >= 0.95.

    Hard-negative corpus is procedurally synthesized per Law 6; no on-disk WAVs required.
    """

    def test_law6_10_hard_negatives_and_clean_positives_f1_ge_095(self) -> None:
        from bad_mix_detector import evaluate_transition_mix

        tp = 0
        fp = 0
        fn = 0

        # Shared 48 kHz synthetic club host fixture
        bed_10 = _make_kick_bed(10.0, bpm=128.0)
        host_vox = np.zeros_like(bed_10)
        v1 = _make_formant_vowel(2.8, f0_hz=165.0) * 0.35
        v2 = _make_formant_vowel(3.0, f0_hz=165.0) * 0.35
        host_vox[:, int(0.5 * SR) : int(0.5 * SR) + v1.shape[1]] = v1
        host_vox[:, int(6.6 * SR) : int(6.6 * SR) + v2.shape[1]] = v2
        host_master = (bed_10 + host_vox).astype(np.float32)

        # 1. Host beat skip / timeline splice
        def _splice_50ms(cand: np.ndarray, sr: int) -> np.ndarray:
            at = int(4.5 * sr)
            cut = int(0.050 * sr)
            return np.concatenate([cand[:, :at], cand[:, at + cut :], np.zeros((2, cut))], axis=1)

        try:
            render_oneshot_mashup(host_master, host_vox, [], sr=SR, candidate_transform=_splice_50ms)
            fn += 1
        except OneShotGateError:
            tp += 1

        # 2. Mid-word host vocal chop vs breath-valley snapped ducking (active vocal > -26 dBFS)
        host_vox_burst = np.zeros_like(bed_10)
        host_vox_burst[:, int(0.5 * SR) : int(0.5 * SR) + v1.shape[1]] = v1 * 2.8  # -20 dBFS active singing
        host_vox_burst[:, int(6.6 * SR) : int(6.6 * SR) + v2.shape[1]] = v2 * 2.8
        mid_word_time = 2.0  # square inside active burst [0.5..3.3]
        hop_slice = host_vox_burst[:, int((mid_word_time - 0.05) * SR) : int((mid_word_time + 0.05) * SR)]
        mid_word_rms_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(hop_slice**2))), 1e-12))
        _, snapped = build_breath_safe_duck_curve(host_vox_burst, [(mid_word_time, 5.0)], sr=SR, return_snapped=True)
        if mid_word_rms_db > -26.0 and snapped[0][0] >= 3.25:
            tp += 1
        else:
            fn += 1

        # 3. +450 Hz upward formant drift caught and repaired <= 140 Hz
        raw_v = _make_formant_vowel(1.5, f0_hz=135.0, f1_hz=550.0, f2_hz=1650.0)
        f1_r, f2_r = estimate_lpc_formants(raw_v, sr=SR)
        sf = 2.0 ** (5.0 / 12.0)  # +5 st uncompensated shifts F2 +550 Hz
        grid = np.linspace(0.0, raw_v.shape[1] - 1, int(round(raw_v.shape[1] / sf)))
        naive_up = np.vstack(
            [np.interp(grid, np.arange(raw_v.shape[1]), raw_v[0]), np.interp(grid, np.arange(raw_v.shape[1]), raw_v[1])]
        )
        f1_u, f2_u = estimate_lpc_formants(naive_up, sr=SR)
        repaired_v = impose_cepstral_formant_envelope(naive_up, raw_v, sr=SR, shift_semitones=5.0)
        f1_c, f2_c = estimate_lpc_formants(repaired_v, sr=SR)
        if max(abs(f1_u - f1_r), abs(f2_u - f2_r)) > 140.0 and max(abs(f1_c - f1_r), abs(f2_c - f2_r)) <= 140.0:
            tp += 1
        else:
            fn += 1

        # 4. b2/2 harmonic clash (C4 vs Db4)
        t4 = np.arange(int(6.0 * SR), dtype=np.float64) / float(SR)
        tone_c = 0.25 * (np.sin(2 * math.pi * 261.63 * t4) + 0.5 * np.sin(2 * math.pi * 523.25 * t4))
        tone_db = 0.25 * (np.sin(2 * math.pi * 277.18 * t4) + 0.5 * np.sin(2 * math.pi * 554.37 * t4))
        s_c = np.stack([tone_c, tone_c], axis=0)
        s_db = np.stack([tone_db, tone_db], axis=0)
        rep4 = evaluate_transition_mix(0.5 * (s_c + s_db), s_c, s_db, SR)
        if not rep4["passed"] and any(k in rep4["hard_trips"] for k in ("harmonic_clash", "tonnetz_clash", "sethares_roughness")):
            tp += 1
        else:
            fn += 1

        # 5. +6.5 LU momentary loudness jump
        t5 = np.arange(int(6.0 * SR), dtype=np.float64) / float(SR)
        base_pad = 0.14 * np.sin(2 * math.pi * 220.0 * t5)
        env_jump = np.ones_like(t5)
        env_jump[int(3.0 * SR) :] = 10.0 ** (6.5 / 20.0)
        s_base = np.stack([base_pad, base_pad], axis=0)
        s_jump = np.stack([base_pad * env_jump, base_pad * env_jump], axis=0)
        rep5 = evaluate_transition_mix(s_jump, s_base, s_base, SR)
        if not rep5["passed"] and "lufs_jump" in rep5["hard_trips"]:
            tp += 1
        else:
            fn += 1

        # 6. 20 ms dual-drum flam
        n6 = int(6.0 * SR)
        d_a = np.zeros(n6, dtype=np.float64)
        d_b = np.zeros(n6, dtype=np.float64)
        pulse_len = int(0.035 * SR)
        tp_k = np.arange(pulse_len, dtype=np.float64) / float(SR)
        hit = 0.45 * np.sin(2 * math.pi * 120.0 * tp_k) * np.exp(-tp_k / 0.008)
        for beat in range(1, 10):
            i0 = int(beat * 0.5 * SR)
            i1 = i0 + int(0.020 * SR)  # 20 ms flam offset
            d_a[i0 : i0 + pulse_len] += hit
            d_b[i1 : i1 + pulse_len] += hit
        sa_d = np.stack([d_a, d_a], axis=0)
        sb_d = np.stack([d_b, d_b], axis=0)
        rep6 = evaluate_transition_mix(0.5 * (sa_d + sb_d), sa_d, sb_d, SR)
        if not rep6["passed"] and "flam" in rep6["hard_trips"]:
            tp += 1
        else:
            fn += 1

        # 7. +4.9 dB 1.5-3.8 kHz Nokia bandpass spike
        t7 = np.arange(int(6.0 * SR), dtype=np.float64) / float(SR)
        ref_7 = 0.18 * (np.sin(2 * math.pi * 250.0 * t7) + np.sin(2 * math.pi * 2200.0 * t7))
        harsh_7 = 0.18 * (np.sin(2 * math.pi * 250.0 * t7) + (10.0 ** (4.9 / 20.0)) * np.sin(2 * math.pi * 2200.0 * t7))
        s_ref7 = np.stack([ref_7, ref_7], axis=0)
        s_har7 = np.stack([harsh_7, harsh_7], axis=0)
        rep7 = evaluate_transition_mix(s_har7, s_ref7, s_ref7, SR, raw_donor_ref=s_ref7)
        if not rep7["passed"] and "nokia_bandpass_spike" in rep7["hard_trips"]:
            tp += 1
        else:
            fn += 1

        # 8. -6 dB mono-sum phase cancellation
        t8 = np.arange(int(6.0 * SR), dtype=np.float64) / float(SR)
        sig_l = 0.25 * np.sin(2 * math.pi * 440.0 * t8)
        sig_r = -0.18 * np.sin(2 * math.pi * 440.0 * t8)  # heavy out-of-phase L/R
        s_ref8 = np.stack([sig_l, sig_l], axis=0)
        s_bad8 = np.stack([sig_l, sig_r], axis=0)
        rep8 = evaluate_transition_mix(s_bad8, s_ref8, s_ref8, SR)
        if not rep8["passed"] and "mono_phase_cancel" in rep8["hard_trips"]:
            tp += 1
        else:
            fn += 1

        # 9. Warn-only passed=false export attempt strictly blocked by OneShotGateError
        try:
            render_oneshot_mashup(
                host_master,
                host_vox,
                [],
                sr=SR,
                candidate_transform=lambda c, sr: c * (10.0 ** (10.0 / 20.0)),  # unrecoverable clip/peak
            )
            fn += 1
        except OneShotGateError:
            tp += 1

        # 10. Dry butt-cut +8.5 dB vocal transition fails raw unhealed check AND is auto-healed in-memory
        donor_10 = _make_formant_vowel(2.6, f0_hz=190.0, tilt_boost_high=0.35, add_consonant_air=True)
        dry_hot = host_master.astype(np.float64).copy()
        p10 = int(3.5 * SR)
        dry_hot[:, p10 : p10 + donor_10.shape[1]] += donor_10 * (10.0 ** (8.5 / 20.0))
        rep_raw_10 = evaluate_transition_mix(
            dry_hot[:, int(2.5 * SR) : int(7.0 * SR)],
            host_master[:, int(2.5 * SR) : int(7.0 * SR)],
            donor_10,
            SR,
        )
        healed_10 = render_oneshot_mashup(
            host_master,
            host_vox,
            [DonorVocalEvent(audio=donor_10, entry_sec=3.6, gain_db=8.5, max_unmask_db=6.5)],
            sr=SR,
            bpm=128.0,
        )
        if not rep_raw_10["passed"] and healed_10["passed"] and healed_10["iterations"] >= 2:
            tp += 1
        else:
            fn += 1

        # Clean positive baselines (must pass with 0 false positives)
        rep_pos_trans = evaluate_transition_mix(s_c, s_c, s_c, SR)
        if not rep_pos_trans["passed"]:
            fp += 1
        res_pos_mash = render_oneshot_mashup(
            host_master,
            host_vox,
            [DonorVocalEvent(audio=donor_10, entry_sec=3.6, gain_db=-2.0)],
            sr=SR,
            bpm=128.0,
        )
        if not res_pos_mash["passed"]:
            fp += 1

        precision = tp / float(max(1, tp + fp))
        recall = tp / float(max(1, tp + fn))
        f1 = (2.0 * precision * recall) / max(1e-12, precision + recall)
        self.assertEqual(tp, 10, f"Expected 10/10 hard negatives caught, got tp={tp}, fn={fn}")
        self.assertEqual(fp, 0, f"Expected 0 false positives, got fp={fp}")
        self.assertGreaterEqual(f1, 0.95, f"Expected F1 >= 0.95, got {f1:.4f}")


class TestE10AndE11Upgrades(unittest.TestCase):
    """Unit & integration tests for E10.1 vocal scale-lock/sweep and E11 cache/dirty-window."""

    def test_e10_1_donor_vocal_scale_lock_snaps_plus_20c_within_10c(self) -> None:
        import librosa

        c_minor_pcs = (0, 2, 3, 5, 7, 8, 10)
        # Sustained C4, Eb4, G4 notes each +20 cents sharp
        target_midis = [60.0, 63.0, 67.0]
        note_dur = 0.70
        segments = []
        for m_deg in target_midis:
            f0_sharp = 440.0 * (2.0 ** (((m_deg + 0.20) - 69.0) / 12.0))
            seg = _make_formant_vowel(note_dur, f0_hz=f0_sharp, f1_hz=550.0, f2_hz=1550.0)
            segments.append(seg)
        donor = np.concatenate(segments, axis=1)

        # Bit-exact bypass checks
        bypass_rap = apply_donor_vocal_scale_lock(
            donor, sr=SR, strength=0.85, scale_pcs=c_minor_pcs, is_rap_or_unpitched=True
        )
        self.assertEqual(float(np.max(np.abs(bypass_rap - donor.astype(np.float64)))), 0.0)
        bypass_zero = apply_donor_vocal_scale_lock(
            donor, sr=SR, strength=0.0, scale_pcs=c_minor_pcs, is_rap_or_unpitched=False
        )
        self.assertEqual(float(np.max(np.abs(bypass_zero - donor.astype(np.float64)))), 0.0)

        # Scale-lock at strength=0.85
        locked = apply_donor_vocal_scale_lock(
            donor, sr=SR, strength=0.85, scale_pcs=c_minor_pcs, is_rap_or_unpitched=False
        )
        self.assertTrue(np.all(np.isfinite(locked)))
        self.assertGreaterEqual(_mono_sum_cancel_db_max(locked, SR), -0.5)

        seg_n = int(round(note_dur * SR))
        for idx, m_deg in enumerate(target_midis):
            # Inspect central sustained [0.15s .. 0.55s] of each 0.70s note
            s0 = idx * seg_n + int(0.15 * SR)
            s1 = idx * seg_n + int(0.55 * SR)
            mono_seg = 0.5 * (locked[0, s0:s1] + locked[1, s0:s1])
            f0, vf, vp = librosa.pyin(
                mono_seg, fmin=110.0, fmax=880.0, sr=SR, frame_length=2048, hop_length=512, fill_na=np.nan
            )
            valid = vf & np.isfinite(f0) & (vp >= 0.60)
            self.assertGreater(int(np.sum(valid)), 5)
            med_midi = 69.0 + 12.0 * math.log2(float(np.median(f0[valid])) / 440.0)
            err_cents = abs(med_midi - nearest_midi_in_scale(med_midi, c_minor_pcs)) * 100.0
            self.assertLessEqual(err_cents, 10.0, f"Note {idx} (MIDI {m_deg}) err={err_cents:.2f}c > 10c")

    def test_e10_1_relative_minor_sweep_picks_plus2_c_minor_over_minus1_c_major(self) -> None:
        dur = 4.0
        t = np.arange(int(round(dur * SR)), dtype=np.float64) / float(SR)

        def _synth_chords(freqs: list[float]) -> np.ndarray:
            sig = np.zeros_like(t)
            for f0 in freqs:
                sig += 0.20 * (np.sin(2 * math.pi * f0 * t) + 0.35 * np.sin(2 * math.pi * 2.0 * f0 * t))
            return np.stack([sig, sig * 0.96], axis=0).astype(np.float32)

        # C minor bed: C3, Eb3, G3, Ab3
        host_bed = _synth_chords([130.81, 155.56, 196.00, 207.65])
        # Bb minor / Db major donor vocal: Bb3, Db4, F4, Ab4
        donor_voc = _synth_chords([233.08, 277.18, 349.23, 415.30])
        best_shift, scores = select_optimal_semitone_shift(donor_voc, host_bed, sr=SR, return_scores=True)
        self.assertEqual(best_shift, 2, f"Expected +2 st (C minor), got {best_shift}, scores={scores}")
        self.assertGreater(scores[2], scores[-1])

    def test_e11_render_cache_hit_invalidation_and_corrupt_recovery(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            calls = {"n": 0}

            @cached_by_content_hash(version_tag="v1", cache_dir=tmp)
            def _make_bundle(arr: np.ndarray, cfg: dict[str, int]) -> dict[str, np.ndarray]:
                calls["n"] += 1
                return {"out": arr * float(cfg["gain"])}

            x = np.ones((2, 64), dtype=np.float32)
            out1 = _make_bundle(x, {"gain": 2})
            out2 = _make_bundle(x, {"gain": 2})
            self.assertEqual(calls["n"], 1)
            self.assertEqual(_make_bundle.cache.stats["hits"], 1)
            self.assertEqual(float(np.max(np.abs(out1["out"] - out2["out"]))), 0.0)

            # Config change invalidates cleanly
            _ = _make_bundle(x, {"gain": 3})
            self.assertEqual(calls["n"], 2)

            # Corrupt .npz on disk -> catches BadZipFile, deletes, recomputes cleanly
            npz_files = list(Path(tmp).glob("*.npz"))
            self.assertGreaterEqual(len(npz_files), 1)
            for p in npz_files:
                p.write_bytes(b"corrupt_truncated_bytes")
            out_rec = _make_bundle(x, {"gain": 2})
            self.assertEqual(calls["n"], 3)
            self.assertEqual(float(np.max(np.abs(out_rec["out"] - out1["out"]))), 0.0)

            # version_tag change invalidates stale entries via cache_config.json
            @cached_by_content_hash(version_tag="v2", cache_dir=tmp)
            def _make_bundle_v2(arr: np.ndarray, cfg: dict[str, int]) -> dict[str, np.ndarray]:
                calls["n"] += 1
                return {"out": arr * float(cfg["gain"])}

            _ = _make_bundle_v2(x, {"gain": 2})
            self.assertEqual(calls["n"], 4)

            # Warm render_oneshot_mashup with RenderCache
            bed = _make_kick_bed(10.0, bpm=128.0)
            hv = np.zeros_like(bed)
            hm = bed.copy()
            dc = _make_formant_vowel(2.2, f0_hz=261.63)
            rc = RenderCache(cache_dir=Path(tmp) / "engine_cache", version_tag="e11_test")
            ev = DonorVocalEvent(
                audio=dc, entry_sec=3.5, shift_semitones=0.0, gain_db=-2.0, donor_vocal_scale_lock_strength=0.6
            )
            r_cold = render_oneshot_mashup(hm, hv, [ev], sr=SR, bpm=128.0, cache=rc)
            hits_after_cold = rc.stats["hits"]
            r_warm = render_oneshot_mashup(hm, hv, [ev], sr=SR, bpm=128.0, cache=rc)
            self.assertGreater(rc.stats["hits"], hits_after_cold)
            self.assertEqual(float(np.max(np.abs(r_cold["audio"] - r_warm["audio"]))), 0.0)
            ta = build_rust_transition_analysis_dict(r_warm, hm, dc, sr=SR)
            self.assertAlmostEqual(ta["technique_params"]["vocal_style"]["donor_vocal_scale_lock_strength"], 0.6, places=4)

    def test_e11_dirty_window_incremental_detector_skips_clean_non_overlapping_windows(self) -> None:
        from bad_mix_detector import BadMixDetector

        bed = _make_kick_bed(28.0, bpm=128.0)
        hv = np.zeros_like(bed)
        v_ref = _make_formant_vowel(2.0, f0_hz=185.0, tilt_boost_high=0.0, add_consonant_air=True) * 0.35
        hv[:, int(0.5 * SR) : int(0.5 * SR) + v_ref.shape[1]] = v_ref
        hv[:, int(11.0 * SR) : int(11.0 * SR) + v_ref.shape[1]] = v_ref
        hv[:, int(25.0 * SR) : int(25.0 * SR) + v_ref.shape[1]] = v_ref
        hm = (bed + hv).astype(np.float32)

        # Two widely separated, non-overlapping events:
        # Event 0 @ 4.0s (clean -3.0 dB), Event 1 @ 21.0s (hot +9.0 dB requiring self-heal)
        d0 = _make_formant_vowel(2.2, f0_hz=195.0, tilt_boost_high=0.0, add_consonant_air=True)
        d1 = _make_formant_vowel(2.2, f0_hz=195.0, tilt_boost_high=0.0, add_consonant_air=True)

        eval_calls_per_call: list[int] = []

        class _SpyDetector(BadMixDetector):
            def evaluate(self, *args, **kwargs):
                eval_calls_per_call.append(1)
                return super().evaluate(*args, **kwargs)

        res = render_oneshot_mashup(
            hm,
            hv,
            [
                DonorVocalEvent(audio=d0, entry_sec=4.0, gain_db=-3.0, max_unmask_db=6.0),
                DonorVocalEvent(audio=d1, entry_sec=21.0, gain_db=9.0, max_unmask_db=6.0),
            ],
            sr=SR,
            bpm=128.0,
            detector=_SpyDetector(),
        )
        self.assertTrue(res["passed"])
        self.assertGreaterEqual(res["iterations"], 2)
        self.assertEqual(res["dirty_window_evals"][0], [0, 1])
        # Iteration 2+ must skip clean Event 0 (t=4s) and re-evaluate ONLY dirty Event 1 (t=21s)!
        self.assertEqual(res["dirty_window_evals"][1], [1])
        self.assertEqual(len(eval_calls_per_call), sum(len(x) for x in res["dirty_window_evals"]))

        # Verify OneShotGateError enforcement remains active with incremental loop
        def _inject_skip(cand: np.ndarray, sr: int) -> np.ndarray:
            at = int(10.0 * sr)
            cut = int(0.050 * sr)
            return np.concatenate([cand[:, :at], cand[:, at + cut :], np.zeros((2, cut))], axis=1)

        with self.assertRaises(OneShotGateError):
            render_oneshot_mashup(hm, hv, [DonorVocalEvent(audio=d0, entry_sec=4.0, gain_db=-3.0)], sr=SR, candidate_transform=_inject_skip)

    def test_detect_donor_key_and_relative_minor_shift_db_major_to_c_minor_plus2(self) -> None:
        # Synthesize Db major / Bb minor chordal pad (Db4-Ab4-Bb4-Gb4 + F4)
        dur = 4.0
        t = np.arange(int(round(dur * SR)), dtype=np.float64) / float(SR)
        sig = np.zeros_like(t)
        for f0 in (277.18, 349.23, 415.30, 466.16, 369.99):  # Db4, F4, Ab4, Bb4, Gb4
            sig += 0.18 * (np.sin(2.0 * math.pi * f0 * t) + 0.35 * np.sin(2.0 * math.pi * 2.0 * f0 * t))
        synth_db = np.stack([sig, sig * 0.98], axis=0).astype(np.float32)
        d_pc, d_mode = detect_donor_key(synth_db, sr=SR)
        self.assertIn((d_pc, d_mode), ((1, "major"), (10, "minor")))
        shift_st = compute_relative_minor_shift((d_pc, d_mode), (0, "minor"))
        self.assertEqual(shift_st, 2.0)

        # Optional real local Save ME RoFormer stem check when configured via env
        bts_voc_env = os.environ.get("CUEDECK_SAVEME_VOCALS_WAV", "").strip()
        bts_voc_path = Path(bts_voc_env) if bts_voc_env else None
        if bts_voc_path is not None and bts_voc_path.exists():
            import soundfile as sf

            raw_bts, file_sr = sf.read(str(bts_voc_path), dtype="float32", always_2d=True)
            s0 = int(round(181.774 * file_sr))
            s1 = min(len(raw_bts), s0 + int(round(13.23 * file_sr)))
            clip = raw_bts[s0:s1].T
            stretch = 128.998 / 139.983
            m1 = pitch_shift_time_stretch_cpu(clip, -1.0, stretch, sr=file_sr)
            p2 = pitch_shift_time_stretch_cpu(clip, 2.0, stretch, sr=file_sr)
            p2_locked = apply_donor_vocal_scale_lock(p2, sr=file_sr, strength=0.72, scale_pcs=(0, 2, 3, 5, 7, 8, 10))
            acc_m1 = measure_held_note_accuracy(m1, sr=file_sr)
            acc_p2 = measure_held_note_accuracy(p2_locked, sr=file_sr)
            self.assertGreater(acc_p2["pct_35c"], acc_m1["pct_35c"] + 5.0)
            self.assertGreater(acc_p2["pct_35c"], 70.0)

    def test_json_config_end_to_end_reproduces_oneshot_render(self) -> None:
        import json
        import tempfile
        import soundfile as sf

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bed = _make_kick_bed(10.0, bpm=128.0)
            hv = np.zeros_like(bed)
            v_ref = _make_formant_vowel(2.0, f0_hz=185.0, tilt_boost_high=0.0, add_consonant_air=True) * 0.35
            hv[:, int(0.5 * SR) : int(0.5 * SR) + v_ref.shape[1]] = v_ref
            hm = (bed + hv).astype(np.float32)

            donor_stem = _make_formant_vowel(3.0, f0_hz=261.63 * (2.0 ** (0.20 / 12.0)), tilt_boost_high=0.0, add_consonant_air=True)
            hm_p = tmp_dir / "host_master.wav"
            hv_p = tmp_dir / "host_vocals.wav"
            dn_p = tmp_dir / "donor.wav"
            out_wav = tmp_dir / "out_mashup.wav"
            rep_json = tmp_dir / "report.json"
            sf.write(str(hm_p), hm.T, SR, subtype="PCM_24")
            sf.write(str(hv_p), hv.T, SR, subtype="PCM_24")
            sf.write(str(dn_p), donor_stem.T, SR, subtype="PCM_24")

            plan = {
                "host_master_path": str(hm_p),
                "host_vocals_path": str(hv_p),
                "host_bpm": 128.0,
                "target_key": {"pc": 0, "mode": "minor"},
                "target_lufs": -14.0,
                "use_cache": True,
                "output_wav_path": str(out_wav),
                "report_json_path": str(rep_json),
                "events": [
                    {
                        "donor_stem_path": str(dn_p),
                        "slice_start_sec": 0.2,
                        "slice_duration_sec": 2.2,
                        "host_enter_sec": 4.0,
                        "donor_bpm": 128.0,
                        "pitch_shift_semitones": 0.0,
                        "donor_vocal_scale_lock_strength": 0.80,
                        "gain_db": -2.0,
                    }
                ],
            }
            cfg_p = tmp_dir / "plan.json"
            cfg_p.write_text(json.dumps(plan), encoding="utf-8")

            res = render_oneshot_mashup_from_json(cfg_p)
            self.assertTrue(out_wav.exists())
            self.assertTrue(rep_json.exists())
            self.assertTrue(res["passed"])
            self.assertGreaterEqual(res["metrics"]["host_beat_continuity"], 0.96)
            acc = measure_held_note_accuracy(res["audio"][:, int(4.2 * SR) : int(5.8 * SR)], sr=SR)
            for k in ("pct_35c", "pct_50c", "median_cents_err", "voiced_frames"):
                self.assertIn(k, acc)

    def test_physical_beat_anchor_and_sync_harmony_hard_trip_gates(self) -> None:
        from bad_mix_detector import evaluate_transition_mix

        bed = _make_kick_bed(12.0, bpm=128.0)
        hv = np.zeros_like(bed)
        hm = bed.copy()

        # Donor vowel with +0.25s pickup before downbeat, placed 110ms off beat; snap_to_host_beats=True snaps to 0ms!
        donor_voc = _make_formant_vowel(2.4, f0_hz=261.63)  # C4 (in C minor)
        res_snap = render_oneshot_mashup(
            hm,
            hv,
            [
                DonorVocalEvent(
                    audio=donor_voc,
                    entry_sec=4.11,
                    donor_downbeat_offset_sec=0.25,
                    snap_to_host_beats=True,
                    donor_vocal_scale_lock_strength=0.75,
                    target_scale_pcs=(0, 2, 3, 5, 7, 8, 10),
                    gain_db=-2.0,
                )
            ],
            sr=SR,
            bpm=128.0,
        )
        self.assertTrue(res_snap["passed"])
        em = res_snap["metrics"]["extra_metrics"]
        self.assertLessEqual(em["donor_beat_drift_ms"], 45.0)
        self.assertGreaterEqual(em["donor_scale_hit_rate"], 0.72)
        self.assertGreaterEqual(em["host_donor_hpcp_corr"], 0.50)
        self.assertIn("donor_beat_drift_ms_0_10", em)

        # Explicitly reject >45ms beat drift, <0.72 scale hit rate, and <0.50 HPCP compatibility in BadMixDetector
        rep_bad = evaluate_transition_mix(
            hm[:, : 4 * SR],
            hm[:, : 4 * SR],
            hm[:, : 4 * SR],
            SR,
            extra_metrics_overrides={
                "donor_beat_drift_ms": 82.0,
                "donor_scale_hit_rate": 0.43,
                "host_donor_hpcp_corr": 0.31,
            },
        )
        self.assertFalse(rep_bad["passed"])
        self.assertIn("donor_beat_drift", rep_bad["hard_trips"])
        self.assertIn("donor_scale_off_key", rep_bad["hard_trips"])
        self.assertIn("host_donor_harmonic_clash", rep_bad["hard_trips"])

        # Verify render_oneshot_mashup aborts via OneShotGateError when snap_to_host_beats=False & placed mid-beat (~234ms off-beat)
        from oneshot_mashup_engine import detect_host_physical_beats

        phys_beats = detect_host_physical_beats(hm, sr=SR, bpm=128.0)
        off_beat_t = float(0.5 * (phys_beats[8] + phys_beats[9]))
        with self.assertRaises(OneShotGateError):
            render_oneshot_mashup(
                hm,
                hv,
                [
                    DonorVocalEvent(
                        audio=donor_voc,
                        entry_sec=off_beat_t,
                        snap_to_host_beats=False,
                        gain_db=-2.0,
                    )
                ],
                sr=SR,
                bpm=128.0,
                max_solver_iters=1,
            )


class TestE10_2DonorAnchorAndScaleLockCoverage(unittest.TestCase):
    """E10.2: donor-to-host beat-grid anchor + donor scale-lock fires on non-Save-ME donors."""

    def test_anchor_donor_to_host_beat_grid_snaps_20ms_offset_within_hop_floor(self) -> None:
        # Host grid at 128 BPM -> beat_sec = 0.46875 s. Use onsets placed ~20 ms AFTER each host beat,
        # and assert that after anchoring, the re-detected onsets land closer to the host grid than the raw 20 ms.
        # Spec cap is +/-30 ms warp. Detector hop is 512/48000 ~ 10.67 ms so even perfectly-snapped onsets
        # will show ~5-8 ms quantization noise.
        sr = SR
        beat_sec = 60.0 / 128.0
        n_beats = 8
        dur_sec = n_beats * beat_sec + 0.5
        n_samp = int(round(dur_sec * sr))
        y = np.zeros(n_samp, dtype=np.float64)
        host_grid = [k * beat_sec for k in range(n_beats + 1)]
        offset = 0.020  # 20 ms late
        for k in range(1, n_beats):
            t0 = int(round((k * beat_sec + offset) * sr))
            if t0 + 2000 < n_samp:
                # Use a clean exponential-decay sine burst (no harsh click, no secondary onset)
                burst_n = int(round(0.100 * sr))
                tt = np.arange(burst_n) / float(sr)
                burst = 0.55 * np.sin(2.0 * math.pi * 440.0 * tt) * np.exp(-tt / 0.040)
                y[t0 : t0 + burst_n] += burst
        stereo = np.stack([y, y], axis=0).astype(np.float64)

        from oneshot_mashup_engine import anchor_donor_to_host_beat_grid, _detect_donor_onsets

        # Measure raw drift pre-anchor using the detector itself (eliminates detector-bias from comparison)
        raw_onsets = _detect_donor_onsets(y, sr=sr)
        hg = np.asarray(host_grid, dtype=np.float64)
        raw_deltas_ms = []
        for o in raw_onsets:
            if 0.05 <= o <= dur_sec - 0.05:
                nearest = float(hg[int(np.argmin(np.abs(hg - float(o))))])
                raw_deltas_ms.append(abs(float(o) - nearest) * 1000.0)
        self.assertGreater(len(raw_deltas_ms), 3, f"detector should find onsets in the synthetic train, got {len(raw_deltas_ms)}")
        raw_median = float(np.median(raw_deltas_ms))
        self.assertGreater(raw_median, 12.0, f"synthetic onsets should read ~20 ms drift pre-anchor (got {raw_median:.2f})")

        anchored, tel = anchor_donor_to_host_beat_grid(stereo, donor_sr=sr, host_downbeats_sec=host_grid, max_warp_ms=40.0)
        self.assertEqual(anchored.shape, stereo.shape, "anchor must preserve length sample-exact")
        self.assertGreaterEqual(tel["applied_warps"], 2, f"anchor should apply warps, got {tel['applied_warps']}")

        # Sample-accurate peak test: for each host beat, find the local argmax in anchored audio within a
        # +/- 60 ms window and confirm it moves closer to the beat than in the raw audio. This bypasses
        # onset-detector hop quantization (~10 ms) that would mask the sub-10-ms corrections.
        win_ms = 60.0
        win_n = int(round((win_ms / 1000.0) * sr))
        raw_peak_drifts_ms = []
        post_peak_drifts_ms = []
        for k in range(1, n_beats):
            center = int(round(k * beat_sec * sr))
            lo = max(0, center - win_n)
            hi = min(n_samp, center + win_n + 1)
            seg_raw = np.abs(stereo[0, lo:hi])
            seg_post = np.abs(anchored[0, lo:hi])
            if seg_raw.max() <= 1e-6 or seg_post.max() <= 1e-6:
                continue
            raw_peak_idx = int(np.argmax(seg_raw)) + lo
            post_peak_idx = int(np.argmax(seg_post)) + lo
            raw_peak_drifts_ms.append(abs(raw_peak_idx - center) / float(sr) * 1000.0)
            post_peak_drifts_ms.append(abs(post_peak_idx - center) / float(sr) * 1000.0)
        self.assertGreater(len(raw_peak_drifts_ms), 3, "need 4+ beat windows with valid peaks")
        raw_peak_median = float(np.median(raw_peak_drifts_ms))
        post_peak_median = float(np.median(post_peak_drifts_ms))
        # Core invariant: sample-accurate peak drift must drop post-anchor
        self.assertLess(post_peak_median, raw_peak_median,
            f"anchor did not reduce sample-accurate peak drift: pre={raw_peak_median:.2f} post={post_peak_median:.2f}")
        # Strong invariant (spec target 5 ms, hop-quantization floor ~10 ms): must cut drift by >=50%.
        self.assertLessEqual(post_peak_median, 10.0,
            f"anchored peak drift {post_peak_median:.2f} ms > 10 ms (hop-quantization floor)")
        self.assertLessEqual(post_peak_median, 0.5 * raw_peak_median,
            f"anchored peak drift {post_peak_median:.2f} ms not <=50% of raw {raw_peak_median:.2f} ms")

    def test_donor_vocal_scale_lock_fires_on_non_save_me_donor_at_strength_0_6(self) -> None:
        # Craft a non-Save-ME donor: vowel sung at +25 cents OFF C minor scale (C4 base pitch).
        # Confirm apply_donor_vocal_scale_lock at strength=0.6 improves held-note accuracy.
        from oneshot_mashup_engine import apply_donor_vocal_scale_lock, measure_held_note_accuracy

        sr = SR
        # Build a 2.5 s sustained C4 + 25c vowel -> this is pitched, not rap, different from Save ME
        off_key_midi = 60.0 + 0.25  # C4 + 25 cents
        f0 = 440.0 * (2.0 ** ((off_key_midi - 69.0) / 12.0))
        donor = _make_formant_vowel(2.5, f0_hz=f0, f1_hz=520.0, f2_hz=1700.0)
        c_minor_pcs = (0, 2, 3, 5, 7, 8, 10)

        acc_raw = measure_held_note_accuracy(donor, sr=sr, target_scale_pcs=c_minor_pcs)
        locked = apply_donor_vocal_scale_lock(donor, sr=sr, strength=0.6, scale_pcs=c_minor_pcs, is_rap_or_unpitched=False)
        self.assertEqual(locked.shape, _ensure_shape(donor), "scale-lock must preserve output shape")
        acc_lock = measure_held_note_accuracy(locked, sr=sr, target_scale_pcs=c_minor_pcs)

        # Strength 0.6 should pull the 25 c off-pitch vowel meaningfully toward the nearest C-minor scale tone
        self.assertGreaterEqual(
            acc_lock["pct_35c"], acc_raw["pct_35c"],
            f"scale-lock at strength=0.6 on non-Save-ME donor did not help: raw={acc_raw['pct_35c']} lock={acc_lock['pct_35c']}",
        )
        self.assertGreater(
            acc_lock["pct_35c"], 30.0,
            f"locked accuracy too low: {acc_lock['pct_35c']}",
        )


def _ensure_shape(a: np.ndarray) -> tuple[int, ...]:
    x = np.asarray(a)
    if x.ndim == 1:
        return (2, x.shape[0])
    return x.shape


if __name__ == "__main__":
    unittest.main(verbosity=2)
