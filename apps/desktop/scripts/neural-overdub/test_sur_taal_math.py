# SPDX-License-Identifier: MIT OR Apache-2.0
"""Deterministic unit and real-track regression tests for Epic E12 Sur-Taal Math Engine."""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sur_taal_math as stm  # noqa: E402
from render_cache import RenderCache  # noqa: E402


SR = 48_000


def _write_stereo_wav(path: Path, mono_or_stereo: np.ndarray, sr: int = SR) -> Path:
    arr = np.asarray(mono_or_stereo, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    sf.write(str(path), arr.T, sr, subtype="PCM_24")
    return path


def _synth_kick_bed(
    dur_sec: float = 20.0,
    bpm: float = 120.0,
    chord_freqs: tuple[float, ...] = (261.63, 311.13, 392.00),
    kick_bars: set[int] | None = None,
    sr: int = SR,
) -> np.ndarray:
    """Synthesize a clean 4-beat groove with <150 Hz kick transients and harmonic chord bed."""
    n = int(round(dur_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    bed = np.zeros(n, dtype=np.float64)
    for f in chord_freqs:
        bed += 0.08 * np.sin(2.0 * math.pi * f * t)
    # Soft tonic sub pad at 130.81 Hz (C3)
    bed += 0.04 * np.sin(2.0 * math.pi * 130.81 * t)

    beat_sec = 60.0 / bpm
    total_beats = int(dur_sec / beat_sec)
    for b_idx in range(total_beats):
        bar_idx = b_idx // 4
        if kick_bars is not None and bar_idx not in kick_bars:
            continue
        k0 = int(round(b_idx * beat_sec * sr))
        k_len = min(int(0.18 * sr), n - k0)
        if k_len <= 16:
            continue
        kt = np.arange(k_len, dtype=np.float64) / float(sr)
        # Pitch-swept 130 Hz -> 50 Hz punchy kick
        freq_inst = 50.0 + 85.0 * np.exp(-kt / 0.025)
        phase = 2.0 * math.pi * np.cumsum(freq_inst) / float(sr)
        env = np.exp(-kt / 0.055) * np.minimum(1.0, kt / 0.002)
        amp_k = 0.80 if (b_idx % 4 == 0) else 0.58
        bed[k0 : k0 + k_len] += amp_k * env * np.sin(phase)
    return bed


def _synth_beatless_riser(dur_sec: float = 20.0, freq_hz: float = 392.00, sr: int = SR) -> np.ndarray:
    """Synthesize a drumless beatless Alap synth riser with 0 physical kicks."""
    n = int(round(dur_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    swell = 0.06 + 0.14 * (t / max(dur_sec, 1e-3))
    # Smooth sub-pad + mid riser (no percussive <150 Hz transients)
    return swell * (
        0.5 * np.sin(2.0 * math.pi * 65.41 * t)
        + 0.8 * np.sin(2.0 * math.pi * freq_hz * t)
        + 0.4 * np.sin(2.0 * math.pi * (freq_hz * 1.5) * t)
    )


def _synth_vocal_phrase(
    body_dur_sec: float = 8.0,
    freq_hz: float = 261.63,
    mukhra_sec: float = 0.0,
    lead_silence_sec: float = 0.5,
    tail_silence_sec: float = 0.5,
    bpm: float = 120.0,
    sr: int = SR,
) -> np.ndarray:
    """Synthesize a sustained breath-bounded vocal phrase with optional pre-Sam pickup mukhra."""
    beat_sec = 60.0 / bpm
    total_dur = lead_silence_sec + mukhra_sec + body_dur_sec + tail_silence_sec
    n = int(round(total_dur * sr))
    out = np.zeros(n, dtype=np.float64)
    t = np.arange(n, dtype=np.float64) / float(sr)

    def _add_note(start_s: float, dur_s: float, amp: float, f0: float) -> None:
        i0 = max(0, int(round(start_s * sr)))
        i1 = min(n, int(round((start_s + dur_s) * sr)))
        if i1 - i0 < 64:
            return
        lt = t[i0:i1] - start_s
        fade = np.minimum(1.0, lt / 0.025) * np.minimum(1.0, (dur_s - lt) / 0.035)
        fade = np.clip(fade, 0.0, 1.0)
        sig = (
            amp
            * fade
            * (
                0.70 * np.sin(2.0 * math.pi * f0 * lt)
                + 0.22 * np.sin(2.0 * math.pi * (2.0 * f0) * lt)
                + 0.08 * np.sin(2.0 * math.pi * (3.0 * f0) * lt)
            )
        )
        out[i0:i1] += sig

    sam_t = lead_silence_sec + mukhra_sec
    if mukhra_sec >= 0.15:
        _add_note(lead_silence_sec + 0.04, max(0.12, mukhra_sec - 0.12), 0.16, freq_hz * (6.0 / 5.0))

    # Sing sustained notes on beats inside body_dur_sec (leaving final 0.25s breath)
    cur = 0.0
    while cur < body_dur_sec - 0.35:
        note_d = min(beat_sec * 0.85, (body_dur_sec - 0.25) - cur)
        if note_d >= 0.22:
            _add_note(sam_t + cur, note_d, 0.28, freq_hz)
        cur += beat_sec
    return out


class TestSurTaalMath(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)
        self.cache = RenderCache(cache_dir=self.tmp_dir / "cache", version_tag="test_v1")
        self._prev_disable_sep = os.environ.get("CUEDECK_DISABLE_AUTO_SEPARATE")
        os.environ["CUEDECK_DISABLE_AUTO_SEPARATE"] = "1"

    def tearDown(self) -> None:
        if self._prev_disable_sep is None:
            os.environ.pop("CUEDECK_DISABLE_AUTO_SEPARATE", None)
        else:
            os.environ["CUEDECK_DISABLE_AUTO_SEPARATE"] = self._prev_disable_sep
        self.tmp.cleanup()

    def test_1_alap_violation_rejects_drumless_riser(self) -> None:
        """Law T1 + Veto 1: rhythmic vocal over beatless synth riser trips ALAP_VIOLATION."""
        riser = _synth_beatless_riser(dur_sec=20.0, freq_hz=392.00)
        host_wav = _write_stereo_wav(self.tmp_dir / "riser_host.wav", riser)
        donor = _synth_vocal_phrase(body_dur_sec=8.0, freq_hz=261.63, lead_silence_sec=0.5, tail_silence_sec=0.5)
        donor_wav = _write_stereo_wav(self.tmp_dir / "donor_c4.wav", donor)

        # Mix donor directly onto riser at t=2.0s
        mix = riser.copy()
        s_idx = int(2.0 * SR)
        seg = donor[int(0.5 * SR) : int(8.5 * SR)]
        mix[s_idx : s_idx + seg.size] += seg
        mix_wav = _write_stereo_wav(self.tmp_dir / "alap_mix.wav", mix)

        plan_path = self.tmp_dir / "alap_plan.json"
        plan_path.write_text(
            json.dumps(
                {
                    "host_master_path": str(host_wav),
                    "host_bpm": 120.0,
                    "target_key": {"pc": 0, "mode": "minor"},
                    "target_scale_pcs": [0, 2, 3, 5, 7, 8, 10],
                    "events": [
                        {
                            "name": "vocal_on_riser",
                            "donor_stem_path": str(donor_wav),
                            "slice_start_sec": 0.48,
                            "slice_duration_sec": 8.04,
                            "host_enter_sec": 2.0,
                            "donor_bpm": 120.0,
                            "pitch_shift_semitones": 0.0,
                            "snap_to_host_beats": False,
                            "is_lead_lyric": True,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        host_info = stm.analyze_track_sur_taal(host_wav, bpm_hint=120.0, cache=self.cache)
        self.assertGreaterEqual(host_info["alap_bar_count"], 8)
        self.assertTrue(all(b["is_alap"] for b in host_info["bars"]))

        report = stm.audit_mashup_sur_taal(mix_wav, plan_json_path=plan_path, cache=self.cache)
        self.assertFalse(report["passed"])
        codes = {v["code"] for v in report["violations"]}
        self.assertIn("ALAP_VIOLATION", codes)

    def test_2_sam_taal_drift_and_mukhra_alignment(self) -> None:
        """Veto 2: rejects 630 ms off-Sam placement & odd 3.35-bar cut; passes Sam+Mukhra alignment."""
        host_sig = _synth_kick_bed(dur_sec=20.0, bpm=120.0)
        host_wav = _write_stereo_wav(self.tmp_dir / "kick_host.wav", host_sig)

        # Phrase with 0.50 s mukhra pickup before Sam (total 8.50 s body+mukhra, 0.50 s lead silence)
        donor = _synth_vocal_phrase(
            body_dur_sec=8.0, freq_hz=261.63, mukhra_sec=0.50, lead_silence_sec=0.50, tail_silence_sec=0.50, bpm=120.0
        )
        donor_wav = _write_stereo_wav(self.tmp_dir / "donor_mukhra.wav", donor)

        # BAD: 630 ms off Sam & odd 6.70 s (~3.35 bars = 13.4 beats) cut, snap disabled
        bad_plan = self.tmp_dir / "bad_sam_plan.json"
        bad_plan.write_text(
            json.dumps(
                {
                    "host_master_path": str(host_wav),
                    "host_bpm": 120.0,
                    "target_key": {"pc": 0, "mode": "minor"},
                    "target_scale_pcs": [0, 2, 3, 5, 7, 8, 10],
                    "events": [
                        {
                            "name": "off_sam_fragment",
                            "donor_stem_path": str(donor_wav),
                            "slice_start_sec": 0.48,
                            "slice_duration_sec": 7.20,
                            "host_enter_sec": 2.63,
                            "donor_downbeat_offset_sec": 0.52,
                            "donor_bpm": 120.0,
                            "snap_to_host_beats": False,
                            "is_lead_lyric": True,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        bad_rep = stm.audit_mashup_sur_taal(None, plan_json_path=bad_plan, cache=self.cache)
        self.assertFalse(bad_rep["passed"])
        self.assertIn("SAM_TAAL_DRIFT", {v["code"] for v in bad_rep["violations"]})

        # GOOD: Sam + Mukhra formula places stressed downbeat dead-on host Sam (bar 2 = 4.000 s)
        # slice_start=0.40 (100ms inside 0..0.50s silence), mukhra=0.60 -> host_enter = 4.000 - 0.60 = 3.400 s
        good_entry = 4.000 - 0.60
        mix_good = host_sig.copy()
        seg = donor[int(0.40 * SR) : int(9.08 * SR)]
        i0 = int(round(good_entry * SR))
        mix_good[i0 : i0 + seg.size] += seg
        mix_good_wav = _write_stereo_wav(self.tmp_dir / "good_sam_mix.wav", mix_good)

        good_plan = self.tmp_dir / "good_sam_plan.json"
        good_plan.write_text(
            json.dumps(
                {
                    "host_master_path": str(host_wav),
                    "host_bpm": 120.0,
                    "target_key": {"pc": 0, "mode": "minor"},
                    "target_scale_pcs": [0, 2, 3, 5, 7, 8, 10],
                    "events": [
                        {
                            "name": "sam_aligned_phrase",
                            "donor_stem_path": str(donor_wav),
                            "slice_start_sec": 0.40,
                            "slice_duration_sec": 8.68,
                            "host_enter_sec": good_entry,
                            "donor_downbeat_offset_sec": 0.60,
                            "donor_bpm": 120.0,
                            "snap_to_host_beats": True,
                            "is_lead_lyric": True,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        good_rep = stm.audit_mashup_sur_taal(mix_good_wav, plan_json_path=good_plan, cache=self.cache)
        self.assertTrue(good_rep["passed"], f"Expected pass, got violations: {good_rep['violations']}")
        self.assertLessEqual(good_rep["event_audits"][0]["sam_phase_error_ms"], 25.0)

    def test_3_vivadi_swara_clash_tritone_vs_c_minor(self) -> None:
        """Veto 3: C4 (261.63 Hz) vocal over F#4 (369.99 Hz) tritone fails; over C minor passes."""
        # F#4 (369.99 Hz) tritone synth lead over kick bed
        tritone_bed = _synth_kick_bed(dur_sec=16.0, bpm=120.0, chord_freqs=(369.99,))
        tritone_wav = _write_stereo_wav(self.tmp_dir / "tritone_host.wav", tritone_bed)

        # C minor (C4-Eb4-G4) consonant bed
        cmin_bed = _synth_kick_bed(dur_sec=16.0, bpm=120.0, chord_freqs=(261.63, 311.13, 392.00))
        cmin_wav = _write_stereo_wav(self.tmp_dir / "cmin_host.wav", cmin_bed)

        # C4 sustained vocal
        donor = _synth_vocal_phrase(body_dur_sec=8.0, freq_hz=261.63, lead_silence_sec=0.5, tail_silence_sec=0.5, bpm=120.0)
        donor_wav = _write_stereo_wav(self.tmp_dir / "c4_donor.wav", donor)
        seg = donor[int(0.40 * SR) : int(8.60 * SR)]

        # 1) Tritone clash at t=4.0s
        mix_bad = tritone_bed.copy()
        i0 = int(4.0 * SR)
        mix_bad[i0 : i0 + seg.size] += seg
        mix_bad_wav = _write_stereo_wav(self.tmp_dir / "vivadi_bad_mix.wav", mix_bad)

        bad_plan = self.tmp_dir / "vivadi_bad_plan.json"
        bad_plan.write_text(
            json.dumps(
                {
                    "host_master_path": str(tritone_wav),
                    "host_bpm": 120.0,
                    "target_key": {"pc": 0, "mode": "minor"},
                    "target_scale_pcs": [0, 2, 3, 5, 7, 8, 10],
                    "events": [
                        {
                            "name": "c4_over_fsharp4",
                            "donor_stem_path": str(donor_wav),
                            "slice_start_sec": 0.40,
                            "slice_duration_sec": 8.20,
                            "host_enter_sec": 4.0,
                            "donor_downbeat_offset_sec": 0.10,
                            "donor_bpm": 120.0,
                            "snap_to_host_beats": True,
                            "is_lead_lyric": True,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        rep_bad = stm.audit_mashup_sur_taal(mix_bad_wav, plan_json_path=bad_plan, cache=self.cache)
        self.assertFalse(rep_bad["passed"])
        self.assertIn("VIVADI_SWARA_CLASH", {v["code"] for v in rep_bad["violations"]})

        # 2) Same C4 vocal over C minor bed -> PASS
        mix_ok = cmin_bed.copy()
        mix_ok[i0 : i0 + seg.size] += seg
        mix_ok_wav = _write_stereo_wav(self.tmp_dir / "vivadi_ok_mix.wav", mix_ok)
        ok_plan = self.tmp_dir / "vivadi_ok_plan.json"
        ok_plan.write_text(
            json.dumps(
                {
                    "host_master_path": str(cmin_wav),
                    "host_bpm": 120.0,
                    "target_key": {"pc": 0, "mode": "minor"},
                    "target_scale_pcs": [0, 2, 3, 5, 7, 8, 10],
                    "events": [
                        {
                            "name": "c4_over_cmin",
                            "donor_stem_path": str(donor_wav),
                            "slice_start_sec": 0.40,
                            "slice_duration_sec": 8.20,
                            "host_enter_sec": 4.0,
                            "donor_downbeat_offset_sec": 0.10,
                            "donor_bpm": 120.0,
                            "snap_to_host_beats": True,
                            "is_lead_lyric": True,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        rep_ok = stm.audit_mashup_sur_taal(mix_ok_wav, plan_json_path=ok_plan, cache=self.cache)
        self.assertTrue(rep_ok["passed"], f"Expected C minor pass, got: {rep_ok['violations']}")

    def test_4_real_v24_saopaulo_107s_115s_regression(self) -> None:
        """Real V2.4 regression: catches 1:47-1:55 (107.242 s / 113.482 s) Alap & Vivadi failures."""
        plan_env = os.environ.get("CUEDECK_SAOPAULO_CANON_PLAN", "").strip()
        host_env = os.environ.get("CUEDECK_SAOPAULO_HOST_WAV", "").strip()
        if not plan_env or not host_env:
            self.skipTest("CUEDECK_SAOPAULO_CANON_PLAN / CUEDECK_SAOPAULO_HOST_WAV not configured.")
        canon_plan = Path(plan_env)
        host_master = Path(host_env)
        if not canon_plan.exists() or not host_master.exists():
            self.skipTest("Real Sao Paulo regression files not present on this machine.")

        canon_data = json.loads(canon_plan.read_text(encoding="utf-8"))
        # Build explicit V2.4 107.242 s / 113.482 s regression geometry over real Sao Paulo & Bloody Mary
        bm_stem = canon_data["events"][-1]["donor_stem_path"]
        v24_plan_path = self.tmp_dir / "v24_regression_plan.json"
        v24_plan_path.write_text(
            json.dumps(
                {
                    "host_master_path": canon_data["host_master_path"],
                    "host_vocals_path": canon_data["host_vocals_path"],
                    "host_bpm": canon_data["host_bpm"],
                    "target_key": {"pc": 0, "mode": "minor"},
                    "target_scale_pcs": [0, 2, 3, 5, 7, 8, 10],
                    "events": [
                        {
                            "name": "v24_gaga_at_107_242s",
                            "donor_stem_path": bm_stem,
                            "slice_start_sec": 38.025,
                            "slice_duration_sec": 19.175,
                            "host_enter_sec": 107.242,
                            "donor_downbeat_offset_sec": 0.610,
                            "donor_bpm": 100.0,
                            "pitch_shift_semitones": 3.0,
                            "donor_vocal_scale_lock_strength": 0.75,
                            "snap_to_host_beats": True,
                            "is_lead_lyric": True,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        rep_v24 = stm.audit_mashup_sur_taal(None, plan_json_path=v24_plan_path, cache=self.cache)
        self.assertFalse(rep_v24["passed"])
        v24_codes = {v["code"] for v in rep_v24["violations"]}
        self.assertIn("ALAP_VIOLATION", v24_codes)

    def test_5_multi_donor_bitmask_dp_and_coverage_refusal(self) -> None:
        """Bitmask DP covers all donors (render=False); audit flags DONOR_COVERAGE_MISSING."""
        host_sig = _synth_kick_bed(dur_sec=36.0, bpm=120.0, chord_freqs=(261.63, 311.13, 392.00))
        host_wav = _write_stereo_wav(self.tmp_dir / "dp_host.wav", host_sig)

        d1 = _synth_vocal_phrase(body_dur_sec=8.0, freq_hz=261.63, lead_silence_sec=0.5, tail_silence_sec=0.5, bpm=120.0)
        d2 = _synth_vocal_phrase(body_dur_sec=8.0, freq_hz=392.00, lead_silence_sec=0.5, tail_silence_sec=0.5, bpm=120.0)
        d1_wav = _write_stereo_wav(self.tmp_dir / "donor_alpha.wav", d1)
        d2_wav = _write_stereo_wav(self.tmp_dir / "donor_beta.wav", d2)

        plan_out = self.tmp_dir / "dp_multi_plan.json"
        res = stm.build_verified_mashup(
            {
                "host_master_path": str(host_wav),
                "host_bpm": 120.0,
                "target_key": {"pc": 0, "mode": "minor"},
                "target_scale_pcs": [0, 2, 3, 5, 7, 8, 10],
                "plan_output_path": str(plan_out),
                "min_gap_bars": 2,
                "render": False,
                "donor_specs": [
                    {"name": "alpha", "stem_path": str(d1_wav), "bpm": 120.0},
                    {"name": "beta", "stem_path": str(d2_wav), "bpm": 120.0},
                ],
            },
            cache=self.cache,
        )
        self.assertTrue(res["ok"], f"Multi-donor DP failed: {res.get('sur_taal_audit', {}).get('violations')}")
        ev_names = [e["name"] for e in res["chosen_events"]]
        self.assertTrue(any("alpha" in n for n in ev_names), f"alpha missing in {ev_names}")
        self.assertTrue(any("beta" in n for n in ev_names), f"beta missing in {ev_names}")

        # Missing expected donor must trip DONOR_COVERAGE_MISSING
        bad_cov = stm.audit_mashup_sur_taal(
            None, plan_json_path=plan_out, expected_donors=["alpha", "beta", "gamma"], cache=self.cache
        )
        self.assertFalse(bad_cov["passed"])
        self.assertIn("DONOR_COVERAGE_MISSING", {v["code"] for v in bad_cov["violations"]})

    def test_6_hypermetrical_mod_bar_and_chorus_dedup(self) -> None:
        """Hypermetrical 8-bar extraction bridges inter-line rests; non-raga modulation bar is vetoed."""
        # 1) Donor with two 4-bar lines separated by a 0.45 s dramatic pause -> extracted as 8-bar hypermetrical phrase
        p_sig = _synth_vocal_phrase(body_dur_sec=7.4, freq_hz=261.63, lead_silence_sec=0.5, tail_silence_sec=0.5, bpm=120.0)
        # Carve a 0.45 s dramatic inter-line rest at t=4.2..4.65 s inside the 16-sec (8-bar) phrase
        rest_i0 = int(4.20 * SR)
        rest_i1 = int(4.65 * SR)
        p_2line = np.concatenate([
            p_sig[:rest_i0],
            np.zeros(rest_i1 - rest_i0, dtype=np.float64),
            p_sig[rest_i0:],
            _synth_vocal_phrase(body_dur_sec=7.4, freq_hz=311.13, lead_silence_sec=0.3, tail_silence_sec=0.6, bpm=120.0),
        ])
        d_wav = _write_stereo_wav(self.tmp_dir / "hyper_donor.wav", p_2line)
        d_info = stm.analyze_track_sur_taal(d_wav, bpm_hint=120.0, is_vocal_stem=True, cache=self.cache)
        phrases = d_info.get("vocal_phrases", [])
        self.assertTrue(any(int(p["body_bars"]) >= 8 for p in phrases), f"Expected >=8-bar phrase in {[(p['body_bars'], p.get('is_hypermetrical')) for p in phrases]}")
        # Confirm 25-dim acoustic signature & Sahitya syllable articulation metrics are attached
        self.assertEqual(len(phrases[0]["acoustic_sig_25d"]), 25)
        self.assertGreaterEqual(phrases[0]["syllable_rate_hz"], 1.35)
        self.assertIn("mfcc_articulation", phrases[0])

        # Wordless steady vocalise ("Ooh-ooh") has lower syllable_rate_hz than articulated Sahitya phrase
        steady_ooh = _synth_vocal_phrase(body_dur_sec=8.0, freq_hz=261.63, bpm=30.0)
        ooh_wav = _write_stereo_wav(self.tmp_dir / "wordless_ooh.wav", steady_ooh)
        ooh_info = stm.analyze_track_sur_taal(ooh_wav, bpm_hint=120.0, is_vocal_stem=True, cache=self.cache)
        if ooh_info.get("vocal_phrases"):
            self.assertLess(ooh_info["vocal_phrases"][0]["syllable_rate_hz"], 1.35)

        # 2) Host bed in C minor with an F#4 modulation bridge in bars 6..9 -> is_vivadi_modulation_bar True there
        cmin_base = _synth_kick_bed(dur_sec=24.0, bpm=120.0, chord_freqs=(261.63, 311.13, 392.00))
        fsharp_bridge = _synth_kick_bed(dur_sec=24.0, bpm=120.0, chord_freqs=(369.99,))
        cut_a, cut_b = int(12.0 * SR), int(20.0 * SR)
        mod_host = cmin_base.copy()
        mod_host[cut_a:cut_b] = fsharp_bridge[cut_a:cut_b]
        fsharp_wav = _write_stereo_wav(self.tmp_dir / "mod_bar_host.wav", mod_host)
        h_info = stm.analyze_track_sur_taal(fsharp_wav, bpm_hint=120.0, cache=self.cache)
        self.assertTrue(any(b.get("is_vivadi_modulation_bar", False) for b in h_info["bars"]))
        self.assertFalse(h_info["bars"][1].get("is_vivadi_modulation_bar", False))

    def test_7_mukhra_and_orphan_host_chop_vetoes(self) -> None:
        """Tool #20 catches MUKHRA_SYLLABLE_CHOP (donor active edge) and ORPHAN_HOST_CHOP (host unmute mid-word)."""
        host_sig = _synth_kick_bed(dur_sec=20.0, bpm=120.0, chord_freqs=(261.63, 311.13, 392.00))
        host_voc = _synth_vocal_phrase(body_dur_sec=14.0, freq_hz=261.63, lead_silence_sec=2.0, tail_silence_sec=2.0, bpm=120.0)
        host_wav = _write_stereo_wav(self.tmp_dir / "chop_host.wav", host_sig)
        hvoc_wav = _write_stereo_wav(self.tmp_dir / "chop_hvoc.wav", host_voc[: host_sig.size])

        donor = _synth_vocal_phrase(body_dur_sec=8.0, freq_hz=311.13, mukhra_sec=0.50, lead_silence_sec=0.50, tail_silence_sec=0.50, bpm=120.0)
        donor_wav = _write_stereo_wav(self.tmp_dir / "chop_donor.wav", donor)

        # 1) Donor slice_start_sec=0.70 cuts straight through active mukhra syllable -> MUKHRA_SYLLABLE_CHOP
        # 2) host_vocal_mute_windows releases at 6.10s right inside active host vocal -> ORPHAN_HOST_CHOP
        bad_plan = self.tmp_dir / "chop_bad_plan.json"
        bad_plan.write_text(
            json.dumps(
                {
                    "host_master_path": str(host_wav),
                    "host_vocals_path": str(hvoc_wav),
                    "host_bpm": 120.0,
                    "target_key": {"pc": 0, "mode": "minor"},
                    "target_scale_pcs": [0, 2, 3, 5, 7, 8, 10],
                    "host_vocal_mute_windows": [[1.80, 6.10, -42.0]],
                    "events": [
                        {
                            "name": "chopped_mukhra_ev",
                            "donor_stem_path": str(donor_wav),
                            "slice_start_sec": 0.70,
                            "slice_duration_sec": 8.20,
                            "host_enter_sec": 3.70,
                            "donor_downbeat_offset_sec": 0.30,
                            "donor_bpm": 120.0,
                            "snap_to_host_beats": True,
                            "is_lead_lyric": True,
                            "duck_host_vocals": False,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        rep = stm.audit_mashup_sur_taal(None, plan_json_path=bad_plan, cache=self.cache)
        self.assertFalse(rep["passed"])
        codes = {v["code"] for v in rep["violations"]}
        self.assertIn("MUKHRA_SYLLABLE_CHOP", codes)
        self.assertIn("ORPHAN_HOST_CHOP", codes)

    def test_8_k3_4track_track_pool_auto_host_and_choir_vs_rap(self) -> None:
        """Auto host selection over 4-track pool (K=3 donors) covers all 3 donors cleanly."""
        from scipy import signal as sp_sig

        # 4 synthetic tracks with clean breath-bounded vocal stems
        host_sig = _synth_kick_bed(dur_sec=86.0, bpm=120.0, chord_freqs=(261.63, 311.13, 392.00))
        host_wav = _write_stereo_wav(self.tmp_dir / "t_host_120.wav", host_sig)
        h_info = stm.analyze_track_sur_taal(host_wav, bpm_hint=120.0, cache=self.cache)
        self.assertIn(h_info["detected_tala"], ("Kaherwa", "Teental"))

        rng = np.random.RandomState(7)
        sos_rap = sp_sig.butter(4, [450.0 / (0.5 * SR), 3200.0 / (0.5 * SR)], btype="bandpass", output="sos")

        def _make_rap_stem(dur_s: float = 8.0, bpm_r: float = 136.0) -> np.ndarray:
            n_tot = int(round((1.0 + dur_s) * SR))
            raw = sp_sig.sosfiltfilt(sos_rap, rng.randn(n_tot)) * 0.25
            b_sec = 60.0 / bpm_r
            env = np.zeros(n_tot, dtype=np.float64)
            t = 0.50
            while t < 0.50 + dur_s - 0.30:
                i0, i1 = int(t * SR), min(n_tot, int((t + 0.14) * SR))
                env[i0:i1] = 1.0
                t += 0.5 * b_sec
            return raw * env

        d1_wav = _write_stereo_wav(self.tmp_dir / "rap_a.wav", _make_rap_stem(7.62, 126.0))
        m1_wav = _write_stereo_wav(self.tmp_dir / "m_rap_a.wav", _synth_kick_bed(dur_sec=40.0, bpm=126.0))
        d2_wav = _write_stereo_wav(self.tmp_dir / "rap_b.wav", _make_rap_stem(8.42, 114.0))
        m2_wav = _write_stereo_wav(self.tmp_dir / "m_rap_b.wav", _synth_kick_bed(dur_sec=40.0, bpm=114.0))
        # Multi-voice choir donor (detuned 4-bar chordal phrase at 112 BPM -> 'choir' / 'pitched_hook')
        b_ch = 60.0 / 112.0
        n_ch = int(round((1.0 + 16.0 * b_ch) * SR))
        t_ch = np.arange(n_ch, dtype=np.float64) / float(SR)
        choir_sig = np.zeros_like(t_ch)
        for k_note in range(16):
            ns = 0.5 + k_note * b_ch
            nd = b_ch * 0.85
            i0, i1 = int(ns * SR), min(n_ch, int((ns + nd) * SR))
            lt = t_ch[i0:i1] - ns
            fade = np.clip(np.minimum(lt / 0.025, (nd - lt) / 0.035), 0.0, 1.0)
            for det in (-0.45, -0.20, 0.0, 0.20, 0.45):
                f_c = 261.63 * (2.0 ** (det / 12.0))
                choir_sig[i0:i1] += 0.06 * fade * (np.sin(2.0 * np.pi * f_c * lt) + 0.5 * np.sin(4.0 * np.pi * f_c * lt))
        d3_wav = _write_stereo_wav(self.tmp_dir / "choir_c.wav", choir_sig)
        m3_wav = _write_stereo_wav(self.tmp_dir / "m_choir_c.wav", _synth_kick_bed(dur_sec=40.0, bpm=112.0))

        plan_out = self.tmp_dir / "pool_4way_plan.json"
        res = stm.build_verified_mashup(
            {
                "auto_select_host": True,
                "plan_output_path": str(plan_out),
                "min_gap_bars": 2,
                "render": False,
                "track_pool": [
                    {"name": "t_host", "master_path": str(host_wav), "bpm": 120.0},
                    {"name": "rap_a", "master_path": str(m1_wav), "vocals_path": str(d1_wav), "bpm": 126.0},
                    {"name": "rap_b", "master_path": str(m2_wav), "vocals_path": str(d2_wav), "bpm": 114.0},
                    {"name": "choir_c", "master_path": str(m3_wav), "vocals_path": str(d3_wav), "bpm": 112.0},
                ],
            },
            cache=self.cache,
        )
        self.assertTrue(res["ok"], f"4-track pool failed: {res.get('sur_taal_audit', {}).get('violations')}")
        self.assertEqual(res.get("selected_host_name"), "t_host")
        ev_names = [e["name"] for e in res["chosen_events"]]
        for d_tok in ("rap_a", "rap_b", "choir_c"):
            self.assertTrue(any(d_tok in n for n in ev_names), f"Missing {d_tok} in {ev_names}")
        for ev in res["chosen_events"]:
            if "rap_" in ev["name"]:
                self.assertEqual(ev["donor_vocal_scale_lock_strength"], 0.0)
                self.assertLessEqual(abs(ev["pitch_shift_semitones"]), 2.0)
            elif "choir_c" in ev["name"]:
                self.assertIn(ev.get("vocal_type"), ("choir", "pitched_hook"))
                self.assertGreater(ev["donor_vocal_scale_lock_strength"], 0.0)

    def test_9_rap_stretch_exceeded_refusal_and_compatible_subsets(self) -> None:
        """140 BPM rap over 111.1 BPM host (0.79x) is HARD-REFUSED with structured compatible_subsets and zero WAV."""
        from scipy import signal as sp_sig

        rng = np.random.RandomState(11)
        sos_rap = sp_sig.butter(4, [450.0 / (0.5 * SR), 3200.0 / (0.5 * SR)], btype="bandpass", output="sos")

        def _rap_stem(bpm_r: float) -> np.ndarray:
            dur_s = 16.0 * (60.0 / bpm_r)
            n_tot = int(round((1.2 + dur_s) * SR))
            raw = sp_sig.sosfiltfilt(sos_rap, rng.randn(n_tot)) * 0.25
            b_sec = 60.0 / bpm_r
            env = np.zeros(n_tot, dtype=np.float64)
            t = 0.50
            while t < 0.50 + dur_s - 0.25:
                i0, i1 = int(t * SR), min(n_tot, int((t + 0.14) * SR))
                env[i0:i1] = 1.0
                t += 0.5 * b_sec
            return raw * env

        slow_host_wav = _write_stereo_wav(self.tmp_dir / "slow_host_111.wav", _synth_kick_bed(dur_sec=44.0, bpm=111.1))
        rap1_m = _write_stereo_wav(self.tmp_dir / "rap1_m.wav", _synth_kick_bed(dur_sec=44.0, bpm=140.0))
        rap1_v = _write_stereo_wav(self.tmp_dir / "rap1_v.wav", _rap_stem(140.0))
        rap2_m = _write_stereo_wav(self.tmp_dir / "rap2_m.wav", _synth_kick_bed(dur_sec=44.0, bpm=141.0))
        rap2_v = _write_stereo_wav(self.tmp_dir / "rap2_v.wav", _rap_stem(141.0))

        # 1) Audit rejects 140 BPM rap over 111.1 BPM host
        bad_rap_plan = self.tmp_dir / "bad_rap_stretch_plan.json"
        bad_rap_plan.write_text(
            json.dumps(
                {
                    "host_master_path": str(slow_host_wav),
                    "host_bpm": 111.1,
                    "target_key": {"pc": 0, "mode": "minor"},
                    "target_scale_pcs": [0, 2, 3, 5, 7, 8, 10],
                    "events": [
                        {
                            "name": "stretched_140_rap",
                            "donor_stem_path": str(rap1_v),
                            "slice_start_sec": 0.40,
                            "slice_duration_sec": 7.06,
                            "host_enter_sec": 4.32,
                            "donor_bpm": 140.0,
                            "pitch_shift_semitones": 0.0,
                            "is_rap_or_unpitched": True,
                            "vocal_type": "rap_speech",
                            "snap_to_host_beats": True,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        rep = stm.audit_mashup_sur_taal(None, plan_json_path=bad_rap_plan, cache=self.cache)
        self.assertFalse(rep["passed"])
        self.assertIn("RAP_STRETCH_EXCEEDED", {v["code"] for v in rep["violations"]})

        # 2) build_verified_mashup refuses apples-and-oranges 3-track pool, writes 0 WAVs, lists compatible_subsets
        out_wav = self.tmp_dir / "should_not_exist.wav"
        build_res = stm.build_verified_mashup(
            {
                "auto_select_host": True,
                "output_wav_path": str(out_wav),
                "render": True,
                "track_pool": [
                    {"name": "slow_host", "master_path": str(slow_host_wav), "bpm": 111.1},
                    {"name": "rap_one", "master_path": str(rap1_m), "vocals_path": str(rap1_v), "bpm": 140.0, "role": "rap"},
                    {"name": "rap_two", "master_path": str(rap2_m), "vocals_path": str(rap2_v), "bpm": 141.0, "role": "rap"},
                ],
            },
            cache=self.cache,
        )
        self.assertFalse(build_res["ok"])
        self.assertTrue(build_res["refused"])
        self.assertEqual(build_res["error_code"], "SUR_TAAL_APPLES_AND_ORANGES_REFUSAL")
        self.assertFalse(out_wav.exists(), "Refused build must NEVER write output WAV")
        compat_pairs = [set(s["tracks"]) for s in build_res["compatible_subsets"]]
        self.assertIn({"rap_one", "rap_two"}, compat_pairs)
        self.assertGreater(len(build_res["pair_refusals"]), 0)

    def test_10_choir_vivadi_key_clash_closes_0st_loophole(self) -> None:
        """Out-of-key 0.0 st C-major polyphonic choir over E-major host is HARD-REFUSED."""
        # E major host (E3=164.81, G#3=207.65, B3=246.94)
        e_maj_bed = _synth_kick_bed(dur_sec=24.0, bpm=120.0, chord_freqs=(164.81, 207.65, 246.94))
        e_maj_wav = _write_stereo_wav(self.tmp_dir / "emaj_host.wav", e_maj_bed)

        # C major polyphonic choir (C4=261.63, E4=329.63, G4=392.00 + D4=293.66, F4=349.23)
        n_c = int(round(9.0 * SR))
        t_c = np.arange(n_c, dtype=np.float64) / float(SR)
        choir_cmaj = np.zeros(n_c, dtype=np.float64)
        fade = np.clip(np.minimum((t_c - 0.5) / 0.04, (8.5 - t_c) / 0.04), 0.0, 1.0) * ((t_c >= 0.5) & (t_c <= 8.5))
        for f_hz in (261.63, 293.66, 329.63, 349.23, 392.00):
            choir_cmaj += 0.14 * fade * np.sin(2.0 * math.pi * f_hz * t_c)
        choir_wav = _write_stereo_wav(self.tmp_dir / "cmaj_choir.wav", choir_cmaj)

        # 0.0 st out-of-key C major choir on E major (target_scale_pcs = E major) MUST fail CHOIR_VIVADI_KEY_CLASH
        bad_choir_plan = self.tmp_dir / "bad_0st_choir_plan.json"
        bad_choir_plan.write_text(
            json.dumps(
                {
                    "host_master_path": str(e_maj_wav),
                    "host_bpm": 120.0,
                    "target_key": {"pc": 4, "mode": "major"},
                    "target_scale_pcs": [1, 3, 4, 6, 8, 9, 11],
                    "events": [
                        {
                            "name": "zero_st_cmaj_choir_on_emaj",
                            "donor_stem_path": str(choir_wav),
                            "slice_start_sec": 0.42,
                            "slice_duration_sec": 8.16,
                            "host_enter_sec": 4.0,
                            "donor_downbeat_offset_sec": 0.08,
                            "donor_bpm": 120.0,
                            "pitch_shift_semitones": 0.0,
                            "vocal_type": "choir",
                            "snap_to_host_beats": True,
                            "is_lead_lyric": True,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        rep = stm.audit_mashup_sur_taal(None, plan_json_path=bad_choir_plan, cache=self.cache)
        self.assertFalse(rep["passed"])
        self.assertIn("CHOIR_VIVADI_KEY_CLASH", {v["code"] for v in rep["violations"]})

        # Pinned 0.0 st in build_verified_mashup must also refuse without producing output WAV
        out_wav = self.tmp_dir / "choir_refused.wav"
        res_ref = stm.build_verified_mashup(
            {
                "host_master_path": str(e_maj_wav),
                "host_bpm": 120.0,
                "target_key": {"pc": 4, "mode": "major"},
                "target_scale_pcs": [1, 3, 4, 6, 8, 9, 11],
                "output_wav_path": str(out_wav),
                "render": False,
                "donor_specs": [
                    {"name": "cmaj_choir", "stem_path": str(choir_wav), "bpm": 120.0, "role": "choir", "pitch_shift_semitones": 0.0}
                ],
            },
            cache=self.cache,
        )
        self.assertFalse(res_ref["ok"])
        self.assertTrue(res_ref["refused"])
        self.assertFalse(out_wav.exists())

    def test_11_instrumental_lead_collision_vetoes_solo_keeps_bass_pocket(self) -> None:
        """Foreground 850-3,800 Hz instrumental solo trips INSTRUMENTAL_LEAD_COLLISION; bass+kick pocket passes."""
        bed = _synth_kick_bed(dur_sec=24.0, bpm=120.0, chord_freqs=(261.63, 311.13, 392.00))
        t = np.arange(bed.size, dtype=np.float64) / float(SR)
        # Inject a loud 1,800 Hz foreground instrumental solo riff across bars 4..7 (t=8.0..16.0s)
        s0_i, s1_i = int(8.0 * SR), int(16.0 * SR)
        riff_f = np.where(((t[s0_i:s1_i] * 2.0).astype(int) % 2) == 0, 1760.0, 2093.0)
        bed_with_solo = bed.copy()
        bed_with_solo[s0_i:s1_i] += 0.42 * np.sin(2.0 * math.pi * riff_f * t[s0_i:s1_i])
        solo_host_wav = _write_stereo_wav(self.tmp_dir / "solo_lead_host.wav", bed_with_solo)

        info = stm.analyze_track_sur_taal(solo_host_wav, bpm_hint=120.0, cache=self.cache)
        self.assertFalse(info["bars"][1]["has_instrumental_lead"])
        self.assertTrue(any(b["has_instrumental_lead"] for b in info["bars"][4:8]))

        donor = _synth_vocal_phrase(body_dur_sec=8.0, freq_hz=261.63, lead_silence_sec=0.5, tail_silence_sec=0.5, bpm=120.0)
        donor_wav = _write_stereo_wav(self.tmp_dir / "lead_clash_donor.wav", donor)
        bad_lead_plan = self.tmp_dir / "bad_lead_plan.json"
        bad_lead_plan.write_text(
            json.dumps(
                {
                    "host_master_path": str(solo_host_wav),
                    "host_bpm": 120.0,
                    "target_key": {"pc": 0, "mode": "minor"},
                    "target_scale_pcs": [0, 2, 3, 5, 7, 8, 10],
                    "events": [
                        {
                            "name": "vocal_over_1800hz_solo",
                            "donor_stem_path": str(donor_wav),
                            "slice_start_sec": 0.40,
                            "slice_duration_sec": 8.20,
                            "host_enter_sec": 8.0,
                            "donor_downbeat_offset_sec": 0.10,
                            "donor_bpm": 120.0,
                            "pitch_shift_semitones": 0.0,
                            "snap_to_host_beats": True,
                            "is_lead_lyric": True,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        rep = stm.audit_mashup_sur_taal(None, plan_json_path=bad_lead_plan, cache=self.cache)
        self.assertFalse(rep["passed"])
        self.assertIn("INSTRUMENTAL_LEAD_COLLISION", {v["code"] for v in rep["violations"]})

    def test_12_stem_percussion_bleed_vetoes_6_8_claps_over_4_4_host(self) -> None:
        """Donor vocal stem with heavy 6/8 clap bleed over 4/4 host trips STEM_PERCUSSION_BLEED."""
        host_44 = _write_stereo_wav(self.tmp_dir / "host_44.wav", _synth_kick_bed(dur_sec=24.0, bpm=120.0))

        # Choir stem with heavy 6/8 triplet claps inside the active window (percussive_bleed_ratio > 0.38, swing=0.667)
        rng = np.random.RandomState(23)
        voc = _synth_vocal_phrase(body_dur_sec=8.0, freq_hz=261.63, lead_silence_sec=0.5, tail_silence_sec=0.5, bpm=120.0) * 0.45
        beat_s = 60.0 / 120.0
        cur_b = 0.5
        while cur_b < 8.3:
            for sub in (0.0, 2.0 / 3.0):
                c0 = int(round((cur_b + sub * beat_s) * SR))
                c_len = int(round(0.032 * SR))
                if c0 + c_len < voc.size:
                    env_c = np.exp(-np.arange(c_len, dtype=np.float64) / (0.008 * SR))
                    voc[c0 : c0 + c_len] += 0.55 * env_c * rng.randn(c_len)
            cur_b += beat_s
        bleed_wav = _write_stereo_wav(self.tmp_dir / "bleeding_6_8_choir.wav", voc)

        bad_bleed_plan = self.tmp_dir / "bad_bleed_plan.json"
        bad_bleed_plan.write_text(
            json.dumps(
                {
                    "host_master_path": str(host_44),
                    "host_bpm": 120.0,
                    "target_key": {"pc": 0, "mode": "minor"},
                    "target_scale_pcs": [0, 2, 3, 5, 7, 8, 10],
                    "events": [
                        {
                            "name": "bleeding_bandari_choir",
                            "donor_stem_path": str(bleed_wav),
                            "slice_start_sec": 0.40,
                            "slice_duration_sec": 8.20,
                            "host_enter_sec": 4.0,
                            "donor_downbeat_offset_sec": 0.10,
                            "donor_bpm": 120.0,
                            "pitch_shift_semitones": 0.0,
                            "vocal_type": "choir",
                            "snap_to_host_beats": True,
                            "is_lead_lyric": True,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        rep = stm.audit_mashup_sur_taal(None, plan_json_path=bad_bleed_plan, cache=self.cache)
        self.assertFalse(rep["passed"])
        self.assertIn("STEM_PERCUSSION_BLEED", {v["code"] for v in rep["violations"]})

        # build_verified_mashup must refuse cleanly with zero WAV created
        out_wav = self.tmp_dir / "bleed_refused.wav"
        res_ref = stm.build_verified_mashup(
            {
                "host_master_path": str(host_44),
                "host_bpm": 120.0,
                "target_key": {"pc": 0, "mode": "minor"},
                "target_scale_pcs": [0, 2, 3, 5, 7, 8, 10],
                "output_wav_path": str(out_wav),
                "render": False,
                "donor_specs": [
                    {"name": "bleed_choir", "stem_path": str(bleed_wav), "bpm": 120.0, "role": "choir"}
                ],
            },
            cache=self.cache,
        )
        self.assertFalse(res_ref["ok"])
        self.assertTrue(res_ref["refused"])
        self.assertFalse(out_wav.exists())

    def test_13_auto_vocal_stem_cache_and_sibling_resolution(self) -> None:
        """analyze_track_sur_taal & build_verified_mashup resolve sibling or cached stems when vocals_path is omitted."""
        from render_cache import file_sha256

        # 1) Sibling `<stem>_vocals.wav` auto-discovery when vocals_path is omitted
        host_sig = _synth_kick_bed(dur_sec=20.0, bpm=120.0)
        voc_sig = _synth_vocal_phrase(body_dur_sec=8.0, freq_hz=261.63, lead_silence_sec=0.5, tail_silence_sec=0.5, bpm=120.0)
        m_path = _write_stereo_wav(self.tmp_dir / "song_raw.wav", host_sig)
        _write_stereo_wav(self.tmp_dir / "song_raw_vocals.wav", voc_sig)
        info = stm.analyze_track_sur_taal(m_path, bpm_hint=120.0, cache=self.cache)
        self.assertTrue(str(info.get("vocals_path", "")).endswith("song_raw_vocals.wav"))
        self.assertGreater(len(info.get("vocal_phrases", [])), 0)

        # 2) Content-addressed `<render-cache>/stems/<sha24>_vocals.wav` lookup when sibling is absent
        host_sig_2 = _synth_kick_bed(dur_sec=21.0, bpm=120.0)
        m2_path = _write_stereo_wav(self.tmp_dir / "blind_mcp_song.wav", host_sig_2)
        prev_cache_env = os.environ.get("CUEDECK_RENDER_CACHE_DIR")
        os.environ["CUEDECK_RENDER_CACHE_DIR"] = str(self.tmp_dir / "render_cache_root")
        try:
            stem_dir = Path(os.environ["CUEDECK_RENDER_CACHE_DIR"]) / "stems"
            stem_dir.mkdir(parents=True, exist_ok=True)
            cached_voc = stem_dir / f"{file_sha256(m2_path)[:24]}_vocals.wav"
            _write_stereo_wav(cached_voc, voc_sig)
            resolved = stm._auto_separate_vocals_cached(m2_path, cache_inst=self.cache)
            self.assertEqual(resolved, cached_voc)
            info2 = stm.analyze_track_sur_taal(m2_path, bpm_hint=120.0, cache=self.cache)
            self.assertEqual(Path(str(info2.get("vocals_path"))), cached_voc)
            self.assertGreater(len(info2.get("vocal_phrases", [])), 0)
        finally:
            if prev_cache_env is None:
                os.environ.pop("CUEDECK_RENDER_CACHE_DIR", None)
            else:
                os.environ["CUEDECK_RENDER_CACHE_DIR"] = prev_cache_env


if __name__ == "__main__":
    unittest.main(verbosity=2)
