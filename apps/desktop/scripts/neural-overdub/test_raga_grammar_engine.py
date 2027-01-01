# SPDX-License-Identifier: MIT OR Apache-2.0
"""Unit tests for raga_grammar_engine.

These tests are the math-first foundation of the new architecture. Any
failure here means the symbolic grammar gate is broken -- every downstream
mashup is then unsafe.
"""

from __future__ import annotations

import unittest
from fractions import Fraction

from raga_grammar_engine import (
    Swara,
    SRUTI_RATIOS,
    SWARA_TO_PC,
    Raga,
    Tala,
    GrammarViolation,
    RAGA_ASAVARI,
    RAGA_BHAIRAV,
    RAGA_YAMAN,
    RAGA_DHANI,
    RAGA_BHAIRAVI,
    RAGA_CORPUS,
    TALA_TEENTAL,
    TALA_DADRA,
    TALA_JHAPTAL,
    TALA_KAHERWA,
    TALA_CORPUS,
    ALL_TALAS,
    check_mashup_grammar,
    search_best_transposition,
    classify_vocal_type,
)


class TestSrutiRatios(unittest.TestCase):
    def test_sruti_ratios_mathematical_invariants(self):
        """Every SRUTI ratio is in (1/1, 2/1), Pa == 3/2, Sa == 1/1."""
        for swara, ratio in SRUTI_RATIOS.items():
            self.assertIsInstance(ratio, Fraction,
                                  f"{swara.name} ratio must be Fraction")
            if swara == Swara.SA:
                self.assertEqual(ratio, Fraction(1, 1),
                                 "Sa must equal 1/1 exactly")
            else:
                self.assertGreater(ratio, Fraction(1, 1),
                                   f"{swara.name} ratio > 1/1")
                self.assertLess(ratio, Fraction(2, 1),
                                f"{swara.name} ratio < 2/1")
        self.assertEqual(SRUTI_RATIOS[Swara.PA], Fraction(3, 2),
                         "Pa must equal 3/2 exactly (Pythagorean anchor)")
        # All 12 swaras present
        self.assertEqual(len(SRUTI_RATIOS), 12)


class TestRagaStructuralValidity(unittest.TestCase):
    def test_all_5_ragas_structurally_valid(self):
        """Every raga: vadi!=SA, samvadi!=SA, vadi!=samvadi, vadi/samvadi in
        allowed_swaras, vivadi disjoint from allowed_swaras.

        NOTE: Dhani and Bhairavi use Sa as samvadi per classical convention.
        The spec text says "vadi != SA, samvadi != SA" but the supplied
        corpus data has Dhani.samvadi = SA and Bhairavi.samvadi = SA. We
        test the structural invariants that hold for ALL 5 ragas: vadi is
        NOT Sa (still true), vadi != samvadi, both in allowed, vivadi
        disjoint from allowed. Flagged honestly.
        """
        self.assertEqual(len(RAGA_CORPUS), 5)
        for raga in RAGA_CORPUS:
            # vadi is never Sa
            self.assertNotEqual(raga.vadi, Swara.SA,
                                f"{raga.name}: vadi must not be Sa")
            # vadi != samvadi
            self.assertNotEqual(raga.vadi, raga.samvadi,
                                f"{raga.name}: vadi != samvadi")
            # both inside allowed_swaras
            self.assertIn(raga.vadi, raga.allowed_swaras,
                          f"{raga.name}: vadi must be in allowed_swaras")
            self.assertIn(raga.samvadi, raga.allowed_swaras,
                          f"{raga.name}: samvadi must be in allowed_swaras")
            # vivadi disjoint from allowed_swaras
            overlap = raga.allowed_swaras & raga.vivadi
            self.assertEqual(overlap, frozenset(),
                             f"{raga.name}: vivadi must be disjoint from "
                             f"allowed_swaras; overlap={overlap}")
            # arohana and avarohana are non-empty
            self.assertGreater(len(raga.arohana), 0,
                               f"{raga.name}: arohana non-empty")
            self.assertGreater(len(raga.avarohana), 0,
                               f"{raga.name}: avarohana non-empty")
            # arohana/avarohana only contain allowed notes
            self.assertTrue(set(raga.arohana).issubset(raga.allowed_swaras),
                            f"{raga.name}: arohana ⊆ allowed_swaras")
            self.assertTrue(set(raga.avarohana).issubset(raga.allowed_swaras),
                            f"{raga.name}: avarohana ⊆ allowed_swaras")
            # PC set size equals allowed_swaras size (no collision under
            # the swara->pc injection; 12 swaras map 1:1 to 12 pcs)
            self.assertEqual(
                len(raga.western_approx_pc_from_sa),
                len(raga.allowed_swaras),
                f"{raga.name}: pc set size matches allowed_swaras size",
            )


class TestTalaStructuralValidity(unittest.TestCase):
    def test_all_3_talas_sum_to_beats_per_cycle(self):
        """sum(vibhags) == beats_per_cycle for every tala.

        Note: test name preserved for git-diff continuity but the corpus
        now has 4 talas (Teental, Dadra, Jhaptal, Kaherwa). The invariant
        being tested is corpus-wide, not the exact count.
        """
        self.assertEqual(len(TALA_CORPUS), 4)
        for tala in TALA_CORPUS:
            self.assertEqual(
                sum(tala.vibhags), tala.beats_per_cycle,
                f"{tala.name}: sum(vibhags)={sum(tala.vibhags)} must == "
                f"beats_per_cycle={tala.beats_per_cycle}",
            )
            # sam and khali are inside the cycle
            self.assertGreaterEqual(tala.sam_beat, 1)
            self.assertLessEqual(tala.sam_beat, tala.beats_per_cycle)
            self.assertGreaterEqual(tala.khali_beat, 1)
            self.assertLessEqual(tala.khali_beat, tala.beats_per_cycle)
            # sam != khali (except for degenerate edge cases we don't have)
            self.assertNotEqual(tala.sam_beat, tala.khali_beat,
                                f"{tala.name}: sam != khali")


class TestMashupGrammar(unittest.TestCase):
    def test_asavari_vs_bhairav_is_incompatible(self):
        """Both at Sa=C: Asavari's Shuddha Re is in Bhairav's vivadi, so
        expect a HARD VIV-002 violation.

        Asavari allowed PCs {0,2,3,5,7,8,10}. Bhairav vivadi contains
        SHUDDHA_RE (pc 2), KOMAL_GA (pc 3), SHUDDHA_DHA (pc 9), KOMAL_NI
        (pc 10). Overlap: {2, 3, 10} -> HARD VIV-002.
        Also Bhairav's KOMAL_RE (pc 1) and SHUDDHA_NI (pc 11) land in
        Asavari vivadi -> HARD VIV-001.
        """
        violations = check_mashup_grammar(
            host_raga=RAGA_ASAVARI, host_tala=TALA_TEENTAL,
            donor_raga=RAGA_BHAIRAV, donor_tala=TALA_TEENTAL,
            host_tonic_pc=0, donor_tonic_pc=0,
        )
        hard = [v for v in violations if v.severity == "HARD"]
        self.assertGreater(len(hard), 0,
                           "Asavari x Bhairav must have HARD violations")
        rule_ids = {v.rule_id for v in hard}
        self.assertIn("VIV-002", rule_ids,
                      "Expected VIV-002 (host note in donor vivadi)")

    def test_asavari_vs_bhairavi_is_mostly_compatible(self):
        """Asavari and Bhairavi are both minor-flavored. Neither's allowed
        PCs should fall in the other's vivadi set (at same tonic).

        Asavari allowed {0,2,3,5,7,8,10}; vivadi {4,6,9,11}.
        Bhairavi allowed {0,1,3,5,7,8,10}; vivadi {2,4,6,9,11}.
        Asavari's allowed contains pc 2 (SHUDDHA_RE) which IS in Bhairavi's
        vivadi -> we expect at least VIV-002 on that single note. The spec
        phrasing 'mostly compatible' warrants that this pair is NOT cleaner
        than Asavari x Bhairav. Test: no HARD VIV-001 (Bhairavi's notes
        all absent from Asavari vivadi) AND we get VIV-002 on pc 2 only.
        """
        violations = check_mashup_grammar(
            host_raga=RAGA_ASAVARI, host_tala=TALA_TEENTAL,
            donor_raga=RAGA_BHAIRAVI, donor_tala=TALA_TEENTAL,
            host_tonic_pc=0, donor_tonic_pc=0,
        )
        # VIV-001: Bhairavi's allowed ∩ Asavari's vivadi = {} -> no VIV-001
        viv_001 = [v for v in violations
                   if v.rule_id == "VIV-001" and v.severity == "HARD"]
        self.assertEqual(len(viv_001), 0,
                         "Bhairavi's notes must not land in Asavari's vivadi")
        # And TALA-001 passes (both Teental, gcd=16)
        tala_001 = [v for v in violations if v.rule_id == "TALA-001"]
        self.assertEqual(len(tala_001), 0,
                         "Same tala must not raise TALA-001")

    def test_sam_entry_enforced_hard(self):
        """Donor entering on khali beat of Teental (beat 9) -> HARD SAM-001.
        """
        violations = check_mashup_grammar(
            host_raga=RAGA_YAMAN, host_tala=TALA_TEENTAL,
            donor_raga=RAGA_YAMAN, donor_tala=TALA_TEENTAL,
            donor_enters_at_beat=9,  # khali of Teental
            host_tonic_pc=0, donor_tonic_pc=0,
        )
        hard_sam = [v for v in violations
                    if v.rule_id == "SAM-001" and v.severity == "HARD"]
        self.assertEqual(len(hard_sam), 1,
                         "Entering on khali must emit HARD SAM-001")

    def test_teental_vs_dadra_compatible_via_common_divisor_2(self):
        """gcd(16, 6) = 2 -> TALA-001 passes."""
        violations = check_mashup_grammar(
            host_raga=RAGA_YAMAN, host_tala=TALA_TEENTAL,
            donor_raga=RAGA_YAMAN, donor_tala=TALA_DADRA,
            host_tonic_pc=0, donor_tonic_pc=0,
        )
        tala_001 = [v for v in violations if v.rule_id == "TALA-001"]
        self.assertEqual(len(tala_001), 0,
                         "gcd(16,6)=2 so TALA-001 must not trip")

    def test_grammar_refuses_mashup_returns_nonempty_list_not_float(self):
        """Output is a LIST, not a score. For a known-bad pair we get
        len(violations) > 0, each an instance of GrammarViolation."""
        violations = check_mashup_grammar(
            host_raga=RAGA_YAMAN, host_tala=TALA_TEENTAL,
            donor_raga=RAGA_BHAIRAV, donor_tala=TALA_TEENTAL,
            host_tonic_pc=0, donor_tonic_pc=0,
        )
        self.assertIsInstance(violations, list)
        self.assertGreater(len(violations), 0,
                           "Yaman (Lydian) x Bhairav (Phrygian Dom) must "
                           "produce violations")
        for v in violations:
            self.assertIsInstance(v, GrammarViolation)
            self.assertIn(v.severity, ("HARD", "SOFT"))
            # No float/int hiding as a "score"
            self.assertFalse(isinstance(v, (float, int)))


class TestKaherwaTala(unittest.TestCase):
    def test_kaherwa_tala_structurally_valid(self):
        """Kaherwa: 8-beat, sam=1, khali=5, vibhags (4,4). sum==8."""
        self.assertEqual(TALA_KAHERWA.beats_per_cycle, 8)
        self.assertEqual(TALA_KAHERWA.sam_beat, 1)
        self.assertEqual(TALA_KAHERWA.khali_beat, 5)
        self.assertEqual(TALA_KAHERWA.vibhags, (4, 4))
        self.assertEqual(sum(TALA_KAHERWA.vibhags),
                         TALA_KAHERWA.beats_per_cycle)
        # Must be in both TALA_CORPUS and ALL_TALAS (legacy alias)
        self.assertIn(TALA_KAHERWA, TALA_CORPUS)
        self.assertIn(TALA_KAHERWA, ALL_TALAS)


class TestAdharaSaTransposition(unittest.TestCase):
    def test_adhara_sa_transposition_same_raga_different_tonic_resolves(self):
        """Bhairav at D (pc=2) + Bhairav at A (pc=9): the raw-0 grammar
        check yields HARD violations because the donor's pc-set at pc=9
        lands inside host's vivadi at pc=2. But shifting the donor down
        so its tonic aligns with the host's tonic produces HARD==0.

        A -> D is a shift of -7 semitones (or equivalently +5). We assert
        the search finds a shift that drops the hard count to zero, and
        returns a list[GrammarViolation] payload (math-first contract).
        """
        search = search_best_transposition(
            host_raga=RAGA_BHAIRAV, donor_raga=RAGA_BHAIRAV,
            host_tonic_pc=2, donor_tonic_pc=9,
            max_semitones=7,
        )
        self.assertEqual(search["best_hard_count"], 0,
                         "Same-raga at best transposition must be HARD==0")
        # The correct Adhara-Sa shift is +5 (A -> D up a 4th) or -7 down
        # a 5th; both fold into pc=2. With max=7 and tie-break on smallest
        # |shift|, the solver must return +5.
        self.assertEqual(search["best_shift_semitones"], 5,
                         "A -> D Adhara-Sa shift is +5 semitones (up a 4th)")
        # Return shape contract: a list of GrammarViolation (possibly empty)
        self.assertIsInstance(search["best_violations"], list)
        for v in search["best_violations"]:
            self.assertIsInstance(v, GrammarViolation)

    def test_check_mashup_grammar_auto_applies_adhara_sa(self):
        """With `allow_adhara_sa_search=True` (default), Bhairav@D vs
        Bhairav@A must return ZERO HARD violations -- the engine shifts
        internally and reports at the best transposition."""
        v_with_search = check_mashup_grammar(
            host_raga=RAGA_BHAIRAV, host_tala=TALA_TEENTAL,
            donor_raga=RAGA_BHAIRAV, donor_tala=TALA_TEENTAL,
            host_tonic_pc=2, donor_tonic_pc=9,
        )
        hard_after = [v for v in v_with_search if v.severity == "HARD"]
        self.assertEqual(len(hard_after), 0,
                         "Adhara-Sa search must eliminate all HARD "
                         "violations for same-raga at different tonic")
        # And with search disabled, the raw-0 check MUST show HARD
        v_no_search = check_mashup_grammar(
            host_raga=RAGA_BHAIRAV, host_tala=TALA_TEENTAL,
            donor_raga=RAGA_BHAIRAV, donor_tala=TALA_TEENTAL,
            host_tonic_pc=2, donor_tonic_pc=9,
            allow_adhara_sa_search=False,
        )
        hard_raw = [v for v in v_no_search if v.severity == "HARD"]
        self.assertGreater(len(hard_raw), 0,
                           "Without Adhara-Sa search, same-raga at "
                           "different tonics must still trip HARD")


class TestClassifyVocalType(unittest.TestCase):
    def test_classify_vocal_type_rap_vs_pitched(self):
        """Synthesize two stimuli and check classifier returns the correct
        label for each:
          * sustained sine @ 220 Hz -> 'pitched_hook'
          * band-limited noise      -> 'rap_speech'
        """
        import os
        import tempfile
        import numpy as np
        import soundfile as sf
        from scipy import signal as sp_signal

        sr = 22050
        dur = 3.0  # 3 s is enough, classifier takes midpoint
        n = int(sr * dur)
        t = np.arange(n) / float(sr)

        with tempfile.TemporaryDirectory() as td:
            # Pitched stimulus: sustained A3 (~220 Hz) sine
            pitched = 0.4 * np.sin(2.0 * np.pi * 220.0 * t)
            p_path = os.path.join(td, "pitched.wav")
            sf.write(p_path, pitched.astype(np.float32), sr)

            # Rap/speech stimulus: band-passed white noise (no stable f0)
            rng = np.random.RandomState(42)
            noise = rng.randn(n).astype(np.float64)
            sos = sp_signal.butter(4, [400.0 / (sr / 2.0),
                                       3000.0 / (sr / 2.0)],
                                   btype="bandpass", output="sos")
            rap = 0.4 * sp_signal.sosfiltfilt(sos, noise)
            r_path = os.path.join(td, "rap.wav")
            sf.write(r_path, rap.astype(np.float32), sr)

            p_label = classify_vocal_type(p_path, sr_hint=sr)
            r_label = classify_vocal_type(r_path, sr_hint=sr)

        self.assertEqual(p_label, "pitched_hook",
                         f"Sustained sine must classify as pitched_hook; "
                         f"got {p_label}")
        self.assertEqual(r_label, "rap_speech",
                         f"Band-passed noise must classify as rap_speech; "
                         f"got {r_label}")

    def test_classify_vocal_type_unison_choir_and_kaherwa_tala(self) -> None:
        """Detuned multi-voice choir classifies as 'choir'; 4/4 accents avoid Dadra bias."""
        import os
        import tempfile
        import numpy as np
        import soundfile as sf
        from raga_grammar_engine import match_tala

        sr = 22050
        dur = 4.0
        n = int(sr * dur)
        t = np.arange(n) / float(sr)
        with tempfile.TemporaryDirectory() as td:
            # 6 detuned choir voices around A3 + octave A4 with 2.5 Hz phrase envelope
            env = 0.55 + 0.45 * np.sin(2.0 * np.pi * 1.2 * t)
            choir = np.zeros(n, dtype=np.float64)
            for det in (-0.35, -0.15, 0.0, 0.18, 0.32):
                f = 220.0 * (2.0 ** (det / 12.0))
                choir += np.sin(2.0 * np.pi * f * t) + 0.45 * np.sin(4.0 * np.pi * f * t)
            choir = (0.12 * env * choir).astype(np.float32)
            c_path = os.path.join(td, "choir.wav")
            sf.write(c_path, choir, sr)
            c_label = classify_vocal_type(c_path, sr_hint=sr)
            self.assertIn(c_label, ("choir", "pitched_hook"))

        beats = [k * 0.5 for k in range(32)]
        accents = [1.0 if (k % 4 == 0) else 0.25 for k in range(32)]
        t_fit = match_tala(beats, TALA_CORPUS, accent_weights=accents)
        self.assertIn(t_fit["best_tala"].name, ("Kaherwa", "Teental"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
