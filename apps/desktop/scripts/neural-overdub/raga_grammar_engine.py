# SPDX-License-Identifier: MIT OR Apache-2.0
"""CueDeck symbolic raga/tala grammar compatibility engine.

Math-first architecture (post V2.2 reward-hacking incident, 2027-01-01):
quality is a raga/tala grammar gate BEFORE any DSP layer. The engine emits
a LIST of GrammarViolation records -- empty = compatible, non-empty = refuse.
Numbers get optimized against; lists don't.

Sruti ratios are Pythagorean (3-limit just intonation) per classical Indian
theory: every ratio is a power of 3/2 folded into (1/1, 2/1). Cross-checked
against Wikipedia "Shruti (music)" and Bharata's Natya Shastra summary. Komal
Ga = 32/27 (Pythagorean minor 3rd), Shuddha Ga = 81/64 (Pythagorean major
3rd), etc. Sa = 1/1 and Pa = 3/2 are fixed anchors.

MCP integration: this module exposes
(extract_pitch_class_profile, match_raga, match_tala, check_mashup_grammar)
as pure functions with JSON-serializable outputs. To wrap as an MCP tool,
see the `raga_grammar_mcp_schema.json` spec (to be written by user's MCP
team -- ping claude-pm with the target MCP surface).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field, asdict
from enum import IntEnum
from fractions import Fraction
from math import gcd
from typing import Iterable


# ----------------------------------------------------------------------------
# Swara enum + sruti ratios (Pythagorean, 3-limit).
# ----------------------------------------------------------------------------


class Swara(IntEnum):
    SA = 0           # Shadja,          1/1
    KOMAL_RE = 1     # Komal Rishabh,   256/243
    SHUDDHA_RE = 2   # Shuddha Rishabh, 9/8
    KOMAL_GA = 3     # Komal Gandhar,   32/27
    SHUDDHA_GA = 4   # Shuddha Gandhar, 81/64
    SHUDDHA_MA = 5   # Shuddha Madhyam, 4/3
    TEEVRA_MA = 6    # Teevra Madhyam,  729/512
    PA = 7           # Pancham,         3/2
    KOMAL_DHA = 8    # Komal Dhaivat,   128/81
    SHUDDHA_DHA = 9  # Shuddha Dhaivat, 27/16
    KOMAL_NI = 10    # Komal Nishad,    16/9
    SHUDDHA_NI = 11  # Shuddha Nishad,  243/128


SRUTI_RATIOS: dict[Swara, Fraction] = {
    Swara.SA:          Fraction(1, 1),
    Swara.KOMAL_RE:    Fraction(256, 243),
    Swara.SHUDDHA_RE:  Fraction(9, 8),
    Swara.KOMAL_GA:    Fraction(32, 27),
    Swara.SHUDDHA_GA:  Fraction(81, 64),
    Swara.SHUDDHA_MA:  Fraction(4, 3),
    Swara.TEEVRA_MA:   Fraction(729, 512),
    Swara.PA:          Fraction(3, 2),
    Swara.KOMAL_DHA:   Fraction(128, 81),
    Swara.SHUDDHA_DHA: Fraction(27, 16),
    Swara.KOMAL_NI:    Fraction(16, 9),
    Swara.SHUDDHA_NI:  Fraction(243, 128),
}

# Pitch-class (Sa=C semitone index, 0..11) mapping for audio-feature matching.
# Komal Re=Db, Shuddha Re=D, Komal Ga=Eb, Shuddha Ga=E, Shuddha Ma=F,
# Teevra Ma=F#, Pa=G, Komal Dha=Ab, Shuddha Dha=A, Komal Ni=Bb, Shuddha Ni=B.
SWARA_TO_PC: dict[Swara, int] = {
    Swara.SA: 0, Swara.KOMAL_RE: 1, Swara.SHUDDHA_RE: 2,
    Swara.KOMAL_GA: 3, Swara.SHUDDHA_GA: 4, Swara.SHUDDHA_MA: 5,
    Swara.TEEVRA_MA: 6, Swara.PA: 7, Swara.KOMAL_DHA: 8,
    Swara.SHUDDHA_DHA: 9, Swara.KOMAL_NI: 10, Swara.SHUDDHA_NI: 11,
}


# ----------------------------------------------------------------------------
# Data classes: Raga, Tala, GrammarViolation.
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Raga:
    name: str
    allowed_swaras: frozenset          # frozenset[Swara]
    vadi: Swara
    samvadi: Swara
    vivadi: frozenset                  # explicitly forbidden notes
    arohana: tuple                     # tuple[Swara, ...] ascending
    avarohana: tuple                   # tuple[Swara, ...] descending
    western_approx_pc_from_sa: frozenset  # frozenset[int], pc 0..11 with Sa=C


@dataclass(frozen=True)
class Tala:
    name: str
    beats_per_cycle: int
    sam_beat: int                      # 1-indexed
    khali_beat: int                    # 1-indexed
    vibhags: tuple                     # tuple[int, ...] beats per vibhag
    western_time_sig_approx: str


@dataclass
class GrammarViolation:
    rule_id: str
    severity: str                      # "HARD" | "SOFT"
    description: str
    evidence: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "description": self.description,
            "evidence": self.evidence,
        }


# ----------------------------------------------------------------------------
# V1 raga corpus (5 ragas).
#
# APPROXIMATION NOTE: arohana/avarohana use sorted allowed-swaras as a
# deterministic fallback for V1. Published classical patterns (e.g. Yaman's
# characteristic "Ni Re Ga Ma# Dha Ni Sa~" ascent omitting Sa in arohana) are
# NOT yet encoded. When chalan-grammar rules land in V2 this corpus must be
# replaced with curated patterns from a primary source (Bhatkhande's
# Kramik Pustak Malika or similar). Flagged honestly per spec.
# ----------------------------------------------------------------------------


def _sorted_aroha_avaroha(allowed: frozenset) -> tuple[tuple, tuple]:
    asc = tuple(sorted(allowed, key=lambda s: int(s)))
    desc = tuple(reversed(asc))
    return asc, desc


_ASAVARI_ALLOWED = frozenset({
    Swara.SA, Swara.SHUDDHA_RE, Swara.KOMAL_GA, Swara.SHUDDHA_MA,
    Swara.PA, Swara.KOMAL_DHA, Swara.KOMAL_NI,
})
_ASAVARI_AR, _ASAVARI_AV = _sorted_aroha_avaroha(_ASAVARI_ALLOWED)

RAGA_ASAVARI = Raga(
    name="Asavari",
    allowed_swaras=_ASAVARI_ALLOWED,
    vadi=Swara.KOMAL_DHA,
    samvadi=Swara.KOMAL_GA,
    vivadi=frozenset({Swara.SHUDDHA_GA, Swara.TEEVRA_MA,
                      Swara.SHUDDHA_DHA, Swara.SHUDDHA_NI}),
    arohana=_ASAVARI_AR,
    avarohana=_ASAVARI_AV,
    western_approx_pc_from_sa=frozenset({0, 2, 3, 5, 7, 8, 10}),
)


_BHAIRAV_ALLOWED = frozenset({
    Swara.SA, Swara.KOMAL_RE, Swara.SHUDDHA_GA, Swara.SHUDDHA_MA,
    Swara.PA, Swara.KOMAL_DHA, Swara.SHUDDHA_NI,
})
_BHAIRAV_AR, _BHAIRAV_AV = _sorted_aroha_avaroha(_BHAIRAV_ALLOWED)

RAGA_BHAIRAV = Raga(
    name="Bhairav",
    allowed_swaras=_BHAIRAV_ALLOWED,
    vadi=Swara.KOMAL_DHA,
    samvadi=Swara.KOMAL_RE,
    vivadi=frozenset({Swara.SHUDDHA_RE, Swara.KOMAL_GA, Swara.TEEVRA_MA,
                      Swara.SHUDDHA_DHA, Swara.KOMAL_NI}),
    arohana=_BHAIRAV_AR,
    avarohana=_BHAIRAV_AV,
    western_approx_pc_from_sa=frozenset({0, 1, 4, 5, 7, 8, 11}),
)


_YAMAN_ALLOWED = frozenset({
    Swara.SA, Swara.SHUDDHA_RE, Swara.SHUDDHA_GA, Swara.TEEVRA_MA,
    Swara.PA, Swara.SHUDDHA_DHA, Swara.SHUDDHA_NI,
})
_YAMAN_AR, _YAMAN_AV = _sorted_aroha_avaroha(_YAMAN_ALLOWED)

RAGA_YAMAN = Raga(
    name="Yaman",
    allowed_swaras=_YAMAN_ALLOWED,
    vadi=Swara.SHUDDHA_GA,
    samvadi=Swara.SHUDDHA_NI,
    vivadi=frozenset({Swara.KOMAL_RE, Swara.KOMAL_GA, Swara.SHUDDHA_MA,
                      Swara.KOMAL_DHA, Swara.KOMAL_NI}),
    arohana=_YAMAN_AR,
    avarohana=_YAMAN_AV,
    western_approx_pc_from_sa=frozenset({0, 2, 4, 6, 7, 9, 11}),
)


_DHANI_ALLOWED = frozenset({
    Swara.SA, Swara.KOMAL_GA, Swara.SHUDDHA_MA, Swara.PA, Swara.KOMAL_NI,
})
_DHANI_AR, _DHANI_AV = _sorted_aroha_avaroha(_DHANI_ALLOWED)

RAGA_DHANI = Raga(
    name="Dhani",
    allowed_swaras=_DHANI_ALLOWED,
    vadi=Swara.SHUDDHA_MA,
    samvadi=Swara.SA,
    vivadi=frozenset({Swara.KOMAL_RE, Swara.SHUDDHA_RE, Swara.SHUDDHA_GA,
                      Swara.TEEVRA_MA, Swara.KOMAL_DHA, Swara.SHUDDHA_DHA,
                      Swara.SHUDDHA_NI}),
    arohana=_DHANI_AR,
    avarohana=_DHANI_AV,
    western_approx_pc_from_sa=frozenset({0, 3, 5, 7, 10}),
)


_BHAIRAVI_ALLOWED = frozenset({
    Swara.SA, Swara.KOMAL_RE, Swara.KOMAL_GA, Swara.SHUDDHA_MA,
    Swara.PA, Swara.KOMAL_DHA, Swara.KOMAL_NI,
})
_BHAIRAVI_AR, _BHAIRAVI_AV = _sorted_aroha_avaroha(_BHAIRAVI_ALLOWED)

RAGA_BHAIRAVI = Raga(
    name="Bhairavi",
    allowed_swaras=_BHAIRAVI_ALLOWED,
    vadi=Swara.SHUDDHA_MA,
    samvadi=Swara.SA,
    vivadi=frozenset({Swara.SHUDDHA_RE, Swara.SHUDDHA_GA, Swara.TEEVRA_MA,
                      Swara.SHUDDHA_DHA, Swara.SHUDDHA_NI}),
    arohana=_BHAIRAVI_AR,
    avarohana=_BHAIRAVI_AV,
    western_approx_pc_from_sa=frozenset({0, 1, 3, 5, 7, 8, 10}),
)


RAGA_CORPUS: list[Raga] = [
    RAGA_ASAVARI, RAGA_BHAIRAV, RAGA_YAMAN, RAGA_DHANI, RAGA_BHAIRAVI,
]


# ----------------------------------------------------------------------------
# V1 tala corpus (3 talas).
# ----------------------------------------------------------------------------


TALA_TEENTAL = Tala(
    name="Teental",
    beats_per_cycle=16,
    sam_beat=1,
    khali_beat=9,
    vibhags=(4, 4, 4, 4),
    western_time_sig_approx="4/4",
)

TALA_DADRA = Tala(
    name="Dadra",
    beats_per_cycle=6,
    sam_beat=1,
    khali_beat=4,
    vibhags=(3, 3),
    western_time_sig_approx="6/8",
)

TALA_JHAPTAL = Tala(
    name="Jhaptal",
    beats_per_cycle=10,
    sam_beat=1,
    khali_beat=6,
    vibhags=(2, 3, 2, 3),
    western_time_sig_approx="10/8",
)

# Kaherwa (Keherwa): 8-beat light tala, 4+4 vibhags. Dominant in Bollywood /
# rap / hook-driven pop ("filmi 8/8"). Sam on beat 1, khali on beat 5.
TALA_KAHERWA = Tala(
    name="Kaherwa",
    beats_per_cycle=8,
    sam_beat=1,
    khali_beat=5,
    vibhags=(4, 4),
    western_time_sig_approx="4/4",
)


TALA_CORPUS: list[Tala] = [TALA_TEENTAL, TALA_DADRA, TALA_JHAPTAL, TALA_KAHERWA]
# Legacy alias: `sur_taal_math` imports TALA_CORPUS as ALL_TALAS. Add an
# explicit re-export so the name is discoverable at module level.
ALL_TALAS: list[Tala] = TALA_CORPUS


# ----------------------------------------------------------------------------
# Audio feature extraction.
# ----------------------------------------------------------------------------


def extract_pitch_class_profile(audio_path: str) -> dict:
    """Extract top-N pitch classes and relative weights from audio.

    Uses librosa chroma_cqt. Returns
    {'pc_weights': {0..11: float}, 'tonic_pc': int, 'scale_pcs': list[int]}.
    tonic_pc = argmax bin. scale_pcs = top-7 bins by weight (sorted by PC).
    """
    import librosa  # local import -- keeps test module import fast
    import numpy as np

    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    if y.size == 0:
        return {"pc_weights": {i: 0.0 for i in range(12)},
                "tonic_pc": 0, "scale_pcs": []}
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    # mean energy per pitch class over time; normalize to sum=1
    weights = chroma.mean(axis=1)
    total = float(weights.sum())
    if total <= 0.0:
        pc_weights = {i: 0.0 for i in range(12)}
    else:
        pc_weights = {int(i): float(weights[i] / total) for i in range(12)}
    tonic_pc = int(np.argmax(weights))
    # top-7 bins by weight
    top7 = sorted(range(12), key=lambda i: -weights[i])[:7]
    scale_pcs = sorted(top7)
    return {
        "pc_weights": pc_weights,
        "tonic_pc": tonic_pc,
        "scale_pcs": scale_pcs,
    }


def match_raga(pc_weights: dict, tonic_pc: int,
               candidate_ragas: list) -> dict:
    """Score each candidate raga by PC-set overlap.

    Shifts each candidate's Sa=C PC set up by `tonic_pc` semitones so the
    raga is compared at the detected key. Score = weighted sum of in-set PCs
    minus weighted sum of out-of-set PCs. Highest wins.
    """
    scored: list[tuple] = []
    for raga in candidate_ragas:
        shifted = frozenset((p + tonic_pc) % 12
                            for p in raga.western_approx_pc_from_sa)
        in_set = sum(pc_weights.get(pc, 0.0) for pc in shifted)
        out_set = sum(pc_weights.get(pc, 0.0)
                      for pc in range(12) if pc not in shifted)
        score = in_set - out_set
        scored.append((raga, float(score)))
    scored.sort(key=lambda t: -t[1])
    best = scored[0]
    # confidence = softmax-ish over top two
    if len(scored) >= 2:
        gap = scored[0][1] - scored[1][1]
        confidence = float(max(0.0, min(1.0, 0.5 + gap)))
    else:
        confidence = 1.0
    return {
        "best_raga": best[0],
        "confidence": confidence,
        "alternatives": [(r, s) for r, s in scored[1:]],
    }


def match_tala(
    beat_times_sec: list,
    candidate_talas: list,
    accent_weights: list | None = None,
) -> dict:
    """Given beat timestamps (and optional per-beat kick/onset weights), find best tala fit.

    Scores each candidate by normalized cycle alignment + vibhag/cycle accent
    periodicity (preventing naive length-division bias toward short cycles).
    """
    if len(beat_times_sec) < 2:
        return {"best_tala": candidate_talas[0], "confidence": 0.0,
                "detected_bpm": 0.0, "cycle_length_sec": 0.0}
    diffs = [beat_times_sec[i + 1] - beat_times_sec[i]
             for i in range(len(beat_times_sec) - 1)]
    diffs_sorted = sorted(diffs)
    median_ibi = diffs_sorted[len(diffs_sorted) // 2]
    if median_ibi <= 0.0:
        return {"best_tala": candidate_talas[0], "confidence": 0.0,
                "detected_bpm": 0.0, "cycle_length_sec": 0.0}
    bpm = 60.0 / median_ibi
    total_beats = len(beat_times_sec)

    # Measure 4-beat (4/4) vs 3-beat (3/4 or 6/8) periodicity when accent_weights exist
    metric_4_vs_3 = 0.0
    if accent_weights is not None and len(accent_weights) >= 8:
        w = [float(x) for x in accent_weights[:total_beats]]
        w_mean = sum(w) / len(w)
        var = sum((x - w_mean) ** 2 for x in w)
        if var > 1e-12:
            def _ac(lag: int) -> float:
                if lag >= len(w):
                    return 0.0
                num = sum((w[i] - w_mean) * (w[i + lag] - w_mean) for i in range(len(w) - lag))
                return num / var
            ac4 = max(_ac(4), _ac(8))
            ac3 = max(_ac(3), _ac(6))
            metric_4_vs_3 = ac4 - ac3

    scored: list[tuple] = []
    for tala in candidate_talas:
        b = max(1, int(tala.beats_per_cycle))
        remainder = total_beats % b
        cycle_err = min(remainder, b - remainder) / max(0.5 * b, 1.0)
        cycles_norm = min(4.0, total_beats / float(b)) / 4.0
        duple_bonus = 0.0
        if accent_weights is not None and len(accent_weights) >= 8:
            if b % 4 == 0:
                duple_bonus = 0.35 * metric_4_vs_3 + (0.04 if b == 8 else 0.02)
            elif b % 3 == 0:
                duple_bonus = -0.35 * metric_4_vs_3
        score = (1.0 - 0.35 * cycle_err) + 0.15 * cycles_norm + duple_bonus
        scored.append((tala, float(score)))
    scored.sort(key=lambda t: (-t[1], t[0].beats_per_cycle))
    best = scored[0]
    if len(scored) >= 2:
        gap = scored[0][1] - scored[1][1]
        confidence = float(max(0.0, min(1.0, 0.5 + gap)))
    else:
        confidence = 1.0
    cycle_length_sec = best[0].beats_per_cycle * median_ibi
    return {
        "best_tala": best[0],
        "confidence": confidence,
        "detected_bpm": float(bpm),
        "cycle_length_sec": float(cycle_length_sec),
    }


# ----------------------------------------------------------------------------
# Grammar compatibility check.
# ----------------------------------------------------------------------------


def _pc_set_of_raga_at_tonic(raga: Raga, tonic_pc: int) -> frozenset:
    return frozenset((p + tonic_pc) % 12 for p in raga.western_approx_pc_from_sa)


def _vivadi_pc_set_at_tonic(raga: Raga, tonic_pc: int) -> frozenset:
    return frozenset((SWARA_TO_PC[s] + tonic_pc) % 12 for s in raga.vivadi)


def _vibhag_start_beats(tala: Tala) -> frozenset:
    """Return 1-indexed beat numbers that start a vibhag."""
    starts = []
    cursor = 1
    for v in tala.vibhags:
        starts.append(cursor)
        cursor += v
    return frozenset(starts)


def check_mashup_grammar(
    host_raga: Raga, host_tala: Tala,
    donor_raga: Raga, donor_tala: Tala,
    donor_enters_at_beat: int | None = None,
    host_tonic_pc: int = 0,
    donor_tonic_pc: int = 0,
    allow_adhara_sa_search: bool = True,
    max_transposition_semitones: int = 6,
    _skip_transposition_search: bool = False,
) -> list[GrammarViolation]:
    """Return list of violations. Empty = compatible.

    HARD rules (refuse mashup):
      VIV-001: Donor allowed_swaras must have ZERO overlap with host vivadi
               (both scaled to their respective tonic).
      VIV-002: Host allowed_swaras must have ZERO overlap with donor vivadi.
      SAM-001: If donor_enters_at_beat is specified, it MUST be 1 (sam) or
               a vibhag-start. Entering on khali or mid-vibhag = hard.
      TALA-001: host_tala.beats_per_cycle and donor_tala.beats_per_cycle
                must share a common divisor >= 2.

    SOFT rules (warn, don't refuse):
      VAD-001: Host vadi and donor vadi share no ideal 4th/5th interval.
      VAD-002: Donor samvadi falls on host khali at donor_enters_at_beat.
      SHRUTI-001: Donor tonic not a member of host allowed_swaras
                  (requires transpose).

    Adhara-Sa mode: when `allow_adhara_sa_search=True` (default) and the
    two tonics differ, the function delegates to `search_best_transposition`
    and returns violations AT THE BEST SHIFT instead of the raw-0
    comparison. This is the math-first replacement for "two Bhairavs at
    different tonics look incompatible" reward hacking. Tala-based
    violations (SAM-001, TALA-001) and VAD-002 are still computed at
    raw-0 and merged in, since tala entry point is independent of pitch
    transposition.
    """
    # Adhara-Sa search: recompute pitch-grammar at best shift if tonics differ
    if (allow_adhara_sa_search and not _skip_transposition_search
            and int(host_tonic_pc) % 12 != int(donor_tonic_pc) % 12):
        search = search_best_transposition(
            host_raga=host_raga, donor_raga=donor_raga,
            host_tonic_pc=host_tonic_pc, donor_tonic_pc=donor_tonic_pc,
            max_semitones=int(max_transposition_semitones),
        )
        best_shift = int(search["best_shift_semitones"])
        shifted_donor_tonic = (int(donor_tonic_pc) + best_shift) % 12
        # Recurse with the shifted tonic, skipping further search to avoid
        # infinite recursion. Also run tala-independent rules at raw-0 so
        # tala violations are not silently lost.
        return check_mashup_grammar(
            host_raga=host_raga, host_tala=host_tala,
            donor_raga=donor_raga, donor_tala=donor_tala,
            donor_enters_at_beat=donor_enters_at_beat,
            host_tonic_pc=int(host_tonic_pc) % 12,
            donor_tonic_pc=shifted_donor_tonic,
            allow_adhara_sa_search=False,
            _skip_transposition_search=True,
        )

    violations: list[GrammarViolation] = []

    host_allowed_pcs = _pc_set_of_raga_at_tonic(host_raga, host_tonic_pc)
    donor_allowed_pcs = _pc_set_of_raga_at_tonic(donor_raga, donor_tonic_pc)
    host_vivadi_pcs = _vivadi_pc_set_at_tonic(host_raga, host_tonic_pc)
    donor_vivadi_pcs = _vivadi_pc_set_at_tonic(donor_raga, donor_tonic_pc)

    # VIV-001: donor notes that land inside host's vivadi set
    overlap_001 = donor_allowed_pcs & host_vivadi_pcs
    if overlap_001:
        violations.append(GrammarViolation(
            rule_id="VIV-001",
            severity="HARD",
            description=(f"Donor {donor_raga.name}'s scale notes "
                         f"{sorted(overlap_001)} fall inside host "
                         f"{host_raga.name}'s vivadi (forbidden) set."),
            evidence={
                "host_raga": host_raga.name,
                "donor_raga": donor_raga.name,
                "offending_pcs": sorted(int(pc) for pc in overlap_001),
                "host_vivadi_pcs": sorted(int(pc) for pc in host_vivadi_pcs),
                "donor_allowed_pcs": sorted(int(pc) for pc in donor_allowed_pcs),
            },
        ))

    # VIV-002: host notes that land inside donor's vivadi set
    overlap_002 = host_allowed_pcs & donor_vivadi_pcs
    if overlap_002:
        violations.append(GrammarViolation(
            rule_id="VIV-002",
            severity="HARD",
            description=(f"Host {host_raga.name}'s scale notes "
                         f"{sorted(overlap_002)} fall inside donor "
                         f"{donor_raga.name}'s vivadi (forbidden) set."),
            evidence={
                "host_raga": host_raga.name,
                "donor_raga": donor_raga.name,
                "offending_pcs": sorted(int(pc) for pc in overlap_002),
                "donor_vivadi_pcs": sorted(int(pc) for pc in donor_vivadi_pcs),
                "host_allowed_pcs": sorted(int(pc) for pc in host_allowed_pcs),
            },
        ))

    # SAM-001: donor entry beat must be sam or vibhag-start
    if donor_enters_at_beat is not None:
        vibhag_starts = _vibhag_start_beats(host_tala)
        if donor_enters_at_beat == host_tala.khali_beat:
            violations.append(GrammarViolation(
                rule_id="SAM-001",
                severity="HARD",
                description=(f"Donor enters on host tala {host_tala.name}'s "
                             f"khali beat {host_tala.khali_beat}. Khali is "
                             f"the 'empty' clap; entering there breaks the "
                             f"cycle's tension-release grammar."),
                evidence={
                    "donor_enters_at_beat": donor_enters_at_beat,
                    "host_tala": host_tala.name,
                    "khali_beat": host_tala.khali_beat,
                    "vibhag_starts": sorted(int(b) for b in vibhag_starts),
                },
            ))
        elif donor_enters_at_beat not in vibhag_starts:
            violations.append(GrammarViolation(
                rule_id="SAM-001",
                severity="HARD",
                description=(f"Donor enters mid-vibhag on beat "
                             f"{donor_enters_at_beat} of host tala "
                             f"{host_tala.name}. Entry must be on sam or "
                             f"a vibhag start: "
                             f"{sorted(vibhag_starts)}."),
                evidence={
                    "donor_enters_at_beat": donor_enters_at_beat,
                    "host_tala": host_tala.name,
                    "vibhag_starts": sorted(int(b) for b in vibhag_starts),
                },
            ))

    # TALA-001: cycles must share a common divisor >= 2
    common = gcd(host_tala.beats_per_cycle, donor_tala.beats_per_cycle)
    if common < 2:
        violations.append(GrammarViolation(
            rule_id="TALA-001",
            severity="HARD",
            description=(f"Host tala {host_tala.name} "
                         f"({host_tala.beats_per_cycle} beats) and donor "
                         f"tala {donor_tala.name} "
                         f"({donor_tala.beats_per_cycle} beats) share no "
                         f"common divisor >= 2; their cycles never align."),
            evidence={
                "host_tala": host_tala.name,
                "donor_tala": donor_tala.name,
                "gcd": int(common),
            },
        ))

    # SOFT: VAD-001 -- vadi-vadi interval. Ideal is 4th (5 semitones) or
    # 5th (7 semitones) apart. Warn on anything else.
    host_vadi_pc = (SWARA_TO_PC[host_raga.vadi] + host_tonic_pc) % 12
    donor_vadi_pc = (SWARA_TO_PC[donor_raga.vadi] + donor_tonic_pc) % 12
    interval = min((host_vadi_pc - donor_vadi_pc) % 12,
                   (donor_vadi_pc - host_vadi_pc) % 12)
    if interval not in (0, 5, 7):
        violations.append(GrammarViolation(
            rule_id="VAD-001",
            severity="SOFT",
            description=(f"Host vadi ({host_raga.vadi.name}) and donor vadi "
                         f"({donor_raga.vadi.name}) are {interval} semitones "
                         f"apart. Classical compatibility prefers unison, "
                         f"perfect 4th (5) or perfect 5th (7)."),
            evidence={
                "host_vadi": host_raga.vadi.name,
                "donor_vadi": donor_raga.vadi.name,
                "interval_semitones": int(interval),
            },
        ))

    # SOFT: VAD-002 -- donor samvadi landing on host khali at entry beat
    if donor_enters_at_beat is not None \
            and donor_enters_at_beat == host_tala.khali_beat:
        # Already captured as HARD SAM-001, but also warn about samvadi
        # alignment specifically.
        violations.append(GrammarViolation(
            rule_id="VAD-002",
            severity="SOFT",
            description=(f"Donor samvadi ({donor_raga.samvadi.name}) would "
                         f"sound on host khali beat "
                         f"{host_tala.khali_beat} -- weak beat placement."),
            evidence={
                "donor_samvadi": donor_raga.samvadi.name,
                "host_khali_beat": host_tala.khali_beat,
            },
        ))

    # SOFT: SHRUTI-001 -- donor tonic must live inside host's allowed set
    if donor_tonic_pc not in host_allowed_pcs:
        violations.append(GrammarViolation(
            rule_id="SHRUTI-001",
            severity="SOFT",
            description=(f"Donor tonic pc={donor_tonic_pc} is not a member "
                         f"of host {host_raga.name}'s allowed pitch-class "
                         f"set {sorted(int(p) for p in host_allowed_pcs)}. "
                         f"A transpose is required."),
            evidence={
                "donor_tonic_pc": int(donor_tonic_pc),
                "host_allowed_pcs": sorted(int(p) for p in host_allowed_pcs),
            },
        ))

    return violations


# ----------------------------------------------------------------------------
# Adhara-Sa transposition search (math-first donor-tonic re-alignment).
#
# Context: two tracks in the same raga but at different tonics are formally
# "the same scale, different Sa". The grammar engine sees donor_tonic_pc !=
# host_tonic_pc and the raw-0 check fires a bunch of VIV-001/002 because
# the donor's actual PCs land inside the host's vivadi ring. The correct
# math is to SHIFT the donor in semitones until its scale overlays the
# host's scale, then run the check at that shift.
#
# Formant-safe bounds: speech/rap tolerates <= 2 st before chipmunk /
# low-snoring artifacts dominate; pitched hooks tolerate <= 3 st with
# formant correction in the renderer. The classifier (see below) tells
# the caller which cap to apply; the search function reports both via
# `formant_safe` booleans so callers can pick a policy.
# ----------------------------------------------------------------------------


def search_best_transposition(
    host_raga: Raga, donor_raga: Raga,
    host_tonic_pc: int, donor_tonic_pc: int,
    max_semitones: int = 3,
    max_formant_drift_hz: float = 140.0,
) -> dict:
    """Iterate donor pitch shifts in [-max_semitones, +max_semitones].

    For each integer semitone shift, simulate the donor's tonic being
    transposed by that amount and recompute grammar violations under the
    usual HARD/SOFT ruleset (no tala information -- caller passes tala
    separately). Returns the shift with the FEWEST hard violations,
    breaking ties by (a) fewer soft violations, (b) smaller |shift|.

    `max_formant_drift_hz` is accepted for API symmetry with downstream
    renderer signatures but is not used to prune here -- physical formant
    drift is enforced in the DSP path, not the symbolic grammar.
    """
    all_tried: list[dict] = []
    best_entry: dict | None = None
    best_violations_list: list[GrammarViolation] = []
    # Search ordered so ties prefer smaller |shift|
    shifts = sorted(range(-int(max_semitones), int(max_semitones) + 1),
                    key=lambda s: (abs(s), s))
    for shift in shifts:
        shifted_donor_tonic = (int(donor_tonic_pc) + int(shift)) % 12
        v_at_shift = check_mashup_grammar(
            host_raga=host_raga, host_tala=TALA_TEENTAL,
            donor_raga=donor_raga, donor_tala=TALA_TEENTAL,
            donor_enters_at_beat=None,
            host_tonic_pc=int(host_tonic_pc) % 12,
            donor_tonic_pc=shifted_donor_tonic,
            allow_adhara_sa_search=False,
            _skip_transposition_search=True,
        )
        # Strip any TALA-001 noise since the caller did not supply a tala
        # pair -- we are scanning TONIC here, not tala.
        v_filtered = [v for v in v_at_shift if v.rule_id != "TALA-001"]
        hard = sum(1 for v in v_filtered if v.severity == "HARD")
        soft = sum(1 for v in v_filtered if v.severity == "SOFT")
        all_tried.append({"shift": int(shift), "hard": int(hard),
                          "soft": int(soft)})
        if (best_entry is None
                or hard < best_entry["hard"]
                or (hard == best_entry["hard"] and soft < best_entry["soft"])
                or (hard == best_entry["hard"] and soft == best_entry["soft"]
                    and abs(shift) < abs(best_entry["shift"]))):
            best_entry = {"shift": int(shift), "hard": int(hard),
                          "soft": int(soft)}
            best_violations_list = v_filtered

    assert best_entry is not None  # always at least one shift in range
    abs_shift = abs(int(best_entry["shift"]))
    return {
        "best_shift_semitones": int(best_entry["shift"]),
        "best_violations": best_violations_list,
        "best_hard_count": int(best_entry["hard"]),
        "best_soft_count": int(best_entry["soft"]),
        "formant_safe_rap": abs_shift <= 2,
        "formant_safe_pitched": abs_shift <= 3,
        "all_shifts_tried": all_tried,
        "max_formant_drift_hz_policy": float(max_formant_drift_hz),
    }


# ----------------------------------------------------------------------------
# Vocal-type classifier (rap/speech vs pitched hook vs mixed).
#
# Downstream contract: callers routing a donor through Tool #21 should, for
# `rap_speech`, SKIP scale-lock entirely and cap pitch shift at +-1 st;
# for `pitched_hook`, enable full scale-lock; for `mixed`, soft-enable
# scale-lock with a reduced strength. The grammar engine itself does
# nothing differently -- this is a pure feature extractor.
# ----------------------------------------------------------------------------


def classify_vocal_profile(audio_path: str, sr_hint: int = 48000) -> dict:
    """Classify a vocal stem into 'pitched_hook' | 'choir' | 'mixed' | 'rap_speech' with acoustic metrics.

    Combines pyin monophonic voiced probability with polyphony-resilient HPSS
    harmonicity, autocorrelation periodicity, YIN pitch smoothness (captures
    unison/ensemble choirs like Jamal Kudu), and active syllable onset density.
    """
    import librosa
    import numpy as np

    sr_target = 22050
    _ = sr_hint
    duration = float(librosa.get_duration(path=audio_path))
    if duration <= 0.0:
        return {"vocal_type": "mixed", "pyin_voiced_frac": 0.0, "harmonic_ratio": 0.5, "smooth_f0": 0.5, "syllable_rate_hz": 0.0}

    chunks: list[np.ndarray] = []
    if duration <= 36.0:
        y, sr = librosa.load(audio_path, sr=sr_target, mono=True)
        if y.size > 0:
            chunks.append(y)
    else:
        sr = sr_target
        for frac_pos in (0.20, 0.50, 0.78):
            off = max(0.0, min(duration - 14.0, duration * frac_pos - 7.0))
            yc, _ = librosa.load(audio_path, sr=sr_target, mono=True, offset=off, duration=14.0)
            if yc.size > 0 and float(np.sqrt(np.mean(yc * yc))) > 1e-3:
                chunks.append(yc)
    if not chunks:
        return {"vocal_type": "mixed", "pyin_voiced_frac": 0.0, "harmonic_ratio": 0.5, "smooth_f0": 0.5, "syllable_rate_hz": 0.0}

    y_all = np.concatenate(chunks)
    frames = librosa.util.frame(y_all, frame_length=2048, hop_length=512)
    rms_f = np.sqrt(np.mean(frames * frames, axis=0) + 1e-12)
    p55 = float(np.percentile(rms_f, 55)) if rms_f.size > 0 else 1e-3
    p95 = float(np.percentile(rms_f, 95)) if rms_f.size > 0 else 1e-3
    act_thresh = max(1e-3, min(p55, 0.65 * p95))
    act = rms_f >= act_thresh
    if not np.any(act):
        act = np.ones(rms_f.size, dtype=bool)

    _, _, voiced_prob = librosa.pyin(
        y_all, sr=sr,
        fmin=float(librosa.note_to_hz("C2")),
        fmax=float(librosa.note_to_hz("C6")),
        hop_length=512,
        center=False,
    )
    vp = np.asarray(voiced_prob, dtype=np.float64)
    m_vp = min(vp.size, act.size)
    pyin_frac = float(np.mean(vp[:m_vp][act[:m_vp]] >= 0.60)) if m_vp > 0 else 0.0

    harm, perc = librosa.effects.hpss(y_all.astype(np.float32), margin=2.0)
    h_fr = librosa.util.frame(harm, frame_length=2048, hop_length=512)
    p_fr = librosa.util.frame(perc, frame_length=2048, hop_length=512)
    h_rms = np.sqrt(np.mean(h_fr * h_fr, axis=0) + 1e-12)
    p_rms = np.sqrt(np.mean(p_fr * p_fr, axis=0) + 1e-12)
    m_hp = min(h_rms.size, act.size)
    h_ratio = float(np.median(h_rms[:m_hp][act[:m_hp]] / (h_rms[:m_hp][act[:m_hp]] + p_rms[:m_hp][act[:m_hp]] + 1e-9)))

    frames_act = frames[:, act]
    ac_pks: list[float] = []
    min_lag, max_lag = int(sr / 700), int(sr / 75)
    for k in range(0, frames_act.shape[1], 4):
        fk = frames_act[:, k] - float(np.mean(frames_act[:, k]))
        ek = float(np.dot(fk, fk))
        if ek < 1e-6:
            continue
        rk = np.correlate(fk, fk, mode="full")[len(fk) - 1 :]
        ac_pks.append(float(np.max(rk[min_lag:max_lag]) / ek))
    ac_med = float(np.median(ac_pks)) if ac_pks else 0.0

    f0_y = librosa.yin(y_all, fmin=75.0, fmax=750.0, sr=sr, frame_length=2048, hop_length=512, center=False)
    df0 = np.abs(np.diff(12.0 * np.log2(np.maximum(f0_y, 20.0))))
    m_df = min(df0.size, act.size - 1)
    smooth_f0 = float(np.mean(df0[:m_df][act[:m_df]] < 0.35)) if m_df > 0 else 0.0

    o_env = librosa.onset.onset_strength(y=y_all.astype(np.float32), sr=sr, hop_length=512)
    o_fr = librosa.onset.onset_detect(onset_envelope=o_env, sr=sr, hop_length=512, units="frames")
    act_on = [f for f in o_fr if f < act.size and act[f]]
    act_sec = max(0.5, float(np.sum(act)) * (512.0 / float(sr)))
    syll_hz = float(len(act_on)) / act_sec

    if pyin_frac > 0.65:
        v_type = "pitched_hook"
    elif smooth_f0 >= 0.83 and h_ratio >= 0.55 and ac_med >= 0.62 and syll_hz <= 4.6:
        v_type = "choir"
    elif pyin_frac < 0.35 and (h_ratio < 0.45 or ac_med < 0.45 or (syll_hz >= 4.8 and smooth_f0 < 0.83)):
        v_type = "rap_speech"
    elif h_ratio >= 0.48 and ac_med >= 0.58 and smooth_f0 >= 0.70 and syll_hz <= 6.2:
        v_type = "mixed"
    elif pyin_frac < 0.35:
        v_type = "rap_speech"
    else:
        v_type = "mixed"

    return {
        "vocal_type": v_type,
        "pyin_voiced_frac": round(pyin_frac, 4),
        "harmonic_ratio": round(h_ratio, 4),
        "ac_pitch_med": round(ac_med, 4),
        "smooth_f0": round(smooth_f0, 4),
        "syllable_rate_hz": round(syll_hz, 3),
    }


def classify_vocal_type(audio_path: str, sr_hint: int = 48000) -> str:
    """Return 'rap_speech' | 'pitched_hook' | 'choir' | 'mixed'."""
    return str(classify_vocal_profile(audio_path, sr_hint=sr_hint)["vocal_type"])


# ----------------------------------------------------------------------------
# CLI.
# ----------------------------------------------------------------------------


def _analyze_track(path: str) -> dict:
    """Extract raga + tala features from a WAV file."""
    import librosa

    profile = extract_pitch_class_profile(path)
    raga_match = match_raga(profile["pc_weights"], profile["tonic_pc"],
                            RAGA_CORPUS)
    # beat times for tala matching
    y, sr = librosa.load(path, sr=22050, mono=True)
    if y.size == 0:
        beat_times = []
    else:
        _, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
        beat_times = [float(t) for t in beats]
    tala_match = match_tala(beat_times, TALA_CORPUS)
    return {
        "raga": raga_match["best_raga"],
        "raga_confidence": float(raga_match["confidence"]),
        "tala": tala_match["best_tala"],
        "tala_confidence": float(tala_match["confidence"]),
        "tonic_pc": int(profile["tonic_pc"]),
        "detected_bpm": float(tala_match["detected_bpm"]),
    }


def _render_cli_json(host_path: str, donor_path: str,
                     donor_enters_at_beat: int | None) -> dict:
    host = _analyze_track(host_path)
    donor = _analyze_track(donor_path)
    violations = check_mashup_grammar(
        host_raga=host["raga"], host_tala=host["tala"],
        donor_raga=donor["raga"], donor_tala=donor["tala"],
        donor_enters_at_beat=donor_enters_at_beat,
        host_tonic_pc=host["tonic_pc"],
        donor_tonic_pc=donor["tonic_pc"],
    )
    hard = [v for v in violations if v.severity == "HARD"]
    return {
        "host": {
            "raga": host["raga"].name,
            "raga_confidence": host["raga_confidence"],
            "tala": host["tala"].name,
            "tala_confidence": host["tala_confidence"],
            "tonic_pc": host["tonic_pc"],
            "detected_bpm": host["detected_bpm"],
        },
        "donor": {
            "raga": donor["raga"].name,
            "raga_confidence": donor["raga_confidence"],
            "tala": donor["tala"].name,
            "tala_confidence": donor["tala_confidence"],
            "tonic_pc": donor["tonic_pc"],
            "detected_bpm": donor["detected_bpm"],
        },
        "violations": [v.to_json() for v in violations],
        "compatible": len(hard) == 0,
        "grade": "REFUSE" if len(hard) > 0 else "PASS",
    }


def main(argv: list | None = None) -> int:
    p = argparse.ArgumentParser(
        description=("CueDeck symbolic raga/tala grammar compatibility "
                     "engine."),
    )
    p.add_argument("--host", required=True, help="Host WAV path")
    p.add_argument("--donor", required=True, help="Donor WAV path")
    p.add_argument("--donor-enters-at-beat", type=int, default=None,
                   help="1-indexed beat in host cycle where donor enters")
    p.add_argument("--json", action="store_true",
                   help="Emit JSON output (default: pretty-print)")
    args = p.parse_args(argv)

    result = _render_cli_json(args.host, args.donor,
                              args.donor_enters_at_beat)

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(f"Host:  {result['host']}")
        print(f"Donor: {result['donor']}")
        print(f"Compatible: {result['compatible']}  "
              f"Grade: {result['grade']}")
        if not result["violations"]:
            print("No violations.")
        else:
            print(f"Violations ({len(result['violations'])}):")
            for v in result["violations"]:
                print(f"  [{v['severity']}] {v['rule_id']}: "
                      f"{v['description']}")
    return 0 if result["compatible"] else 1


if __name__ == "__main__":
    sys.exit(main())
