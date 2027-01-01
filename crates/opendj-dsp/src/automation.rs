// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f32::consts::FRAC_PI_2;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum staged + armed transactions permitted simultaneously (`critic_audit.md` #12).
pub const MAX_STAGED_TRANSACTIONS: usize = 8;
pub const MAX_COMPILED_PRE_ACTIONS: usize = 16;
pub const MAX_COMPILED_SEGMENTS: usize = 128;
pub const MAX_COMPILED_DISCRETE_OPS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeckIndex {
    #[serde(alias = "A", alias = "a")]
    DeckA = 0,
    #[serde(alias = "B", alias = "b")]
    DeckB = 1,
    #[serde(alias = "C", alias = "c")]
    DeckC = 2,
    #[serde(alias = "D", alias = "d")]
    DeckD = 3,
}

impl DeckIndex {
    pub const ALL: [DeckIndex; 4] = [
        DeckIndex::DeckA,
        DeckIndex::DeckB,
        DeckIndex::DeckC,
        DeckIndex::DeckD,
    ];

    #[inline]
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "a" | "deck_a" | "decka" | "0" => Some(Self::DeckA),
            "b" | "deck_b" | "deckb" | "1" => Some(Self::DeckB),
            "c" | "deck_c" | "deckc" | "2" => Some(Self::DeckC),
            "d" | "deck_d" | "deckd" | "3" => Some(Self::DeckD),
            _ => None,
        }
    }
}

/// Every automatable parameter lane. Per-deck lanes occupy ordinals 0..=18 (19 lanes/deck) laid
/// out across a 2-word `[AtomicU64; 2]`: DeckA = word0 bits 0..=18, DeckB = word0 bits 32..=50,
/// DeckC = word1 bits 0..=18, DeckD = word1 bits 32..=50. Mixer-global lanes occupy word1 high
/// bits: Crossfader @ bit 56, MasterGlueThresholdDb @ bit 57, MasterCeilingDbTp @ bit 58.
/// Headroom: bits 19..=27 per deck (9 bits) remain free for future E-series lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamLane {
    Fader = 0,
    TrimDb = 1,
    EqLowDb = 2,
    EqMidDb = 3,
    EqHighDb = 4,
    FilterNorm = 5,
    PitchRatio = 6,
    StemDrumsGain = 7,
    StemBassGain = 8,
    StemVocalsGain = 9,
    StemOtherGain = 10,
    FxDubEchoSend = 11,
    UnmaskDepthDb = 12,
    RoomSendDb = 13,
    TiltDbPerOct = 14,
    // E10 one-shot vocal-style chain per-deck lanes (ordinals 15..=18):
    KickSidechainDb = 15,
    FormantCompSt = 16,
    DubThrowBeats = 17,
    ReverseSwellBeats = 18,
    // Mixer-global lanes: enum ordinals here are NOT used for bit_slot
    // (hard-coded in the match arm below); they sit above the per-deck range
    // to leave headroom 19..=27 per deck for future expansion.
    Crossfader = 19,
    MasterGlueThresholdDb = 20,
    MasterCeilingDbTp = 21,
}

impl ParamLane {
    /// Clamps any AI-proposed value to hardware-safe physical bounds (`critic_audit.md` #12).
    #[inline]
    pub fn clamp_safe(self, value: f32) -> f32 {
        match self {
            Self::Fader
            | Self::StemDrumsGain
            | Self::StemBassGain
            | Self::StemVocalsGain
            | Self::StemOtherGain
            | Self::FxDubEchoSend => {
                if value.is_nan() {
                    0.0
                } else {
                    value.clamp(0.0, 1.0)
                }
            }
            Self::EqLowDb | Self::EqMidDb | Self::EqHighDb => {
                if value.is_nan() {
                    0.0
                } else if !value.is_finite() && value.is_sign_negative() {
                    f32::NEG_INFINITY
                } else {
                    value.min(6.0)
                }
            }
            Self::TrimDb => {
                if value.is_nan() {
                    0.0
                } else {
                    value.clamp(-12.0, 6.0)
                }
            }
            Self::PitchRatio => {
                if value.is_nan() {
                    1.0
                } else {
                    value.clamp(0.5, 2.0)
                }
            }
            Self::FilterNorm | Self::Crossfader => {
                if value.is_nan() {
                    0.0
                } else {
                    value.clamp(-1.0, 1.0)
                }
            }
            Self::UnmaskDepthDb => {
                if value.is_nan() {
                    0.0
                } else {
                    value.clamp(0.0, 6.0)
                }
            }
            Self::RoomSendDb => {
                if value.is_nan() {
                    -120.0
                } else if !value.is_finite() && value.is_sign_negative() {
                    -120.0
                } else {
                    value.clamp(-120.0, 0.0)
                }
            }
            Self::TiltDbPerOct => {
                if value.is_nan() {
                    0.0
                } else {
                    value.clamp(-3.0, 3.0)
                }
            }
            Self::MasterGlueThresholdDb => {
                if value.is_nan() {
                    0.0
                } else {
                    value.clamp(-30.0, 0.0)
                }
            }
            Self::MasterCeilingDbTp => {
                if value.is_nan() {
                    -1.0
                } else {
                    value.clamp(-6.0, 0.0)
                }
            }
            Self::KickSidechainDb => {
                if value.is_nan() {
                    0.0
                } else {
                    value.clamp(-12.0, 0.0)
                }
            }
            Self::FormantCompSt => {
                if value.is_nan() {
                    0.0
                } else {
                    value.clamp(-6.0, 6.0)
                }
            }
            Self::DubThrowBeats => {
                if value.is_nan() {
                    0.0
                } else {
                    value.clamp(0.0, 8.0)
                }
            }
            Self::ReverseSwellBeats => {
                if value.is_nan() {
                    0.0
                } else {
                    value.clamp(0.0, 4.0)
                }
            }
        }
    }

    /// Returns `(word_idx, bit_offset)` for this lane on `deck`. Per-deck lanes split across
    /// a 2-word `[AtomicU64; 2]`: word0 holds Deck A (low 32 bits) + Deck B (high 32 bits);
    /// word1 holds Deck C (low 32 bits) + Deck D (high 32 bits) + mixer-global flags at bits
    /// 56/57/58. Mixer-global lanes ignore `deck`.
    #[inline]
    pub const fn bit_slot(self, deck: Option<DeckIndex>) -> (usize, u32) {
        match self {
            Self::Crossfader => (1, 56),
            Self::MasterGlueThresholdDb => (1, 57),
            Self::MasterCeilingDbTp => (1, 58),
            _ => {
                let d = match deck {
                    Some(dk) => dk as usize,
                    None => 0,
                };
                let word = d >> 1;
                let bit = ((d & 1) * 32) as u32 + (self as u32);
                (word, bit)
            }
        }
    }

    /// Returns `(word_idx, single-bit mask)` within the 2-word override bitmask.
    #[inline]
    pub const fn bit_mask(self, deck: Option<DeckIndex>) -> (usize, u64) {
        let (word, bit) = self.bit_slot(deck);
        (word, 1u64 << bit)
    }
}

/// Parses canonical target path strings like `"deck_a.fader"`, `"deck_b.stem.bass.gain"`,
/// `"deck_a.eq.low_db"`, `"deck_a.pitch_ratio"`, or `"mixer.crossfader"`.
pub fn parse_target_path(target: &str) -> Result<(Option<DeckIndex>, TargetKind), ValidationError> {
    let trimmed = target.trim();
    if trimmed.eq_ignore_ascii_case("mixer.crossfader") || trimmed.eq_ignore_ascii_case("crossfader")
    {
        return Ok((None, TargetKind::Param(ParamLane::Crossfader)));
    }
    if trimmed.eq_ignore_ascii_case("mixer.master_glue_threshold_db") {
        return Ok((None, TargetKind::Param(ParamLane::MasterGlueThresholdDb)));
    }
    if trimmed.eq_ignore_ascii_case("mixer.master_ceiling_dbtp") {
        return Ok((None, TargetKind::Param(ParamLane::MasterCeilingDbTp)));
    }
    let (deck_part, rest) = trimmed.split_once('.').ok_or_else(|| {
        ValidationError::InvalidTarget {
            target: trimmed.to_string(),
            hint: "Use 'deck_a.<param>' (e.g. 'deck_a.fader', 'deck_b.eq.low_db', 'deck_b.transport') or 'mixer.crossfader'.".to_string(),
        }
    })?;
    let deck = DeckIndex::parse_str(deck_part).ok_or_else(|| ValidationError::InvalidTarget {
        target: trimmed.to_string(),
        hint: "Deck prefix must be deck_a, deck_b, deck_c, or deck_d.".to_string(),
    })?;

    let kind = match rest {
        "transport" => TargetKind::Transport,
        "fader" => TargetKind::Param(ParamLane::Fader),
        "trim_db" | "trim" => TargetKind::Param(ParamLane::TrimDb),
        "eq.low_db" | "eq_low_db" | "lr24.low_db" | "lr24_low_db" => {
            TargetKind::Param(ParamLane::EqLowDb)
        }
        "eq.mid_db" | "eq_mid_db" | "lr24.mid_db" | "lr24_mid_db" => {
            TargetKind::Param(ParamLane::EqMidDb)
        }
        "eq.high_db" | "eq_high_db" | "lr24.high_db" | "lr24_high_db" => {
            TargetKind::Param(ParamLane::EqHighDb)
        }
        "filter" | "filter_norm" | "eq.filter_norm" => TargetKind::Param(ParamLane::FilterNorm),
        "pitch_ratio" | "tempo_ratio" => TargetKind::Param(ParamLane::PitchRatio),
        "stem.drums.gain" | "stem_drums" => TargetKind::Param(ParamLane::StemDrumsGain),
        "stem.bass.gain" | "stem_bass" => TargetKind::Param(ParamLane::StemBassGain),
        "stem.vocals.gain" | "stem_vocals" => TargetKind::Param(ParamLane::StemVocalsGain),
        "stem.other.gain" | "stem_other" => TargetKind::Param(ParamLane::StemOtherGain),
        "fx.dub_echo.send" | "dub_echo_send" => TargetKind::Param(ParamLane::FxDubEchoSend),
        "unmask_depth_db" => TargetKind::Param(ParamLane::UnmaskDepthDb),
        "room_send_db" => TargetKind::Param(ParamLane::RoomSendDb),
        "tilt_db_per_oct" => TargetKind::Param(ParamLane::TiltDbPerOct),
        "kick_sidechain_db" => TargetKind::Param(ParamLane::KickSidechainDb),
        "formant_comp_st" => TargetKind::Param(ParamLane::FormantCompSt),
        "dub_throw_beats" => TargetKind::Param(ParamLane::DubThrowBeats),
        "reverse_swell_beats" => TargetKind::Param(ParamLane::ReverseSwellBeats),
        _ => {
            return Err(ValidationError::InvalidTarget {
                target: trimmed.to_string(),
                hint: "Supported lanes: transport, fader, trim_db, eq.{low,mid,high}_db (alias lr24.{low,mid,high}_db), filter_norm, pitch_ratio, stem.{drums,bass,vocals,other}.gain, fx.dub_echo.send, unmask_depth_db, room_send_db, tilt_db_per_oct, kick_sidechain_db, formant_comp_st, dub_throw_beats, reverse_swell_beats, mixer.crossfader, mixer.master_glue_threshold_db, mixer.master_ceiling_dbtp.".to_string(),
            })
        }
    };

    Ok((Some(deck), kind))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetKind {
    Transport,
    Param(ParamLane),
}

/// Atomic bitmask shared between UI/MIDI controllers and the Hard-RT audio thread (`Thread 1`).
/// Setting any lane bit immediately yields that lane from AI automation to `MANUAL` (`< 2.67 ms`).
pub struct HumanOverrideBitmask {
    bits: [AtomicU64; 2],
}

impl Default for HumanOverrideBitmask {
    fn default() -> Self {
        Self::new()
    }
}

impl HumanOverrideBitmask {
    pub const fn new() -> Self {
        Self {
            bits: [AtomicU64::new(0), AtomicU64::new(0)],
        }
    }

    #[inline]
    pub fn touch_lane(&self, deck: Option<DeckIndex>, lane: ParamLane) {
        let (word, mask) = lane.bit_mask(deck);
        self.bits[word].fetch_or(mask, Ordering::AcqRel);
    }

    #[inline]
    pub fn trigger_panic_all(&self) {
        self.bits[0].store(u64::MAX, Ordering::Release);
        self.bits[1].store(u64::MAX, Ordering::Release);
    }

    #[inline]
    pub fn clear_lane(&self, deck: Option<DeckIndex>, lane: ParamLane) {
        let (word, mask) = lane.bit_mask(deck);
        self.bits[word].fetch_and(!mask, Ordering::AcqRel);
    }

    #[inline]
    pub fn clear_all(&self) {
        self.bits[0].store(0, Ordering::Release);
        self.bits[1].store(0, Ordering::Release);
    }

    /// Returns word 0 of the two-word override bitmask for legacy telemetry compatibility.
    /// Use [`HumanOverrideBitmask::load_both`] to inspect both words atomically.
    #[inline]
    pub fn load(&self) -> u64 {
        self.bits[0].load(Ordering::Acquire)
    }

    /// Returns the full `[word0, word1]` override bitmask with two sequential Acquire loads.
    #[inline]
    pub fn load_both(&self) -> [u64; 2] {
        [
            self.bits[0].load(Ordering::Acquire),
            self.bits[1].load(Ordering::Acquire),
        ]
    }

    /// Packs the two-word override state into a single `u64` for the legacy
    /// `TelemetryFrame::human_override_mask` field: word 0 bits are preserved
    /// verbatim in bits `0..=62`, and bit `63` is set when any bit in word 1 is
    /// active. This preserves the "any override active" semantic across the
    /// 2-word widening without widening the telemetry field itself.
    ///
    /// Bit 63 of word 0 is unused by every current `ParamLane` assignment (the
    /// highest live bit is Deck B TiltDbPerOct @ bit 46), so this packing is
    /// lossless for all legal masks today.
    #[inline]
    pub fn load_summary_u64(&self) -> u64 {
        let w0 = self.bits[0].load(Ordering::Acquire);
        let w1 = self.bits[1].load(Ordering::Acquire);
        w0 | (((w1 != 0) as u64) << 63)
    }

    #[inline]
    pub fn is_overridden(&self, deck: Option<DeckIndex>, lane: ParamLane) -> bool {
        let (word, mask) = lane.bit_mask(deck);
        (self.bits[word].load(Ordering::Acquire) & mask) != 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CurveKind {
    Linear,
    SCurve,
    EqualPowerIn,
    EqualPowerCut,
    Exponential,
}

impl Default for CurveKind {
    fn default() -> Self {
        Self::Linear
    }
}

/// Evaluates normalized envelope progress `u in [0.0, 1.0]` along the requested curve shape.
#[inline]
pub fn evaluate_envelope_curve(curve: CurveKind, u_raw: f32, tension: f32) -> f32 {
    let u = u_raw.clamp(0.0, 1.0);
    match curve {
        CurveKind::Linear => u,
        CurveKind::SCurve => {
            // Tunable logistic S-curve normalized strictly to exact [0.0, 1.0] endpoints
            let k = 4.0 + tension.clamp(0.0, 1.0) * 10.0;
            let f = |x: f32| -> f32 { 1.0 / (1.0 + (-k * (x - 0.5)).exp()) };
            let f0 = f(0.0);
            let f1 = f(1.0);
            ((f(u) - f0) / (f1 - f0).max(1e-6)).clamp(0.0, 1.0)
        }
        CurveKind::EqualPowerIn => (u * FRAC_PI_2).sin(),
        CurveKind::EqualPowerCut => 1.0 - (u * FRAC_PI_2).cos(),
        CurveKind::Exponential => {
            let k = 4.0_f32;
            (((u * k).exp() - 1.0) / (k.exp() - 1.0)).clamp(0.0, 1.0)
        }
    }
}

/// Evaluates an envelope value between `from` and `to` at normalized time `u in [0.0, 1.0]`.
/// Note: for `EqualPowerCut` (`from -> to`), `cos(u * pi/2)` weights `from` directly so summed
/// uncorrelated power with a complementary `EqualPowerIn` lane stays flat at `0.0 dB` (`sin^2 + cos^2 == 1`).
#[inline]
pub fn interpolate_envelope_value(
    curve: CurveKind,
    from: f32,
    to: f32,
    u_raw: f32,
    tension: f32,
) -> f32 {
    let u = u_raw.clamp(0.0, 1.0);
    let from_safe = if from.is_finite() { from } else { -96.0 };
    let to_safe = if to.is_finite() { to } else { -96.0 };

    match curve {
        CurveKind::EqualPowerIn => {
            let s = (u * FRAC_PI_2).sin();
            from_safe + (to_safe - from_safe) * s
        }
        CurveKind::EqualPowerCut => {
            let c = (u * FRAC_PI_2).cos();
            to_safe + (from_safe - to_safe) * c
        }
        other => {
            let shaped = evaluate_envelope_curve(other, u, tension);
            from_safe + (to_safe - from_safe) * shaped
        }
    }
}

/// Computes the exact 0-sample-jitter intra-buffer sample index `k in [0, buffer_frames - 1]`
/// where target beat `b_trig` falls within callback window `[b_0, b_0 + buffer_frames * delta_b)`.
#[inline]
pub fn compute_intra_buffer_offset(
    b_trig: f64,
    b_0: f64,
    delta_b_per_sample: f64,
    buffer_frames: usize,
) -> Option<usize> {
    if delta_b_per_sample <= 0.0 || buffer_frames == 0 {
        return None;
    }
    let b_end = b_0 + (buffer_frames as f64) * delta_b_per_sample;
    // Allow tiny negative epsilon (-1e-12) only at exact boundary b_trig == b_0
    if b_trig + 1e-12 < b_0 || b_trig >= b_end {
        return None;
    }
    let raw = ((b_trig - b_0).max(0.0) / delta_b_per_sample).floor() as usize;
    if raw < buffer_frames {
        Some(raw)
    } else {
        None
    }
}

// ============================================================================
// JSON DSL Schema (Strict `deny_unknown_fields` — rejects `force_on_air`!)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransactionMode {
    PreviewThenArm,
}

impl Default for TransactionMode {
    fn default() -> Self {
        Self::PreviewThenArm
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConflictPolicy {
    YieldToHuman,
}

impl Default for ConflictPolicy {
    fn default() -> Self {
        Self::YieldToHuman
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantizeGridSpec {
    Beat,
    Bar,
    Phrase4Bar,
    Phrase16Bar,
}

impl Default for QuantizeGridSpec {
    fn default() -> Self {
        Self::Bar
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MusicalAnchor {
    pub reference_deck: DeckIndex,
    /// 1-based musical bar index (`bar >= 1`).
    pub bar: u32,
    /// 1-based beat inside 4/4 bar (`1..=4`).
    #[serde(default = "default_beat_one")]
    pub beat: u32,
    #[serde(default)]
    pub offset_beats: f64,
    #[serde(default)]
    pub quantize_grid: QuantizeGridSpec,
}

const fn default_beat_one() -> u32 {
    1
}

impl MusicalAnchor {
    /// Converts 1-based 4/4 `(bar, beat, offset_beats)` into continuous 0-based `beat_index`.
    /// Example: `bar = 65, beat = 1, offset = 0.0` -> `(65 - 1) * 4 + (1 - 1) = 256.0`.
    pub fn to_beat_index(&self) -> Result<f64, ValidationError> {
        if self.bar == 0 || self.beat == 0 || self.beat > 4 || !self.offset_beats.is_finite() {
            return Err(ValidationError::InvalidAnchor {
                reason: format!(
                    "bar ({}) must be >= 1 and beat ({}) in 1..=4",
                    self.bar, self.beat
                ),
                hint: "Provide 1-indexed 4/4 musical coordinates, e.g. bar: 65, beat: 1.".to_string(),
            });
        }
        Ok(((self.bar - 1) as f64) * 4.0 + ((self.beat - 1) as f64) + self.offset_beats)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum PreActionSpec {
    SyncDeck {
        deck: DeckIndex,
        #[serde(default)]
        target: Option<String>,
        #[serde(default)]
        phase_align: Option<String>,
    },
    SeekCue {
        deck: DeckIndex,
        #[serde(default)]
        cue_label: Option<String>,
        #[serde(default)]
        cue_index: Option<u8>,
    },
    SetParam {
        target: String,
        value: f32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiscreteTransportOp {
    Play,
    Pause,
    Cue,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnvelopeSpec {
    pub target: String,
    #[serde(default)]
    pub start_beat_offset: f64,
    #[serde(default)]
    pub duration_beats: Option<f64>,
    #[serde(default)]
    pub from: Option<f32>,
    #[serde(default)]
    pub to: Option<f32>,
    #[serde(default)]
    pub curve: CurveKind,
    #[serde(default = "default_tension")]
    pub tension: f32,
    #[serde(default)]
    pub op: Option<DiscreteTransportOp>,
}

const fn default_tension() -> f32 {
    0.5
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduledTransaction {
    pub tx_id: String,
    #[serde(default)]
    pub mode: TransactionMode,
    #[serde(default)]
    pub conflict_policy: ConflictPolicy,
    #[serde(default)]
    pub summary: Option<String>,
    pub anchor: MusicalAnchor,
    #[serde(default)]
    pub pre_actions: Vec<PreActionSpec>,
    pub envelopes: Vec<EnvelopeSpec>,
}

// ============================================================================
// Fixed-Size Zero-Alloc Compiled RT `AutomationBlock`
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TxStatus {
    Staged,
    Armed,
    Executing,
    Completed,
    Aborted,
    YieldedToHuman,
}

#[derive(Clone, Copy, Debug)]
pub enum CompiledPreAction {
    None,
    SyncDeck { deck: DeckIndex },
    SeekCue { deck: DeckIndex, hotcue_index: Option<u8> },
    SetParam { deck: Option<DeckIndex>, lane: ParamLane, value: f32 },
}

#[derive(Clone, Copy, Debug)]
pub struct CompiledDiscreteOp {
    pub active: bool,
    pub fired: bool,
    pub deck: DeckIndex,
    pub trigger_beat: f64,
    pub op: DiscreteTransportOp,
}

impl Default for CompiledDiscreteOp {
    fn default() -> Self {
        Self {
            active: false,
            fired: false,
            deck: DeckIndex::DeckA,
            trigger_beat: 0.0,
            op: DiscreteTransportOp::Play,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CompiledSegment {
    pub active: bool,
    pub yielded_to_human: bool,
    pub completed: bool,
    pub deck: Option<DeckIndex>,
    pub lane: ParamLane,
    pub start_beat: f64,
    pub end_beat: f64,
    pub from: f32,
    pub to: f32,
    pub curve: CurveKind,
    pub tension: f32,
}

impl Default for CompiledSegment {
    fn default() -> Self {
        Self {
            active: false,
            yielded_to_human: false,
            completed: false,
            deck: Some(DeckIndex::DeckA),
            lane: ParamLane::Fader,
            start_beat: 0.0,
            end_beat: 0.0,
            from: 0.0,
            to: 0.0,
            curve: CurveKind::Linear,
            tension: 0.5,
        }
    }
}

/// Fixed-size `Copy` automation block sent across wait-free `rtrb` to Thread 1.
#[derive(Clone, Copy, Debug)]
pub struct AutomationBlock {
    pub tx_num_id: u64,
    pub tx_id_bytes: [u8; 32],
    pub tx_id_len: u8,
    pub reference_deck: DeckIndex,
    pub anchor_beat: f64,
    pub pre_actions_applied: bool,
    pub pre_action_count: usize,
    pub pre_actions: [CompiledPreAction; MAX_COMPILED_PRE_ACTIONS],
    pub discrete_count: usize,
    pub discrete_ops: [CompiledDiscreteOp; MAX_COMPILED_DISCRETE_OPS],
    pub segment_count: usize,
    pub segments: [CompiledSegment; MAX_COMPILED_SEGMENTS],
}

impl AutomationBlock {
    pub fn tx_id_str(&self) -> &str {
        let len = (self.tx_id_len as usize).min(self.tx_id_bytes.len());
        std::str::from_utf8(&self.tx_id_bytes[..len]).unwrap_or("")
    }
}

#[derive(Debug, Error, Clone, PartialEq)]
pub enum ValidationError {
    #[error("transaction queue full (max {MAX_STAGED_TRANSACTIONS} active/staged transactions); hint: {hint}")]
    QueueFull { hint: String },
    #[error("duplicate transaction id '{tx_id}'")]
    DuplicateTxId { tx_id: String },
    #[error("unknown transaction id '{tx_id}'")]
    UnknownTxId { tx_id: String },
    #[error("invalid anchor: {reason}; hint: {hint}")]
    InvalidAnchor { reason: String, hint: String },
    #[error("anchor beat {anchor_beat:.2} is in the past (current beat on {deck:?} is {current_beat:.2}); hint: {hint}")]
    PastAnchor {
        deck: DeckIndex,
        anchor_beat: f64,
        current_beat: f64,
        hint: String,
    },
    #[error("invalid target '{target}'; hint: {hint}")]
    InvalidTarget { target: String, hint: String },
    #[error("invalid envelope '{target}': {reason}")]
    InvalidEnvelope { target: String, reason: String },
    #[error("parameter lane collision on {deck:?}.{lane:?} over beats [{start_beat:.2}, {end_beat:.2}] with tx '{existing_tx_id}'")]
    LaneCollision {
        existing_tx_id: String,
        deck: Option<DeckIndex>,
        lane: ParamLane,
        start_beat: f64,
        end_beat: f64,
    },
    #[error("too many actions/segments in transaction (cap: {cap})")]
    TooManySegments { cap: usize },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StagedTransactionRecord {
    pub tx_num_id: u64,
    pub spec: ScheduledTransaction,
    pub status: TxStatus,
    pub anchor_beat: f64,
    #[serde(skip)]
    pub compiled: Option<AutomationBlock>,
}

/// Validates, stages, collision-checks, and compiles `ScheduledTransaction` specs on Thread 3/4.
/// Enforces `require_explicit_approve = true` by default (`critic_audit.md` #11 & #12).
pub struct TransactionManager {
    pub require_explicit_approve: bool,
    next_num_id: u64,
    records: Vec<StagedTransactionRecord>,
}

impl Default for TransactionManager {
    fn default() -> Self {
        Self::new(true)
    }
}

impl TransactionManager {
    pub fn new(require_explicit_approve: bool) -> Self {
        Self {
            require_explicit_approve,
            next_num_id: 1,
            records: Vec::with_capacity(MAX_STAGED_TRANSACTIONS),
        }
    }

    pub fn records(&self) -> &[StagedTransactionRecord] {
        &self.records
    }

    pub fn active_count(&self) -> usize {
        self.records
            .iter()
            .filter(|r| matches!(r.status, TxStatus::Staged | TxStatus::Armed | TxStatus::Executing))
            .count()
    }

    /// Validates & stages a `ScheduledTransaction`.
    /// Returns `(StagedTransactionRecord, Option<AutomationBlock>)` where `Some(block)` is ONLY
    /// returned immediately when `require_explicit_approve == false`; otherwise status remains
    /// `TxStatus::Staged` until `approve_transaction` is explicitly called!
    pub fn stage(
        &mut self,
        mut tx: ScheduledTransaction,
        current_deck_beats: [f64; 4],
    ) -> Result<(StagedTransactionRecord, Option<AutomationBlock>), ValidationError> {
        // Keep history bounded across long multi-hour AutoMix sessions
        if self.records.len() >= 24 {
            let finished_count = self
                .records
                .iter()
                .filter(|r| matches!(r.status, TxStatus::Completed | TxStatus::Aborted))
                .count();
            let mut drop_budget = finished_count.saturating_sub(8);
            if drop_budget > 0 {
                self.records.retain(|r| {
                    if drop_budget > 0 && matches!(r.status, TxStatus::Completed | TxStatus::Aborted) {
                        drop_budget -= 1;
                        false
                    } else {
                        true
                    }
                });
            }
        }
        if self.active_count() >= MAX_STAGED_TRANSACTIONS {
            return Err(ValidationError::QueueFull {
                hint: "Abort or wait for one of the 8 active Ghost-Fader transactions before staging a new one.".to_string(),
            });
        }
        if tx.tx_id.trim().is_empty() {
            return Err(ValidationError::InvalidAnchor {
                reason: "tx_id cannot be empty".to_string(),
                hint: "Provide a unique non-empty tx_id string.".to_string(),
            });
        }
        if self
            .records
            .iter()
            .any(|r| r.spec.tx_id == tx.tx_id && !matches!(r.status, TxStatus::Completed | TxStatus::Aborted))
        {
            return Err(ValidationError::DuplicateTxId {
                tx_id: tx.tx_id.clone(),
            });
        }

        let anchor_beat = tx.anchor.to_beat_index()?;
        let current_beat = current_deck_beats[tx.anchor.reference_deck.as_usize()];
        if anchor_beat + 1e-6 < current_beat {
            let next_bar = ((current_beat / 4.0).ceil() as u32) + 2;
            return Err(ValidationError::PastAnchor {
                deck: tx.anchor.reference_deck,
                anchor_beat,
                current_beat,
                hint: format!(
                    "Schedule anchor in the future, e.g. bar >= {} on {:?}.",
                    next_bar, tx.anchor.reference_deck
                ),
            });
        }

        if tx.pre_actions.len() > MAX_COMPILED_PRE_ACTIONS {
            return Err(ValidationError::TooManySegments {
                cap: MAX_COMPILED_PRE_ACTIONS,
            });
        }

        let tx_num_id = self.next_num_id;
        self.next_num_id += 1;

        let mut tx_id_bytes = [0u8; 32];
        let raw_id = tx.tx_id.as_bytes();
        let copy_len = raw_id.len().min(32);
        tx_id_bytes[..copy_len].copy_from_slice(&raw_id[..copy_len]);

        let mut pre_actions = [CompiledPreAction::None; MAX_COMPILED_PRE_ACTIONS];
        let mut pre_count = 0usize;
        for pa in &mut tx.pre_actions {
            match pa {
                PreActionSpec::SyncDeck { deck, .. } => {
                    pre_actions[pre_count] = CompiledPreAction::SyncDeck { deck: *deck };
                }
                PreActionSpec::SeekCue {
                    deck, cue_index, ..
                } => {
                    pre_actions[pre_count] = CompiledPreAction::SeekCue {
                        deck: *deck,
                        hotcue_index: *cue_index,
                    };
                }
                PreActionSpec::SetParam { target, value } => {
                    let (deck, kind) = parse_target_path(target)?;
                    let TargetKind::Param(lane) = kind else {
                        return Err(ValidationError::InvalidTarget {
                            target: target.clone(),
                            hint: "set_param requires a continuous parameter lane, not transport.".to_string(),
                        });
                    };
                    let clamped = lane.clamp_safe(*value);
                    *value = clamped;
                    pre_actions[pre_count] = CompiledPreAction::SetParam {
                        deck,
                        lane,
                        value: clamped,
                    };
                }
            }
            pre_count += 1;
        }

        let mut discrete_ops = [CompiledDiscreteOp::default(); MAX_COMPILED_DISCRETE_OPS];
        let mut discrete_count = 0usize;
        let mut segments = [CompiledSegment::default(); MAX_COMPILED_SEGMENTS];
        let mut segment_count = 0usize;

        for env in &mut tx.envelopes {
            if !env.start_beat_offset.is_finite() || env.start_beat_offset < 0.0 {
                return Err(ValidationError::InvalidEnvelope {
                    target: env.target.clone(),
                    reason: "start_beat_offset must be finite and >= 0.0".to_string(),
                });
            }
            let (deck, kind) = parse_target_path(&env.target)?;
            let start_beat = anchor_beat + env.start_beat_offset;

            match kind {
                TargetKind::Transport => {
                    let op = env.op.ok_or_else(|| ValidationError::InvalidEnvelope {
                        target: env.target.clone(),
                        reason: "transport envelope requires 'op' ('play', 'pause', or 'cue')".to_string(),
                    })?;
                    let dk = deck.ok_or_else(|| ValidationError::InvalidTarget {
                        target: env.target.clone(),
                        hint: "transport requires a deck prefix (e.g. deck_b.transport).".to_string(),
                    })?;
                    if discrete_count >= MAX_COMPILED_DISCRETE_OPS {
                        return Err(ValidationError::TooManySegments {
                            cap: MAX_COMPILED_DISCRETE_OPS,
                        });
                    }
                    discrete_ops[discrete_count] = CompiledDiscreteOp {
                        active: true,
                        fired: false,
                        deck: dk,
                        trigger_beat: start_beat,
                        op,
                    };
                    discrete_count += 1;
                }
                TargetKind::Param(lane) => {
                    let dur = env.duration_beats.unwrap_or(0.0);
                    if !dur.is_finite() || dur < 0.0 {
                        return Err(ValidationError::InvalidEnvelope {
                            target: env.target.clone(),
                            reason: "duration_beats must be finite and >= 0.0".to_string(),
                        });
                    }
                    let raw_from = env.from.ok_or_else(|| ValidationError::InvalidEnvelope {
                        target: env.target.clone(),
                        reason: "parameter envelope requires 'from'".to_string(),
                    })?;
                    let raw_to = env.to.ok_or_else(|| ValidationError::InvalidEnvelope {
                        target: env.target.clone(),
                        reason: "parameter envelope requires 'to'".to_string(),
                    })?;

                    let clamped_from = lane.clamp_safe(raw_from);
                    let clamped_to = lane.clamp_safe(raw_to);
                    env.from = Some(clamped_from);
                    env.to = Some(clamped_to);

                    let end_beat = start_beat + dur;

                    // Check lane collisions against all currently active/staged transactions
                    for existing in &self.records {
                        if !matches!(
                            existing.status,
                            TxStatus::Staged | TxStatus::Armed | TxStatus::Executing
                        ) {
                            continue;
                        }
                        if existing.spec.anchor.reference_deck != tx.anchor.reference_deck {
                            continue;
                        }
                        if let Some(comp) = &existing.compiled {
                            for seg in &comp.segments[..comp.segment_count] {
                                if seg.active
                                    && seg.deck == deck
                                    && seg.lane == lane
                                    && start_beat <= seg.end_beat
                                    && end_beat >= seg.start_beat
                                {
                                    return Err(ValidationError::LaneCollision {
                                        existing_tx_id: existing.spec.tx_id.clone(),
                                        deck,
                                        lane,
                                        start_beat,
                                        end_beat,
                                    });
                                }
                            }
                        }
                    }

                    // Also check intra-transaction overlapping segments on the same lane
                    for prev_seg in &segments[..segment_count] {
                        if prev_seg.active
                            && prev_seg.deck == deck
                            && prev_seg.lane == lane
                            && start_beat < prev_seg.end_beat - 1e-9
                            && end_beat > prev_seg.start_beat + 1e-9
                        {
                            return Err(ValidationError::LaneCollision {
                                existing_tx_id: tx.tx_id.clone(),
                                deck,
                                lane,
                                start_beat,
                                end_beat,
                            });
                        }
                    }

                    if segment_count >= MAX_COMPILED_SEGMENTS {
                        return Err(ValidationError::TooManySegments {
                            cap: MAX_COMPILED_SEGMENTS,
                        });
                    }
                    segments[segment_count] = CompiledSegment {
                        active: true,
                        yielded_to_human: false,
                        completed: false,
                        deck,
                        lane,
                        start_beat,
                        end_beat,
                        from: clamped_from,
                        to: clamped_to,
                        curve: env.curve,
                        tension: env.tension.clamp(0.0, 1.0),
                    };
                    segment_count += 1;
                }
            }
        }

        let block = AutomationBlock {
            tx_num_id,
            tx_id_bytes,
            tx_id_len: copy_len as u8,
            reference_deck: tx.anchor.reference_deck,
            anchor_beat,
            pre_actions_applied: false,
            pre_action_count: pre_count,
            pre_actions,
            discrete_count,
            discrete_ops,
            segment_count,
            segments,
        };

        let status = if self.require_explicit_approve {
            TxStatus::Staged
        } else {
            TxStatus::Armed
        };

        let record = StagedTransactionRecord {
            tx_num_id,
            spec: tx,
            status,
            anchor_beat,
            compiled: Some(block),
        };
        self.records.push(record.clone());

        let immediate_rt_block = if self.require_explicit_approve {
            None
        } else {
            Some(block)
        };
        Ok((record, immediate_rt_block))
    }

    /// Explicitly approves a `STAGED` Ghost-Fader transaction, promoting it to `ARMED`
    /// and returning its compiled zero-alloc `AutomationBlock` for Thread 1.
    pub fn approve(&mut self, tx_id: &str) -> Result<AutomationBlock, ValidationError> {
        let rec = self
            .records
            .iter_mut()
            .find(|r| r.spec.tx_id == tx_id && !matches!(r.status, TxStatus::Aborted | TxStatus::Completed))
            .ok_or_else(|| ValidationError::UnknownTxId {
                tx_id: tx_id.to_string(),
            })?;
        rec.status = TxStatus::Armed;
        Ok(rec.compiled.expect("compiled block present"))
    }

    /// Aborts a `STAGED` or `ARMED` transaction and returns its numeric ID so Thread 1 drops it.
    pub fn abort(&mut self, tx_id: &str) -> Result<u64, ValidationError> {
        let rec = self
            .records
            .iter_mut()
            .find(|r| r.spec.tx_id == tx_id)
            .ok_or_else(|| ValidationError::UnknownTxId {
                tx_id: tx_id.to_string(),
            })?;
        rec.status = TxStatus::Aborted;
        Ok(rec.tx_num_id)
    }

    pub fn abort_all_panic(&mut self) {
        for rec in &mut self.records {
            if matches!(
                rec.status,
                TxStatus::Staged | TxStatus::Armed | TxStatus::Executing
            ) {
                rec.status = TxStatus::Aborted;
            }
        }
    }

    pub fn update_status_by_num_id(&mut self, tx_num_id: u64, status: TxStatus) {
        if let Some(rec) = self.records.iter_mut().find(|r| r.tx_num_id == tx_num_id) {
            rec.status = status;
        }
    }
}
