// SPDX-License-Identifier: MIT OR Apache-2.0

use opendj_dsp::automation::{DeckIndex, ParamLane, TxStatus};
use opendj_dsp::clash_carve::AutoCarveStatus;
use opendj_dsp::crossfader::{CrossfaderCurve, CrossfaderSide, CrossfaderState};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioBackendMode {
    WasapiExclusive,
    WasapiShared,
    CoreAudio,
    PipeWireAlsa,
    NullClock,
}

impl Default for AudioBackendMode {
    fn default() -> Self {
        Self::NullClock
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransportState {
    StoppedAtCue,
    CuePreviewHold,
    PlayingLatched,
    PausedAway,
    StutterHold,
    CupArmed,
    VinylBraking,
    VinylSpinup,
}

impl Default for TransportState {
    fn default() -> Self {
        Self::StoppedAtCue
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantizeMode {
    Global,
    On,
    Off,
}

impl Default for QuantizeMode {
    fn default() -> Self {
        Self::Global
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyncMode {
    Off,
    Tempo,
    Beat,
    Phrase,
}

impl Default for SyncMode {
    fn default() -> Self {
        Self::Off
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrackEndWarning {
    None,
    Amber30s,
    Red10s,
}

impl Default for TrackEndWarning {
    fn default() -> Self {
        Self::None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EqBand {
    Low,
    Mid,
    High,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StemKind {
    Drums = 0,
    Bass = 1,
    Vocals = 2,
    Other = 3,
}

/// Fixed-size `Copy` real-time command sent wait-free across `rtrb` (`Thread 3/4 -> Thread 1`).
/// Zero heap pointers (`String`/`Vec`/`Box`) so pushing/popping on Thread 1 can never allocate or free.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RtCommand {
    PlayToggle {
        deck: DeckIndex,
        #[serde(default)]
        shift_override: bool,
    },
    CueDown {
        deck: DeckIndex,
        #[serde(default)]
        shift_override: bool,
    },
    CueUp {
        deck: DeckIndex,
    },
    StutterCueDown {
        deck: DeckIndex,
    },
    CupDown {
        deck: DeckIndex,
        #[serde(default)]
        shift_override: bool,
    },
    CupUp {
        deck: DeckIndex,
    },
    SetVinylMode {
        deck: DeckIndex,
        enabled: bool,
        #[serde(default = "default_brake_ms")]
        brake_ms: f32,
        #[serde(default = "default_spinup_ms")]
        spinup_ms: f32,
    },
    SeekSample {
        deck: DeckIndex,
        sample: u64,
        #[serde(default)]
        shift_override: bool,
    },
    ScrubStart {
        deck: DeckIndex,
        #[serde(default)]
        slip_override: bool,
    },
    ScrubMove {
        deck: DeckIndex,
        velocity: f32,
    },
    ScrubEnd {
        deck: DeckIndex,
    },
    SetSlipMode {
        deck: DeckIndex,
        enabled: bool,
    },
    CensorDown {
        deck: DeckIndex,
    },
    CensorUp {
        deck: DeckIndex,
    },
    SetPitchRatio {
        deck: DeckIndex,
        ratio: f64,
        #[serde(default)]
        from_hardware: bool,
    },
    SetKeyLock {
        deck: DeckIndex,
        enabled: bool,
    },
    SetSemitoneShift {
        deck: DeckIndex,
        semitones: f32,
    },
    SetDeckQuantize {
        deck: DeckIndex,
        mode: QuantizeMode,
    },
    SetGlobalQuantize {
        enabled: bool,
        #[serde(default = "default_grid_beats")]
        grid_beats: f32,
    },
    SetSyncMode {
        deck: DeckIndex,
        mode: SyncMode,
    },
    SetMasterDeck {
        deck: DeckIndex,
    },
    AutoLoop {
        deck: DeckIndex,
        beats: f64,
    },
    ExitLoop {
        deck: DeckIndex,
    },
    LoopScale {
        deck: DeckIndex,
        factor: f64,
    },
    LoopMove {
        deck: DeckIndex,
        beats: f64,
    },
    SetLoopBounds {
        deck: DeckIndex,
        loop_in: u64,
        loop_out: u64,
    },
    SaveLoopSlot {
        deck: DeckIndex,
        slot: u8,
        loop_in: u64,
        loop_out: u64,
        auto_engage: bool,
    },
    ToggleSavedLoopAutoEngage {
        deck: DeckIndex,
        slot: u8,
        auto_engage: bool,
    },
    TriggerSavedLoop {
        deck: DeckIndex,
        slot: u8,
    },
    SlipRollDown {
        deck: DeckIndex,
        beats: f64,
    },
    SlipRollUp {
        deck: DeckIndex,
    },
    Beatjump {
        deck: DeckIndex,
        beats: f64,
    },
    TriggerHotCue {
        deck: DeckIndex,
        index: u8,
        #[serde(default)]
        shift_clear: bool,
    },
    ClearHotCue {
        deck: DeckIndex,
        index: u8,
    },
    InstantDoubles {
        source_deck: DeckIndex,
        target_deck: DeckIndex,
    },
    SetChannelFader {
        deck: DeckIndex,
        value: f32,
        #[serde(default)]
        from_hardware: bool,
    },
    SetTrimDb {
        deck: DeckIndex,
        db: f32,
    },
    SetEqDb {
        deck: DeckIndex,
        low_db: f32,
        mid_db: f32,
        high_db: f32,
    },
    SetEqBandDb {
        deck: DeckIndex,
        band: EqBand,
        db: f32,
        #[serde(default)]
        from_hardware: bool,
    },
    SetEqKills {
        deck: DeckIndex,
        low_kill: bool,
        mid_kill: bool,
        high_kill: bool,
    },
    SetEqCrossovers {
        deck: DeckIndex,
        low_mid_hz: f32,
        mid_high_hz: f32,
    },
    SetFilterNorm {
        deck: DeckIndex,
        norm: f32,
        #[serde(default)]
        from_hardware: bool,
    },
    SetPflCue {
        deck: DeckIndex,
        enabled: bool,
    },
    SetCrossfaderSide {
        deck: DeckIndex,
        side: CrossfaderSide,
    },
    SetOnAirLock {
        deck: DeckIndex,
        enabled: bool,
    },
    SetStemGain {
        deck: DeckIndex,
        stem: StemKind,
        gain: f32,
        #[serde(default)]
        from_hardware: bool,
    },
    SetDubEchoSend {
        deck: DeckIndex,
        send: f32,
    },
    SetAutoCarve {
        enabled: bool,
        #[serde(default = "default_vocal_duck_db", alias = "vocalDuckDb")]
        vocal_duck_db: f32,
        #[serde(default = "default_bass_duck_db", alias = "bassDuckDb")]
        bass_duck_db: f32,
    },
    SetCrossfaderPosition {
        position: f32,
        #[serde(default)]
        from_hardware: bool,
    },
    SetCrossfaderCurve {
        curve: CrossfaderCurve,
        #[serde(default = "default_lag_mm")]
        lag_mm: f32,
    },
    SetCrossfaderHamster {
        enabled: bool,
    },
    SetSplitCue {
        enabled: bool,
        #[serde(default = "default_one")]
        master_trim: f32,
        #[serde(default = "default_one")]
        pfl_trim: f32,
        #[serde(default)]
        cue_master_mix: f32,
    },
    SetMasterLevel {
        level: f32,
        #[serde(default = "default_ceiling_dbtp")]
        ceiling_dbtp: f32,
    },
    AbortAutomation {
        tx_num_id: u64,
    },
    SetOverdubParams {
        deck: DeckIndex,
        slot: u8,
        gain: f32,
        muted: bool,
    },
    ClearOverdub {
        deck: DeckIndex,
        slot: u8,
    },
    ClearAllOverdubs {
        deck: DeckIndex,
    },
    PanicOverride,
    ClearManualOverride,
}

const fn default_brake_ms() -> f32 {
    450.0
}
const fn default_spinup_ms() -> f32 {
    200.0
}
const fn default_grid_beats() -> f32 {
    1.0
}
const fn default_lag_mm() -> f32 {
    1.0
}
const fn default_one() -> f32 {
    1.0
}
const fn default_ceiling_dbtp() -> f32 {
    -1.0
}
const fn default_vocal_duck_db() -> f32 {
    -4.5
}
const fn default_bass_duck_db() -> f32 {
    -4.0
}

/// Discrete event emitted wait-free from Thread 1 -> Thread 3/4.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum RtEvent {
    TxYieldedToHuman {
        tx_num_id: u64,
        deck: Option<DeckIndex>,
        lane: ParamLane,
    },
    TxStatusChanged {
        tx_num_id: u64,
        status: TxStatus,
    },
    OnAirLockRejected {
        deck: DeckIndex,
    },
    MasterDeckHandoff {
        new_master: DeckIndex,
    },
    PanicOverrideTriggered,
}

pub const MAX_OVERDUB_SLOTS: usize = 4;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct OverdubSlotTelemetry {
    pub slot: u8,
    pub loaded: bool,
    pub start_sec: f64,
    pub duration_sec: f64,
    pub gain: f32,
    pub muted: bool,
    pub active_now: bool,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct SavedLoopSlot {
    pub defined: bool,
    pub auto_engage: bool,
    pub loop_in: u64,
    pub loop_out: u64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct DeckTelemetry {
    pub deck: DeckIndex,
    pub loaded: bool,
    pub track_id: u64,
    pub transport: TransportState,
    pub playhead_sample: f64,
    pub position_sec: f64,
    pub duration_sec: f64,
    pub remaining_sec: f64,
    pub slip_active: bool,
    pub virtual_bg_playhead_sample: f64,
    pub censor_active: bool,
    pub scrub_active: bool,
    pub vinyl_mode: bool,
    pub original_bpm: f32,
    pub effective_bpm: f32,
    pub pitch_ratio: f64,
    pub instant_rate: f64,
    pub key_lock: bool,
    pub semitone_shift: f32,
    pub beat_pos: f64,
    pub bar: u32,
    pub beat_in_bar: u8,
    pub phase_offset_ms: f32,
    pub cue_sample: u64,
    pub quantize_mode: QuantizeMode,
    pub sync_mode: SyncMode,
    pub active_loop: Option<[u64; 2]>,
    pub channel_fader: f32,
    pub audible_weight: f32,
    pub on_air_locked: bool,
    pub on_air_rejections: u32,
    pub eq_low_db: f32,
    pub eq_mid_db: f32,
    pub eq_high_db: f32,
    pub filter_norm: f32,
    pub pfl_cue: bool,
    pub pitch_pickup_locked: bool,
    pub pitch_pickup_delta: f32,
    pub fader_pickup_locked: bool,
    pub fader_pickup_delta: f32,
    pub peak_dbfs: f32,
    pub rms_dbfs: f32,
    pub integrated_lufs: f32,
    pub track_end_warning: TrackEndWarning,
    pub overdubs: [OverdubSlotTelemetry; MAX_OVERDUB_SLOTS],
}

impl DeckTelemetry {
    pub fn empty(deck: DeckIndex) -> Self {
        Self {
            deck,
            loaded: false,
            track_id: 0,
            transport: TransportState::StoppedAtCue,
            playhead_sample: 0.0,
            position_sec: 0.0,
            duration_sec: 0.0,
            remaining_sec: 0.0,
            slip_active: false,
            virtual_bg_playhead_sample: 0.0,
            censor_active: false,
            scrub_active: false,
            vinyl_mode: true,
            original_bpm: 120.0,
            effective_bpm: 120.0,
            pitch_ratio: 1.0,
            instant_rate: 0.0,
            key_lock: true,
            semitone_shift: 0.0,
            beat_pos: 0.0,
            bar: 1,
            beat_in_bar: 1,
            phase_offset_ms: 0.0,
            cue_sample: 0,
            quantize_mode: QuantizeMode::Global,
            sync_mode: SyncMode::Off,
            active_loop: None,
            channel_fader: 1.0,
            audible_weight: 0.0,
            on_air_locked: false,
            on_air_rejections: 0,
            eq_low_db: 0.0,
            eq_mid_db: 0.0,
            eq_high_db: 0.0,
            filter_norm: 0.0,
            pfl_cue: false,
            pitch_pickup_locked: false,
            pitch_pickup_delta: 0.0,
            fader_pickup_locked: false,
            fader_pickup_delta: 0.0,
            peak_dbfs: -120.0,
            rms_dbfs: -120.0,
            integrated_lufs: -70.0,
            track_end_warning: TrackEndWarning::None,
            overdubs: [
                OverdubSlotTelemetry {
                    slot: 0,
                    loaded: false,
                    start_sec: 0.0,
                    duration_sec: 0.0,
                    gain: 1.0,
                    muted: false,
                    active_now: false,
                },
                OverdubSlotTelemetry {
                    slot: 1,
                    loaded: false,
                    start_sec: 0.0,
                    duration_sec: 0.0,
                    gain: 1.0,
                    muted: false,
                    active_now: false,
                },
                OverdubSlotTelemetry {
                    slot: 2,
                    loaded: false,
                    start_sec: 0.0,
                    duration_sec: 0.0,
                    gain: 1.0,
                    muted: false,
                    active_now: false,
                },
                OverdubSlotTelemetry {
                    slot: 3,
                    loaded: false,
                    start_sec: 0.0,
                    duration_sec: 0.0,
                    gain: 1.0,
                    muted: false,
                    active_now: false,
                },
            ],
        }
    }
}

/// 120 Hz fixed-size `Copy` engine telemetry frame sent over wait-free `rtrb`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct TelemetryFrame {
    pub sample_clock: u64,
    pub sample_rate: u32,
    pub buffer_frames: u32,
    pub backend_mode: AudioBackendMode,
    pub callbacks_executed: u64,
    pub xruns: u64,
    pub last_callback_us: u32,
    pub max_callback_us: u32,
    pub master_bpm: f32,
    pub master_deck: Option<DeckIndex>,
    pub global_quantize: bool,
    pub quantize_grid_beats: f32,
    pub crossfader: CrossfaderState,
    pub split_cue_enabled: bool,
    pub master_peak_dbfs: f32,
    pub master_rms_dbfs: f32,
    pub master_momentary_lufs: f32,
    pub master_short_term_lufs: f32,
    pub master_true_peak_dbtp: f32,
    pub limiter_gr_db: f32,
    pub manual_override_active: bool,
    pub human_override_mask: u64,
    pub active_rt_transactions: u8,
    pub auto_carve: AutoCarveStatus,
    pub decks: [DeckTelemetry; 4],
}

impl TelemetryFrame {
    pub fn empty(sample_rate: u32, buffer_frames: u32, backend_mode: AudioBackendMode) -> Self {
        Self {
            sample_clock: 0,
            sample_rate,
            buffer_frames,
            backend_mode,
            callbacks_executed: 0,
            xruns: 0,
            last_callback_us: 0,
            max_callback_us: 0,
            master_bpm: 120.0,
            master_deck: Some(DeckIndex::DeckA),
            global_quantize: true,
            quantize_grid_beats: 1.0,
            crossfader: CrossfaderState::default(),
            split_cue_enabled: false,
            master_peak_dbfs: -120.0,
            master_rms_dbfs: -120.0,
            master_momentary_lufs: -70.0,
            master_short_term_lufs: -70.0,
            master_true_peak_dbtp: -120.0,
            limiter_gr_db: 0.0,
            manual_override_active: false,
            human_override_mask: 0,
            active_rt_transactions: 0,
            auto_carve: AutoCarveStatus::default(),
            decks: [
                DeckTelemetry::empty(DeckIndex::DeckA),
                DeckTelemetry::empty(DeckIndex::DeckB),
                DeckTelemetry::empty(DeckIndex::DeckC),
                DeckTelemetry::empty(DeckIndex::DeckD),
            ],
        }
    }
}
