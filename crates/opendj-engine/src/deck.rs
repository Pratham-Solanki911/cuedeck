// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use opendj_dsp::automation::DeckIndex;
use opendj_dsp::crossfader::CrossfaderSide;
use opendj_dsp::declick::{ms_to_frames, DeclickCrossfader, LinearRamp, MAX_DECLICK_FRAMES};
use opendj_dsp::dub_echo::DubEchoDelay;
use opendj_dsp::dynamic_unmasker::DynamicUnmaskerStereo;
use opendj_dsp::eq_lr4::{BiquadStereoF64, BipolarChannelFilter, Lr4IsolatorEq};
use opendj_dsp::stems_rt::RtStemIsolator;
use opendj_dsp::stretch::{sample_cubic_hermite_stereo, DeckTimePitchProcessor};

use crate::commands::{
    DeckTelemetry, EqBand, OverdubSlotTelemetry, QuantizeMode, SavedLoopSlot, StemKind,
    SyncMode, TrackEndWarning, TransportState, MAX_OVERDUB_SLOTS,
};
use crate::track::{DecodedTrack, LoadedOverdubAsset, RetiredAsset};

pub const MAX_RT_BLOCK_FRAMES: usize = 2048;
pub const SOFT_TAKEOVER_THRESHOLD: f32 = 0.0015; // 0.15%

#[derive(Clone, Copy, Debug)]
pub struct SoftTakeoverTracker {
    pub sw_value: f32,
    pub hw_value: f32,
    pub locked: bool,
}

impl SoftTakeoverTracker {
    pub const fn new(initial: f32) -> Self {
        Self {
            sw_value: initial,
            hw_value: initial,
            locked: false,
        }
    }

    /// Called when software (`Sync`, `Track Load`, or `AI Ghost Automation`) updates value.
    #[inline]
    pub fn set_software(&mut self, val: f32) {
        self.sw_value = val;
        if (self.sw_value - self.hw_value).abs() > SOFT_TAKEOVER_THRESHOLD {
            self.locked = true;
        } else {
            self.locked = false;
        }
    }

    /// Called when human moves a control. If `from_hardware` is true and locked, holds audio steady
    /// until physical slider crosses or enters within `0.15%` of `sw_value`.
    #[inline]
    pub fn set_human(&mut self, val: f32, from_hardware: bool) -> Option<f32> {
        if !from_hardware {
            self.sw_value = val;
            self.hw_value = val;
            self.locked = false;
            return Some(val);
        }

        let prev_hw = self.hw_value;
        self.hw_value = val;
        if !self.locked {
            self.sw_value = val;
            return Some(val);
        }

        let crossed = (prev_hw < self.sw_value && val >= self.sw_value)
            || (prev_hw > self.sw_value && val <= self.sw_value);
        if crossed || (val - self.sw_value).abs() <= SOFT_TAKEOVER_THRESHOLD {
            self.locked = false;
            self.sw_value = val;
            Some(val)
        } else {
            None
        }
    }

    #[inline]
    pub fn delta(&self) -> f32 {
        self.sw_value - self.hw_value
    }
}

struct DeckAudioScratch {
    block_buf: Box<[[f32; 2]]>,
    sub_buf: Box<[[f32; 2]]>,
    tail_buf: Box<[[f32; 2]]>,
    stem_block: [Box<[[f32; 2]]>; 4],
    stem_sub: [Box<[[f32; 2]]>; 4],
    overdub_ph_buf: Box<[f64]>,
    overdub_mix_buf: Box<[[f32; 2]]>,
}

pub struct OverdubRegionSlot {
    pub frames: Option<Arc<Vec<[f32; 2]>>>,
    pub start_sample: u64,
    pub gain: f32,
    pub room_send_db: f32,
    pub muted: bool,
    pub vocal_pocket_carve: bool,
    pub pocket_mid_biquad: BiquadStereoF64,
    was_active: bool,
}

impl OverdubRegionSlot {
    pub fn new(sample_rate: f32) -> Self {
        let mut pocket_mid_biquad = BiquadStereoF64::identity();
        pocket_mid_biquad.set_peaking_eq(1850.0, 0.9, -2.8, sample_rate as f64);
        Self {
            frames: None,
            start_sample: 0,
            gain: 1.0,
            room_send_db: -120.0,
            muted: false,
            vocal_pocket_carve: false,
            pocket_mid_biquad,
            was_active: false,
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.pocket_mid_biquad
            .set_peaking_eq(1850.0, 0.9, -2.8, sample_rate as f64);
        self.pocket_mid_biquad.reset_state();
        self.room_send_db = -120.0;
        self.was_active = false;
    }
}

/// Pre-allocated Hard-RT CDJ & Turntablist Deck (`A, B, C, D`).
/// Performs ZERO heap allocations or deallocations across all transport, loop, scrub, and EQ paths.
pub struct RtDeck {
    pub id: DeckIndex,
    pub sample_rate: f32,
    pub track: Option<Arc<DecodedTrack>>,

    pub transport: TransportState,
    pub playhead_pos: f64,
    pub cue_sample: u64,

    // Vinyl Brake & Spinup state
    pub vinyl_mode: bool,
    pub brake_ms: f32,
    pub spinup_ms: f32,
    brake_elapsed: usize,
    brake_total: usize,
    brake_v0: f64,
    spinup_elapsed: usize,
    spinup_total: usize,
    spinup_v0: f64,

    // Scrub, Platter Release Inertia & Slip / Censor
    pub slip_mode: bool,
    slip_gesture_active: bool,
    pub virtual_bg_playhead: f64,
    pub scrub_active: bool,
    scrub_was_playing: bool,
    scrub_slip_override: bool,
    scrub_target_vel: f64,
    scrub_smoothed_vel: f64,
    scrub_lpf_alpha: f64,
    inertia_active: bool,
    inertia_vel: f64,
    inertia_decay_coeff: f64,
    pub censor_active: bool,
    censor_was_playing: bool,
    slip_roll_active: bool,
    pre_roll_loop: Option<(u64, u64)>,

    // Quantize, Sync, Loops & Hot Cues
    pub quantize_mode: QuantizeMode,
    pub sync_mode: SyncMode,
    pub active_loop: Option<(u64, u64)>,
    pub saved_loops: [SavedLoopSlot; 8],
    pub hot_cues: [Option<u64>; 8],

    // Safety Interlocks
    pub on_air_lock_enabled: bool,
    pub on_air_rejections: u32,

    // Time-Stretch / Pitch & Soft-Takeover
    pub pitch_processor: DeckTimePitchProcessor,
    pub stem_stretchers: Box<[DeckTimePitchProcessor]>,
    pub pitch_takeover: SoftTakeoverTracker,

    // Channel Mixer Strip
    pub fader_ramp: LinearRamp,
    pub fader_takeover: SoftTakeoverTracker,
    pub trim_db: f32,
    pub trim_ramp: LinearRamp,
    pub eq: Lr4IsolatorEq,
    pub filter: BipolarChannelFilter,
    pub stem_isolator: RtStemIsolator,
    pub stem_gains: [LinearRamp; 4],
    pub dub_echo: DubEchoDelay,
    pub fx_dub_echo_send: LinearRamp,
    pub unmasker: DynamicUnmaskerStereo,
    pub pfl_cue: bool,
    pub crossfader_side: CrossfaderSide,

    // Jump de-clicker & Pre-allocated buffers
    jump_declick: DeclickCrossfader,
    stem_declick: [DeclickCrossfader; 4],
    pub overdub_slots: [OverdubRegionSlot; MAX_OVERDUB_SLOTS],
    scratch: DeckAudioScratch,
    last_rendered_frame: [f32; 2],
    last_instant_rate: f64,

    // Metering
    pub last_peak_dbfs: f32,
    pub last_rms_dbfs: f32,
}

impl RtDeck {
    pub fn new(id: DeckIndex, sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let default_side = match id {
            DeckIndex::DeckA | DeckIndex::DeckC => CrossfaderSide::SideA,
            DeckIndex::DeckB | DeckIndex::DeckD => CrossfaderSide::SideB,
        };
        // 5 ms 1-pole LPF for smooth mouse/MIDI platter velocity
        let scrub_alpha = 1.0 - (-1.0 / (0.005 * (sr as f64))).exp();
        // 180 ms exponential platter inertia release decay
        let inertia_decay = (-1.0 / (0.180 * (sr as f64))).exp();

        Self {
            id,
            sample_rate: sr,
            track: None,
            transport: TransportState::StoppedAtCue,
            playhead_pos: 0.0,
            cue_sample: 0,
            vinyl_mode: true,
            brake_ms: 450.0,
            spinup_ms: 180.0,
            brake_elapsed: 0,
            brake_total: 1,
            brake_v0: 1.0,
            spinup_elapsed: 0,
            spinup_total: 1,
            spinup_v0: 0.0,
            slip_mode: false,
            slip_gesture_active: false,
            virtual_bg_playhead: 0.0,
            scrub_active: false,
            scrub_was_playing: false,
            scrub_slip_override: false,
            scrub_target_vel: 0.0,
            scrub_smoothed_vel: 0.0,
            scrub_lpf_alpha: scrub_alpha,
            inertia_active: false,
            inertia_vel: 1.0,
            inertia_decay_coeff: inertia_decay,
            censor_active: false,
            censor_was_playing: false,
            slip_roll_active: false,
            pre_roll_loop: None,
            quantize_mode: QuantizeMode::Global,
            sync_mode: SyncMode::Off,
            active_loop: None,
            saved_loops: [SavedLoopSlot::default(); 8],
            hot_cues: [None; 8],
            on_air_lock_enabled: true,
            on_air_rejections: 0,
            pitch_processor: DeckTimePitchProcessor::new(sr),
            stem_stretchers: (0..4)
                .map(|_| DeckTimePitchProcessor::new(sr))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            pitch_takeover: SoftTakeoverTracker::new(1.0),
            fader_ramp: LinearRamp::new(1.0),
            fader_takeover: SoftTakeoverTracker::new(1.0),
            trim_db: 0.0,
            trim_ramp: LinearRamp::new(1.0),
            eq: Lr4IsolatorEq::new(sr),
            filter: BipolarChannelFilter::new(sr),
            stem_isolator: RtStemIsolator::new(sr),
            stem_gains: [
                LinearRamp::new(1.0),
                LinearRamp::new(1.0),
                LinearRamp::new(1.0),
                LinearRamp::new(1.0),
            ],
            dub_echo: DubEchoDelay::new(sr),
            fx_dub_echo_send: LinearRamp::new(0.0),
            unmasker: DynamicUnmaskerStereo::new(sr),
            pfl_cue: false,
            crossfader_side: default_side,
            jump_declick: DeclickCrossfader::new(),
            stem_declick: [
                DeclickCrossfader::new(),
                DeclickCrossfader::new(),
                DeclickCrossfader::new(),
                DeclickCrossfader::new(),
            ],
            overdub_slots: std::array::from_fn(|_| OverdubRegionSlot::new(sr)),
            scratch: DeckAudioScratch {
                block_buf: vec![[0.0; 2]; MAX_RT_BLOCK_FRAMES].into_boxed_slice(),
                sub_buf: vec![[0.0; 2]; MAX_RT_BLOCK_FRAMES].into_boxed_slice(),
                tail_buf: vec![[0.0; 2]; MAX_DECLICK_FRAMES].into_boxed_slice(),
                stem_block: std::array::from_fn(|_| {
                    vec![[0.0; 2]; MAX_RT_BLOCK_FRAMES].into_boxed_slice()
                }),
                stem_sub: std::array::from_fn(|_| {
                    vec![[0.0; 2]; MAX_RT_BLOCK_FRAMES].into_boxed_slice()
                }),
                overdub_ph_buf: vec![0.0; MAX_RT_BLOCK_FRAMES].into_boxed_slice(),
                overdub_mix_buf: vec![[0.0; 2]; MAX_RT_BLOCK_FRAMES].into_boxed_slice(),
            },
            last_rendered_frame: [0.0, 0.0],
            last_instant_rate: 0.0,
            last_peak_dbfs: -120.0,
            last_rms_dbfs: -120.0,
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(8000.0);
        if (self.sample_rate - sr).abs() < 1.0 {
            return;
        }
        self.sample_rate = sr;
        self.scrub_lpf_alpha = 1.0 - (-1.0 / (0.005 * (sr as f64))).exp();
        self.inertia_decay_coeff = (-1.0 / (0.180 * (sr as f64))).exp();
        let (low_mid, mid_high) = self.eq.crossovers_hz();
        let (low_db, mid_db, high_db) = self.eq.gains_db();
        let (lk, mk, hk) = self.eq.kills();
        self.eq = Lr4IsolatorEq::new(sr);
        self.eq.set_crossovers(low_mid, mid_high);
        self.eq.set_gains_db(low_db, mid_db, high_db);
        self.eq.set_kills(lk, mk, hk);
        let flt_norm = self.filter.current_norm();
        self.filter = BipolarChannelFilter::new(sr);
        self.filter.set_norm(flt_norm);
        self.stem_isolator = RtStemIsolator::new(sr);
        self.dub_echo = DubEchoDelay::new(sr);
        self.unmasker.set_sample_rate(sr);
        for ov in &mut self.overdub_slots {
            ov.set_sample_rate(sr);
        }
    }

    #[inline]
    pub fn min_loop_samples(&self) -> u64 {
        // >= 10 ms hard floor (`ux_and_micro_spec.md` §4.3)
        ((0.010 * self.sample_rate).ceil() as u64).max(32)
    }

    /// Returns the overdub-slot index used by the `ParamLane::RoomSendDb`
    /// automation lane and by the per-deck room-send tap in the live audio
    /// graph. Policy (locked by `claude-rust-smith` joint wire-up): prefer the
    /// loaded "masker" slot 4, fall back to loaded slot 5, else slot 0. Slot 0
    /// is always valid even when empty — the resulting send will still be the
    /// slot's `room_send_db` (default `-120.0 dB`, i.e. muted).
    #[inline]
    pub fn active_room_send_slot(&self) -> usize {
        if self.overdub_slots[4].frames.is_some() {
            4
        } else if self.overdub_slots[5].frames.is_some() {
            5
        } else {
            0
        }
    }

    /// Current `room_send_db` for the active masker slot (see
    /// [`RtDeck::active_room_send_slot`]).
    #[inline]
    pub fn active_room_send_db(&self) -> f32 {
        self.overdub_slots[self.active_room_send_slot()].room_send_db
    }

    #[inline]
    pub fn audible_weight(&self, crossfader_side_weight: f32) -> f32 {
        self.fader_ramp.current() * crossfader_side_weight
    }

    #[inline]
    pub fn is_on_air_locked(&self, crossfader_side_weight: f32) -> bool {
        self.on_air_lock_enabled
            && self.transport == TransportState::PlayingLatched
            && self.audible_weight(crossfader_side_weight) > 0.05
    }

    #[inline]
    pub fn effective_quantize(&self, global_quantize: bool) -> bool {
        match self.quantize_mode {
            QuantizeMode::Global => global_quantize,
            QuantizeMode::On => true,
            QuantizeMode::Off => false,
        }
    }

    #[inline]
    pub fn original_bpm(&self) -> f32 {
        self.track
            .as_ref()
            .map(|t| t.original_bpm)
            .unwrap_or(120.0)
            .max(30.0)
    }

    #[inline]
    pub fn effective_bpm(&self) -> f32 {
        self.original_bpm() * (self.pitch_processor.tempo_ratio() as f32)
    }

    #[inline]
    pub fn samples_per_beat_source(&self) -> f64 {
        (60.0 * (self.sample_rate as f64)) / (self.original_bpm() as f64)
    }

    #[inline]
    pub fn current_beat_index(&self) -> f64 {
        let first = self
            .track
            .as_ref()
            .map(|t| t.first_beat_sample as f64)
            .unwrap_or(0.0);
        let spb = self.samples_per_beat_source();
        if spb <= 1.0 {
            0.0
        } else {
            (self.playhead_pos - first) / spb
        }
    }

    /// Asymmetric quantize capture (`-50 ms` backward lookback + forward to `grid_beats` subdivision).
    pub fn quantize_sample(
        &self,
        raw_sample: u64,
        global_quantize: bool,
        grid_beats: f32,
        symmetric_50ms_only: bool,
    ) -> u64 {
        if !self.effective_quantize(global_quantize) {
            return raw_sample;
        }
        let Some(trk) = &self.track else {
            return raw_sample;
        };
        let max_frame = trk.frames.len().saturating_sub(1) as u64;
        let anchor = trk.first_beat_sample as f64;
        let spb = self.samples_per_beat_source();
        let grid_step = (spb * (grid_beats.clamp(0.0625, 16.0) as f64)).max(1.0);
        let lookback_50ms = 0.050 * (self.sample_rate as f64) * self.pitch_processor.tempo_ratio();

        let rel = (raw_sample as f64) - anchor;
        let idx_floor = (rel / grid_step).floor();
        let prev_grid = anchor + idx_floor * grid_step;
        let next_grid = prev_grid + grid_step;

        let chosen = if symmetric_50ms_only {
            if ((raw_sample as f64) - prev_grid).abs() <= lookback_50ms {
                prev_grid
            } else if (next_grid - (raw_sample as f64)).abs() <= lookback_50ms {
                next_grid
            } else {
                raw_sample as f64
            }
        } else if (raw_sample as f64) - prev_grid <= lookback_50ms && prev_grid >= 0.0 {
            // Slightly late pad tap within 50 ms after beat snaps back onto that beat!
            prev_grid
        } else {
            next_grid
        };

        (chosen.round().max(0.0) as u64).min(max_frame)
    }

    /// Captures `ramp_ms` of forward/reverse audio along the current trajectory into `jump_declick`
    /// so an instantaneous playhead jump or stop blends click-free with `cos`/`sin` equal power.
    fn capture_declick_tail(&mut self, ramp_ms: f32) {
        let frames = ms_to_frames(ramp_ms, self.sample_rate);
        let Some(trk) = &self.track else {
            self.jump_declick.arm_hold(self.last_rendered_frame, frames);
            return;
        };
        let rate = self.last_instant_rate;
        if rate.abs() < 1e-6 {
            self.jump_declick.arm_hold([0.0, 0.0], frames);
            return;
        }
        let mut pos = self.playhead_pos;
        for i in 0..frames {
            self.scratch.tail_buf[i] = sample_cubic_hermite_stereo(&trk.frames, pos);
            pos += rate;
        }
        self.jump_declick.arm(&self.scratch.tail_buf[..frames]);
    }

    fn jump_playhead_with_declick(&mut self, new_sample: f64, ramp_ms: f32) {
        self.capture_declick_tail(ramp_ms);
        let max_len = self.track.as_ref().map(|t| t.frames.len() as f64).unwrap_or(0.0);
        self.playhead_pos = new_sample.clamp(0.0, max_len);
        self.pitch_processor.invalidate_stretcher();
    }

    fn engage_slip_background(&mut self) {
        if !self.slip_gesture_active {
            self.virtual_bg_playhead = self.playhead_pos;
            self.slip_gesture_active = true;
        }
    }

    fn return_from_slip(&mut self) {
        if self.slip_gesture_active {
            let target = self.virtual_bg_playhead;
            self.slip_gesture_active = false;
            self.jump_playhead_with_declick(target, 4.0);
        }
    }

    /// Loads a decoded track onto this deck, retiring any old `Arc<DecodedTrack>` to Thread 2 (`retire_tx`).
    /// Enforces On-Air Load Lock (`critic_audit.md` #5 & #12).
    pub fn try_load_track(
        &mut self,
        new_track: Arc<DecodedTrack>,
        shift_override: bool,
        xf_weight: f32,
        retire_tx: &mut rtrb::Producer<RetiredAsset>,
    ) -> bool {
        if self.is_on_air_locked(xf_weight) && !shift_override {
            self.on_air_rejections = self.on_air_rejections.saturating_add(1);
            let _ = retire_tx.push(RetiredAsset::Track(new_track));
            return false;
        }

        if let Some(old) = self.track.take() {
            let _ = retire_tx.push(RetiredAsset::Track(old));
        }

        let initial_cue = new_track.first_beat_sample;
        self.track = Some(new_track);
        self.cue_sample = initial_cue;
        self.playhead_pos = initial_cue as f64;
        self.virtual_bg_playhead = initial_cue as f64;
        self.transport = TransportState::StoppedAtCue;
        self.active_loop = None;
        self.saved_loops = [SavedLoopSlot::default(); 8];
        self.hot_cues = [None; 8];
        self.scrub_active = false;
        self.inertia_active = false;
        self.censor_active = false;
        self.slip_roll_active = false;
        self.slip_gesture_active = false;
        self.pitch_processor.reset();
        for st in self.stem_stretchers.iter_mut() {
            st.reset();
        }
        self.jump_declick.reset();
        for dc in &mut self.stem_declick {
            dc.reset();
        }
        self.stem_isolator.reset();
        self.dub_echo.reset();
        // Reset mixer strip exit-wash DSP state cleanly on incoming/standby track loads
        self.eq.set_gains_db(0.0, 0.0, 0.0);
        self.eq.set_kills(false, false, false);
        self.eq.reset();
        self.filter.set_norm(0.0);
        self.filter.reset();
        for g in &mut self.stem_gains {
            g.snap(1.0);
        }
        self.fx_dub_echo_send.snap(0.0);
        self.clear_all_overdubs(retire_tx);
        true
    }

    pub fn try_load_overdub(
        &mut self,
        asset: LoadedOverdubAsset,
        retire_tx: &mut rtrb::Producer<RetiredAsset>,
    ) {
        let s = asset.slot.min(MAX_OVERDUB_SLOTS - 1);
        if let Some(old) = self.overdub_slots[s].frames.take() {
            let _ = retire_tx.push(RetiredAsset::Overdub(old));
        }
        self.overdub_slots[s].frames = Some(asset.frames);
        self.overdub_slots[s].start_sample = asset.start_sample;
        self.overdub_slots[s].gain = asset.gain.clamp(0.0, 2.0);
        self.overdub_slots[s].muted = false;
        self.overdub_slots[s].vocal_pocket_carve = asset.vocal_pocket_carve;
        self.overdub_slots[s].pocket_mid_biquad.reset_state();
        self.overdub_slots[s].was_active = false;
    }

    pub fn set_overdub_params(&mut self, slot: usize, gain: f32, muted: bool) {
        let s = slot.min(MAX_OVERDUB_SLOTS - 1);
        self.overdub_slots[s].gain = gain.clamp(0.0, 2.0);
        self.overdub_slots[s].muted = muted;
    }

    pub fn clear_overdub(&mut self, slot: usize, retire_tx: &mut rtrb::Producer<RetiredAsset>) {
        let s = slot.min(MAX_OVERDUB_SLOTS - 1);
        if let Some(old) = self.overdub_slots[s].frames.take() {
            let _ = retire_tx.push(RetiredAsset::Overdub(old));
        }
        self.overdub_slots[s].start_sample = 0;
        self.overdub_slots[s].gain = 1.0;
        self.overdub_slots[s].muted = false;
        self.overdub_slots[s].vocal_pocket_carve = false;
        self.overdub_slots[s].pocket_mid_biquad.reset_state();
        self.overdub_slots[s].was_active = false;
    }

    pub fn clear_all_overdubs(&mut self, retire_tx: &mut rtrb::Producer<RetiredAsset>) {
        for s in 0..MAX_OVERDUB_SLOTS {
            self.clear_overdub(s, retire_tx);
        }
    }

    /// Sample-Exact Instant Doubles (`0-sample` phase delta inside the same callback tick!).
    pub fn clone_instant_double_from(
        &mut self,
        source: &RtDeck,
        retire_tx: &mut rtrb::Producer<RetiredAsset>,
    ) {
        if let Some(old) = self.track.take() {
            let _ = retire_tx.push(RetiredAsset::Track(old));
        }
        self.track = source.track.as_ref().map(Arc::clone);
        self.playhead_pos = source.playhead_pos;
        self.virtual_bg_playhead = source.virtual_bg_playhead;
        self.cue_sample = source.cue_sample;
        self.transport = source.transport;
        self.active_loop = source.active_loop;
        self.saved_loops = source.saved_loops;
        self.hot_cues = source.hot_cues;
        self.vinyl_mode = source.vinyl_mode;
        self.slip_mode = source.slip_mode;
        self.slip_gesture_active = false;
        self.scrub_active = false;
        self.censor_active = false;
        self.inertia_active = false;

        let ratio = source.pitch_processor.tempo_ratio();
        let key_lock = source.pitch_processor.key_lock();
        let st = source.pitch_processor.semitone_shift();
        self.pitch_processor.reset();
        self.pitch_processor.set_tempo_ratio(ratio);
        self.pitch_processor.set_key_lock(key_lock);
        self.pitch_processor.set_semitone_shift(st);
        for s in self.stem_stretchers.iter_mut() {
            s.reset();
            s.set_tempo_ratio(ratio);
            s.set_key_lock(key_lock);
            s.set_semitone_shift(st);
        }
        self.pitch_takeover.set_software(ratio as f32);
        self.jump_declick.reset();
        for dc in &mut self.stem_declick {
            dc.reset();
        }
    }

    // ========================================================================
    // CDJ Transport State Machine Handlers
    // ========================================================================

    pub fn handle_play_toggle(&mut self, shift_override: bool, xf_weight: f32) -> bool {
        match self.transport {
            TransportState::CuePreviewHold => {
                // CDJ Cue-Hold + Play-Tap Interlock Latch!
                self.transport = TransportState::PlayingLatched;
                true
            }
            TransportState::StoppedAtCue | TransportState::PausedAway => {
                if self.vinyl_mode && self.spinup_ms > 1.0 && self.transport == TransportState::PausedAway {
                    self.spinup_total =
                        ((self.spinup_ms * 0.001 * self.sample_rate).round() as usize).max(1);
                    self.spinup_elapsed = 0;
                    self.spinup_v0 = 0.0;
                    self.transport = TransportState::VinylSpinup;
                } else {
                    self.transport = TransportState::PlayingLatched;
                }
                true
            }
            TransportState::PlayingLatched => {
                if self.is_on_air_locked(xf_weight) && !shift_override {
                    self.on_air_rejections = self.on_air_rejections.saturating_add(1);
                    return false;
                }
                if self.vinyl_mode && self.brake_ms > 1.0 {
                    self.brake_total =
                        ((self.brake_ms * 0.001 * self.sample_rate).round() as usize).max(1);
                    self.brake_elapsed = 0;
                    self.brake_v0 = self.pitch_processor.tempo_ratio();
                    self.transport = TransportState::VinylBraking;
                } else {
                    self.capture_declick_tail(4.0);
                    self.transport = TransportState::PausedAway;
                }
                true
            }
            TransportState::VinylBraking => {
                // Mid-brake Play tap smoothly accelerates back to nominal speed!
                let progress = (self.brake_elapsed as f64 / self.brake_total.max(1) as f64).clamp(0.0, 1.0);
                let current_v = self.brake_v0 * (1.0 - progress).powf(1.8);
                self.spinup_total =
                    ((self.spinup_ms.max(40.0) * 0.001 * self.sample_rate).round() as usize).max(1);
                self.spinup_elapsed = 0;
                self.spinup_v0 = current_v;
                self.transport = TransportState::VinylSpinup;
                true
            }
            TransportState::VinylSpinup => {
                self.capture_declick_tail(4.0);
                self.transport = TransportState::PausedAway;
                true
            }
            TransportState::StutterHold | TransportState::CupArmed => {
                self.transport = TransportState::PlayingLatched;
                true
            }
        }
    }

    /// Force-play used by beat-scheduled `AutomationBlock` triggers (`deck_b.transport -> play`).
    pub fn trigger_scheduled_play(&mut self) {
        self.transport = TransportState::PlayingLatched;
    }

    pub fn trigger_scheduled_pause(&mut self) {
        self.capture_declick_tail(4.0);
        self.transport = TransportState::PausedAway;
    }

    pub fn handle_cue_down(
        &mut self,
        shift_override: bool,
        xf_weight: f32,
        global_quantize: bool,
        grid_beats: f32,
    ) -> bool {
        match self.transport {
            TransportState::StoppedAtCue => {
                self.playhead_pos = self.cue_sample as f64;
                self.pitch_processor.invalidate_stretcher();
                self.transport = TransportState::CuePreviewHold;
                true
            }
            TransportState::PausedAway => {
                // Sets NEW cue_sample at current position (with +-50 ms Quantize snap if enabled)
                let raw = self.playhead_pos.round().max(0.0) as u64;
                let snapped = self.quantize_sample(raw, global_quantize, grid_beats, true);
                self.cue_sample = snapped;
                self.playhead_pos = snapped as f64;
                self.pitch_processor.invalidate_stretcher();
                self.transport = TransportState::StoppedAtCue;
                true
            }
            TransportState::PlayingLatched
            | TransportState::VinylBraking
            | TransportState::VinylSpinup => {
                if self.is_on_air_locked(xf_weight) && !shift_override {
                    self.on_air_rejections = self.on_air_rejections.saturating_add(1);
                    return false;
                }
                self.jump_playhead_with_declick(self.cue_sample as f64, 2.0);
                self.transport = TransportState::StoppedAtCue;
                true
            }
            TransportState::CuePreviewHold
            | TransportState::StutterHold
            | TransportState::CupArmed => true,
        }
    }

    pub fn handle_cue_up(&mut self) {
        match self.transport {
            TransportState::CuePreviewHold | TransportState::StutterHold => {
                self.jump_playhead_with_declick(self.cue_sample as f64, 2.0);
                self.transport = TransportState::StoppedAtCue;
            }
            _ => {
                // Note: If PLAYING_LATCHED (via CDJ Cue-hold + Play-tap), releasing Cue keeps playing!
            }
        }
    }

    pub fn handle_stutter_cue_down(&mut self) {
        // Shift + Cue: 2 ms overlap re-trigger from cue_sample without mute gap
        let was_latched = self.transport == TransportState::PlayingLatched;
        self.jump_playhead_with_declick(self.cue_sample as f64, 2.0);
        self.transport = if was_latched {
            TransportState::PlayingLatched
        } else {
            TransportState::StutterHold
        };
    }

    pub fn handle_cup_down(&mut self, shift_override: bool, xf_weight: f32) -> bool {
        if self.is_on_air_locked(xf_weight) && !shift_override {
            self.on_air_rejections = self.on_air_rejections.saturating_add(1);
            return false;
        }
        self.jump_playhead_with_declick(self.cue_sample as f64, 2.0);
        self.transport = TransportState::CupArmed;
        true
    }

    pub fn handle_cup_up(&mut self) {
        if self.transport == TransportState::CupArmed {
            self.playhead_pos = self.cue_sample as f64;
            self.pitch_processor.invalidate_stretcher();
            self.transport = TransportState::PlayingLatched;
        }
    }

    pub fn handle_seek_sample(&mut self, sample: u64, shift_override: bool, xf_weight: f32) -> bool {
        if self.is_on_air_locked(xf_weight) && !shift_override {
            self.on_air_rejections = self.on_air_rejections.saturating_add(1);
            return false;
        }
        self.jump_playhead_with_declick(sample as f64, 2.0);
        true
    }

    // ========================================================================
    // Scrub, Slip, & Censor
    // ========================================================================

    pub fn handle_scrub_start(&mut self, slip_override: bool) {
        self.scrub_was_playing = matches!(
            self.transport,
            TransportState::PlayingLatched
                | TransportState::CuePreviewHold
                | TransportState::VinylSpinup
        );
        self.scrub_active = true;
        self.inertia_active = false;
        self.scrub_slip_override = slip_override;
        self.scrub_target_vel = 0.0;
        self.scrub_smoothed_vel = self.last_instant_rate;
        if self.slip_mode || slip_override {
            self.engage_slip_background();
        }
    }

    pub fn handle_scrub_move(&mut self, velocity: f32) {
        if !self.scrub_active {
            self.handle_scrub_start(false);
        }
        self.scrub_target_vel = (velocity as f64).clamp(-8.0, 8.0);
    }

    pub fn handle_scrub_end(&mut self) {
        if !self.scrub_active {
            return;
        }
        let release_vel = self.scrub_smoothed_vel;
        self.scrub_active = false;

        if self.slip_mode || self.scrub_slip_override {
            self.scrub_slip_override = false;
            self.return_from_slip();
        } else if self.scrub_was_playing && release_vel.abs() > 1.5 {
            // 180 ms exponential platter flick inertia back to r_nominal
            self.inertia_active = true;
            self.inertia_vel = release_vel;
        }
    }

    pub fn handle_censor_down(&mut self) {
        if self.censor_active {
            return;
        }
        self.censor_was_playing = self.transport == TransportState::PlayingLatched;
        self.engage_slip_background();
        self.capture_declick_tail(4.0);
        self.censor_active = true;
        self.pitch_processor.invalidate_stretcher();
    }

    pub fn handle_censor_up(&mut self) {
        if !self.censor_active {
            return;
        }
        self.censor_active = false;
        self.return_from_slip();
        if self.censor_was_playing {
            self.transport = TransportState::PlayingLatched;
        }
    }

    // ========================================================================
    // Looping, Saved Loops, Slip Roll & Beatjump
    // ========================================================================

    pub fn handle_auto_loop(&mut self, beats: f64, global_quantize: bool, grid_beats: f32) {
        let Some(trk) = &self.track else { return };
        let max_len = trk.frames.len() as u64;
        if max_len == 0 {
            return;
        }
        let raw_in = self.playhead_pos.round().max(0.0) as u64;
        let loop_in = self
            .quantize_sample(raw_in, global_quantize, grid_beats, false)
            .min(max_len.saturating_sub(1));
        let len = ((beats.clamp(1.0 / 32.0, 256.0) * self.samples_per_beat_source()).round() as u64)
            .max(self.min_loop_samples());
        let loop_out = (loop_in + len).min(max_len);
        if loop_out > loop_in {
            self.active_loop = Some((loop_in, loop_out));
        }
    }

    pub fn handle_set_loop_bounds(&mut self, loop_in: u64, loop_out: u64) {
        let Some(trk) = &self.track else { return };
        let max_len = trk.frames.len() as u64;
        let min_span = self.min_loop_samples();
        let clamped_in = loop_in.min(max_len.saturating_sub(min_span));
        let clamped_out = loop_out.max(clamped_in + min_span).min(max_len);
        if clamped_out > clamped_in {
            self.active_loop = Some((clamped_in, clamped_out));
        }
    }

    pub fn handle_loop_scale(&mut self, factor: f64) {
        let Some((lin, lout)) = self.active_loop else {
            return;
        };
        let Some(trk) = &self.track else { return };
        let max_len = trk.frames.len() as u64;
        let old_len = lout.saturating_sub(lin);
        if old_len == 0 {
            return;
        }

        if factor < 1.0 {
            // Phase-preserving /2 halve: wrap playhead immediately if in second half!
            let new_len = (old_len / 2).max(self.min_loop_samples());
            let new_out = (lin + new_len).min(max_len);
            self.active_loop = Some((lin, new_out));
            if self.playhead_pos >= (new_out as f64) {
                let wrapped = lin as f64 + ((self.playhead_pos - lin as f64) % (new_len as f64));
                self.jump_playhead_with_declick(wrapped, 3.0);
            }
        } else {
            let new_len = (old_len.saturating_mul(2)).max(self.min_loop_samples());
            let new_out = (lin + new_len).min(max_len);
            self.active_loop = Some((lin, new_out));
        }
    }

    pub fn handle_loop_move(&mut self, beats: f64) {
        let Some((lin, lout)) = self.active_loop else {
            return;
        };
        let Some(trk) = &self.track else { return };
        let max_len = trk.frames.len() as i64;
        let len = (lout - lin) as i64;
        let delta = (beats * self.samples_per_beat_source()).round() as i64;
        let new_in = ((lin as i64) + delta).clamp(0, (max_len - len).max(0));
        let new_out = new_in + len;
        let actual_delta = new_in - (lin as i64);
        self.active_loop = Some((new_in as u64, new_out as u64));
        let new_playhead = (self.playhead_pos + (actual_delta as f64)).clamp(new_in as f64, new_out as f64);
        self.jump_playhead_with_declick(new_playhead, 3.0);
    }

    pub fn handle_slip_roll_down(&mut self, beats: f64, global_quantize: bool, grid_beats: f32) {
        if !self.slip_roll_active {
            self.pre_roll_loop = self.active_loop;
            self.slip_roll_active = true;
            self.engage_slip_background();
        }
        self.handle_auto_loop(beats.clamp(1.0 / 16.0, 4.0), global_quantize, grid_beats);
    }

    pub fn handle_slip_roll_up(&mut self) {
        if !self.slip_roll_active {
            return;
        }
        self.slip_roll_active = false;
        self.active_loop = self.pre_roll_loop.take();
        self.return_from_slip();
    }

    pub fn handle_beatjump(&mut self, beats: f64) {
        if self.active_loop.is_some() && beats.abs() >= 1.0 {
            self.handle_loop_move(beats);
            return;
        }
        let delta = beats * self.samples_per_beat_source();
        let target = self.playhead_pos + delta;
        self.jump_playhead_with_declick(target, 3.0);
    }

    pub fn handle_hot_cue(&mut self, index: u8, shift_clear: bool, global_quantize: bool, grid_beats: f32) {
        let slot = (index as usize).min(7);
        if shift_clear {
            self.hot_cues[slot] = None;
            return;
        }
        match self.hot_cues[slot] {
            None => {
                let raw = self.playhead_pos.round().max(0.0) as u64;
                let snapped = self.quantize_sample(raw, global_quantize, grid_beats, true);
                self.hot_cues[slot] = Some(snapped);
            }
            Some(target_sample) => {
                // 2 ms equal-power de-click jump & play
                self.jump_playhead_with_declick(target_sample as f64, 2.0);
                self.transport = TransportState::PlayingLatched;
            }
        }
    }

    pub fn exit_slip_and_traps_on_panic(&mut self) {
        self.censor_active = false;
        self.scrub_active = false;
        self.inertia_active = false;
        if self.slip_roll_active {
            self.slip_roll_active = false;
            self.active_loop = self.pre_roll_loop.take();
        }
        self.slip_gesture_active = false;
    }

    pub fn set_stem_gain(&mut self, stem: StemKind, gain: f32, ramp_frames: usize) {
        self.stem_gains[stem as usize].set_target(gain.clamp(0.0, 1.0), ramp_frames);
    }

    pub fn set_eq_band(&mut self, band: EqBand, db: f32, ramp_frames: usize) {
        match band {
            EqBand::Low => self.eq.set_low_db(db, ramp_frames),
            EqBand::Mid => self.eq.set_mid_db(db, ramp_frames),
            EqBand::High => self.eq.set_high_db(db, ramp_frames),
        }
    }

    // ========================================================================
    // Audio Block Rendering (Zero Allocations)
    // ========================================================================

    /// Renders `frames` (`<= MAX_RT_BLOCK_FRAMES`) of post-EQ/post-Filter/post-Trim stereo audio,
    /// returning `(post_fader_slice, pre_fader_pfl_slice)` via internal scratch or writing into
    /// `post_fader_out` and `pfl_out`.
    pub fn render_block(
        &mut self,
        frames: usize,
        post_fader_out: &mut [[f32; 2]],
        pfl_out: &mut [[f32; 2]],
    ) {
        let n = frames
            .min(MAX_RT_BLOCK_FRAMES)
            .min(post_fader_out.len())
            .min(pfl_out.len());
        if n == 0 {
            return;
        }

        let Some(track_arc) = self.track.as_ref().map(Arc::clone) else {
            for i in 0..n {
                post_fader_out[i] = [0.0, 0.0];
                pfl_out[i] = [0.0, 0.0];
            }
            self.last_peak_dbfs = -120.0;
            self.last_rms_dbfs = -120.0;
            return;
        };

        let pcm = &track_arc.frames;
        let autogain = track_arc.autogain_linear;
        let nominal_rate = self.pitch_processor.tempo_ratio();

        // Advance Virtual Background Playhead monotonically if any Slip gesture is active
        if self.slip_gesture_active {
            let mut bg = self.virtual_bg_playhead + (n as f64) * nominal_rate;
            if let Some((lin, lout)) = self.pre_roll_loop.or(self.active_loop) {
                if lout > lin && bg >= (lout as f64) {
                    let len = (lout - lin) as f64;
                    bg = (lin as f64) + ((bg - (lin as f64)) % len);
                }
            }
            self.virtual_bg_playhead = bg.clamp(0.0, pcm.len() as f64);
        }

        // Determine instantaneous playback velocity & whether stretcher vocoder can run
        let (instant_rate, allow_stretcher) = if self.censor_active {
            (-nominal_rate, false)
        } else if self.scrub_active {
            for _ in 0..n {
                self.scrub_smoothed_vel +=
                    self.scrub_lpf_alpha * (self.scrub_target_vel - self.scrub_smoothed_vel);
            }
            (self.scrub_smoothed_vel, false)
        } else if self.inertia_active {
            for _ in 0..n {
                self.inertia_vel = nominal_rate
                    + (self.inertia_vel - nominal_rate) * self.inertia_decay_coeff;
            }
            if (self.inertia_vel - nominal_rate).abs() < 1e-3 {
                self.inertia_active = false;
                (nominal_rate, true)
            } else {
                (self.inertia_vel, false)
            }
        } else {
            match self.transport {
                TransportState::StoppedAtCue
                | TransportState::PausedAway
                | TransportState::CupArmed => (0.0, false),
                TransportState::PlayingLatched
                | TransportState::CuePreviewHold
                | TransportState::StutterHold => (nominal_rate, true),
                TransportState::VinylBraking => {
                    let mid_sample = self.brake_elapsed + (n / 2);
                    let progress =
                        (mid_sample as f64 / self.brake_total.max(1) as f64).clamp(0.0, 1.0);
                    let v = self.brake_v0 * (1.0 - progress).powf(1.8);
                    self.brake_elapsed += n;
                    if self.brake_elapsed >= self.brake_total {
                        self.transport = TransportState::PausedAway;
                    }
                    (v, false)
                }
                TransportState::VinylSpinup => {
                    let mid_sample = self.spinup_elapsed + (n / 2);
                    let progress =
                        (mid_sample as f64 / self.spinup_total.max(1) as f64).clamp(0.0, 1.0);
                    let v = self.spinup_v0 + (nominal_rate - self.spinup_v0) * progress;
                    self.spinup_elapsed += n;
                    if self.spinup_elapsed >= self.spinup_total {
                        self.transport = TransportState::PlayingLatched;
                    }
                    (v, false)
                }
            }
        };

        self.last_instant_rate = instant_rate;

        // Check active saved loops (`auto_engage == true`) when no loop is currently active
        if self.active_loop.is_none() && instant_rate > 0.0 {
            let next_est = self.playhead_pos + (n as f64) * instant_rate;
            for slot in &self.saved_loops {
                if slot.defined
                    && slot.auto_engage
                    && slot.loop_out > slot.loop_in
                    && self.playhead_pos <= (slot.loop_in as f64)
                    && next_est >= (slot.loop_in as f64)
                {
                    self.active_loop = Some((slot.loop_in, slot.loop_out));
                    break;
                }
            }
        }

        let has_discrete_stems = track_arc.discrete_stems.is_some();
        if has_discrete_stems {
            let tr = self.pitch_processor.tempo_ratio();
            let kl = self.pitch_processor.key_lock();
            let sh = self.pitch_processor.semitone_shift();
            for st in self.stem_stretchers.iter_mut() {
                st.set_tempo_ratio(tr);
                st.set_key_lock(kl);
                st.set_semitone_shift(sh);
            }
        }

        // Render raw stretched/varispeed deck audio, handling 3 ms equal-power loop wraps cleanly!
        let mut produced = 0_usize;
        while produced < n {
            let rem = n - produced;
            if let Some((lin, lout)) = self.active_loop {
                if instant_rate > 0.0 && lout > lin {
                    let dist_to_out = (lout as f64) - self.playhead_pos;
                    if dist_to_out <= 0.0 {
                        // Capture 3 ms post-loop_out tail and wrap to loop_in!
                        let wrap_frames = ms_to_frames(3.0, self.sample_rate);
                        if let Some(stems) = &track_arc.discrete_stems {
                            for s in 0..4 {
                                let mut tail_pos = self.playhead_pos;
                                for k in 0..wrap_frames {
                                    self.scratch.tail_buf[k] =
                                        sample_cubic_hermite_stereo(&stems[s], tail_pos);
                                    tail_pos += instant_rate;
                                }
                                self.stem_declick[s].arm(&self.scratch.tail_buf[..wrap_frames]);
                            }
                        } else {
                            let mut tail_pos = self.playhead_pos;
                            for k in 0..wrap_frames {
                                self.scratch.tail_buf[k] =
                                    sample_cubic_hermite_stereo(pcm, tail_pos);
                                tail_pos += instant_rate;
                            }
                            self.jump_declick.arm(&self.scratch.tail_buf[..wrap_frames]);
                        }
                        let loop_len = (lout - lin) as f64;
                        self.playhead_pos =
                            (lin as f64) + ((self.playhead_pos - (lin as f64)).rem_euclid(loop_len));
                    } else {
                        let frames_until_wrap =
                            ((dist_to_out / instant_rate).ceil() as usize).max(1);
                        let chunk = rem.min(frames_until_wrap);
                        let sub_start_ph = self.playhead_pos;
                        for k in 0..chunk {
                            self.scratch.overdub_ph_buf[produced + k] =
                                sub_start_ph + (k as f64) * instant_rate;
                        }
                        if let Some(stems) = &track_arc.discrete_stems {
                            let mut next_ph = self.playhead_pos;
                            for s in 0..4 {
                                let mut ph_s = self.playhead_pos;
                                self.stem_stretchers[s].render_block(
                                    &stems[s],
                                    &mut ph_s,
                                    instant_rate,
                                    allow_stretcher,
                                    &mut self.scratch.stem_sub[s][..chunk],
                                );
                                self.stem_declick[s]
                                    .process_block(&mut self.scratch.stem_sub[s][..chunk]);
                                self.scratch.stem_block[s][produced..produced + chunk]
                                    .copy_from_slice(&self.scratch.stem_sub[s][..chunk]);
                                if s == 0 {
                                    next_ph = ph_s;
                                }
                            }
                            self.playhead_pos = next_ph;
                        } else {
                            let mut ph = self.playhead_pos;
                            self.pitch_processor.render_block(
                                pcm,
                                &mut ph,
                                instant_rate,
                                allow_stretcher,
                                &mut self.scratch.sub_buf[..chunk],
                            );
                            self.playhead_pos = ph;
                            self.jump_declick
                                .process_block(&mut self.scratch.sub_buf[..chunk]);
                            self.scratch.block_buf[produced..produced + chunk]
                                .copy_from_slice(&self.scratch.sub_buf[..chunk]);
                        }
                        produced += chunk;
                        continue;
                    }
                }
            }

            let rem_start_ph = self.playhead_pos;
            for k in 0..rem {
                self.scratch.overdub_ph_buf[produced + k] =
                    rem_start_ph + (k as f64) * instant_rate;
            }
            if let Some(stems) = &track_arc.discrete_stems {
                let mut next_ph = self.playhead_pos;
                for s in 0..4 {
                    let mut ph_s = self.playhead_pos;
                    self.stem_stretchers[s].render_block(
                        &stems[s],
                        &mut ph_s,
                        instant_rate,
                        allow_stretcher,
                        &mut self.scratch.stem_sub[s][..rem],
                    );
                    self.stem_declick[s]
                        .process_block(&mut self.scratch.stem_sub[s][..rem]);
                    self.scratch.stem_block[s][produced..produced + rem]
                        .copy_from_slice(&self.scratch.stem_sub[s][..rem]);
                    if s == 0 {
                        next_ph = ph_s;
                    }
                }
                self.playhead_pos = next_ph;
            } else {
                let mut ph = self.playhead_pos;
                self.pitch_processor.render_block(
                    pcm,
                    &mut ph,
                    instant_rate,
                    allow_stretcher,
                    &mut self.scratch.sub_buf[..rem],
                );
                self.playhead_pos = ph;
                self.jump_declick
                    .process_block(&mut self.scratch.sub_buf[..rem]);
                self.scratch.block_buf[produced..produced + rem]
                    .copy_from_slice(&self.scratch.sub_buf[..rem]);
            }
            produced += rem;
        }

        // Clamp playhead at end-of-track if forward non-looping playback runs out
        if self.active_loop.is_none() && self.playhead_pos >= (pcm.len() as f64) && instant_rate > 0.0
        {
            self.playhead_pos = pcm.len() as f64;
            if self.transport == TransportState::PlayingLatched {
                self.transport = TransportState::PausedAway;
            }
        } else if self.playhead_pos < 0.0 {
            self.playhead_pos = 0.0;
        }

        // Render sub-sample phase-locked overdub stems (0 heap allocs; vocal-pocket carve on guitars)
        for slot_item in &mut self.scratch.overdub_mix_buf[..n] {
            *slot_item = [0.0, 0.0];
        }
        if instant_rate.abs() > 1e-9 {
            for ov in &mut self.overdub_slots {
                if ov.muted {
                    ov.was_active = false;
                    continue;
                }
                let Some(ref ov_frames) = ov.frames else {
                    ov.was_active = false;
                    continue;
                };
                if ov_frames.len() < 2 {
                    ov.was_active = false;
                    continue;
                }
                let max_rel = (ov_frames.len() as f64) - 1.0;
                let start_s = ov.start_sample as f64;
                let gain = ov.gain;
                let carve = ov.vocal_pocket_carve;
                for i in 0..n {
                    let rel = self.scratch.overdub_ph_buf[i] - start_s;
                    if rel >= 0.0 && rel < max_rel {
                        if !ov.was_active {
                            ov.pocket_mid_biquad.reset_state();
                            ov.was_active = true;
                        }
                        let mut s_frame = sample_cubic_hermite_stereo(ov_frames, rel);
                        if carve {
                            let mid = 0.5 * ((s_frame[0] as f64) + (s_frame[1] as f64));
                            let side = 0.5 * ((s_frame[0] as f64) - (s_frame[1] as f64));
                            let mid_carved = ov.pocket_mid_biquad.process_stereo([mid, 0.0])[0];
                            s_frame = [(mid_carved + side) as f32, (mid_carved - side) as f32];
                        }
                        self.scratch.overdub_mix_buf[i][0] += s_frame[0] * gain;
                        self.scratch.overdub_mix_buf[i][1] += s_frame[1] * gain;
                    } else {
                        ov.was_active = false;
                    }
                }
            }
        }

        // Apply Discrete Stems OR Real 4-Stem Isolator + AutoGain + Overdubs + Trim + LR4 Isolator + Bipolar Filter + Fader + Dub Echo
        let eff_bpm = self.effective_bpm();
        let mut peak = 0.0_f32;
        let mut sq_sum = 0.0_f64;
        for i in 0..n {
            let trim_lin = self.trim_ramp.next_value() * autogain;
            let g_drums = self.stem_gains[0].next_value();
            let g_bass = self.stem_gains[1].next_value();
            let g_vocals = self.stem_gains[2].next_value();
            let g_other = self.stem_gains[3].next_value();
            let fx_send = self.fx_dub_echo_send.next_value();

            let stem_mix = if has_discrete_stems {
                let sd = self.scratch.stem_block[0][i];
                let sb = self.scratch.stem_block[1][i];
                let sv = self.scratch.stem_block[2][i];
                let so = self.scratch.stem_block[3][i];
                [
                    sd[0] * g_drums + sb[0] * g_bass + sv[0] * g_vocals + so[0] * g_other,
                    sd[1] * g_drums + sb[1] * g_bass + sv[1] * g_vocals + so[1] * g_other,
                ]
            } else {
                let raw = self.scratch.block_buf[i];
                self.stem_isolator
                    .process_frame(raw, [g_drums, g_bass, g_vocals, g_other])
            };
            let ov = self.scratch.overdub_mix_buf[i];
            let pre_eq = [stem_mix[0] * trim_lin + ov[0], stem_mix[1] * trim_lin + ov[1]];
            let post_eq = self.eq.process_frame(pre_eq);
            let post_flt = self.filter.process_frame(post_eq);

            pfl_out[i] = if self.pfl_cue { post_flt } else { [0.0, 0.0] };

            let fader = self.fader_ramp.next_value();
            let post_fader_dry = [post_flt[0] * fader, post_flt[1] * fader];
            let post_fader = self
                .dub_echo
                .process_frame(post_fader_dry, fx_send, eff_bpm);
            post_fader_out[i] = post_fader;

            peak = peak.max(post_fader[0].abs()).max(post_fader[1].abs());
            sq_sum += (post_fader[0] as f64) * (post_fader[0] as f64)
                + (post_fader[1] as f64) * (post_fader[1] as f64);
        }

        self.last_rendered_frame = post_fader_out[n - 1];
        self.last_peak_dbfs = if peak <= 1e-9 {
            -120.0
        } else {
            20.0 * peak.log10()
        };
        let rms = (sq_sum / ((2 * n) as f64)).sqrt() as f32;
        self.last_rms_dbfs = if rms <= 1e-9 {
            -120.0
        } else {
            20.0 * rms.log10()
        };
    }

    pub fn build_telemetry(
        &self,
        xf_side_weight: f32,
        master_beat_pos: Option<(f64, f64)>,
    ) -> DeckTelemetry {
        let (loaded, track_id, duration_sec, integrated_lufs) = match &self.track {
            Some(t) => (
                true,
                t.track_id,
                (t.frames.len() as f64) / (self.sample_rate as f64),
                t.integrated_lufs,
            ),
            None => (false, 0, 0.0, -70.0),
        };

        let position_sec = (self.playhead_pos / (self.sample_rate as f64)).max(0.0);
        let remaining_sec = (duration_sec - position_sec).max(0.0);

        let track_end_warning = if !loaded || self.active_loop.is_some() {
            TrackEndWarning::None
        } else if remaining_sec > 0.0 && remaining_sec < 10.0 {
            TrackEndWarning::Red10s
        } else if remaining_sec > 0.0 && remaining_sec < 30.0 {
            TrackEndWarning::Amber30s
        } else {
            TrackEndWarning::None
        };

        let beat_pos = self.current_beat_index();
        let total_whole_beats = beat_pos.floor().max(0.0) as u32;
        let bar = (total_whole_beats / 4) + 1;
        let beat_in_bar = ((total_whole_beats % 4) + 1) as u8;

        // Compute +-50 ms phase alignment delta relative to Master deck
        let phase_offset_ms = if let Some((m_beat_pos, m_bpm)) = master_beat_pos {
            let my_frac = beat_pos.rem_euclid(1.0);
            let m_frac = m_beat_pos.rem_euclid(1.0);
            let mut diff_beats = my_frac - m_frac;
            if diff_beats > 0.5 {
                diff_beats -= 1.0;
            } else if diff_beats < -0.5 {
                diff_beats += 1.0;
            }
            let ms_per_beat = 60_000.0 / m_bpm.max(30.0);
            (diff_beats * ms_per_beat).clamp(-50.0, 50.0) as f32
        } else {
            0.0
        };

        let (eq_low_db, eq_mid_db, eq_high_db) = self.eq.gains_db();
        let audible = self.audible_weight(xf_side_weight);
        let sr_f64 = (self.sample_rate as f64).max(8000.0);
        let deck_moving = self.last_instant_rate.abs() > 1e-9
            || matches!(
                self.transport,
                TransportState::PlayingLatched
                    | TransportState::CuePreviewHold
                    | TransportState::StutterHold
            );
        let overdubs: [OverdubSlotTelemetry; MAX_OVERDUB_SLOTS] = std::array::from_fn(|s| {
            let slot = &self.overdub_slots[s];
            let (ov_loaded, dur_sec, in_region) = match &slot.frames {
                Some(frames) => {
                    let len = frames.len() as f64;
                    let start_s = slot.start_sample as f64;
                    let active_reg = self.playhead_pos >= start_s
                        && self.playhead_pos < start_s + (len - 1.0).max(0.0);
                    (true, len / sr_f64, active_reg)
                }
                None => (false, 0.0, false),
            };
            OverdubSlotTelemetry {
                slot: s as u8,
                loaded: ov_loaded,
                start_sec: (slot.start_sample as f64) / sr_f64,
                duration_sec: dur_sec,
                gain: slot.gain,
                muted: slot.muted,
                active_now: ov_loaded && !slot.muted && deck_moving && in_region,
            }
        });

        DeckTelemetry {
            deck: self.id,
            loaded,
            track_id,
            transport: self.transport,
            playhead_sample: self.playhead_pos,
            position_sec,
            duration_sec,
            remaining_sec,
            slip_active: self.slip_mode || self.slip_gesture_active,
            virtual_bg_playhead_sample: if self.slip_gesture_active {
                self.virtual_bg_playhead
            } else {
                self.playhead_pos
            },
            censor_active: self.censor_active,
            scrub_active: self.scrub_active,
            vinyl_mode: self.vinyl_mode,
            original_bpm: self.original_bpm(),
            effective_bpm: self.effective_bpm(),
            pitch_ratio: self.pitch_processor.tempo_ratio(),
            instant_rate: self.last_instant_rate,
            key_lock: self.pitch_processor.key_lock(),
            semitone_shift: self.pitch_processor.semitone_shift(),
            beat_pos,
            bar,
            beat_in_bar,
            phase_offset_ms,
            cue_sample: self.cue_sample,
            quantize_mode: self.quantize_mode,
            sync_mode: self.sync_mode,
            active_loop: self.active_loop.map(|(a, b)| [a, b]),
            channel_fader: self.fader_ramp.current(),
            audible_weight: audible,
            on_air_locked: self.is_on_air_locked(xf_side_weight),
            on_air_rejections: self.on_air_rejections,
            eq_low_db,
            eq_mid_db,
            eq_high_db,
            filter_norm: self.filter.current_norm(),
            pfl_cue: self.pfl_cue,
            pitch_pickup_locked: self.pitch_takeover.locked,
            pitch_pickup_delta: self.pitch_takeover.delta(),
            fader_pickup_locked: self.fader_takeover.locked,
            fader_pickup_delta: self.fader_takeover.delta(),
            peak_dbfs: self.last_peak_dbfs,
            rms_dbfs: self.last_rms_dbfs,
            integrated_lufs,
            track_end_warning,
            overdubs,
        }
    }
}
