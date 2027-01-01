// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use opendj_dsp::automation::{
    compute_intra_buffer_offset, interpolate_envelope_value, AutomationBlock, CompiledPreAction,
    DeckIndex, DiscreteTransportOp, HumanOverrideBitmask, ParamLane, TxStatus,
    MAX_STAGED_TRANSACTIONS,
};
use opendj_dsp::clash_carve::{AutoCarveStatus, CrossDeckAutoCarver};
use opendj_dsp::crossfader::{CrossfaderState, CrossfaderSide};
use opendj_dsp::declick::ms_to_frames;
use opendj_dsp::limiter::MasterSummingBus;
use opendj_dsp::lufs::RealtimeLoudnessMeter;
use opendj_dsp::master_bus::MasterBusProcessor;
use opendj_dsp::routing::SplitCueMatrix;
use opendj_dsp::shared_room_bus::{SharedRoomBus, MAX_ROOM_DECKS};

use crate::commands::{
    AudioBackendMode, EqBand, RtCommand, RtEvent, SavedLoopSlot, StemKind, SyncMode,
    TelemetryFrame, TransportState,
};
use crate::deck::{RtDeck, SoftTakeoverTracker, MAX_RT_BLOCK_FRAMES};
use crate::track::{LoadedDeckAsset, LoadedOverdubAsset, RetiredAsset};

pub const TIMING_RING_LEN: usize = 4096;

/// Lock-free atomic snapshot shared with UI / `napi-rs` for instant 0-syscall polling at any rate.
pub struct SharedAtomicTelemetry {
    pub sample_clock: AtomicU64,
    pub callbacks_executed: AtomicU64,
    pub xruns: AtomicU64,
    pub last_callback_us: AtomicU32,
    pub max_callback_us: AtomicU32,
    pub deck_playhead_bits: [AtomicU64; 4],
    pub deck_virtual_playhead_bits: [AtomicU64; 4],
    pub deck_beat_bits: [AtomicU64; 4],
    pub master_bpm_bits: AtomicU32,
    pub master_peak_dbfs_bits: AtomicU32,
    pub master_dbtp_bits: AtomicU32,
    pub manual_override_active: AtomicBool,
    pub timing_ring_us: Box<[AtomicU32]>,
    pub timing_write_idx: AtomicU64,
}

impl Default for SharedAtomicTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedAtomicTelemetry {
    pub fn new() -> Self {
        Self {
            sample_clock: AtomicU64::new(0),
            callbacks_executed: AtomicU64::new(0),
            xruns: AtomicU64::new(0),
            last_callback_us: AtomicU32::new(0),
            max_callback_us: AtomicU32::new(0),
            deck_playhead_bits: std::array::from_fn(|_| AtomicU64::new(0.0_f64.to_bits())),
            deck_virtual_playhead_bits: std::array::from_fn(|_| AtomicU64::new(0.0_f64.to_bits())),
            deck_beat_bits: std::array::from_fn(|_| AtomicU64::new(0.0_f64.to_bits())),
            master_bpm_bits: AtomicU32::new(120.0_f32.to_bits()),
            master_peak_dbfs_bits: AtomicU32::new((-120.0_f32).to_bits()),
            master_dbtp_bits: AtomicU32::new((-120.0_f32).to_bits()),
            manual_override_active: AtomicBool::new(false),
            timing_ring_us: (0..TIMING_RING_LEN)
                .map(|_| AtomicU32::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            timing_write_idx: AtomicU64::new(0),
        }
    }

    pub fn record_callback_us(&self, us: u32, budget_us: u32) {
        self.last_callback_us.store(us, Ordering::Relaxed);
        self.max_callback_us.fetch_max(us, Ordering::Relaxed);
        if us > budget_us {
            self.xruns.fetch_add(1, Ordering::Relaxed);
        }
        let idx = (self.timing_write_idx.fetch_add(1, Ordering::Relaxed) as usize) % TIMING_RING_LEN;
        self.timing_ring_us[idx].store(us, Ordering::Relaxed);
    }

    /// Computes `(p50_us, p99_us, max_us)` over the most recent 4096 callbacks on Thread 3/4.
    pub fn compute_latency_percentiles(&self) -> (u32, u32, u32) {
        let total = self.timing_write_idx.load(Ordering::Acquire) as usize;
        let count = total.min(TIMING_RING_LEN);
        if count == 0 {
            return (0, 0, 0);
        }
        let mut samples = Vec::with_capacity(count);
        for i in 0..count {
            samples.push(self.timing_ring_us[i].load(Ordering::Relaxed));
        }
        samples.sort_unstable();
        let p50 = samples[(count * 50 / 100).min(count - 1)];
        let p99 = samples[(count * 99 / 100).min(count - 1)];
        let max_us = self.max_callback_us.load(Ordering::Relaxed);
        (p50, p99, max_us)
    }

    pub fn current_deck_beats(&self) -> [f64; 4] {
        [
            f64::from_bits(self.deck_beat_bits[0].load(Ordering::Relaxed)),
            f64::from_bits(self.deck_beat_bits[1].load(Ordering::Relaxed)),
            f64::from_bits(self.deck_beat_bits[2].load(Ordering::Relaxed)),
            f64::from_bits(self.deck_beat_bits[3].load(Ordering::Relaxed)),
        ]
    }
}

struct RtMixScratch {
    deck_post: [Box<[[f32; 2]]>; 4],
    deck_pfl: [Box<[[f32; 2]]>; 4],
    deck_weighted: [Box<[[f32; 2]]>; 4],
    /// Immutable snapshot of each deck's post output captured BEFORE unmasker
    /// application. Serves as the sidechain reference for the paired deck's
    /// dynamic unmasker so mutations on `deck_post` do not race the sidechain
    /// read. Zero-alloc: pre-sized to `MAX_RT_BLOCK_FRAMES` at construction.
    deck_pre_unmask: [Box<[[f32; 2]]>; 4],
    /// Shared Room Convolution Bus wet output accumulator (`process_accum` output).
    room_wet_buf: Box<[[f32; 2]]>,
    /// Master-chain stereo working buffer: holds `[crossfader-mixed dry + room wet]`
    /// before `MasterBusProcessor::process_in_place` runs its glue/FM/limiter chain.
    master_mix_buf: Box<[[f32; 2]]>,
    /// Per-frame cached PFL sum (f64) carried across the master-chain pre-pass
    /// into the Split-Cue routing pass; keeps the hot loop stack-small and
    /// avoids a second PFL summation pass.
    pfl_cache_buf: Box<[[f64; 2]]>,
}

/// Thread 1: Hard-Real-Time Audio Engine Callback Processor.
/// Enforces **0 heap allocations**, **0 mutex locks**, and **0 syscalls** inside `process_block_no_timer`!
pub struct RtEngineCore {
    pub sample_rate: u32,
    pub buffer_frames: u32,
    pub backend_mode: AudioBackendMode,
    pub sample_clock: u64,
    pub callbacks_executed: u64,

    pub decks: Box<[RtDeck]>,
    pub master_deck: Option<DeckIndex>,
    master_quiet_frames: usize,

    pub global_quantize: bool,
    pub quantize_grid_beats: f32,

    pub crossfader: CrossfaderState,
    pub crossfader_takeover: SoftTakeoverTracker,
    pub split_cue: SplitCueMatrix,
    pub auto_carver: CrossDeckAutoCarver,
    pub last_auto_carve_status: AutoCarveStatus,
    pub master_bus: MasterSummingBus,
    pub master_lufs_meter: RealtimeLoudnessMeter,
    pub shared_room_bus: SharedRoomBus,
    pub master_bus_processor: MasterBusProcessor,

    // Pre-allocated fixed pool of Armed/Executing AutomationBlocks
    pub active_automations: Box<[Option<AutomationBlock>]>,
    pub human_override: Arc<HumanOverrideBitmask>,
    pub manual_override_active: bool,

    // Human target values for 5 ms click-free yield crossfade
    human_fader_targets: [f32; 4],
    human_eq_targets: [[f32; 3]; 4],
    human_filter_targets: [f32; 4],
    human_pitch_targets: [f64; 4],
    human_stem_targets: [[f32; 4]; 4],
    human_crossfader_target: f32,

    // Wait-free SPSC queues
    pub cmd_rx: rtrb::Consumer<RtCommand>,
    pub automation_rx: rtrb::Consumer<AutomationBlock>,
    pub track_handoff_rx: rtrb::Consumer<LoadedDeckAsset>,
    pub overdub_handoff_rx: rtrb::Consumer<LoadedOverdubAsset>,
    pub deck_stream_rx: [rtrb::Consumer<[f32; 2]>; 4],
    pub retire_tx: rtrb::Producer<RetiredAsset>,
    pub telemetry_tx: rtrb::Producer<TelemetryFrame>,
    pub event_tx: rtrb::Producer<RtEvent>,
    pub visual_tap_tx: rtrb::Producer<[f32; 2]>,
    pub rec_tx: rtrb::Producer<[f32; 2]>,
    pub recording_active: Arc<AtomicBool>,

    pub shared_atomics: Arc<SharedAtomicTelemetry>,
    telemetry_accum_samples: usize,
    telemetry_period_samples: usize,
    scratch: RtMixScratch,
    last_master_peak_dbfs: f32,
    last_master_rms_dbfs: f32,
    // E5 MasterBusProcessor per-block telemetry (captured each callback from
    // `process_in_place` return value, consumed by publish/snapshot telemetry).
    last_master_bus_true_peak_dbtp: f32,
    last_master_bus_limiter_gr_db: f32,
    last_master_bus_glue_gr_db: f32,
}

impl RtEngineCore {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        sample_rate: u32,
        buffer_frames: u32,
        backend_mode: AudioBackendMode,
        human_override: Arc<HumanOverrideBitmask>,
        shared_atomics: Arc<SharedAtomicTelemetry>,
        cmd_rx: rtrb::Consumer<RtCommand>,
        automation_rx: rtrb::Consumer<AutomationBlock>,
        track_handoff_rx: rtrb::Consumer<LoadedDeckAsset>,
        overdub_handoff_rx: rtrb::Consumer<LoadedOverdubAsset>,
        deck_stream_rx: [rtrb::Consumer<[f32; 2]>; 4],
        retire_tx: rtrb::Producer<RetiredAsset>,
        telemetry_tx: rtrb::Producer<TelemetryFrame>,
        event_tx: rtrb::Producer<RtEvent>,
        visual_tap_tx: rtrb::Producer<[f32; 2]>,
        rec_tx: rtrb::Producer<[f32; 2]>,
        recording_active: Arc<AtomicBool>,
    ) -> Box<Self> {
        let sr = sample_rate.max(8000) as f32;
        let telemetry_period = ((sample_rate / 120) as usize).max(128); // ~120 Hz telemetry emission

        Box::new(Self {
            sample_rate,
            buffer_frames,
            backend_mode,
            sample_clock: 0,
            callbacks_executed: 0,
            decks: DeckIndex::ALL
                .into_iter()
                .map(|d| RtDeck::new(d, sr))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            master_deck: Some(DeckIndex::DeckA),
            master_quiet_frames: 0,
            global_quantize: true,
            quantize_grid_beats: 1.0,
            crossfader: CrossfaderState::default(),
            crossfader_takeover: SoftTakeoverTracker::new(0.0),
            split_cue: SplitCueMatrix::default(),
            auto_carver: CrossDeckAutoCarver::new(sr),
            last_auto_carve_status: AutoCarveStatus::default(),
            master_bus: MasterSummingBus::new(sr),
            master_lufs_meter: RealtimeLoudnessMeter::new(sr),
            // SharedRoomBus pre-computes a 1.15 s studio IR + partitioned FFT
            // kernels at construction — one-time cost on the control thread
            // during engine construction; the hot-path `process_accum` is
            // zero-alloc.
            shared_room_bus: SharedRoomBus::new(sr),
            master_bus_processor: {
                // Default -14 dB glue threshold would compress idle single-deck
                // playback by -3..-6 dB every callback. Start at 0 dB (unity);
                // E7 transition choreography drives this via the
                // `mixer.master_glue_threshold_db` automation lane.
                let mut p = MasterBusProcessor::new(sr);
                p.set_glue_threshold_db(0.0);
                p
            },
            active_automations: vec![None; MAX_STAGED_TRANSACTIONS].into_boxed_slice(),
            human_override,
            manual_override_active: false,
            human_fader_targets: [1.0; 4],
            human_eq_targets: [[0.0; 3]; 4],
            human_filter_targets: [0.0; 4],
            human_pitch_targets: [1.0; 4],
            human_stem_targets: [[1.0; 4]; 4],
            human_crossfader_target: 0.0,
            cmd_rx,
            automation_rx,
            track_handoff_rx,
            overdub_handoff_rx,
            deck_stream_rx,
            retire_tx,
            telemetry_tx,
            event_tx,
            visual_tap_tx,
            rec_tx,
            recording_active,
            shared_atomics,
            telemetry_accum_samples: 0,
            telemetry_period_samples: telemetry_period,
            scratch: RtMixScratch {
                deck_post: std::array::from_fn(|_| {
                    vec![[0.0; 2]; MAX_RT_BLOCK_FRAMES].into_boxed_slice()
                }),
                deck_pfl: std::array::from_fn(|_| {
                    vec![[0.0; 2]; MAX_RT_BLOCK_FRAMES].into_boxed_slice()
                }),
                deck_weighted: std::array::from_fn(|_| {
                    vec![[0.0; 2]; MAX_RT_BLOCK_FRAMES].into_boxed_slice()
                }),
                deck_pre_unmask: std::array::from_fn(|_| {
                    vec![[0.0; 2]; MAX_RT_BLOCK_FRAMES].into_boxed_slice()
                }),
                room_wet_buf: vec![[0.0; 2]; MAX_RT_BLOCK_FRAMES].into_boxed_slice(),
                master_mix_buf: vec![[0.0; 2]; MAX_RT_BLOCK_FRAMES].into_boxed_slice(),
                pfl_cache_buf: vec![[0.0_f64; 2]; MAX_RT_BLOCK_FRAMES].into_boxed_slice(),
            },
            last_master_peak_dbfs: -120.0,
            last_master_rms_dbfs: -120.0,
            last_master_bus_true_peak_dbtp: -120.0,
            last_master_bus_limiter_gr_db: 0.0,
            last_master_bus_glue_gr_db: 0.0,
        })
    }

    /// Updates active sample rate safely (called off-thread when hardware audio backend initializes/switches).
    pub fn set_sample_rate(&mut self, sample_rate: u32) {
        let sr = sample_rate.max(8000);
        if self.sample_rate == sr {
            return;
        }
        self.sample_rate = sr;
        self.telemetry_period_samples = ((sr / 120) as usize).max(128);
        for d in self.decks.iter_mut() {
            d.set_sample_rate(sr as f32);
        }
        let v_db = self.auto_carver.vocal_duck_db;
        let b_db = self.auto_carver.bass_duck_db;
        let en = self.auto_carver.enabled;
        self.auto_carver = CrossDeckAutoCarver::new(sr as f32);
        self.auto_carver.set_params(en, v_db, b_db);
        let ceil = self.master_bus.limiter.ceiling_dbtp();
        let lvl = self.master_bus.master_level;
        self.master_bus = MasterSummingBus::new(sr as f32);
        self.master_bus.master_level = lvl;
        self.master_bus.limiter.set_ceiling_dbtp(ceil);
        self.master_lufs_meter = RealtimeLoudnessMeter::new(sr as f32);
        // Rebuild SharedRoomBus (IR is sample-rate-dependent) and
        // MasterBusProcessor (biquad + ITU K-weighting coefs are sample-rate-
        // dependent). Both are one-time rebuilds triggered off the audio
        // thread; neither hot path allocates.
        let prev_glue_db = self.master_bus_processor.glue_comp.threshold_db();
        let prev_ceil_dbtp = self.master_bus_processor.limiter.ceiling_dbtp();
        self.shared_room_bus = SharedRoomBus::new(sr as f32);
        self.master_bus_processor = MasterBusProcessor::new(sr as f32);
        self.master_bus_processor.set_glue_threshold_db(prev_glue_db);
        self.master_bus_processor.set_ceiling_dbtp(prev_ceil_dbtp);
    }

    /// Processes a callback buffer with `Instant` timing telemetry for OS audio streams (`cpal` / WASAPI).
    pub fn process_interleaved_timed(&mut self, out: &mut [f32], channels: usize) {
        let t0 = Instant::now();
        self.process_interleaved_pure(out, channels);
        let elapsed_us = t0.elapsed().as_micros() as u32;
        let frames = if channels > 0 { out.len() / channels } else { 0 };
        let budget_us = ((frames as u64 * 1_000_000) / (self.sample_rate.max(1) as u64)) as u32;
        self.shared_atomics
            .record_callback_us(elapsed_us, budget_us.max(1));
    }

    /// Pure zero-syscall, zero-alloc, zero-lock RT callback entry point (also exercised by `test_rt_callback_zero_alloc`).
    pub fn process_interleaved_pure(&mut self, out: &mut [f32], channels: usize) {
        let ch = channels.max(1);
        let total_frames = out.len() / ch;
        if total_frames == 0 {
            return;
        }

        // 1. Drain wait-free streaming ring samples (keeps stream handoff ring clear)
        for stream_rx in &mut self.deck_stream_rx {
            let mut drained = 0;
            while drained < 512 && stream_rx.pop().is_ok() {
                drained += 1;
            }
        }

        // 2. Drain Track Load & Overdub Region Handoffs from Thread 2
        while let Ok(asset) = self.track_handoff_rx.pop() {
            let d = asset.deck.as_usize();
            let xf_w = self.crossfader.weight_for_side(self.decks[d].crossfader_side);
            if !self.decks[d].try_load_track(
                asset.track,
                asset.shift_override,
                xf_w,
                &mut self.retire_tx,
            ) {
                let _ = self.event_tx.push(RtEvent::OnAirLockRejected {
                    deck: asset.deck,
                });
            }
        }
        while let Ok(ov) = self.overdub_handoff_rx.pop() {
            let d = ov.deck.as_usize();
            self.decks[d].try_load_overdub(ov, &mut self.retire_tx);
        }

        // 3. Drain Armed AutomationBlocks from Thread 3/4
        while let Ok(block) = self.automation_rx.pop() {
            self.manual_override_active = false;
            self.shared_atomics
                .manual_override_active
                .store(false, Ordering::Release);
            for slot in &mut self.active_automations {
                if slot.is_none() {
                    let tx_num_id = block.tx_num_id;
                    *slot = Some(block);
                    let _ = self.event_tx.push(RtEvent::TxStatusChanged {
                        tx_num_id,
                        status: TxStatus::Armed,
                    });
                    break;
                }
            }
        }

        // 4. Drain RT Commands from UI / MIDI / Thread 3/4
        while let Ok(cmd) = self.cmd_rx.pop() {
            self.apply_command(cmd);
        }

        // 5. Render in chunks <= MAX_RT_BLOCK_FRAMES, sub-slicing on exact 0-sample ScheduledTransaction triggers!
        let mut offset_frames = 0_usize;
        while offset_frames < total_frames {
            let max_chunk = (total_frames - offset_frames).min(MAX_RT_BLOCK_FRAMES);
            let sub_len = self.find_next_discrete_trigger_offset(max_chunk);
            if sub_len == 0 {
                // Trigger sits at exact offset k == 0 -> fire immediately and re-check!
                self.fire_due_discrete_triggers_at_current_beat();
                let next_chunk = self
                    .find_next_discrete_trigger_offset(max_chunk)
                    .max(1)
                    .min(max_chunk);
                let out_slice = &mut out[(offset_frames * ch)..((offset_frames + next_chunk) * ch)];
                self.render_sub_block(next_chunk, out_slice, ch);
                offset_frames += next_chunk;
            } else {
                let out_slice = &mut out[(offset_frames * ch)..((offset_frames + sub_len) * ch)];
                self.render_sub_block(sub_len, out_slice, ch);
                offset_frames += sub_len;
                if offset_frames < total_frames {
                    self.fire_due_discrete_triggers_at_current_beat();
                }
            }
        }

        self.callbacks_executed = self.callbacks_executed.wrapping_add(1);
        self.sample_clock = self.sample_clock.wrapping_add(total_frames as u64);

        // 6. Update lock-free atomic telemetry & decimated 120 Hz telemetry ring
        self.publish_telemetry(total_frames);
    }

    fn apply_command(&mut self, cmd: RtCommand) {
        let ramp_5ms = ms_to_frames(5.0, self.sample_rate as f32);
        let ramp_3ms = ms_to_frames(3.0, self.sample_rate as f32);

        match cmd {
            RtCommand::PlayToggle {
                deck,
                shift_override,
            } => {
                let d = deck.as_usize();
                let w = self.crossfader.weight_for_side(self.decks[d].crossfader_side);
                if !self.decks[d].handle_play_toggle(shift_override, w) {
                    let _ = self.event_tx.push(RtEvent::OnAirLockRejected { deck });
                }
            }
            RtCommand::CueDown {
                deck,
                shift_override,
            } => {
                let d = deck.as_usize();
                let w = self.crossfader.weight_for_side(self.decks[d].crossfader_side);
                let gq = self.global_quantize;
                let gb = self.quantize_grid_beats;
                if !self.decks[d].handle_cue_down(shift_override, w, gq, gb) {
                    let _ = self.event_tx.push(RtEvent::OnAirLockRejected { deck });
                }
            }
            RtCommand::CueUp { deck } => {
                self.decks[deck.as_usize()].handle_cue_up();
            }
            RtCommand::StutterCueDown { deck } => {
                self.decks[deck.as_usize()].handle_stutter_cue_down();
            }
            RtCommand::CupDown {
                deck,
                shift_override,
            } => {
                let d = deck.as_usize();
                let w = self.crossfader.weight_for_side(self.decks[d].crossfader_side);
                if !self.decks[d].handle_cup_down(shift_override, w) {
                    let _ = self.event_tx.push(RtEvent::OnAirLockRejected { deck });
                }
            }
            RtCommand::CupUp { deck } => {
                self.decks[deck.as_usize()].handle_cup_up();
            }
            RtCommand::SetVinylMode {
                deck,
                enabled,
                brake_ms,
                spinup_ms,
            } => {
                let dk = &mut self.decks[deck.as_usize()];
                dk.vinyl_mode = enabled;
                dk.brake_ms = brake_ms.clamp(0.0, 2000.0);
                dk.spinup_ms = spinup_ms.clamp(0.0, 1000.0);
            }
            RtCommand::SeekSample {
                deck,
                sample,
                shift_override,
            } => {
                let d = deck.as_usize();
                let w = self.crossfader.weight_for_side(self.decks[d].crossfader_side);
                if !self.decks[d].handle_seek_sample(sample, shift_override, w) {
                    let _ = self.event_tx.push(RtEvent::OnAirLockRejected { deck });
                }
            }
            RtCommand::ScrubStart {
                deck,
                slip_override,
            } => {
                self.decks[deck.as_usize()].handle_scrub_start(slip_override);
            }
            RtCommand::ScrubMove { deck, velocity } => {
                self.decks[deck.as_usize()].handle_scrub_move(velocity);
            }
            RtCommand::ScrubEnd { deck } => {
                self.decks[deck.as_usize()].handle_scrub_end();
            }
            RtCommand::SetSlipMode { deck, enabled } => {
                self.decks[deck.as_usize()].slip_mode = enabled;
            }
            RtCommand::CensorDown { deck } => {
                self.decks[deck.as_usize()].handle_censor_down();
            }
            RtCommand::CensorUp { deck } => {
                self.decks[deck.as_usize()].handle_censor_up();
            }
            RtCommand::SetPitchRatio {
                deck,
                ratio,
                from_hardware,
            } => {
                let d = deck.as_usize();
                let clamped = ratio.clamp(0.5, 2.0);
                self.human_pitch_targets[d] = clamped;
                self.human_override
                    .touch_lane(Some(deck), ParamLane::PitchRatio);
                if let Some(accepted) = self.decks[d]
                    .pitch_takeover
                    .set_human(clamped as f32, from_hardware)
                {
                    self.decks[d].pitch_processor.set_tempo_ratio(accepted as f64);
                }
            }
            RtCommand::SetKeyLock { deck, enabled } => {
                self.decks[deck.as_usize()]
                    .pitch_processor
                    .set_key_lock(enabled);
            }
            RtCommand::SetSemitoneShift { deck, semitones } => {
                self.decks[deck.as_usize()]
                    .pitch_processor
                    .set_semitone_shift(semitones);
            }
            RtCommand::SetDeckQuantize { deck, mode } => {
                self.decks[deck.as_usize()].quantize_mode = mode;
            }
            RtCommand::SetGlobalQuantize {
                enabled,
                grid_beats,
            } => {
                self.global_quantize = enabled;
                self.quantize_grid_beats = grid_beats.clamp(0.0625, 4.0);
            }
            RtCommand::SetSyncMode { deck, mode } => {
                self.decks[deck.as_usize()].sync_mode = mode;
                if mode != SyncMode::Off {
                    self.sync_deck_to_master(deck, mode);
                }
            }
            RtCommand::SetMasterDeck { deck } => {
                self.master_deck = Some(deck);
                self.master_quiet_frames = 0;
            }
            RtCommand::AutoLoop { deck, beats } => {
                let gq = self.global_quantize;
                let gb = self.quantize_grid_beats;
                self.decks[deck.as_usize()].handle_auto_loop(beats, gq, gb);
            }
            RtCommand::ExitLoop { deck } => {
                self.decks[deck.as_usize()].active_loop = None;
            }
            RtCommand::LoopScale { deck, factor } => {
                self.decks[deck.as_usize()].handle_loop_scale(factor);
            }
            RtCommand::LoopMove { deck, beats } => {
                self.decks[deck.as_usize()].handle_loop_move(beats);
            }
            RtCommand::SetLoopBounds {
                deck,
                loop_in,
                loop_out,
            } => {
                self.decks[deck.as_usize()].handle_set_loop_bounds(loop_in, loop_out);
            }
            RtCommand::SaveLoopSlot {
                deck,
                slot,
                loop_in,
                loop_out,
                auto_engage,
            } => {
                let idx = (slot as usize).min(7);
                let min_s = self.decks[deck.as_usize()].min_loop_samples();
                if loop_out >= loop_in + min_s {
                    self.decks[deck.as_usize()].saved_loops[idx] = SavedLoopSlot {
                        defined: true,
                        auto_engage,
                        loop_in,
                        loop_out,
                    };
                }
            }
            RtCommand::ToggleSavedLoopAutoEngage {
                deck,
                slot,
                auto_engage,
            } => {
                let idx = (slot as usize).min(7);
                self.decks[deck.as_usize()].saved_loops[idx].auto_engage = auto_engage;
            }
            RtCommand::TriggerSavedLoop { deck, slot } => {
                let idx = (slot as usize).min(7);
                let saved = self.decks[deck.as_usize()].saved_loops[idx];
                if saved.defined && saved.loop_out > saved.loop_in {
                    self.decks[deck.as_usize()].active_loop = Some((saved.loop_in, saved.loop_out));
                    self.decks[deck.as_usize()]
                        .handle_seek_sample(saved.loop_in, true, 0.0);
                }
            }
            RtCommand::SlipRollDown { deck, beats } => {
                let gq = self.global_quantize;
                let gb = self.quantize_grid_beats;
                self.decks[deck.as_usize()].handle_slip_roll_down(beats, gq, gb);
            }
            RtCommand::SlipRollUp { deck } => {
                self.decks[deck.as_usize()].handle_slip_roll_up();
            }
            RtCommand::Beatjump { deck, beats } => {
                self.decks[deck.as_usize()].handle_beatjump(beats);
            }
            RtCommand::TriggerHotCue {
                deck,
                index,
                shift_clear,
            } => {
                let gq = self.global_quantize;
                let gb = self.quantize_grid_beats;
                self.decks[deck.as_usize()].handle_hot_cue(index, shift_clear, gq, gb);
            }
            RtCommand::ClearHotCue { deck, index } => {
                self.decks[deck.as_usize()].hot_cues[(index as usize).min(7)] = None;
            }
            RtCommand::InstantDoubles {
                source_deck,
                target_deck,
            } => {
                let s = source_deck.as_usize();
                let t = target_deck.as_usize();
                if s != t {
                    let (left, right) = if s < t {
                        let (a, b) = self.decks.split_at_mut(t);
                        (&a[s], &mut b[0])
                    } else {
                        let (a, b) = self.decks.split_at_mut(s);
                        (&b[0], &mut a[t])
                    };
                    right.clone_instant_double_from(left, &mut self.retire_tx);
                }
            }
            RtCommand::SetChannelFader {
                deck,
                value,
                from_hardware,
            } => {
                let d = deck.as_usize();
                let clamped = value.clamp(0.0, 1.0);
                self.human_fader_targets[d] = clamped;
                self.human_override.touch_lane(Some(deck), ParamLane::Fader);
                if let Some(accepted) = self.decks[d]
                    .fader_takeover
                    .set_human(clamped, from_hardware)
                {
                    self.decks[d].fader_ramp.set_target(accepted, ramp_5ms);
                }
            }
            RtCommand::SetTrimDb { deck, db } => {
                let d = deck.as_usize();
                let clamped = db.clamp(-12.0, 12.0);
                self.decks[d].trim_db = clamped;
                self.human_override
                    .touch_lane(Some(deck), ParamLane::TrimDb);
                self.decks[d]
                    .trim_ramp
                    .set_target(10.0_f32.powf(clamped * 0.05), ramp_3ms);
            }
            RtCommand::SetEqDb {
                deck,
                low_db,
                mid_db,
                high_db,
            } => {
                let d = deck.as_usize();
                self.human_eq_targets[d] = [low_db, mid_db, high_db];
                self.human_override
                    .touch_lane(Some(deck), ParamLane::EqLowDb);
                self.human_override
                    .touch_lane(Some(deck), ParamLane::EqMidDb);
                self.human_override
                    .touch_lane(Some(deck), ParamLane::EqHighDb);
                self.decks[d].eq.set_gains_db(low_db, mid_db, high_db);
            }
            RtCommand::SetEqBandDb {
                deck,
                band,
                db,
                from_hardware: _,
            } => {
                let d = deck.as_usize();
                let (lane, idx) = match band {
                    EqBand::Low => (ParamLane::EqLowDb, 0),
                    EqBand::Mid => (ParamLane::EqMidDb, 1),
                    EqBand::High => (ParamLane::EqHighDb, 2),
                };
                self.human_eq_targets[d][idx] = db;
                self.human_override.touch_lane(Some(deck), lane);
                self.decks[d].set_eq_band(band, db, ramp_5ms);
            }
            RtCommand::SetEqKills {
                deck,
                low_kill,
                mid_kill,
                high_kill,
            } => {
                self.decks[deck.as_usize()]
                    .eq
                    .set_kills(low_kill, mid_kill, high_kill);
            }
            RtCommand::SetEqCrossovers {
                deck,
                low_mid_hz,
                mid_high_hz,
            } => {
                self.decks[deck.as_usize()]
                    .eq
                    .set_crossovers(low_mid_hz, mid_high_hz);
            }
            RtCommand::SetFilterNorm {
                deck,
                norm,
                from_hardware: _,
            } => {
                let d = deck.as_usize();
                let clamped = norm.clamp(-1.0, 1.0);
                self.human_filter_targets[d] = clamped;
                self.human_override
                    .touch_lane(Some(deck), ParamLane::FilterNorm);
                self.decks[d].filter.set_norm_ramped(clamped, ramp_5ms);
            }
            RtCommand::SetPflCue { deck, enabled } => {
                self.decks[deck.as_usize()].pfl_cue = enabled;
            }
            RtCommand::SetCrossfaderSide { deck, side } => {
                self.decks[deck.as_usize()].crossfader_side = side;
            }
            RtCommand::SetOnAirLock { deck, enabled } => {
                self.decks[deck.as_usize()].on_air_lock_enabled = enabled;
            }
            RtCommand::SetStemGain {
                deck,
                stem,
                gain,
                from_hardware: _,
            } => {
                let d = deck.as_usize();
                let clamped = gain.clamp(0.0, 1.0);
                self.human_stem_targets[d][stem as usize] = clamped;
                let lane = match stem {
                    StemKind::Drums => ParamLane::StemDrumsGain,
                    StemKind::Bass => ParamLane::StemBassGain,
                    StemKind::Vocals => ParamLane::StemVocalsGain,
                    StemKind::Other => ParamLane::StemOtherGain,
                };
                self.human_override.touch_lane(Some(deck), lane);
                self.decks[d].set_stem_gain(stem, clamped, ramp_5ms);
            }
            RtCommand::SetDubEchoSend { deck, send } => {
                let d = deck.as_usize();
                let clamped = send.clamp(0.0, 1.0);
                self.human_override
                    .touch_lane(Some(deck), ParamLane::FxDubEchoSend);
                self.decks[d].fx_dub_echo_send.set_target(clamped, ramp_5ms);
            }
            RtCommand::SetAutoCarve {
                enabled,
                vocal_duck_db,
                bass_duck_db,
            } => {
                self.auto_carver
                    .set_params(enabled, vocal_duck_db, bass_duck_db);
            }
            RtCommand::SetCrossfaderPosition {
                position,
                from_hardware,
            } => {
                let clamped = position.clamp(-1.0, 1.0);
                self.human_crossfader_target = clamped;
                self.human_override.touch_lane(None, ParamLane::Crossfader);
                if let Some(accepted) = self
                    .crossfader_takeover
                    .set_human(clamped, from_hardware)
                {
                    self.crossfader.set_position(accepted);
                }
            }
            RtCommand::SetCrossfaderCurve { curve, lag_mm } => {
                self.crossfader.curve = curve;
                self.crossfader.set_lag_mm(lag_mm);
            }
            RtCommand::SetCrossfaderHamster { enabled } => {
                self.crossfader.hamster_reverse = enabled;
            }
            RtCommand::SetSplitCue {
                enabled,
                master_trim,
                pfl_trim,
                cue_master_mix,
            } => {
                self.split_cue.split_cue_enabled = enabled;
                self.split_cue.master_trim = master_trim.clamp(0.0, 2.0);
                self.split_cue.pfl_trim = pfl_trim.clamp(0.0, 2.0);
                self.split_cue.cue_master_mix = cue_master_mix.clamp(0.0, 1.0);
            }
            RtCommand::SetMasterLevel {
                level,
                ceiling_dbtp,
            } => {
                self.master_bus.master_level = (level as f64).clamp(0.0, 2.0);
                self.master_bus.limiter.set_ceiling_dbtp(ceiling_dbtp);
                // Forward ceiling to E5 MasterBusProcessor so both limiters agree.
                self.master_bus_processor.set_ceiling_dbtp(ceiling_dbtp);
            }
            RtCommand::AbortAutomation { tx_num_id } => {
                for slot in &mut self.active_automations {
                    if let Some(b) = slot {
                        if b.tx_num_id == tx_num_id {
                            *slot = None;
                            let _ = self.event_tx.push(RtEvent::TxStatusChanged {
                                tx_num_id,
                                status: TxStatus::Aborted,
                            });
                        }
                    }
                }
            }
            RtCommand::SetOverdubParams {
                deck,
                slot,
                gain,
                muted,
            } => {
                self.decks[deck.as_usize()].set_overdub_params(slot as usize, gain, muted);
            }
            RtCommand::ClearOverdub { deck, slot } => {
                self.decks[deck.as_usize()].clear_overdub(slot as usize, &mut self.retire_tx);
            }
            RtCommand::ClearAllOverdubs { deck } => {
                self.decks[deck.as_usize()].clear_all_overdubs(&mut self.retire_tx);
            }
            RtCommand::PanicOverride => {
                // Shift + Esc Emergency Hardware Panic!
                for slot in self.active_automations.iter_mut() {
                    *slot = None;
                }
                self.human_override.trigger_panic_all();
                self.manual_override_active = true;
                self.shared_atomics
                    .manual_override_active
                    .store(true, Ordering::Release);
                for dk in &mut self.decks {
                    dk.exit_slip_and_traps_on_panic();
                    // Hold current fader/EQ smoothly with 5 ms ramp
                    let cur = dk.fader_ramp.current();
                    dk.fader_ramp.set_target(cur, ramp_5ms);
                }
                let _ = self.event_tx.push(RtEvent::PanicOverrideTriggered);
            }
            RtCommand::ClearManualOverride => {
                self.manual_override_active = false;
                self.shared_atomics
                    .manual_override_active
                    .store(false, Ordering::Release);
                self.human_override.clear_all();
            }
        }
    }

    fn sync_deck_to_master(&mut self, deck: DeckIndex, mode: SyncMode) {
        let Some(m_idx) = self.master_deck else {
            return;
        };
        if m_idx == deck {
            return;
        }
        let m_bpm = self.decks[m_idx.as_usize()].effective_bpm();
        let m_beat = self.decks[m_idx.as_usize()].current_beat_index();
        let d = deck.as_usize();
        let orig_bpm = self.decks[d].original_bpm();
        let new_ratio = ((m_bpm / orig_bpm) as f64).clamp(0.5, 2.0);
        self.decks[d].pitch_processor.set_tempo_ratio(new_ratio);
        self.decks[d].pitch_takeover.set_software(new_ratio as f32);

        if matches!(mode, SyncMode::Beat | SyncMode::Phrase) {
            let quantum = if mode == SyncMode::Phrase { 16.0 } else { 1.0 };
            let target_phase = m_beat.rem_euclid(quantum);
            let cur_beat = self.decks[d].current_beat_index();
            let cur_phase = cur_beat.rem_euclid(quantum);
            let mut delta_beats = target_phase - cur_phase;
            if delta_beats > quantum * 0.5 {
                delta_beats -= quantum;
            } else if delta_beats < -quantum * 0.5 {
                delta_beats += quantum;
            }
            self.decks[d].handle_beatjump(delta_beats);
        }
    }

    /// Scans all armed `AutomationBlock`s for the earliest discrete transport/anchor trigger falling
    /// inside the next `window_frames` samples (`0-sample` jitter intra-buffer sub-slicing!).
    fn find_next_discrete_trigger_offset(&self, window_frames: usize) -> usize {
        let mut earliest = window_frames;
        let sr = self.sample_rate as f64;

        for block_opt in &self.active_automations {
            let Some(block) = block_opt else { continue };
            let ref_d = block.reference_deck.as_usize();
            let b_0 = self.decks[ref_d].current_beat_index();
            let bpm_eff = self.decks[ref_d].effective_bpm() as f64;
            let is_moving = matches!(
                self.decks[ref_d].transport,
                TransportState::PlayingLatched | TransportState::CuePreviewHold
            );
            if !is_moving {
                continue;
            }
            let delta_b = bpm_eff / (60.0 * sr);

            if !block.pre_actions_applied && block.pre_action_count > 0 {
                if let Some(k) =
                    compute_intra_buffer_offset(block.anchor_beat, b_0, delta_b, window_frames)
                {
                    earliest = earliest.min(k);
                }
            }

            for op in &block.discrete_ops[..block.discrete_count] {
                if !op.active || op.fired {
                    continue;
                }
                if let Some(k) =
                    compute_intra_buffer_offset(op.trigger_beat, b_0, delta_b, window_frames)
                {
                    earliest = earliest.min(k);
                }
            }
        }
        earliest
    }

    fn fire_due_discrete_triggers_at_current_beat(&mut self) {
        let sr = self.sample_rate as f64;
        let mut sync_requests = [(false, DeckIndex::DeckA); 4];
        let mut req_count = 0_usize;

        for slot in &mut self.active_automations {
            let Some(block) = slot else { continue };
            let ref_d = block.reference_deck.as_usize();
            let b_now = self.decks[ref_d].current_beat_index();
            let bpm_eff = self.decks[ref_d].effective_bpm() as f64;
            let eps = (bpm_eff / (60.0 * sr)).max(1e-7) * 0.75;

            if !block.pre_actions_applied && b_now + eps >= block.anchor_beat {
                block.pre_actions_applied = true;
                for i in 0..block.pre_action_count {
                    match block.pre_actions[i] {
                        CompiledPreAction::None => {}
                        CompiledPreAction::SyncDeck { deck } => {
                            if req_count < 4 {
                                sync_requests[req_count] = (true, deck);
                                req_count += 1;
                            }
                        }
                        CompiledPreAction::SeekCue {
                            deck,
                            hotcue_index,
                        } => {
                            let d = deck.as_usize();
                            let target = hotcue_index
                                .and_then(|idx| self.decks[d].hot_cues.get(idx as usize).copied().flatten())
                                .unwrap_or(self.decks[d].cue_sample);
                            self.decks[d].playhead_pos = target as f64;
                            self.decks[d].pitch_processor.invalidate_stretcher();
                        }
                        CompiledPreAction::SetParam { deck, lane, value } => {
                            if !self.human_override.is_overridden(deck, lane) {
                                apply_automated_param_static(
                                    &mut self.decks,
                                    &mut self.crossfader,
                                    &mut self.crossfader_takeover,
                                    &mut self.shared_room_bus,
                                    &mut self.master_bus_processor,
                                    deck,
                                    lane,
                                    value,
                                    0,
                                );
                            }
                        }
                    }
                }
            }

            for op in &mut block.discrete_ops[..block.discrete_count] {
                if op.active && !op.fired && b_now + eps >= op.trigger_beat {
                    op.fired = true;
                    let d = op.deck.as_usize();
                    match op.op {
                        DiscreteTransportOp::Play => self.decks[d].trigger_scheduled_play(),
                        DiscreteTransportOp::Pause => self.decks[d].trigger_scheduled_pause(),
                        DiscreteTransportOp::Cue => {
                            let gq = self.global_quantize;
                            let gb = self.quantize_grid_beats;
                            let _ = self.decks[d].handle_cue_down(false, 0.0, gq, gb);
                        }
                    }
                }
            }
        }

        for &(active, dk) in &sync_requests[..req_count] {
            if active {
                self.sync_deck_to_master(dk, SyncMode::Beat);
            }
        }
    }

    fn evaluate_continuous_automations(&mut self, sub_frames: usize) {
        let sr = self.sample_rate as f64;
        let ramp_5ms = ms_to_frames(5.0, self.sample_rate as f32);
        let override_mask = self.human_override.load_both();

        for slot in &mut self.active_automations {
            let Some(block) = slot else { continue };
            let ref_d = block.reference_deck.as_usize();
            let b_0 = self.decks[ref_d].current_beat_index();
            let bpm_eff = self.decks[ref_d].effective_bpm() as f64;
            let delta_b = bpm_eff / (60.0 * sr);
            let b_end = b_0 + (sub_frames as f64) * delta_b;

            let mut any_remaining = false;
            for op in &block.discrete_ops[..block.discrete_count] {
                if op.active && !op.fired {
                    any_remaining = true;
                }
            }

            for seg in &mut block.segments[..block.segment_count] {
                if !seg.active || seg.completed || seg.yielded_to_human {
                    continue;
                }

                // Check atomic HumanOverrideBitmask!
                let (ov_word, ov_mask) = seg.lane.bit_mask(seg.deck);
                if (override_mask[ov_word] & ov_mask) != 0 {
                    seg.yielded_to_human = true;
                    // Smooth 5 ms crossfade to human's physical target value
                    let human_val = match (seg.deck, seg.lane) {
                        (Some(dk), ParamLane::Fader) => self.human_fader_targets[dk.as_usize()],
                        (Some(dk), ParamLane::EqLowDb) => self.human_eq_targets[dk.as_usize()][0],
                        (Some(dk), ParamLane::EqMidDb) => self.human_eq_targets[dk.as_usize()][1],
                        (Some(dk), ParamLane::EqHighDb) => self.human_eq_targets[dk.as_usize()][2],
                        (Some(dk), ParamLane::FilterNorm) => {
                            self.human_filter_targets[dk.as_usize()]
                        }
                        (Some(dk), ParamLane::PitchRatio) => {
                            self.human_pitch_targets[dk.as_usize()] as f32
                        }
                        (Some(dk), ParamLane::StemDrumsGain) => {
                            self.human_stem_targets[dk.as_usize()][0]
                        }
                        (Some(dk), ParamLane::StemBassGain) => {
                            self.human_stem_targets[dk.as_usize()][1]
                        }
                        (Some(dk), ParamLane::StemVocalsGain) => {
                            self.human_stem_targets[dk.as_usize()][2]
                        }
                        (Some(dk), ParamLane::StemOtherGain) => {
                            self.human_stem_targets[dk.as_usize()][3]
                        }
                        (None, ParamLane::Crossfader) => self.human_crossfader_target,
                        _ => seg.to,
                    };
                    apply_automated_param_static(
                        &mut self.decks,
                        &mut self.crossfader,
                        &mut self.crossfader_takeover,
                        &mut self.shared_room_bus,
                        &mut self.master_bus_processor,
                        seg.deck,
                        seg.lane,
                        human_val,
                        ramp_5ms,
                    );
                    let _ = self.event_tx.push(RtEvent::TxYieldedToHuman {
                        tx_num_id: block.tx_num_id,
                        deck: seg.deck,
                        lane: seg.lane,
                    });
                    continue;
                }

                if b_end < seg.start_beat {
                    any_remaining = true;
                    continue;
                }

                let dur = (seg.end_beat - seg.start_beat).max(0.0);
                let u = if dur <= 1e-9 {
                    1.0
                } else {
                    (((b_end - seg.start_beat) / dur).clamp(0.0, 1.0)) as f32
                };
                let target_val =
                    interpolate_envelope_value(seg.curve, seg.from, seg.to, u, seg.tension);

                apply_automated_param_static(
                    &mut self.decks,
                    &mut self.crossfader,
                    &mut self.crossfader_takeover,
                    &mut self.shared_room_bus,
                    &mut self.master_bus_processor,
                    seg.deck,
                    seg.lane,
                    target_val,
                    sub_frames,
                );

                if b_end >= seg.end_beat {
                    seg.completed = true;
                } else {
                    any_remaining = true;
                }
            }

            if !any_remaining {
                let done_id = block.tx_num_id;
                *slot = None;
                let _ = self.event_tx.push(RtEvent::TxStatusChanged {
                    tx_num_id: done_id,
                    status: TxStatus::Completed,
                });
            }
        }
    }

    fn update_automatic_master_handoff(&mut self, sub_frames: usize) {
        let handoff_threshold_frames = ((0.150 * (self.sample_rate as f32)).round() as usize).max(1);

        let need_handoff = match self.master_deck {
            None => true,
            Some(m_idx) => {
                let dk = &self.decks[m_idx.as_usize()];
                let xf_w = self.crossfader.weight_for_side(dk.crossfader_side);
                let weight = dk.audible_weight(xf_w);
                if dk.transport != TransportState::PlayingLatched {
                    true
                } else if weight < 0.02 {
                    self.master_quiet_frames += sub_frames;
                    self.master_quiet_frames >= handoff_threshold_frames
                } else {
                    self.master_quiet_frames = 0;
                    false
                }
            }
        };

        if need_handoff {
            let mut best_deck: Option<(DeckIndex, f32)> = None;
            for dk in &self.decks {
                if dk.transport == TransportState::PlayingLatched {
                    let xf_w = self.crossfader.weight_for_side(dk.crossfader_side);
                    let w = dk.audible_weight(xf_w);
                    if w > 0.05 {
                        match best_deck {
                            None => best_deck = Some((dk.id, w)),
                            Some((_, bw)) if w > bw => best_deck = Some((dk.id, w)),
                            _ => {}
                        }
                    }
                }
            }
            if let Some((new_m, _)) = best_deck {
                if self.master_deck != Some(new_m) {
                    self.master_deck = Some(new_m);
                    self.master_quiet_frames = 0;
                    let _ = self
                        .event_tx
                        .push(RtEvent::MasterDeckHandoff { new_master: new_m });
                }
            }
        }

        // Keep Tempo-Synced decks locked to Master BPM
        if let Some(m_idx) = self.master_deck {
            let m_bpm = self.decks[m_idx.as_usize()].effective_bpm();
            for d in 0..4 {
                if d != m_idx.as_usize() && self.decks[d].sync_mode != SyncMode::Off {
                    let orig = self.decks[d].original_bpm();
                    let ratio = ((m_bpm / orig) as f64).clamp(0.5, 2.0);
                    self.decks[d].pitch_processor.set_tempo_ratio(ratio);
                    self.decks[d].pitch_takeover.set_software(ratio as f32);
                }
            }
        }
    }

    fn render_sub_block(&mut self, frames: usize, out_interleaved: &mut [f32], channels: usize) {
        self.evaluate_continuous_automations(frames);
        self.update_automatic_master_handoff(frames);

        for d in 0..4 {
            self.decks[d].render_block(
                frames,
                &mut self.scratch.deck_post[d][..frames],
                &mut self.scratch.deck_pfl[d][..frames],
            );
        }

        // Per-deck dynamic unmasker (E4 32-band sidechain carve):
        //   deck 0 target, deck 1 sidechain;   deck 1 target, deck 0 sidechain;
        //   deck 2 target, deck 3 sidechain;   deck 3 target, deck 2 sidechain.
        // The paired-deck snapshot (`deck_pre_unmask`) is taken BEFORE any
        // mutation so the sidechain read never aliases a mutation on the target.
        for d in 0..4 {
            self.scratch.deck_pre_unmask[d][..frames]
                .copy_from_slice(&self.scratch.deck_post[d][..frames]);
        }
        // Mutates `deck_post[d]` in place; depth = 0.0 is a bit-exact bypass.
        for d in 0..4 {
            let sc_idx = d ^ 1; // 0<->1, 2<->3
            for i in 0..frames {
                let sc = self.scratch.deck_pre_unmask[sc_idx][i];
                self.decks[d]
                    .unmasker
                    .process_frame(sc, &mut self.scratch.deck_post[d][i]);
            }
        }

        // Shared Room Convolution Bus: compile per-deck sends, then sum + render
        // partitioned-FFT wet into `room_wet_buf[..frames]`.
        let room_sends: [f32; MAX_ROOM_DECKS] = [
            self.decks[0].active_room_send_db(),
            self.decks[1].active_room_send_db(),
            self.decks[2].active_room_send_db(),
            self.decks[3].active_room_send_db(),
        ];
        {
            let [d0, d1, d2, d3] = &self.scratch.deck_post;
            let room_inputs: [&[[f32; 2]]; MAX_ROOM_DECKS] = [
                &d0[..frames],
                &d1[..frames],
                &d2[..frames],
                &d3[..frames],
            ];
            self.shared_room_bus.process_accum(
                &room_inputs[..],
                &room_sends,
                &mut self.scratch.room_wet_buf[..frames],
            );
        }

        let (xf_a, xf_b) = self.crossfader.gains();
        let side_weights: [f32; 4] = std::array::from_fn(|d| match self.decks[d].crossfader_side {
            CrossfaderSide::SideA => xf_a,
            CrossfaderSide::SideB => xf_b,
            CrossfaderSide::Thru => 1.0,
        });
        let audible_weights: [f32; 4] =
            std::array::from_fn(|d| self.decks[d].audible_weight(side_weights[d]));

        for d in 0..4 {
            let sw = side_weights[d];
            for i in 0..frames {
                let post = self.scratch.deck_post[d][i];
                self.scratch.deck_weighted[d][i] = [post[0] * sw, post[1] * sw];
            }
        }

        // Real-Time Cross-Deck Dynamic Vocal & Sub-Bass Auto-Carve (0 heap allocs!)
        {
            let [ref mut d0, ref mut d1, ref mut d2, ref mut d3] = self.scratch.deck_weighted;
            self.last_auto_carve_status = self.auto_carver.process_block(
                [
                    &mut d0[..frames],
                    &mut d1[..frames],
                    &mut d2[..frames],
                    &mut d3[..frames],
                ],
                frames,
                audible_weights,
                self.master_deck.map(|m| m.as_usize()),
            );
        }

        let mut peak = 0.0_f64;
        let mut sq_sum = 0.0_f64;

        // Pass 1: sum each frame through the f64 MasterSummingBus + safety
        // limiter, mix with the SharedRoomBus wet return, and stage f32 stereo
        // into `master_mix_buf[..frames]` ready for the E5 MasterBusProcessor
        // chain. PFL sum is cached per-frame for the Split-Cue routing pass.
        for i in 0..frames {
            let mut weighted_decks = [[0.0_f32; 2]; 4];
            let mut pfl_sum = [0.0_f64; 2];

            for d in 0..4 {
                weighted_decks[d] = self.scratch.deck_weighted[d][i];

                let pfl = self.scratch.deck_pfl[d][i];
                pfl_sum[0] += pfl[0] as f64;
                pfl_sum[1] += pfl[1] as f64;
            }
            self.scratch.pfl_cache_buf[i] = pfl_sum;

            // 64-bit f64 Master Summing Bus + 4x True-Peak Lookahead Safety Limiter
            let limited_master = self.master_bus.sum_and_limit(&weighted_decks);

            // Add SharedRoomBus wet return (0-latency partitioned convolution).
            let wet = self.scratch.room_wet_buf[i];
            let mixed = [
                limited_master[0] + wet[0] as f64,
                limited_master[1] + wet[1] as f64,
            ];
            self.scratch.master_mix_buf[i] = [mixed[0] as f32, mixed[1] as f32];
        }

        // Pass 2: E5 Master Bus chain (Glue -> Fletcher-Munson -> 4x True-Peak
        // Brickwall Limiter -> BS.1770-4 K-weighted M/S/PSR meter). Operates
        // in place on `master_mix_buf[..frames]`.
        let master_tel = self
            .master_bus_processor
            .process_in_place(&mut self.scratch.master_mix_buf[..frames]);
        // Aggregate worst-case negative gain-reduction and highest true-peak across
        // all sub-chunks within a telemetry period (`<= 0.0` dB GR uses `.min`).
        self.last_master_bus_true_peak_dbtp =
            self.last_master_bus_true_peak_dbtp.max(master_tel.true_peak_dbtp);
        self.last_master_bus_limiter_gr_db =
            self.last_master_bus_limiter_gr_db.min(master_tel.limiter_gr_db);
        self.last_master_bus_glue_gr_db =
            self.last_master_bus_glue_gr_db.min(master_tel.glue_gr_db);

        // Pass 3: visual/record taps, LUFS meter, Split-Cue routing, output.
        for i in 0..frames {
            let master_f32 = self.scratch.master_mix_buf[i];
            let limited_master = [master_f32[0] as f64, master_f32[1] as f64];
            self.master_lufs_meter.push_frame(limited_master);

            let _ = self.visual_tap_tx.push(master_f32);
            if self.recording_active.load(Ordering::Relaxed) {
                let _ = self.rec_tx.push(master_f32);
            }

            // Split-Cue Mono Matrix / Standard Stereo Routing
            let routed = self
                .split_cue
                .route(limited_master, self.scratch.pfl_cache_buf[i]);
            let phys_l = routed.physical_out[0];
            let phys_r = routed.physical_out[1];

            peak = peak.max(phys_l.abs()).max(phys_r.abs());
            sq_sum += phys_l * phys_l + phys_r * phys_r;

            let base = i * channels;
            if channels == 1 {
                out_interleaved[base] = (0.5 * (phys_l + phys_r)) as f32;
            } else {
                out_interleaved[base] = phys_l as f32;
                out_interleaved[base + 1] = phys_r as f32;
                // If 4+ output channels exist, route dedicated stereo headphone PFL bus to channels 3-4!
                if channels >= 4 {
                    out_interleaved[base + 2] = routed.headphone_bus[0] as f32;
                    out_interleaved[base + 3] = routed.headphone_bus[1] as f32;
                    for extra in 4..channels {
                        out_interleaved[base + extra] = 0.0;
                    }
                } else {
                    for extra in 2..channels {
                        out_interleaved[base + extra] = 0.0;
                    }
                }
            }
        }

        self.last_master_peak_dbfs = if peak <= 1e-12 {
            -120.0
        } else {
            (20.0 * peak.log10()) as f32
        };
        let rms = (sq_sum / ((2 * frames) as f64)).sqrt();
        self.last_master_rms_dbfs = if rms <= 1e-12 {
            -120.0
        } else {
            (20.0 * rms.log10()) as f32
        };
    }

    fn publish_telemetry(&mut self, advanced_frames: usize) {
        self.shared_atomics
            .sample_clock
            .store(self.sample_clock, Ordering::Release);
        self.shared_atomics
            .callbacks_executed
            .store(self.callbacks_executed, Ordering::Relaxed);

        let master_bpm = self
            .master_deck
            .map(|d| self.decks[d.as_usize()].effective_bpm())
            .unwrap_or(120.0);
        self.shared_atomics
            .master_bpm_bits
            .store(master_bpm.to_bits(), Ordering::Relaxed);
        self.shared_atomics
            .master_peak_dbfs_bits
            .store(self.last_master_peak_dbfs.to_bits(), Ordering::Relaxed);
        // Take max of pre-mix MasterSummingBus limiter output and E5
        // MasterBusProcessor post-chain true peak (whichever is hotter wins).
        let master_dbtp = self
            .master_bus
            .limiter
            .last_output_dbtp()
            .max(self.last_master_bus_true_peak_dbtp);
        self.shared_atomics
            .master_dbtp_bits
            .store(master_dbtp.to_bits(), Ordering::Relaxed);

        for d in 0..4 {
            let ph = self.decks[d].playhead_pos;
            let vph = if self.decks[d].slip_mode {
                self.decks[d].virtual_bg_playhead
            } else {
                ph
            };
            let beat = self.decks[d].current_beat_index();
            self.shared_atomics.deck_playhead_bits[d].store(ph.to_bits(), Ordering::Relaxed);
            self.shared_atomics.deck_virtual_playhead_bits[d]
                .store(vph.to_bits(), Ordering::Relaxed);
            self.shared_atomics.deck_beat_bits[d].store(beat.to_bits(), Ordering::Relaxed);
        }

        self.telemetry_accum_samples += advanced_frames;
        if self.telemetry_accum_samples >= self.telemetry_period_samples {
            self.telemetry_accum_samples = 0;
            let snap = self.snapshot_telemetry();
            let _ = self.telemetry_tx.push(snap);
            self.last_master_bus_true_peak_dbtp = -120.0;
            self.last_master_bus_limiter_gr_db = 0.0;
            self.last_master_bus_glue_gr_db = 0.0;
        }
    }

    pub fn snapshot_telemetry(&self) -> TelemetryFrame {
        let master_beat_info = self.master_deck.map(|m| {
            let dk = &self.decks[m.as_usize()];
            (dk.current_beat_index(), dk.effective_bpm() as f64)
        });
        let master_bpm = master_beat_info.map(|(_, b)| b as f32).unwrap_or(120.0);

        let decks: [_; 4] = std::array::from_fn(|d| {
            let xf_w = self.crossfader.weight_for_side(self.decks[d].crossfader_side);
            let ref_info = if self.master_deck == Some(self.decks[d].id) {
                None
            } else {
                master_beat_info
            };
            self.decks[d].build_telemetry(xf_w, ref_info)
        });

        let active_rt_tx = self
            .active_automations
            .iter()
            .filter(|s| s.is_some())
            .count() as u8;

        TelemetryFrame {
            sample_clock: self.sample_clock,
            sample_rate: self.sample_rate,
            buffer_frames: self.buffer_frames,
            backend_mode: self.backend_mode,
            callbacks_executed: self.callbacks_executed,
            xruns: self.shared_atomics.xruns.load(Ordering::Relaxed),
            last_callback_us: self.shared_atomics.last_callback_us.load(Ordering::Relaxed),
            max_callback_us: self.shared_atomics.max_callback_us.load(Ordering::Relaxed),
            master_bpm,
            master_deck: self.master_deck,
            global_quantize: self.global_quantize,
            quantize_grid_beats: self.quantize_grid_beats,
            crossfader: self.crossfader,
            split_cue_enabled: self.split_cue.split_cue_enabled,
            master_peak_dbfs: self.last_master_peak_dbfs,
            master_rms_dbfs: self.last_master_rms_dbfs,
            master_momentary_lufs: self.master_lufs_meter.momentary_lufs(),
            master_short_term_lufs: self.master_lufs_meter.short_term_lufs(),
            master_true_peak_dbtp: self
                .master_bus
                .limiter
                .last_output_dbtp()
                .max(self.last_master_bus_true_peak_dbtp),
            limiter_gr_db: self
                .master_bus
                .limiter
                .gain_reduction_db()
                .min(self.last_master_bus_limiter_gr_db + self.last_master_bus_glue_gr_db),
            manual_override_active: self.manual_override_active,
            // Packed 2-word -> single-u64 summary: word 0 bits verbatim, bit 63
            // set iff ANY bit in word 1 is active (preserves "any override
            // active" semantics after the E8 2-word widening).
            human_override_mask: self.human_override.load_summary_u64(),
            active_rt_transactions: active_rt_tx,
            auto_carve: self.last_auto_carve_status,
            decks,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_automated_param_static(
    decks: &mut [RtDeck],
    crossfader: &mut CrossfaderState,
    crossfader_takeover: &mut SoftTakeoverTracker,
    shared_room_bus: &mut SharedRoomBus,
    master_bus_processor: &mut MasterBusProcessor,
    deck: Option<DeckIndex>,
    lane: ParamLane,
    value: f32,
    ramp_frames: usize,
) {
    let clamped = lane.clamp_safe(value);
    match (deck, lane) {
        (Some(dk), ParamLane::Fader) => {
            let d = dk.as_usize();
            decks[d].fader_ramp.set_target(clamped, ramp_frames);
            decks[d].fader_takeover.set_software(clamped);
        }
        (Some(dk), ParamLane::TrimDb) => {
            let d = dk.as_usize();
            decks[d].trim_db = clamped;
            decks[d]
                .trim_ramp
                .set_target(10.0_f32.powf(clamped * 0.05), ramp_frames);
        }
        (Some(dk), ParamLane::EqLowDb) => {
            decks[dk.as_usize()].set_eq_band(EqBand::Low, clamped, ramp_frames);
        }
        (Some(dk), ParamLane::EqMidDb) => {
            decks[dk.as_usize()].set_eq_band(EqBand::Mid, clamped, ramp_frames);
        }
        (Some(dk), ParamLane::EqHighDb) => {
            decks[dk.as_usize()].set_eq_band(EqBand::High, clamped, ramp_frames);
        }
        (Some(dk), ParamLane::FilterNorm) => {
            decks[dk.as_usize()]
                .filter
                .set_norm_ramped(clamped, ramp_frames);
        }
        (Some(dk), ParamLane::PitchRatio) => {
            let d = dk.as_usize();
            decks[d].pitch_processor.set_tempo_ratio(clamped as f64);
            decks[d].pitch_takeover.set_software(clamped);
        }
        (Some(dk), ParamLane::StemDrumsGain) => {
            decks[dk.as_usize()].set_stem_gain(StemKind::Drums, clamped, ramp_frames);
        }
        (Some(dk), ParamLane::StemBassGain) => {
            decks[dk.as_usize()].set_stem_gain(StemKind::Bass, clamped, ramp_frames);
        }
        (Some(dk), ParamLane::StemVocalsGain) => {
            decks[dk.as_usize()].set_stem_gain(StemKind::Vocals, clamped, ramp_frames);
        }
        (Some(dk), ParamLane::StemOtherGain) => {
            decks[dk.as_usize()].set_stem_gain(StemKind::Other, clamped, ramp_frames);
        }
        (Some(dk), ParamLane::FxDubEchoSend) => {
            decks[dk.as_usize()]
                .fx_dub_echo_send
                .set_target(clamped, ramp_frames);
        }
        (_, ParamLane::Crossfader) => {
            crossfader.set_position(clamped);
            crossfader_takeover.set_software(clamped);
        }
        (Some(dk), ParamLane::UnmaskDepthDb) => {
            decks[dk.as_usize()].unmasker.set_depth_db(clamped);
        }
        (Some(dk), ParamLane::RoomSendDb) => {
            // Per-slot send; see `RtDeck::active_room_send_slot` for the
            // loaded-slot-preference policy (4 > 5 > 0).
            let d = dk.as_usize();
            let s = decks[d].active_room_send_slot();
            decks[d].overdub_slots[s].room_send_db = clamped;
        }
        (Some(dk), ParamLane::TiltDbPerOct) => {
            // Per-deck conditioner on the Shared Room Bus input stage.
            shared_room_bus.set_deck_tilt(dk.as_usize(), clamped);
        }
        (_, ParamLane::MasterGlueThresholdDb) => {
            master_bus_processor.set_glue_threshold_db(clamped);
        }
        (_, ParamLane::MasterCeilingDbTp) => {
            master_bus_processor.set_ceiling_dbtp(clamped);
        }
        (Some(_dk), ParamLane::KickSidechainDb) => {
            // TODO(e10-v0.6-rt-wireup): wire `KickSidechainDb` into `per-deck kick-triggered
            // sidechain ducking unit` when the live RT vocal-style chain lands.
            // For v0.5.x the Python sidecar renders the final WAV; this is a read-only telemetry no-op.
            let _ = clamped;
        }
        (Some(_dk), ParamLane::FormantCompSt) => {
            // TODO(e10-v0.6-rt-wireup): wire `FormantCompSt` into `CepstralFormantLock`
            // (opendj_dsp::formant_lock) when the live RT vocal-style chain lands.
            // For v0.5.x the Python sidecar renders the final WAV; this is a read-only telemetry no-op.
            let _ = clamped;
        }
        (Some(_dk), ParamLane::DubThrowBeats) => {
            // TODO(e10-v0.6-rt-wireup): wire `DubThrowBeats` into `DubEchoDelay throw-mode
            // beats-counted send` when the live RT vocal-style chain lands.
            // For v0.5.x the Python sidecar renders the final WAV; this is a read-only telemetry no-op.
            let _ = clamped;
        }
        (Some(_dk), ParamLane::ReverseSwellBeats) => {
            // TODO(e10-v0.6-rt-wireup): wire `ReverseSwellBeats` into `reverse-reverb swell
            // N-beat pre-roll` when the live RT vocal-style chain lands.
            // For v0.5.x the Python sidecar renders the final WAV; this is a read-only telemetry no-op.
            let _ = clamped;
        }
        (None, _) => {}
    }
}
