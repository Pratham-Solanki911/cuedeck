// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod analyzer;
pub mod backend;
pub mod choreography;
pub mod commands;
pub mod deck;
pub mod recorder;
pub mod rt_core;
pub mod track;

use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc;
use std::sync::Arc;

use opendj_dsp::automation::{
    AutomationBlock, DeckIndex, HumanOverrideBitmask, ScheduledTransaction,
    StagedTransactionRecord, TransactionManager, ValidationError,
};
use rtrb::RingBuffer;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::analyzer::{MasterVisualAnalysis, MasterVisualAnalyzer};
use crate::backend::{
    launch_audio_backend, launch_audio_backend_mode, list_output_devices, ActiveAudioStream,
    AudioDeviceInfo,
};
use crate::choreography::{
    analyze_deck_transition as solve_deck_transition, build_custom_choreography_tx,
    CustomLaneEnvelope, TransitionAnalysis,
};
use crate::commands::{AudioBackendMode, RtCommand, RtEvent, TelemetryFrame, MAX_OVERDUB_SLOTS};
use crate::recorder::{RecorderHandle, RecordingSummary, RECORDER_RING_FRAMES};
use crate::rt_core::{RtEngineCore, SharedAtomicTelemetry};
use crate::track::{
    DiskWorkerHandle, LoadedDeckAnalysis, LoadedDeckAsset, LoadedOverdubAsset, RetiredAsset,
    TrackDecodeError, TrackLoadOutput, DECK_STREAM_RING_FRAMES,
};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct EngineConfig {
    pub sample_rate: u32,
    pub buffer_frames: u32,
    pub prefer_hardware_audio: bool,
    pub require_explicit_approve: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            buffer_frames: 128,
            prefer_hardware_audio: true,
            require_explicit_approve: true,
        }
    }
}

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("command ring buffer full")]
    CommandQueueFull,
    #[error("automation ring buffer full")]
    AutomationQueueFull,
    #[error("track decode failed: {0}")]
    Decode(#[from] TrackDecodeError),
    #[error("transaction validation failed: {0}")]
    Validation(#[from] ValidationError),
    #[error("invalid JSON payload: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Clone, Debug, Default)]
pub struct OverdubMeta {
    pub label: String,
    pub instrument: String,
}

/// High-level 4-Thread OpenDJ Headless Engine Handle (used by `opendj-napi`, `soak_2deck`, and tests).
/// - Thread 1: Hard-RT `cpal` / WASAPI / `NullClock` callback (`RtEngineCore`)
/// - Thread 2: `symphonia` + `rubato` Disk Decoder, Waveform Mipmap Generator & Wait-Free Retire GC (`DiskWorkerHandle`)
/// - Thread 3/4: Control, `TransactionManager` Beat-Quantized DSL Compiler, and 120 Hz Telemetry Consumer
pub struct OpenDjEngineHandle {
    config: EngineConfig,
    backend_stream: Option<ActiveAudioStream>,
    disk_worker: DiskWorkerHandle,
    recorder: RecorderHandle,
    visual_rx: rtrb::Consumer<[f32; 2]>,
    visual_analyzer: MasterVisualAnalyzer,
    analysis_rx: mpsc::Receiver<LoadedDeckAnalysis>,
    deck_analyses: [Option<LoadedDeckAnalysis>; 4],
    overdub_meta: [[OverdubMeta; MAX_OVERDUB_SLOTS]; 4],
    choreography_seq: u64,

    cmd_tx: rtrb::Producer<RtCommand>,
    automation_tx: rtrb::Producer<AutomationBlock>,
    telemetry_rx: rtrb::Consumer<TelemetryFrame>,
    event_rx: rtrb::Consumer<RtEvent>,

    human_override: Arc<HumanOverrideBitmask>,
    shared_atomics: Arc<SharedAtomicTelemetry>,
    tx_manager: TransactionManager,
    latest_telemetry: TelemetryFrame,
}

impl OpenDjEngineHandle {
    pub fn new(config: EngineConfig) -> Self {
        let sr = config.sample_rate.max(8000);
        let frames = config.buffer_frames.clamp(32, 2048);

        let (cmd_tx, cmd_rx) = RingBuffer::<RtCommand>::new(4096);
        // Reduced from 64 → 16 after MAX_COMPILED_SEGMENTS 64→128 bumped AutomationBlock ~3.6 KB; saves ~216 KB RAM.
        let (automation_tx, automation_rx) = RingBuffer::<AutomationBlock>::new(16);
        let (track_handoff_tx, track_handoff_rx) = RingBuffer::<LoadedDeckAsset>::new(32);
        let (overdub_handoff_tx, overdub_handoff_rx) = RingBuffer::<LoadedOverdubAsset>::new(32);
        let (retire_tx, retire_rx) = RingBuffer::<RetiredAsset>::new(128);
        let (telemetry_tx, telemetry_rx) = RingBuffer::<TelemetryFrame>::new(256);
        let (event_tx, event_rx) = RingBuffer::<RtEvent>::new(512);
        let (visual_tap_tx, visual_rx) = RingBuffer::<[f32; 2]>::new(65_536);
        let (rec_tx, rec_rx) = RingBuffer::<[f32; 2]>::new(RECORDER_RING_FRAMES);
        let recording_active = Arc::new(AtomicBool::new(false));

        let (s0_tx, s0_rx) = RingBuffer::<[f32; 2]>::new(DECK_STREAM_RING_FRAMES);
        let (s1_tx, s1_rx) = RingBuffer::<[f32; 2]>::new(DECK_STREAM_RING_FRAMES);
        let (s2_tx, s2_rx) = RingBuffer::<[f32; 2]>::new(DECK_STREAM_RING_FRAMES);
        let (s3_tx, s3_rx) = RingBuffer::<[f32; 2]>::new(DECK_STREAM_RING_FRAMES);

        let human_override = Arc::new(HumanOverrideBitmask::new());
        let shared_atomics = Arc::new(SharedAtomicTelemetry::new());

        let rt_core = RtEngineCore::new(
            sr,
            frames,
            AudioBackendMode::NullClock,
            Arc::clone(&human_override),
            Arc::clone(&shared_atomics),
            cmd_rx,
            automation_rx,
            track_handoff_rx,
            overdub_handoff_rx,
            [s0_rx, s1_rx, s2_rx, s3_rx],
            retire_tx,
            telemetry_tx,
            event_tx,
            visual_tap_tx,
            rec_tx,
            Arc::clone(&recording_active),
        );

        let backend_stream =
            launch_audio_backend(rt_core, sr, frames, config.prefer_hardware_audio);
        let actual_sr = backend_stream.sample_rate();
        let actual_frames = backend_stream.buffer_frames();
        let actual_mode = backend_stream.mode();

        let (analysis_tx, analysis_rx) = mpsc::channel::<LoadedDeckAnalysis>();
        let disk_worker = DiskWorkerHandle::spawn(
            actual_sr,
            track_handoff_tx,
            overdub_handoff_tx,
            [s0_tx, s1_tx, s2_tx, s3_tx],
            retire_rx,
            analysis_tx,
        );
        let recorder = RecorderHandle::spawn(rec_rx, recording_active, actual_sr);

        Self {
            config,
            backend_stream: Some(backend_stream),
            disk_worker,
            recorder,
            visual_rx,
            visual_analyzer: MasterVisualAnalyzer::new(),
            analysis_rx,
            deck_analyses: [None, None, None, None],
            overdub_meta: std::array::from_fn(|_| std::array::from_fn(|_| OverdubMeta::default())),
            choreography_seq: 0,
            cmd_tx,
            automation_tx,
            telemetry_rx,
            event_rx,
            human_override,
            shared_atomics,
            tx_manager: TransactionManager::new(config.require_explicit_approve),
            latest_telemetry: TelemetryFrame::empty(actual_sr, actual_frames, actual_mode),
        }
    }

    pub fn list_audio_devices() -> Vec<AudioDeviceInfo> {
        list_output_devices()
    }

    pub fn backend_mode(&self) -> AudioBackendMode {
        self.backend_stream
            .as_ref()
            .map(ActiveAudioStream::mode)
            .unwrap_or(AudioBackendMode::NullClock)
    }

    pub fn sample_rate(&self) -> u32 {
        self.backend_stream
            .as_ref()
            .map(ActiveAudioStream::sample_rate)
            .unwrap_or(self.config.sample_rate)
    }

    pub fn buffer_frames(&self) -> u32 {
        self.backend_stream
            .as_ref()
            .map(ActiveAudioStream::buffer_frames)
            .unwrap_or(self.config.buffer_frames)
    }

    pub fn backend_error(&self) -> Option<&str> {
        self.backend_stream
            .as_ref()
            .and_then(ActiveAudioStream::backend_error)
    }

    pub fn set_audio_backend_mode(&mut self, target_mode: AudioBackendMode) -> AudioBackendMode {
        if self.backend_mode() == target_mode {
            return target_mode;
        }
        if let Some(old_stream) = self.backend_stream.take() {
            let req_sr = old_stream.sample_rate();
            let req_frames = old_stream.buffer_frames();
            if let Some(rt_core) = old_stream.into_rt_core() {
                let next_stream =
                    launch_audio_backend_mode(rt_core, req_sr, req_frames, target_mode);
                let actual_mode = next_stream.mode();
                let actual_sr = next_stream.sample_rate();
                self.disk_worker.set_sample_rate(actual_sr);
                self.recorder.set_sample_rate(actual_sr);
                self.latest_telemetry.backend_mode = actual_mode;
                self.latest_telemetry.sample_rate = actual_sr;
                self.latest_telemetry.buffer_frames = next_stream.buffer_frames();
                self.backend_stream = Some(next_stream);
                return actual_mode;
            }
        }
        self.backend_mode()
    }

    pub fn poll_visual_analysis(&mut self) -> MasterVisualAnalysis {
        self.visual_analyzer.drain_from_ring(&mut self.visual_rx);
        self.visual_analyzer.compute(self.sample_rate())
    }

    pub fn start_recording(&mut self, path: impl AsRef<Path>) -> Result<(), String> {
        let sr = self.sample_rate();
        self.recorder.start_recording(path, sr)
    }

    pub fn stop_recording(&mut self) -> Result<RecordingSummary, String> {
        self.recorder.stop_recording()
    }

    pub fn is_recording(&self) -> bool {
        self.recorder.is_recording()
    }

    pub fn recorded_seconds(&self) -> f64 {
        self.recorder.recorded_seconds()
    }

    fn drain_deck_analyses(&mut self) {
        while let Ok(a) = self.analysis_rx.try_recv() {
            let idx = a.deck.as_usize();
            self.deck_analyses[idx] = Some(a);
        }
    }

    pub fn request_load_discrete_stems(
        &self,
        deck: DeckIndex,
        drums_path: impl AsRef<Path>,
        bass_path: impl AsRef<Path>,
        vocals_path: impl AsRef<Path>,
        other_path: impl AsRef<Path>,
        shift_override: bool,
    ) -> Result<mpsc::Receiver<Result<TrackLoadOutput, TrackDecodeError>>, EngineError> {
        Ok(self.disk_worker.request_load_discrete_stems(
            deck,
            drums_path,
            bass_path,
            vocals_path,
            other_path,
            shift_override,
        )?)
    }

    pub fn analyze_deck_transition(
        &mut self,
        from_deck: DeckIndex,
        to_deck: DeckIndex,
        overlap_bars: u32,
        camelot_from: Option<&str>,
        camelot_to: Option<&str>,
    ) -> TransitionAnalysis {
        self.drain_deck_analyses();
        let fa = self.deck_analyses[from_deck.as_usize()].as_ref();
        let ta = self.deck_analyses[to_deck.as_usize()].as_ref();
        solve_deck_transition(
            from_deck,
            to_deck,
            fa,
            ta,
            overlap_bars,
            camelot_from,
            camelot_to,
        )
    }

    pub fn stage_custom_choreography(
        &mut self,
        anchor_deck: DeckIndex,
        anchor_bar: u32,
        _duration_bars: u32,
        summary: String,
        lanes: &[CustomLaneEnvelope],
    ) -> Result<String, EngineError> {
        self.choreography_seq = self.choreography_seq.saturating_add(1);
        let tx_id = format!("choreo_{}", self.choreography_seq);
        let tx = build_custom_choreography_tx(
            tx_id.clone(),
            anchor_deck,
            anchor_bar,
            summary,
            lanes,
        )?;
        self.stage_transaction(tx)?;
        Ok(tx_id)
    }

    pub fn config(&self) -> EngineConfig {
        self.config
    }

    pub fn shared_atomics(&self) -> &Arc<SharedAtomicTelemetry> {
        &self.shared_atomics
    }

    pub fn human_override(&self) -> &Arc<HumanOverrideBitmask> {
        &self.human_override
    }

    pub fn request_load_track(
        &self,
        deck: DeckIndex,
        file_path: impl AsRef<Path>,
        shift_override: bool,
    ) -> Result<mpsc::Receiver<Result<TrackLoadOutput, TrackDecodeError>>, EngineError> {
        Ok(self
            .disk_worker
            .request_load(deck, file_path, shift_override)?)
    }

    pub fn load_deck_overdub(
        &mut self,
        deck: DeckIndex,
        slot: usize,
        file_path: impl AsRef<Path>,
        start_sec: f64,
        gain: f32,
        label: &str,
        instrument: &str,
    ) -> Result<(), EngineError> {
        let s = slot.min(MAX_OVERDUB_SLOTS - 1);
        let d = deck.as_usize();
        self.overdub_meta[d][s] = OverdubMeta {
            label: label.to_string(),
            instrument: instrument.to_string(),
        };
        self.disk_worker.request_load_overdub(
            deck,
            s,
            file_path,
            start_sec,
            gain,
            label,
            instrument,
        )?;
        Ok(())
    }

    pub fn overdub_meta(&self, deck: DeckIndex, slot: usize) -> &OverdubMeta {
        &self.overdub_meta[deck.as_usize()][slot.min(MAX_OVERDUB_SLOTS - 1)]
    }

    pub fn load_track_blocking(
        &self,
        deck: DeckIndex,
        file_path: impl AsRef<Path>,
        shift_override: bool,
    ) -> Result<TrackLoadOutput, EngineError> {
        Ok(self
            .disk_worker
            .load_blocking(deck, file_path, shift_override)?)
    }

    pub fn dispatch_command(&mut self, cmd: RtCommand) -> Result<(), EngineError> {
        match cmd {
            RtCommand::ClearOverdub { deck, slot } => {
                let s = (slot as usize).min(MAX_OVERDUB_SLOTS - 1);
                self.overdub_meta[deck.as_usize()][s] = OverdubMeta::default();
            }
            RtCommand::ClearAllOverdubs { deck } => {
                for s in 0..MAX_OVERDUB_SLOTS {
                    self.overdub_meta[deck.as_usize()][s] = OverdubMeta::default();
                }
            }
            _ => {}
        }
        if matches!(cmd, RtCommand::PanicOverride) {
            self.shared_atomics
                .manual_override_active
                .store(true, std::sync::atomic::Ordering::Release);
            self.human_override.trigger_panic_all();
            self.tx_manager.abort_all_panic();
            let yielded_ids: Vec<String> = self
                .tx_manager
                .records()
                .iter()
                .filter(|r| r.status == opendj_dsp::automation::TxStatus::YieldedToHuman)
                .map(|r| r.spec.tx_id.clone())
                .collect();
            for id in yielded_ids {
                let _ = self.tx_manager.abort(&id);
            }
        } else if matches!(cmd, RtCommand::ClearManualOverride) {
            self.shared_atomics
                .manual_override_active
                .store(false, std::sync::atomic::Ordering::Release);
            self.human_override.clear_all();
        }
        self.cmd_tx
            .push(cmd)
            .map_err(|_| EngineError::CommandQueueFull)
    }

    pub fn dispatch_command_json(&mut self, cmd_json: &str) -> Result<(), EngineError> {
        let cmd: RtCommand = serde_json::from_str(cmd_json)?;
        self.dispatch_command(cmd)
    }

    pub fn set_require_explicit_approve(&mut self, require: bool) {
        self.tx_manager.require_explicit_approve = require;
    }

    pub fn stage_transaction(
        &mut self,
        tx: ScheduledTransaction,
    ) -> Result<StagedTransactionRecord, EngineError> {
        self.drain_events();
        self.shared_atomics
            .manual_override_active
            .store(false, std::sync::atomic::Ordering::Release);
        self.human_override.clear_all();
        let _ = self.cmd_tx.push(RtCommand::ClearManualOverride);
        let current_beats = self.shared_atomics.current_deck_beats();
        let (rec, maybe_block) = self.tx_manager.stage(tx, current_beats)?;
        if let Some(block) = maybe_block {
            self.automation_tx
                .push(block)
                .map_err(|_| EngineError::AutomationQueueFull)?;
        }
        Ok(rec)
    }

    pub fn stage_transaction_json(
        &mut self,
        tx_json: &str,
    ) -> Result<StagedTransactionRecord, EngineError> {
        let tx: ScheduledTransaction = serde_json::from_str(tx_json)?;
        self.stage_transaction(tx)
    }

    pub fn approve_transaction(&mut self, tx_id: &str) -> Result<(), EngineError> {
        self.drain_events();
        self.shared_atomics
            .manual_override_active
            .store(false, std::sync::atomic::Ordering::Release);
        let block = self.tx_manager.approve(tx_id)?;
        self.automation_tx
            .push(block)
            .map_err(|_| EngineError::AutomationQueueFull)?;
        Ok(())
    }

    pub fn abort_transaction(&mut self, tx_id: &str) -> Result<(), EngineError> {
        let num_id = self.tx_manager.abort(tx_id)?;
        self.cmd_tx
            .push(RtCommand::AbortAutomation { tx_num_id: num_id })
            .map_err(|_| EngineError::CommandQueueFull)?;
        Ok(())
    }

    pub fn staged_transactions(&mut self) -> &[StagedTransactionRecord] {
        self.drain_events();
        self.tx_manager.records()
    }

    /// Drains discrete RT events (`TxYieldedToHuman`, `TxStatusChanged`, etc.) and updates `tx_manager`.
    pub fn drain_events(&mut self) -> Vec<RtEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.event_rx.pop() {
            match ev {
                RtEvent::TxStatusChanged { tx_num_id, status } => {
                    self.tx_manager.update_status_by_num_id(tx_num_id, status);
                }
                RtEvent::TxYieldedToHuman { tx_num_id, .. } => {
                    self.tx_manager
                        .update_status_by_num_id(tx_num_id, opendj_dsp::automation::TxStatus::YieldedToHuman);
                }
                _ => {}
            }
            out.push(ev);
        }
        out
    }

    /// Zero-overhead poll returning the freshest 120 Hz `TelemetryFrame` overlaid with live atomic playheads/clocks.
    pub fn poll_telemetry(&mut self) -> TelemetryFrame {
        let _ = self.drain_events();
        self.visual_analyzer.drain_from_ring(&mut self.visual_rx);
        while let Ok(frame) = self.telemetry_rx.pop() {
            self.latest_telemetry = frame;
        }

        // Overlay sub-millisecond atomic clocks/playheads for 120+ FPS UI precision
        self.latest_telemetry.sample_clock = self
            .shared_atomics
            .sample_clock
            .load(std::sync::atomic::Ordering::Acquire);
        self.latest_telemetry.callbacks_executed = self
            .shared_atomics
            .callbacks_executed
            .load(std::sync::atomic::Ordering::Relaxed);
        self.latest_telemetry.xruns = self
            .shared_atomics
            .xruns
            .load(std::sync::atomic::Ordering::Relaxed);
        self.latest_telemetry.last_callback_us = self
            .shared_atomics
            .last_callback_us
            .load(std::sync::atomic::Ordering::Relaxed);
        self.latest_telemetry.max_callback_us = self
            .shared_atomics
            .max_callback_us
            .load(std::sync::atomic::Ordering::Relaxed);
        self.latest_telemetry.backend_mode = self.backend_mode();
        self.latest_telemetry.manual_override_active = self
            .shared_atomics
            .manual_override_active
            .load(std::sync::atomic::Ordering::Acquire);
        self.latest_telemetry.human_override_mask = self.human_override.load_summary_u64();

        for d in 0..4 {
            let ph = f64::from_bits(
                self.shared_atomics.deck_playhead_bits[d]
                    .load(std::sync::atomic::Ordering::Relaxed),
            );
            self.latest_telemetry.decks[d].playhead_sample = ph;
            self.latest_telemetry.decks[d].position_sec =
                ph / (self.latest_telemetry.sample_rate.max(1) as f64);
        }

        self.latest_telemetry
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::{RtCommand, TransportState};
    use crate::track::{DecodedTrack, LoadedDeckAsset};
    use opendj_dsp::automation::{
        CurveKind, DeckIndex, DiscreteTransportOp, EnvelopeSpec, MusicalAnchor, QuantizeGridSpec,
        ScheduledTransaction, TransactionMode,
    };

    fn make_headless_rt_harness_full(
        sr: u32,
        frames: u32,
    ) -> (
        Box<RtEngineCore>,
        rtrb::Producer<RtCommand>,
        rtrb::Producer<AutomationBlock>,
        rtrb::Producer<LoadedDeckAsset>,
        rtrb::Producer<LoadedOverdubAsset>,
        rtrb::Consumer<RetiredAsset>,
        rtrb::Consumer<RtEvent>,
    ) {
        let (cmd_tx, cmd_rx) = RingBuffer::<RtCommand>::new(1024);
        let (auto_tx, auto_rx) = RingBuffer::<AutomationBlock>::new(32);
        let (load_tx, load_rx) = RingBuffer::<LoadedDeckAsset>::new(16);
        let (ov_tx, ov_rx) = RingBuffer::<LoadedOverdubAsset>::new(16);
        let (retire_tx, retire_rx) = RingBuffer::<RetiredAsset>::new(64);
        let (tel_tx, _tel_rx) = RingBuffer::<TelemetryFrame>::new(64);
        let (ev_tx, ev_rx) = RingBuffer::<RtEvent>::new(128);
        let (vis_tx, _vis_rx) = RingBuffer::<[f32; 2]>::new(1024);
        let (rec_tx, _rec_rx) = RingBuffer::<[f32; 2]>::new(1024);
        let rec_active = Arc::new(AtomicBool::new(false));
        let (s0_tx, s0_rx) = RingBuffer::<[f32; 2]>::new(1024);
        let (s1_tx, s1_rx) = RingBuffer::<[f32; 2]>::new(1024);
        let (s2_tx, s2_rx) = RingBuffer::<[f32; 2]>::new(1024);
        let (s3_tx, s3_rx) = RingBuffer::<[f32; 2]>::new(1024);
        drop((s0_tx, s1_tx, s2_tx, s3_tx));

        let core = RtEngineCore::new(
            sr,
            frames,
            AudioBackendMode::NullClock,
            Arc::new(HumanOverrideBitmask::new()),
            Arc::new(SharedAtomicTelemetry::new()),
            cmd_rx,
            auto_rx,
            load_rx,
            ov_rx,
            [s0_rx, s1_rx, s2_rx, s3_rx],
            retire_tx,
            tel_tx,
            ev_tx,
            vis_tx,
            rec_tx,
            rec_active,
        );
        (core, cmd_tx, auto_tx, load_tx, ov_tx, retire_rx, ev_rx)
    }

    fn make_headless_rt_harness(
        sr: u32,
        frames: u32,
    ) -> (
        Box<RtEngineCore>,
        rtrb::Producer<RtCommand>,
        rtrb::Producer<AutomationBlock>,
        rtrb::Producer<LoadedDeckAsset>,
        rtrb::Consumer<RetiredAsset>,
        rtrb::Consumer<RtEvent>,
    ) {
        let (core, cmd_tx, auto_tx, load_tx, ov_tx, retire_rx, ev_rx) =
            make_headless_rt_harness_full(sr, frames);
        std::mem::forget(ov_tx);
        (core, cmd_tx, auto_tx, load_tx, retire_rx, ev_rx)
    }

    #[test]
    fn test_cdj_cue_hold_plus_play_tap_latch_and_on_air_lock() {
        let (mut core, mut cmd_tx, _auto_tx, mut load_tx, mut retire_rx, mut ev_rx) =
            make_headless_rt_harness(48_000, 128);
        let mut out = [0.0_f32; 256];

        let trk = DecodedTrack::synthetic_beat_track(48_000, 4.0, 128.0, 220.0);
        load_tx
            .push(LoadedDeckAsset {
                deck: DeckIndex::DeckA,
                track: trk,
                shift_override: false,
            })
            .unwrap();
        core.process_interleaved_pure(&mut out, 2);
        assert_eq!(core.decks[0].transport, TransportState::StoppedAtCue);

        // 1. Hold CUE -> CUE_PREVIEW_HOLD
        cmd_tx
            .push(RtCommand::CueDown {
                deck: DeckIndex::DeckA,
                shift_override: false,
            })
            .unwrap();
        core.process_interleaved_pure(&mut out, 2);
        assert_eq!(core.decks[0].transport, TransportState::CuePreviewHold);
        assert!(core.decks[0].playhead_pos > 0.0);

        // 2. Tap PLAY while holding CUE -> PLAYING_LATCHED (CDJ Interlock!)
        cmd_tx
            .push(RtCommand::PlayToggle {
                deck: DeckIndex::DeckA,
                shift_override: false,
            })
            .unwrap();
        core.process_interleaved_pure(&mut out, 2);
        assert_eq!(core.decks[0].transport, TransportState::PlayingLatched);

        // 3. Release CUE -> must STAY in PLAYING_LATCHED!
        cmd_tx
            .push(RtCommand::CueUp {
                deck: DeckIndex::DeckA,
            })
            .unwrap();
        core.process_interleaved_pure(&mut out, 2);
        assert_eq!(core.decks[0].transport, TransportState::PlayingLatched);

        // 4. Deck A is On-Air (fader=1.0, crossfader=0.0 -> audible_weight = 0.707 > 0.05).
        // Unmodified PlayToggle, CueDown, SeekSample, and LoadTrack MUST ALL be rejected!
        cmd_tx
            .push(RtCommand::PlayToggle {
                deck: DeckIndex::DeckA,
                shift_override: false,
            })
            .unwrap();
        cmd_tx
            .push(RtCommand::CueDown {
                deck: DeckIndex::DeckA,
                shift_override: false,
            })
            .unwrap();
        cmd_tx
            .push(RtCommand::SeekSample {
                deck: DeckIndex::DeckA,
                sample: 0,
                shift_override: false,
            })
            .unwrap();
        let trk2 = DecodedTrack::synthetic_beat_track(48_000, 2.0, 124.0, 330.0);
        load_tx
            .push(LoadedDeckAsset {
                deck: DeckIndex::DeckA,
                track: trk2,
                shift_override: false,
            })
            .unwrap();
        core.process_interleaved_pure(&mut out, 2);

        assert_eq!(
            core.decks[0].transport,
            TransportState::PlayingLatched,
            "On-Air Lock must prevent unmodified transport interruption"
        );
        assert_eq!(core.decks[0].on_air_rejections, 4);
        assert!(matches!(
            ev_rx.pop(),
            Ok(RtEvent::OnAirLockRejected {
                deck: DeckIndex::DeckA
            })
        ));
        // Rejected track must be retired cleanly to retire_rx
        assert!(retire_rx.pop().is_ok());

        // 5. With shift_override == true, PlayToggle pauses cleanly!
        cmd_tx
            .push(RtCommand::SetVinylMode {
                deck: DeckIndex::DeckA,
                enabled: false,
                brake_ms: 0.0,
                spinup_ms: 0.0,
            })
            .unwrap();
        cmd_tx
            .push(RtCommand::PlayToggle {
                deck: DeckIndex::DeckA,
                shift_override: true,
            })
            .unwrap();
        core.process_interleaved_pure(&mut out, 2);
        assert_eq!(core.decks[0].transport, TransportState::PausedAway);
    }

    #[test]
    fn test_zero_sample_instant_doubles_phase_equality() {
        let (mut core, mut cmd_tx, _auto_tx, mut load_tx, _retire_rx, _ev_rx) =
            make_headless_rt_harness(48_000, 128);
        let mut out = [0.0_f32; 256];

        let trk = DecodedTrack::synthetic_beat_track(48_000, 6.0, 128.0, 220.0);
        load_tx
            .push(LoadedDeckAsset {
                deck: DeckIndex::DeckA,
                track: trk,
                shift_override: false,
            })
            .unwrap();
        cmd_tx
            .push(RtCommand::SetPitchRatio {
                deck: DeckIndex::DeckA,
                ratio: 1.035,
                from_hardware: false,
            })
            .unwrap();
        cmd_tx
            .push(RtCommand::SetSemitoneShift {
                deck: DeckIndex::DeckA,
                semitones: 2.0,
            })
            .unwrap();
        cmd_tx
            .push(RtCommand::PlayToggle {
                deck: DeckIndex::DeckA,
                shift_override: false,
            })
            .unwrap();

        for _ in 0..25 {
            core.process_interleaved_pure(&mut out, 2);
        }

        cmd_tx
            .push(RtCommand::AutoLoop {
                deck: DeckIndex::DeckA,
                beats: 4.0,
            })
            .unwrap();
        cmd_tx
            .push(RtCommand::InstantDoubles {
                source_deck: DeckIndex::DeckA,
                target_deck: DeckIndex::DeckB,
            })
            .unwrap();
        core.process_interleaved_pure(&mut out, 2);

        let phase_delta_samples = (core.decks[0].playhead_pos - core.decks[1].playhead_pos).abs();
        assert_eq!(
            phase_delta_samples, 0.0,
            "Instant Doubles must produce exact 0.0-sample phase delta, got {phase_delta_samples}"
        );
        assert_eq!(core.decks[0].active_loop, core.decks[1].active_loop);
        assert_eq!(
            core.decks[0].pitch_processor.tempo_ratio(),
            core.decks[1].pitch_processor.tempo_ratio()
        );
        assert_eq!(
            core.decks[0].pitch_processor.semitone_shift(),
            core.decks[1].pitch_processor.semitone_shift()
        );
    }

    #[test]
    fn test_zero_sample_scheduled_transaction_intra_buffer_execution() {
        let (mut core, mut cmd_tx, mut auto_tx, mut load_tx, _retire_rx, _ev_rx) =
            make_headless_rt_harness(48_000, 128);
        let mut out = [0.0_f32; 256];

        // 120 BPM @ 48 kHz => exact 24,000 samples per beat!
        // Bar 2 Beat 1 => beat_index = 4.0 => exact sample 96,000 on Deck A.
        // Notice 96,000 = 750 * 128, so if we offset Deck A's playhead by +55 samples at start,
        // Deck A crosses sample 96,000 at exact intra-buffer sample offset k = 128 - 55 = 73!
        let trk_a = DecodedTrack::synthetic_beat_track(48_000, 6.0, 120.0, 110.0);
        let trk_b = DecodedTrack::synthetic_beat_track(48_000, 6.0, 120.0, 440.0);
        load_tx
            .push(LoadedDeckAsset {
                deck: DeckIndex::DeckA,
                track: trk_a,
                shift_override: false,
            })
            .unwrap();
        load_tx
            .push(LoadedDeckAsset {
                deck: DeckIndex::DeckB,
                track: trk_b,
                shift_override: false,
            })
            .unwrap();
        core.process_interleaved_pure(&mut out, 2);

        // Disable keylock so varispeed playhead advances exact 1.0 sample per sample
        cmd_tx
            .push(RtCommand::SetKeyLock {
                deck: DeckIndex::DeckA,
                enabled: false,
            })
            .unwrap();
        cmd_tx
            .push(RtCommand::SetKeyLock {
                deck: DeckIndex::DeckB,
                enabled: false,
            })
            .unwrap();
        cmd_tx
            .push(RtCommand::SeekSample {
                deck: DeckIndex::DeckA,
                sample: 96_000 - 201, // 201 = 128 + 73 -> fires in 2nd callback at exact k = 73!
                shift_override: true,
            })
            .unwrap();
        cmd_tx
            .push(RtCommand::PlayToggle {
                deck: DeckIndex::DeckA,
                shift_override: true,
            })
            .unwrap();
        core.process_interleaved_pure(&mut out, 2);
        // After 1st 128-frame callback, Deck A is at 96,000 - 73 = 95,927!

        let mut mgr = TransactionManager::new(true);
        let tx = ScheduledTransaction {
            tx_id: "tx_exact_k73".to_string(),
            mode: TransactionMode::PreviewThenArm,
            conflict_policy: Default::default(),
            summary: None,
            anchor: MusicalAnchor {
                reference_deck: DeckIndex::DeckA,
                bar: 2,
                beat: 1, // beat 4.0 = sample 96,000
                offset_beats: 0.0,
                quantize_grid: QuantizeGridSpec::Bar,
            },
            pre_actions: vec![],
            envelopes: vec![
                EnvelopeSpec {
                    target: "deck_b.transport".to_string(),
                    start_beat_offset: 0.0,
                    duration_beats: None,
                    from: None,
                    to: None,
                    curve: CurveKind::Linear,
                    tension: 0.5,
                    op: Some(DiscreteTransportOp::Play),
                },
                EnvelopeSpec {
                    target: "deck_b.fader".to_string(),
                    start_beat_offset: 0.0,
                    duration_beats: Some(4.0),
                    from: Some(0.0),
                    to: Some(1.0),
                    curve: CurveKind::SCurve,
                    tension: 0.5,
                    op: None,
                },
            ],
        };
        mgr.stage(tx, [core.decks[0].current_beat_index(), 0.0, 0.0, 0.0])
            .unwrap();
        let block = mgr.approve("tx_exact_k73").unwrap();
        auto_tx.push(block).unwrap();

        // Next 128-frame callback starts at Deck A sample 95,927:
        // Samples 0..73 bring Deck A to 96,000 (beat 4.0), firing Deck B Play at exact k = 73,
        // and samples 73..128 (55 samples!) advance Deck B from 0 to exact 55.0!
        core.process_interleaved_pure(&mut out, 2);
        assert_eq!(core.decks[1].transport, TransportState::PlayingLatched);
        assert!(
            (core.decks[1].playhead_pos - 55.0).abs() < 1e-6,
            "Deck B must start at exact intra-buffer offset k=73 and advance 55 samples (0-sample jitter!), got {}",
            core.decks[1].playhead_pos
        );
    }

    #[test]
    fn test_panic_override_clears_cleanly_on_clear_command_and_restage() {
        let mut engine = OpenDjEngineHandle::new(EngineConfig {
            sample_rate: 48_000,
            buffer_frames: 128,
            prefer_hardware_audio: false,
            require_explicit_approve: true,
        });

        engine.dispatch_command(RtCommand::PanicOverride).unwrap();
        let post_panic = engine.poll_telemetry();
        assert!(post_panic.manual_override_active);
        assert_eq!(post_panic.human_override_mask, u64::MAX);

        // Explicit ClearManualOverride resets both manual_override_active and human_override_mask
        engine
            .dispatch_command(RtCommand::ClearManualOverride)
            .unwrap();
        let post_clear = engine.poll_telemetry();
        assert!(!post_clear.manual_override_active);
        assert_eq!(post_clear.human_override_mask, 0);

        // Re-trigger PanicOverride, then verify stage_transaction also clears panic cleanly
        engine.dispatch_command(RtCommand::PanicOverride).unwrap();
        assert!(engine.poll_telemetry().manual_override_active);

        let rec = engine
            .stage_transaction_json(
                r#"{
                    "tx_id": "tx_after_panic",
                    "anchor": { "reference_deck": "deck_a", "bar": 2, "beat": 1, "quantize_grid": "bar" },
                    "envelopes": [
                        {
                            "target": "deck_b.fader",
                            "start_beat_offset": 0.0,
                            "duration_beats": 8.0,
                            "from": 0.0,
                            "to": 1.0,
                            "curve": "s_curve"
                        }
                    ]
                }"#,
            )
            .unwrap();
        assert_eq!(rec.status, opendj_dsp::automation::TxStatus::Staged);
        let post_stage = engine.poll_telemetry();
        assert!(!post_stage.manual_override_active);
        assert_eq!(post_stage.human_override_mask, 0);
    }

    #[test]
    fn test_visual_analyzer_fft_and_phase_correlation() {
        let sr = 48_000_u32;
        let mut mono_an = MasterVisualAnalyzer::new();
        let mut anti_an = MasterVisualAnalyzer::new();

        for n in 0..2048 {
            let x = (2.0 * std::f32::consts::PI * 1000.0 * (n as f32) / (sr as f32)).sin();
            mono_an.push_frame([x, x]);
            anti_an.push_frame([x, -x]);
        }

        let mono_res = mono_an.compute(sr);
        let anti_res = anti_an.compute(sr);

        assert!(
            (mono_res.phase_correlation - 1.0).abs() < 1e-4,
            "Mono [x, x] must yield +1.0 correlation, got {}",
            mono_res.phase_correlation
        );
        assert!(
            (anti_res.phase_correlation + 1.0).abs() < 1e-4,
            "Anti-phase [x, -x] must yield -1.0 correlation, got {}",
            anti_res.phase_correlation
        );
        assert_eq!(mono_res.spectrum_db.len(), 64);
        assert_eq!(mono_res.vectorscope_pairs.len(), 256);

        // 1 kHz bin (~band 35 out of 64 log-spaced 20..20kHz) should peak near 0 dBFS while 100 Hz (band 14) is <= -45 dB
        let peak_1k = mono_res.spectrum_db[34..=37]
            .iter()
            .copied()
            .fold(-90.0_f32, f32::max);
        let floor_100 = mono_res.spectrum_db[12..=16]
            .iter()
            .copied()
            .fold(-90.0_f32, f32::max);
        assert!(peak_1k > -3.0, "Expected 1 kHz sine peak near 0 dBFS, got {peak_1k}");
        assert!(floor_100 < -45.0, "Expected 100 Hz floor < -45 dB, got {floor_100}");
    }

    #[test]
    fn test_wav_recorder_writes_valid_riff_file() {
        let mut engine = OpenDjEngineHandle::new(EngineConfig {
            sample_rate: 48_000,
            buffer_frames: 128,
            prefer_hardware_audio: false,
            require_explicit_approve: true,
        });
        assert_eq!(engine.backend_mode(), AudioBackendMode::NullClock);

        let wav_path = std::env::temp_dir().join("opendj_unit_test_mix.wav");
        let _ = std::fs::remove_file(&wav_path);

        engine.start_recording(&wav_path).expect("start_recording");
        assert!(engine.is_recording());
        std::thread::sleep(std::time::Duration::from_millis(120));
        let summary = engine.stop_recording().expect("stop_recording");
        assert!(!engine.is_recording());
        assert!(summary.total_frames > 0, "Expected non-zero recorded WAV frames");
        assert!(summary.data_bytes >= 4);

        let bytes = std::fs::read(&wav_path).expect("read recorded wav");
        assert!(bytes.len() > 44);
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        let riff_len = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let data_len = u32::from_le_bytes(bytes[40..44].try_into().unwrap());
        assert_eq!(riff_len as usize + 8, bytes.len());
        assert_eq!(data_len as usize + 44, bytes.len());
        let _ = std::fs::remove_file(&wav_path);
    }

    #[test]
    fn test_analyze_transition_and_stage_custom_choreography() {
        let mut engine = OpenDjEngineHandle::new(EngineConfig {
            sample_rate: 48_000,
            buffer_frames: 128,
            prefer_hardware_audio: false,
            require_explicit_approve: true,
        });

        let analysis = engine.analyze_deck_transition(
            DeckIndex::DeckA,
            DeckIndex::DeckB,
            16,
            Some("8A"),
            Some("3A"), // +1 semitone from 3A -> 10A (Wait: +7 mod 12: 3+7=10A, -1st: 3+5=8A exact match!)
        );
        assert_eq!(
            analysis.recommended_key_shift_semitones, -1,
            "3A shifted -1 semitone becomes 8A exact Camelot match"
        );
        assert!(
            analysis.choreography_lanes.len() >= 6,
            "Expected multi-lane stem/EQ/dub-echo choreography"
        );

        let tx_id = engine
            .stage_custom_choreography(
                DeckIndex::DeckA,
                4,
                16,
                "Test Multi-Lane Choreography".to_string(),
                &analysis.choreography_lanes,
            )
            .expect("stage_custom_choreography");
        assert!(tx_id.starts_with("choreo_"));

        // Approve & verify RT execution produces 0 xruns and sets active_rt_transactions
        engine.approve_transaction(&tx_id).expect("approve choreography");
        let snap = engine.poll_telemetry();
        assert_eq!(snap.xruns, 0);
    }

    #[test]
    fn test_continuous_automix_3_song_cycle_resets_incoming_deck_dsp() {
        use crate::commands::{EqBand, StemKind};
        let (mut core, mut cmd_tx, _auto_tx, mut load_tx, mut retire_rx, _ev_rx) =
            make_headless_rt_harness(48_000, 128);
        let mut out = [0.0_f32; 256];

        let t1 = DecodedTrack::synthetic_beat_track(48_000, 8.0, 124.0, 220.0);
        let t2 = DecodedTrack::synthetic_beat_track(48_000, 8.0, 126.0, 330.0);
        let t3 = DecodedTrack::synthetic_beat_track(48_000, 8.0, 128.0, 440.0);

        load_tx
            .push(LoadedDeckAsset {
                deck: DeckIndex::DeckA,
                track: t1,
                shift_override: true,
            })
            .unwrap();
        load_tx
            .push(LoadedDeckAsset {
                deck: DeckIndex::DeckB,
                track: t2,
                shift_override: true,
            })
            .unwrap();
        core.process_interleaved_pure(&mut out, 2);

        // Simulate Track 1 exit-wash on Deck A: Low EQ -26 dB, Bass stem 0.0, Filter +0.7, Dub Echo 0.55
        cmd_tx
            .push(RtCommand::SetEqBandDb {
                deck: DeckIndex::DeckA,
                band: EqBand::Low,
                db: -26.0,
                from_hardware: false,
            })
            .unwrap();
        cmd_tx
            .push(RtCommand::SetStemGain {
                deck: DeckIndex::DeckA,
                stem: StemKind::Bass,
                gain: 0.0,
                from_hardware: false,
            })
            .unwrap();
        cmd_tx
            .push(RtCommand::SetFilterNorm {
                deck: DeckIndex::DeckA,
                norm: 0.7,
                from_hardware: false,
            })
            .unwrap();
        cmd_tx
            .push(RtCommand::SetDubEchoSend {
                deck: DeckIndex::DeckA,
                send: 0.55,
            })
            .unwrap();
        core.process_interleaved_pure(&mut out, 2);
        assert!((core.decks[0].eq.gains_db().0 + 26.0).abs() < 1e-4);
        assert!((core.decks[0].stem_gains[1].target() - 0.0).abs() < 1e-4);
        assert!((core.decks[0].filter.current_norm() - 0.7).abs() < 1e-4);
        assert!((core.decks[0].fx_dub_echo_send.target() - 0.55).abs() < 1e-4);

        // Load Track 3 onto off-air Deck A -> must reset EQ, Stems, Filter, and Dub Echo cleanly to unity!
        load_tx
            .push(LoadedDeckAsset {
                deck: DeckIndex::DeckA,
                track: t3,
                shift_override: false,
            })
            .unwrap();
        core.process_interleaved_pure(&mut out, 2);
        while let Ok(r) = retire_rx.pop() {
            drop(r);
        }
        assert_eq!(core.decks[0].eq.gains_db(), (0.0, 0.0, 0.0));
        assert_eq!(core.decks[0].eq.kills(), (false, false, false));
        assert!((core.decks[0].filter.current_norm() - 0.0).abs() < 1e-6);
        for s in 0..4 {
            assert!((core.decks[0].stem_gains[s].current() - 1.0).abs() < 1e-6);
        }
        assert!((core.decks[0].fx_dub_echo_send.current() - 0.0).abs() < 1e-6);

        // Verify Handle-level alternating A -> B and B -> A custom choreography staging clears HumanOverrideBitmask
        let mut engine = OpenDjEngineHandle::new(EngineConfig {
            sample_rate: 48_000,
            buffer_frames: 128,
            prefer_hardware_audio: false,
            require_explicit_approve: false,
        });
        engine
            .dispatch_command(RtCommand::SetChannelFader {
                deck: DeckIndex::DeckA,
                value: 0.9,
                from_hardware: true,
            })
            .unwrap();
        let start = std::time::Instant::now();
        while engine.human_override().load() == 0 && start.elapsed() < std::time::Duration::from_millis(250) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_ne!(engine.human_override().load(), 0);

        let a_to_b = engine.analyze_deck_transition(DeckIndex::DeckA, DeckIndex::DeckB, 16, None, None);
        let tx1 = engine
            .stage_custom_choreography(
                DeckIndex::DeckA,
                4,
                16,
                "AutoMix 1: A -> B".to_string(),
                &a_to_b.choreography_lanes,
            )
            .expect("stage A->B");
        assert_eq!(engine.human_override().load(), 0);
        engine.abort_transaction(&tx1).unwrap();

        let b_to_a = engine.analyze_deck_transition(DeckIndex::DeckB, DeckIndex::DeckA, 16, None, None);
        let tx2 = engine
            .stage_custom_choreography(
                DeckIndex::DeckB,
                4,
                16,
                "AutoMix 2: B -> A".to_string(),
                &b_to_a.choreography_lanes,
            )
            .expect("stage B->A");
        assert_eq!(engine.human_override().load(), 0);
        assert_ne!(tx1, tx2);
    }

    #[test]
    fn test_region_overdub_sample_locked_and_retired_cleanly() {
        use crate::track::apply_overdub_edge_fades;
        let sr = 48_000_u32;
        let (mut core, mut cmd_tx, _auto_tx, mut load_tx, mut ov_tx, mut retire_rx, _ev_rx) =
            make_headless_rt_harness_full(sr, 128);
        let mut out = [0.0_f32; 256];

        // Load a 4.0 s silent base track so output energy reflects ONLY the overdub region!
        let silent_base = Arc::new(DecodedTrack {
            track_id: 9001,
            sample_rate: sr,
            frames: vec![[0.0, 0.0]; (sr as usize) * 4],
            discrete_stems: None,
            original_bpm: 120.0,
            first_beat_sample: 0,
            integrated_lufs: -70.0,
            autogain_trim_db: 0.0,
            autogain_linear: 1.0,
        });
        load_tx
            .push(LoadedDeckAsset {
                deck: DeckIndex::DeckA,
                track: silent_base,
                shift_override: true,
            })
            .unwrap();

        // Build 1.0 s 440 Hz overdub with 15 ms cosine edge fades, scheduled at start_sec = 1.0 s
        let mut ov_frames = vec![[0.0_f32; 2]; sr as usize];
        for (i, slot) in ov_frames.iter_mut().enumerate() {
            let s = 0.6 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / (sr as f32)).sin();
            *slot = [s, s];
        }
        apply_overdub_edge_fades(&mut ov_frames, sr);
        ov_tx
            .push(LoadedOverdubAsset {
                deck: DeckIndex::DeckA,
                slot: 0,
                start_sample: sr as u64,
                gain: 0.9,
                vocal_pocket_carve: true,
                frames: Arc::new(ov_frames),
            })
            .unwrap();

        cmd_tx
            .push(RtCommand::SetKeyLock {
                deck: DeckIndex::DeckA,
                enabled: false,
            })
            .unwrap();
        cmd_tx
            .push(RtCommand::PlayToggle {
                deck: DeckIndex::DeckA,
                shift_override: true,
            })
            .unwrap();
        core.process_interleaved_pure(&mut out, 2);

        let block_rms = |buf: &[f32]| -> f32 {
            let sum: f32 = buf.iter().map(|x| x * x).sum();
            (sum / buf.len() as f32).sqrt()
        };

        // (a) Seek to 0.5 s (before start_sec = 1.0) -> 0.0 energy
        cmd_tx
            .push(RtCommand::SeekSample {
                deck: DeckIndex::DeckA,
                sample: sr as u64 / 2,
                shift_override: true,
            })
            .unwrap();
        for _ in 0..4 {
            core.process_interleaved_pure(&mut out, 2);
        }
        assert!(
            block_rms(&out) < 1e-6,
            "Expected 0.0 energy at 0.5s before overdub region, got {}",
            block_rms(&out)
        );

        // (b) Seek to 1.5 s (inside [1.0, 2.0) region; flush >3 ms TruePeakLimiter lookahead)
        cmd_tx
            .push(RtCommand::SeekSample {
                deck: DeckIndex::DeckA,
                sample: (sr as u64 * 3) / 2,
                shift_override: true,
            })
            .unwrap();
        for _ in 0..4 {
            core.process_interleaved_pure(&mut out, 2);
        }
        let mid_rms = block_rms(&out);
        assert!(
            mid_rms > 0.10,
            "Expected audible overdub energy at 1.5s, got {mid_rms}"
        );
        let snap_mid = core.snapshot_telemetry();
        assert!(snap_mid.decks[0].overdubs[0].loaded);
        assert!(snap_mid.decks[0].overdubs[0].active_now);

        // (c) Seek to 2.5 s (after region end; flush >20 ms LR4 EQ + 3 ms limiter ringout) -> 0.0 energy + active_now == false
        cmd_tx
            .push(RtCommand::SeekSample {
                deck: DeckIndex::DeckA,
                sample: (sr as u64 * 5) / 2,
                shift_override: true,
            })
            .unwrap();
        for _ in 0..10 {
            core.process_interleaved_pure(&mut out, 2);
        }
        assert!(
            block_rms(&out) < 1e-5,
            "Expected 0.0 energy at 2.5s after overdub region, got {}",
            block_rms(&out)
        );
        assert!(!core.snapshot_telemetry().decks[0].overdubs[0].active_now);

        // (d) Loading a new song onto Deck A clears old overdubs & retires them off Thread 1!
        let next_song = DecodedTrack::synthetic_beat_track(sr, 2.0, 126.0, 220.0);
        load_tx
            .push(LoadedDeckAsset {
                deck: DeckIndex::DeckA,
                track: next_song,
                shift_override: true,
            })
            .unwrap();
        core.process_interleaved_pure(&mut out, 2);

        let mut retired_track_count = 0_usize;
        let mut retired_overdub_count = 0_usize;
        while let Ok(r) = retire_rx.pop() {
            match r {
                RetiredAsset::Track(_) => retired_track_count += 1,
                RetiredAsset::Overdub(_) => retired_overdub_count += 1,
            }
        }
        assert_eq!(retired_track_count, 1);
        assert_eq!(retired_overdub_count, 1);
        assert!(!core.snapshot_telemetry().decks[0].overdubs[0].loaded);
    }

    #[test]
    fn choreography_rejects_unknown_deck_string() {
        use crate::choreography::{
            build_custom_choreography_tx, CustomKeyframe, CustomLaneEnvelope,
        };

        let bad_lanes = vec![CustomLaneEnvelope {
            deck: "deck_zebra".to_string(),
            target: "fader".to_string(),
            keyframes: vec![
                CustomKeyframe {
                    beat_offset: 0.0,
                    value: 0.0,
                    curve: None,
                },
                CustomKeyframe {
                    beat_offset: 4.0,
                    value: 1.0,
                    curve: None,
                },
            ],
        }];
        let err = build_custom_choreography_tx(
            "tx_bad_deck".to_string(),
            DeckIndex::DeckA,
            4,
            "Unknown deck rejection".to_string(),
            &bad_lanes,
        )
        .expect_err("unknown deck string must produce ValidationError, no silent deck_a coercion");
        match err {
            opendj_dsp::automation::ValidationError::InvalidTarget { target, .. } => {
                assert_eq!(target, "deck_zebra");
            }
            other => panic!("expected InvalidTarget, got {other:?}"),
        }

        // Positive case: mixed-casing deck string parses cleanly and produces a usable tx.
        let good_lanes = vec![CustomLaneEnvelope {
            deck: "DeckB".to_string(),
            target: "fader".to_string(),
            keyframes: vec![
                CustomKeyframe {
                    beat_offset: 0.0,
                    value: 0.0,
                    curve: None,
                },
                CustomKeyframe {
                    beat_offset: 8.0,
                    value: 1.0,
                    curve: None,
                },
            ],
        }];
        let tx = build_custom_choreography_tx(
            "tx_good_deck".to_string(),
            DeckIndex::DeckA,
            4,
            "Mixed casing accepted".to_string(),
            &good_lanes,
        )
        .expect("DeckB casing must parse");
        assert!(tx
            .envelopes
            .iter()
            .any(|e| e.target == "deck_b.fader"));
    }

    #[test]
    fn test_overdub_vocal_pocket_instrument_selection_and_attenuation() {
        use crate::track::should_carve_overdub_vocal_pocket;
        assert!(should_carve_overdub_vocal_pocket("stem_other"));
        assert!(should_carve_overdub_vocal_pocket("violin"));
        assert!(should_carve_overdub_vocal_pocket("electric_guitar"));
        assert!(should_carve_overdub_vocal_pocket("guitar_and_drums"));
        assert!(!should_carve_overdub_vocal_pocket("stem_vocals"));
        assert!(!should_carve_overdub_vocal_pocket("stem_drums"));
        assert!(!should_carve_overdub_vocal_pocket("stem_bass"));
        assert!(!should_carve_overdub_vocal_pocket("drums"));

        let sr = 48_000_u32;
        let (mut core, mut cmd_tx, _auto_tx, mut load_tx, mut ov_tx, _retire_rx, _ev_rx) =
            make_headless_rt_harness_full(sr, 128);
        let mut out = [0.0_f32; 256];

        let silent_base = Arc::new(DecodedTrack {
            track_id: 9002,
            sample_rate: sr,
            frames: vec![[0.0, 0.0]; (sr as usize) * 2],
            discrete_stems: None,
            original_bpm: 120.0,
            first_beat_sample: 0,
            integrated_lufs: -70.0,
            autogain_trim_db: 0.0,
            autogain_linear: 1.0,
        });
        load_tx
            .push(LoadedDeckAsset {
                deck: DeckIndex::DeckA,
                track: silent_base,
                shift_override: true,
            })
            .unwrap();
        cmd_tx
            .push(RtCommand::SetKeyLock {
                deck: DeckIndex::DeckA,
                enabled: false,
            })
            .unwrap();
        cmd_tx
            .push(RtCommand::PlayToggle {
                deck: DeckIndex::DeckA,
                shift_override: true,
            })
            .unwrap();

        // Pure 1850 Hz centered tone (where the -2.8 dB Mid vocal-pocket peaking cut sits)
        let mut tone_1850 = Vec::with_capacity(sr as usize);
        for i in 0..(sr as usize) {
            let s = 0.4 * (2.0 * std::f32::consts::PI * 1850.0 * (i as f32) / (sr as f32)).sin();
            tone_1850.push([s, s]);
        }
        let tone_arc = Arc::new(tone_1850);

        let measure_rms = |core_ref: &mut Box<RtEngineCore>, cmd_tx_ref: &mut rtrb::Producer<RtCommand>, out_buf: &mut [f32; 256]| -> f32 {
            cmd_tx_ref
                .push(RtCommand::SeekSample {
                    deck: DeckIndex::DeckA,
                    sample: 0,
                    shift_override: true,
                })
                .unwrap();
            for _ in 0..8 {
                core_ref.process_interleaved_pure(out_buf, 2);
            }
            let sum: f32 = out_buf.iter().map(|x| x * x).sum();
            (sum / out_buf.len() as f32).sqrt()
        };

        // 1. "stem_vocals" => vocal_pocket_carve = false (un-carved at 1850 Hz)
        ov_tx
            .push(LoadedOverdubAsset {
                deck: DeckIndex::DeckA,
                slot: 0,
                start_sample: 0,
                gain: 1.0,
                vocal_pocket_carve: should_carve_overdub_vocal_pocket("stem_vocals"),
                frames: Arc::clone(&tone_arc),
            })
            .unwrap();
        let vocal_rms = measure_rms(&mut core, &mut cmd_tx, &mut out);

        // 2. "stem_other" => vocal_pocket_carve = true (-2.8 dB at 1850 Hz Mid)
        ov_tx
            .push(LoadedOverdubAsset {
                deck: DeckIndex::DeckA,
                slot: 0,
                start_sample: 0,
                gain: 1.0,
                vocal_pocket_carve: should_carve_overdub_vocal_pocket("stem_other"),
                frames: tone_arc,
            })
            .unwrap();
        let other_rms = measure_rms(&mut core, &mut cmd_tx, &mut out);

        let attenuation_db = 20.0 * (vocal_rms / other_rms.max(1e-9)).log10();
        assert!(
            attenuation_db > 2.2 && attenuation_db < 3.4,
            "Expected ~2.8 dB 1850 Hz Mid pocket cut for stem_other vs stem_vocals, got {attenuation_db:.2} dB"
        );
    }
}
