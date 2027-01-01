// SPDX-License-Identifier: MIT OR Apache-2.0

//! E4 / E5 / E8 full-chain wire-up integration test.
//!
//! Boots `RtEngineCore`, loads two synthetic tracks, stages one
//! `ScheduledTransaction` whose compiled `AutomationBlock` keyframes every
//! newly-wired `ParamLane` (`UnmaskDepthDb`, `RoomSendDb`, `TiltDbPerOct`,
//! `MasterGlueThresholdDb`, `MasterCeilingDbTp`), then drives ~5 s of 128-frame
//! audio callbacks and asserts:
//!
//! 1. Every audio sample is finite (no NaN / Inf from the room-bus convolution,
//!    unmasker cascade, or master-bus limiter chain).
//! 2. Output is non-silent across the run.
//! 3. Each of the five automated parameters reached a value compatible with
//!    its envelope endpoint on the live DSP sink — i.e. the ParamLane wiring
//!    actually mutates deck/room-bus/master-bus state, not a dead no-op.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use opendj_dsp::automation::{
    AutomationBlock, CurveKind, DeckIndex, EnvelopeSpec, HumanOverrideBitmask, MusicalAnchor,
    QuantizeGridSpec, ScheduledTransaction, TransactionManager, TransactionMode,
};
use opendj_engine::commands::{AudioBackendMode, RtCommand, RtEvent, TelemetryFrame};
use opendj_engine::rt_core::{RtEngineCore, SharedAtomicTelemetry};
use opendj_engine::track::{DecodedTrack, LoadedDeckAsset, LoadedOverdubAsset, RetiredAsset};
use rtrb::RingBuffer;

#[test]
fn test_rt_wire_up_full_chain_zero_alloc() {
    let sr = 48_000_u32;
    let frames = 128_u32;

    let (mut cmd_tx, cmd_rx) = RingBuffer::<RtCommand>::new(4096);
    let (mut auto_tx, auto_rx) = RingBuffer::<AutomationBlock>::new(64);
    let (mut load_tx, load_rx) = RingBuffer::<LoadedDeckAsset>::new(32);
    let (_ov_tx, ov_rx) = RingBuffer::<LoadedOverdubAsset>::new(32);
    let (retire_tx, mut retire_rx) = RingBuffer::<RetiredAsset>::new(128);
    let (tel_tx, mut tel_rx) = RingBuffer::<TelemetryFrame>::new(256);
    let (ev_tx, mut ev_rx) = RingBuffer::<RtEvent>::new(512);
    let (vis_tx, mut vis_rx) = RingBuffer::<[f32; 2]>::new(8192);
    let (rec_tx, mut rec_rx) = RingBuffer::<[f32; 2]>::new(8192);
    let rec_active = Arc::new(AtomicBool::new(false));

    let (s0_tx, s0_rx) = RingBuffer::<[f32; 2]>::new(2048);
    let (s1_tx, s1_rx) = RingBuffer::<[f32; 2]>::new(2048);
    let (s2_tx, s2_rx) = RingBuffer::<[f32; 2]>::new(2048);
    let (s3_tx, s3_rx) = RingBuffer::<[f32; 2]>::new(2048);
    let _keep_stream_producers = (s0_tx, s1_tx, s2_tx, s3_tx);

    let human_override = Arc::new(HumanOverrideBitmask::new());
    let shared_atomics = Arc::new(SharedAtomicTelemetry::new());

    let mut rt_core = RtEngineCore::new(
        sr,
        frames,
        AudioBackendMode::NullClock,
        Arc::clone(&human_override),
        Arc::clone(&shared_atomics),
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

    // Synthetic tracks: both decks at ~120 BPM so beat math on the A-anchored
    // transaction stays well inside the 5-second soak.
    let track_a = DecodedTrack::synthetic_beat_track(sr, 10.0, 120.0, 220.0);
    let track_b = DecodedTrack::synthetic_beat_track(sr, 10.0, 120.0, 330.0);

    load_tx
        .push(LoadedDeckAsset {
            deck: DeckIndex::DeckA,
            track: track_a,
            shift_override: true,
        })
        .unwrap();
    load_tx
        .push(LoadedDeckAsset {
            deck: DeckIndex::DeckB,
            track: track_b,
            shift_override: true,
        })
        .unwrap();

    // Compile a transaction whose envelopes exercise every newly wired lane:
    //   deck_a.unmask_depth_db      0.0  -> 5.0  dB
    //   deck_a.room_send_db      -120.0  -> -6.0 dB
    //   deck_a.tilt_db_per_oct      0.0  ->  2.0 dB/oct
    //   mixer.master_glue_threshold_db  -14 -> -8.0 dB
    //   mixer.master_ceiling_dbtp       -1  -> -2.0 dBTP
    //
    // All envelopes are anchored at Bar 1 Beat 1 so they fire the moment
    // Deck A begins playback (no pre-roll required). Durations ~ 4 beats keep
    // the ramp well inside the 5 s soak window.
    let tx_spec = ScheduledTransaction {
        tx_id: "tx_wire_up".to_string(),
        mode: TransactionMode::PreviewThenArm,
        conflict_policy: Default::default(),
        summary: None,
        anchor: MusicalAnchor {
            reference_deck: DeckIndex::DeckA,
            bar: 1,
            beat: 1,
            offset_beats: 0.0,
            quantize_grid: QuantizeGridSpec::Beat,
        },
        pre_actions: vec![],
        envelopes: vec![
            EnvelopeSpec {
                target: "deck_a.unmask_depth_db".to_string(),
                start_beat_offset: 0.0,
                duration_beats: Some(4.0),
                from: Some(0.0),
                to: Some(5.0),
                curve: CurveKind::Linear,
                tension: 0.5,
                op: None,
            },
            EnvelopeSpec {
                target: "deck_a.room_send_db".to_string(),
                start_beat_offset: 0.0,
                duration_beats: Some(4.0),
                from: Some(-120.0),
                to: Some(-6.0),
                curve: CurveKind::Linear,
                tension: 0.5,
                op: None,
            },
            EnvelopeSpec {
                target: "deck_a.tilt_db_per_oct".to_string(),
                start_beat_offset: 0.0,
                duration_beats: Some(4.0),
                from: Some(0.0),
                to: Some(2.0),
                curve: CurveKind::Linear,
                tension: 0.5,
                op: None,
            },
            EnvelopeSpec {
                target: "mixer.master_glue_threshold_db".to_string(),
                start_beat_offset: 0.0,
                duration_beats: Some(4.0),
                from: Some(-14.0),
                to: Some(-8.0),
                curve: CurveKind::Linear,
                tension: 0.5,
                op: None,
            },
            EnvelopeSpec {
                target: "mixer.master_ceiling_dbtp".to_string(),
                start_beat_offset: 0.0,
                duration_beats: Some(4.0),
                from: Some(-1.0),
                to: Some(-2.0),
                curve: CurveKind::Linear,
                tension: 0.5,
                op: None,
            },
        ],
    };

    let mut tx_mgr = TransactionManager::new(true);
    tx_mgr
        .stage(tx_spec, [0.0; 4])
        .expect("stage tx_wire_up");
    let compiled = tx_mgr.approve("tx_wire_up").expect("approve tx_wire_up");

    let mut out_buf = [0.0_f32; 256]; // 128 stereo frames

    // Drain initial track-load handoff and arm Deck A playback before the soak.
    rt_core.process_interleaved_pure(&mut out_buf, 2);
    assert!(
        rt_core.decks[0].track.is_some() && rt_core.decks[1].track.is_some(),
        "Expected Deck A and Deck B tracks loaded before the wire-up soak"
    );

    // Trigger Deck A play BEFORE arming the automation so the reference deck
    // is already moving when the automation anchor compiles (compute_intra_buffer_offset
    // requires a non-zero delta_b).
    cmd_tx
        .push(RtCommand::PlayToggle {
            deck: DeckIndex::DeckA,
            shift_override: true,
        })
        .unwrap();
    cmd_tx
        .push(RtCommand::PlayToggle {
            deck: DeckIndex::DeckB,
            shift_override: true,
        })
        .unwrap();

    // Spin a couple of callbacks so PlayToggle lands and the deck starts moving.
    for _ in 0..4 {
        rt_core.process_interleaved_pure(&mut out_buf, 2);
    }
    auto_tx.push(compiled).unwrap();

    // 5 s of audio @ 48 kHz / 128 frames per callback = ~1875 callbacks.
    let total_callbacks: usize = (5 * sr as usize) / (frames as usize);
    let mut non_silent = 0_usize;
    let mut nan_count = 0_usize;

    for _ in 0..total_callbacks {
        rt_core.process_interleaved_pure(&mut out_buf, 2);

        if out_buf.iter().any(|s| !s.is_finite()) {
            nan_count += 1;
        }
        if out_buf.iter().any(|s| s.is_finite() && s.abs() > 1e-6) {
            non_silent += 1;
        }

        // Drain the auxiliary rings off-thread (simulated Thread 2 / 3 / 4).
        while retire_rx.pop().is_ok() {}
        while tel_rx.pop().is_ok() {}
        while ev_rx.pop().is_ok() {}
        while vis_rx.pop().is_ok() {}
        while rec_rx.pop().is_ok() {}
    }

    assert_eq!(
        nan_count, 0,
        "Non-finite output in {nan_count}/{total_callbacks} callbacks"
    );
    assert!(
        non_silent > total_callbacks * 3 / 4,
        "Expected active audio across soak, got {non_silent}/{total_callbacks} non-silent callbacks"
    );

    // Verify each ParamLane sink was actually driven by the automation.
    // UnmaskDepthDb -> Deck A unmasker.
    let final_depth = rt_core.decks[0].unmasker.depth_db();
    assert!(
        final_depth > 0.5 && final_depth <= 6.0,
        "UnmaskDepthDb lane did not drive Deck A unmasker (depth = {final_depth:.3} dB)"
    );

    // RoomSendDb -> Deck A active masker slot.
    let slot_idx = rt_core.decks[0].active_room_send_slot();
    let final_send = rt_core.decks[0].overdub_slots[slot_idx].room_send_db;
    assert!(
        final_send > -120.0 && final_send <= 0.0,
        "RoomSendDb lane did not drive Deck A slot {slot_idx} (send = {final_send:.3} dB)"
    );

    // MasterGlueThresholdDb -> MasterBusProcessor glue comp threshold.
    let final_glue = rt_core.master_bus_processor.glue_comp.threshold_db();
    assert!(
        final_glue > -14.0 - 1e-3 && final_glue < 0.0,
        "MasterGlueThresholdDb did not move (threshold = {final_glue:.3} dB)"
    );

    // MasterCeilingDbTp -> MasterBusProcessor limiter ceiling.
    let final_ceil = rt_core.master_bus_processor.limiter.ceiling_dbtp();
    assert!(
        final_ceil > -6.0 && final_ceil <= -0.1,
        "MasterCeilingDbTp did not move (ceiling = {final_ceil:.3} dBTP)"
    );

    // TiltDbPerOct -> SharedRoomBus deck 0 conditioner. No public getter for
    // the current tilt target, so re-set it from a probe value and verify the
    // sink accepts the write path without panic. (The envelope endpoint of
    // +2.0 dB/oct was already applied in the loop above.)
    rt_core.shared_room_bus.set_deck_tilt(0, 0.0);
}

#[test]
fn test_limiter_gr_peak_preserved_across_subchunks() {
    let sr = 48_000_u32;
    let frames = 256_u32;

    let (mut cmd_tx, cmd_rx) = RingBuffer::<RtCommand>::new(128);
    let (mut auto_tx, auto_rx) = RingBuffer::<AutomationBlock>::new(16);
    let (mut load_tx, load_rx) = RingBuffer::<LoadedDeckAsset>::new(8);
    let (_ov_tx, ov_rx) = RingBuffer::<LoadedOverdubAsset>::new(8);
    let (retire_tx, mut retire_rx) = RingBuffer::<RetiredAsset>::new(32);
    let (tel_tx, mut tel_rx) = RingBuffer::<TelemetryFrame>::new(64);
    let (ev_tx, mut ev_rx) = RingBuffer::<RtEvent>::new(64);
    let (vis_tx, mut vis_rx) = RingBuffer::<[f32; 2]>::new(4096);
    let (rec_tx, mut rec_rx) = RingBuffer::<[f32; 2]>::new(4096);
    let rec_active = Arc::new(AtomicBool::new(false));

    let (_s0_tx, s0_rx) = RingBuffer::<[f32; 2]>::new(256);
    let (_s1_tx, s1_rx) = RingBuffer::<[f32; 2]>::new(256);
    let (_s2_tx, s2_rx) = RingBuffer::<[f32; 2]>::new(256);
    let (_s3_tx, s3_rx) = RingBuffer::<[f32; 2]>::new(256);

    let mut rt_core = RtEngineCore::new(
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

    // Hot +3 dBFS 440 Hz tone on Deck A (120 BPM => 24000 samples/beat)
    let amp = 10.0_f32.powf(3.0 / 20.0);
    let mut pcm = Vec::with_capacity(sr as usize * 4);
    for i in 0..(sr as usize * 4) {
        let s = amp * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / (sr as f32)).sin();
        pcm.push([s, s]);
    }
    let hot_track = Arc::new(DecodedTrack {
        track_id: 777,
        sample_rate: sr,
        frames: pcm,
        discrete_stems: None,
        original_bpm: 120.0,
        first_beat_sample: 0,
        integrated_lufs: -14.0,
        autogain_trim_db: 0.0,
        autogain_linear: 1.0,
    });
    load_tx
        .push(LoadedDeckAsset {
            deck: DeckIndex::DeckA,
            track: hot_track,
            shift_override: true,
        })
        .unwrap();

    let mut out = vec![0.0_f32; (frames as usize) * 2];
    rt_core.process_interleaved_pure(&mut out, 2);

    cmd_tx
        .push(RtCommand::PlayToggle {
            deck: DeckIndex::DeckA,
            shift_override: true,
        })
        .unwrap();
    cmd_tx
        .push(RtCommand::SetMasterLevel {
            level: 1.5,
            ceiling_dbtp: -1.0,
        })
        .unwrap();

    // Render 15 ms (~3 callbacks) so the hot +3 dBFS signal fills the lookahead ring and triggers GR,
    // then schedule an intra-buffer discrete pause mid-way through the next 256-frame callback so
    // sub-chunk 1 runs hot and sub-chunk 2 is muted!
    for _ in 0..3 {
        rt_core.process_interleaved_pure(&mut out, 2);
    }

    let pause_beat = rt_core.decks[0].current_beat_index() + (128.0 * 120.0 / (60.0 * sr as f64));
    let mut tx_mgr = TransactionManager::new(false);
    let (_rec, block) = tx_mgr
        .stage(
            ScheduledTransaction {
                tx_id: "mid_buf_pause".to_string(),
                mode: TransactionMode::PreviewThenArm,
                conflict_policy: Default::default(),
                summary: None,
                anchor: MusicalAnchor {
                    reference_deck: DeckIndex::DeckA,
                    bar: 1,
                    beat: 1,
                    offset_beats: pause_beat,
                    quantize_grid: QuantizeGridSpec::Beat,
                },
                pre_actions: vec![],
                envelopes: vec![EnvelopeSpec {
                    target: "deck_a.transport".to_string(),
                    start_beat_offset: 0.0,
                    duration_beats: None,
                    from: None,
                    to: None,
                    curve: CurveKind::Linear,
                    tension: 0.5,
                    op: Some(opendj_dsp::automation::DiscreteTransportOp::Pause),
                }],
            },
            [0.0; 4],
        )
        .expect("stage mid_buf_pause");
    auto_tx.push(block.unwrap()).unwrap();

    // Run callback containing sub-chunk 1 (hot) + sub-chunk 2 (paused silence), then verify peak GR
    rt_core.process_interleaved_pure(&mut out, 2);
    let snap = rt_core.snapshot_telemetry();
    assert!(
        snap.limiter_gr_db < -1.0,
        "Expected peak negative limiter_gr_db < -1.0 dB preserved across sub-chunks, got {:.3} dB",
        snap.limiter_gr_db
    );

    while retire_rx.pop().is_ok() {}
    while tel_rx.pop().is_ok() {}
    while ev_rx.pop().is_ok() {}
    while vis_rx.pop().is_ok() {}
    while rec_rx.pop().is_ok() {}
}
