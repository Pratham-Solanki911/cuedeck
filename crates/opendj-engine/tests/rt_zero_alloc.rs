// SPDX-License-Identifier: MIT OR Apache-2.0

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use opendj_dsp::automation::{
    AutomationBlock, CurveKind, DeckIndex, DiscreteTransportOp, EnvelopeSpec,
    HumanOverrideBitmask, MusicalAnchor, QuantizeGridSpec, ScheduledTransaction,
    TransactionManager, TransactionMode,
};
use opendj_engine::commands::{AudioBackendMode, EqBand, RtCommand, RtEvent, TelemetryFrame};
use opendj_engine::rt_core::{RtEngineCore, SharedAtomicTelemetry};
use opendj_engine::track::{DecodedTrack, LoadedDeckAsset, LoadedOverdubAsset, RetiredAsset};
use rtrb::RingBuffer;

struct CountingRtAllocator;

static RT_ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static RT_DEALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static IN_RT_CALLBACK: Cell<bool> = const { Cell::new(false) };
}

unsafe impl GlobalAlloc for CountingRtAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        IN_RT_CALLBACK.with(|flag| {
            if flag.get() {
                RT_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        IN_RT_CALLBACK.with(|flag| {
            if flag.get() {
                RT_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        IN_RT_CALLBACK.with(|flag| {
            if flag.get() {
                RT_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
                RT_DEALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        IN_RT_CALLBACK.with(|flag| {
            if flag.get() {
                RT_DEALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            }
        });
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingRtAllocator = CountingRtAllocator;

struct RtCallbackGuard;

impl RtCallbackGuard {
    #[inline]
    fn enter() -> Self {
        IN_RT_CALLBACK.with(|f| f.set(true));
        Self
    }
}

impl Drop for RtCallbackGuard {
    #[inline]
    fn drop(&mut self) {
        IN_RT_CALLBACK.with(|f| f.set(false));
    }
}

#[test]
fn test_rt_callback_zero_alloc() {
    let sr = 48_000_u32;
    let frames = 128_u32;

    let (mut cmd_tx, cmd_rx) = RingBuffer::<RtCommand>::new(4096);
    let (mut auto_tx, auto_rx) = RingBuffer::<AutomationBlock>::new(64);
    let (mut load_tx, load_rx) = RingBuffer::<LoadedDeckAsset>::new(32);
    let (mut ov_tx, ov_rx) = RingBuffer::<LoadedOverdubAsset>::new(32);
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

    // Pre-decode synthetic tracks on simulated Thread 2
    let track_a = DecodedTrack::synthetic_beat_track(sr, 12.0, 128.0, 220.0);
    let track_b = DecodedTrack::synthetic_beat_track(sr, 12.0, 126.0, 330.0);
    let mut ov_pcm = vec![[0.0_f32; 2]; (sr as usize) * 8];
    for (i, slot) in ov_pcm.iter_mut().enumerate() {
        let s = 0.2 * (2.0 * std::f32::consts::PI * 660.0 * (i as f32) / (sr as f32)).sin();
        *slot = [s, -s * 0.5];
    }
    let ov_asset = LoadedOverdubAsset {
        deck: DeckIndex::DeckA,
        slot: 0,
        start_sample: 0,
        gain: 0.75,
        vocal_pocket_carve: true,
        frames: Arc::new(ov_pcm),
    };

    // Pre-compile two ScheduledTransaction AutomationBlocks on simulated Thread 4
    let mut tx_mgr = TransactionManager::new(true);
    let tx1 = ScheduledTransaction {
        tx_id: "tx_soak_1".to_string(),
        mode: TransactionMode::PreviewThenArm,
        conflict_policy: Default::default(),
        summary: None,
        anchor: MusicalAnchor {
            reference_deck: DeckIndex::DeckA,
            bar: 2,
            beat: 1,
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
                duration_beats: Some(8.0),
                from: Some(0.0),
                to: Some(1.0),
                curve: CurveKind::SCurve,
                tension: 0.65,
                op: None,
            },
            EnvelopeSpec {
                target: "deck_a.stem.bass.gain".to_string(),
                start_beat_offset: 4.0,
                duration_beats: Some(0.25),
                from: Some(1.0),
                to: Some(0.0),
                curve: CurveKind::EqualPowerCut,
                tension: 0.5,
                op: None,
            },
            EnvelopeSpec {
                target: "deck_b.stem.bass.gain".to_string(),
                start_beat_offset: 4.0,
                duration_beats: Some(0.25),
                from: Some(0.0),
                to: Some(1.0),
                curve: CurveKind::EqualPowerIn,
                tension: 0.5,
                op: None,
            },
            EnvelopeSpec {
                target: "deck_a.fx.dub_echo.send".to_string(),
                start_beat_offset: 2.0,
                duration_beats: Some(6.0),
                from: Some(0.0),
                to: Some(0.6),
                curve: CurveKind::Exponential,
                tension: 0.5,
                op: None,
            },
        ],
    };
    tx_mgr.stage(tx1, [0.0; 4]).unwrap();
    let compiled_block = tx_mgr.approve("tx_soak_1").unwrap();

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
    ov_tx.push(ov_asset).unwrap();

    let mut out_buf = [0.0_f32; 256]; // 128 stereo frames

    // Drain initial TrackLoad handoffs cleanly and verify both decks are loaded before the zero-alloc soak
    rt_core.process_interleaved_pure(&mut out_buf, 2);
    assert!(
        rt_core.decks[0].track.is_some() && rt_core.decks[1].track.is_some(),
        "Expected Deck A and Deck B tracks loaded before soak"
    );

    RT_ALLOC_COUNT.store(0, Ordering::SeqCst);
    RT_DEALLOC_COUNT.store(0, Ordering::SeqCst);

    const TOTAL_CALLBACKS: usize = 100_000;
    let mut non_silent_callbacks = 0_usize;
    let mut nan_callbacks = 0_usize;

    for cb in 0..TOTAL_CALLBACKS {
        // Simulated UI / AI / Disk worker actions outside Thread 1
        match cb {
            1 => {
                // CDJ Cue Hold -> Play Latch + Keylock time-stretch + semitone shift
                cmd_tx
                    .push(RtCommand::SetPitchRatio {
                        deck: DeckIndex::DeckA,
                        ratio: 1.035,
                        from_hardware: false,
                    })
                    .unwrap();
                cmd_tx
                    .push(RtCommand::SetKeyLock {
                        deck: DeckIndex::DeckA,
                        enabled: true,
                    })
                    .unwrap();
                cmd_tx
                    .push(RtCommand::SetSemitoneShift {
                        deck: DeckIndex::DeckA,
                        semitones: 2.0,
                    })
                    .unwrap();
                cmd_tx
                    .push(RtCommand::CueDown {
                        deck: DeckIndex::DeckA,
                        shift_override: false,
                    })
                    .unwrap();
            }
            5 => {
                cmd_tx
                    .push(RtCommand::PlayToggle {
                        deck: DeckIndex::DeckA,
                        shift_override: false,
                    })
                    .unwrap();
            }
            8 => {
                cmd_tx
                    .push(RtCommand::CueUp {
                        deck: DeckIndex::DeckA,
                    })
                    .unwrap();
                auto_tx.push(compiled_block).unwrap();
            }
            400 => {
                // Engage 4-beat Auto-Loop on Deck A while actively playing (exercises continuous 3 ms loop wraps!)
                cmd_tx
                    .push(RtCommand::AutoLoop {
                        deck: DeckIndex::DeckA,
                        beats: 4.0,
                    })
                    .unwrap();
            }
            1_800 => {
                // Human touches Deck B Fader mid-automation -> atomic 5 ms takeover + loop Deck B!
                cmd_tx
                    .push(RtCommand::SetChannelFader {
                        deck: DeckIndex::DeckB,
                        value: 0.85,
                        from_hardware: false,
                    })
                    .unwrap();
                cmd_tx
                    .push(RtCommand::AutoLoop {
                        deck: DeckIndex::DeckB,
                        beats: 4.0,
                    })
                    .unwrap();
            }
            12_000 => {
                // Halve loop (/2) + LR4 EQ + Filter sweep
                cmd_tx
                    .push(RtCommand::LoopScale {
                        deck: DeckIndex::DeckA,
                        factor: 0.5,
                    })
                    .unwrap();
                cmd_tx
                    .push(RtCommand::SetEqBandDb {
                        deck: DeckIndex::DeckA,
                        band: EqBand::Low,
                        db: -18.0,
                        from_hardware: false,
                    })
                    .unwrap();
                cmd_tx
                    .push(RtCommand::SetFilterNorm {
                        deck: DeckIndex::DeckA,
                        norm: 0.35,
                        from_hardware: false,
                    })
                    .unwrap();
                cmd_tx
                    .push(RtCommand::SetAutoCarve {
                        enabled: true,
                        vocal_duck_db: -4.5,
                        bass_duck_db: -4.0,
                    })
                    .unwrap();
                cmd_tx
                    .push(RtCommand::SetDubEchoSend {
                        deck: DeckIndex::DeckA,
                        send: 0.35,
                    })
                    .unwrap();
            }
            20_000 => {
                // Vinyl Scrub with Slip + Platter flick release
                cmd_tx
                    .push(RtCommand::ScrubStart {
                        deck: DeckIndex::DeckA,
                        slip_override: true,
                    })
                    .unwrap();
                cmd_tx
                    .push(RtCommand::ScrubMove {
                        deck: DeckIndex::DeckA,
                        velocity: -3.2,
                    })
                    .unwrap();
            }
            22_000 => {
                cmd_tx
                    .push(RtCommand::ScrubMove {
                        deck: DeckIndex::DeckA,
                        velocity: 4.5,
                    })
                    .unwrap();
            }
            24_000 => {
                cmd_tx
                    .push(RtCommand::ScrubEnd {
                        deck: DeckIndex::DeckA,
                    })
                    .unwrap();
            }
            35_000 => {
                // Momentary Censor / Slip-Reverse (-1.0x)
                cmd_tx
                    .push(RtCommand::CensorDown {
                        deck: DeckIndex::DeckA,
                    })
                    .unwrap();
            }
            38_000 => {
                cmd_tx
                    .push(RtCommand::CensorUp {
                        deck: DeckIndex::DeckA,
                    })
                    .unwrap();
            }
            50_000 => {
                // Sample-Exact Instant Doubles (Deck A -> Deck B, retiring Deck B's old track via retire_tx!)
                cmd_tx
                    .push(RtCommand::InstantDoubles {
                        source_deck: DeckIndex::DeckA,
                        target_deck: DeckIndex::DeckB,
                    })
                    .unwrap();
            }
            70_000 => {
                // Stutter Cue on Deck B + Split-Cue Mono matrix toggle
                cmd_tx
                    .push(RtCommand::StutterCueDown {
                        deck: DeckIndex::DeckB,
                    })
                    .unwrap();
                cmd_tx
                    .push(RtCommand::SetSplitCue {
                        enabled: true,
                        master_trim: 1.0,
                        pfl_trim: 0.9,
                        cue_master_mix: 0.25,
                    })
                    .unwrap();
            }
            85_000 => {
                // Shift + Esc Hardware Panic Override
                cmd_tx.push(RtCommand::PanicOverride).unwrap();
            }
            _ => {}
        }

        // === STRICT HARD-RT THREAD 1 EXECUTION SCOPE ===
        {
            let _guard = RtCallbackGuard::enter();
            rt_core.process_interleaved_pure(&mut out_buf, 2);
        }

        if out_buf.iter().any(|&s| !s.is_finite()) {
            nan_callbacks += 1;
        }
        if out_buf.iter().any(|&s| s.is_finite() && s.abs() > 1e-6) {
            non_silent_callbacks += 1;
        }

        // Simulated Thread 2 & Thread 3/4 draining retire/telemetry/event rings outside Thread 1
        if cb % 64 == 0 {
            while let Ok(retired) = retire_rx.pop() {
                drop(retired);
            }
            while tel_rx.pop().is_ok() {}
            while ev_rx.pop().is_ok() {}
            while vis_rx.pop().is_ok() {}
            while rec_rx.pop().is_ok() {}
        }
    }

    let alloc_count = RT_ALLOC_COUNT.load(Ordering::SeqCst);
    let dealloc_count = RT_DEALLOC_COUNT.load(Ordering::SeqCst);

    println!(
        "RT Zero-Alloc Verification: callbacks={} non_silent={} nan={} alloc_count={} dealloc_count={}",
        TOTAL_CALLBACKS, non_silent_callbacks, nan_callbacks, alloc_count, dealloc_count
    );

    assert_eq!(
        nan_callbacks, 0,
        "Non-finite audio samples occurred in {nan_callbacks} callbacks!"
    );
    assert!(
        non_silent_callbacks > 90_000,
        "Expected active audio across soak, got {non_silent_callbacks}"
    );
    assert_eq!(
        alloc_count, 0,
        "Hard-RT violation: {alloc_count} heap allocations occurred on Thread 1!"
    );
    assert_eq!(
        dealloc_count, 0,
        "Hard-RT violation: {dealloc_count} heap deallocations occurred on Thread 1!"
    );
}
