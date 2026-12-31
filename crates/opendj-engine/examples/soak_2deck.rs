// SPDX-License-Identifier: MIT OR Apache-2.0

use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::{Duration, Instant};

use opendj_dsp::automation::{
    CurveKind, DeckIndex, EnvelopeSpec, MusicalAnchor, QuantizeGridSpec, ScheduledTransaction,
    TransactionMode,
};
use opendj_dsp::crossfader::CrossfaderCurve;
use opendj_engine::commands::{EqBand, RtCommand};
use opendj_engine::{EngineConfig, OpenDjEngineHandle};

struct CliArgs {
    frames: u32,
    sample_rate: u32,
    duration_sec: u64,
    synthetic: bool,
    null_clock: bool,
    track_a: Option<PathBuf>,
    track_b: Option<PathBuf>,
    budget_us_override: Option<u32>,
}

fn parse_args() -> CliArgs {
    let mut args = CliArgs {
        frames: 128,
        sample_rate: 48_000,
        duration_sec: 10,
        synthetic: false,
        null_clock: false,
        track_a: None,
        track_b: None,
        budget_us_override: None,
    };

    let raw: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < raw.len() {
        match raw[i].as_str() {
            "--frames" if i + 1 < raw.len() => {
                args.frames = raw[i + 1].parse().unwrap_or(128);
                i += 2;
            }
            "--sample-rate" if i + 1 < raw.len() => {
                args.sample_rate = raw[i + 1].parse().unwrap_or(48_000);
                i += 2;
            }
            "--duration-sec" if i + 1 < raw.len() => {
                args.duration_sec = raw[i + 1].parse().unwrap_or(10);
                i += 2;
            }
            "--budget-us" if i + 1 < raw.len() => {
                args.budget_us_override = raw[i + 1].parse().ok();
                i += 2;
            }
            "--track-a" if i + 1 < raw.len() => {
                args.track_a = Some(PathBuf::from(&raw[i + 1]));
                i += 2;
            }
            "--track-b" if i + 1 < raw.len() => {
                args.track_b = Some(PathBuf::from(&raw[i + 1]));
                i += 2;
            }
            "--synthetic" => {
                args.synthetic = true;
                i += 1;
            }
            "--null-clock" => {
                args.null_clock = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }
    args
}

fn resolve_default_track(filename: &str) -> Option<PathBuf> {
    let candidates = [
        PathBuf::from(format!("..\\tracks\\{filename}")),
        PathBuf::from(format!("tracks\\{filename}")),
        PathBuf::from(format!("..\\..\\tracks\\{filename}")),
    ];
    candidates.into_iter().find(|p| p.exists())
}

fn write_synthetic_wav(path: &Path, sample_rate: u32, duration_sec: u32, bpm: f32, freq_hz: f32) {
    let total_frames = sample_rate * duration_sec;
    let channels: u16 = 2;
    let bits_per_sample: u16 = 16;
    let byte_rate = sample_rate * (channels as u32) * 2;
    let block_align: u16 = channels * 2;
    let data_bytes = total_frames * (block_align as u32);

    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16_u32.to_le_bytes());
    buf.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits_per_sample.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());

    let fpb = ((60.0 * (sample_rate as f32)) / bpm).round().max(1.0) as u32;
    for n in 0..total_frames {
        let t = (n as f32) / (sample_rate as f32);
        let tb = ((n % fpb) as f32) / (sample_rate as f32);
        let kick = (-tb * 26.0).exp() * (2.0 * std::f32::consts::PI * 60.0 * tb).sin();
        let tone = 0.25 * (2.0 * std::f32::consts::PI * freq_hz * t).sin();
        let s = ((0.65 * kick + tone).clamp(-0.95, 0.95) * 32767.0) as i16;
        buf.extend_from_slice(&s.to_le_bytes());
        buf.extend_from_slice(&s.to_le_bytes());
    }

    let mut f = fs::File::create(path).expect("create synthetic wav");
    f.write_all(&buf).expect("write synthetic wav");
}

fn main() -> ExitCode {
    let args = parse_args();

    let mut engine = OpenDjEngineHandle::new(EngineConfig {
        sample_rate: args.sample_rate,
        buffer_frames: args.frames,
        prefer_hardware_audio: !args.null_clock,
        require_explicit_approve: true,
    });

    let temp_dir = env::temp_dir().join("opencode");
    let _ = fs::create_dir_all(&temp_dir);

    let (path_a, path_b) = if args.synthetic {
        let pa = temp_dir.join("opendj_synth_a.wav");
        let pb = temp_dir.join("opendj_synth_b.wav");
        write_synthetic_wav(&pa, args.sample_rate, 16, 128.0, 220.0);
        write_synthetic_wav(&pb, args.sample_rate, 16, 126.0, 330.0);
        (pa, pb)
    } else {
        let pa = args
            .track_a
            .or_else(|| resolve_default_track("track1.wav"))
            .unwrap_or_else(|| {
                let p = temp_dir.join("opendj_synth_a.wav");
                write_synthetic_wav(&p, args.sample_rate, 16, 128.0, 220.0);
                p
            });
        let pb = args
            .track_b
            .or_else(|| resolve_default_track("track2.wav"))
            .unwrap_or_else(|| {
                let p = temp_dir.join("opendj_synth_b.wav");
                write_synthetic_wav(&p, args.sample_rate, 16, 126.0, 330.0);
                p
            });
        (pa, pb)
    };

    println!(
        "[OpenDJ Soak] Loading Deck A: {} | Deck B: {}",
        path_a.display(),
        path_b.display()
    );

    let load_a = engine
        .load_track_blocking(DeckIndex::DeckA, &path_a, true)
        .expect("failed to load Deck A track");
    let load_b = engine
        .load_track_blocking(DeckIndex::DeckB, &path_b, true)
        .expect("failed to load Deck B track");

    println!(
        "[OpenDJ Soak] Deck A: {:.1}s, {:.2} BPM, {:.1} LUFS (trim {:+.1} dB), L0={} texels",
        load_a.metadata.duration_sec,
        load_a.metadata.original_bpm,
        load_a.metadata.integrated_lufs,
        load_a.metadata.autogain_trim_db,
        load_a.waveform.levels[0].texel_count
    );
    println!(
        "[OpenDJ Soak] Deck B: {:.1}s, {:.2} BPM, {:.1} LUFS (trim {:+.1} dB), L0={} texels",
        load_b.metadata.duration_sec,
        load_b.metadata.original_bpm,
        load_b.metadata.integrated_lufs,
        load_b.metadata.autogain_trim_db,
        load_b.waveform.levels[0].texel_count
    );

    // Wait briefly for Thread 1 to pick up both loaded track assets, then start 2-deck performance
    thread::sleep(Duration::from_millis(30));

    // Exercise 2-deck playback, pitch/keylock, 16-beat loop wraps (so tracks never run out over 300s+), EQ, and ScheduledTransaction
    engine
        .dispatch_command(RtCommand::SetPitchRatio {
            deck: DeckIndex::DeckA,
            ratio: 1.02,
            from_hardware: false,
        })
        .unwrap();
    engine
        .dispatch_command(RtCommand::SetKeyLock {
            deck: DeckIndex::DeckA,
            enabled: true,
        })
        .unwrap();
    engine
        .dispatch_command(RtCommand::SetPitchRatio {
            deck: DeckIndex::DeckB,
            ratio: 0.985,
            from_hardware: false,
        })
        .unwrap();
    engine
        .dispatch_command(RtCommand::SetKeyLock {
            deck: DeckIndex::DeckB,
            enabled: true,
        })
        .unwrap();
    engine
        .dispatch_command(RtCommand::SetSemitoneShift {
            deck: DeckIndex::DeckB,
            semitones: 1.0,
        })
        .unwrap();
    engine
        .dispatch_command(RtCommand::SetCrossfaderCurve {
            curve: CrossfaderCurve::ConstantPower3dB,
            lag_mm: 1.0,
        })
        .unwrap();

    engine
        .dispatch_command(RtCommand::PlayToggle {
            deck: DeckIndex::DeckA,
            shift_override: true,
        })
        .unwrap();
    engine
        .dispatch_command(RtCommand::PlayToggle {
            deck: DeckIndex::DeckB,
            shift_override: true,
        })
        .unwrap();

    thread::sleep(Duration::from_millis(50));
    engine
        .dispatch_command(RtCommand::AutoLoop {
            deck: DeckIndex::DeckA,
            beats: 16.0,
        })
        .unwrap();
    engine
        .dispatch_command(RtCommand::AutoLoop {
            deck: DeckIndex::DeckB,
            beats: 16.0,
        })
        .unwrap();

    let actual_sr = engine.sample_rate();
    let actual_frames = engine.buffer_frames();
    let callback_period_us = ((actual_frames as u64 * 1_000_000) / (actual_sr.max(1) as u64)) as u32;
    let budget_us = args.budget_us_override.unwrap_or(callback_period_us);

    println!(
        "[OpenDJ Soak] Running for {}s | backend={:?} | sr={} Hz | frames={} | deadline={} us",
        args.duration_sec,
        engine.backend_mode(),
        actual_sr,
        actual_frames,
        budget_us
    );

    let start = Instant::now();
    let total_dur = Duration::from_secs(args.duration_sec);
    let mut next_report = Duration::from_secs(1);
    let mut step_counter = 0_u64;
    let mut max_peak_dbfs = -120.0_f32;

    while start.elapsed() < total_dur {
        thread::sleep(Duration::from_millis(250));
        let snap = engine.poll_telemetry();
        max_peak_dbfs = max_peak_dbfs.max(snap.master_peak_dbfs);

        // Periodically exercise EQ sweeps & Beat-Quantized ScheduledTransaction envelopes
        step_counter += 1;
        if step_counter % 8 == 0 {
            let phase = ((step_counter / 8) as f32 * 0.7).sin();
            let _ = engine.dispatch_command(RtCommand::SetEqBandDb {
                deck: DeckIndex::DeckA,
                band: EqBand::Low,
                db: phase * 3.0,
                from_hardware: false,
            });
        }
        if step_counter % 20 == 4 && snap.active_rt_transactions == 0 && snap.decks[0].bar <= 2 {
            let target_bar = snap.decks[0].bar + 1;
            let tx_id = format!("soak_tx_{step_counter}");
            let tx = ScheduledTransaction {
                tx_id: tx_id.clone(),
                mode: TransactionMode::PreviewThenArm,
                conflict_policy: Default::default(),
                summary: None,
                anchor: MusicalAnchor {
                    reference_deck: DeckIndex::DeckA,
                    bar: target_bar,
                    beat: 1,
                    offset_beats: 0.0,
                    quantize_grid: QuantizeGridSpec::Bar,
                },
                pre_actions: vec![],
                envelopes: vec![EnvelopeSpec {
                    target: "deck_b.eq.mid_db".to_string(),
                    start_beat_offset: 0.0,
                    duration_beats: Some(2.0),
                    from: Some(-3.0),
                    to: Some(0.0),
                    curve: CurveKind::SCurve,
                    tension: 0.5,
                    op: None,
                }],
            };
            if engine.stage_transaction(tx).is_ok() {
                let _ = engine.approve_transaction(&tx_id);
            }
        }

        if start.elapsed() >= next_report {
            let (p50_us, p99_us, max_us) =
                engine.shared_atomics().compute_latency_percentiles();
            let report_interval = if args.duration_sec >= 60 { 15 } else { 1 };
            println!(
                "  [t={:>3}s/{}s] cbs={} xruns={} p50={}us p99={}us max={}us master_peak={:.2}dBFS dbtp={:.2}dBTP",
                start.elapsed().as_secs(),
                args.duration_sec,
                snap.callbacks_executed,
                snap.xruns,
                p50_us,
                p99_us,
                max_us,
                snap.master_peak_dbfs,
                snap.master_true_peak_dbtp
            );
            next_report += Duration::from_secs(report_interval);
        }
    }

    let final_snap = engine.poll_telemetry();
    max_peak_dbfs = max_peak_dbfs.max(final_snap.master_peak_dbfs);
    let (p50_us, p99_us, max_us) = engine.shared_atomics().compute_latency_percentiles();

    println!("=== OpenDJ Phase 0 Hardware Soak Summary ===");
    println!("backend_mode       : {:?}", final_snap.backend_mode);
    println!("sample_rate        : {} Hz", final_snap.sample_rate);
    println!("buffer_frames      : {}", final_snap.buffer_frames);
    println!("callbacks_executed : {}", final_snap.callbacks_executed);
    println!("xruns              : {}", final_snap.xruns);
    println!("p50_us             : {} us", p50_us);
    println!("p99_us             : {} us (budget: {} us)", p99_us, budget_us);
    println!("max_us             : {} us", max_us);
    println!("peak_dbfs          : {:.2} dBFS", max_peak_dbfs);
    println!("true_peak_dbtp     : {:.2} dBTP", final_snap.master_true_peak_dbtp);

    if final_snap.xruns > 0 || p99_us > budget_us {
        eprintln!(
            "SOAK GATE FAILED: xruns={} (must be 0), p99_us={} (must be <= {} us)",
            final_snap.xruns, p99_us, budget_us
        );
        ExitCode::from(1)
    } else {
        println!("SOAK GATE PASSED: 0 XRUNs and p99 within RT budget.");
        ExitCode::SUCCESS
    }
}
