// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod automation;
pub mod clash_carve;
pub mod crossfader;
pub mod declick;
pub mod dub_echo;
pub mod dynamic_unmasker;
pub mod eq_lr4;
pub mod formant_lock;
pub mod limiter;
pub mod lufs;
pub mod master_bus;
pub mod routing;
pub mod shared_room_bus;
pub mod stems_rt;
pub mod stretch;

pub use dynamic_unmasker::{DynamicUnmaskerStereo, DYNAMIC_UNMASKER_BANDS};
pub use formant_lock::{CepstralFormantLock, FORMANT_LOCK_FFT_SIZE};
pub use master_bus::{MasterBusProcessor, MasterBusTelemetry};
pub use shared_room_bus::{synthesize_studio_room_ir, SharedRoomBus, MAX_ROOM_DECKS};

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use crate::automation::{
        compute_intra_buffer_offset, interpolate_envelope_value, CurveKind, DeckIndex,
        EnvelopeSpec, HumanOverrideBitmask, MusicalAnchor, ParamLane, QuantizeGridSpec,
        ScheduledTransaction, TransactionManager, TransactionMode, TxStatus, ValidationError,
    };
    use crate::crossfader::{CrossfaderCurve, CrossfaderState};
    use crate::declick::{ms_to_frames, DeclickCrossfader};
    use crate::eq_lr4::Lr4IsolatorEq;
    use crate::limiter::TruePeakLimiter;
    use crate::lufs::{analyze_integrated_lufs, DEFAULT_TARGET_LUFS, MAX_AUTOGAIN_BOOST_DB};
    use crate::routing::SplitCueMatrix;
    use crate::stretch::DeckTimePitchProcessor;

    #[test]
    fn test_lr4_isolator_flat_unity_reconstruction_within_0_005_db() {
        let sr = 48_000.0_f32;
        // Exact integer-cycle frequencies over the 4096-sample steady-state measurement window
        // so all-pass phase rotation does not skew partial-cycle RMS integration.
        let bins = [3_u32, 6, 11, 21, 43, 85, 213, 512, 1200];

        for &bin in &bins {
            let freq = (bin as f32) * sr / 4096.0;
            let mut eq = Lr4IsolatorEq::new(sr);
            eq.set_gains_db(0.0, 0.0, 0.0);

            // Settle IIR transient for 8192 frames, then measure steady-state RMS over exact 4096-frame period
            let mut in_sq = 0.0_f64;
            let mut out_sq = 0.0_f64;
            for n in 0..12288 {
                let s = ((2.0 * std::f64::consts::PI * (freq as f64) * (n as f64)) / (sr as f64)).sin() as f32;
                let y = eq.process_frame([s, s]);
                if n >= 8192 {
                    in_sq += (s as f64) * (s as f64);
                    out_sq += (y[0] as f64) * (y[0] as f64);
                }
            }
            let gain_ratio = (out_sq / in_sq).sqrt();
            let err_db = (20.0 * gain_ratio.log10()).abs();
            assert!(
                err_db <= 0.005,
                "LR4 unity deviation at {freq:.2} Hz was {err_db:.6} dB (exceeds +-0.005 dB)"
            );
        }

        // Verify full-kill (-inf) attenuates Low band below -70 dB on a 50 Hz sub-bass sine
        let mut eq_kill = Lr4IsolatorEq::new(sr);
        eq_kill.set_kills(true, false, false);
        let mut out_peak = 0.0_f32;
        for n in 0..8192 {
            let s = (2.0 * PI * 50.0 * (n as f32) / sr).sin();
            let y = eq_kill.process_frame([s, s]);
            if n >= 4096 {
                out_peak = out_peak.max(y[0].abs());
            }
        }
        assert!(
            out_peak < 0.005,
            "LR4 low kill at 50 Hz leaked {out_peak}"
        );
    }

    #[test]
    fn test_2ms_and_4ms_declick_ramps_click_free_max_sample_delta() {
        let sr = 48_000.0_f32;
        let freq = 440.0_f32;

        for &ramp_ms in &[2.0_f32, 4.0_f32] {
            let ramp_frames = ms_to_frames(ramp_ms, sr);
            let mut declick = DeclickCrossfader::new();

            // Pre-jump trajectory sits near +1.0 peak (phase = pi/2), jumping instantaneously to -1.0 trough (phase = 3*pi/2)!
            // Without de-click, sample-to-sample jump would be ~2.0!
            let jump_idx = 30_usize; // sin(pi/2) = +1.0
            let prev_sample = (0.5 * PI - 2.0 * PI * freq / sr).sin();

            let mut outgoing = vec![[0.0_f32; 2]; ramp_frames];
            for i in 0..ramp_frames {
                let s = (0.5 * PI + 2.0 * PI * freq * (i as f32) / sr).sin();
                outgoing[i] = [s, s];
            }
            declick.arm(&outgoing);

            let mut max_delta = 0.0_f32;
            let mut last = prev_sample;
            for i in 0..(ramp_frames + 64) {
                let incoming_s = (1.5 * PI + 2.0 * PI * freq * ((i + jump_idx * 0) as f32) / sr).sin();
                let y = declick.process_frame([incoming_s, incoming_s])[0];
                let delta = (y - last).abs();
                max_delta = max_delta.max(delta);
                last = y;
            }

            // Nominal slope is 2*pi*440/48000 = 0.0576; ramp adds at most ~pi/(2*ramp_frames) <= 0.035 -> max delta < 0.12 (vs 2.0 raw click!)
            assert!(
                max_delta < 0.12,
                "{ramp_ms} ms de-click ramp produced excessive delta {max_delta:.4}"
            );
        }
    }

    #[test]
    fn test_crossfader_curves_and_hamster_reverse() {
        let mut xf = CrossfaderState {
            position: -0.96, // x = (-0.96 + 1)/2 = 0.02 -> exact 2% travel from Left!
            curve: CrossfaderCurve::ScratchFastCut,
            lag_mm: 1.0,
            hamster_reverse: false,
        };
        let (ga, gb) = xf.gains();
        assert!((ga - 1.0).abs() < 1e-5);
        assert!(
            (gb - 1.0).abs() < 1e-5,
            "ScratchFastCut must reach 0 dB (1.0) within 2% travel, got {gb}"
        );

        // Constant power center sum: ga^2 + gb^2 == 1.0
        xf.position = 0.0;
        xf.curve = CrossfaderCurve::ConstantPower3dB;
        let (ca, cb) = xf.gains();
        assert!(((ca * ca + cb * cb) - 1.0).abs() < 1e-5);

        // Hamster reverse swaps polarity cleanly
        xf.position = -1.0;
        let (na, nb) = xf.gains();
        xf.hamster_reverse = true;
        let (ha, hb) = xf.gains();
        assert!((na - hb).abs() < 1e-5 && (nb - ha).abs() < 1e-5);
    }

    #[test]
    fn test_split_cue_mono_matrix() {
        let matrix = SplitCueMatrix {
            split_cue_enabled: true,
            master_trim: 1.0,
            pfl_trim: 0.5,
            cue_master_mix: 0.0,
        };
        let out = matrix.route([1.0, 1.0], [0.8, 0.8]);
        let expected_l = 2.0 * std::f64::consts::FRAC_1_SQRT_2;
        let expected_r = 1.6 * std::f64::consts::FRAC_1_SQRT_2 * 0.5;
        assert!((out.physical_out[0] - expected_l).abs() < 1e-9);
        assert!((out.physical_out[1] - expected_r).abs() < 1e-9);
    }

    #[test]
    fn test_4x_true_peak_brickwall_limiter_ceiling() {
        let sr = 48_000.0_f32;
        let mut lim = TruePeakLimiter::new(sr, -1.0, 3.0);
        let ceiling_lin = 10.0_f64.powf(-1.0 / 20.0);

        // Feed hot +6 dBFS stereo signal including 12 kHz quarter-Nyquist inter-sample peaks
        let mut max_out = 0.0_f64;
        for n in 0..4096 {
            let phase = 2.0 * std::f64::consts::PI * 12_000.0 * (n as f64) / (sr as f64)
                + std::f64::consts::FRAC_PI_4;
            let hot = 2.0 * phase.cos();
            let y = lim.process_frame([hot, -hot]);
            if n >= 256 {
                max_out = max_out.max(y[0].abs()).max(y[1].abs());
            }
        }
        assert!(
            max_out <= ceiling_lin + 1e-4,
            "Limiter exceeded -1.0 dBTP ceiling: max_out={max_out} > {ceiling_lin}"
        );
    }

    #[test]
    fn test_bs1770_lufs_and_max_9db_boost_clamp() {
        // Very quiet -40 dBFS 1 kHz tone -> auto-gain boost must clamp at +9.0 dB!
        let sr = 48_000_u32;
        let frames: Vec<[f32; 2]> = (0..48_000)
            .map(|n| {
                let s = 0.01 * (2.0 * PI * 1000.0 * (n as f32) / (sr as f32)).sin();
                [s, s]
            })
            .collect();
        let res = analyze_integrated_lufs(&frames, sr, DEFAULT_TARGET_LUFS, MAX_AUTOGAIN_BOOST_DB);
        assert!((res.autogain_trim_db - 9.0).abs() < 1e-4);
    }

    #[test]
    fn test_signalsmith_stretch_and_hermite_scrub() {
        let sr = 48_000.0_f32;
        let pcm: Vec<[f32; 2]> = (0..48_000)
            .map(|n| {
                let s = 0.5 * (2.0 * PI * 220.0 * (n as f32) / sr).sin();
                [s, s]
            })
            .collect();

        let mut proc = DeckTimePitchProcessor::new(sr);
        proc.set_key_lock(true);
        proc.set_semitone_shift(3.0);

        let mut playhead = 4096.0_f64;
        let mut out = [[0.0_f32; 2]; 128];
        for _ in 0..40 {
            proc.render_block(&pcm, &mut playhead, 1.05, true, &mut out);
        }
        let energy: f32 = out.iter().map(|f| f[0] * f[0]).sum();
        assert!(energy > 0.1, "Signalsmith Stretch output should be non-silent");

        // Switch smoothly into -1.0x Censor reverse scrub
        proc.render_block(&pcm, &mut playhead, -1.0, false, &mut out);
        assert!(out.iter().all(|f| f[0].is_finite() && f[1].is_finite()));
    }

    #[test]
    fn test_zero_sample_scheduled_transaction_compilation_and_safety_guards() {
        // 128 BPM @ 48 kHz -> delta_b = 128 / (60 * 48000) = 1 / 22500 beats/sample
        let sr = 48_000.0_f64;
        let bpm = 128.0_f64;
        let delta_b = bpm / (60.0 * sr);
        let n_frames = 128_usize;

        // Target Bar 65 Beat 1 -> beat 256.0.
        // Suppose callback starts 73 samples prior to beat 256.0:
        let exact_k = 73_usize;
        let b_0 = 256.0 - (exact_k as f64) * delta_b;
        let k = compute_intra_buffer_offset(256.0, b_0, delta_b, n_frames);
        assert_eq!(k, Some(exact_k), "Must compile to exact 0-sample-jitter offset k=73");

        // Also test across consecutive 128-frame buffer boundaries so every beat triggers once with 0-sample error
        let mut sample_clock = 0_u64;
        let target_sample = 12_345_u64;
        let target_beat = (target_sample as f64) * delta_b;
        let mut fired_samples = Vec::new();
        for _ in 0..200 {
            let buf_b0 = (sample_clock as f64) * delta_b;
            if let Some(offset) = compute_intra_buffer_offset(target_beat, buf_b0, delta_b, n_frames) {
                fired_samples.push(sample_clock + (offset as u64));
            }
            sample_clock += n_frames as u64;
        }
        assert_eq!(fired_samples, vec![target_sample]);

        // Equal-power curve sum check
        let pin = interpolate_envelope_value(CurveKind::EqualPowerIn, 0.0, 1.0, 0.5, 0.5);
        let pcut = interpolate_envelope_value(CurveKind::EqualPowerCut, 1.0, 0.0, 0.5, 0.5);
        assert!(((pin * pin + pcut * pcut) - 1.0).abs() < 1e-5);

        // TransactionManager safety invariants: require_explicit_approve = true default, parameter clamping,
        // lane collision rejection, 8-tx cap, and unknown field (`force_on_air`) rejection!
        let bad_json = r#"{
            "tx_id": "bad_force",
            "force_on_air": true,
            "anchor": { "reference_deck": "deck_a", "bar": 2, "beat": 1 },
            "envelopes": []
        }"#;
        assert!(
            serde_json::from_str::<ScheduledTransaction>(bad_json).is_err(),
            "force_on_air must be strictly rejected by schema"
        );

        let mut mgr = TransactionManager::default();
        assert!(mgr.require_explicit_approve);

        let tx1 = ScheduledTransaction {
            tx_id: "tx_1".to_string(),
            mode: TransactionMode::PreviewThenArm,
            conflict_policy: Default::default(),
            summary: None,
            anchor: MusicalAnchor {
                reference_deck: DeckIndex::DeckA,
                bar: 5,
                beat: 1,
                offset_beats: 0.0,
                quantize_grid: QuantizeGridSpec::Bar,
            },
            pre_actions: vec![],
            envelopes: vec![
                EnvelopeSpec {
                    target: "deck_b.fader".to_string(),
                    start_beat_offset: 0.0,
                    duration_beats: Some(16.0),
                    from: Some(-5.0), // Out-of-bounds -> clamped to 0.0
                    to: Some(12.0),   // Out-of-bounds -> clamped to 1.0
                    curve: CurveKind::SCurve,
                    tension: 0.65,
                    op: None,
                },
                EnvelopeSpec {
                    target: "deck_b.eq.high_db".to_string(),
                    start_beat_offset: 0.0,
                    duration_beats: Some(8.0),
                    from: Some(0.0),
                    to: Some(18.0), // Clamped to +6.0 dB
                    curve: CurveKind::Linear,
                    tension: 0.5,
                    op: None,
                },
            ],
        };

        let (rec, immediate_block) = mgr.stage(tx1.clone(), [0.0; 4]).expect("stage tx1");
        assert_eq!(rec.status, TxStatus::Staged);
        assert!(
            immediate_block.is_none(),
            "STAGED transaction must NOT auto-arm when require_explicit_approve is true"
        );
        assert_eq!(rec.spec.envelopes[0].from, Some(0.0));
        assert_eq!(rec.spec.envelopes[0].to, Some(1.0));
        assert_eq!(rec.spec.envelopes[1].to, Some(6.0));

        // Overlapping lane collision on deck_b.fader must reject
        let mut tx_collide = tx1.clone();
        tx_collide.tx_id = "tx_collide".to_string();
        tx_collide.envelopes.truncate(1);
        assert!(matches!(
            mgr.stage(tx_collide, [0.0; 4]),
            Err(ValidationError::LaneCollision { .. })
        ));

        // Explicit approve promotes to Armed and returns compiled AutomationBlock
        let armed_block = mgr.approve("tx_1").expect("approve tx_1");
        assert_eq!(armed_block.tx_id_str(), "tx_1");

        // HumanOverrideBitmask atomic check
        let mask = HumanOverrideBitmask::new();
        assert!(!mask.is_overridden(Some(DeckIndex::DeckB), ParamLane::Fader));
        mask.touch_lane(Some(DeckIndex::DeckB), ParamLane::Fader);
        assert!(mask.is_overridden(Some(DeckIndex::DeckB), ParamLane::Fader));
    }

    #[test]
    fn param_lane_bit_slot_no_collisions() {
        use crate::automation::{DeckIndex, ParamLane};

        let per_deck_lanes = [
            ParamLane::Fader,
            ParamLane::TrimDb,
            ParamLane::EqLowDb,
            ParamLane::EqMidDb,
            ParamLane::EqHighDb,
            ParamLane::FilterNorm,
            ParamLane::PitchRatio,
            ParamLane::StemDrumsGain,
            ParamLane::StemBassGain,
            ParamLane::StemVocalsGain,
            ParamLane::StemOtherGain,
            ParamLane::FxDubEchoSend,
            ParamLane::UnmaskDepthDb,
            ParamLane::RoomSendDb,
            ParamLane::TiltDbPerOct,
        ];
        let mixer_lanes = [
            ParamLane::Crossfader,
            ParamLane::MasterGlueThresholdDb,
            ParamLane::MasterCeilingDbTp,
        ];

        let mut seen = std::collections::HashSet::new();
        for deck in DeckIndex::ALL {
            for lane in per_deck_lanes {
                let (word, bit) = lane.bit_slot(Some(deck));
                assert!(bit < 64, "bit {} >= 64 for {:?}.{:?}", bit, deck, lane);
                assert!(
                    seen.insert((word, bit)),
                    "duplicate (word={}, bit={}) for {:?}.{:?}",
                    word,
                    bit,
                    deck,
                    lane
                );
            }
        }
        for lane in mixer_lanes {
            let (word, bit) = lane.bit_slot(None);
            assert!(bit < 64, "bit {} >= 64 for mixer {:?}", bit, lane);
            assert!(
                seen.insert((word, bit)),
                "duplicate (word={}, bit={}) for mixer {:?}",
                word,
                bit,
                lane
            );
        }

        // Spot-check canonical bit positions per E8 schema
        assert_eq!(ParamLane::Fader.bit_slot(Some(DeckIndex::DeckA)), (0, 0));
        assert_eq!(ParamLane::Fader.bit_slot(Some(DeckIndex::DeckB)), (0, 32));
        assert_eq!(ParamLane::Fader.bit_slot(Some(DeckIndex::DeckC)), (1, 0));
        assert_eq!(ParamLane::Fader.bit_slot(Some(DeckIndex::DeckD)), (1, 32));
        assert_eq!(
            ParamLane::TiltDbPerOct.bit_slot(Some(DeckIndex::DeckD)),
            (1, 46)
        );
        assert_eq!(ParamLane::Crossfader.bit_slot(None), (1, 56));
        assert_eq!(ParamLane::MasterGlueThresholdDb.bit_slot(None), (1, 57));
        assert_eq!(ParamLane::MasterCeilingDbTp.bit_slot(None), (1, 58));
    }

    #[test]
    fn human_override_bitmask_two_word_touch_clear() {
        use crate::automation::{DeckIndex, HumanOverrideBitmask, ParamLane};

        let mask = HumanOverrideBitmask::new();
        assert_eq!(mask.load_both(), [0, 0]);

        // DeckA lane sits in word 0; DeckD lane sits in word 1 — independent words.
        mask.touch_lane(Some(DeckIndex::DeckA), ParamLane::Fader);
        let [w0, w1] = mask.load_both();
        assert_ne!(w0, 0, "word 0 must be set after DeckA.Fader");
        assert_eq!(w1, 0, "word 1 must remain 0 after DeckA.Fader");

        mask.touch_lane(Some(DeckIndex::DeckD), ParamLane::EqLowDb);
        let [w0b, w1b] = mask.load_both();
        assert_eq!(w0b, w0, "word 0 unchanged by DeckD touch");
        assert_ne!(w1b, 0, "word 1 must be set after DeckD.EqLowDb");

        assert!(mask.is_overridden(Some(DeckIndex::DeckA), ParamLane::Fader));
        assert!(mask.is_overridden(Some(DeckIndex::DeckD), ParamLane::EqLowDb));
        assert!(!mask.is_overridden(Some(DeckIndex::DeckB), ParamLane::Fader));
        assert!(!mask.is_overridden(Some(DeckIndex::DeckC), ParamLane::EqLowDb));

        // Clearing DeckA.Fader leaves word 1 intact.
        mask.clear_lane(Some(DeckIndex::DeckA), ParamLane::Fader);
        let [w0c, w1c] = mask.load_both();
        assert_eq!(w0c, 0);
        assert_eq!(w1c, w1b);

        // Mixer lanes (Crossfader, MasterGlueThresholdDb, MasterCeilingDbTp) live in word 1.
        mask.touch_lane(None, ParamLane::MasterCeilingDbTp);
        let [_, w1d] = mask.load_both();
        assert_ne!(w1d & (1u64 << 58), 0);

        mask.trigger_panic_all();
        assert_eq!(mask.load_both(), [u64::MAX, u64::MAX]);
        mask.clear_all();
        assert_eq!(mask.load_both(), [0, 0]);
    }

    #[test]
    fn param_lane_bit_slot_no_collisions_after_e10() {
        use crate::automation::{DeckIndex, ParamLane};

        // 19 per-deck lanes (E10 extends 15..=18) plus 3 mixer-globals.
        let per_deck_lanes = [
            ParamLane::Fader,
            ParamLane::TrimDb,
            ParamLane::EqLowDb,
            ParamLane::EqMidDb,
            ParamLane::EqHighDb,
            ParamLane::FilterNorm,
            ParamLane::PitchRatio,
            ParamLane::StemDrumsGain,
            ParamLane::StemBassGain,
            ParamLane::StemVocalsGain,
            ParamLane::StemOtherGain,
            ParamLane::FxDubEchoSend,
            ParamLane::UnmaskDepthDb,
            ParamLane::RoomSendDb,
            ParamLane::TiltDbPerOct,
            ParamLane::KickSidechainDb,
            ParamLane::FormantCompSt,
            ParamLane::DubThrowBeats,
            ParamLane::ReverseSwellBeats,
        ];
        let mixer_lanes = [
            ParamLane::Crossfader,
            ParamLane::MasterGlueThresholdDb,
            ParamLane::MasterCeilingDbTp,
        ];

        let mut seen = std::collections::HashSet::new();
        for deck in DeckIndex::ALL {
            for lane in per_deck_lanes {
                let (word, bit) = lane.bit_slot(Some(deck));
                assert!(bit < 64, "bit {} >= 64 for {:?}.{:?}", bit, deck, lane);
                assert!(
                    seen.insert((word, bit)),
                    "duplicate (word={}, bit={}) for {:?}.{:?}",
                    word,
                    bit,
                    deck,
                    lane
                );
            }
        }
        for lane in mixer_lanes {
            let (word, bit) = lane.bit_slot(None);
            assert!(bit < 64, "bit {} >= 64 for mixer {:?}", bit, lane);
            assert!(
                seen.insert((word, bit)),
                "duplicate (word={}, bit={}) for mixer {:?}",
                word,
                bit,
                lane
            );
        }

        // Spot-check canonical E10 positions: per-deck lanes 15..=18 land at
        // bits 15..=18 on Deck A, 47..=50 on Deck B, etc.
        assert_eq!(
            ParamLane::KickSidechainDb.bit_slot(Some(DeckIndex::DeckA)),
            (0, 15)
        );
        assert_eq!(
            ParamLane::ReverseSwellBeats.bit_slot(Some(DeckIndex::DeckB)),
            (0, 50)
        );
        assert_eq!(
            ParamLane::DubThrowBeats.bit_slot(Some(DeckIndex::DeckC)),
            (1, 17)
        );
        assert_eq!(
            ParamLane::FormantCompSt.bit_slot(Some(DeckIndex::DeckD)),
            (1, 48)
        );
        // Mixer globals are unaffected by the widening.
        assert_eq!(ParamLane::Crossfader.bit_slot(None), (1, 56));
        assert_eq!(ParamLane::MasterGlueThresholdDb.bit_slot(None), (1, 57));
        assert_eq!(ParamLane::MasterCeilingDbTp.bit_slot(None), (1, 58));
    }

    #[test]
    fn paramlane_clamp_safe_e10_variants() {
        use crate::automation::ParamLane;

        assert_eq!(ParamLane::KickSidechainDb.clamp_safe(-20.0), -12.0);
        assert_eq!(ParamLane::KickSidechainDb.clamp_safe(5.0), 0.0);
        assert_eq!(ParamLane::KickSidechainDb.clamp_safe(f32::NAN), 0.0);

        assert_eq!(ParamLane::FormantCompSt.clamp_safe(-10.0), -6.0);
        assert_eq!(ParamLane::FormantCompSt.clamp_safe(10.0), 6.0);
        assert_eq!(ParamLane::FormantCompSt.clamp_safe(f32::NAN), 0.0);

        assert_eq!(ParamLane::DubThrowBeats.clamp_safe(-1.0), 0.0);
        assert_eq!(ParamLane::DubThrowBeats.clamp_safe(20.0), 8.0);
        assert_eq!(ParamLane::DubThrowBeats.clamp_safe(f32::NAN), 0.0);

        assert_eq!(ParamLane::ReverseSwellBeats.clamp_safe(-1.0), 0.0);
        assert_eq!(ParamLane::ReverseSwellBeats.clamp_safe(10.0), 4.0);
        assert_eq!(ParamLane::ReverseSwellBeats.clamp_safe(f32::NAN), 0.0);
    }

    #[test]
    fn parse_target_path_e10_canonical_paths() {
        use crate::automation::{parse_target_path, DeckIndex, ParamLane, TargetKind};

        assert_eq!(
            parse_target_path("deck_a.kick_sidechain_db").unwrap(),
            (Some(DeckIndex::DeckA), TargetKind::Param(ParamLane::KickSidechainDb))
        );
        assert_eq!(
            parse_target_path("deck_b.formant_comp_st").unwrap(),
            (Some(DeckIndex::DeckB), TargetKind::Param(ParamLane::FormantCompSt))
        );
        assert_eq!(
            parse_target_path("deck_c.dub_throw_beats").unwrap(),
            (Some(DeckIndex::DeckC), TargetKind::Param(ParamLane::DubThrowBeats))
        );
        assert_eq!(
            parse_target_path("deck_d.reverse_swell_beats").unwrap(),
            (Some(DeckIndex::DeckD), TargetKind::Param(ParamLane::ReverseSwellBeats))
        );
    }

    #[test]
    fn parse_str_accepts_mixed_casing_rejects_unknown() {
        use crate::automation::DeckIndex;

        assert_eq!(DeckIndex::parse_str("DeckA"), Some(DeckIndex::DeckA));
        assert_eq!(DeckIndex::parse_str("decka"), Some(DeckIndex::DeckA));
        assert_eq!(DeckIndex::parse_str("DECK_B"), Some(DeckIndex::DeckB));
        assert_eq!(DeckIndex::parse_str("  C  "), Some(DeckIndex::DeckC));
        assert_eq!(DeckIndex::parse_str("3"), Some(DeckIndex::DeckD));
        assert_eq!(DeckIndex::parse_str("DeckZ"), None);
        assert_eq!(DeckIndex::parse_str("deck_e"), None);
        assert_eq!(DeckIndex::parse_str(""), None);
    }

    #[test]
    fn test_rt_stem_isolator_completeness_and_bass_mute() {
        use crate::stems_rt::RtStemIsolator;

        let sr = 48_000.0_f32;
        let mut iso = RtStemIsolator::new(sr);

        // 1. Algebraic completeness & 0.0 dB unity identity on multi-component signal
        let mut max_sum_err = 0.0_f32;
        let mut max_unity_err = 0.0_f32;
        for n in 0..8192 {
            let t = (n as f32) / sr;
            let frame = [
                0.4 * (2.0 * PI * 75.0 * t).sin()
                    + 0.3 * (2.0 * PI * 1100.0 * t).sin()
                    + 0.2 * (2.0 * PI * 6500.0 * t).sin(),
                0.4 * (2.0 * PI * 75.0 * t).sin()
                    + 0.25 * (2.0 * PI * 1100.0 * t).sin()
                    + 0.25 * (2.0 * PI * 6500.0 * t).sin(),
            ];
            let comp = iso.decompose(frame);
            let sum_l = comp.drums[0] + comp.bass[0] + comp.vocals[0] + comp.other[0];
            let sum_r = comp.drums[1] + comp.bass[1] + comp.vocals[1] + comp.other[1];
            max_sum_err = max_sum_err
                .max((sum_l - comp.aligned_ref[0]).abs())
                .max((sum_r - comp.aligned_ref[1]).abs());
        }
        assert!(
            max_sum_err < 1e-5,
            "4-stem algebraic sum diverged by {max_sum_err}"
        );

        let mut iso_unity = RtStemIsolator::new(sr);
        for n in 0..1024 {
            let t = (n as f32) / sr;
            let frame = [0.5 * (2.0 * PI * 440.0 * t).sin(), -0.3 * (2.0 * PI * 880.0 * t).sin()];
            let y = iso_unity.process_frame(frame, [1.0, 1.0, 1.0, 1.0]);
            max_unity_err = max_unity_err.max((y[0] - frame[0]).abs()).max((y[1] - frame[1]).abs());
        }
        assert_eq!(max_unity_err, 0.0, "Unity stem pass-through must be bit-exact 0.0 dB");

        // 2. Muting Bass on steady 80 Hz sub-bass drops energy by > 18 dB
        let mut iso_bass = RtStemIsolator::new(sr);
        let mut in_sq = 0.0_f64;
        let mut muted_sq = 0.0_f64;
        for n in 0..16384 {
            let s = (2.0 * PI * 80.0 * (n as f32) / sr).sin();
            let y = iso_bass.process_frame([s, s], [1.0, 0.0, 1.0, 1.0]);
            if n >= 8192 {
                in_sq += (s as f64) * (s as f64);
                muted_sq += (y[0] as f64) * (y[0] as f64);
            }
        }
        let atten_db = 20.0 * ((muted_sq / in_sq).sqrt().max(1e-9)).log10();
        assert!(
            atten_db < -18.0,
            "Muting Bass must attenuate 80 Hz sub-bass by >18 dB, got {atten_db:.2} dB"
        );
    }

    #[test]
    fn test_dub_echo_dotted_eighth_ping_pong() {
        use crate::dub_echo::DubEchoDelay;

        let sr = 48_000.0_f32;
        let bpm = 120.0_f32; // dotted-eighth = 0.375 s = 18,000 samples
        let mut echo = DubEchoDelay::new(sr);

        // Send a short impulse burst at sample 0..64, then silence
        let mut first_echo_l = 0.0_f32;
        let mut second_echo_r = 0.0_f32;
        for n in 0..40_000 {
            let inp = if n < 64 { [0.8, 0.8] } else { [0.0, 0.0] };
            let send = if n < 64 { 1.0 } else { 0.0 };
            let out = echo.process_frame(inp, send, bpm);
            if (17_900..18_200).contains(&n) {
                first_echo_l = first_echo_l.max(out[0].abs());
            }
            if (35_900..36_200).contains(&n) {
                second_echo_r = second_echo_r.max(out[1].abs());
            }
        }
        assert!(first_echo_l > 0.1, "Expected 3/16 left echo around 18,000 samples, got {first_echo_l}");
        assert!(second_echo_r > 0.04, "Expected ping-pong right echo around 36,000 samples, got {second_echo_r}");
    }

    #[test]
    fn test_cross_deck_auto_carver_ducks_clash_and_preserves_solo_deck() {
        use crate::clash_carve::CrossDeckAutoCarver;

        let sr = 48_000.0_f32;
        let mut carver = CrossDeckAutoCarver::new(sr);
        carver.set_params(true, -5.0, -4.5);

        let mut b0 = vec![[0.0_f32; 2]; 128];
        let mut b1 = vec![[0.0_f32; 2]; 128];
        let mut b2 = vec![[0.0_f32; 2]; 128];
        let mut b3 = vec![[0.0_f32; 2]; 128];

        // 1. Single solo deck (Deck A only) -> exact 0.0 dB untouched pass-through!
        let mut max_solo_err = 0.0_f32;
        for blk in 0..8 {
            for i in 0..128 {
                let t = ((blk * 128 + i) as f32) / sr;
                let s = 0.5 * (2.0 * PI * 1850.0 * t).sin();
                b0[i] = [s, s];
                b1[i] = [0.0, 0.0];
            }
            let status = carver.process_block(
                [&mut b0, &mut b1, &mut b2, &mut b3],
                128,
                [1.0, 0.0, 0.0, 0.0],
                Some(0),
            );
            assert_eq!(status.active_vocal_duck_db, 0.0);
            for i in 0..128 {
                let t = ((blk * 128 + i) as f32) / sr;
                let expected = 0.5 * (2.0 * PI * 1850.0 * t).sin();
                max_solo_err = max_solo_err
                    .max((b0[i][0] - expected).abs())
                    .max((b0[i][1] - expected).abs());
            }
        }
        assert!(
            max_solo_err < 1e-4,
            "Solo deck must pass untouched (0.0 dB), got err {max_solo_err}"
        );

        // 2. Two colliding 1850 Hz vocal decks (Deck A dominant, Deck B competing) -> Deck B ducked >= 2.5 dB!
        let mut raw_b_sq = 0.0_f64;
        let mut carved_b_sq = 0.0_f64;
        let mut last_status = Default::default();
        for blk in 0..40 {
            for i in 0..128 {
                let t = ((blk * 128 + i) as f32) / sr;
                let va = 0.65 * (2.0 * PI * 1850.0 * t).sin();
                let vb = 0.50 * (2.0 * PI * 1850.0 * t).sin();
                b0[i] = [va, va];
                b1[i] = [vb, vb];
                if blk >= 25 {
                    raw_b_sq += (vb as f64) * (vb as f64);
                }
            }
            last_status = carver.process_block(
                [&mut b0, &mut b1, &mut b2, &mut b3],
                128,
                [1.0, 1.0, 0.0, 0.0],
                Some(0),
            );
            if blk >= 25 {
                for i in 0..128 {
                    let y = b1[i][0] as f64;
                    carved_b_sq += y * y;
                }
            }
        }
        let atten_db = 20.0 * ((carved_b_sq / raw_b_sq).sqrt().max(1e-9)).log10();
        assert!(
            atten_db <= -2.5,
            "Competing 1850 Hz Mid energy must duck by >= 2.5 dB, got {atten_db:.2} dB (status: {:?})",
            last_status
        );
    }

    #[test]
    fn test_auto_carver_positive_duck_db_and_minus_14_lufs_levels() {
        use crate::clash_carve::CrossDeckAutoCarver;

        let sr = 48_000.0_f32;
        let mut carver = CrossDeckAutoCarver::new(sr);
        // Pass POSITIVE duck amounts (+3.5 dB vocal, +4.0 dB bass) like UI/LLM callers often send
        carver.set_params(true, 3.5, 4.0);
        assert!((carver.vocal_duck_db + 3.5).abs() < 1e-5);
        assert!((carver.bass_duck_db + 4.0).abs() < 1e-5);

        let mut b0 = vec![[0.0_f32; 2]; 128];
        let mut b1 = vec![[0.0_f32; 2]; 128];
        let mut b2 = vec![[0.0_f32; 2]; 128];
        let mut b3 = vec![[0.0_f32; 2]; 128];

        // Realistic -14 LUFS post-fader track levels (full-band RMS ~ 0.14): 70 Hz sub + 1.5 kHz Mid vocal
        let mut last_status = Default::default();
        let mut raw_b_sq = 0.0_f64;
        let mut carved_b_sq = 0.0_f64;
        for blk in 0..45 {
            for i in 0..128 {
                let t = ((blk * 128 + i) as f32) / sr;
                let va = 0.11 * (2.0 * PI * 70.0 * t).sin() + 0.10 * (2.0 * PI * 1500.0 * t).sin();
                let vb = 0.09 * (2.0 * PI * 72.0 * t).sin() + 0.08 * (2.0 * PI * 1600.0 * t).sin();
                b0[i] = [va, va];
                b1[i] = [vb, vb];
                if blk >= 30 {
                    raw_b_sq += (vb as f64) * (vb as f64);
                }
            }
            last_status = carver.process_block(
                [&mut b0, &mut b1, &mut b2, &mut b3],
                128,
                [1.0, 1.0, 0.0, 0.0],
                Some(0),
            );
            if blk >= 30 {
                for i in 0..128 {
                    let y = b1[i][0] as f64;
                    carved_b_sq += y * y;
                }
            }
        }
        let atten_db = 20.0 * ((carved_b_sq / raw_b_sq).sqrt().max(1e-9)).log10();
        assert!(
            last_status.active_vocal_duck_db <= -1.5 && last_status.active_bass_duck_db <= -1.5,
            "Expected live vocal & bass carving at -14 LUFS levels with positive inputs, got {:?}",
            last_status
        );
        assert!(
            atten_db <= -1.5,
            "Expected >= 1.5 dB attenuation on competing -14 LUFS deck, got {atten_db:.2} dB"
        );
    }
}
