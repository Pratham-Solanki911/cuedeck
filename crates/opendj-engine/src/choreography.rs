// SPDX-License-Identifier: MIT OR Apache-2.0

use opendj_dsp::automation::{
    CurveKind, DeckIndex, DiscreteTransportOp, EnvelopeSpec, MusicalAnchor, QuantizeGridSpec,
    ScheduledTransaction, TransactionMode, ValidationError,
};
use serde::{Deserialize, Serialize};

use crate::track::LoadedDeckAnalysis;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CustomKeyframe {
    #[serde(alias = "beatOffset")]
    pub beat_offset: f64,
    pub value: f32,
    #[serde(default)]
    pub curve: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CustomLaneEnvelope {
    pub deck: String,
    pub target: String,
    pub keyframes: Vec<CustomKeyframe>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransitionAnalysis {
    pub from_deck: String,
    pub to_deck: String,
    pub vocal_clash_score: f32,
    pub vocal_clash_bars: Vec<u32>,
    pub bass_clash_score: f32,
    pub recommended_out_bar: u32,
    pub recommended_in_bar: u32,
    pub recommended_key_shift_semitones: i32,
    pub tempo_delta_bpm: f32,
    pub recommend_auto_carve: bool,
    pub rationale: String,
    #[serde(alias = "lanes")]
    pub choreography_lanes: Vec<CustomLaneEnvelope>,
    #[serde(default)]
    pub technique: Option<String>,
    #[serde(default)]
    pub technique_params: Option<serde_json::Value>,
    /// E10 typed mirror of `technique_params` for the one-shot vocal-style chain.
    /// Python continues populating the untyped `technique_params` JSON value;
    /// Rust side can optionally deserialize the typed struct when needed.
    #[serde(default)]
    pub technique_params_vocal_style: Option<VocalStyleChainParams>,
    #[serde(default)]
    pub pre_rendered_maskers: Vec<PreRenderedMasker>,
    #[serde(default)]
    pub bad_mix_report: Option<BadMixReport>,
    #[serde(default)]
    pub plan_hash: Option<String>,
}

/// Typed parameters for the E10 one-shot vocal-style mashup chain.
///
/// Each optional field mirrors a per-deck `ParamLane` target in
/// `opendj_dsp::automation`. Python emits these alongside the untyped
/// `technique_params` JSON blob for forward compatibility.
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct VocalStyleChainParams {
    #[serde(default)]
    pub kick_sidechain_db: Option<f32>,
    #[serde(default)]
    pub formant_comp_st: Option<f32>,
    #[serde(default)]
    pub dub_throw_beats: Option<f32>,
    #[serde(default)]
    pub reverse_swell_beats: Option<f32>,
    #[serde(default)]
    pub tape_drive_amount: Option<f32>,
    #[serde(default)]
    pub side_widener_amount: Option<f32>,
}

fn default_minus_120() -> f32 {
    -120.0
}

fn default_one() -> f32 {
    1.0
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreRenderedMasker {
    pub deck: String,
    pub slot: u8,
    pub wav_path: String,
    pub start_beat_offset: f64,
    pub length_beats: f64,
    pub gain: f32,
    #[serde(default = "default_minus_120")]
    pub room_send_db: f32,
    pub label: String,
    pub instrument: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct BadMixReport {
    pub passed: bool,
    pub penalty: f32,
    #[serde(default)]
    pub hard_trips: Vec<String>,
    pub metrics: BadMixMetrics,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct BadMixMetrics {
    pub sethares_roughness_excess_90p: f32,
    pub hpcp_correlation: f32,
    pub tonnetz_distance: f32,
    pub flam_count: u32,
    pub mfcc_mahalanobis: f32,
    pub spectral_tilt_delta_db_oct: f32,
    pub momentary_lufs_jump: f32,
    pub short_term_lufs_jump: f32,
    pub true_peak_dbtp: f32,
    pub psr_drop_db: f32,
    pub iacc_delta: f32,
    pub mono_sum_cancel_db_max: f32,
    pub groove_crosscorr: f32,
    pub swing_ratio_delta: f32,
    pub harsh_to_warm_db_delta: f32,
    // E10 5-Laws metrics. The E10 one-shot vocal-style render path ALWAYS
    // emits real measured values for these. The `#[serde(default)]` attrs
    // exist only to preserve backwards compatibility with the E7 track-to-
    // track transition path, which passes E6 `BadMixDetector().evaluate()`
    // output (locked to the 19 E8 v0.2 keys) directly into `submitTransitionPlan`.
    /// Law 3 — donor vocal formant drift post-transfer; threshold <= 140 Hz.
    /// E7 default: 0.0 (no donor transfer happens on legacy transitions).
    #[serde(default)]
    pub lpc_formant_drift_hz: f32,
    /// Law 1 — <135 Hz beat-phase correlation vs raw host; threshold >= 0.96.
    /// E7 default: 1.0 (no continuous host on legacy deck-to-deck handoffs —
    /// perfect preservation is the semantic identity for "no continuity to violate").
    #[serde(default = "default_one")]
    pub host_beat_continuity: f32,
    /// Law 2 — avg distance between duck snap-points and nearest breath valley; threshold <= 80 ms.
    /// E7 default: 0.0 (no donor vocal to align against).
    #[serde(default)]
    pub vocal_breath_valley_alignment_ms: f32,
    #[serde(default)]
    pub cocola_score: Option<f32>,
    #[serde(default)]
    pub mert_cosine: Option<f32>,
    #[serde(default)]
    pub audiobox_content_enjoyment_delta: Option<f32>,
    #[serde(default)]
    pub extra_metrics: std::collections::BTreeMap<String, f32>,
}

fn parse_camelot(key: &str) -> Option<(i32, char)> {
    let trimmed = key.trim().to_ascii_uppercase();
    if trimmed.len() < 2 {
        return None;
    }
    let mode = trimmed.chars().last()?;
    if mode != 'A' && mode != 'B' {
        return None;
    }
    let num: i32 = trimmed[..trimmed.len() - 1].parse().ok()?;
    if (1..=12).contains(&num) {
        Some((num, mode))
    } else {
        None
    }
}

fn camelot_distance(a: (i32, char), b: (i32, char)) -> i32 {
    if a == b {
        return 0;
    }
    if a.0 == b.0 && a.1 != b.1 {
        return 1; // Relative major/minor
    }
    let diff = (a.0 - b.0).rem_euclid(12);
    let ring_dist = diff.min(12 - diff);
    if a.1 == b.1 {
        ring_dist
    } else {
        ring_dist + 2
    }
}

fn solve_camelot_shift(camelot_from: Option<&str>, camelot_to: Option<&str>) -> i32 {
    let (Some(cf), Some(ct)) = (camelot_from.and_then(parse_camelot), camelot_to.and_then(parse_camelot)) else {
        return 0;
    };
    let base_dist = camelot_distance(cf, ct);
    if base_dist <= 1 {
        return 0;
    }
    let candidates = [-1, 1, -2, 2];
    let mut best_k = 0;
    let mut best_d = base_dist;
    for k in candidates {
        // +1 semitone = +7 steps on circle of fifths (Camelot wheel)
        let shifted_num = ((ct.0 - 1 + 7 * k).rem_euclid(12)) + 1;
        let d = camelot_distance(cf, (shifted_num, ct.1));
        if d < best_d {
            best_d = d;
            best_k = k;
        }
    }
    if best_d <= 1 || best_d + 2 <= base_dist {
        best_k
    } else {
        0
    }
}

pub fn deck_label(deck: DeckIndex) -> &'static str {
    match deck {
        DeckIndex::DeckA => "deck_a",
        DeckIndex::DeckB => "deck_b",
        DeckIndex::DeckC => "deck_c",
        DeckIndex::DeckD => "deck_d",
    }
}

/// Pairwise Acoustic Clash Solver & Multi-Lane Choreography Synthesizer.
pub fn analyze_deck_transition(
    from_deck: DeckIndex,
    to_deck: DeckIndex,
    from_analysis: Option<&LoadedDeckAnalysis>,
    to_analysis: Option<&LoadedDeckAnalysis>,
    overlap_bars: u32,
    camelot_from: Option<&str>,
    camelot_to: Option<&str>,
) -> TransitionAnalysis {
    let overlap = overlap_bars.clamp(4, 32) as usize;
    let from_lbl = deck_label(from_deck).to_string();
    let to_lbl = deck_label(to_deck).to_string();

    let key_shift = solve_camelot_shift(camelot_from, camelot_to);
    let tempo_delta_bpm = match (from_analysis, to_analysis) {
        (Some(fa), Some(ta)) => ta.original_bpm - fa.original_bpm,
        _ => 0.0,
    };

    let (mut rec_out, mut rec_in, mut clash_bars, mut voc_score, mut bass_score) =
        (32_u32, 0_u32, Vec::<u32>::new(), 0.0_f32, 0.0_f32);

    if let (Some(fa), Some(ta)) = (from_analysis, to_analysis) {
        let fb = &fa.acoustic_bars;
        let tb = &ta.acoustic_bars;
        if !fb.is_empty() && !tb.is_empty() {
            let max_out_start = fb.len().saturating_sub(overlap).max(0);
            let out_min = (fb.len() / 2).min(max_out_start);
            let mut out_cands: Vec<usize> = (out_min..=max_out_start)
                .filter(|b| b % 4 == 0)
                .collect();
            if out_cands.is_empty() {
                out_cands.push((fa.optimal_mix_out_bar as usize).min(max_out_start));
            }

            let max_in_start = tb.len().saturating_sub(overlap).max(0);
            let in_max = (tb.len() / 2).min(max_in_start);
            let mut in_cands: Vec<usize> = (0..=in_max).filter(|b| b % 4 == 0).collect();
            if in_cands.is_empty() {
                in_cands.push((ta.optimal_mix_in_bar as usize).min(max_in_start));
            }

            let mut best_cost = f32::INFINITY;
            for &ob in &out_cands {
                for &ib in &in_cands {
                    let span = overlap.min(fb.len() - ob).min(tb.len() - ib).max(1);
                    let mut v_acc = 0.0_f32;
                    let mut b_acc = 0.0_f32;
                    let mut c_bars = Vec::new();
                    for k in 0..span {
                        let a = &fb[ob + k];
                        let b = &tb[ib + k];
                        if a.vocal_presence > 0.36 && b.vocal_presence > 0.36 {
                            c_bars.push((ob + k) as u32);
                            v_acc += (a.vocal_presence * b.vocal_presence).sqrt();
                        }
                        if a.sub_bass_energy > 0.40 && b.sub_bass_energy > 0.40 {
                            b_acc += (a.sub_bass_energy * b.sub_bass_energy).sqrt();
                        }
                    }
                    let vs = (v_acc / (span as f32)).clamp(0.0, 1.0);
                    let bs = (b_acc / (span as f32)).clamp(0.0, 1.0);
                    let dist_pref = ((ob as i32 - fa.optimal_mix_out_bar as i32).abs() as f32
                        + (ib as i32 - ta.optimal_mix_in_bar as i32).abs() as f32)
                        * 0.015;
                    let cost = vs * 2.0 + bs * 0.8 + dist_pref;
                    if cost < best_cost {
                        best_cost = cost;
                        rec_out = ob as u32;
                        rec_in = ib as u32;
                        clash_bars = c_bars;
                        voc_score = vs;
                        bass_score = bs;
                    }
                }
            }
        }
    }

    let total_beats = (overlap as f64) * 4.0;
    let mid_beat = (total_beats * 0.5).round();
    let pre_mid = (mid_beat - 2.0).max(1.0);
    let post_mid = (mid_beat + 2.0).min(total_beats - 1.0);
    let exit_wash_start = (total_beats * 0.70).round().max(mid_beat);

    let recommend_auto_carve = voc_score > 0.25 || bass_score > 0.30 || !clash_bars.is_empty();

    let mut lanes = vec![
        CustomLaneEnvelope {
            deck: to_lbl.clone(),
            target: "fader".to_string(),
            keyframes: vec![
                CustomKeyframe { beat_offset: 0.0, value: 0.0, curve: Some("s_curve".to_string()) },
                CustomKeyframe { beat_offset: mid_beat, value: 0.92, curve: Some("s_curve".to_string()) },
                CustomKeyframe { beat_offset: total_beats, value: 1.0, curve: Some("linear".to_string()) },
            ],
        },
        CustomLaneEnvelope {
            deck: to_lbl.clone(),
            target: "stem_drums".to_string(),
            keyframes: vec![
                CustomKeyframe { beat_offset: 0.0, value: 0.85, curve: Some("s_curve".to_string()) },
                CustomKeyframe { beat_offset: 8.0_f64.min(mid_beat), value: 1.0, curve: Some("linear".to_string()) },
            ],
        },
        CustomLaneEnvelope {
            deck: to_lbl.clone(),
            target: "stem_bass".to_string(),
            keyframes: vec![
                CustomKeyframe { beat_offset: 0.0, value: 0.0, curve: Some("linear".to_string()) },
                CustomKeyframe { beat_offset: pre_mid, value: 0.0, curve: Some("equal_power_in".to_string()) },
                CustomKeyframe { beat_offset: post_mid, value: 1.0, curve: Some("linear".to_string()) },
            ],
        },
        CustomLaneEnvelope {
            deck: from_lbl.clone(),
            target: "stem_bass".to_string(),
            keyframes: vec![
                CustomKeyframe { beat_offset: 0.0, value: 1.0, curve: Some("linear".to_string()) },
                CustomKeyframe { beat_offset: pre_mid, value: 1.0, curve: Some("equal_power_cut".to_string()) },
                CustomKeyframe { beat_offset: post_mid, value: 0.0, curve: Some("linear".to_string()) },
            ],
        },
        CustomLaneEnvelope {
            deck: to_lbl.clone(),
            target: "eq_low_db".to_string(),
            keyframes: vec![
                CustomKeyframe { beat_offset: 0.0, value: -26.0, curve: Some("linear".to_string()) },
                CustomKeyframe { beat_offset: pre_mid, value: -24.0, curve: Some("s_curve".to_string()) },
                CustomKeyframe { beat_offset: post_mid, value: 0.0, curve: Some("linear".to_string()) },
            ],
        },
        CustomLaneEnvelope {
            deck: from_lbl.clone(),
            target: "eq_low_db".to_string(),
            keyframes: vec![
                CustomKeyframe { beat_offset: 0.0, value: 0.0, curve: Some("linear".to_string()) },
                CustomKeyframe { beat_offset: pre_mid, value: 0.0, curve: Some("s_curve".to_string()) },
                CustomKeyframe { beat_offset: post_mid, value: -26.0, curve: Some("linear".to_string()) },
            ],
        },
        CustomLaneEnvelope {
            deck: from_lbl.clone(),
            target: "dub_echo_send".to_string(),
            keyframes: vec![
                CustomKeyframe { beat_offset: 0.0, value: 0.0, curve: Some("linear".to_string()) },
                CustomKeyframe { beat_offset: exit_wash_start, value: 0.0, curve: Some("s_curve".to_string()) },
                CustomKeyframe { beat_offset: total_beats, value: 0.45, curve: Some("linear".to_string()) },
            ],
        },
        CustomLaneEnvelope {
            deck: from_lbl.clone(),
            target: "fader".to_string(),
            keyframes: vec![
                CustomKeyframe { beat_offset: 0.0, value: 1.0, curve: Some("linear".to_string()) },
                CustomKeyframe { beat_offset: mid_beat, value: 0.88, curve: Some("s_curve".to_string()) },
                CustomKeyframe { beat_offset: total_beats, value: 0.0, curve: Some("linear".to_string()) },
            ],
        },
    ];

    if !clash_bars.is_empty() || voc_score > 0.20 {
        lanes.push(CustomLaneEnvelope {
            deck: from_lbl.clone(),
            target: "stem_vocals".to_string(),
            keyframes: vec![
                CustomKeyframe { beat_offset: 0.0, value: 1.0, curve: Some("s_curve".to_string()) },
                CustomKeyframe { beat_offset: pre_mid, value: 0.15, curve: Some("linear".to_string()) },
                CustomKeyframe { beat_offset: total_beats, value: 0.0, curve: Some("linear".to_string()) },
            ],
        });
        lanes.push(CustomLaneEnvelope {
            deck: to_lbl.clone(),
            target: "stem_vocals".to_string(),
            keyframes: vec![
                CustomKeyframe { beat_offset: 0.0, value: 0.25, curve: Some("linear".to_string()) },
                CustomKeyframe { beat_offset: pre_mid, value: 0.45, curve: Some("s_curve".to_string()) },
                CustomKeyframe { beat_offset: post_mid, value: 1.0, curve: Some("linear".to_string()) },
            ],
        });
    }

    let key_note = if key_shift != 0 {
        format!(
            " Shift {} by {:+}st for harmonic match.",
            to_lbl, key_shift
        )
    } else {
        String::new()
    };
    let rationale = format!(
        "{}-bar overlap from {} bar {} into {} bar {}: vocal clash {:.2} ({} bars), sub-bass overlap {:.2}. Holds incoming bass muted until bar-midpoint swap with dub-echo exit wash.{}",
        overlap,
        from_lbl,
        rec_out,
        to_lbl,
        rec_in,
        voc_score,
        clash_bars.len(),
        bass_score,
        key_note
    );

    TransitionAnalysis {
        from_deck: from_lbl,
        to_deck: to_lbl,
        vocal_clash_score: voc_score,
        vocal_clash_bars: clash_bars,
        bass_clash_score: bass_score,
        recommended_out_bar: rec_out,
        recommended_in_bar: rec_in,
        recommended_key_shift_semitones: key_shift,
        tempo_delta_bpm,
        recommend_auto_carve,
        rationale,
        choreography_lanes: lanes,
        technique: None,
        technique_params: None,
        technique_params_vocal_style: None,
        pre_rendered_maskers: Vec::new(),
        bad_mix_report: None,
        plan_hash: None,
    }
}

fn parse_curve_kind(raw: Option<&str>) -> CurveKind {
    match raw.unwrap_or("s_curve").trim().to_ascii_lowercase().as_str() {
        "linear" => CurveKind::Linear,
        "equal_power_in" => CurveKind::EqualPowerIn,
        "equal_power_cut" => CurveKind::EqualPowerCut,
        "exponential" => CurveKind::Exponential,
        _ => CurveKind::SCurve,
    }
}

/// Converts multi-lane custom keyframes into a validated `ScheduledTransaction` ready for `TransactionManager`.
/// Returns `Err(ValidationError::InvalidTarget)` on unknown deck strings — no silent `deck_a`
/// coercion. Audit fix: previously corrupted every unknown deck string into Deck A.
pub fn build_custom_choreography_tx(
    tx_id: String,
    anchor_deck: DeckIndex,
    anchor_bar: u32,
    summary: String,
    lanes: &[CustomLaneEnvelope],
) -> Result<ScheduledTransaction, ValidationError> {
    let mut envelopes = Vec::new();
    let mut triggered_play_decks: Vec<DeckIndex> = Vec::new();

    for lane in lanes {
        let parsed_deck = DeckIndex::parse_str(&lane.deck).ok_or_else(|| {
            ValidationError::InvalidTarget {
                target: lane.deck.clone(),
                hint: "Deck must be DeckA|DeckB|DeckC|DeckD or deck_a|deck_b|deck_c|deck_d (A/B/C/D and 0/1/2/3 also accepted).".to_string(),
            }
        })?;
        let dk_norm = deck_label(parsed_deck);
        let target_path = if lane.target.contains('.') {
            lane.target.clone()
        } else {
            format!("{dk_norm}.{}", lane.target.trim())
        };

        if lane.target == "fader"
            && lane.keyframes.first().map(|k| k.value).unwrap_or(1.0) < 0.25
            && lane.keyframes.last().map(|k| k.value).unwrap_or(0.0) > 0.5
            && !triggered_play_decks.contains(&parsed_deck)
            && parsed_deck != anchor_deck
        {
            triggered_play_decks.push(parsed_deck);
            envelopes.push(EnvelopeSpec {
                target: format!("{dk_norm}.transport"),
                start_beat_offset: 0.0,
                duration_beats: None,
                from: None,
                to: None,
                curve: CurveKind::Linear,
                tension: 0.5,
                op: Some(DiscreteTransportOp::Play),
            });
        }

        if lane.keyframes.len() == 1 {
            let kf = &lane.keyframes[0];
            envelopes.push(EnvelopeSpec {
                target: target_path,
                start_beat_offset: kf.beat_offset.max(0.0),
                duration_beats: Some(0.0),
                from: Some(kf.value),
                to: Some(kf.value),
                curve: parse_curve_kind(kf.curve.as_deref()),
                tension: 0.5,
                op: None,
            });
        } else if lane.keyframes.len() >= 2 {
            for pair in lane.keyframes.windows(2) {
                let k0 = &pair[0];
                let k1 = &pair[1];
                let t0 = k0.beat_offset.max(0.0);
                let dur = (k1.beat_offset - t0).max(0.01);
                envelopes.push(EnvelopeSpec {
                    target: target_path.clone(),
                    start_beat_offset: t0,
                    duration_beats: Some(dur),
                    from: Some(k0.value),
                    to: Some(k1.value),
                    curve: parse_curve_kind(k0.curve.as_deref()),
                    tension: 0.55,
                    op: None,
                });
            }
        }
    }

    Ok(ScheduledTransaction {
        tx_id,
        mode: TransactionMode::PreviewThenArm,
        conflict_policy: Default::default(),
        summary: Some(summary),
        anchor: MusicalAnchor {
            reference_deck: anchor_deck,
            bar: anchor_bar.max(1),
            beat: 1,
            offset_beats: 0.0,
            quantize_grid: QuantizeGridSpec::Bar,
        },
        pre_actions: Vec::new(),
        envelopes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transition_analysis_with_vocal_style_chain_round_trips() {
        // Build a TransitionAnalysis carrying the typed E10 vocal-style
        // chain params; serialize to JSON and deserialize back; every field
        // must match exactly.
        let original = TransitionAnalysis {
            from_deck: "deck_a".to_string(),
            to_deck: "deck_b".to_string(),
            vocal_clash_score: 0.42,
            vocal_clash_bars: vec![8, 12],
            bass_clash_score: 0.31,
            recommended_out_bar: 16,
            recommended_in_bar: 4,
            recommended_key_shift_semitones: -1,
            tempo_delta_bpm: 2.5,
            recommend_auto_carve: true,
            rationale: "test rationale".to_string(),
            choreography_lanes: Vec::new(),
            technique: Some("e10_vocal_style".to_string()),
            technique_params: None,
            technique_params_vocal_style: Some(VocalStyleChainParams {
                kick_sidechain_db: Some(-3.0),
                formant_comp_st: Some(-1.0),
                dub_throw_beats: Some(2.0),
                reverse_swell_beats: Some(1.5),
                tape_drive_amount: Some(0.25),
                side_widener_amount: Some(0.4),
            }),
            pre_rendered_maskers: Vec::new(),
            bad_mix_report: None,
            plan_hash: None,
        };

        let json = serde_json::to_string(&original).expect("serialize TransitionAnalysis");
        let decoded: TransitionAnalysis =
            serde_json::from_str(&json).expect("deserialize TransitionAnalysis");

        let vs = decoded
            .technique_params_vocal_style
            .as_ref()
            .expect("vocal style chain must round-trip");
        assert_eq!(vs.kick_sidechain_db, Some(-3.0));
        assert_eq!(vs.formant_comp_st, Some(-1.0));
        assert_eq!(vs.dub_throw_beats, Some(2.0));
        assert_eq!(vs.reverse_swell_beats, Some(1.5));
        assert_eq!(vs.tape_drive_amount, Some(0.25));
        assert_eq!(vs.side_widener_amount, Some(0.4));

        assert_eq!(decoded.from_deck, "deck_a");
        assert_eq!(decoded.to_deck, "deck_b");
        assert_eq!(decoded.recommended_key_shift_semitones, -1);
        assert_eq!(decoded.vocal_clash_bars, vec![8, 12]);
        assert_eq!(decoded.technique.as_deref(), Some("e10_vocal_style"));
    }

    #[test]
    fn bad_mix_metrics_defaults_exist_for_e7_backwards_compat() {
        // Simulate an E7 transition emitting the old 19-key BadMixReport — no E10 metrics
        let e7_json = r#"{
            "passed": true,
            "penalty": 0.42,
            "hard_trips": [],
            "metrics": {
                "sethares_roughness_excess_90p": 1.0,
                "hpcp_correlation": 0.85,
                "tonnetz_distance": 0.5,
                "flam_count": 0,
                "mfcc_mahalanobis": 1.2,
                "spectral_tilt_delta_db_oct": 0.3,
                "momentary_lufs_jump": 0.8,
                "short_term_lufs_jump": 0.4,
                "true_peak_dbtp": -1.5,
                "psr_drop_db": 0.0,
                "iacc_delta": 0.1,
                "mono_sum_cancel_db_max": -1.0,
                "groove_crosscorr": 0.7,
                "swing_ratio_delta": 0.02,
                "harsh_to_warm_db_delta": 0.5
            }
        }"#;
        let report: BadMixReport =
            serde_json::from_str(e7_json).expect("E7 legacy JSON must deserialize");
        assert_eq!(report.metrics.lpc_formant_drift_hz, 0.0);
        assert_eq!(report.metrics.host_beat_continuity, 1.0);
        assert_eq!(report.metrics.vocal_breath_valley_alignment_ms, 0.0);
        assert!(report.passed);
    }

    #[test]
    fn bad_mix_metrics_e10_populates_new_fields() {
        let e10_json = r#"{
            "passed": true, "penalty": 0.3, "hard_trips": [],
            "metrics": {
                "sethares_roughness_excess_90p": 1.0, "hpcp_correlation": 0.85,
                "tonnetz_distance": 0.5, "flam_count": 0, "mfcc_mahalanobis": 1.2,
                "spectral_tilt_delta_db_oct": 0.3, "momentary_lufs_jump": 0.8,
                "short_term_lufs_jump": 0.4, "true_peak_dbtp": -1.5,
                "psr_drop_db": 0.0, "iacc_delta": 0.1, "mono_sum_cancel_db_max": -1.0,
                "groove_crosscorr": 0.7, "swing_ratio_delta": 0.02, "harsh_to_warm_db_delta": 0.5,
                "lpc_formant_drift_hz": 35.17,
                "host_beat_continuity": 0.9985,
                "vocal_breath_valley_alignment_ms": 42.5
            }
        }"#;
        let report: BadMixReport =
            serde_json::from_str(e10_json).expect("E10 JSON must deserialize");
        assert!((report.metrics.lpc_formant_drift_hz - 35.17).abs() < 1e-5);
        assert!((report.metrics.host_beat_continuity - 0.9985).abs() < 1e-5);
        assert!((report.metrics.vocal_breath_valley_alignment_ms - 42.5).abs() < 1e-5);
    }
}
