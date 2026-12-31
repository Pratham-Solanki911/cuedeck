// SPDX-License-Identifier: MIT OR Apache-2.0

use serde::{Deserialize, Serialize};

use crate::eq_lr4::BiquadStereoF64;

pub const MAX_CARVE_BLOCK_FRAMES: usize = 2048;

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AutoCarveStatus {
    pub enabled: bool,
    pub active_vocal_duck_db: f32,
    pub active_bass_duck_db: f32,
}

#[derive(Clone, Copy, Debug)]
struct DeckCarveState {
    // Vocal-band detector (300 Hz - 3.8 kHz on Mid)
    det_voc_hp: BiquadStereoF64,
    det_voc_lp: BiquadStereoF64,
    // Sub-bass detector (< 150 Hz on Mid)
    det_bass_lp: BiquadStereoF64,
    vocal_env: f64,
    bass_env: f64,

    // Active carve filters
    mid_peaking: BiquadStereoF64,
    bass_shelf: BiquadStereoF64,
    cur_vocal_cut_db: f32,
    cur_bass_cut_db: f32,
    applied_vocal_db: f32,
    applied_bass_db: f32,
}

impl DeckCarveState {
    fn new(sr: f64) -> Self {
        let mut det_voc_hp = BiquadStereoF64::identity();
        det_voc_hp.set_butterworth_hp(300.0, sr);
        let mut det_voc_lp = BiquadStereoF64::identity();
        det_voc_lp.set_butterworth_lp(3800.0, sr);
        let mut det_bass_lp = BiquadStereoF64::identity();
        det_bass_lp.set_butterworth_lp(150.0, sr);

        Self {
            det_voc_hp,
            det_voc_lp,
            det_bass_lp,
            vocal_env: 0.0,
            bass_env: 0.0,
            mid_peaking: BiquadStereoF64::identity(),
            bass_shelf: BiquadStereoF64::identity(),
            cur_vocal_cut_db: 0.0,
            cur_bass_cut_db: 0.0,
            applied_vocal_db: 0.0,
            applied_bass_db: 0.0,
        }
    }
}

/// Zero-allocation Real-Time Cross-Deck Dynamic Vocal & Sub-Bass Auto-Carver.
/// - Single solo deck or disabled: passes untouched (`0.0 dB` within `1e-4`).
/// - Two+ audible decks with simultaneous vocal or sub-bass energy: smoothly carves competing
///   non-dominant decks at `1850 Hz` (`Q = 0.85`, Mid-channel RBJ peaking up to `vocal_duck_db`)
///   and `< 145 Hz` (RBJ low-shelf up to `bass_duck_db`) with `10 ms` attack / `150 ms` release.
pub struct CrossDeckAutoCarver {
    sample_rate: f64,
    pub enabled: bool,
    pub vocal_duck_db: f32,
    pub bass_duck_db: f32,
    alpha_att: f64,
    alpha_rel: f64,
    decks: [DeckCarveState; 4],
    last_dom_vocal: Option<usize>,
    last_dom_bass: Option<usize>,
}

impl CrossDeckAutoCarver {
    pub fn new(sample_rate: f32) -> Self {
        let sr = (sample_rate as f64).max(8000.0);
        Self {
            sample_rate: sr,
            enabled: false,
            vocal_duck_db: -4.5,
            bass_duck_db: -4.0,
            alpha_att: 1.0 - (-1.0 / (0.010 * sr)).exp(),
            alpha_rel: 1.0 - (-1.0 / (0.150 * sr)).exp(),
            decks: [
                DeckCarveState::new(sr),
                DeckCarveState::new(sr),
                DeckCarveState::new(sr),
                DeckCarveState::new(sr),
            ],
            last_dom_vocal: None,
            last_dom_bass: None,
        }
    }

    pub fn set_params(&mut self, enabled: bool, vocal_duck_db: f32, bass_duck_db: f32) {
        self.enabled = enabled;
        self.vocal_duck_db = if vocal_duck_db.is_finite() {
            -vocal_duck_db.abs().clamp(0.0, 9.0)
        } else {
            -4.5
        };
        self.bass_duck_db = if bass_duck_db.is_finite() {
            -bass_duck_db.abs().clamp(0.0, 9.0)
        } else {
            -4.0
        };
    }

    /// Processes up to `MAX_CARVE_BLOCK_FRAMES` across 4 post-fader weighted deck buffers in-place.
    /// Zero heap allocations.
    pub fn process_block(
        &mut self,
        deck_buffers: [&mut [[f32; 2]]; 4],
        frames: usize,
        audible_weights: [f32; 4],
        master_deck_idx: Option<usize>,
    ) -> AutoCarveStatus {
        let n = frames.min(MAX_CARVE_BLOCK_FRAMES);
        if n == 0 {
            return AutoCarveStatus {
                enabled: self.enabled,
                active_vocal_duck_db: 0.0,
                active_bass_duck_db: 0.0,
            };
        }

        let mut active = [false; 4];
        let mut active_count = 0_usize;
        for d in 0..4 {
            let mut max_abs = 0.0_f32;
            for i in 0..n {
                let s = deck_buffers[d][i];
                max_abs = max_abs.max(s[0].abs()).max(s[1].abs());
            }
            if max_abs > 1e-4 {
                active[d] = true;
                active_count += 1;
            }
        }

        // Fast bypass if disabled and all filters already settled at 0 dB
        let any_residual_cut = self
            .decks
            .iter()
            .any(|st| st.cur_vocal_cut_db < -0.02 || st.cur_bass_cut_db < -0.02);

        if !self.enabled && !any_residual_cut {
            return AutoCarveStatus {
                enabled: false,
                active_vocal_duck_db: 0.0,
                active_bass_duck_db: 0.0,
            };
        }

        // 1. Update per-deck vocal (300-3800 Hz Mid) and sub-bass (<150 Hz) envelopes
        for d in 0..4 {
            let st = &mut self.decks[d];
            if !active[d] {
                let decay = (1.0 - self.alpha_rel).powi(n as i32);
                st.vocal_env *= decay;
                st.bass_env *= decay;
                continue;
            }
            for i in 0..n {
                let s = deck_buffers[d][i];
                let mid = 0.5 * ((s[0] as f64) + (s[1] as f64));
                let voc = st
                    .det_voc_lp
                    .process_stereo(st.det_voc_hp.process_stereo([mid, mid]))[0]
                    .abs();
                let bass = st.det_bass_lp.process_stereo([mid, mid])[0].abs();

                let av = if voc > st.vocal_env {
                    self.alpha_att
                } else {
                    self.alpha_rel
                };
                st.vocal_env += av * (voc - st.vocal_env);

                let ab = if bass > st.bass_env {
                    self.alpha_att
                } else {
                    self.alpha_rel
                };
                st.bass_env += ab * (bass - st.bass_env);
            }
        }

        // 2. Single solo deck guarantee: pass single active deck untouched (0.0 dB) when settled
        if active_count < 2 && !any_residual_cut {
            for st in &mut self.decks {
                st.cur_vocal_cut_db = 0.0;
                st.cur_bass_cut_db = 0.0;
                if st.applied_vocal_db != 0.0 {
                    st.mid_peaking.set_peaking_eq(1850.0, 0.85, 0.0, self.sample_rate);
                    st.applied_vocal_db = 0.0;
                }
                if st.applied_bass_db != 0.0 {
                    st.bass_shelf.set_low_shelf(145.0, 0.0, self.sample_rate);
                    st.applied_bass_db = 0.0;
                }
            }
            return AutoCarveStatus {
                enabled: self.enabled,
                active_vocal_duck_db: 0.0,
                active_bass_duck_db: 0.0,
            };
        }

        // 3. Determine dominant vocal and dominant bass decks with smooth hysteresis
        let mut target_vocal_cut = [0.0_f32; 4];
        let mut target_bass_cut = [0.0_f32; 4];

        if self.enabled && active_count >= 2 {
            let mut dom_voc = 0_usize;
            let mut best_voc_score = -1.0_f64;
            let mut dom_bass = 0_usize;
            let mut best_bass_score = -1.0_f64;

            for d in 0..4 {
                if !active[d] {
                    continue;
                }
                let w = 0.60 + 0.40 * (audible_weights[d].clamp(0.0, 1.0) as f64);
                let master_bonus = if master_deck_idx == Some(d) { 1.06 } else { 1.0 };
                let voc_hyst = if self.last_dom_vocal == Some(d) { 1.08 } else { 1.0 };
                let bass_hyst = if self.last_dom_bass == Some(d) { 1.08 } else { 1.0 };

                let vs = self.decks[d].vocal_env * w * master_bonus * voc_hyst;
                if vs > best_voc_score {
                    best_voc_score = vs;
                    dom_voc = d;
                }
                let bs = self.decks[d].bass_env * w * master_bonus * bass_hyst;
                if bs > best_bass_score {
                    best_bass_score = bs;
                    dom_bass = d;
                }
            }
            self.last_dom_vocal = Some(dom_voc);
            self.last_dom_bass = Some(dom_bass);

            let dom_voc_env = self.decks[dom_voc].vocal_env;
            let dom_bass_env = self.decks[dom_bass].bass_env;

            for d in 0..4 {
                if !active[d] {
                    continue;
                }
                if d != dom_voc && dom_voc_env > 0.003 && self.decks[d].vocal_env > 0.003 {
                    let overlap = ((self.decks[d].vocal_env / dom_voc_env).min(1.0) as f32)
                        .clamp(0.45, 1.0);
                    target_vocal_cut[d] = self.vocal_duck_db * overlap;
                }
                if d != dom_bass && dom_bass_env > 0.003 && self.decks[d].bass_env > 0.003 {
                    let overlap = ((self.decks[d].bass_env / dom_bass_env).min(1.0) as f32)
                        .clamp(0.45, 1.0);
                    target_bass_cut[d] = self.bass_duck_db * overlap;
                }
            }
        }

        // 4. Smooth cut envelopes (10 ms attack / 150 ms release) and carve Mid/Sub-Bass in-place
        let mut deepest_voc = 0.0_f32;
        let mut deepest_bass = 0.0_f32;
        let alpha_att_f = self.alpha_att as f32;
        let alpha_rel_f = self.alpha_rel as f32;

        for d in 0..4 {
            let st = &mut self.decks[d];
            if !active[d] && st.cur_vocal_cut_db > -0.02 && st.cur_bass_cut_db > -0.02 {
                st.cur_vocal_cut_db = 0.0;
                st.cur_bass_cut_db = 0.0;
                continue;
            }

            let tv = target_vocal_cut[d];
            let tb = target_bass_cut[d];

            for i in 0..n {
                let av = if tv < st.cur_vocal_cut_db {
                    alpha_att_f
                } else {
                    alpha_rel_f
                };
                st.cur_vocal_cut_db += av * (tv - st.cur_vocal_cut_db);

                let ab = if tb < st.cur_bass_cut_db {
                    alpha_att_f
                } else {
                    alpha_rel_f
                };
                st.cur_bass_cut_db += ab * (tb - st.cur_bass_cut_db);

                if (i & 15) == 0 {
                    if (st.cur_vocal_cut_db - st.applied_vocal_db).abs() > 0.05
                        || (st.cur_vocal_cut_db > -0.02 && st.applied_vocal_db != 0.0)
                    {
                        let g = if st.cur_vocal_cut_db > -0.02 {
                            0.0
                        } else {
                            st.cur_vocal_cut_db
                        };
                        st.mid_peaking
                            .set_peaking_eq(1850.0, 0.85, g as f64, self.sample_rate);
                        st.applied_vocal_db = g;
                    }
                    if (st.cur_bass_cut_db - st.applied_bass_db).abs() > 0.05
                        || (st.cur_bass_cut_db > -0.02 && st.applied_bass_db != 0.0)
                    {
                        let g = if st.cur_bass_cut_db > -0.02 {
                            0.0
                        } else {
                            st.cur_bass_cut_db
                        };
                        st.bass_shelf
                            .set_low_shelf(145.0, g as f64, self.sample_rate);
                        st.applied_bass_db = g;
                    }
                }

                if active[d] && (st.applied_vocal_db < -0.02 || st.applied_bass_db < -0.02) {
                    let s = deck_buffers[d][i];
                    let mid = 0.5 * ((s[0] as f64) + (s[1] as f64));
                    let side = 0.5 * ((s[0] as f64) - (s[1] as f64));
                    let carved_mid = if st.applied_vocal_db < -0.02 {
                        st.mid_peaking.process_stereo([mid, mid])[0]
                    } else {
                        mid
                    };
                    let ms_out = [carved_mid + side, carved_mid - side];
                    let shelf_out = if st.applied_bass_db < -0.02 {
                        st.bass_shelf.process_stereo(ms_out)
                    } else {
                        ms_out
                    };
                    deck_buffers[d][i] = [shelf_out[0] as f32, shelf_out[1] as f32];
                }
            }

            if st.cur_vocal_cut_db > -0.01 {
                st.cur_vocal_cut_db = 0.0;
            }
            if st.cur_bass_cut_db > -0.01 {
                st.cur_bass_cut_db = 0.0;
            }
            deepest_voc = deepest_voc.min(st.cur_vocal_cut_db);
            deepest_bass = deepest_bass.min(st.cur_bass_cut_db);
        }

        AutoCarveStatus {
            enabled: self.enabled,
            active_vocal_duck_db: deepest_voc,
            active_bass_duck_db: deepest_bass,
        }
    }
}
