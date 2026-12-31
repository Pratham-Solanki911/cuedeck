// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::eq_lr4::BiquadStereoF64;

/// Complementary 4-stem output whose sum equals `aligned_ref` (`AP2(200 Hz, frame)`).
#[derive(Clone, Copy, Debug, Default)]
pub struct StemComponents {
    pub drums: [f32; 2],
    pub bass: [f32; 2],
    pub vocals: [f32; 2],
    pub other: [f32; 2],
    pub aligned_ref: [f32; 2],
}

/// Zero-allocation Real-Time 4-Stem Spectral / Spatial / Transient Matrix:
/// - **Identity Guarantee:** When all 4 stem gains are within `1e-4` of `1.0`, returns exact
///   untouched `[L, R]` (`0.0 dB` null-test transparent) while keeping filter states warm.
/// - **Algebraic Completeness:** `S_bass + S_drums + S_vocals + S_other == AP2(200 Hz, [L, R])`
///   to `< 1e-6`, with `0.000 dB` flat magnitude across `0 Hz .. Nyquist` (zero phase holes).
///   - `S_bass`: LR4 `< 200 Hz` sustained bass (`(1 - m_kick) * low`).
///   - `S_drums`: High-band transient mask `m_trans * high` + sub-kick transient `m_kick * low`.
///   - `S_vocals`: Center (`Mid`) bandpass (`250 Hz - 4.5 kHz`) of non-transient residual.
///   - `S_other`: Complementary stereo harmonic residual (`H_sust - S_vocals`).
#[derive(Clone, Copy, Debug)]
pub struct RtStemIsolator {
    sample_rate: f64,

    // LR4 200 Hz crossover (24 dB/oct)
    lp_low_1: BiquadStereoF64,
    lp_low_2: BiquadStereoF64,
    hp_low_1: BiquadStereoF64,
    hp_low_2: BiquadStereoF64,

    // Center vocal formant bandpass (250 Hz HP -> 4500 Hz LP on mono Mid)
    voc_hp_1: BiquadStereoF64,
    voc_lp_1: BiquadStereoF64,

    // Fast (1.5 ms) vs Slow (35 ms) envelope followers for transient separation
    alpha_fast: f64,
    alpha_slow: f64,
    alpha_mask_rel: f64,
    fast_high_env: f64,
    slow_high_env: f64,
    mask_trans: f64,

    fast_low_env: f64,
    slow_low_env: f64,
    mask_kick: f64,
}

impl RtStemIsolator {
    pub fn new(sample_rate: f32) -> Self {
        let sr = (sample_rate as f64).max(8000.0);
        let mut iso = Self {
            sample_rate: sr,
            lp_low_1: BiquadStereoF64::identity(),
            lp_low_2: BiquadStereoF64::identity(),
            hp_low_1: BiquadStereoF64::identity(),
            hp_low_2: BiquadStereoF64::identity(),
            voc_hp_1: BiquadStereoF64::identity(),
            voc_lp_1: BiquadStereoF64::identity(),
            alpha_fast: 1.0 - (-1.0 / (0.0015 * sr)).exp(),
            alpha_slow: 1.0 - (-1.0 / (0.0350 * sr)).exp(),
            alpha_mask_rel: 1.0 - (-1.0 / (0.0120 * sr)).exp(),
            fast_high_env: 0.0,
            slow_high_env: 0.0,
            mask_trans: 0.0,
            fast_low_env: 0.0,
            slow_low_env: 0.0,
            mask_kick: 0.0,
        };
        iso.configure_filters();
        iso
    }

    fn configure_filters(&mut self) {
        self.lp_low_1.set_butterworth_lp(200.0, self.sample_rate);
        self.lp_low_2.set_butterworth_lp(200.0, self.sample_rate);
        self.hp_low_1.set_butterworth_hp(200.0, self.sample_rate);
        self.hp_low_2.set_butterworth_hp(200.0, self.sample_rate);

        self.voc_hp_1.set_butterworth_hp(250.0, self.sample_rate);
        self.voc_lp_1.set_butterworth_lp(4500.0, self.sample_rate);
    }

    pub fn reset(&mut self) {
        self.lp_low_1.reset_state();
        self.lp_low_2.reset_state();
        self.hp_low_1.reset_state();
        self.hp_low_2.reset_state();
        self.voc_hp_1.reset_state();
        self.voc_lp_1.reset_state();
        self.fast_high_env = 0.0;
        self.slow_high_env = 0.0;
        self.mask_trans = 0.0;
        self.fast_low_env = 0.0;
        self.slow_low_env = 0.0;
        self.mask_kick = 0.0;
    }

    /// Decomposes one stereo frame into 4 complementary stems whose sum equals `aligned_ref`.
    /// Zero heap allocations.
    #[inline]
    pub fn decompose(&mut self, frame: [f32; 2]) -> StemComponents {
        let x = [frame[0] as f64, frame[1] as f64];

        // 1. LR4 200 Hz phase-aligned split (`low + high == AP2(200 Hz, x)`)
        let low = self
            .lp_low_2
            .process_stereo(self.lp_low_1.process_stereo(x));
        let high = self
            .hp_low_2
            .process_stereo(self.hp_low_1.process_stereo(x));
        let aligned_ref = [
            (low[0] + high[0]) as f32,
            (low[1] + high[1]) as f32,
        ];

        // 2. Fast (1.5 ms) vs Slow (35 ms) envelope ratio on high & low bands for percussive transients
        let abs_h = 0.5 * (high[0].abs() + high[1].abs());
        self.fast_high_env += self.alpha_fast * (abs_h - self.fast_high_env);
        self.slow_high_env += self.alpha_slow * (abs_h - self.slow_high_env);
        let ratio_h = self.fast_high_env / (self.slow_high_env + 1e-6);
        let target_trans = ((ratio_h - 1.25) / 1.35).clamp(0.0, 1.0);
        if target_trans >= self.mask_trans {
            self.mask_trans = target_trans;
        } else {
            self.mask_trans += self.alpha_mask_rel * (target_trans - self.mask_trans);
        }

        let abs_l = 0.5 * (low[0].abs() + low[1].abs());
        self.fast_low_env += self.alpha_fast * (abs_l - self.fast_low_env);
        self.slow_low_env += self.alpha_slow * (abs_l - self.slow_low_env);
        let ratio_l = self.fast_low_env / (self.slow_low_env + 1e-6);
        let target_kick = ((ratio_l - 1.35) / 1.35).clamp(0.0, 0.85);
        if target_kick >= self.mask_kick {
            self.mask_kick = target_kick;
        } else {
            self.mask_kick += self.alpha_mask_rel * (target_kick - self.mask_kick);
        }

        let m_t = self.mask_trans;
        let m_k = self.mask_kick;

        // 3. Drums & Bass
        let drums_l = low[0] * m_k + high[0] * m_t;
        let drums_r = low[1] * m_k + high[1] * m_t;
        let bass_l = low[0] * (1.0 - m_k);
        let bass_r = low[1] * (1.0 - m_k);

        // 4. Sustained harmonic residual -> Center vocal formant band (250 Hz - 4.5 kHz) vs Other
        let h_sust_l = high[0] * (1.0 - m_t);
        let h_sust_r = high[1] * (1.0 - m_t);
        let mid_sust = 0.5 * (h_sust_l + h_sust_r);

        let voc_hp = self.voc_hp_1.process_stereo([mid_sust, mid_sust]);
        let voc_bp = self.voc_lp_1.process_stereo(voc_hp);
        let voc = voc_bp[0];

        let other_l = h_sust_l - voc;
        let other_r = h_sust_r - voc;

        StemComponents {
            drums: [drums_l as f32, drums_r as f32],
            bass: [bass_l as f32, bass_r as f32],
            vocals: [voc as f32, voc as f32],
            other: [other_l as f32, other_r as f32],
            aligned_ref,
        }
    }

    /// Processes a stereo frame with per-stem gains `[drums, bass, vocals, other]`.
    /// Returns untouched `frame` when all 4 gains are within `1e-4` of `1.0`.
    #[inline]
    pub fn process_frame(&mut self, frame: [f32; 2], gains: [f32; 4]) -> [f32; 2] {
        let comp = self.decompose(frame);
        if (gains[0] - 1.0).abs() < 1e-4
            && (gains[1] - 1.0).abs() < 1e-4
            && (gains[2] - 1.0).abs() < 1e-4
            && (gains[3] - 1.0).abs() < 1e-4
        {
            return frame;
        }

        let gd = gains[0].clamp(0.0, 2.0);
        let gb = gains[1].clamp(0.0, 2.0);
        let gv = gains[2].clamp(0.0, 2.0);
        let go = gains[3].clamp(0.0, 2.0);

        [
            comp.drums[0] * gd + comp.bass[0] * gb + comp.vocals[0] * gv + comp.other[0] * go,
            comp.drums[1] * gd + comp.bass[1] * gb + comp.vocals[1] * gv + comp.other[1] * go,
        ]
    }
}
