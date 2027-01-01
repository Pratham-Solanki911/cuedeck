// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

use crate::declick::{ms_to_frames, LinearRamp};

/// Double-precision Direct Form II Transposed stereo biquad filter.
#[derive(Clone, Copy, Debug, Default)]
pub struct BiquadStereoF64 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: [f64; 2],
    z2: [f64; 2],
}

impl BiquadStereoF64 {
    #[inline]
    pub const fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    #[inline]
    pub fn reset_state(&mut self) {
        self.z1 = [0.0; 2];
        self.z2 = [0.0; 2];
    }

    /// 2nd-order Butterworth Low-Pass (`Q = 1/sqrt(2)`). Two in cascade form an LR4 24 dB/oct LP.
    pub fn set_butterworth_lp(&mut self, freq_hz: f64, sample_rate: f64) {
        let f = freq_hz.clamp(10.0, sample_rate * 0.49);
        let k = (PI * f / sample_rate).tan();
        let k2 = k * k;
        let norm = 1.0 / (1.0 + SQRT_2 * k + k2);
        self.b0 = k2 * norm;
        self.b1 = 2.0 * self.b0;
        self.b2 = self.b0;
        self.a1 = 2.0 * (k2 - 1.0) * norm;
        self.a2 = (1.0 - SQRT_2 * k + k2) * norm;
    }

    /// 2nd-order Butterworth High-Pass (`Q = 1/sqrt(2)`). Two in cascade form an LR4 24 dB/oct HP.
    pub fn set_butterworth_hp(&mut self, freq_hz: f64, sample_rate: f64) {
        let f = freq_hz.clamp(10.0, sample_rate * 0.49);
        let k = (PI * f / sample_rate).tan();
        let k2 = k * k;
        let norm = 1.0 / (1.0 + SQRT_2 * k + k2);
        self.b0 = norm;
        self.b1 = -2.0 * norm;
        self.b2 = norm;
        self.a1 = 2.0 * (k2 - 1.0) * norm;
        self.a2 = (1.0 - SQRT_2 * k + k2) * norm;
    }

    /// 2nd-order Butterworth All-Pass (`Q = 1/sqrt(2)`).
    /// Matches the exact phase response of `LR4_LP(fc) + LR4_HP(fc)`, guaranteeing exact unity
    /// flat reconstruction (`|H(jw)| == 1.0`, 0.0000 dB error) across 0 Hz .. Nyquist.
    pub fn set_butterworth_ap(&mut self, freq_hz: f64, sample_rate: f64) {
        let f = freq_hz.clamp(10.0, sample_rate * 0.49);
        let k = (PI * f / sample_rate).tan();
        let k2 = k * k;
        let norm = 1.0 / (1.0 + SQRT_2 * k + k2);
        let a1 = 2.0 * (k2 - 1.0) * norm;
        let a2 = (1.0 - SQRT_2 * k + k2) * norm;
        self.b0 = a2;
        self.b1 = a1;
        self.b2 = 1.0;
        self.a1 = a1;
        self.a2 = a2;
    }

    /// RBJ Band-Pass filter with constant 0 dB peak gain (`skirt` form: `H(w0) = 1.0`).
    /// Used by the 32-band dynamic unmasker bandpass bank. `q` clamped to `[0.1, 12.0]`.
    pub fn set_bandpass_cpg(&mut self, freq_hz: f64, q: f64, sample_rate: f64) {
        let f = freq_hz.clamp(10.0, sample_rate * 0.48);
        let q_safe = q.clamp(0.1, 12.0);
        let w0 = 2.0 * PI * f / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q_safe);
        let inv_a0 = 1.0 / (1.0 + alpha);
        self.b0 = alpha * inv_a0;
        self.b1 = 0.0;
        self.b2 = -alpha * inv_a0;
        self.a1 = (-2.0 * cos_w0) * inv_a0;
        self.a2 = (1.0 - alpha) * inv_a0;
    }

    /// RBJ Peaking EQ filter (`gain_db` in `[-18.0, +18.0]`; `|gain_db| < 1e-4` is exact 0 dB identity).
    pub fn set_peaking_eq(&mut self, freq_hz: f64, q: f64, gain_db: f64, sample_rate: f64) {
        if gain_db.abs() < 1e-4 {
            self.b0 = 1.0;
            self.b1 = 0.0;
            self.b2 = 0.0;
            self.a1 = 0.0;
            self.a2 = 0.0;
            return;
        }
        let f = freq_hz.clamp(15.0, sample_rate * 0.48);
        let q_safe = q.clamp(0.1, 12.0);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * f / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q_safe);

        let a0 = 1.0 + alpha / a;
        let inv_a0 = 1.0 / a0;
        self.b0 = (1.0 + alpha * a) * inv_a0;
        self.b1 = (-2.0 * cos_w0) * inv_a0;
        self.b2 = (1.0 - alpha * a) * inv_a0;
        self.a1 = (-2.0 * cos_w0) * inv_a0;
        self.a2 = (1.0 - alpha / a) * inv_a0;
    }

    /// RBJ Low-Shelf EQ filter (`S = 1.0` Butterworth slope; `|gain_db| < 1e-4` is exact 0 dB identity).
    pub fn set_low_shelf(&mut self, freq_hz: f64, gain_db: f64, sample_rate: f64) {
        if gain_db.abs() < 1e-4 {
            self.b0 = 1.0;
            self.b1 = 0.0;
            self.b2 = 0.0;
            self.a1 = 0.0;
            self.a2 = 0.0;
            return;
        }
        let f = freq_hz.clamp(15.0, sample_rate * 0.48);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * f / sample_rate;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 * FRAC_1_SQRT_2;
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let inv_a0 = 1.0 / a0;
        self.b0 = (a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha)) * inv_a0;
        self.b1 = (2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0)) * inv_a0;
        self.b2 = (a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha)) * inv_a0;
        self.a1 = (-2.0 * ((a - 1.0) + (a + 1.0) * cos_w0)) * inv_a0;
        self.a2 = ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0;
    }

    #[inline]
    pub fn process_stereo(&mut self, x: [f64; 2]) -> [f64; 2] {
        let mut y = [0.0; 2];
        for ch in 0..2 {
            let out = self.b0 * x[ch] + self.z1[ch];
            let mut nz1 = self.b1 * x[ch] - self.a1 * out + self.z2[ch];
            let mut nz2 = self.b2 * x[ch] - self.a2 * out;
            if nz1.abs() < 1e-20 {
                nz1 = 0.0;
            }
            if nz2.abs() < 1e-20 {
                nz2 = 0.0;
            }
            self.z1[ch] = nz1;
            self.z2[ch] = nz2;
            y[ch] = out;
        }
        y
    }
}

/// Converts isolator dB gain (`[-inf, +6.0]`) to linear amplitude with full-kill at `<= -90 dB`.
#[inline]
pub fn isolator_db_to_linear(db: f32, kill: bool) -> f32 {
    if kill || !db.is_finite() && db.is_sign_negative() || db <= -90.0 {
        return 0.0;
    }
    let clamped = db.clamp(-90.0, 6.0);
    if clamped < -60.0 {
        // Smooth taper from -60 dB (0.001) down to 0.0 at -90 dB for clickless full-kill closure
        let base_m60 = 0.001_f32;
        let frac = (clamped + 90.0) / 30.0;
        base_m60 * frac
    } else {
        10.0_f32.powf(clamped * 0.05)
    }
}

/// Linkwitz-Riley 4th-order (`LR4`, `24 dB/oct`) phase-aligned 3-band Isolator EQ
/// with configurable `low_mid_hz` (default `250 Hz`) and `mid_high_hz` (default `2500 Hz`),
/// full-kill (`-inf` -> `0.0`) to `+6.0 dB` range, and zero-allocation parameter smoothing.
#[derive(Clone, Copy, Debug)]
pub struct Lr4IsolatorEq {
    sample_rate: f64,
    low_mid_hz: f64,
    mid_high_hz: f64,

    // Split 1 @ low_mid_hz
    lp_low_1: BiquadStereoF64,
    lp_low_2: BiquadStereoF64,
    hp_low_1: BiquadStereoF64,
    hp_low_2: BiquadStereoF64,

    // All-pass on Low branch @ mid_high_hz for exact phase alignment
    ap_low_high: BiquadStereoF64,

    // Split 2 on upper branch @ mid_high_hz -> Mid & High
    lp_high_1: BiquadStereoF64,
    lp_high_2: BiquadStereoF64,
    hp_high_1: BiquadStereoF64,
    hp_high_2: BiquadStereoF64,

    low_db: f32,
    mid_db: f32,
    high_db: f32,
    low_kill: bool,
    mid_kill: bool,
    high_kill: bool,

    low_gain: LinearRamp,
    mid_gain: LinearRamp,
    high_gain: LinearRamp,
    smooth_frames: usize,
}

impl Lr4IsolatorEq {
    pub fn new(sample_rate: f32) -> Self {
        let sr = (sample_rate as f64).max(8000.0);
        let mut eq = Self {
            sample_rate: sr,
            low_mid_hz: 250.0,
            mid_high_hz: 2500.0,
            lp_low_1: BiquadStereoF64::identity(),
            lp_low_2: BiquadStereoF64::identity(),
            hp_low_1: BiquadStereoF64::identity(),
            hp_low_2: BiquadStereoF64::identity(),
            ap_low_high: BiquadStereoF64::identity(),
            lp_high_1: BiquadStereoF64::identity(),
            lp_high_2: BiquadStereoF64::identity(),
            hp_high_1: BiquadStereoF64::identity(),
            hp_high_2: BiquadStereoF64::identity(),
            low_db: 0.0,
            mid_db: 0.0,
            high_db: 0.0,
            low_kill: false,
            mid_kill: false,
            high_kill: false,
            low_gain: LinearRamp::new(1.0),
            mid_gain: LinearRamp::new(1.0),
            high_gain: LinearRamp::new(1.0),
            smooth_frames: ms_to_frames(3.0, sample_rate),
        };
        eq.set_crossovers(250.0, 2500.0);
        eq
    }

    pub fn set_crossovers(&mut self, low_mid_hz: f32, mid_high_hz: f32) {
        let f_low = (low_mid_hz as f64).clamp(60.0, 800.0);
        let f_high = (mid_high_hz as f64).clamp(f_low + 200.0, (self.sample_rate * 0.45).min(12000.0));
        self.low_mid_hz = f_low;
        self.mid_high_hz = f_high;

        self.lp_low_1.set_butterworth_lp(f_low, self.sample_rate);
        self.lp_low_2.set_butterworth_lp(f_low, self.sample_rate);
        self.hp_low_1.set_butterworth_hp(f_low, self.sample_rate);
        self.hp_low_2.set_butterworth_hp(f_low, self.sample_rate);

        self.ap_low_high.set_butterworth_ap(f_high, self.sample_rate);

        self.lp_high_1.set_butterworth_lp(f_high, self.sample_rate);
        self.lp_high_2.set_butterworth_lp(f_high, self.sample_rate);
        self.hp_high_1.set_butterworth_hp(f_high, self.sample_rate);
        self.hp_high_2.set_butterworth_hp(f_high, self.sample_rate);
    }

    pub fn reset(&mut self) {
        self.lp_low_1.reset_state();
        self.lp_low_2.reset_state();
        self.hp_low_1.reset_state();
        self.hp_low_2.reset_state();
        self.ap_low_high.reset_state();
        self.lp_high_1.reset_state();
        self.lp_high_2.reset_state();
        self.hp_high_1.reset_state();
        self.hp_high_2.reset_state();
    }

    #[inline]
    pub fn set_gains_db(&mut self, low_db: f32, mid_db: f32, high_db: f32) {
        self.low_db = low_db.min(6.0);
        self.mid_db = mid_db.min(6.0);
        self.high_db = high_db.min(6.0);
        self.refresh_targets(self.smooth_frames);
    }

    #[inline]
    pub fn set_low_db(&mut self, db: f32, ramp_frames: usize) {
        self.low_db = db.min(6.0);
        self.low_gain
            .set_target(isolator_db_to_linear(self.low_db, self.low_kill), ramp_frames);
    }

    #[inline]
    pub fn set_mid_db(&mut self, db: f32, ramp_frames: usize) {
        self.mid_db = db.min(6.0);
        self.mid_gain
            .set_target(isolator_db_to_linear(self.mid_db, self.mid_kill), ramp_frames);
    }

    #[inline]
    pub fn set_high_db(&mut self, db: f32, ramp_frames: usize) {
        self.high_db = db.min(6.0);
        self.high_gain
            .set_target(isolator_db_to_linear(self.high_db, self.high_kill), ramp_frames);
    }

    #[inline]
    pub fn set_kills(&mut self, low_kill: bool, mid_kill: bool, high_kill: bool) {
        self.low_kill = low_kill;
        self.mid_kill = mid_kill;
        self.high_kill = high_kill;
        self.refresh_targets(self.smooth_frames);
    }

    #[inline]
    pub fn gains_db(&self) -> (f32, f32, f32) {
        (self.low_db, self.mid_db, self.high_db)
    }

    #[inline]
    pub fn kills(&self) -> (bool, bool, bool) {
        (self.low_kill, self.mid_kill, self.high_kill)
    }

    #[inline]
    pub fn crossovers_hz(&self) -> (f32, f32) {
        (self.low_mid_hz as f32, self.mid_high_hz as f32)
    }

    fn refresh_targets(&mut self, frames: usize) {
        self.low_gain
            .set_target(isolator_db_to_linear(self.low_db, self.low_kill), frames);
        self.mid_gain
            .set_target(isolator_db_to_linear(self.mid_db, self.mid_kill), frames);
        self.high_gain
            .set_target(isolator_db_to_linear(self.high_db, self.high_kill), frames);
    }

    /// Splits a stereo sample into phase-aligned `(low, mid, high)` bands.
    #[inline]
    pub fn split_bands(&mut self, frame: [f32; 2]) -> ([f64; 2], [f64; 2], [f64; 2]) {
        let x = [frame[0] as f64, frame[1] as f64];

        let low_s1 = self.lp_low_1.process_stereo(x);
        let low_s2 = self.lp_low_2.process_stereo(low_s1);
        let low = self.ap_low_high.process_stereo(low_s2);

        let upper_s1 = self.hp_low_1.process_stereo(x);
        let upper = self.hp_low_2.process_stereo(upper_s1);

        let mid_s1 = self.lp_high_1.process_stereo(upper);
        let mid = self.lp_high_2.process_stereo(mid_s1);

        let high_s1 = self.hp_high_1.process_stereo(upper);
        let high = self.hp_high_2.process_stereo(high_s1);

        (low, mid, high)
    }

    #[inline]
    pub fn process_frame(&mut self, frame: [f32; 2]) -> [f32; 2] {
        let (low, mid, high) = self.split_bands(frame);
        let gl = self.low_gain.next_value() as f64;
        let gm = self.mid_gain.next_value() as f64;
        let gh = self.high_gain.next_value() as f64;
        [
            (low[0] * gl + mid[0] * gm + high[0] * gh) as f32,
            (low[1] * gl + mid[1] * gm + high[1] * gh) as f32,
        ]
    }

    pub fn process_block(&mut self, block: &mut [[f32; 2]]) {
        for frame in block.iter_mut() {
            *frame = self.process_frame(*frame);
        }
    }
}

/// Zero-Delay Feedback State-Variable bipolar DJ Color Filter (`norm in [-1.0, 1.0]`: LPF < 0, bypass ~ 0, HPF > 0).
#[derive(Clone, Copy, Debug)]
pub struct BipolarChannelFilter {
    sample_rate: f32,
    norm: LinearRamp,
    ic1eq: [f32; 2],
    ic2eq: [f32; 2],
    smooth_frames: usize,
}

impl BipolarChannelFilter {
    pub fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate: sample_rate.max(8000.0),
            norm: LinearRamp::new(0.0),
            ic1eq: [0.0; 2],
            ic2eq: [0.0; 2],
            smooth_frames: ms_to_frames(3.0, sample_rate),
        }
    }

    #[inline]
    pub fn set_norm(&mut self, value: f32) {
        self.norm
            .set_target(value.clamp(-1.0, 1.0), self.smooth_frames);
    }

    #[inline]
    pub fn set_norm_ramped(&mut self, value: f32, frames: usize) {
        self.norm.set_target(value.clamp(-1.0, 1.0), frames);
    }

    #[inline]
    pub fn current_norm(&self) -> f32 {
        self.norm.target()
    }

    pub fn reset(&mut self) {
        self.ic1eq = [0.0; 2];
        self.ic2eq = [0.0; 2];
    }

    #[inline]
    pub fn process_frame(&mut self, frame: [f32; 2]) -> [f32; 2] {
        let ctl = self.norm.next_value();
        if ctl.abs() < 0.005 {
            // Keep filter states warm without coloring center detent
            return frame;
        }
        let is_hpf = ctl > 0.0;
        let amt = ctl.abs();
        let cutoff_hz = if is_hpf {
            // 20 Hz -> 12,000 Hz exponential sweep
            20.0 * (600.0_f32).powf(amt)
        } else {
            // 20,000 Hz -> 80 Hz exponential sweep
            20000.0 * (0.004_f32).powf(amt)
        }
        .clamp(20.0, self.sample_rate * 0.45);

        let g = (std::f32::consts::PI * cutoff_hz / self.sample_rate).tan();
        let k = (1.0 / (FRAC_1_SQRT_2 as f32 + 0.35 * amt)).clamp(0.4, 1.5); // subtle DJ resonance bump
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;

        let mut out = [0.0; 2];
        for ch in 0..2 {
            let v0 = frame[ch];
            let v3 = v0 - self.ic2eq[ch];
            let v1 = a1 * self.ic1eq[ch] + a2 * v3;
            let v2 = self.ic2eq[ch] + a2 * self.ic1eq[ch] + a3 * v3;
            self.ic1eq[ch] = 2.0 * v1 - self.ic1eq[ch];
            self.ic2eq[ch] = 2.0 * v2 - self.ic2eq[ch];
            out[ch] = if is_hpf {
                v0 - k * v1 - v2
            } else {
                v2
            };
        }
        out
    }
}
