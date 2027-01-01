// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-Allocation Master Bus Processing Chain:
//! 1. `MasterGlueCompressor` (2:1 soft-knee 6 dB, 30 ms attack, 100-280 ms program auto-release)
//! 2. Fletcher-Munson Low-Level Presence Compensation (`+1.5 dB @ 3 kHz` below `-20 LUFS`)
//! 3. `TruePeakLimiter4x` (4-phase 12-tap Kaiser-sinc polyphase FIR, 1.5 ms lookahead, `-1.0 dBTP`)
//! 4. `Bs1770LoudnessMeter` (ITU-R BS.1770-4 K-weighted 400 ms Momentary / 3.0 s Short-Term / PSR)

use std::f64::consts::{FRAC_1_SQRT_2, PI};

pub const MAX_LIMITER_LOOKAHEAD_FRAMES: usize = 512;
pub const MAX_BS1770_SUBBLOCKS: usize = 30; // 30 x 100 ms = 3.0 s Short-Term window
/// `POLYPHASE_TAPS = 12` per phase (`(12 - 1) / 2 = 5.5` samples nominal FIR group delay).
const POLYPHASE_TAPS: usize = 12;

#[inline]
fn linear_to_db_f64(lin: f64) -> f64 {
    if lin <= 1e-12 {
        -120.0
    } else {
        20.0 * lin.log10()
    }
}

#[inline]
fn db_to_linear_f64(db: f64) -> f64 {
    10.0_f64.powf(db * 0.05)
}

#[inline]
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let half_x = 0.5 * x;
    for k in 1..20 {
        let ratio = half_x / (k as f64);
        term *= ratio * ratio;
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

#[derive(Clone, Copy, Debug)]
struct StereoBiquadF64 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: [f64; 2],
    z2: [f64; 2],
}

impl StereoBiquadF64 {
    const fn identity() -> Self {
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

    fn set_peaking_eq(&mut self, freq_hz: f64, q: f64, gain_db: f64, sample_rate: f64) {
        if gain_db.abs() < 1e-4 {
            self.b0 = 1.0;
            self.b1 = 0.0;
            self.b2 = 0.0;
            self.a1 = 0.0;
            self.a2 = 0.0;
            return;
        }
        let f = freq_hz.clamp(20.0, sample_rate * 0.48);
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

    #[inline]
    fn process(&mut self, x: [f64; 2]) -> [f64; 2] {
        let mut y = [0.0; 2];
        for ch in 0..2 {
            let out = self.b0 * x[ch] + self.z1[ch];
            let mut nz1 = self.b1 * x[ch] - self.a1 * out + self.z2[ch];
            let mut nz2 = self.b2 * x[ch] - self.a2 * out;
            if nz1.abs() < 1e-22 {
                nz1 = 0.0;
            }
            if nz2.abs() < 1e-22 {
                nz2 = 0.0;
            }
            self.z1[ch] = nz1;
            self.z2[ch] = nz2;
            y[ch] = out;
        }
        y
    }
}

/// Zero-allocation `2:1` Soft-Knee Master Bus Glue Compressor.
/// - `threshold_db` clamped to `[-36.0, 0.0]` (default `-14.0 dB`)
/// - `ratio = 2.0`, `knee_db = 6.0`, `attack_ms = 30.0`
/// - Program-dependent auto-release blending `100 ms` fast crest recovery with `280 ms` sustained glue
#[derive(Clone, Copy, Debug)]
pub struct MasterGlueCompressor {
    threshold_db: f64,
    ratio: f64,
    knee_db: f64,
    alpha_att: f64,
    alpha_rel_fast: f64,
    alpha_rel_slow: f64,
    alpha_rms: f64,
    alpha_peak_fast: f64,
    env_gain_db: f64,
    rms_sq_env: f64,
    peak_env: f64,
    last_gr_db: f32,
}

impl MasterGlueCompressor {
    pub fn new(sample_rate: f32) -> Self {
        let sr = (sample_rate as f64).clamp(8000.0, 192_000.0);
        Self {
            threshold_db: -14.0,
            ratio: 2.0,
            knee_db: 6.0,
            alpha_att: 1.0 - (-1.0 / (0.030 * sr)).exp(),
            alpha_rel_fast: 1.0 - (-1.0 / (0.100 * sr)).exp(),
            alpha_rel_slow: 1.0 - (-1.0 / (0.280 * sr)).exp(),
            alpha_rms: 1.0 - (-1.0 / (0.120 * sr)).exp(),
            alpha_peak_fast: 1.0 - (-1.0 / (0.015 * sr)).exp(),
            env_gain_db: 0.0,
            rms_sq_env: 0.0,
            peak_env: 0.0,
            last_gr_db: 0.0,
        }
    }

    pub fn set_threshold_db(&mut self, threshold_db: f32) {
        if threshold_db.is_finite() {
            self.threshold_db = (threshold_db as f64).clamp(-36.0, 0.0);
        }
    }

    pub fn threshold_db(&self) -> f32 {
        self.threshold_db as f32
    }

    pub fn gain_reduction_db(&self) -> f32 {
        self.last_gr_db
    }

    #[inline]
    pub fn process_frame(&mut self, input: [f64; 2]) -> [f64; 2] {
        let linked_peak = input[0].abs().max(input[1].abs());
        let linked_sq = 0.5 * (input[0] * input[0] + input[1] * input[1]);

        self.rms_sq_env += self.alpha_rms * (linked_sq - self.rms_sq_env);
        let peak_a = if linked_peak > self.peak_env {
            self.alpha_att
        } else {
            self.alpha_peak_fast
        };
        self.peak_env += peak_a * (linked_peak - self.peak_env);

        let rms_lin = self.rms_sq_env.sqrt();
        // Stereo-linked crest-blended detector
        let det_lin = 0.65 * rms_lin + 0.35 * linked_peak;
        let det_db = linear_to_db_f64(det_lin);

        // Soft-knee gain computer (ratio = 2.0, knee = 6.0 dB)
        let over = det_db - self.threshold_db;
        let half_knee = 0.5 * self.knee_db;
        let slope = (1.0 / self.ratio) - 1.0; // -0.5 for 2:1
        let target_gr_db = if over < -half_knee {
            0.0
        } else if over <= half_knee {
            let x = over + half_knee;
            slope * (x * x) / (2.0 * self.knee_db)
        } else {
            slope * over
        };

        // Program-dependent release: transient-heavy (high crest factor) -> 100 ms; sustained -> 280 ms
        let crest = (self.peak_env / rms_lin.max(1e-9)).clamp(1.0, 6.0);
        let transient_mix = ((crest - 1.4) / 3.0).clamp(0.0, 1.0);
        let alpha_rel =
            self.alpha_rel_slow + transient_mix * (self.alpha_rel_fast - self.alpha_rel_slow);

        let alpha = if target_gr_db < self.env_gain_db {
            self.alpha_att
        } else {
            alpha_rel
        };
        self.env_gain_db += alpha * (target_gr_db - self.env_gain_db);
        self.last_gr_db = self.env_gain_db as f32;

        let g = db_to_linear_f64(self.env_gain_db);
        [input[0] * g, input[1] * g]
    }
}

/// 4-Phase Polyphase Kaiser-Windowed Sinc Interpolator (`12` taps/phase, `beta = 6.0`)
/// matching ITU-R BS.1770-4 4x oversampled true-peak estimation.
#[derive(Clone, Copy, Debug)]
pub struct PolyphaseTruePeak4x {
    phases: [[f64; POLYPHASE_TAPS]; 3],
    hist_l: [f64; POLYPHASE_TAPS],
    hist_r: [f64; POLYPHASE_TAPS],
}

impl Default for PolyphaseTruePeak4x {
    fn default() -> Self {
        Self::new()
    }
}

impl PolyphaseTruePeak4x {
    pub fn new() -> Self {
        let mut phases = [[0.0_f64; POLYPHASE_TAPS]; 3];
        let center = (POLYPHASE_TAPS / 2 - 1) as f64; // 5.0
        let half_span = (POLYPHASE_TAPS as f64) * 0.5; // 6.0
        let beta = 6.0_f64;
        let i0_beta = bessel_i0(beta);

        for (p_idx, frac) in [0.25_f64, 0.50_f64, 0.75_f64].into_iter().enumerate() {
            let mut sum = 0.0_f64;
            for k in 0..POLYPHASE_TAPS {
                let x = (k as f64 - center) - frac;
                let sinc = if x.abs() < 1e-12 {
                    1.0
                } else {
                    (PI * x).sin() / (PI * x)
                };
                let norm = x / half_span;
                let window = if norm.abs() <= 1.0 {
                    bessel_i0(beta * (1.0 - norm * norm).max(0.0).sqrt()) / i0_beta
                } else {
                    0.0
                };
                let coeff = sinc * window;
                phases[p_idx][k] = coeff;
                sum += coeff;
            }
            if sum.abs() > 1e-12 {
                for coeff in &mut phases[p_idx] {
                    *coeff /= sum;
                }
            }
        }

        Self {
            phases,
            hist_l: [0.0; POLYPHASE_TAPS],
            hist_r: [0.0; POLYPHASE_TAPS],
        }
    }

    pub fn reset(&mut self) {
        self.hist_l = [0.0; POLYPHASE_TAPS];
        self.hist_r = [0.0; POLYPHASE_TAPS];
    }

    /// Pushes one stereo frame and returns max 4x oversampled True-Peak linear amplitude.
    #[inline]
    pub fn measure_frame(&mut self, frame: [f64; 2]) -> f64 {
        self.hist_l.copy_within(1..POLYPHASE_TAPS, 0);
        self.hist_r.copy_within(1..POLYPHASE_TAPS, 0);
        self.hist_l[POLYPHASE_TAPS - 1] = frame[0];
        self.hist_r[POLYPHASE_TAPS - 1] = frame[1];

        let center_idx = POLYPHASE_TAPS / 2 - 1;
        let mut peak = self.hist_l[center_idx]
            .abs()
            .max(self.hist_r[center_idx].abs())
            .max(frame[0].abs())
            .max(frame[1].abs());

        for phase in &self.phases {
            let mut acc_l = 0.0_f64;
            let mut acc_r = 0.0_f64;
            for k in 0..POLYPHASE_TAPS {
                let c = phase[k];
                acc_l += self.hist_l[k] * c;
                acc_r += self.hist_r[k] * c;
            }
            peak = peak.max(acc_l.abs()).max(acc_r.abs());
        }
        peak
    }
}

/// Zero-allocation `4x` Oversampled True-Peak Lookahead Brickwall Limiter.
///
/// - **Lookahead & Pre-Ramp:** Buffers `1.5 ms` (`72` frames @ `48 kHz`) and back-propagates a
///   raised-cosine gain reduction pre-ramp across `attack_frames = lookahead_frames - 8` (`~1.33 ms`
///   at `48 kHz`) plus `POLYPHASE_TAPS` (`5.5` sample FIR group delay compensation) so gain settles
///   before the peak exits the delay ring.
/// - **Program Release:** Smooth 1-pole release with time constant `tau = 95 ms`.
#[derive(Clone, Copy, Debug)]
pub struct TruePeakLimiter4x {
    ceiling_dbtp: f64,
    ceiling_linear: f64,
    lookahead_frames: usize,
    attack_frames: usize,

    delay_ring: [[f64; 2]; MAX_LIMITER_LOOKAHEAD_FRAMES],
    gain_ring: [f64; MAX_LIMITER_LOOKAHEAD_FRAMES],
    write_idx: usize,

    detector: PolyphaseTruePeak4x,
    post_detector: PolyphaseTruePeak4x,

    current_gain: f64,
    release_coeff: f64,

    last_output_tp_linear: f64,
    max_gr_db: f64,
}

impl TruePeakLimiter4x {
    pub fn new(sample_rate: f32, ceiling_dbtp: f32) -> Self {
        let sr = (sample_rate as f64).clamp(8000.0, 192_000.0);
        // 1.5 ms lookahead (72 frames @ 48 kHz)
        let la = ((0.0015 * sr).round() as usize).clamp(16, MAX_LIMITER_LOOKAHEAD_FRAMES - 1);
        // Attack completes strictly inside lookahead minus 12-tap FIR center delay (6 frames)
        let atk = la.saturating_sub(8).max(8);
        let ceil_db = (ceiling_dbtp as f64).clamp(-12.0, -0.1);
        let ceil_lin = db_to_linear_f64(ceil_db);
        let rel_coeff = (-1.0 / (0.095 * sr)).exp();

        Self {
            ceiling_dbtp: ceil_db,
            ceiling_linear: ceil_lin,
            lookahead_frames: la,
            attack_frames: atk,
            delay_ring: [[0.0; 2]; MAX_LIMITER_LOOKAHEAD_FRAMES],
            gain_ring: [1.0; MAX_LIMITER_LOOKAHEAD_FRAMES],
            write_idx: 0,
            detector: PolyphaseTruePeak4x::new(),
            post_detector: PolyphaseTruePeak4x::new(),
            current_gain: 1.0,
            release_coeff: rel_coeff,
            last_output_tp_linear: 0.0,
            max_gr_db: 0.0,
        }
    }

    pub fn set_ceiling_dbtp(&mut self, ceiling_dbtp: f32) {
        if ceiling_dbtp.is_finite() {
            self.ceiling_dbtp = (ceiling_dbtp as f64).clamp(-12.0, -0.1);
            self.ceiling_linear = db_to_linear_f64(self.ceiling_dbtp);
        }
    }

    pub fn ceiling_dbtp(&self) -> f32 {
        self.ceiling_dbtp as f32
    }

    pub fn reset_block_metrics(&mut self) {
        self.last_output_tp_linear = 0.0;
        self.max_gr_db = 0.0;
    }

    pub fn last_output_dbtp(&self) -> f32 {
        linear_to_db_f64(self.last_output_tp_linear) as f32
    }

    pub fn gain_reduction_db(&self) -> f32 {
        self.max_gr_db as f32
    }

    #[inline]
    pub fn process_frame(&mut self, input: [f64; 2]) -> [f64; 2] {
        // Measure 4x oversampled true peak of incoming audio
        let tp_in = self.detector.measure_frame(input);
        let needed_gain = if tp_in > self.ceiling_linear {
            (self.ceiling_linear * 0.996) / tp_in
        } else {
            1.0
        };

        // Write incoming sample into delay ring and stamp future gain constraint
        self.delay_ring[self.write_idx] = input;
        self.gain_ring[self.write_idx] = needed_gain;

        // Back-propagate minimum gain ramp across lookahead window so gain settles before the peak exits
        if needed_gain < 1.0 {
            let span = self.attack_frames;
            for step in 1..=span {
                let back_idx =
                    (self.write_idx + MAX_LIMITER_LOOKAHEAD_FRAMES - step) % MAX_LIMITER_LOOKAHEAD_FRAMES;
                let alpha = (step as f64) / (span as f64);
                // Smooth raised-cosine pre-ramp from 1.0 down to needed_gain
                let ramp = needed_gain + (1.0 - needed_gain) * 0.5 * (1.0 - (PI * alpha).cos());
                if ramp < self.gain_ring[back_idx] {
                    self.gain_ring[back_idx] = ramp;
                }
            }
            // Also hold across the 6-sample FIR group delay behind write_idx
            for step in 0..POLYPHASE_TAPS.min(self.lookahead_frames) {
                let back_idx =
                    (self.write_idx + MAX_LIMITER_LOOKAHEAD_FRAMES - step) % MAX_LIMITER_LOOKAHEAD_FRAMES;
                if needed_gain < self.gain_ring[back_idx] {
                    self.gain_ring[back_idx] = needed_gain;
                }
            }
        }

        let read_idx =
            (self.write_idx + MAX_LIMITER_LOOKAHEAD_FRAMES - self.lookahead_frames) % MAX_LIMITER_LOOKAHEAD_FRAMES;
        let delayed = self.delay_ring[read_idx];
        let scheduled_gain = self.gain_ring[read_idx];

        if scheduled_gain < self.current_gain {
            self.current_gain = scheduled_gain;
        } else {
            self.current_gain =
                scheduled_gain - (scheduled_gain - self.current_gain) * self.release_coeff;
            self.current_gain = self.current_gain.min(scheduled_gain);
        }

        // Direct safety ceiling on delayed frame
        let delayed_mag = delayed[0].abs().max(delayed[1].abs());
        if delayed_mag * self.current_gain > self.ceiling_linear {
            self.current_gain = (self.ceiling_linear * 0.996) / delayed_mag;
        }

        let out = [delayed[0] * self.current_gain, delayed[1] * self.current_gain];
        let out_tp = self.post_detector.measure_frame(out);
        self.last_output_tp_linear = self.last_output_tp_linear.max(out_tp);

        let gr_db = if self.current_gain < 1.0 {
            linear_to_db_f64(self.current_gain)
        } else {
            0.0
        };
        if gr_db < self.max_gr_db {
            self.max_gr_db = gr_db;
        }

        self.write_idx = (self.write_idx + 1) % MAX_LIMITER_LOOKAHEAD_FRAMES;
        out
    }
}

/// ITU-R BS.1770-4 K-Weighting + Circular `100 ms` Sub-Block Ring Loudness & PSR Meter.
///
/// Tracks `400 ms` Momentary LUFS (`4` blocks), `3.0 s` Short-Term LUFS (`30` blocks),
/// and PSR (`true_peak_dbtp - short_term_lufs`) with zero heap allocations.
#[derive(Clone, Copy, Debug)]
pub struct Bs1770LoudnessMeter {
    stage1: StereoBiquadF64,
    stage2: StereoBiquadF64,
    subblock_frames: usize,
    cur_accum_energy: f64,
    cur_accum_frames: usize,
    ring: [f64; MAX_BS1770_SUBBLOCKS],
    ring_idx: usize,
    filled_blocks: usize,
    momentary_lufs: f32,
    short_term_lufs: f32,
}

impl Bs1770LoudnessMeter {
    pub fn new(sample_rate: f32) -> Self {
        let sr = (sample_rate as f64).clamp(8000.0, 192_000.0);

        // Analytical ITU-R BS.1770-4 Stage 1 High-Shelf (+3.9998 dB @ 1681.97 Hz)
        let db = 3.999_843_853_973_347_f64;
        let f1 = 1681.974_450_955_533_f64;
        let q1 = 0.707_175_236_955_419_6_f64;
        let k1 = (PI * f1 / sr).tan();
        let vh = 10.0_f64.powf(db / 20.0);
        let vb = vh.powf(0.499_666_774_154_541_6);
        let a0_1 = 1.0 + k1 / q1 + k1 * k1;
        let stage1 = StereoBiquadF64 {
            b0: (vh + vb * k1 / q1 + k1 * k1) / a0_1,
            b1: 2.0 * (k1 * k1 - vh) / a0_1,
            b2: (vh - vb * k1 / q1 + k1 * k1) / a0_1,
            a1: 2.0 * (k1 * k1 - 1.0) / a0_1,
            a2: (1.0 - k1 / q1 + k1 * k1) / a0_1,
            z1: [0.0; 2],
            z2: [0.0; 2],
        };

        // Analytical ITU-R BS.1770-4 Stage 2 RLB High-Pass (~38.14 Hz)
        let f2 = 38.135_470_876_024_44_f64;
        let q2 = 0.500_327_037_323_877_3_f64;
        let k2 = (PI * f2 / sr).tan();
        let a0_2 = 1.0 + k2 / q2 + k2 * k2;
        let stage2 = StereoBiquadF64 {
            b0: 1.0 / a0_2,
            b1: -2.0 / a0_2,
            b2: 1.0 / a0_2,
            a1: 2.0 * (k2 * k2 - 1.0) / a0_2,
            a2: (1.0 - k2 / q2 + k2 * k2) / a0_2,
            z1: [0.0; 2],
            z2: [0.0; 2],
        };

        Self {
            stage1,
            stage2,
            subblock_frames: ((0.100 * sr).round() as usize).max(1),
            cur_accum_energy: 0.0,
            cur_accum_frames: 0,
            ring: [0.0; MAX_BS1770_SUBBLOCKS],
            ring_idx: 0,
            filled_blocks: 0,
            momentary_lufs: -70.0,
            short_term_lufs: -70.0,
        }
    }

    #[inline]
    fn energy_to_lufs(mean_e: f64) -> f32 {
        if mean_e <= 1e-12 {
            -70.0
        } else {
            ((-0.691 + 10.0 * mean_e.log10()) as f32).max(-70.0)
        }
    }

    #[inline]
    pub fn process_frame(&mut self, frame: [f64; 2]) {
        let s1 = self.stage1.process(frame);
        let s2 = self.stage2.process(s1);
        self.cur_accum_energy += s2[0] * s2[0] + s2[1] * s2[1];
        self.cur_accum_frames += 1;

        if self.cur_accum_frames >= self.subblock_frames {
            let block_mean = self.cur_accum_energy / (self.cur_accum_frames as f64);
            self.ring[self.ring_idx] = block_mean;
            self.ring_idx = (self.ring_idx + 1) % MAX_BS1770_SUBBLOCKS;
            self.filled_blocks = (self.filled_blocks + 1).min(MAX_BS1770_SUBBLOCKS);
            self.cur_accum_energy = 0.0;
            self.cur_accum_frames = 0;

            let m_count = self.filled_blocks.min(4);
            let mut m_sum = 0.0_f64;
            for offset in 1..=m_count {
                let idx = (self.ring_idx + MAX_BS1770_SUBBLOCKS - offset) % MAX_BS1770_SUBBLOCKS;
                m_sum += self.ring[idx];
            }
            self.momentary_lufs = Self::energy_to_lufs(m_sum / (m_count as f64));

            let mut s_sum = 0.0_f64;
            for offset in 1..=self.filled_blocks {
                let idx = (self.ring_idx + MAX_BS1770_SUBBLOCKS - offset) % MAX_BS1770_SUBBLOCKS;
                s_sum += self.ring[idx];
            }
            self.short_term_lufs = Self::energy_to_lufs(s_sum / (self.filled_blocks as f64));
        }
    }

    pub fn momentary_lufs(&self) -> f32 {
        self.momentary_lufs
    }

    pub fn short_term_lufs(&self) -> f32 {
        self.short_term_lufs
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MasterBusTelemetry {
    pub glue_gr_db: f32,
    pub limiter_gr_db: f32,
    pub fletcher_munson_boost_db: f32,
    pub true_peak_dbtp: f32,
    pub momentary_lufs: f32,
    pub short_term_lufs: f32,
    pub psr_db: f32,
}

/// Complete Zero-Allocation Master Bus Signal Chain:
/// `MasterGlueCompressor -> Fletcher-Munson Low-LUFS Presence Shelf -> TruePeakLimiter4x -> Bs1770LoudnessMeter`.
pub struct MasterBusProcessor {
    sample_rate: f64,
    pub glue_comp: MasterGlueCompressor,
    pub limiter: TruePeakLimiter4x,
    pub meter: Bs1770LoudnessMeter,
    presence_bell: StereoBiquadF64,
    cur_presence_db: f64,
    applied_presence_db: f64,
    presence_slew_alpha: f64,
}

impl MasterBusProcessor {
    pub fn new(sample_rate: f32) -> Self {
        let sr = (sample_rate as f64).clamp(8000.0, 192_000.0);
        Self {
            sample_rate: sr,
            glue_comp: MasterGlueCompressor::new(sr as f32),
            limiter: TruePeakLimiter4x::new(sr as f32, -1.0),
            meter: Bs1770LoudnessMeter::new(sr as f32),
            presence_bell: StereoBiquadF64::identity(),
            cur_presence_db: 0.0,
            applied_presence_db: 0.0,
            presence_slew_alpha: 1.0 - (-1.0 / (0.120 * sr)).exp(),
        }
    }

    pub fn set_glue_threshold_db(&mut self, threshold_db: f32) {
        self.glue_comp.set_threshold_db(threshold_db);
    }

    pub fn set_ceiling_dbtp(&mut self, ceiling_dbtp: f32) {
        self.limiter.set_ceiling_dbtp(ceiling_dbtp);
    }

    /// Processes a stereo audio buffer in-place (`0` heap allocations) and returns updated telemetry.
    pub fn process_in_place(&mut self, buf: &mut [[f32; 2]]) -> MasterBusTelemetry {
        self.limiter.reset_block_metrics();
        let short_lufs = self.meter.short_term_lufs();
        let target_fm_db = if short_lufs > -68.0 && short_lufs < -20.0 {
            let depth = ((-20.0 - short_lufs) / 10.0).clamp(0.0, 1.0);
            1.5 * (depth as f64)
        } else {
            0.0
        };

        for (idx, frame) in buf.iter_mut().enumerate() {
            let x = [frame[0] as f64, frame[1] as f64];

            // 1. 2:1 Soft-Knee Master Glue Compressor
            let glued = self.glue_comp.process_frame(x);

            // 2. Fletcher-Munson Low-Level Presence Compensation (+1.5 dB @ 3 kHz below -20 LUFS)
            self.cur_presence_db += self.presence_slew_alpha * (target_fm_db - self.cur_presence_db);
            if (idx & 15) == 0 && (self.cur_presence_db - self.applied_presence_db).abs() > 0.02 {
                let g = if self.cur_presence_db < 0.02 {
                    0.0
                } else {
                    self.cur_presence_db
                };
                self.presence_bell
                    .set_peaking_eq(3000.0, FRAC_1_SQRT_2, g, self.sample_rate);
                self.applied_presence_db = g;
            }
            let presence_out = if self.applied_presence_db > 0.02 {
                self.presence_bell.process(glued)
            } else {
                glued
            };

            // 3. 4x Oversampled True-Peak Lookahead Brickwall Limiter
            let limited = self.limiter.process_frame(presence_out);

            // 4. ITU-R BS.1770-4 Loudness Meter
            self.meter.process_frame(limited);

            frame[0] = limited[0] as f32;
            frame[1] = limited[1] as f32;
        }

        let tp_dbtp = self.limiter.last_output_dbtp();
        let st_lufs = self.meter.short_term_lufs();
        let psr_db = if tp_dbtp > -100.0 && st_lufs > -69.0 {
            tp_dbtp - st_lufs
        } else {
            0.0
        };

        MasterBusTelemetry {
            glue_gr_db: self.glue_comp.gain_reduction_db(),
            limiter_gr_db: self.limiter.gain_reduction_db(),
            fletcher_munson_boost_db: self.applied_presence_db as f32,
            true_peak_dbtp: tp_dbtp,
            momentary_lufs: self.meter.momentary_lufs(),
            short_term_lufs: st_lufs,
            psr_db,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bs1770_1khz_0dbfs_stereo_sine_compliance() {
        let sr = 48_000.0_f32;
        let frames = 48_000usize; // 1.0 s (10 x 100 ms blocks)

        // ITU-R BS.1770-4 compliance check 1: single-channel 0 dBFS 1 kHz sine => -3.01 LUFS
        let mut meter_ch1 = Bs1770LoudnessMeter::new(sr);
        for i in 0..frames {
            let s = (2.0 * PI * 1000.0 * (i as f64) / (sr as f64)).sin();
            meter_ch1.process_frame([s, 0.0]);
        }
        assert!(
            (meter_ch1.momentary_lufs() - (-3.01)).abs() <= 0.15
                && (meter_ch1.short_term_lufs() - (-3.01)).abs() <= 0.15,
            "ITU-R BS.1770-4 1ch 0dBFS 1kHz sine: M={:.3}, S={:.3} (expected -3.01 +- 0.15)",
            meter_ch1.momentary_lufs(),
            meter_ch1.short_term_lufs()
        );

        // ITU-R BS.1770-4 compliance check 2: 0 dBFS dual-channel stereo 1 kHz sine => 0.00 LUFS (-0.01 +- 0.15)
        // and -3.01 dBFS dual-channel stereo 1 kHz sine => -3.01 LUFS
        let mut meter_stereo_0db = Bs1770LoudnessMeter::new(sr);
        let mut meter_stereo_m3db = Bs1770LoudnessMeter::new(sr);
        let amp_m3 = std::f64::consts::FRAC_1_SQRT_2;
        for i in 0..frames {
            let s = (2.0 * PI * 1000.0 * (i as f64) / (sr as f64)).sin();
            meter_stereo_0db.process_frame([s, s]);
            meter_stereo_m3db.process_frame([s * amp_m3, s * amp_m3]);
        }
        assert!(
            (meter_stereo_0db.momentary_lufs() - 0.0).abs() <= 0.15,
            "ITU-R BS.1770-4 2ch 0dBFS 1kHz sine = {:.3} (expected 0.00 +- 0.15)",
            meter_stereo_0db.momentary_lufs()
        );
        assert!(
            (meter_stereo_m3db.momentary_lufs() - (-3.01)).abs() <= 0.15,
            "ITU-R BS.1770-4 2ch -3.01dBFS 1kHz sine = {:.3} (expected -3.01 +- 0.15)",
            meter_stereo_m3db.momentary_lufs()
        );
    }

    #[test]
    fn test_true_peak_4x_catches_intersample_plus_3dbtp_fs_over_4() {
        let sr = 48_000.0_f32;
        let mut limiter = TruePeakLimiter4x::new(sr, -1.0);

        // Pathological fs/4 (12 kHz @ 48 kHz) 45-deg shifted signal: [+0.99, +0.99, -0.99, -0.99]
        // Sample peak is -0.087 dBFS, while true analog inter-sample peak is ~sqrt(2)*0.99 = +2.92 dBTP!
        let pattern = [0.99_f64, 0.99_f64, -0.99_f64, -0.99_f64];
        let mut out = Vec::with_capacity(4096);
        for i in 0..4096 {
            let s = pattern[i & 3];
            out.push(limiter.process_frame([s, s]));
        }

        // Measure post-settling 4x reconstructed true peak with independent detector
        let mut ref_tp = PolyphaseTruePeak4x::new();
        let mut max_tp_lin = 0.0_f64;
        for (idx, &frame) in out.iter().enumerate() {
            let tp = ref_tp.measure_frame(frame);
            if idx >= 128 {
                max_tp_lin = max_tp_lin.max(tp);
            }
        }
        let max_dbtp = linear_to_db_f64(max_tp_lin);
        assert!(
            max_dbtp <= -1.0 + 0.05,
            "4x True-Peak limiter output inter-sample peak {max_dbtp:.3} dBTP exceeded -1.0 + 0.05 dBTP"
        );
        assert!(
            limiter.gain_reduction_db() < -2.5,
            "Expected > 2.5 dB GR on +2.9 dBTP fs/4 burst, got {:.2} dB",
            limiter.gain_reduction_db()
        );
    }

    #[test]
    fn test_master_glue_compressor_and_full_bus_chain() {
        let sr = 48_000.0_f32;
        let mut bus = MasterBusProcessor::new(sr);
        bus.set_glue_threshold_db(-14.0);
        bus.set_ceiling_dbtp(-1.0);

        // 0.5s of -10 dBFS stereo composite signal (amp = 10^(-10/20) * sqrt(2) ~ 0.447)
        let amp = (10.0_f32.powf(-10.0 / 20.0)) * std::f32::consts::SQRT_2;
        let mut buf = vec![[0.0_f32; 2]; 24_000];
        for (i, frame) in buf.iter_mut().enumerate() {
            let t = (i as f32) / sr;
            let sig = amp * (0.7 * (2.0 * std::f32::consts::PI * 110.0 * t).sin()
                + 0.3 * (2.0 * std::f32::consts::PI * 1400.0 * t).cos());
            frame[0] = sig;
            frame[1] = sig * 0.95;
        }

        let mut last_tel = MasterBusTelemetry::default();
        for chunk in buf.chunks_mut(512) {
            last_tel = bus.process_in_place(chunk);
        }

        for frame in &buf {
            assert!(frame[0].is_finite() && frame[1].is_finite(), "NaN/Inf in master bus output");
        }
        assert!(
            last_tel.glue_gr_db <= -0.8 && last_tel.glue_gr_db >= -3.5,
            "Expected 0.8..3.5 dB glue GR on -10 dBFS bus, got {:.2} dB",
            last_tel.glue_gr_db
        );
        assert!(
            last_tel.fletcher_munson_boost_db.abs() < 0.05,
            "Fletcher-Munson presence shelf must stay off at -10 LUFS, got {:.3} dB",
            last_tel.fletcher_munson_boost_db
        );
        assert!(
            last_tel.true_peak_dbtp <= -0.95,
            "Expected <= -0.95 dBTP ceiling, got {:.2} dBTP",
            last_tel.true_peak_dbtp
        );

        // Verify Fletcher-Munson presence shelf engages smoothly when short-term LUFS < -20 LUFS
        let mut quiet_bus = MasterBusProcessor::new(sr);
        let quiet_amp = 10.0_f32.powf(-30.0 / 20.0);
        let mut quiet_buf = vec![[0.0_f32; 2]; 512];
        let mut quiet_tel = MasterBusTelemetry::default();
        for blk in 0..80 {
            for (i, f) in quiet_buf.iter_mut().enumerate() {
                let t = ((blk * 512 + i) as f32) / sr;
                let v = quiet_amp * (2.0 * std::f32::consts::PI * 1000.0 * t).sin();
                *f = [v, v];
            }
            quiet_tel = quiet_bus.process_in_place(&mut quiet_buf);
        }
        assert!(
            quiet_tel.short_term_lufs < -20.0 && quiet_tel.fletcher_munson_boost_db > 1.2,
            "Expected Fletcher-Munson +1.5 dB shelf below -20 LUFS, got st={:.2} LUFS, boost={:.2} dB",
            quiet_tel.short_term_lufs,
            quiet_tel.fletcher_munson_boost_db
        );
    }

    #[test]
    fn test_master_bus_telemetry_psr_and_glue_transfer_curve() {
        let sr = 48_000.0_f32;

        // 1. Explicit numeric PSR assertion on MasterBusTelemetry:
        // Single-channel 1 kHz sine at -16 dBFS (peak -16.0 dBTP, short-term ~-19.01 LUFS => PSR ~ 3.01 dB)
        let mut psr_bus = MasterBusProcessor::new(sr);
        psr_bus.set_glue_threshold_db(-6.0);
        let amp = 10.0_f32.powf(-16.0 / 20.0);
        let mut buf = vec![[0.0_f32; 2]; 512];
        let mut tel = MasterBusTelemetry::default();
        for blk in 0..100 {
            for (i, f) in buf.iter_mut().enumerate() {
                let t = ((blk * 512 + i) as f32) / sr;
                f[0] = amp * (2.0 * std::f32::consts::PI * 1000.0 * t).sin();
                f[1] = 0.0;
            }
            tel = psr_bus.process_in_place(&mut buf);
        }
        assert!(
            (tel.psr_db - 3.01).abs() <= 0.25,
            "Expected MasterBusTelemetry PSR = 3.01 +- 0.25 dB for 1 kHz sine, got {:.3} dB (TP={:.2}, S={:.2})",
            tel.psr_db,
            tel.true_peak_dbtp,
            tel.short_term_lufs
        );

        // 2. Isolated MasterGlueCompressor static 2:1 transfer curve, 6 dB soft knee, and ~30 ms attack
        let measure_static_gr = |level_db: f64| -> f32 {
            let mut comp = MasterGlueCompressor::new(sr);
            comp.set_threshold_db(-14.0);
            let mag = db_to_linear_f64(level_db);
            for _ in 0..48_000 {
                comp.process_frame([mag, mag]);
            }
            comp.gain_reduction_db()
        };

        // Well above knee (-4 dBFS on -14 dB threshold => 10 dB over, 2:1 => -5.0 dB GR)
        let gr_above = measure_static_gr(-4.0);
        assert!(
            (gr_above - (-5.0)).abs() <= 0.15,
            "Expected 2:1 glue GR = -5.0 +- 0.15 dB at +10 dB over threshold, got {gr_above:.3} dB"
        );

        // Right at threshold (-14 dBFS inside 6 dB soft knee => (0 + 3)^2 * (-0.5) / 12 = -0.375 dB GR)
        let gr_knee = measure_static_gr(-14.0);
        assert!(
            (gr_knee - (-0.375)).abs() <= 0.10,
            "Expected 6 dB soft-knee GR at threshold = -0.375 +- 0.10 dB, got {gr_knee:.3} dB"
        );

        // Below knee (-20 dBFS < -17 dB knee floor => 0.0 dB GR)
        let gr_below = measure_static_gr(-20.0);
        assert!(gr_below.abs() < 1e-4, "Expected 0 dB GR below soft knee, got {gr_below:.5} dB");

        // Attack time-constant verification: smooth 30 ms attack + 120 ms RMS detector ramp (not instant snap)
        let mut atk_comp = MasterGlueCompressor::new(sr);
        atk_comp.set_threshold_db(-14.0);
        let mag = db_to_linear_f64(-4.0);
        for _ in 0..1440 {
            atk_comp.process_frame([mag, mag]);
        }
        let gr_at_30ms = atk_comp.gain_reduction_db();
        assert!(
            gr_at_30ms <= -1.2 && gr_at_30ms >= -2.5,
            "Expected ~30 ms attack GR in [-2.5, -1.2] dB, got {gr_at_30ms:.3} dB"
        );
        for _ in 0..10_080 {
            atk_comp.process_frame([mag, mag]);
        }
        let gr_at_240ms = atk_comp.gain_reduction_db();
        assert!(
            gr_at_240ms <= -4.3 && gr_at_240ms >= -5.1,
            "Expected settled 240 ms GR in [-5.1, -4.3] dB, got {gr_at_240ms:.3} dB"
        );
    }
}
