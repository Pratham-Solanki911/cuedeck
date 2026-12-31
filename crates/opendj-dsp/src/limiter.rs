// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::PI;

/// Maximum pre-allocated limiter lookahead frames (512 frames = 10.67 ms at 48 kHz).
pub const MAX_LIMITER_LOOKAHEAD: usize = 512;

/// 4x polyphase windowed-sinc FIR interpolator (8 taps per phase) for True-Peak (dBTP) detection.
#[derive(Clone, Copy, Debug)]
pub struct FourXTruePeakDetector {
    /// Phase 0 is direct sample `hist[3]`; Phases 1..=3 are fractional `0.25, 0.50, 0.75` FIR taps.
    phases: [[f64; 8]; 3],
    hist_l: [f64; 8],
    hist_r: [f64; 8],
}

impl Default for FourXTruePeakDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl FourXTruePeakDetector {
    pub fn new() -> Self {
        let mut phases = [[0.0; 8]; 3];
        for (p_idx, frac) in [0.25_f64, 0.50_f64, 0.75_f64].into_iter().enumerate() {
            let mut sum = 0.0;
            for k in 0..8 {
                // Center around tap index 3..4
                let x = (k as f64 - 3.0) - frac;
                let sinc = if x.abs() < 1e-12 {
                    1.0
                } else {
                    (PI * x).sin() / (PI * x)
                };
                // Hann-Blackman smooth window over [-4, +4]
                let w_pos = (x + 4.0) / 8.0;
                let window = if (0.0..=1.0).contains(&w_pos) {
                    0.42 - 0.5 * (2.0 * PI * w_pos).cos() + 0.08 * (4.0 * PI * w_pos).cos()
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
            hist_l: [0.0; 8],
            hist_r: [0.0; 8],
        }
    }

    pub fn reset(&mut self) {
        self.hist_l = [0.0; 8];
        self.hist_r = [0.0; 8];
    }

    /// Pushes one stereo `f64` frame and returns the maximum 4x oversampled True-Peak linear magnitude.
    #[inline]
    pub fn measure_frame(&mut self, frame: [f64; 2]) -> f64 {
        self.hist_l.copy_within(1..8, 0);
        self.hist_r.copy_within(1..8, 0);
        self.hist_l[7] = frame[0];
        self.hist_r[7] = frame[1];

        let mut peak = self.hist_l[3].abs().max(self.hist_r[3].abs());
        for phase in &self.phases {
            let mut acc_l = 0.0;
            let mut acc_r = 0.0;
            for k in 0..8 {
                let c = phase[k];
                acc_l += self.hist_l[k] * c;
                acc_r += self.hist_r[k] * c;
            }
            peak = peak.max(acc_l.abs()).max(acc_r.abs());
        }
        peak
    }
}

/// 64-bit (`f64`) Master Summing Bus paired with a 4x Oversampled True-Peak Lookahead Brickwall Limiter.
/// Pre-allocates its entire lookahead ring inline so `process_frame` performs zero heap operations.
#[derive(Clone, Copy, Debug)]
pub struct TruePeakLimiter {
    ceiling_dbtp: f64,
    ceiling_linear: f64,
    lookahead_frames: usize,

    delay_ring: [[f64; 2]; MAX_LIMITER_LOOKAHEAD],
    write_idx: usize,

    detector: FourXTruePeakDetector,
    post_detector: FourXTruePeakDetector,

    current_gain: f64,
    target_gain: f64,
    attack_step: f64,
    hold_counter: usize,
    release_coeff: f64,

    last_input_tp_linear: f64,
    last_output_tp_linear: f64,
    max_gain_reduction_db: f64,
}

impl TruePeakLimiter {
    pub fn new(sample_rate: f32, ceiling_dbtp: f32, lookahead_ms: f32) -> Self {
        let sr = (sample_rate as f64).max(8000.0);
        let la = ((lookahead_ms as f64 * 0.001 * sr).round() as usize).clamp(16, MAX_LIMITER_LOOKAHEAD - 1);
        let ceil_db = (ceiling_dbtp as f64).clamp(-12.0, 0.0);
        let ceil_lin = 10.0_f64.powf(ceil_db * 0.05);
        // 100 ms smooth program release
        let rel_coeff = (-1.0 / (0.100 * sr)).exp();

        Self {
            ceiling_dbtp: ceil_db,
            ceiling_linear: ceil_lin,
            lookahead_frames: la,
            delay_ring: [[0.0; 2]; MAX_LIMITER_LOOKAHEAD],
            write_idx: 0,
            detector: FourXTruePeakDetector::new(),
            post_detector: FourXTruePeakDetector::new(),
            current_gain: 1.0,
            target_gain: 1.0,
            attack_step: 0.0,
            hold_counter: 0,
            release_coeff: rel_coeff,
            last_input_tp_linear: 0.0,
            last_output_tp_linear: 0.0,
            max_gain_reduction_db: 0.0,
        }
    }

    pub fn set_ceiling_dbtp(&mut self, ceiling_dbtp: f32) {
        self.ceiling_dbtp = (ceiling_dbtp as f64).clamp(-12.0, 0.0);
        self.ceiling_linear = 10.0_f64.powf(self.ceiling_dbtp * 0.05);
    }

    pub fn ceiling_dbtp(&self) -> f32 {
        self.ceiling_dbtp as f32
    }

    pub fn reset_metrics(&mut self) {
        self.last_input_tp_linear = 0.0;
        self.last_output_tp_linear = 0.0;
        self.max_gain_reduction_db = 0.0;
    }

    pub fn last_output_dbtp(&self) -> f32 {
        linear_to_db_f64(self.last_output_tp_linear) as f32
    }

    pub fn gain_reduction_db(&self) -> f32 {
        self.max_gain_reduction_db as f32
    }

    #[inline]
    pub fn process_frame(&mut self, input_f64: [f64; 2]) -> [f64; 2] {
        // 1. Measure 4x oversampled True-Peak of incoming frame (+ direct instantaneous amplitude)
        let tp = self
            .detector
            .measure_frame(input_f64)
            .max(input_f64[0].abs())
            .max(input_f64[1].abs());
        self.last_input_tp_linear = self.last_input_tp_linear.max(tp);

        let needed_gain = if tp > self.ceiling_linear {
            self.ceiling_linear / tp
        } else {
            1.0
        };

        // 2. If a lower gain ceiling is required ahead, ramp down within lookahead_frames
        if needed_gain < self.target_gain {
            self.target_gain = needed_gain;
            let span = self.lookahead_frames.max(1) as f64;
            self.attack_step = (self.current_gain - self.target_gain) / span;
            self.hold_counter = self.lookahead_frames;
        } else if needed_gain < self.current_gain {
            self.hold_counter = self.hold_counter.max(self.lookahead_frames / 2);
        }

        if self.current_gain > self.target_gain {
            self.current_gain = (self.current_gain - self.attack_step).max(self.target_gain);
        } else if self.hold_counter > 0 {
            self.hold_counter -= 1;
        } else {
            // Smooth exponential release back toward 1.0
            self.current_gain = 1.0 - (1.0 - self.current_gain) * self.release_coeff;
            self.target_gain = self.current_gain;
        }

        // Read delayed frame from lookahead ring
        let read_idx = (self.write_idx + MAX_LIMITER_LOOKAHEAD - self.lookahead_frames) % MAX_LIMITER_LOOKAHEAD;
        let delayed = self.delay_ring[read_idx];
        self.delay_ring[self.write_idx] = input_f64;
        self.write_idx = (self.write_idx + 1) % MAX_LIMITER_LOOKAHEAD;

        // Hard safety guard in case delayed frame itself exceeds ceiling/current_gain
        let delayed_peak = delayed[0].abs().max(delayed[1].abs());
        let final_gain = if delayed_peak * self.current_gain > self.ceiling_linear {
            let g = self.ceiling_linear / delayed_peak;
            self.current_gain = g;
            self.target_gain = g;
            g
        } else {
            self.current_gain
        };

        let gr_db = if final_gain < 1.0 {
            20.0 * final_gain.max(1e-9).log10()
        } else {
            0.0
        };
        if gr_db < self.max_gain_reduction_db {
            self.max_gain_reduction_db = gr_db;
        }

        let out = [delayed[0] * final_gain, delayed[1] * final_gain];
        let out_tp = self
            .post_detector
            .measure_frame(out)
            .max(out[0].abs())
            .max(out[1].abs());
        self.last_output_tp_linear = self.last_output_tp_linear.max(out_tp);
        out
    }
}

/// 64-bit (`f64`) Master Summing Bus accumulating multi-deck stereo signals with full double headroom.
#[derive(Clone, Copy, Debug)]
pub struct MasterSummingBus {
    pub sample_rate: f32,
    pub master_level: f64,
    pub limiter: TruePeakLimiter,
}

impl MasterSummingBus {
    pub fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate,
            master_level: 1.0,
            limiter: TruePeakLimiter::new(sample_rate, -1.0, 3.0),
        }
    }

    #[inline]
    pub fn sum_and_limit(&mut self, deck_frames: &[[f32; 2]]) -> [f64; 2] {
        let mut acc_l = 0.0_f64;
        let mut acc_r = 0.0_f64;
        for f in deck_frames {
            acc_l += f[0] as f64;
            acc_r += f[1] as f64;
        }
        let scaled = [acc_l * self.master_level, acc_r * self.master_level];
        self.limiter.process_frame(scaled)
    }
}

#[inline]
pub fn linear_to_db_f64(lin: f64) -> f64 {
    if lin <= 1e-12 {
        -120.0
    } else {
        20.0 * lin.log10()
    }
}
