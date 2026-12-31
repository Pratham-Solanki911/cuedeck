// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::eq_lr4::BiquadStereoF64;

/// Maximum pre-allocated delay capacity (`2.0 s @ 96 kHz`), zero RT allocations after construction.
pub const MAX_DUB_DELAY_FRAMES: usize = 192_000;
const DUB_FEEDBACK: f32 = 0.58;

/// Pre-allocated Beat-Synced `3/16` (Dotted-Eighth) Stereo Ping-Pong Dub Echo FX.
/// Feedback path applies `260 Hz` HPF + `4.2 kHz` LPF + soft `tanh` saturation.
pub struct DubEchoDelay {
    sample_rate: f32,
    buf_l: Box<[f32]>,
    buf_r: Box<[f32]>,
    write_idx: usize,
    smoothed_delay_samples: f32,
    delay_smooth_alpha: f32,
    fb_hpf: BiquadStereoF64,
    fb_lpf: BiquadStereoF64,
    tail_countdown: usize,
}

impl DubEchoDelay {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut fb_hpf = BiquadStereoF64::identity();
        fb_hpf.set_butterworth_hp(260.0, sr as f64);
        let mut fb_lpf = BiquadStereoF64::identity();
        fb_lpf.set_butterworth_lp(4200.0, sr as f64);

        let initial_delay = ((0.75 * 60.0 / 126.0) * sr).clamp(64.0, (MAX_DUB_DELAY_FRAMES - 2) as f32);

        Self {
            sample_rate: sr,
            buf_l: vec![0.0_f32; MAX_DUB_DELAY_FRAMES].into_boxed_slice(),
            buf_r: vec![0.0_f32; MAX_DUB_DELAY_FRAMES].into_boxed_slice(),
            write_idx: 0,
            smoothed_delay_samples: initial_delay,
            delay_smooth_alpha: 1.0 - (-1.0 / (0.025 * sr)).exp(),
            fb_hpf,
            fb_lpf,
            tail_countdown: 0,
        }
    }

    pub fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.fb_hpf.reset_state();
        self.fb_lpf.reset_state();
        self.tail_countdown = 0;
    }

    #[inline]
    fn read_frac(buf: &[f32], write_idx: usize, delay_samples: f32) -> f32 {
        let len = MAX_DUB_DELAY_FRAMES;
        let d_floor = delay_samples.floor() as usize;
        let frac = delay_samples - (d_floor as f32);
        let idx0 = (write_idx + len - (d_floor % len)) % len;
        let idx1 = (idx0 + len - 1) % len;
        let s0 = buf[idx0];
        let s1 = buf[idx1];
        s0 + (s1 - s0) * frac
    }

    /// Processes a stereo frame with `send` in `[0.0, 1.0]` synced to `3/16` dotted-eighth at `effective_bpm`.
    /// Zero heap allocations.
    #[inline]
    pub fn process_frame(&mut self, input: [f32; 2], send: f32, effective_bpm: f32) -> [f32; 2] {
        let send_clamped = send.clamp(0.0, 1.0);
        if send_clamped <= 1e-5 && self.tail_countdown == 0 {
            return input;
        }

        let bpm = effective_bpm.clamp(40.0, 240.0);
        let target_delay =
            ((0.75 * 60.0 / bpm) * self.sample_rate).clamp(64.0, (MAX_DUB_DELAY_FRAMES - 2) as f32);
        self.smoothed_delay_samples +=
            self.delay_smooth_alpha * (target_delay - self.smoothed_delay_samples);

        let d_l = Self::read_frac(&self.buf_l, self.write_idx, self.smoothed_delay_samples);
        let d_r = Self::read_frac(&self.buf_r, self.write_idx, self.smoothed_delay_samples);

        // Feedback conditioning: 260 Hz HPF -> 4.2 kHz LPF -> soft tanh clip
        let hp = self.fb_hpf.process_stereo([d_l as f64, d_r as f64]);
        let lp = self.fb_lpf.process_stereo(hp);
        let fb_l = (lp[0] as f32).tanh() * DUB_FEEDBACK;
        let fb_r = (lp[1] as f32).tanh() * DUB_FEEDBACK;

        // Ping-pong cross-feedback: mono send enters Left, bounces Left -> Right -> Left
        let mono_send = 0.5 * (input[0] + input[1]) * send_clamped;
        self.buf_l[self.write_idx] = mono_send + fb_r;
        self.buf_r[self.write_idx] = fb_l;
        self.write_idx = (self.write_idx + 1) % MAX_DUB_DELAY_FRAMES;

        let energy = mono_send.abs() + d_l.abs() + d_r.abs();
        if energy > 1e-6 || send_clamped > 1e-5 {
            self.tail_countdown = (self.sample_rate as usize * 2).min(MAX_DUB_DELAY_FRAMES);
        } else if self.tail_countdown > 0 {
            self.tail_countdown -= 1;
        }

        [input[0] + d_l, input[1] + d_r]
    }
}
