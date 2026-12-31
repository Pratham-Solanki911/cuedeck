// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f32::consts::FRAC_PI_2;

/// Maximum pre-allocated de-click ramp frames (512 frames = 10.67 ms at 48 kHz).
pub const MAX_DECLICK_FRAMES: usize = 512;

#[inline]
pub fn ms_to_frames(ms: f32, sample_rate: f32) -> usize {
    let raw = (ms * 0.001 * sample_rate).round() as usize;
    raw.clamp(1, MAX_DECLICK_FRAMES)
}

/// Zero-allocation equal-power (`cos`/`sin`) de-click crossfader for instantaneous transport jumps
/// (2 ms Cue/HotCue/Stutter, 3 ms Loop wrap/Beatjump, 4 ms Pause/Slip/Censor splice).
#[derive(Clone, Copy)]
pub struct DeclickCrossfader {
    tail: [[f32; 2]; MAX_DECLICK_FRAMES],
    len: usize,
    pos: usize,
}

impl Default for DeclickCrossfader {
    fn default() -> Self {
        Self::new()
    }
}

impl DeclickCrossfader {
    pub const fn new() -> Self {
        Self {
            tail: [[0.0; 2]; MAX_DECLICK_FRAMES],
            len: 0,
            pos: 0,
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.pos < self.len
    }

    #[inline]
    pub fn reset(&mut self) {
        self.len = 0;
        self.pos = 0;
    }

    /// Arms a click-free crossfade using pre-sampled outgoing trajectory frames.
    #[inline]
    pub fn arm(&mut self, outgoing: &[[f32; 2]]) {
        let n = outgoing.len().min(MAX_DECLICK_FRAMES);
        if n == 0 {
            self.reset();
            return;
        }
        self.tail[..n].copy_from_slice(&outgoing[..n]);
        self.len = n;
        self.pos = 0;
    }

    /// Arms a click-free fade from a constant held frame (fallback if no forward trajectory exists).
    #[inline]
    pub fn arm_hold(&mut self, last_frame: [f32; 2], frames: usize) {
        let n = frames.min(MAX_DECLICK_FRAMES);
        if n == 0 {
            self.reset();
            return;
        }
        for slot in &mut self.tail[..n] {
            *slot = last_frame;
        }
        self.len = n;
        self.pos = 0;
    }

    /// Blends one incoming stereo frame against the captured outgoing tail using an equal-power law.
    #[inline]
    pub fn process_frame(&mut self, incoming: [f32; 2]) -> [f32; 2] {
        if self.pos >= self.len {
            return incoming;
        }
        let t = (self.pos as f32) / (self.len as f32);
        let angle = t * FRAC_PI_2;
        let (w_in, w_out) = angle.sin_cos();
        let out_tail = self.tail[self.pos];
        self.pos += 1;
        [
            out_tail[0] * w_out + incoming[0] * w_in,
            out_tail[1] * w_out + incoming[1] * w_in,
        ]
    }

    /// Processes a slice of stereo frames in place.
    #[inline]
    pub fn process_block(&mut self, block: &mut [[f32; 2]]) {
        if !self.is_active() {
            return;
        }
        for frame in block.iter_mut() {
            if self.pos >= self.len {
                break;
            }
            *frame = self.process_frame(*frame);
        }
    }
}

/// Zero-allocation exact-duration linear/cosine parameter ramp (used for 5 ms Human Takeover).
#[derive(Clone, Copy, Debug)]
pub struct LinearRamp {
    current: f32,
    target: f32,
    step: f32,
    remaining: usize,
}

impl LinearRamp {
    pub const fn new(initial: f32) -> Self {
        Self {
            current: initial,
            target: initial,
            step: 0.0,
            remaining: 0,
        }
    }

    #[inline]
    pub fn current(&self) -> f32 {
        self.current
    }

    #[inline]
    pub fn target(&self) -> f32 {
        self.target
    }

    #[inline]
    pub fn is_ramping(&self) -> bool {
        self.remaining > 0
    }

    #[inline]
    pub fn snap(&mut self, value: f32) {
        self.current = value;
        self.target = value;
        self.step = 0.0;
        self.remaining = 0;
    }

    #[inline]
    pub fn set_target(&mut self, target: f32, frames: usize) {
        if frames == 0 || (target - self.current).abs() <= 1e-7 {
            self.snap(target);
            return;
        }
        self.target = target;
        self.remaining = frames;
        self.step = (target - self.current) / (frames as f32);
    }

    #[inline]
    pub fn next_value(&mut self) -> f32 {
        if self.remaining == 0 {
            return self.current;
        }
        self.current += self.step;
        self.remaining -= 1;
        if self.remaining == 0 {
            self.current = self.target;
        }
        self.current
    }
}
