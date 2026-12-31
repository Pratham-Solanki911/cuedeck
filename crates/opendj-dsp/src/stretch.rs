// SPDX-License-Identifier: MIT OR Apache-2.0

use std::os::raw::c_int;
use std::ptr::NonNull;

use crate::declick::{ms_to_frames, DeclickCrossfader};

#[repr(C)]
struct OpenDjStretchHandle {
    _private: [u8; 0],
}

extern "C" {
    fn opendj_stretch_create(
        channels: c_int,
        sample_rate: f32,
        split_computation: c_int,
    ) -> *mut OpenDjStretchHandle;
    fn opendj_stretch_destroy(handle: *mut OpenDjStretchHandle);
    fn opendj_stretch_configure(
        handle: *mut OpenDjStretchHandle,
        channels: c_int,
        block_samples: c_int,
        interval_samples: c_int,
        split_computation: c_int,
    );
    fn opendj_stretch_reset(handle: *mut OpenDjStretchHandle);
    fn opendj_stretch_input_latency(handle: *const OpenDjStretchHandle) -> c_int;
    fn opendj_stretch_output_latency(handle: *const OpenDjStretchHandle) -> c_int;
    fn opendj_stretch_seek_length(handle: *const OpenDjStretchHandle) -> c_int;
    fn opendj_stretch_set_transpose_semitones(
        handle: *mut OpenDjStretchHandle,
        semitones: f32,
        tonality_limit: f32,
    );
    fn opendj_stretch_set_formant_semitones(
        handle: *mut OpenDjStretchHandle,
        semitones: f32,
        compensate_pitch: c_int,
    );
    fn opendj_stretch_seek_stereo(
        handle: *mut OpenDjStretchHandle,
        left_in: *const f32,
        right_in: *const f32,
        input_samples: c_int,
        playback_rate: f64,
    );
    fn opendj_stretch_process_stereo(
        handle: *mut OpenDjStretchHandle,
        left_in: *const f32,
        right_in: *const f32,
        input_samples: c_int,
        left_out: *mut f32,
        right_out: *mut f32,
        output_samples: c_int,
    );
}

/// Safe owning wrapper around MIT-licensed C++17 `SignalsmithStretch<float>`.
pub struct SignalsmithStretcher {
    ptr: NonNull<OpenDjStretchHandle>,
}

// Each deck owns its exclusive `SignalsmithStretcher` instance with zero shared mutable state.
unsafe impl Send for SignalsmithStretcher {}

impl Drop for SignalsmithStretcher {
    fn drop(&mut self) {
        unsafe {
            opendj_stretch_destroy(self.ptr.as_ptr());
        }
    }
}

impl SignalsmithStretcher {
    /// Creates and pre-allocates all STFT / phase-vocoder buffers via `presetDefault`.
    /// `split_computation = true` amortizes FFT/prediction steps smoothly across audio callbacks.
    pub fn new_stereo(sample_rate: f32, split_computation: bool) -> Self {
        let raw = unsafe {
            opendj_stretch_create(2, sample_rate.max(8000.0), i32::from(split_computation))
        };
        let ptr = NonNull::new(raw).expect("SignalsmithStretch allocation failed");
        Self { ptr }
    }

    pub fn configure(
        &mut self,
        block_samples: usize,
        interval_samples: usize,
        split_computation: bool,
    ) {
        unsafe {
            opendj_stretch_configure(
                self.ptr.as_ptr(),
                2,
                block_samples as c_int,
                interval_samples as c_int,
                i32::from(split_computation),
            );
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        unsafe {
            opendj_stretch_reset(self.ptr.as_ptr());
        }
    }

    #[inline]
    pub fn input_latency(&self) -> usize {
        unsafe { opendj_stretch_input_latency(self.ptr.as_ptr()).max(0) as usize }
    }

    #[inline]
    pub fn output_latency(&self) -> usize {
        unsafe { opendj_stretch_output_latency(self.ptr.as_ptr()).max(0) as usize }
    }

    #[inline]
    pub fn seek_length(&self) -> usize {
        unsafe { opendj_stretch_seek_length(self.ptr.as_ptr()).max(0) as usize }
    }

    #[inline]
    pub fn set_pitch_and_formant(
        &mut self,
        semitones: f32,
        tonality_limit_hz: f32,
        sample_rate: f32,
        preserve_formants: bool,
    ) {
        let norm_limit = if tonality_limit_hz > 0.0 && sample_rate > 0.0 {
            (tonality_limit_hz / sample_rate).clamp(0.05, 0.5)
        } else {
            0.0
        };
        unsafe {
            opendj_stretch_set_transpose_semitones(self.ptr.as_ptr(), semitones, norm_limit);
            opendj_stretch_set_formant_semitones(
                self.ptr.as_ptr(),
                0.0,
                i32::from(preserve_formants && semitones.abs() > 1e-4),
            );
        }
    }

    #[inline]
    pub fn seek_stereo(&mut self, left_in: &[f32], right_in: &[f32], playback_rate: f64) {
        let n = left_in.len().min(right_in.len());
        if n == 0 {
            return;
        }
        unsafe {
            opendj_stretch_seek_stereo(
                self.ptr.as_ptr(),
                left_in.as_ptr(),
                right_in.as_ptr(),
                n as c_int,
                playback_rate,
            );
        }
    }

    #[inline]
    pub fn process_stereo(
        &mut self,
        left_in: &[f32],
        right_in: &[f32],
        left_out: &mut [f32],
        right_out: &mut [f32],
    ) {
        let in_n = left_in.len().min(right_in.len());
        let out_n = left_out.len().min(right_out.len());
        if out_n == 0 {
            return;
        }
        unsafe {
            opendj_stretch_process_stereo(
                self.ptr.as_ptr(),
                left_in.as_ptr(),
                right_in.as_ptr(),
                in_n as c_int,
                left_out.as_mut_ptr(),
                right_out.as_mut_ptr(),
                out_n as c_int,
            );
        }
    }
}

/// 4-point Cubic Hermite / Catmull-Rom fractional stereo sampler for true vinyl varispeed,
/// `[-8.0x, +8.0x]` scrubbing, `-1.0x` Censor reverse, and `0.00x` Vinyl Brake.
#[inline]
pub fn sample_cubic_hermite_stereo(pcm: &[[f32; 2]], pos: f64) -> [f32; 2] {
    let len = pcm.len();
    if len == 0 {
        return [0.0, 0.0];
    }
    let max_idx = (len - 1) as isize;
    let base = pos.floor();
    let frac = (pos - base) as f32;
    let i1 = base as isize;

    if i1 < 0 || i1 > max_idx {
        return [0.0, 0.0];
    }

    let idx = |k: isize| -> [f32; 2] { pcm[k.clamp(0, max_idx) as usize] };
    let xm1 = idx(i1 - 1);
    let x0 = idx(i1);
    let x1 = idx(i1 + 1);
    let x2 = idx(i1 + 2);

    let mut out = [0.0_f32; 2];
    for ch in 0..2 {
        let c0 = x0[ch];
        let c1 = 0.5 * (x1[ch] - xm1[ch]);
        let c2 = xm1[ch] - 2.5 * x0[ch] + 2.0 * x1[ch] - 0.5 * x2[ch];
        let c3 = 0.5 * (x2[ch] - xm1[ch]) + 1.5 * (x0[ch] - x1[ch]);
        out[ch] = ((c3 * frac + c2) * frac + c1) * frac + c0;
    }
    out
}

pub const MAX_STRETCH_OUTPUT_FRAMES: usize = 2048;
pub const MAX_STRETCH_INPUT_SCRATCH: usize = 16384;

struct PreallocatedStretchScratch {
    left_in: Box<[f32]>,
    right_in: Box<[f32]>,
    left_out: Box<[f32]>,
    right_out: Box<[f32]>,
}

/// Pre-allocated hybrid Deck Time-Stretch & Varispeed engine:
/// - Forward `[0.5x, 2.0x]` with `key_lock == true` or `semitone_shift != 0.0`: `SignalsmithStretch`
///   with formant preservation and zero-drift `f64` fractional frame accounting.
/// - Vinyl varispeed (`key_lock == false && semitone_shift == 0.0`), Vinyl Brake (`0.00x`),
///   Censor Reverse (`-1.0x`), and Platter Scrub (`[-8.0x, +8.0x]`): 4-point Cubic Hermite resampler
///   with automatic `4 ms` equal-power de-click handoff when switching modes.
pub struct DeckTimePitchProcessor {
    sample_rate: f32,
    stretcher: SignalsmithStretcher,
    scratch: PreallocatedStretchScratch,
    handoff_declick: DeclickCrossfader,

    tempo_ratio: f64,
    key_lock: bool,
    semitone_shift: f32,
    formant_preserve: bool,

    stretcher_active: bool,
    applied_semitones: f32,
    applied_formant: bool,
    last_frame: [f32; 2],
}

impl DeckTimePitchProcessor {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut stretcher = SignalsmithStretcher::new_stereo(sr, true);
        stretcher.set_pitch_and_formant(0.0, 8000.0, sr, true);

        Self {
            sample_rate: sr,
            stretcher,
            scratch: PreallocatedStretchScratch {
                left_in: vec![0.0_f32; MAX_STRETCH_INPUT_SCRATCH].into_boxed_slice(),
                right_in: vec![0.0_f32; MAX_STRETCH_INPUT_SCRATCH].into_boxed_slice(),
                left_out: vec![0.0_f32; MAX_STRETCH_OUTPUT_FRAMES].into_boxed_slice(),
                right_out: vec![0.0_f32; MAX_STRETCH_OUTPUT_FRAMES].into_boxed_slice(),
            },
            handoff_declick: DeclickCrossfader::new(),
            tempo_ratio: 1.0,
            key_lock: true,
            semitone_shift: 0.0,
            formant_preserve: true,
            stretcher_active: false,
            applied_semitones: 0.0,
            applied_formant: true,
            last_frame: [0.0, 0.0],
        }
    }

    #[inline]
    pub fn set_tempo_ratio(&mut self, ratio: f64) {
        self.tempo_ratio = ratio.clamp(0.5, 2.0);
    }

    #[inline]
    pub fn tempo_ratio(&self) -> f64 {
        self.tempo_ratio
    }

    #[inline]
    pub fn set_key_lock(&mut self, enabled: bool) {
        self.key_lock = enabled;
    }

    #[inline]
    pub fn key_lock(&self) -> bool {
        self.key_lock
    }

    #[inline]
    pub fn set_semitone_shift(&mut self, semitones: f32) {
        self.semitone_shift = semitones.clamp(-12.0, 12.0);
    }

    #[inline]
    pub fn semitone_shift(&self) -> f32 {
        self.semitone_shift
    }

    #[inline]
    pub fn set_formant_preserve(&mut self, preserve: bool) {
        self.formant_preserve = preserve;
    }

    #[inline]
    pub fn invalidate_stretcher(&mut self) {
        self.stretcher_active = false;
    }

    pub fn reset(&mut self) {
        self.stretcher.reset();
        self.handoff_declick.reset();
        self.stretcher_active = false;
        self.last_frame = [0.0, 0.0];
    }

    /// Primes the Signalsmith Stretch history window preceding `playhead` without allocating.
    fn prime_stretcher_at(&mut self, pcm: &[[f32; 2]], playhead: f64, rate: f64) {
        self.stretcher.reset();
        let seek_len = self
            .stretcher
            .seek_length()
            .min(MAX_STRETCH_INPUT_SCRATCH);
        if seek_len == 0 || pcm.is_empty() {
            return;
        }
        let end_idx = (playhead.floor() as isize).clamp(0, pcm.len() as isize);
        let start_idx = end_idx - (seek_len as isize);
        for i in 0..seek_len {
            let src_idx = start_idx + (i as isize);
            let sample = if src_idx >= 0 && (src_idx as usize) < pcm.len() {
                pcm[src_idx as usize]
            } else {
                [0.0, 0.0]
            };
            self.scratch.left_in[i] = sample[0];
            self.scratch.right_in[i] = sample[1];
        }
        self.stretcher.seek_stereo(
            &self.scratch.left_in[..seek_len],
            &self.scratch.right_in[..seek_len],
            rate.clamp(0.25, 4.0),
        );
    }

    /// Renders `out.len()` stereo frames from `pcm` starting at `*playhead_pos` at instantaneous
    /// signed playback ratio `instant_rate` (`[-8.0, +8.0]`), advancing `*playhead_pos` accurately.
    /// Zero heap allocations.
    pub fn render_block(
        &mut self,
        pcm: &[[f32; 2]],
        playhead_pos: &mut f64,
        instant_rate: f64,
        allow_stretcher: bool,
        out: &mut [[f32; 2]],
    ) {
        let n_out = out.len();
        if n_out == 0 {
            return;
        }
        if pcm.is_empty() || instant_rate.abs() < 1e-7 {
            for slot in out.iter_mut() {
                *slot = [0.0, 0.0];
            }
            self.handoff_declick.process_block(out);
            self.last_frame = out[n_out - 1];
            return;
        }

        let needs_pitch_vocoder = self.key_lock || self.semitone_shift.abs() > 1e-4;
        let use_stretcher = allow_stretcher
            && needs_pitch_vocoder
            && (0.45..=2.25).contains(&instant_rate)
            && n_out <= MAX_STRETCH_OUTPUT_FRAMES;

        if use_stretcher {
            let target_semitones = if self.key_lock {
                self.semitone_shift
            } else {
                self.semitone_shift + (12.0 * instant_rate.log2()) as f32
            };

            if (target_semitones - self.applied_semitones).abs() > 1e-4
                || self.formant_preserve != self.applied_formant
            {
                self.stretcher.set_pitch_and_formant(
                    target_semitones,
                    8000.0,
                    self.sample_rate,
                    self.formant_preserve,
                );
                self.applied_semitones = target_semitones;
                self.applied_formant = self.formant_preserve;
            }

            if !self.stretcher_active {
                let ramp_frames = ms_to_frames(4.0, self.sample_rate);
                self.handoff_declick.arm_hold(self.last_frame, ramp_frames);
                self.prime_stretcher_at(pcm, *playhead_pos, instant_rate);
                self.stretcher_active = true;
            }

            // Fractional accumulator prevents cumulative drift on non-integer block step lengths
            let start_pos = *playhead_pos;
            let next_pos = start_pos + (n_out as f64) * instant_rate;
            let i_start = start_pos.floor() as i64;
            let i_end = next_pos.floor() as i64;
            let in_frames = ((i_end - i_start).max(0) as usize).min(MAX_STRETCH_INPUT_SCRATCH);

            let pcm_len = pcm.len() as i64;
            for i in 0..in_frames {
                let idx = i_start + (i as i64);
                let s = if idx >= 0 && idx < pcm_len {
                    pcm[idx as usize]
                } else {
                    [0.0, 0.0]
                };
                self.scratch.left_in[i] = s[0];
                self.scratch.right_in[i] = s[1];
            }

            self.stretcher.process_stereo(
                &self.scratch.left_in[..in_frames],
                &self.scratch.right_in[..in_frames],
                &mut self.scratch.left_out[..n_out],
                &mut self.scratch.right_out[..n_out],
            );

            for (i, slot) in out.iter_mut().enumerate() {
                *slot = [self.scratch.left_out[i], self.scratch.right_out[i]];
            }
            *playhead_pos = next_pos;
        } else {
            if self.stretcher_active {
                let ramp_frames = ms_to_frames(4.0, self.sample_rate);
                self.handoff_declick.arm_hold(self.last_frame, ramp_frames);
                self.stretcher_active = false;
            }

            let mut pos = *playhead_pos;
            for slot in out.iter_mut() {
                *slot = sample_cubic_hermite_stereo(pcm, pos);
                pos += instant_rate;
            }
            *playhead_pos = pos;
        }

        self.handoff_declick.process_block(out);
        self.last_frame = out[n_out - 1];
    }
}
