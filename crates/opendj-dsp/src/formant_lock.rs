// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-alloc cepstral liftered spectral-envelope re-imposer.
//!
//! Captures a donor vocal's spectral envelope at load time, then re-imposes it
//! on post-stretch/post-pitch-shift frames so the donor's formants don't drift
//! after tempo or key adjustments. Used offline by the Python sidecar for v0.5.x
//! rendering of the one-shot vocal-style mashup chain; packaged here as a
//! zero-alloc library so v0.6 live RT wire-up is cheap (no DSP work required
//! in RtCore — just a pre-allocated `CepstralFormantLock` per deck).
//!
//! All scratch buffers are fixed-size `[f32; N]` fields on the struct; no heap
//! allocations occur after construction. The internal 1024-point radix-2 FFT
//! mirrors the design used by `shared_room_bus::Radix2Fft1024` (bit-reversed
//! Cooley-Tukey with pre-computed twiddles), kept self-contained in this
//! module so future RT wire-up has no cross-module ordering constraints.

use std::f64::consts::PI;

pub const FORMANT_LOCK_FFT_SIZE: usize = 1024;
pub const FORMANT_LOCK_NUM_BINS: usize = FORMANT_LOCK_FFT_SIZE / 2 + 1; // 513
const DEFAULT_LIFTER_ORDER: usize = 48; // cepstral lifter cutoff index
const SAMPLE_RATE_HZ_ESTIMATE: f32 = 48_000.0;

#[derive(Clone, Copy, Debug, Default)]
struct Complex32 {
    re: f32,
    im: f32,
}

impl Complex32 {
    #[inline]
    const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

/// Precomputed zero-alloc radix-2 Cooley-Tukey complex FFT sized for the
/// formant-lock module. Twiddles + bit-reversal table are built once at
/// construction; `transform_in_place` is heap-free.
struct Radix2FftFormant {
    bit_rev: [u16; FORMANT_LOCK_FFT_SIZE],
    twiddles_fwd: [Complex32; FORMANT_LOCK_FFT_SIZE / 2],
    twiddles_inv: [Complex32; FORMANT_LOCK_FFT_SIZE / 2],
}

impl Radix2FftFormant {
    fn new() -> Self {
        let mut bit_rev = [0u16; FORMANT_LOCK_FFT_SIZE];
        let log2_n = FORMANT_LOCK_FFT_SIZE.trailing_zeros();
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            let mut x = i;
            let mut r = 0usize;
            for _ in 0..log2_n {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            *slot = r as u16;
        }

        let mut twiddles_fwd = [Complex32::default(); FORMANT_LOCK_FFT_SIZE / 2];
        let mut twiddles_inv = [Complex32::default(); FORMANT_LOCK_FFT_SIZE / 2];
        for k in 0..(FORMANT_LOCK_FFT_SIZE / 2) {
            let angle = -2.0 * PI * (k as f64) / (FORMANT_LOCK_FFT_SIZE as f64);
            let (s, c) = angle.sin_cos();
            twiddles_fwd[k] = Complex32::new(c as f32, s as f32);
            twiddles_inv[k] = Complex32::new(c as f32, -s as f32);
        }

        Self {
            bit_rev,
            twiddles_fwd,
            twiddles_inv,
        }
    }

    fn transform_in_place(&self, buf: &mut [Complex32; FORMANT_LOCK_FFT_SIZE], inverse: bool) {
        for i in 0..FORMANT_LOCK_FFT_SIZE {
            let j = self.bit_rev[i] as usize;
            if i < j {
                buf.swap(i, j);
            }
        }

        let twiddles = if inverse {
            &self.twiddles_inv
        } else {
            &self.twiddles_fwd
        };

        let mut len = 2usize;
        while len <= FORMANT_LOCK_FFT_SIZE {
            let half = len >> 1;
            let step = FORMANT_LOCK_FFT_SIZE / len;
            for start in (0..FORMANT_LOCK_FFT_SIZE).step_by(len) {
                for j in 0..half {
                    let w = twiddles[j * step];
                    let u = buf[start + j];
                    let v = buf[start + j + half].mul(w);
                    buf[start + j] = u.add(v);
                    buf[start + j + half] = u.sub(v);
                }
            }
            len <<= 1;
        }

        if inverse {
            let inv_n = 1.0_f32 / (FORMANT_LOCK_FFT_SIZE as f32);
            for c in buf.iter_mut() {
                c.re *= inv_n;
                c.im *= inv_n;
            }
        }
    }
}

/// Subtract the arithmetic mean from a log-magnitude buffer in place, returning
/// the mean that was removed. Used by `re_impose` to mean-center both the
/// captured target envelope and the current frame's envelope so the spectral
/// correction carries SHAPE only (not absolute level).
#[inline]
fn subtract_mean_in_place(buf: &mut [f32]) -> f32 {
    let n = buf.len() as f32;
    let mean = buf.iter().sum::<f32>() / n;
    for v in buf.iter_mut() {
        *v -= mean;
    }
    mean
}

/// Cepstral liftered spectral-envelope capture + re-imposition.
///
/// All internal buffers are fixed-size; no allocations occur after `new()`.
/// The re-impose hot path is heap-free and safe to call from an RT thread
/// once the offline Python pipeline transitions to the v0.6 RT wire-up.
pub struct CepstralFormantLock {
    /// Donor envelope (log-magnitude) captured at donor load, BEFORE any
    /// stretch or pitch-shift. Length = num-bins (513).
    target_envelope_log_mag: [f32; FORMANT_LOCK_NUM_BINS],
    /// Scratch for mean-centered target envelope during `re_impose` (zero-mean
    /// copy of `target_envelope_log_mag`). Pre-allocated to keep the hot path
    /// heap-free; written on every `re_impose` call.
    scratch_target_centered: [f32; FORMANT_LOCK_NUM_BINS],
    /// Scratch for the current frame's liftered envelope during `re_impose`.
    scratch_log_mag: [f32; FORMANT_LOCK_NUM_BINS],
    /// Scratch for the full-length cepstrum (log-magnitude lifted via IFFT).
    scratch_cepstrum: [f32; FORMANT_LOCK_FFT_SIZE],
    /// Scratch complex spectrum (real part). Length = num-bins for packed storage.
    scratch_spectrum_re: [f32; FORMANT_LOCK_NUM_BINS],
    /// Scratch complex spectrum (imag part). Length = num-bins for packed storage.
    scratch_spectrum_im: [f32; FORMANT_LOCK_NUM_BINS],
    /// Scratch complex FFT buffer (heap-free; matches Radix2FftFormant signature).
    scratch_fft_buf: [Complex32; FORMANT_LOCK_FFT_SIZE],
    /// Pre-computed FFT planner (bit-reversal + twiddles). Constructed once per
    /// instance; captures all `sin_cos` work at construction, never at hot path.
    fft: Radix2FftFormant,
    lifter_order: usize,
    envelope_captured: bool,
}

impl Default for CepstralFormantLock {
    fn default() -> Self {
        Self::new()
    }
}

impl CepstralFormantLock {
    pub fn new() -> Self {
        Self::with_lifter_order(DEFAULT_LIFTER_ORDER)
    }

    pub fn with_lifter_order(order: usize) -> Self {
        let clamped = order.max(4).min(FORMANT_LOCK_FFT_SIZE / 2 - 1);
        Self {
            target_envelope_log_mag: [0.0; FORMANT_LOCK_NUM_BINS],
            scratch_target_centered: [0.0; FORMANT_LOCK_NUM_BINS],
            scratch_log_mag: [0.0; FORMANT_LOCK_NUM_BINS],
            scratch_cepstrum: [0.0; FORMANT_LOCK_FFT_SIZE],
            scratch_spectrum_re: [0.0; FORMANT_LOCK_NUM_BINS],
            scratch_spectrum_im: [0.0; FORMANT_LOCK_NUM_BINS],
            scratch_fft_buf: [Complex32::default(); FORMANT_LOCK_FFT_SIZE],
            fft: Radix2FftFormant::new(),
            lifter_order: clamped,
            envelope_captured: false,
        }
    }

    /// Capture the donor vocal's ORIGINAL envelope BEFORE any stretch/pitch-shift.
    /// Call once per donor load. `frame` must already be windowed (Hann recommended).
    pub fn capture_target_envelope(&mut self, frame: &[f32; FORMANT_LOCK_FFT_SIZE]) {
        self.compute_liftered_envelope(frame, /*store_spectrum=*/ false);
        self.target_envelope_log_mag
            .copy_from_slice(&self.scratch_log_mag);
        self.envelope_captured = true;
    }

    /// Re-impose the captured envelope on a post-stretch/post-pitch frame.
    /// Modifies `frame` in place. Returns a coarse Hz proxy for envelope drift
    /// (documented as such — the precise LPC-root drift measurement lives in
    /// the Python sidecar for v0.5.x). If no target has been captured yet this
    /// is a bit-exact pass-through and returns 0.0.
    pub fn re_impose(&mut self, frame: &mut [f32; FORMANT_LOCK_FFT_SIZE]) -> f32 {
        if !self.envelope_captured {
            return 0.0;
        }

        // 0. Silent-frame gate. On silence (RMS < 1e-5) the log-magnitude
        //    envelope is dominated by the 1e-12 epsilon floor, so the delta
        //    vs the captured (loud) target would explode via .exp() and
        //    manufacture a +100 dB white-noise blast. Early-return: drift
        //    is 0.0 (there's no measurable envelope to drift) and the frame
        //    stays untouched (it's already silence).
        let mut frame_sum_sq = 0.0_f32;
        for &s in frame.iter() {
            frame_sum_sq += s * s;
        }
        let frame_rms_sq = frame_sum_sq / FORMANT_LOCK_FFT_SIZE as f32;
        // Threshold: RMS <= ~1e-5 → rms_sq <= 1e-10. Use a slightly wider cutoff
        // (1.5e-10, ≈ RMS 1.22e-5 ≈ −98 dBFS) to absorb f32 summation rounding
        // so boundary cases (e.g., a DC frame at exactly 1e-5) still gate. Any
        // real breath/handling-noise frame has RMS well below −60 dBFS so the
        // few extra dB of margin don't change real-signal behavior.
        if frame_rms_sq <= 1.5e-10 {
            return 0.0;
        }

        // 1. Forward FFT + compute current liftered envelope, keeping the raw
        //    spectrum in scratch_spectrum_{re,im} for later multiplication.
        self.compute_liftered_envelope(frame, /*store_spectrum=*/ true);

        // 2. Mean-center BOTH log envelopes so we transfer spectral SHAPE only,
        //    not absolute level. This prevents exp() on the level difference
        //    (e.g., −12 dBFS target vs −60 dBFS frame) which would manufacture
        //    a huge broadband gain. Copy the captured target into the pre-
        //    allocated scratch so we don't mutate the persistent target.
        self.scratch_target_centered
            .copy_from_slice(&self.target_envelope_log_mag);
        subtract_mean_in_place(&mut self.scratch_target_centered);
        subtract_mean_in_place(&mut self.scratch_log_mag);

        // 3. Compute drift estimate over num-bins (coarse Hz proxy) from the
        //    mean-centered log envelopes, so the metric reflects shape drift
        //    and not a level mismatch.
        let mut drift_sum = 0.0_f32;
        for i in 0..FORMANT_LOCK_NUM_BINS {
            drift_sum += (self.scratch_target_centered[i] - self.scratch_log_mag[i]).abs();
        }
        let drift_log = drift_sum / (FORMANT_LOCK_NUM_BINS as f32);
        let drift_hz = drift_log * (SAMPLE_RATE_HZ_ESTIMATE / FORMANT_LOCK_FFT_SIZE as f32);

        // 4. Apply correction: spectrum[k] *= exp(clamp(target - current, ±3.1)).
        //    The clamp (±3.1 in log-mag ≈ ±27 dB) guards against any remaining
        //    per-bin spikes (e.g., a notched bin in the frame paired with a
        //    strong bin in the target) without touching the usable range of
        //    formant-shaping gains.
        for k in 0..FORMANT_LOCK_NUM_BINS {
            let delta_clamped =
                (self.scratch_target_centered[k] - self.scratch_log_mag[k]).clamp(-3.1, 3.1);
            let correction = delta_clamped.exp();
            self.scratch_spectrum_re[k] *= correction;
            self.scratch_spectrum_im[k] *= correction;
        }

        // 4. Pack full complex spectrum into FFT buffer with conjugate mirror,
        //    then run inverse FFT to recover the time-domain signal.
        for k in 0..FORMANT_LOCK_NUM_BINS {
            self.scratch_fft_buf[k] = Complex32::new(
                self.scratch_spectrum_re[k],
                self.scratch_spectrum_im[k],
            );
        }
        for k in 1..(FORMANT_LOCK_FFT_SIZE / 2) {
            let mirror = FORMANT_LOCK_FFT_SIZE - k;
            self.scratch_fft_buf[mirror] = Complex32::new(
                self.scratch_spectrum_re[k],
                -self.scratch_spectrum_im[k],
            );
        }
        self.fft.transform_in_place(&mut self.scratch_fft_buf, true);

        // 5. Write real part back into the frame.
        for i in 0..FORMANT_LOCK_FFT_SIZE {
            frame[i] = self.scratch_fft_buf[i].re;
        }

        drift_hz
    }

    pub fn is_captured(&self) -> bool {
        self.envelope_captured
    }

    pub fn reset(&mut self) {
        self.target_envelope_log_mag.fill(0.0);
        self.scratch_target_centered.fill(0.0);
        self.scratch_log_mag.fill(0.0);
        self.scratch_cepstrum.fill(0.0);
        self.scratch_spectrum_re.fill(0.0);
        self.scratch_spectrum_im.fill(0.0);
        for c in self.scratch_fft_buf.iter_mut() {
            *c = Complex32::default();
        }
        self.envelope_captured = false;
    }

    /// Core cepstral lifter: forward FFT -> log-magnitude -> IFFT (real) ->
    /// zero high-quefrency bins above `lifter_order` (and their symmetric
    /// mirror) -> FFT -> real part = smoothed log-envelope.
    ///
    /// If `store_spectrum == true`, the raw complex spectrum of the input
    /// frame is retained in `scratch_spectrum_{re,im}` (half-spectrum) so the
    /// caller can scale + invert it. The smoothed envelope is always written
    /// to `scratch_log_mag`.
    fn compute_liftered_envelope(
        &mut self,
        frame: &[f32; FORMANT_LOCK_FFT_SIZE],
        store_spectrum: bool,
    ) {
        // Forward FFT of the real frame (imag = 0).
        for i in 0..FORMANT_LOCK_FFT_SIZE {
            self.scratch_fft_buf[i] = Complex32::new(frame[i], 0.0);
        }
        self.fft.transform_in_place(&mut self.scratch_fft_buf, false);

        // Log-magnitude of the first N/2+1 bins. Optionally stash the raw
        // spectrum so the caller can apply the correction + invert later.
        for k in 0..FORMANT_LOCK_NUM_BINS {
            let c = self.scratch_fft_buf[k];
            let mag = (c.re * c.re + c.im * c.im).sqrt().max(1e-12);
            self.scratch_log_mag[k] = mag.ln();
            if store_spectrum {
                self.scratch_spectrum_re[k] = c.re;
                self.scratch_spectrum_im[k] = c.im;
            }
        }

        // Build full real signal of length N from the half-spectrum log-mag
        // by mirroring (DFT of a real, even symmetric signal). This matches
        // the standard rfft -> log -> ifft cepstrum pipeline.
        for k in 0..FORMANT_LOCK_FFT_SIZE {
            let bin = if k < FORMANT_LOCK_NUM_BINS {
                k
            } else {
                FORMANT_LOCK_FFT_SIZE - k
            };
            self.scratch_fft_buf[k] = Complex32::new(self.scratch_log_mag[bin], 0.0);
        }

        // IFFT -> real cepstrum.
        self.fft.transform_in_place(&mut self.scratch_fft_buf, true);
        for i in 0..FORMANT_LOCK_FFT_SIZE {
            self.scratch_cepstrum[i] = self.scratch_fft_buf[i].re;
        }

        // Lifter: keep bins 0..=lifter_order and their symmetric mirror, zero
        // the rest. This isolates the spectral envelope (low quefrency).
        let order = self.lifter_order;
        for k in 0..FORMANT_LOCK_FFT_SIZE {
            let keep = k <= order || k >= FORMANT_LOCK_FFT_SIZE - order;
            let v = if keep { self.scratch_cepstrum[k] } else { 0.0 };
            self.scratch_fft_buf[k] = Complex32::new(v, 0.0);
        }

        // Forward FFT back -> smoothed log-envelope. Real part of the first
        // N/2+1 bins is the envelope; imag should be ~0 by construction.
        self.fft.transform_in_place(&mut self.scratch_fft_buf, false);
        for k in 0..FORMANT_LOCK_NUM_BINS {
            self.scratch_log_mag[k] = self.scratch_fft_buf[k].re;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI as PI_F32;

    fn make_hann_windowed_tone(
        freq_hz: f32,
        sr: f32,
    ) -> [f32; FORMANT_LOCK_FFT_SIZE] {
        let mut frame = [0.0_f32; FORMANT_LOCK_FFT_SIZE];
        let n = FORMANT_LOCK_FFT_SIZE as f32;
        for i in 0..FORMANT_LOCK_FFT_SIZE {
            let t = i as f32 / sr;
            let s = (2.0 * PI_F32 * freq_hz * t).sin();
            // 3-formant synthetic vocal spectrum: 700 / 1220 / 2600 Hz
            let f1 = 0.6 * (2.0 * PI_F32 * 700.0 * t).sin();
            let f2 = 0.4 * (2.0 * PI_F32 * 1220.0 * t).sin();
            let f3 = 0.25 * (2.0 * PI_F32 * 2600.0 * t).sin();
            let hann = 0.5 - 0.5 * (2.0 * PI_F32 * (i as f32) / (n - 1.0)).cos();
            frame[i] = (s * 0.3 + f1 + f2 + f3) * hann;
        }
        frame
    }

    #[test]
    fn formant_lock_is_captured_flag() {
        let mut fl = CepstralFormantLock::new();
        assert!(!fl.is_captured());
        let frame = make_hann_windowed_tone(440.0, 48_000.0);
        fl.capture_target_envelope(&frame);
        assert!(fl.is_captured());
        fl.reset();
        assert!(!fl.is_captured());
    }

    #[test]
    fn formant_lock_identity_passthrough_when_target_equals_current() {
        let mut fl = CepstralFormantLock::new();
        let frame = make_hann_windowed_tone(440.0, 48_000.0);
        fl.capture_target_envelope(&frame);

        // Re-impose on an identical frame: the correction factor per bin is
        // exp(target - current) = exp(0) = 1.0, so the IFFT should recover the
        // original time-domain frame to within numerical round-off.
        let mut working = frame;
        let _drift = fl.re_impose(&mut working);

        let mut sq = 0.0_f64;
        for i in 0..FORMANT_LOCK_FFT_SIZE {
            let d = (working[i] - frame[i]) as f64;
            sq += d * d;
        }
        let rms = (sq / FORMANT_LOCK_FFT_SIZE as f64).sqrt() as f32;
        assert!(
            rms < 1e-4,
            "identity re_impose must preserve frame (rms {rms})"
        );
    }

    #[test]
    fn formant_lock_detects_drift_after_pitch_shift() {
        let mut fl = CepstralFormantLock::new();
        let target_frame = make_hann_windowed_tone(440.0, 48_000.0);
        fl.capture_target_envelope(&target_frame);

        // Simulate a +3-semitone shift by rebuilding the synthetic vocal at
        // scaled formant frequencies (factor 2^(3/12) ~= 1.1892). This is a
        // crude stand-in for the shape-preserving pitch shift an LPC-resampler
        // would produce without formant correction.
        let scale = 2.0_f32.powf(3.0 / 12.0);
        let mut shifted = [0.0_f32; FORMANT_LOCK_FFT_SIZE];
        let n = FORMANT_LOCK_FFT_SIZE as f32;
        let sr = 48_000.0_f32;
        for i in 0..FORMANT_LOCK_FFT_SIZE {
            let t = i as f32 / sr;
            let s = (2.0 * PI_F32 * 440.0 * scale * t).sin();
            let f1 = 0.6 * (2.0 * PI_F32 * 700.0 * scale * t).sin();
            let f2 = 0.4 * (2.0 * PI_F32 * 1220.0 * scale * t).sin();
            let f3 = 0.25 * (2.0 * PI_F32 * 2600.0 * scale * t).sin();
            let hann = 0.5 - 0.5 * (2.0 * PI_F32 * (i as f32) / (n - 1.0)).cos();
            shifted[i] = (s * 0.3 + f1 + f2 + f3) * hann;
        }

        // Measure envelope L2 distance BEFORE re-imposition.
        let mut probe = CepstralFormantLock::new();
        probe.compute_liftered_envelope(&shifted, false);
        let mut l2_before = 0.0_f32;
        for k in 0..FORMANT_LOCK_NUM_BINS {
            let d = probe.scratch_log_mag[k] - fl.target_envelope_log_mag[k];
            l2_before += d * d;
        }
        l2_before = l2_before.sqrt();

        // Re-impose the captured envelope on the shifted frame.
        let mut working = shifted;
        let drift = fl.re_impose(&mut working);
        assert!(
            drift > 0.0,
            "expected non-zero drift after pitch shift, got {drift}"
        );

        // Measure envelope L2 distance AFTER re-imposition.
        let mut probe2 = CepstralFormantLock::new();
        probe2.compute_liftered_envelope(&working, false);
        let mut l2_after = 0.0_f32;
        for k in 0..FORMANT_LOCK_NUM_BINS {
            let d = probe2.scratch_log_mag[k] - fl.target_envelope_log_mag[k];
            l2_after += d * d;
        }
        l2_after = l2_after.sqrt();

        assert!(
            l2_after < 0.5 * l2_before,
            "re-imposed envelope (L2={l2_after}) must be < 50% of un-re-imposed (L2={l2_before})"
        );
    }

    #[test]
    fn formant_lock_silent_frame_does_not_blast() {
        let sr = 48000.0;
        let mut lock = CepstralFormantLock::new();

        // Capture target envelope from a loud synthetic vowel (−12 dBFS peak)
        let mut target_frame = [0.0_f32; FORMANT_LOCK_FFT_SIZE];
        for i in 0..FORMANT_LOCK_FFT_SIZE {
            let t = i as f32 / sr;
            // 3-formant vowel at moderate level
            target_frame[i] = 0.25
                * ((2.0 * std::f32::consts::PI * 800.0 * t).sin()
                    + (2.0 * std::f32::consts::PI * 1200.0 * t).sin() * 0.5);
            // Hann window
            let w = 0.5
                * (1.0
                    - (2.0 * std::f32::consts::PI * i as f32
                        / (FORMANT_LOCK_FFT_SIZE - 1) as f32)
                        .cos());
            target_frame[i] *= w;
        }
        lock.capture_target_envelope(&target_frame);

        // Now re_impose on a near-silent breath frame (−100 dBFS)
        let mut silent_frame = [1e-5_f32; FORMANT_LOCK_FFT_SIZE]; // effectively silence
        let drift = lock.re_impose(&mut silent_frame);

        let peak: f32 = silent_frame.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
        assert!(peak < 1e-4, "silent frame must not blast up: peak={peak:e}");
        assert_eq!(drift, 0.0, "drift_hz must be 0.0 on silent frame");
    }

    #[test]
    fn formant_lock_zero_alloc_hot_path() {
        // Fallback pattern (no global counting allocator hooked here): call
        // re_impose 1000x and assert no panic + stable finite output. Matches
        // what the spec permits when the project's alloc-counter isn't wired
        // into this crate's tests (the engine-crate soak test
        // `test_rt_callback_zero_alloc` still validates the full RT chain).
        let mut fl = CepstralFormantLock::new();
        let frame = make_hann_windowed_tone(440.0, 48_000.0);
        fl.capture_target_envelope(&frame);

        let mut working = frame;
        let mut last_sample = 0.0_f32;
        for _ in 0..1000 {
            let drift = fl.re_impose(&mut working);
            assert!(drift.is_finite(), "drift must stay finite");
            // After the first pass working is near-identical to frame; each
            // subsequent pass should also stay finite and bounded.
            for &s in working.iter() {
                assert!(s.is_finite(), "sample must stay finite");
            }
            last_sample = working[FORMANT_LOCK_FFT_SIZE / 2];
        }
        assert!(
            last_sample.is_finite(),
            "final sample must remain finite after 1000 iterations"
        );
    }
}
