// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-allocation Shared-Room Convolution Reverb Bus with analytic MIT velvet-noise +
//! 4x4 Hadamard FDN Studio Room IR, Spectral-Tilt (`1 kHz` pivot), and Mid/Side IACC Matcher.

use std::f64::consts::PI;

pub const ROOM_PARTITION_SIZE: usize = 512;
pub const ROOM_FFT_SIZE: usize = ROOM_PARTITION_SIZE * 2; // 1024
pub const MAX_ROOM_DECKS: usize = 4;

#[cfg(test)]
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
    if db <= -96.0 || !db.is_finite() {
        0.0
    } else {
        10.0_f64.powf(db * 0.05)
    }
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn next_unit_f64(state: &mut u64) -> f64 {
    let bits = splitmix64(state) >> 11;
    (bits as f64) * (1.0 / ((1u64 << 53) as f64))
}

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

    #[inline]
    fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
}

/// Precomputed zero-alloc `N = 1024` Radix-2 Cooley-Tukey Complex FFT.
struct Radix2Fft1024 {
    bit_rev: [u16; ROOM_FFT_SIZE],
    twiddles_fwd: [Complex32; ROOM_FFT_SIZE / 2],
    twiddles_inv: [Complex32; ROOM_FFT_SIZE / 2],
}

impl Radix2Fft1024 {
    fn new() -> Self {
        let mut bit_rev = [0u16; ROOM_FFT_SIZE];
        let log2_n = ROOM_FFT_SIZE.trailing_zeros();
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            let mut x = i;
            let mut r = 0usize;
            for _ in 0..log2_n {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            *slot = r as u16;
        }

        let mut twiddles_fwd = [Complex32::default(); ROOM_FFT_SIZE / 2];
        let mut twiddles_inv = [Complex32::default(); ROOM_FFT_SIZE / 2];
        for k in 0..(ROOM_FFT_SIZE / 2) {
            let angle = -2.0 * PI * (k as f64) / (ROOM_FFT_SIZE as f64);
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

    fn transform_in_place(&self, buf: &mut [Complex32; ROOM_FFT_SIZE], inverse: bool) {
        for i in 0..ROOM_FFT_SIZE {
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
        while len <= ROOM_FFT_SIZE {
            let half = len >> 1;
            let step = ROOM_FFT_SIZE / len;
            for start in (0..ROOM_FFT_SIZE).step_by(len) {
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
            let inv_n = 1.0_f32 / (ROOM_FFT_SIZE as f32);
            for c in buf.iter_mut() {
                c.re *= inv_n;
                c.im *= inv_n;
            }
        }
    }

    /// Computes forward FFT of two real signals (`re` = L, `im` = R) using 1 complex FFT.
    fn forward_stereo(
        &self,
        in_buf: &[Complex32; ROOM_FFT_SIZE],
        work: &mut [Complex32; ROOM_FFT_SIZE],
        out_l: &mut [Complex32; ROOM_FFT_SIZE],
        out_r: &mut [Complex32; ROOM_FFT_SIZE],
    ) {
        *work = *in_buf;
        self.transform_in_place(work, false);

        out_l[0] = Complex32::new(work[0].re, 0.0);
        out_r[0] = Complex32::new(work[0].im, 0.0);
        let half = ROOM_FFT_SIZE / 2;
        out_l[half] = Complex32::new(work[half].re, 0.0);
        out_r[half] = Complex32::new(work[half].im, 0.0);

        for k in 1..half {
            let zk = work[k];
            let zmk_conj = work[ROOM_FFT_SIZE - k].conj();
            let sum = zk.add(zmk_conj);
            let diff = zk.sub(zmk_conj);
            let xl = Complex32::new(0.5 * sum.re, 0.5 * sum.im);
            let xr = Complex32::new(0.5 * diff.im, -0.5 * diff.re);
            out_l[k] = xl;
            out_l[ROOM_FFT_SIZE - k] = xl.conj();
            out_r[k] = xr;
            out_r[ROOM_FFT_SIZE - k] = xr.conj();
        }
    }
}

/// Offline analysis helper (`O(N * L)`) — NOT for real-time audio callback use.
///
/// Computes stereo Inter-Aural Cross-Correlation (`max_{|tau| <= 1 ms} |IACF(tau)|`).
pub fn compute_stereo_iacc(stereo: &[[f32; 2]], sample_rate: f32) -> f32 {
    if stereo.is_empty() {
        return 1.0;
    }
    let max_lag = ((sample_rate as f64 * 0.001).round() as usize).clamp(1, 96);
    let mut e_l = 0.0_f64;
    let mut e_r = 0.0_f64;
    for &[l, r] in stereo {
        e_l += (l as f64) * (l as f64);
        e_r += (r as f64) * (r as f64);
    }
    let denom = (e_l * e_r).sqrt();
    if denom <= 1e-18 {
        return 1.0;
    }

    let n = stereo.len();
    let mut max_abs_r = 0.0_f64;
    for lag in -(max_lag as isize)..=(max_lag as isize) {
        let mut num = 0.0_f64;
        if lag >= 0 {
            let u = lag as usize;
            for i in 0..(n.saturating_sub(u)) {
                num += (stereo[i][0] as f64) * (stereo[i + u][1] as f64);
            }
        } else {
            let u = (-lag) as usize;
            for i in u..n {
                num += (stereo[i][0] as f64) * (stereo[i - u][1] as f64);
            }
        }
        max_abs_r = max_abs_r.max((num / denom).abs());
    }
    max_abs_r.clamp(0.0, 1.0) as f32
}

/// 100% MIT Analytic Studio Room Impulse Response Generator (`0` external IR files).
///
/// - **Early Reflections (`6 ms .. 68 ms`):** Deterministic decorrelated velvet-noise sparse taps.
/// - **Diffuse Tail (`25 ms .. rt60_sec`):** 4x4 Hadamard Feedback Delay Network (Jot FDN) with
///   prime delay lines, `7.5 kHz` air-absorption LPF per loop, and `120 Hz` rumble HPF.
/// - Tuned so stereo `IACC` lands cleanly in `[0.35, 0.55]` (`~0.43`) and integrated IR energy
///   is normalized to `-16.0 dBFS`.
pub fn synthesize_studio_room_ir(sample_rate: f32, rt60_sec: f32) -> Vec<[f32; 2]> {
    let sr = (sample_rate as f64).clamp(8000.0, 192_000.0);
    let rt60 = (rt60_sec as f64).clamp(0.20, 4.0);

    let raw_len = (sr * rt60).ceil() as usize;
    let num_parts = raw_len.div_ceil(ROOM_PARTITION_SIZE).max(2);
    let total_len = num_parts * ROOM_PARTITION_SIZE;

    let mut common = vec![0.0_f64; total_len];
    let mut diff_l = vec![0.0_f64; total_len];
    let mut diff_r = vec![0.0_f64; total_len];

    // 1. Early Reflections (6 ms .. 68 ms): deterministic velvet-noise sparse reflections
    let mut rng = 0x524F_4F4D_4952_2026_u64;
    let er_start = ((0.006 * sr).round() as usize).clamp(4, total_len - 1);
    let er_end = ((0.068 * sr).round() as usize).clamp(er_start + 16, total_len);
    let er_step = ((0.0018 * sr).round() as usize).max(8);

    let mut pos = er_start;
    while pos < er_end {
        let jitter = ((next_unit_f64(&mut rng) * (er_step as f64) * 0.85) as usize)
            .min(er_end - pos - 1);
        let idx = pos + jitter;
        let t_sec = (idx as f64) / sr;
        let decay = 10.0_f64.powf(-3.0 * t_sec / rt60);
        let sign_c = if next_unit_f64(&mut rng) < 0.5 { 1.0 } else { -1.0 };
        let sign_l = if next_unit_f64(&mut rng) < 0.5 { 1.0 } else { -1.0 };
        let sign_r = if next_unit_f64(&mut rng) < 0.5 { 1.0 } else { -1.0 };
        let amp = 0.24 * decay * (0.65 + 0.35 * next_unit_f64(&mut rng));

        common[idx] += sign_c * amp;
        let idx_l = (idx + ((next_unit_f64(&mut rng) * 7.0) as usize)).min(total_len - 1);
        let idx_r = (idx + ((next_unit_f64(&mut rng) * 7.0) as usize)).min(total_len - 1);
        diff_l[idx_l] += sign_l * amp;
        diff_r[idx_r] += sign_r * amp;
        pos += er_step;
    }

    // 2. Diffuse Tail (25 ms .. rt60): 4x4 Hadamard Jot FDN with prime delays + 7.5 kHz air damping
    const PRIME_BASE_48K: [usize; 4] = [1201, 1499, 1877, 2341];
    let scale = sr / 48_000.0;
    let delays: [usize; 4] = [
        ((PRIME_BASE_48K[0] as f64 * scale).round() as usize).max(64),
        ((PRIME_BASE_48K[1] as f64 * scale).round() as usize).max(89),
        ((PRIME_BASE_48K[2] as f64 * scale).round() as usize).max(113),
        ((PRIME_BASE_48K[3] as f64 * scale).round() as usize).max(149),
    ];

    let mut lines = [
        vec![0.0_f64; delays[0]],
        vec![0.0_f64; delays[1]],
        vec![0.0_f64; delays[2]],
        vec![0.0_f64; delays[3]],
    ];
    let mut ptrs = [0usize; 4];

    // Slightly slower decay target to compensate air-absorption LPF high-band roll-off
    let effective_rt60 = rt60 * 1.03;
    let loop_gains: [f64; 4] = [
        10.0_f64.powf(-3.0 * (delays[0] as f64) / (effective_rt60 * sr)),
        10.0_f64.powf(-3.0 * (delays[1] as f64) / (effective_rt60 * sr)),
        10.0_f64.powf(-3.0 * (delays[2] as f64) / (effective_rt60 * sr)),
        10.0_f64.powf(-3.0 * (delays[3] as f64) / (effective_rt60 * sr)),
    ];

    // Per-loop 1-pole air absorption LPF @ 7.5 kHz
    let damp_pole = (-2.0 * PI * 7500.0 / sr).exp();
    let damp_b0 = 1.0 - damp_pole;
    let mut damp_state = [0.0_f64; 4];

    let tail_start = ((0.025 * sr).round() as usize).clamp(0, total_len - 1);
    let exc_end = tail_start + ((0.018 * sr).round() as usize).max(128);

    for n in 0..total_len {
        let mut x = [0.0_f64; 4];
        for c in 0..4 {
            x[c] = lines[c][ptrs[c]];
        }

        // Inject deterministic velvet excitation into the FDN between 25 ms and 43 ms
        let mut inj = [0.0_f64; 4];
        if n >= tail_start && n < exc_end {
            for c in 0..4 {
                if next_unit_f64(&mut rng) < 0.14 {
                    let s = if next_unit_f64(&mut rng) < 0.5 { 1.0 } else { -1.0 };
                    inj[c] = s * 0.085;
                }
            }
        }

        // Unitary 4x4 Hadamard mixing matrix: H4 * 0.5
        let h0 = 0.5 * (x[0] + x[1] + x[2] + x[3]);
        let h1 = 0.5 * (x[0] - x[1] + x[2] - x[3]);
        let h2 = 0.5 * (x[0] + x[1] - x[2] - x[3]);
        let h3 = 0.5 * (x[0] - x[1] - x[2] + x[3]);
        let h = [h0, h1, h2, h3];

        for c in 0..4 {
            let attenuated = h[c] * loop_gains[c] + inj[c];
            damp_state[c] = damp_b0 * attenuated + damp_pole * damp_state[c];
            lines[c][ptrs[c]] = damp_state[c];
            ptrs[c] += 1;
            if ptrs[c] >= delays[c] {
                ptrs[c] = 0;
            }
        }

        if n >= tail_start {
            // Fade smoothly into FDN tail over first 10 ms to avoid sharp onset step
            let ramp = ((n - tail_start) as f64 / (0.010 * sr).max(1.0)).min(1.0);
            common[n] += ramp * 0.707 * (x[0] + x[2]);
            diff_l[n] += ramp * (x[1] + 0.5 * x[3]);
            diff_r[n] += ramp * (x[3] - 0.5 * x[1]);
        }
    }

    // 3. Apply 120 Hz 4th-order LR4 Butterworth HPF on common, diff_l, diff_r + fade tail end 25 ms
    let k = (PI * 120.0_f64.clamp(10.0, sr * 0.45) / sr).tan();
    let k2 = k * k;
    let norm = 1.0 / (1.0 + std::f64::consts::SQRT_2 * k + k2);
    let b0 = norm;
    let b1 = -2.0 * norm;
    let b2 = norm;
    let a1 = 2.0 * (k2 - 1.0) * norm;
    let a2 = (1.0 - std::f64::consts::SQRT_2 * k + k2) * norm;

    let hp_filter = |buf: &mut [f64]| {
        for _stage in 0..2 {
            let mut z1 = 0.0_f64;
            let mut z2 = 0.0_f64;
            for s in buf.iter_mut() {
                let x = *s;
                let y = b0 * x + z1;
                z1 = b1 * x - a1 * y + z2;
                z2 = b2 * x - a2 * y;
                *s = y;
            }
        }
    };
    hp_filter(&mut common);
    hp_filter(&mut diff_l);
    hp_filter(&mut diff_r);

    // 4. Orthogonalize energy of common, diff_l, diff_r and mix for target IACC ~ 0.43 in [0.35, 0.55]
    let fade_samples = ((0.025 * sr).round() as usize).clamp(32, total_len / 4);
    let mut e_c = 0.0_f64;
    let mut e_dl = 0.0_f64;
    let mut e_dr = 0.0_f64;
    for i in 0..total_len {
        let tail_env = if i >= total_len - fade_samples {
            let u = (total_len - 1 - i) as f64 / (fade_samples as f64);
            0.5 * (1.0 - (PI * u).cos())
        } else {
            1.0
        };
        common[i] *= tail_env;
        diff_l[i] *= tail_env;
        diff_r[i] *= tail_env;
        e_c += common[i] * common[i];
        e_dl += diff_l[i] * diff_l[i];
        e_dr += diff_r[i] * diff_r[i];
    }

    let rms_c = e_c.sqrt().max(1e-12);
    let rms_dl = e_dl.sqrt().max(1e-12);
    let rms_dr = e_dr.sqrt().max(1e-12);

    // Target coherence r_target = 0.43 => common weight a = sqrt(0.43), diff weight b = sqrt(0.57)
    let w_common = 0.43_f64.sqrt();
    let w_diff = 0.57_f64.sqrt();

    let mut ir = Vec::with_capacity(total_len);
    let mut total_energy = 0.0_f64;
    for i in 0..total_len {
        let c = common[i] / rms_c;
        let dl = diff_l[i] / rms_dl;
        let dr = diff_r[i] / rms_dr;
        let l = w_common * c + w_diff * dl;
        let r = w_common * c + w_diff * dr;
        total_energy += 0.5 * (l * l + r * r);
        ir.push([l as f32, r as f32]);
    }

    // Normalize integrated stereo impulse energy to -16.0 dBFS
    let target_energy = 10.0_f64.powf(-16.0 / 10.0);
    let norm_gain = (target_energy / total_energy.max(1e-18)).sqrt() as f32;
    for frame in &mut ir {
        frame[0] *= norm_gain;
        frame[1] *= norm_gain;
    }

    ir
}

/// 1st-Order `1 kHz` Pivot Bilinear Spectral-Tilt Shelf (`-3.0..=+3.0 dB/oct`).
/// Exact `0.000 dB` gain at `1000 Hz`; smooth per-sample coefficient interpolation.
#[derive(Clone, Copy, Debug)]
struct TiltShelf1Khz {
    k_pivot: f64,
    target_tilt: f64,
    cur_tilt: f64,
    slew_alpha: f64,
    b0: f64,
    b1: f64,
    a1: f64,
    x_prev: [f64; 2],
    y_prev: [f64; 2],
}

impl TiltShelf1Khz {
    fn new(sample_rate: f64) -> Self {
        let sr = sample_rate.max(8000.0);
        let k_pivot = (PI * 1000.0 / sr).tan();
        let slew_alpha = 1.0 - (-1.0 / (0.015 * sr)).exp();
        Self {
            k_pivot,
            target_tilt: 0.0,
            cur_tilt: 0.0,
            slew_alpha,
            b0: 1.0,
            b1: 0.0,
            a1: 0.0,
            x_prev: [0.0; 2],
            y_prev: [0.0; 2],
        }
    }

    fn set_tilt(&mut self, tilt_db_per_oct: f32) {
        let safe = if tilt_db_per_oct.is_finite() {
            (tilt_db_per_oct as f64).clamp(-3.0, 3.0)
        } else {
            0.0
        };
        self.target_tilt = safe;
    }

    fn update_coeffs(&mut self, tilt: f64) {
        if tilt.abs() < 1e-5 {
            self.b0 = 1.0;
            self.b1 = 0.0;
            self.a1 = 0.0;
            return;
        }
        // +/-2.4 dB asymptotic multiplier per dB/oct gives +/-5.95 dB at 4 kHz / 250 Hz (~2.98 dB/oct)
        let g = 10.0_f64.powf((tilt * 2.4) / 20.0);
        let k = self.k_pivot;
        let a0 = 1.0 + g * k;
        let inv_a0 = 1.0 / a0;
        self.b0 = (g + k) * inv_a0;
        self.b1 = (k - g) * inv_a0;
        self.a1 = (g * k - 1.0) * inv_a0;
    }

    #[inline]
    fn process_sample(&mut self, x: [f64; 2]) -> [f64; 2] {
        let diff = self.target_tilt - self.cur_tilt;
        if diff.abs() > 1e-6 {
            self.cur_tilt += self.slew_alpha * diff;
            self.update_coeffs(self.cur_tilt);
        } else if self.cur_tilt.abs() < 1e-5 && self.target_tilt == 0.0 {
            self.cur_tilt = 0.0;
            if self.b0 != 1.0 || self.b1 != 0.0 || self.a1 != 0.0 {
                self.update_coeffs(0.0);
            }
            self.x_prev = x;
            self.y_prev = x;
            return x;
        }

        let mut y = [0.0; 2];
        for ch in 0..2 {
            let mut out = self.b0 * x[ch] + self.b1 * self.x_prev[ch] - self.a1 * self.y_prev[ch];
            if out.abs() < 1e-24 {
                out = 0.0;
            }
            self.x_prev[ch] = x[ch];
            self.y_prev[ch] = out;
            y[ch] = out;
        }
        y
    }
}

/// Per-deck pre-conditioning stage feeding the Shared Room Convolution Bus:
/// 1st-Order `1 kHz` Tilt Shelf + Mid/Side IACC Width Matcher (`[0.35, 0.55]`) + Smooth Send Gain.
#[derive(Clone, Copy, Debug)]
pub struct DeckRoomConditioner {
    tilt: TiltShelf1Khz,
    iacc_match_enabled: bool,
    corr_alpha: f64,
    gain_slew_alpha: f64,
    acc_lr: f64,
    acc_l2: f64,
    acc_r2: f64,
    cur_side_gain: f64,
    cur_send_lin: f64,
}

impl DeckRoomConditioner {
    pub fn new(sample_rate: f64) -> Self {
        let sr = sample_rate.max(8000.0);
        Self {
            tilt: TiltShelf1Khz::new(sr),
            iacc_match_enabled: true,
            corr_alpha: 1.0 - (-1.0 / (0.080 * sr)).exp(),
            gain_slew_alpha: 1.0 - (-1.0 / (0.010 * sr)).exp(),
            acc_lr: 0.0,
            acc_l2: 0.0,
            acc_r2: 0.0,
            cur_side_gain: 1.0,
            cur_send_lin: 0.0,
        }
    }

    pub fn set_tilt_db_per_oct(&mut self, tilt_db_per_oct: f32) {
        self.tilt.set_tilt(tilt_db_per_oct);
    }

    pub fn set_iacc_match(&mut self, enabled: bool) {
        self.iacc_match_enabled = enabled;
    }

    /// Processes a single stereo frame, advancing envelope/send slew and returning send-scaled dry frame.
    #[inline]
    pub fn process_frame(&mut self, frame: [f32; 2], target_send_db: f32) -> [f32; 2] {
        let target_lin = db_to_linear_f64(target_send_db as f64);
        let diff = target_lin - self.cur_send_lin;
        if diff.abs() > 1e-8 {
            self.cur_send_lin += self.gain_slew_alpha * diff;
        } else {
            self.cur_send_lin = target_lin;
        }
        if self.cur_send_lin < 1e-9 && target_lin == 0.0 {
            self.cur_send_lin = 0.0;
            return [0.0, 0.0];
        }

        let x = [frame[0] as f64, frame[1] as f64];
        let tilted = self.tilt.process_sample(x);

        let out_lr = if self.iacc_match_enabled {
            let ca = self.corr_alpha;
            self.acc_lr += ca * (tilted[0] * tilted[1] - self.acc_lr);
            self.acc_l2 += ca * (tilted[0] * tilted[0] - self.acc_l2);
            self.acc_r2 += ca * (tilted[1] * tilted[1] - self.acc_r2);

            let denom = (self.acc_l2 * self.acc_r2).sqrt();
            let target_side = if denom > 1e-10 {
                let r = (self.acc_lr / denom).clamp(-1.0, 1.0);
                if r > 0.55 {
                    (1.0 + (r - 0.55) * 0.85).clamp(0.75, 1.35)
                } else if r < 0.35 {
                    (1.0 - (0.35 - r) * 0.65).clamp(0.75, 1.35)
                } else {
                    1.0
                }
            } else {
                1.0
            };

            self.cur_side_gain += self.gain_slew_alpha * (target_side - self.cur_side_gain);
            let mid = 0.5 * (tilted[0] + tilted[1]);
            let side = 0.5 * (tilted[0] - tilted[1]) * self.cur_side_gain;
            [mid + side, mid - side]
        } else {
            tilted
        };

        [
            (out_lr[0] * self.cur_send_lin) as f32,
            (out_lr[1] * self.cur_send_lin) as f32,
        ]
    }
}

/// Zero-Allocation Zero-Latency Uniform Partitioned Convolution Shared-Room Reverb Bus.
///
/// - Partition 0 (`0..512`) is evaluated directly in time domain (`0`-sample latency).
/// - Partitions `1..P-1` are evaluated via pre-allocated `N = 1024` Radix-2 FFT + Frequency-Domain Delay Line.
/// - Handles arbitrary audio callback buffer lengths (`1..2048`) with **0 heap allocations**.
pub struct SharedRoomBus {
    sample_rate: f32,
    ir: Vec<[f32; 2]>,
    ir_p0_len: usize,
    ir_part_count: usize,

    // Pre-allocated frequency-domain IR partitions [part][bin] for p >= 1
    ir_fft_l: Vec<[Complex32; ROOM_FFT_SIZE]>,
    ir_fft_r: Vec<[Complex32; ROOM_FFT_SIZE]>,

    // Frequency-domain delay line (FDL) circular ring of length (ir_part_count - 1).max(1)
    fdl_l: Vec<[Complex32; ROOM_FFT_SIZE]>,
    fdl_r: Vec<[Complex32; ROOM_FFT_SIZE]>,
    fdl_head: usize,

    fft: Radix2Fft1024,

    // Time-domain ring for Partition 0 (exact 0-latency) & 512-sample overlap-save staging
    td_ring: [[f32; 2]; ROOM_PARTITION_SIZE],
    td_pos: usize,
    prev_block: [[f32; 2]; ROOM_PARTITION_SIZE],
    cur_block: [[f32; 2]; ROOM_PARTITION_SIZE],
    block_pos: usize,
    fft_out_buf: [[f32; 2]; ROOM_PARTITION_SIZE],

    // Pre-allocated FFT scratch buffers (zero RT heap ops)
    fft_in: [Complex32; ROOM_FFT_SIZE],
    fft_work: [Complex32; ROOM_FFT_SIZE],
    fft_spec_l: [Complex32; ROOM_FFT_SIZE],
    fft_spec_r: [Complex32; ROOM_FFT_SIZE],
    fft_acc_l: [Complex32; ROOM_FFT_SIZE],
    fft_acc_r: [Complex32; ROOM_FFT_SIZE],

    pub decks: [DeckRoomConditioner; MAX_ROOM_DECKS],
}

impl SharedRoomBus {
    pub fn new(sample_rate: f32) -> Self {
        let ir = synthesize_studio_room_ir(sample_rate, 1.15);
        Self::new_with_ir(sample_rate, &ir)
    }

    pub fn new_with_ir(sample_rate: f32, raw_ir: &[[f32; 2]]) -> Self {
        let sr = sample_rate.max(8000.0);
        let fft = Radix2Fft1024::new();

        let padded_len = raw_ir
            .len()
            .max(ROOM_PARTITION_SIZE)
            .div_ceil(ROOM_PARTITION_SIZE)
            * ROOM_PARTITION_SIZE;
        let mut ir = vec![[0.0_f32; 2]; padded_len];
        ir[..raw_ir.len()].copy_from_slice(raw_ir);

        let ir_part_count = padded_len / ROOM_PARTITION_SIZE;
        let ir_p0_len = raw_ir.len().min(ROOM_PARTITION_SIZE);

        let tail_parts = ir_part_count.saturating_sub(1);
        let mut ir_fft_l = Vec::with_capacity(tail_parts);
        let mut ir_fft_r = Vec::with_capacity(tail_parts);

        let mut tmp_in = [Complex32::default(); ROOM_FFT_SIZE];
        let mut tmp_work = [Complex32::default(); ROOM_FFT_SIZE];

        for p in 1..ir_part_count {
            let start = p * ROOM_PARTITION_SIZE;
            for k in 0..ROOM_PARTITION_SIZE {
                let s = ir[start + k];
                tmp_in[k] = Complex32::new(s[0], s[1]);
                tmp_in[ROOM_PARTITION_SIZE + k] = Complex32::default();
            }
            let mut spec_l = [Complex32::default(); ROOM_FFT_SIZE];
            let mut spec_r = [Complex32::default(); ROOM_FFT_SIZE];
            fft.forward_stereo(&tmp_in, &mut tmp_work, &mut spec_l, &mut spec_r);
            ir_fft_l.push(spec_l);
            ir_fft_r.push(spec_r);
        }

        let fdl_slots = tail_parts.max(1);
        let fdl_l = vec![[Complex32::default(); ROOM_FFT_SIZE]; fdl_slots];
        let fdl_r = vec![[Complex32::default(); ROOM_FFT_SIZE]; fdl_slots];
        let sr_f64 = sr as f64;

        Self {
            sample_rate: sr,
            ir,
            ir_p0_len,
            ir_part_count,
            ir_fft_l,
            ir_fft_r,
            fdl_l,
            fdl_r,
            fdl_head: 0,
            fft,
            td_ring: [[0.0; 2]; ROOM_PARTITION_SIZE],
            td_pos: 0,
            prev_block: [[0.0; 2]; ROOM_PARTITION_SIZE],
            cur_block: [[0.0; 2]; ROOM_PARTITION_SIZE],
            block_pos: 0,
            fft_out_buf: [[0.0; 2]; ROOM_PARTITION_SIZE],
            fft_in: [Complex32::default(); ROOM_FFT_SIZE],
            fft_work: [Complex32::default(); ROOM_FFT_SIZE],
            fft_spec_l: [Complex32::default(); ROOM_FFT_SIZE],
            fft_spec_r: [Complex32::default(); ROOM_FFT_SIZE],
            fft_acc_l: [Complex32::default(); ROOM_FFT_SIZE],
            fft_acc_r: [Complex32::default(); ROOM_FFT_SIZE],
            decks: [
                DeckRoomConditioner::new(sr_f64),
                DeckRoomConditioner::new(sr_f64),
                DeckRoomConditioner::new(sr_f64),
                DeckRoomConditioner::new(sr_f64),
            ],
        }
    }

    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    pub fn ir(&self) -> &[[f32; 2]] {
        &self.ir
    }

    pub fn set_deck_tilt(&mut self, deck: usize, tilt_db_per_oct: f32) {
        if deck < MAX_ROOM_DECKS {
            self.decks[deck].set_tilt_db_per_oct(tilt_db_per_oct);
        }
    }

    pub fn set_deck_iacc_match(&mut self, deck: usize, enabled: bool) {
        if deck < MAX_ROOM_DECKS {
            self.decks[deck].set_iacc_match(enabled);
        }
    }

    fn advance_fft_block(&mut self) {
        let tail_parts = self.ir_part_count.saturating_sub(1);
        if tail_parts == 0 {
            self.prev_block = self.cur_block;
            return;
        }

        // Pack 1024-sample overlap-save window: [prev_block, cur_block]
        for k in 0..ROOM_PARTITION_SIZE {
            let p = self.prev_block[k];
            let c = self.cur_block[k];
            self.fft_in[k] = Complex32::new(p[0], p[1]);
            self.fft_in[ROOM_PARTITION_SIZE + k] = Complex32::new(c[0], c[1]);
        }

        self.fft.forward_stereo(
            &self.fft_in,
            &mut self.fft_work,
            &mut self.fft_spec_l,
            &mut self.fft_spec_r,
        );

        let fdl_len = self.fdl_l.len();
        self.fdl_head = (self.fdl_head + 1) % fdl_len;
        self.fdl_l[self.fdl_head] = self.fft_spec_l;
        self.fdl_r[self.fdl_head] = self.fft_spec_r;

        self.fft_acc_l.fill(Complex32::default());
        self.fft_acc_r.fill(Complex32::default());

        // Partition p (1-based) convolves H_p with block (fdl_head - (p - 1))
        for p_idx in 0..tail_parts {
            let slot = (self.fdl_head + fdl_len - p_idx) % fdl_len;
            let xl = &self.fdl_l[slot];
            let xr = &self.fdl_r[slot];
            let hl = &self.ir_fft_l[p_idx];
            let hr = &self.ir_fft_r[p_idx];
            for k in 0..ROOM_FFT_SIZE {
                let prod_l = xl[k].mul(hl[k]);
                let prod_r = xr[k].mul(hr[k]);
                self.fft_acc_l[k].re += prod_l.re;
                self.fft_acc_l[k].im += prod_l.im;
                self.fft_acc_r[k].re += prod_r.re;
                self.fft_acc_r[k].im += prod_r.im;
            }
        }

        // Combined inverse FFT: IFFT(Acc_L + j * Acc_R) => re = y_L, im = y_R
        for k in 0..ROOM_FFT_SIZE {
            let cl = self.fft_acc_l[k];
            let cr = self.fft_acc_r[k];
            self.fft_work[k] = Complex32::new(cl.re - cr.im, cl.im + cr.re);
        }
        self.fft.transform_in_place(&mut self.fft_work, true);

        // Second half [512..1024] holds exact alias-free linear convolution for next block
        for k in 0..ROOM_PARTITION_SIZE {
            let y = self.fft_work[ROOM_PARTITION_SIZE + k];
            self.fft_out_buf[k] = [y.re, y.im];
        }

        self.prev_block = self.cur_block;
    }

    /// Sums conditioned deck sends and renders zero-latency partitioned wet stereo reverb into `out_wet`.
    /// Performs **zero heap allocations**.
    pub fn process_accum(
        &mut self,
        deck_inputs: &[&[[f32; 2]]],
        send_dbs: &[f32; 4],
        out_wet: &mut [[f32; 2]],
    ) {
        let frames = out_wet.len();
        if frames == 0 {
            return;
        }
        let num_decks = deck_inputs.len().min(MAX_ROOM_DECKS);

        for (i, wet_out) in out_wet.iter_mut().enumerate() {
            let mut dry_l = 0.0_f32;
            let mut dry_r = 0.0_f32;
            for d in 0..num_decks {
                let sample = deck_inputs[d].get(i).copied().unwrap_or([0.0, 0.0]);
                let cond = self.decks[d].process_frame(sample, send_dbs[d]);
                dry_l += cond[0];
                dry_r += cond[1];
            }

            // Store dry sum into time-domain P0 ring & current FFT staging block
            self.td_ring[self.td_pos] = [dry_l, dry_r];
            self.cur_block[self.block_pos] = [dry_l, dry_r];

            // Partition 0 time-domain convolution (0-sample latency)
            let mut p0_l = 0.0_f32;
            let mut p0_r = 0.0_f32;
            let ring_pos = self.td_pos;
            let p0_len = self.ir_p0_len;
            for m in 0..p0_len {
                let tap_idx = (ring_pos + ROOM_PARTITION_SIZE - m) & (ROOM_PARTITION_SIZE - 1);
                let x = self.td_ring[tap_idx];
                let h = self.ir[m];
                p0_l += x[0] * h[0];
                p0_r += x[1] * h[1];
            }

            let tail = self.fft_out_buf[self.block_pos];
            *wet_out = [p0_l + tail[0], p0_r + tail[1]];

            self.td_pos = (self.td_pos + 1) & (ROOM_PARTITION_SIZE - 1);
            self.block_pos += 1;
            if self.block_pos >= ROOM_PARTITION_SIZE {
                self.block_pos = 0;
                self.advance_fft_block();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct_convolve_reference(input: &[[f32; 2]], ir: &[[f32; 2]]) -> Vec<[f32; 2]> {
        let mut out = vec![[0.0_f32; 2]; input.len()];
        for n in 0..input.len() {
            let mut acc_l = 0.0_f64;
            let mut acc_r = 0.0_f64;
            let m_max = ir.len().min(n + 1);
            for m in 0..m_max {
                acc_l += (input[n - m][0] as f64) * (ir[m][0] as f64);
                acc_r += (input[n - m][1] as f64) * (ir[m][1] as f64);
            }
            out[n] = [acc_l as f32, acc_r as f32];
        }
        out
    }

    #[test]
    fn test_synthetic_studio_ir_rt60_and_iacc_range() {
        let sr = 48_000.0_f32;
        let ir = synthesize_studio_room_ir(sr, 1.15);
        assert!(ir.len() >= 55_200, "IR length {} too short for 1.15s @ 48kHz", ir.len());

        let mut total_e = 0.0_f64;
        for &[l, r] in &ir {
            assert!(l.is_finite() && r.is_finite(), "IR contains NaN/Inf");
            total_e += 0.5 * ((l as f64) * (l as f64) + (r as f64) * (r as f64));
        }
        let integrated_db = 10.0 * total_e.log10();
        assert!(
            (integrated_db - (-16.0)).abs() < 0.05,
            "Expected -16.0 dBFS integrated IR energy, got {integrated_db:.3} dBFS"
        );

        let iacc = compute_stereo_iacc(&ir, sr);
        assert!(
            (0.35..=0.55).contains(&iacc),
            "Expected studio IR IACC in [0.35, 0.55], got {iacc:.4}"
        );

        // Verify monotonic decay and ~1.15s RT60 from Schroeder backward-integration curve
        let mut edc = vec![0.0_f64; ir.len()];
        let mut cum = 0.0_f64;
        for i in (0..ir.len()).rev() {
            let e = 0.5 * ((ir[i][0] as f64).powi(2) + (ir[i][1] as f64).powi(2));
            cum += e;
            edc[i] = cum;
        }
        let edc0 = edc[0].max(1e-18);
        let mut t_minus_5 = None;
        let mut t_minus_35 = None;
        for (i, &val) in edc.iter().enumerate() {
            let db = 10.0 * (val / edc0).max(1e-12).log10();
            if t_minus_5.is_none() && db <= -5.0 {
                t_minus_5 = Some(i as f64 / sr as f64);
            }
            if t_minus_35.is_none() && db <= -35.0 {
                t_minus_35 = Some(i as f64 / sr as f64);
                break;
            }
        }
        let t5 = t_minus_5.expect("T-5dB reached");
        let t35 = t_minus_35.expect("T-35dB reached");
        let rt60_est = 2.0 * (t35 - t5);
        assert!(
            (rt60_est - 1.15).abs() <= 0.20,
            "Estimated RT60 {rt60_est:.3}s outside 1.15s +- 0.20s"
        );

        // Verify 100 ms window RMS drops cleanly between 0.1s and 1.0s
        let win = (0.100 * sr) as usize;
        let e_early: f64 = ir[4800..4800 + win]
            .iter()
            .map(|&[l, r]| (l as f64).powi(2) + (r as f64).powi(2))
            .sum();
        let e_late: f64 = ir[45600..45600 + win]
            .iter()
            .map(|&[l, r]| (l as f64).powi(2) + (r as f64).powi(2))
            .sum();
        let drop_db = 10.0 * (e_early / e_late.max(1e-18)).log10();
        assert!(drop_db > 35.0, "Expected > 35 dB room tail decay, got {drop_db:.2} dB");
    }

    #[test]
    fn test_partitioned_fft_convolution_matches_direct_reference() {
        let sr = 48_000.0_f32;
        // 4 partitions (2048 taps) deterministic stereo test IR
        let mut ir = vec![[0.0_f32; 2]; 1900];
        for (i, tap) in ir.iter_mut().enumerate() {
            let decay = (-3.0 * (i as f32) / 1900.0).exp();
            tap[0] = ((i as f32 * 0.17).sin() * 0.35 + if i == 17 { 0.8 } else { 0.0 }) * decay;
            tap[1] = ((i as f32 * 0.23).cos() * 0.35 + if i == 613 { 0.6 } else { 0.0 }) * decay;
        }

        let total_frames = 4200;
        let mut dry = vec![[0.0_f32; 2]; total_frames];
        for (i, s) in dry.iter_mut().enumerate() {
            s[0] = 0.5 * (2.0 * std::f32::consts::PI * 310.0 * (i as f32) / sr).sin()
                + if i % 257 == 0 { 0.4 } else { 0.0 };
            s[1] = 0.45 * (2.0 * std::f32::consts::PI * 520.0 * (i as f32) / sr).cos();
        }

        let expected = direct_convolve_reference(&dry, &ir);

        let mut bus = SharedRoomBus::new_with_ir(sr, &ir);
        // Disable IACC width alteration and set tilt = 0 so conditioning gain = exact 1.0 after slew
        bus.set_deck_iacc_match(0, false);
        bus.decks[0].cur_send_lin = 1.0; // start settled at 0 dB send to verify pure convolution accuracy

        let mut actual = vec![[0.0_f32; 2]; total_frames];
        // Feed non-aligned 128-frame audio blocks to verify arbitrary block sizing
        let sends = [0.0_f32, -120.0, -120.0, -120.0];
        let mut offset = 0usize;
        while offset < total_frames {
            let chunk = (total_frames - offset).min(128);
            let slice_in = &dry[offset..offset + chunk];
            let slice_out = &mut actual[offset..offset + chunk];
            bus.process_accum(&[slice_in], &sends, slice_out);
            offset += chunk;
        }

        let mut max_err = 0.0_f32;
        for i in 0..total_frames {
            let err_l = (actual[i][0] - expected[i][0]).abs();
            let err_r = (actual[i][1] - expected[i][1]).abs();
            max_err = max_err.max(err_l).max(err_r);
        }
        assert!(
            max_err < 1e-4,
            "Partitioned FFT convolution max absolute error {max_err:.6} exceeded 1e-4"
        );
    }

    #[test]
    fn test_tilt_shelf_and_muted_send_zero_wet_output() {
        let sr = 48_000.0_f64;
        let measure_tone = |tilt: f32, freq_hz: f64| -> f64 {
            let mut shelf = TiltShelf1Khz::new(sr);
            shelf.set_tilt(tilt);
            // Settle slew over 4096 samples
            for _ in 0..4096 {
                shelf.process_sample([0.0, 0.0]);
            }
            let n = 4096usize;
            let mut sum_sq = 0.0_f64;
            for i in 0..n {
                let s = (2.0 * PI * freq_hz * (i as f64) / sr).sin();
                let y = shelf.process_sample([s, s]);
                if i >= 1024 {
                    sum_sq += y[0] * y[0];
                }
            }
            let rms_in = 0.5_f64.sqrt();
            let rms_out = (sum_sq / ((n - 1024) as f64)).sqrt();
            linear_to_db_f64(rms_out / rms_in)
        };

        let boost_4k = measure_tone(3.0, 4000.0);
        let pivot_1k = measure_tone(3.0, 1000.0);
        let cut_250 = measure_tone(3.0, 250.0);
        assert!(
            boost_4k > 4.5 && pivot_1k.abs() < 0.15 && cut_250 < -4.5,
            "+3 dB/oct tilt check failed: 4kHz={boost_4k:.2} dB, 1kHz={pivot_1k:.2} dB, 250Hz={cut_250:.2} dB"
        );

        let neg_4k = measure_tone(-3.0, 4000.0);
        let neg_250 = measure_tone(-3.0, 250.0);
        assert!(
            neg_4k < -4.5 && neg_250 > 4.5,
            "-3 dB/oct tilt check failed: 4kHz={neg_4k:.2} dB, 250Hz={neg_250:.2} dB"
        );

        // Verify send_db = -120.0 produces exact 0.0 wet output
        let mut bus = SharedRoomBus::new(48_000.0);
        let dry = vec![[0.75_f32, -0.75_f32]; 1024];
        let mut wet = vec![[1.0_f32; 2]; 1024];
        bus.process_accum(&[&dry], &[-120.0, -120.0, -120.0, -120.0], &mut wet);
        for frame in &wet {
            assert_eq!(*frame, [0.0, 0.0], "Muted send_db=-120 must emit exact 0.0 wet");
        }
    }

    #[test]
    fn test_iacc_width_matcher_mono_vs_antiphase_steering() {
        let sr = 48_000.0;
        let frames = 24_000usize; // 0.5 s for 80 ms correlation & 10 ms slew settle

        // 1. Hyper-correlated near-mono input (L ~ R, r > 0.55) => Side gain steers up toward 1.35
        let mut cond_mono = DeckRoomConditioner::new(sr);
        let mut out_mono = [0.0_f32; 2];
        for i in 0..frames {
            let s = (2.0 * PI * 440.0 * (i as f64) / sr).sin() as f32;
            out_mono = cond_mono.process_frame([s, s * 0.96], 0.0);
        }
        assert!(
            cond_mono.cur_side_gain > 1.25 && cond_mono.cur_side_gain <= 1.35,
            "Expected mono input to boost Side gain toward 1.35, got {:.3}",
            cond_mono.cur_side_gain
        );
        assert!(out_mono[0].is_finite() && out_mono[1].is_finite());

        // 2. Hyper-decorrelated anti-phase input (L == -R, r = -1.0 < 0.35) => Side gain steers down toward 0.75
        let mut cond_wide = DeckRoomConditioner::new(sr);
        let mut peak_out = 0.0_f32;
        for i in 0..frames {
            let s = (2.0 * PI * 440.0 * (i as f64) / sr).sin() as f32;
            let y = cond_wide.process_frame([s, -s], 0.0);
            if i >= frames - 1024 {
                peak_out = peak_out.max(y[0].abs()).max(y[1].abs());
            }
        }
        assert!(
            cond_wide.cur_side_gain >= 0.75 && cond_wide.cur_side_gain < 0.80,
            "Expected anti-phase input to narrow Side gain toward 0.75, got {:.3}",
            cond_wide.cur_side_gain
        );
        assert!(
            peak_out < 0.82,
            "Expected narrowed Side amplitude < 0.82 on L=-R, got {peak_out:.3}"
        );
    }

    #[test]
    fn test_ir_air_absorption_and_120hz_hpf() {
        let sr = 48_000.0_f32;
        let ir = synthesize_studio_room_ir(sr, 1.15);

        let goertzel_power = |slice: &[[f32; 2]], freq_hz: f64| -> f64 {
            let w = 2.0 * PI * freq_hz / (sr as f64);
            let coeff = 2.0 * w.cos();
            let mut q1 = 0.0_f64;
            let mut q2 = 0.0_f64;
            for &[l, r] in slice {
                let x = 0.5 * ((l as f64) + (r as f64));
                let q0 = coeff * q1 - q2 + x;
                q2 = q1;
                q1 = q0;
            }
            (q1 * q1 + q2 * q2 - q1 * q2 * coeff).max(1e-24)
        };

        let band_power = |slice: &[[f32; 2]], freqs: &[f64]| -> f64 {
            let sum: f64 = freqs.iter().map(|&f| goertzel_power(slice, f)).sum();
            sum / (freqs.len() as f64)
        };

        // 1. 120 Hz Butterworth HPF: 40 Hz sub energy attenuated strongly relative to 400 Hz
        let p_40 = band_power(&ir, &[32.0, 36.0, 40.0, 44.0, 48.0]);
        let p_400 = band_power(&ir, &[350.0, 375.0, 400.0, 425.0, 450.0]);
        let sub_atten_db = 10.0 * (p_40 / p_400).log10();
        assert!(
            sub_atten_db < -15.0,
            "Expected 120 Hz HPF to attenuate 40 Hz vs 400 Hz by > 15 dB, got {sub_atten_db:.2} dB"
        );

        // 2. 7.5 kHz air absorption: high-band decays significantly faster than 500 Hz mid-band
        let early = &ir[2400..16800]; // 50 ms .. 350 ms
        let late = &ir[21600..40800]; // 450 ms .. 850 ms
        let f_500 = [440.0, 470.0, 500.0, 530.0, 560.0];
        let f_7k5 = [6800.0, 7150.0, 7500.0, 7850.0, 8200.0];
        let drop_500_db = 10.0 * (band_power(early, &f_500) / band_power(late, &f_500)).log10();
        let drop_7k5_db = 10.0 * (band_power(early, &f_7k5) / band_power(late, &f_7k5)).log10();
        assert!(
            drop_7k5_db > drop_500_db + 8.0,
            "Expected 7.5 kHz to decay faster than 500 Hz (7.5k drop={drop_7k5_db:.2} dB vs 500Hz drop={drop_500_db:.2} dB)"
        );
    }
}
