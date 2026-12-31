// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f32::consts::PI;

pub const VISUAL_FFT_SIZE: usize = 2048;
pub const SPECTRUM_BAND_COUNT: usize = 64;
pub const VECTORSCOPE_POINT_COUNT: usize = 128;

#[derive(Clone, Debug)]
pub struct MasterVisualAnalysis {
    pub phase_correlation: f64,
    pub spectrum_db: Vec<f32>,
    pub vectorscope_pairs: Vec<f32>,
}

/// Thread 3/4 real-time master-bus analyzer fed by Thread 1 via lock-free `rtrb`.
/// Computes:
/// - Sliding-window Pearson stereo phase correlation `[-1.0, +1.0]`
/// - 2048-point Hann-windowed radix-2 FFT mapped to 64 log-spaced bands (`20 Hz .. 20 kHz`) in dBFS
/// - 128 recent stereo `[L, R]` pairs for Lissajous vectorscope rendering
pub struct MasterVisualAnalyzer {
    ring: Box<[[f32; 2]]>,
    write_idx: usize,
    filled: usize,
    hann: Box<[f32]>,
    fft_re: Box<[f32]>,
    fft_im: Box<[f32]>,
}

impl Default for MasterVisualAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

impl MasterVisualAnalyzer {
    pub fn new() -> Self {
        let mut hann = vec![0.0_f32; VISUAL_FFT_SIZE].into_boxed_slice();
        let denom = (VISUAL_FFT_SIZE - 1) as f32;
        for (n, slot) in hann.iter_mut().enumerate() {
            *slot = 0.5 * (1.0 - (2.0 * PI * (n as f32) / denom).cos());
        }
        Self {
            ring: vec![[0.0; 2]; VISUAL_FFT_SIZE].into_boxed_slice(),
            write_idx: 0,
            filled: 0,
            hann,
            fft_re: vec![0.0; VISUAL_FFT_SIZE].into_boxed_slice(),
            fft_im: vec![0.0; VISUAL_FFT_SIZE].into_boxed_slice(),
        }
    }

    #[inline]
    pub fn push_frame(&mut self, frame: [f32; 2]) {
        self.ring[self.write_idx] = frame;
        self.write_idx = (self.write_idx + 1) % VISUAL_FFT_SIZE;
        if self.filled < VISUAL_FFT_SIZE {
            self.filled += 1;
        }
    }

    pub fn drain_from_ring(&mut self, rx: &mut rtrb::Consumer<[f32; 2]>) {
        while let Ok(frame) = rx.pop() {
            self.push_frame(frame);
        }
    }

    pub fn compute(&mut self, sample_rate: u32) -> MasterVisualAnalysis {
        let n_valid = self.filled.min(VISUAL_FFT_SIZE);
        if n_valid == 0 {
            return MasterVisualAnalysis {
                phase_correlation: 0.0,
                spectrum_db: vec![-90.0; SPECTRUM_BAND_COUNT],
                vectorscope_pairs: vec![0.0; VECTORSCOPE_POINT_COUNT * 2],
            };
        }

        // 1. Sliding-window Pearson correlation & Hann-windowed dual-channel FFT packing (L -> re, R -> im)
        let mut sum_lr = 0.0_f64;
        let mut sum_ll = 0.0_f64;
        let mut sum_rr = 0.0_f64;

        let start = if self.filled < VISUAL_FFT_SIZE {
            0
        } else {
            self.write_idx
        };

        for i in 0..VISUAL_FFT_SIZE {
            let sample = if i < n_valid {
                self.ring[(start + i) % VISUAL_FFT_SIZE]
            } else {
                [0.0, 0.0]
            };
            let l = sample[0] as f64;
            let r = sample[1] as f64;
            sum_lr += l * r;
            sum_ll += l * l;
            sum_rr += r * r;

            let w = self.hann[i];
            self.fft_re[i] = sample[0] * w;
            self.fft_im[i] = sample[1] * w;
        }

        let denom = (sum_ll * sum_rr).sqrt();
        let phase_correlation = if denom > 1e-12 {
            (sum_lr / denom).clamp(-1.0, 1.0)
        } else {
            0.0
        };

        // 2. Vectorscope: 128 recent [L, R] pairs (strided across the last 512 valid samples when available)
        let mut vectorscope_pairs = Vec::with_capacity(VECTORSCOPE_POINT_COUNT * 2);
        let span = n_valid.min(VECTORSCOPE_POINT_COUNT * 4);
        let stride = (span / VECTORSCOPE_POINT_COUNT).max(1);
        let vec_start = (self.write_idx + VISUAL_FFT_SIZE - span) % VISUAL_FFT_SIZE;
        for p in 0..VECTORSCOPE_POINT_COUNT {
            let idx = (vec_start + (p * stride).min(span.saturating_sub(1))) % VISUAL_FFT_SIZE;
            let s = self.ring[idx];
            vectorscope_pairs.push(s[0]);
            vectorscope_pairs.push(s[1]);
        }

        // 3. In-place 2048-point radix-2 Cooley-Tukey FFT & stereo power separation
        fft_radix2_in_place(&mut self.fft_re, &mut self.fft_im);

        let n_bins = VISUAL_FFT_SIZE / 2;
        let mut bin_mag = [0.0_f32; VISUAL_FFT_SIZE / 2];
        // Hann coherent gain = 0.5 -> real full-scale sine has |X_ch[k]| = 0.25 * N -> scale = 4.0 / N
        let norm = 4.0 / (VISUAL_FFT_SIZE as f32);
        bin_mag[0] = (self.fft_re[0].hypot(self.fft_im[0]) * norm * 0.5).min(2.0);
        for k in 1..n_bins {
            let nk = VISUAL_FFT_SIZE - k;
            let z_re = self.fft_re[k];
            let z_im = self.fft_im[k];
            let zn_re = self.fft_re[nk];
            let zn_im = -self.fft_im[nk]; // conj(Z[N-k])

            // X_L = 0.5 * (Z[k] + conj(Z[N-k])), X_R = -0.5i * (Z[k] - conj(Z[N-k]))
            let xl_re = 0.5 * (z_re + zn_re);
            let xl_im = 0.5 * (z_im + zn_im);
            let xr_re = 0.5 * (z_im - zn_im);
            let xr_im = -0.5 * (z_re - zn_re);

            let p_l = xl_re * xl_re + xl_im * xl_im;
            let p_r = xr_re * xr_re + xr_im * xr_im;
            bin_mag[k] = (0.5 * (p_l + p_r)).sqrt() * norm;
        }

        // 4. Map to 64 log-spaced bands (20 Hz .. 20 kHz) in [-90.0, 0.0] dBFS
        let sr = sample_rate.max(8000) as f32;
        let df = sr / (VISUAL_FFT_SIZE as f32);
        let log_min = 20.0_f32.log10();
        let log_max = 20_000.0_f32.log10();
        let mut spectrum_db = Vec::with_capacity(SPECTRUM_BAND_COUNT);

        for b in 0..SPECTRUM_BAND_COUNT {
            let t0 = (b as f32) / (SPECTRUM_BAND_COUNT as f32);
            let t1 = ((b + 1) as f32) / (SPECTRUM_BAND_COUNT as f32);
            let f0 = 10.0_f32.powf(log_min + t0 * (log_max - log_min));
            let f1 = 10.0_f32.powf(log_min + t1 * (log_max - log_min));
            let k0 = ((f0 / df).floor() as usize).clamp(1, n_bins - 1);
            let k1 = ((f1 / df).ceil() as usize).clamp(k0, n_bins - 1);

            let mag = if k0 == k1 {
                let f_mid = 0.5 * (f0 + f1);
                let kf = (f_mid / df).clamp(1.0, (n_bins - 2) as f32);
                let ki = kf.floor() as usize;
                let frac = kf - (ki as f32);
                bin_mag[ki] + (bin_mag[ki + 1] - bin_mag[ki]) * frac
            } else {
                let mut peak = 0.0_f32;
                for k in k0..=k1 {
                    peak = peak.max(bin_mag[k]);
                }
                peak
            };

            let db = (20.0 * mag.max(1e-5).log10()).clamp(-90.0, 0.0);
            spectrum_db.push(db);
        }

        MasterVisualAnalysis {
            phase_correlation,
            spectrum_db,
            vectorscope_pairs,
        }
    }
}

fn fft_radix2_in_place(re: &mut [f32], im: &mut [f32]) {
    let n = VISUAL_FFT_SIZE;
    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2_usize;
    while len <= n {
        let half = len >> 1;
        let ang = -2.0 * PI / (len as f32);
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let mut start = 0_usize;
        while start < n {
            let mut w_re = 1.0_f32;
            let mut w_im = 0.0_f32;
            for k in 0..half {
                let i0 = start + k;
                let i1 = i0 + half;
                let t_re = re[i1] * w_re - im[i1] * w_im;
                let t_im = re[i1] * w_im + im[i1] * w_re;
                re[i1] = re[i0] - t_re;
                im[i1] = im[i0] - t_im;
                re[i0] += t_re;
                im[i0] += t_im;

                let next_w_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
            }
            start += len;
        }
        len <<= 1;
    }
}
