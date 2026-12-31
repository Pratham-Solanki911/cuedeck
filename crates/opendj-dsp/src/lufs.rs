// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::PI;

/// Default ITU-R BS.1770-4 DJ auto-gain loudness reference (`-14.0 LUFS`).
pub const DEFAULT_TARGET_LUFS: f32 = -14.0;
/// Maximum allowed auto-gain boost on quiet tracks (`+9.0 dB`) to protect ambient noise floors.
pub const MAX_AUTOGAIN_BOOST_DB: f32 = 9.0;

#[derive(Clone, Copy, Debug)]
struct KStageBiquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: [f64; 2],
    z2: [f64; 2],
}

impl KStageBiquad {
    fn high_shelf_stage1(sample_rate: f64) -> Self {
        // Exact analytical BS.1770-4 Stage 1 acoustic head-model shelf
        let db = 3.999_843_853_973_347_f64;
        let f0 = 1681.974_450_955_533_f64;
        let q = 0.707_175_236_955_419_6_f64;
        let k = (PI * f0 / sample_rate).tan();
        let vh = 10.0_f64.powf(db / 20.0);
        let vb = vh.powf(0.499_666_774_154_541_6);
        let a0 = 1.0 + k / q + k * k;
        Self {
            b0: (vh + vb * k / q + k * k) / a0,
            b1: 2.0 * (k * k - vh) / a0,
            b2: (vh - vb * k / q + k * k) / a0,
            a1: 2.0 * (k * k - 1.0) / a0,
            a2: (1.0 - k / q + k * k) / a0,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    fn rlb_highpass_stage2(sample_rate: f64) -> Self {
        // Exact analytical BS.1770-4 Stage 2 RLB high-pass
        let f0 = 38.135_470_876_024_44_f64;
        let q = 0.500_327_037_323_877_3_f64;
        let k = (PI * f0 / sample_rate).tan();
        let a0 = 1.0 + k / q + k * k;
        Self {
            b0: 1.0 / a0,
            b1: -2.0 / a0,
            b2: 1.0 / a0,
            a1: 2.0 * (k * k - 1.0) / a0,
            a2: (1.0 - k / q + k * k) / a0,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    #[inline]
    fn process(&mut self, x: [f64; 2]) -> [f64; 2] {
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

/// ITU-R BS.1770-4 K-Weighting stereo filter + energy evaluator.
#[derive(Clone, Copy, Debug)]
pub struct KWeightFilter {
    stage1: KStageBiquad,
    stage2: KStageBiquad,
}

impl KWeightFilter {
    pub fn new(sample_rate: f32) -> Self {
        let sr = (sample_rate as f64).max(8000.0);
        Self {
            stage1: KStageBiquad::high_shelf_stage1(sr),
            stage2: KStageBiquad::rlb_highpass_stage2(sr),
        }
    }

    /// Filters one stereo frame and returns the summed stereo K-weighted squared energy `y_L^2 + y_R^2`.
    #[inline]
    pub fn weighted_energy(&mut self, frame: [f64; 2]) -> f64 {
        let s1 = self.stage1.process(frame);
        let s2 = self.stage2.process(s1);
        s2[0] * s2[0] + s2[1] * s2[1]
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LoudnessAnalysis {
    pub integrated_lufs: f32,
    pub autogain_trim_db: f32,
    pub autogain_linear: f32,
    pub sample_peak_dbfs: f32,
}

/// Computes offline ITU-R BS.1770-4 gated Integrated Loudness (`LUFS`) and clamped auto-gain trim
/// (`-14.0 LUFS` target by default, max `+9.0 dB` boost).
pub fn analyze_integrated_lufs(
    stereo_frames: &[[f32; 2]],
    sample_rate: u32,
    target_lufs: f32,
    max_boost_db: f32,
) -> LoudnessAnalysis {
    if stereo_frames.is_empty() || sample_rate == 0 {
        return LoudnessAnalysis {
            integrated_lufs: -70.0,
            autogain_trim_db: 0.0,
            autogain_linear: 1.0,
            sample_peak_dbfs: -120.0,
        };
    }

    let sr = sample_rate as f32;
    let mut kw = KWeightFilter::new(sr);
    let hop_frames = ((sample_rate as usize) / 10).max(1); // 100 ms sub-blocks

    let num_sub_blocks = stereo_frames.len().div_ceil(hop_frames);
    let mut sub_energies = Vec::with_capacity(num_sub_blocks);
    let mut peak = 0.0_f32;

    for chunk in stereo_frames.chunks(hop_frames) {
        let mut sum_e = 0.0_f64;
        for f in chunk {
            peak = peak.max(f[0].abs()).max(f[1].abs());
            sum_e += kw.weighted_energy([f[0] as f64, f[1] as f64]);
        }
        sub_energies.push(sum_e / (chunk.len() as f64));
    }

    let sample_peak_dbfs = if peak <= 1e-9 {
        -120.0
    } else {
        20.0 * peak.log10()
    };

    // 400 ms gating blocks = 4 consecutive 100 ms sub-blocks (75% overlap)
    let mut block_energies = Vec::new();
    if sub_energies.len() >= 4 {
        for win in sub_energies.windows(4) {
            let mean_e = (win[0] + win[1] + win[2] + win[3]) * 0.25;
            block_energies.push(mean_e);
        }
    } else {
        let mean_e = sub_energies.iter().copied().sum::<f64>() / (sub_energies.len() as f64);
        block_energies.push(mean_e);
    }

    // Absolute gate at -70.0 LKFS: -0.691 + 10 * log10(z) > -70.0  =>  z > 10^((-70 + 0.691)/10)
    let abs_gate_z = 10.0_f64.powf((-70.0 + 0.691) / 10.0);
    let abs_passing: Vec<f64> = block_energies
        .iter()
        .copied()
        .filter(|&z| z > abs_gate_z)
        .collect();

    if abs_passing.is_empty() {
        return LoudnessAnalysis {
            integrated_lufs: -70.0,
            autogain_trim_db: 0.0,
            autogain_linear: 1.0,
            sample_peak_dbfs,
        };
    }

    let abs_mean = abs_passing.iter().sum::<f64>() / (abs_passing.len() as f64);
    let rel_threshold_lufs = (-0.691 + 10.0 * abs_mean.log10()) - 10.0;
    let rel_gate_z = 10.0_f64.powf((rel_threshold_lufs + 0.691) / 10.0);

    let rel_passing: Vec<f64> = abs_passing
        .into_iter()
        .filter(|&z| z > rel_gate_z)
        .collect();

    let gated_mean = if rel_passing.is_empty() {
        abs_mean
    } else {
        rel_passing.iter().sum::<f64>() / (rel_passing.len() as f64)
    };

    let integrated_lufs = (-0.691 + 10.0 * gated_mean.max(1e-15).log10()) as f32;
    let raw_trim_db = target_lufs - integrated_lufs;
    let autogain_trim_db = raw_trim_db.clamp(-24.0, max_boost_db);
    let autogain_linear = 10.0_f32.powf(autogain_trim_db * 0.05);

    LoudnessAnalysis {
        integrated_lufs,
        autogain_trim_db,
        autogain_linear,
        sample_peak_dbfs,
    }
}

/// Zero-allocation real-time BS.1770-4 Momentary (`400 ms`) & Short-Term (`3.0 s`) Loudness Meter.
#[derive(Clone, Copy, Debug)]
pub struct RealtimeLoudnessMeter {
    kw: KWeightFilter,
    hop_frames: usize,
    accum_frames: usize,
    accum_energy: f64,
    /// Fixed 30 x 100 ms ring = 3.0 s window (last 4 bins = 400 ms Momentary).
    bins: [f64; 30],
    bin_idx: usize,
    bins_filled: usize,
    momentary_lufs: f32,
    short_term_lufs: f32,
}

impl RealtimeLoudnessMeter {
    pub fn new(sample_rate: f32) -> Self {
        let hop = ((sample_rate * 0.100).round() as usize).max(1);
        Self {
            kw: KWeightFilter::new(sample_rate),
            hop_frames: hop,
            accum_frames: 0,
            accum_energy: 0.0,
            bins: [0.0; 30],
            bin_idx: 0,
            bins_filled: 0,
            momentary_lufs: -70.0,
            short_term_lufs: -70.0,
        }
    }

    #[inline]
    pub fn push_frame(&mut self, frame: [f64; 2]) {
        self.accum_energy += self.kw.weighted_energy(frame);
        self.accum_frames += 1;
        if self.accum_frames >= self.hop_frames {
            let mean_e = self.accum_energy / (self.accum_frames as f64);
            self.bins[self.bin_idx] = mean_e;
            self.bin_idx = (self.bin_idx + 1) % 30;
            if self.bins_filled < 30 {
                self.bins_filled += 1;
            }
            self.accum_frames = 0;
            self.accum_energy = 0.0;
            self.recompute();
        }
    }

    fn recompute(&mut self) {
        let m_count = self.bins_filled.min(4);
        if m_count > 0 {
            let mut sum_m = 0.0;
            for i in 0..m_count {
                let idx = (self.bin_idx + 30 - 1 - i) % 30;
                sum_m += self.bins[idx];
            }
            let z_m = sum_m / (m_count as f64);
            self.momentary_lufs = if z_m <= 1e-14 {
                -70.0
            } else {
                (-0.691 + 10.0 * z_m.log10()).max(-70.0) as f32
            };
        }

        let s_count = self.bins_filled;
        if s_count > 0 {
            let mut sum_s = 0.0;
            for i in 0..s_count {
                sum_s += self.bins[i];
            }
            let z_s = sum_s / (s_count as f64);
            self.short_term_lufs = if z_s <= 1e-14 {
                -70.0
            } else {
                (-0.691 + 10.0 * z_s.log10()).max(-70.0) as f32
            };
        }
    }

    #[inline]
    pub fn momentary_lufs(&self) -> f32 {
        self.momentary_lufs
    }

    #[inline]
    pub fn short_term_lufs(&self) -> f32 {
        self.short_term_lufs
    }
}
