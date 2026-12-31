// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::{PI, SQRT_2};
use half::f16;
use serde::{Deserialize, Serialize};

/// Authoritative 4-level GPU waveform mipmap pyramid resolutions (samples per texel).
pub const MIPMAP_SAMPLES_PER_TEXEL: [usize; 4] = [128, 512, 4096, 32768];
/// Number of `f32` scalars packed per texel: `[min_amp, max_amp, low_rms, mid_rms, high_rms, peak_env]`.
pub const FLOATS_PER_TEXEL: usize = 6;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WaveformTexel {
    pub min_amp: f32,
    pub max_amp: f32,
    pub low_rms: f32,
    pub mid_rms: f32,
    pub high_rms: f32,
    pub peak_env: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WaveformMipmapLevel {
    pub level: u8,
    pub samples_per_texel: u32,
    pub texel_count: usize,
    /// Contiguous packed `[min_amp, max_amp, low_rms, mid_rms, high_rms, peak_env]` (`6 * texel_count` `f32`s)
    /// ready for zero-copy `Float32Array` / WebGPU `queue.writeBuffer`.
    pub packed_f32: Vec<f32>,
    /// Contiguous `RGBA16F` half-float texel buffer (`4 * texel_count` `u16`s packing `[low_rms, mid_rms, high_rms, peak_env]`)
    /// ready for direct WebGPU `rgba16float` `queue.writeTexture`.
    pub rgba16f_spectral: Vec<u16>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct BeatgridEstimate {
    pub bpm: f32,
    pub first_beat_sample: u64,
    pub confidence: f32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhraseSegment {
    pub label: String,
    pub start_sample: u64,
    pub end_sample: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BarAcousticPoint {
    pub bar_index: u32,
    pub start_sample: usize,
    pub end_sample: usize,
    pub rms_db: f32,
    pub sub_bass_energy: f32,
    pub vocal_presence: f32,
    pub percussive_energy: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WaveformPyramid {
    pub sample_rate: u32,
    pub total_frames: u64,
    pub levels: [WaveformMipmapLevel; 4],
    pub beatgrid: BeatgridEstimate,
    pub phrases: Vec<PhraseSegment>,
    pub acoustic_bars: Vec<BarAcousticPoint>,
    pub optimal_mix_in_bar: u32,
    pub optimal_mix_out_bar: u32,
}

#[derive(Clone, Copy, Default)]
struct MonoBiquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl MonoBiquad {
    fn butterworth_lp(freq_hz: f64, sr: f64) -> Self {
        let f = freq_hz.clamp(15.0, sr * 0.48);
        let k = (PI * f / sr).tan();
        let k2 = k * k;
        let norm = 1.0 / (1.0 + SQRT_2 * k + k2);
        Self {
            b0: k2 * norm,
            b1: 2.0 * k2 * norm,
            b2: k2 * norm,
            a1: 2.0 * (k2 - 1.0) * norm,
            a2: (1.0 - SQRT_2 * k + k2) * norm,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn butterworth_hp(freq_hz: f64, sr: f64) -> Self {
        let f = freq_hz.clamp(15.0, sr * 0.48);
        let k = (PI * f / sr).tan();
        let k2 = k * k;
        let norm = 1.0 / (1.0 + SQRT_2 * k + k2);
        Self {
            b0: norm,
            b1: -2.0 * norm,
            b2: norm,
            a1: 2.0 * (k2 - 1.0) * norm,
            a2: (1.0 - SQRT_2 * k + k2) * norm,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

#[derive(Clone, Copy)]
struct TexelAccum {
    min_amp: f32,
    max_amp: f32,
    low_sq_sum: f64,
    mid_sq_sum: f64,
    high_sq_sum: f64,
    peak_env: f32,
    weight_samples: usize,
}

impl TexelAccum {
    fn to_texel(self) -> WaveformTexel {
        let inv = if self.weight_samples > 0 {
            1.0 / (self.weight_samples as f64)
        } else {
            0.0
        };
        WaveformTexel {
            min_amp: self.min_amp,
            max_amp: self.max_amp,
            low_rms: (self.low_sq_sum * inv).sqrt() as f32,
            mid_rms: (self.mid_sq_sum * inv).sqrt() as f32,
            high_rms: (self.high_sq_sum * inv).sqrt() as f32,
            peak_env: self.peak_env,
        }
    }
}

fn build_level_from_accums(
    level: u8,
    samples_per_texel: usize,
    accums: &[TexelAccum],
) -> WaveformMipmapLevel {
    let n = accums.len();
    let mut packed_f32 = Vec::with_capacity(n * FLOATS_PER_TEXEL);
    let mut rgba16f_spectral = Vec::with_capacity(n * 4);

    for acc in accums {
        let t = acc.to_texel();
        packed_f32.push(t.min_amp);
        packed_f32.push(t.max_amp);
        packed_f32.push(t.low_rms);
        packed_f32.push(t.mid_rms);
        packed_f32.push(t.high_rms);
        packed_f32.push(t.peak_env);

        rgba16f_spectral.push(f16::from_f32(t.low_rms).to_bits());
        rgba16f_spectral.push(f16::from_f32(t.mid_rms).to_bits());
        rgba16f_spectral.push(f16::from_f32(t.high_rms).to_bits());
        rgba16f_spectral.push(f16::from_f32(t.peak_env).to_bits());
    }

    WaveformMipmapLevel {
        level,
        samples_per_texel: samples_per_texel as u32,
        texel_count: n,
        packed_f32,
        rgba16f_spectral,
    }
}

fn downsample_accums(src: &[TexelAccum], ratio: usize) -> Vec<TexelAccum> {
    if src.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(src.len().div_ceil(ratio));
    for chunk in src.chunks(ratio) {
        let mut min_amp = f32::INFINITY;
        let mut max_amp = f32::NEG_INFINITY;
        let mut low_sq_sum = 0.0_f64;
        let mut mid_sq_sum = 0.0_f64;
        let mut high_sq_sum = 0.0_f64;
        let mut peak_env = 0.0_f32;
        let mut weight_samples = 0_usize;

        for item in chunk {
            min_amp = min_amp.min(item.min_amp);
            max_amp = max_amp.max(item.max_amp);
            low_sq_sum += item.low_sq_sum;
            mid_sq_sum += item.mid_sq_sum;
            high_sq_sum += item.high_sq_sum;
            peak_env = peak_env.max(item.peak_env);
            weight_samples += item.weight_samples;
        }

        out.push(TexelAccum {
            min_amp: if min_amp.is_finite() { min_amp } else { 0.0 },
            max_amp: if max_amp.is_finite() { max_amp } else { 0.0 },
            low_sq_sum,
            mid_sq_sum,
            high_sq_sum,
            peak_env,
            weight_samples,
        });
    }
    out
}

/// Estimates BPM (`75..=175 BPM`) and first downbeat transient sample from Level-0 spectral flux.
fn estimate_beatgrid_from_level0(
    l0_accums: &[TexelAccum],
    sample_rate: u32,
) -> BeatgridEstimate {
    let hop = MIPMAP_SAMPLES_PER_TEXEL[0] as f64;
    let sr = sample_rate.max(8000) as f64;
    let env_rate = sr / hop; // 375.0 Hz @ 48 kHz

    if l0_accums.len() < 64 {
        return BeatgridEstimate {
            bpm: 120.0,
            first_beat_sample: 0,
            confidence: 0.0,
        };
    }

    // Half-wave rectified 3-band percussive onset flux (weighted toward kick/bass + snare transients)
    let mut flux = vec![0.0_f32; l0_accums.len()];
    let mut prev_low = 0.0_f32;
    let mut prev_mid = 0.0_f32;
    let mut prev_high = 0.0_f32;
    for (i, acc) in l0_accums.iter().enumerate() {
        let t = acc.to_texel();
        let dl = (t.low_rms - prev_low).max(0.0);
        let dm = (t.mid_rms - prev_mid).max(0.0);
        let dh = (t.high_rms - prev_high).max(0.0);
        flux[i] = 2.2 * dl + 1.1 * dm + 0.7 * dh;
        prev_low = t.low_rms;
        prev_mid = t.mid_rms;
        prev_high = t.high_rms;
    }

    // Local moving-average detrending (+-0.35 s) so macro intro/breakdown volume swings
    // never bias long autocorrelation lags toward 1/2 or 2/3 sub-harmonics.
    let max_window = ((90.0 * env_rate) as usize).min(flux.len());
    let start_offset = if flux.len() > max_window + (4.0 * env_rate) as usize {
        (2.0 * env_rate) as usize
    } else {
        0
    };
    let slice = &flux[start_offset..(start_offset + max_window).min(flux.len())];

    let half_win = ((0.35 * env_rate) as usize).max(4);
    let mut prefix = vec![0.0_f64; slice.len() + 1];
    for (i, &v) in slice.iter().enumerate() {
        prefix[i + 1] = prefix[i] + (v as f64);
    }
    let centered: Vec<f32> = slice
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let lo = i.saturating_sub(half_win);
            let hi = (i + half_win + 1).min(slice.len());
            let local_mean = ((prefix[hi] - prefix[lo]) / ((hi - lo).max(1) as f64)) as f32;
            (v - local_mean).max(0.0)
        })
        .collect();

    let zero_lag_energy: f64 = centered.iter().map(|&v| (v as f64) * (v as f64)).sum();
    if zero_lag_energy <= 1e-12 {
        return BeatgridEstimate {
            bpm: 120.0,
            first_beat_sample: 0,
            confidence: 0.0,
        };
    }

    let min_lag = ((60.0 * env_rate / 175.0).floor() as usize).max(4);
    let max_lag = ((60.0 * env_rate / 75.0).ceil() as usize).min(centered.len() / 2);

    if min_lag >= max_lag {
        return BeatgridEstimate {
            bpm: 120.0,
            first_beat_sample: 0,
            confidence: 0.0,
        };
    }

    let eval_max = (max_lag * 4).min(centered.len().saturating_sub(1));
    let mut acf = vec![0.0_f64; eval_max + 2];
    for lag in (min_lag / 2).max(2)..=eval_max {
        let mut sum = 0.0_f64;
        for i in 0..(centered.len() - lag) {
            sum += (centered[i] as f64) * (centered[i + lag] as f64);
        }
        acf[lag] = sum / zero_lag_energy;
    }

    // 4/4 comb-filter score with dance/club tempo preference (108..=152 BPM)
    let score_lag = |lag: usize| -> f64 {
        let bpm_cand = 60.0 * env_rate / (lag as f64);
        let log_ratio = (bpm_cand / 128.0).log2();
        let prior = (-0.5 * (log_ratio / 0.30).powi(2)).exp();
        let dance_band_bonus = if (108.0..=152.0).contains(&bpm_cand) {
            1.22
        } else if (95.0..108.0).contains(&bpm_cand) || (152.0..=165.0).contains(&bpm_cand) {
            0.94
        } else {
            0.78
        };
        let comb_4_4 = acf.get(lag).copied().unwrap_or(0.0)
            + 0.70 * acf.get(lag * 2).copied().unwrap_or(0.0)
            + 0.35 * acf.get(lag * 4).copied().unwrap_or(0.0)
            + 0.25 * acf.get(lag / 2).copied().unwrap_or(0.0);
        comb_4_4 * (0.55 + 0.45 * prior) * dance_band_bonus
    };

    // 4/4 beat-grid phase-locked pulse alignment energy for resolving 2/3 & 1/2 sub-harmonics
    let pulse_alignment_score = |lag_f: f64| -> f64 {
        let steps = (lag_f.round() as usize).clamp(1, 512);
        let mut best_e = 0.0_f64;
        for phase in 0..steps {
            let mut sum = 0.0_f64;
            let mut count = 0_usize;
            let mut k = 0_usize;
            loop {
                let idx = phase + ((k as f64) * lag_f).round() as usize;
                if idx >= centered.len() {
                    break;
                }
                let local_max = (idx.saturating_sub(1)..=(idx + 1).min(centered.len() - 1))
                    .map(|j| centered[j] as f64)
                    .fold(0.0_f64, f64::max);
                sum += local_max;
                count += 1;
                k += 1;
            }
            if count > 0 {
                best_e = best_e.max(sum / (count as f64));
            }
        }
        best_e
    };

    let mut best_lag = min_lag;
    let mut best_score = -1.0_f64;
    for lag in min_lag..=max_lag {
        let score = score_lag(lag);
        if score > best_score {
            best_score = score;
            best_lag = lag;
        }
    }

    // Explicit Octave (2x) and 3:2 (1.5x) Sub-Harmonic Verification:
    // If best_lag fell into the 75..107 BPM trap (e.g. 85-88 BPM), verify 1.5x (127-132 BPM) & 2.0x.
    let raw_cand_bpm = 60.0 * env_rate / (best_lag as f64);
    if raw_cand_bpm < 108.0 {
        let base_pulse = pulse_alignment_score(best_lag as f64);
        for &mult in &[1.5_f64, 2.0_f64] {
            let cand_bpm = raw_cand_bpm * mult;
            if (108.0..=152.0).contains(&cand_bpm) {
                let cand_lag_f = (best_lag as f64) / mult;
                let cand_lag = cand_lag_f.round() as usize;
                if cand_lag >= min_lag && cand_lag <= max_lag {
                    let cand_comb = acf.get(cand_lag).copied().unwrap_or(0.0)
                        + 0.70 * acf.get(cand_lag * 2).copied().unwrap_or(0.0)
                        + 0.35 * acf.get(cand_lag * 4).copied().unwrap_or(0.0);
                    let base_comb = acf.get(best_lag).copied().unwrap_or(0.0)
                        + 0.70 * acf.get(best_lag * 2).copied().unwrap_or(0.0);
                    let cand_pulse = pulse_alignment_score(cand_lag_f);
                    if cand_pulse >= base_pulse * 0.78 && cand_comb >= base_comb * 0.55 {
                        best_lag = cand_lag;
                        best_score = score_lag(cand_lag).max(best_score);
                        break;
                    }
                }
            }
        }
    }

    // Parabolic interpolation around best_lag for sub-sample BPM precision
    let y_m1 = acf.get(best_lag.saturating_sub(1)).copied().unwrap_or(acf[best_lag]);
    let y_0 = acf[best_lag];
    let y_p1 = acf.get(best_lag + 1).copied().unwrap_or(acf[best_lag]);
    let denom = y_m1 - 2.0 * y_0 + y_p1;
    let delta = if denom.abs() > 1e-9 && best_lag > min_lag && best_lag < max_lag {
        (0.5 * (y_m1 - y_p1) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };

    let refined_lag = (best_lag as f64) + delta;
    let raw_bpm = 60.0 * env_rate / refined_lag;
    // Round near-integer studio BPMs (e.g., 127.98 -> 128.0) only within 0.04 BPM, else keep 0.1 precision
    let nearest_tenth = (raw_bpm * 10.0).round() / 10.0;
    let bpm = if (raw_bpm - raw_bpm.round()).abs() < 0.04 {
        raw_bpm.round() as f32
    } else {
        nearest_tenth as f32
    };

    // Find optimal beat phase across the full flux track and pick the first audible beat anchor
    let period_texels = (60.0 * env_rate / (bpm as f64)).max(1.0);
    let phase_steps = (period_texels.round() as usize).max(1);
    let mut best_phase = 0_usize;
    let mut best_phase_energy = -1.0_f64;

    for phase in 0..phase_steps {
        let mut e = 0.0_f64;
        let mut k = 0_usize;
        loop {
            let idx = phase + ((k as f64) * period_texels).round() as usize;
            if idx >= flux.len() {
                break;
            }
            e += flux[idx] as f64;
            k += 1;
        }
        if e > best_phase_energy {
            best_phase_energy = e;
            best_phase = phase;
        }
    }

    // Locate first non-silent transient beat aligned to best_phase
    let max_flux = flux.iter().copied().fold(0.0_f32, f32::max);
    let onset_thresh = max_flux * 0.12;
    let mut first_texel = best_phase;
    let mut k = 0_usize;
    loop {
        let idx = best_phase + ((k as f64) * period_texels).round() as usize;
        if idx >= flux.len() {
            break;
        }
        // Check +-1 texel neighborhood for transient peak
        let local_peak = (idx.saturating_sub(1)..=(idx + 1).min(flux.len() - 1))
            .map(|j| (j, flux[j]))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((idx, flux[idx]));
        if local_peak.1 >= onset_thresh {
            first_texel = local_peak.0;
            break;
        }
        k += 1;
    }

    let first_beat_sample = (first_texel as u64) * (MIPMAP_SAMPLES_PER_TEXEL[0] as u64);
    let confidence = (best_score.clamp(0.0, 1.0)) as f32;

    BeatgridEstimate {
        bpm,
        first_beat_sample,
        confidence,
    }
}

/// Real audio-driven structural phrase segmentation (`Intro`, `Build`, `Drop`, `Breakdown`, `Outro`)
/// computed over 4-bar / 8-bar low-band + full-band RMS energy contours and novelty peaks.
pub fn analyze_phrases(pyramid: &WaveformPyramid) -> Vec<PhraseSegment> {
    let lvl0 = &pyramid.levels[0];
    let n_tex = lvl0.texel_count;
    let mut accums = Vec::with_capacity(n_tex);
    for t in 0..n_tex {
        let base = t * FLOATS_PER_TEXEL;
        let low = lvl0.packed_f32[base + 2] as f64;
        let mid = lvl0.packed_f32[base + 3] as f64;
        let high = lvl0.packed_f32[base + 4] as f64;
        let w = lvl0.samples_per_texel as usize;
        accums.push(TexelAccum {
            min_amp: lvl0.packed_f32[base],
            max_amp: lvl0.packed_f32[base + 1],
            low_sq_sum: low * low * (w as f64),
            mid_sq_sum: mid * mid * (w as f64),
            high_sq_sum: high * high * (w as f64),
            peak_env: lvl0.packed_f32[base + 5],
            weight_samples: w,
        });
    }
    analyze_phrases_from_accums(&accums, &pyramid.beatgrid, pyramid.sample_rate, pyramid.total_frames)
}

fn analyze_phrases_from_accums(
    l0_accums: &[TexelAccum],
    beatgrid: &BeatgridEstimate,
    sample_rate: u32,
    total_frames: u64,
) -> Vec<PhraseSegment> {
    if total_frames == 0 || l0_accums.is_empty() {
        return Vec::new();
    }
    let sr = sample_rate.max(8000) as f64;
    let bpm = (beatgrid.bpm as f64).clamp(60.0, 200.0);
    let spb = 60.0 * sr / bpm;

    // Use 8-bar (32 beats) blocks for full-length tracks, 4-bar (16 beats) for shorter clips
    let total_beats = (total_frames as f64) / spb;
    let block_beats = if total_beats >= 128.0 {
        32.0
    } else if total_beats >= 32.0 {
        16.0
    } else {
        8.0
    };
    let block_samples = (block_beats * spb).round().max(sr * 2.0) as u64;

    let mut bounds: Vec<(u64, u64)> = Vec::new();
    let anchor = beatgrid.first_beat_sample.min(total_frames);
    if anchor > block_samples / 2 {
        bounds.push((0, anchor));
    }
    let mut cur = if bounds.is_empty() { 0 } else { anchor };
    while cur < total_frames {
        let next = (cur + block_samples).min(total_frames);
        if total_frames - next < block_samples / 3 {
            bounds.push((cur, total_frames));
            break;
        }
        bounds.push((cur, next));
        cur = next;
    }
    if bounds.is_empty() {
        bounds.push((0, total_frames));
    }

    struct BlockStat {
        start: u64,
        end: u64,
        full_rms: f64,
        low_rms: f64,
    }

    let step = MIPMAP_SAMPLES_PER_TEXEL[0] as u64;
    let stats: Vec<BlockStat> = bounds
        .into_iter()
        .map(|(s, e)| {
            let t0 = ((s / step) as usize).min(l0_accums.len().saturating_sub(1));
            let t1 = ((e.div_ceil(step)) as usize).clamp(t0 + 1, l0_accums.len());
            let mut full_sq = 0.0_f64;
            let mut low_sq = 0.0_f64;
            let mut w = 0_usize;
            for acc in &l0_accums[t0..t1] {
                low_sq += acc.low_sq_sum;
                full_sq += acc.low_sq_sum + acc.mid_sq_sum + acc.high_sq_sum;
                w += acc.weight_samples;
            }
            let inv = 1.0 / (w.max(1) as f64);
            BlockStat {
                start: s,
                end: e,
                full_rms: (full_sq * inv).sqrt(),
                low_rms: (low_sq * inv).sqrt(),
            }
        })
        .collect();

    if stats.len() == 1 {
        return vec![PhraseSegment {
            label: "Drop".to_string(),
            start_sample: stats[0].start,
            end_sample: stats[0].end,
        }];
    }

    let mut sorted_full: Vec<f64> = stats.iter().map(|b| b.full_rms).collect();
    sorted_full.sort_by(|a, b| a.total_cmp(b));
    let peak_full = sorted_full[(sorted_full.len() * 85 / 100).min(sorted_full.len() - 1)].max(1e-6);

    let mut sorted_low: Vec<f64> = stats.iter().map(|b| b.low_rms).collect();
    sorted_low.sort_by(|a, b| a.total_cmp(b));
    let peak_low = sorted_low[(sorted_low.len() * 85 / 100).min(sorted_low.len() - 1)].max(1e-6);

    let n = stats.len();
    let mut raw_labels: Vec<&'static str> = vec!["Drop"; n];
    for i in 0..n {
        let norm_e = stats[i].full_rms / peak_full;
        let norm_low = stats[i].low_rms / peak_low;
        let next_e = stats.get(i + 1).map(|b| b.full_rms / peak_full).unwrap_or(norm_e);
        let prev_e = i.checked_sub(1).map(|p| stats[p].full_rms / peak_full).unwrap_or(norm_e);
        let seen_drop = raw_labels[..i].contains(&"Drop");

        if i == 0 && norm_e < 0.72 {
            raw_labels[i] = "Intro";
        } else if i == n - 1 && norm_e < 0.75 {
            raw_labels[i] = "Outro";
        } else if norm_e >= 0.72 && norm_low >= 0.58 {
            raw_labels[i] = "Drop";
        } else if seen_drop && i < n - 1 && (norm_e < 0.52 || norm_low < 0.35) {
            raw_labels[i] = "Breakdown";
        } else if next_e - norm_e > 0.16 && next_e >= 0.72 {
            raw_labels[i] = "Build";
        } else if i > 0 && i < n - 1 && (norm_e < 0.68 || norm_low < 0.50) {
            if seen_drop {
                raw_labels[i] = "Breakdown";
            } else if i == 1 && prev_e < 0.60 && next_e >= 0.70 {
                raw_labels[i] = "Build";
            } else {
                raw_labels[i] = "Intro";
            }
        } else if i > n / 2 && prev_e - norm_e > 0.16 {
            raw_labels[i] = "Outro";
        } else {
            raw_labels[i] = "Drop";
        }
    }

    // Merge contiguous blocks sharing the same structural label
    let mut merged: Vec<PhraseSegment> = Vec::with_capacity(n);
    for (idx, b) in stats.iter().enumerate() {
        let lbl = raw_labels[idx];
        if let Some(last) = merged.last_mut() {
            if last.label == lbl {
                last.end_sample = b.end;
                continue;
            }
        }
        merged.push(PhraseSegment {
            label: lbl.to_string(),
            start_sample: b.start,
            end_sample: b.end,
        });
    }
    merged
}

/// Computes the complete 4-level (`128, 512, 4096, 32768` samples/texel) 3-band spectral waveform
/// mipmap pyramid (`packed_f32` + `RGBA16F` half-float buffers), transient beatgrid, and audio phrases.
pub fn generate_waveform_pyramid(stereo_frames: &[[f32; 2]], sample_rate: u32) -> WaveformPyramid {
    let sr = sample_rate.max(8000) as f64;

    // 3-band crossover: Low (20-250 Hz), Mid (250-4000 Hz), High (4000-20000 Hz)
    let mut hp_20 = MonoBiquad::butterworth_hp(20.0, sr);
    let mut lp_250_a = MonoBiquad::butterworth_lp(250.0, sr);
    let mut lp_250_b = MonoBiquad::butterworth_lp(250.0, sr);
    let mut hp_250_a = MonoBiquad::butterworth_hp(250.0, sr);
    let mut hp_250_b = MonoBiquad::butterworth_hp(250.0, sr);
    let mut lp_4k_a = MonoBiquad::butterworth_lp(4000.0, sr);
    let mut lp_4k_b = MonoBiquad::butterworth_lp(4000.0, sr);
    let mut hp_4k_a = MonoBiquad::butterworth_hp(4000.0, sr);
    let mut hp_4k_b = MonoBiquad::butterworth_hp(4000.0, sr);

    let l0_step = MIPMAP_SAMPLES_PER_TEXEL[0]; // 128
    let mut l0_accums = Vec::with_capacity(stereo_frames.len().div_ceil(l0_step));

    for chunk in stereo_frames.chunks(l0_step) {
        let mut min_amp = f32::INFINITY;
        let mut max_amp = f32::NEG_INFINITY;
        let mut low_sq = 0.0_f64;
        let mut mid_sq = 0.0_f64;
        let mut high_sq = 0.0_f64;
        let mut peak_env = 0.0_f32;

        for f in chunk {
            let mono = 0.5 * (f[0] + f[1]);
            min_amp = min_amp.min(f[0]).min(f[1]);
            max_amp = max_amp.max(f[0]).max(f[1]);
            peak_env = peak_env.max(f[0].abs()).max(f[1].abs());

            let clean = hp_20.process(mono as f64);
            let low = lp_250_b.process(lp_250_a.process(clean));
            let upper = hp_250_b.process(hp_250_a.process(clean));
            let mid = lp_4k_b.process(lp_4k_a.process(upper));
            let high = hp_4k_b.process(hp_4k_a.process(upper));

            low_sq += low * low;
            mid_sq += mid * mid;
            high_sq += high * high;
        }

        l0_accums.push(TexelAccum {
            min_amp: if min_amp.is_finite() { min_amp } else { 0.0 },
            max_amp: if max_amp.is_finite() { max_amp } else { 0.0 },
            low_sq_sum: low_sq,
            mid_sq_sum: mid_sq,
            high_sq_sum: high_sq,
            peak_env,
            weight_samples: chunk.len(),
        });
    }

    // Hierarchical exact weighted RMS/min/max reduction:
    // L0 = 128, L1 = 128*4 = 512, L2 = 512*8 = 4096, L3 = 4096*8 = 32768
    let l1_accums = downsample_accums(&l0_accums, 4);
    let l2_accums = downsample_accums(&l1_accums, 8);
    let l3_accums = downsample_accums(&l2_accums, 8);

    let beatgrid = estimate_beatgrid_from_level0(&l0_accums, sample_rate);
    let total_frames = stereo_frames.len() as u64;
    let phrases = analyze_phrases_from_accums(&l0_accums, &beatgrid, sample_rate, total_frames);
    let (acoustic_bars, optimal_mix_in_bar, optimal_mix_out_bar) =
        analyze_acoustic_bars(stereo_frames, &beatgrid, sample_rate);

    let level0 = build_level_from_accums(0, MIPMAP_SAMPLES_PER_TEXEL[0], &l0_accums);
    let level1 = build_level_from_accums(1, MIPMAP_SAMPLES_PER_TEXEL[1], &l1_accums);
    let level2 = build_level_from_accums(2, MIPMAP_SAMPLES_PER_TEXEL[2], &l2_accums);
    let level3 = build_level_from_accums(3, MIPMAP_SAMPLES_PER_TEXEL[3], &l3_accums);

    WaveformPyramid {
        sample_rate,
        total_frames,
        levels: [level0, level1, level2, level3],
        beatgrid,
        phrases,
        acoustic_bars,
        optimal_mix_in_bar,
        optimal_mix_out_bar,
    }
}

/// Computes bar-by-bar acoustic DNA (`rms_db`, `< 180 Hz` `sub_bass_energy`, center-band
/// sustained `vocal_presence`, and `percussive_energy`) plus `optimal_mix_in_bar` / `optimal_mix_out_bar`.
pub fn analyze_acoustic_bars(
    stereo_frames: &[[f32; 2]],
    beatgrid: &BeatgridEstimate,
    sample_rate: u32,
) -> (Vec<BarAcousticPoint>, u32, u32) {
    if stereo_frames.is_empty() {
        return (Vec::new(), 0, 0);
    }

    let sr = sample_rate.max(8000) as f64;
    let bpm = (beatgrid.bpm as f64).clamp(60.0, 200.0);
    let bar_samples = ((4.0 * 60.0 * sr) / bpm).round().max(1024.0) as usize;

    let mut sub_lp_1 = MonoBiquad::butterworth_lp(180.0, sr);
    let mut sub_lp_2 = MonoBiquad::butterworth_lp(180.0, sr);

    let mut voc_mid_hp = MonoBiquad::butterworth_hp(280.0, sr);
    let mut voc_mid_lp = MonoBiquad::butterworth_lp(4200.0, sr);
    let mut voc_side_hp = MonoBiquad::butterworth_hp(280.0, sr);
    let mut voc_side_lp = MonoBiquad::butterworth_lp(4200.0, sr);

    let alpha_fast_voc = 1.0 - (-1.0 / (0.0020 * sr)).exp();
    let alpha_slow_voc = 1.0 - (-1.0 / (0.0450 * sr)).exp();
    let alpha_fast_full = 1.0 - (-1.0 / (0.0015 * sr)).exp();
    let alpha_slow_full = 1.0 - (-1.0 / (0.0350 * sr)).exp();

    let mut fast_voc = 0.0_f64;
    let mut slow_voc = 0.0_f64;
    let mut fast_full = 0.0_f64;
    let mut slow_full = 0.0_f64;

    let anchor = (beatgrid.first_beat_sample as usize).min(stereo_frames.len());
    let mut bars = Vec::with_capacity(stereo_frames.len().div_ceil(bar_samples) + 1);
    let mut start = if anchor > bar_samples / 2 { 0 } else { 0 };
    // Run filters from sample 0 so filter states are warm across bar boundaries
    let mut bar_idx = 0_u32;

    while start < stereo_frames.len() {
        let end = if bar_idx == 0 && anchor > bar_samples / 2 {
            anchor.min(stereo_frames.len())
        } else {
            (start + bar_samples).min(stereo_frames.len())
        };
        let chunk = &stereo_frames[start..end];
        let n = chunk.len().max(1) as f64;

        let mut total_sq = 0.0_f64;
        let mut sub_sq = 0.0_f64;
        let mut voc_mid_sq = 0.0_f64;
        let mut voc_side_sq = 0.0_f64;
        let mut trans_accum = 0.0_f64;
        let mut voc_sust_accum = 0.0_f64;

        for f in chunk {
            let l = f[0] as f64;
            let r = f[1] as f64;
            let mid = 0.5 * (l + r);
            let side = 0.5 * (l - r);
            total_sq += 0.5 * (l * l + r * r);

            let sub = sub_lp_2.process(sub_lp_1.process(mid));
            sub_sq += sub * sub;

            let vm = voc_mid_lp.process(voc_mid_hp.process(mid));
            let vs = voc_side_lp.process(voc_side_hp.process(side));
            voc_mid_sq += vm * vm;
            voc_side_sq += vs * vs;

            let av = vm.abs();
            fast_voc += alpha_fast_voc * (av - fast_voc);
            slow_voc += alpha_slow_voc * (av - slow_voc);
            let voc_spike = ((fast_voc / (slow_voc + 1e-6)) - 1.35).clamp(0.0, 2.0) / 2.0;
            voc_sust_accum += 1.0 - 0.85 * voc_spike;

            let af = 0.5 * (l.abs() + r.abs());
            fast_full += alpha_fast_full * (af - fast_full);
            slow_full += alpha_slow_full * (af - slow_full);
            let onset = ((fast_full - slow_full).max(0.0)) / (slow_full + 0.015);
            trans_accum += onset.min(2.5);
        }

        let total_rms = (total_sq / n).sqrt();
        let rms_db = (20.0 * total_rms.max(1e-5).log10()).clamp(-90.0, 0.0) as f32;
        let sub_rms = (sub_sq / n).sqrt();
        let sub_bass_energy = (sub_rms * 2.6).clamp(0.0, 1.0) as f32;

        let voc_mid_rms = (voc_mid_sq / n).sqrt();
        let voc_side_rms = (voc_side_sq / n).sqrt();
        let mid_band_ratio = (voc_mid_rms / (total_rms + 1e-6)).clamp(0.0, 1.0);
        let center_dom = (voc_mid_rms / (voc_mid_rms + 1.4 * voc_side_rms + 1e-6)).clamp(0.0, 1.0);
        let sust_ratio = (voc_sust_accum / n).clamp(0.0, 1.0);
        let audibility = if total_rms < 0.005 { 0.0 } else { 1.0 };
        let vocal_presence = (audibility * mid_band_ratio * center_dom * sust_ratio * 0.92)
            .clamp(0.0, 1.0) as f32;

        let percussive_energy = ((trans_accum / n) * 2.2).clamp(0.0, 1.0) as f32;

        bars.push(BarAcousticPoint {
            bar_index: bar_idx,
            start_sample: start,
            end_sample: end,
            rms_db,
            sub_bass_energy,
            vocal_presence,
            percussive_energy,
        });

        start = end;
        bar_idx += 1;
    }

    let n_bars = bars.len();
    // Optimal Mix-In Bar: cleanest early 4..16 bar groove entry with low vocal_presence and beat pulse
    let early_limit = (n_bars / 2).max(1).min(n_bars);
    let mut best_in = 0_u32;
    let mut best_in_score = f32::NEG_INFINITY;
    for i in 0..early_limit {
        let win_end = (i + 4).min(n_bars);
        let win = &bars[i..win_end];
        let avg_voc = win.iter().map(|b| b.vocal_presence).sum::<f32>() / (win.len() as f32);
        let avg_perc = win.iter().map(|b| b.percussive_energy).sum::<f32>() / (win.len() as f32);
        let avg_rms = win.iter().map(|b| b.rms_db).sum::<f32>() / (win.len() as f32);
        if avg_rms < -55.0 {
            continue;
        }
        let phrase_bonus = if i % 4 == 0 { 0.12 } else { 0.0 };
        let score = (1.0 - avg_voc) * 0.65 + avg_perc * 0.35 + phrase_bonus;
        if score > best_in_score {
            best_in_score = score;
            best_in = i as u32;
        }
    }

    // Optimal Mix-Out Bar: cleanest late phrase boundary where vocals drop out or breakdown/outro begins
    let late_start = (n_bars / 2).min(n_bars.saturating_sub(1));
    let mut best_out = late_start as u32;
    let mut best_out_score = f32::NEG_INFINITY;
    for i in late_start..n_bars {
        let win_end = (i + 4).min(n_bars);
        let win = &bars[i..win_end];
        let avg_voc = win.iter().map(|b| b.vocal_presence).sum::<f32>() / (win.len() as f32);
        let avg_rms = win.iter().map(|b| b.rms_db).sum::<f32>() / (win.len() as f32);
        let audible = if avg_rms > -50.0 { 0.25 } else { -0.4 };
        let phrase_bonus = if i % 4 == 0 { 0.15 } else { 0.0 };
        let score = (1.0 - avg_voc) * 0.70 + audible + phrase_bonus;
        if score > best_out_score {
            best_out_score = score;
            best_out = i as u32;
        }
    }

    (bars, best_in, best_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_4_level_mipmap_pyramid_and_beatgrid_detection() {
        let sr = 48_000_u32;
        let total_frames = (sr as usize) * 8; // 8 seconds
        let target_bpm = 128.0_f32;
        let frames_per_beat = (60.0 * (sr as f32) / target_bpm).round() as usize;

        // Synthesize 128 BPM kick pulses (60 Hz decaying sine) + 6 kHz hi-hat ticks
        let mut pcm = vec![[0.0_f32; 2]; total_frames];
        for (i, slot) in pcm.iter_mut().enumerate() {
            let in_beat = i % frames_per_beat;
            let t_beat = (in_beat as f32) / (sr as f32);
            let kick = (-t_beat * 28.0).exp() * (2.0 * std::f32::consts::PI * 65.0 * t_beat).sin();
            let hat_pos = (i + frames_per_beat / 2) % frames_per_beat;
            let t_hat = (hat_pos as f32) / (sr as f32);
            let hat = 0.25 * (-t_hat * 90.0).exp() * (2.0 * std::f32::consts::PI * 6500.0 * t_hat).sin();
            let s = (0.8 * kick + hat).clamp(-1.0, 1.0);
            *slot = [s, s];
        }

        let pyr = generate_waveform_pyramid(&pcm, sr);
        assert_eq!(pyr.levels[0].samples_per_texel, 128);
        assert_eq!(pyr.levels[1].samples_per_texel, 512);
        assert_eq!(pyr.levels[2].samples_per_texel, 4096);
        assert_eq!(pyr.levels[3].samples_per_texel, 32768);

        assert_eq!(pyr.levels[0].texel_count, total_frames.div_ceil(128));
        assert_eq!(pyr.levels[1].texel_count, total_frames.div_ceil(512));
        assert_eq!(pyr.levels[2].texel_count, total_frames.div_ceil(4096));
        assert_eq!(pyr.levels[3].texel_count, total_frames.div_ceil(32768));

        assert_eq!(
            pyr.levels[0].packed_f32.len(),
            pyr.levels[0].texel_count * FLOATS_PER_TEXEL
        );
        assert_eq!(
            pyr.levels[0].rgba16f_spectral.len(),
            pyr.levels[0].texel_count * 4
        );

        assert!(
            (pyr.beatgrid.bpm - 128.0).abs() <= 2.0,
            "Expected 126..130 BPM, detected {} BPM",
            pyr.beatgrid.bpm
        );
        assert!(!pyr.phrases.is_empty());
        assert_eq!(pyr.phrases.first().unwrap().start_sample, 0);
        assert_eq!(pyr.phrases.last().unwrap().end_sample, total_frames as u64);
    }

    #[test]
    fn test_subharmonic_bpm_immunity_and_real_phrase_detection() {
        let sr = 48_000_u32;
        let duration_sec = 48_usize;
        let total_frames = (sr as usize) * duration_sec;
        let target_bpm = 128.0_f32;
        let frames_per_beat = (60.0 * (sr as f32) / target_bpm).round() as usize;

        // Build structured arrangement with Intro (0-8s), Drop (8-24s), Breakdown (24-32s),
        // Drop (32-42s), Outro (42-48s) AND subtle 3-beat accent to test 3:2 sub-harmonic immunity.
        let mut pcm = vec![[0.0_f32; 2]; total_frames];
        for (i, slot) in pcm.iter_mut().enumerate() {
            let sec = i as f32 / sr as f32;
            let beat_idx = i / frames_per_beat;
            let in_beat = i % frames_per_beat;
            let t_beat = (in_beat as f32) / (sr as f32);

            let section_gain = if sec < 8.0 {
                0.28
            } else if sec < 24.0 {
                0.95
            } else if sec < 32.0 {
                0.22
            } else if sec < 42.0 {
                0.95
            } else {
                0.25
            };
            let bass_present = (8.0..24.0).contains(&sec) || (32.0..42.0).contains(&sec);
            let accent = if beat_idx % 3 == 0 { 1.15 } else { 0.88 };
            let kick = if bass_present {
                accent * (-t_beat * 26.0).exp() * (2.0 * std::f32::consts::PI * 62.0 * t_beat).sin()
            } else {
                0.0
            };
            let pad = section_gain * 0.35 * (2.0 * std::f32::consts::PI * 440.0 * sec).sin();
            let s = (0.72 * kick + pad).clamp(-0.98, 0.98);
            *slot = [s, s];
        }

        let pyr = generate_waveform_pyramid(&pcm, sr);
        assert!(
            (126.0..=130.0).contains(&pyr.beatgrid.bpm),
            "Must detect 126..130 BPM without 85/64 BPM sub-harmonic trap, got {}",
            pyr.beatgrid.bpm
        );
        let labels: Vec<&str> = pyr.phrases.iter().map(|p| p.label.as_str()).collect();
        assert!(labels.contains(&"Intro"), "Expected Intro phrase in {labels:?}");
        assert!(labels.contains(&"Drop"), "Expected Drop phrase in {labels:?}");
        assert!(labels.contains(&"Breakdown"), "Expected Breakdown phrase in {labels:?}");
        assert!(labels.contains(&"Outro"), "Expected Outro phrase in {labels:?}");
    }

    #[test]
    fn test_bar_acoustic_vocal_presence_vs_kick_intro() {
        let sr = 48_000_u32;
        let bpm = 120.0_f32; // exact 2.0 s per 4-beat bar -> 96,000 samples/bar
        let bar_samples = (sr as usize) * 2;
        let frames_per_beat = (sr as usize) / 2;
        let total_frames = bar_samples * 8; // 8 bars (16 s)

        let mut pcm = vec![[0.0_f32; 2]; total_frames];
        for (i, slot) in pcm.iter_mut().enumerate() {
            let t = (i as f32) / (sr as f32);
            let bar = i / bar_samples;
            if bar < 4 {
                // Bars 0..3: Kick-only drum intro (65 Hz decaying kick)
                let tb = ((i % frames_per_beat) as f32) / (sr as f32);
                let kick = 0.75 * (-tb * 28.0).exp() * (2.0 * std::f32::consts::PI * 65.0 * tb).sin();
                *slot = [kick, kick];
            } else {
                // Bars 4..7: Center 1.2 kHz vocal vibrato
                let vib = 0.75 + 0.25 * (2.0 * std::f32::consts::PI * 5.2 * t).sin();
                let voc = 0.55 * vib * (2.0 * std::f32::consts::PI * 1200.0 * t).sin();
                *slot = [voc, voc];
            }
        }

        let bg = BeatgridEstimate {
            bpm,
            first_beat_sample: 0,
            confidence: 1.0,
        };
        let (bars, mix_in, mix_out) = analyze_acoustic_bars(&pcm, &bg, sr);
        assert_eq!(bars.len(), 8);

        let kick_voc = bars[1].vocal_presence;
        let center_voc = bars[5].vocal_presence;
        assert!(
            kick_voc < 0.20,
            "Kick-only drum intro bar must score vocal_presence < 0.20, got {kick_voc}"
        );
        assert!(
            center_voc > 0.45,
            "1.2 kHz center vocal vibrato bar must score vocal_presence > 0.45, got {center_voc}"
        );
        assert!(
            bars[1].sub_bass_energy > bars[5].sub_bass_energy,
            "Kick bar sub_bass_energy ({}) should exceed vocal bar ({})",
            bars[1].sub_bass_energy,
            bars[5].sub_bass_energy
        );
        assert!(mix_in < 4, "Optimal mix-in should prefer low-vocal kick intro, got bar {mix_in}");
        assert!(mix_out >= 4);
    }
}
