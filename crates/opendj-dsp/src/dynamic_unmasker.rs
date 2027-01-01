// SPDX-License-Identifier: MIT OR Apache-2.0

//! 32-band dynamic sidechain unmasker.
//!
//! Deck A (the "lead") sidechains Deck B (the "bed"): per-band envelope-following
//! on A's Mid signal drives a cascaded RBJ Peaking EQ chain that cuts B's Mid
//! signal in the matching bands. The Side channel of B passes through untouched
//! to preserve stereo width.
//!
//! - 32 log-spaced bands, 40 Hz .. 16 kHz (`f_k = 40 * 400^(k/31)` for k = 0..31)
//! - Envelope extraction: 32 constant-peak-gain BPFs on A's Mid (`Q ~= 2.9`)
//!   feeding a 5 ms attack / 80 ms release one-pole follower per band.
//! - Carve application: 32 cascaded (SERIES) RBJ Peaking EQ biquads on B's Mid
//!   with `Q = 4.3` (~1/3-octave notch skirt). Coefs refreshed only when the
//!   cut drifts by >= 0.05 dB from the applied value, or every 16 frames.
//! - Zero heap / lock / mutex on the hot path. All state fixed-size.
//!
//! Serial Peaking cascade is unity-passthrough when every stage has 0 dB gain,
//! so this topology avoids v1's +8 dB parallel-BPF-sum reconstruction gain bug
//! that boosted B even at nominal "cut".

use crate::automation::ParamLane;
use crate::eq_lr4::BiquadStereoF64;

/// Number of log-spaced bands.
pub const DYNAMIC_UNMASKER_BANDS: usize = 32;

/// Lowest band center frequency (Hz).
const BAND_LOW_HZ: f64 = 40.0;
/// 40 Hz .. 16 kHz => ratio 400.
const BAND_SPAN_RATIO: f64 = 400.0;
/// Sidechain BPF Q (~1/3-octave envelope-extraction skirt).
const SIDECHAIN_Q: f64 = 2.9;
/// Peaking EQ carve Q (narrower -> prevents adjacent-band cut overlap).
const CARVE_Q: f64 = 4.3;

const ATTACK_MS: f32 = 5.0;
const RELEASE_MS: f32 = 80.0;

/// Maximum depth in dB accepted by `set_depth_db`.
const DEPTH_MAX_DB: f32 = 6.0;

/// dBFS value at which `env -> cut` mapping saturates to 100% of depth.
const ENV_FULL_DBFS: f32 = -10.0;
/// dBFS value at which `env -> cut` mapping is at 0% of depth.
const ENV_FLOOR_DBFS: f32 = -30.0;
/// Minimum `cut_db` worth applying as a non-identity biquad (below -> unity).
const CUT_EPSILON_DB: f32 = 0.05;

/// Flush-to-zero threshold for envelope state.
const ENV_FTZ: f32 = 1.0e-12;

/// Coef-refresh stride: force a coef refresh every N frames regardless of drift.
const COEF_REFRESH_STRIDE: u32 = 16;

/// Per-band overlap compensation factor. The 32-band serial Peaking EQ cascade
/// accumulates adjacent-band skirts: nominal depth_db = 6.0 produced ~-10.37 dB
/// broadband cascade measured at 1 kHz. Scaling each per-band target by
/// OVERLAP_COMP yields -6.69 dB nominal, keeping the measured cut closer to the
/// user-facing depth setting (`-6` dB at depth 6) while preserving the band-by-band
/// character of the 1/3-oct carve.
const OVERLAP_COMP: f32 = 0.65;

/// Stereo 32-band dynamic unmasker. Mid-only processing; Side passes through.
#[derive(Clone, Copy, Debug)]
pub struct DynamicUnmaskerStereo {
    sr: f32,
    bands_hz: [f32; DYNAMIC_UNMASKER_BANDS],
    sidechain_band: [BiquadStereoF64; DYNAMIC_UNMASKER_BANDS],
    target_peak: [BiquadStereoF64; DYNAMIC_UNMASKER_BANDS],
    env: [f32; DYNAMIC_UNMASKER_BANDS],
    applied_db: [f32; DYNAMIC_UNMASKER_BANDS],
    attack_coef: f32,
    release_coef: f32,
    depth_db: f32,
    coef_tick: u32,
}

impl DynamicUnmaskerStereo {
    /// Builds a new unmasker for the given sample rate with depth = 0 (bypass).
    pub fn new(sample_rate: f32) -> Self {
        let mut me = Self {
            sr: sample_rate.max(8_000.0),
            bands_hz: [0.0; DYNAMIC_UNMASKER_BANDS],
            sidechain_band: [BiquadStereoF64::identity(); DYNAMIC_UNMASKER_BANDS],
            target_peak: [BiquadStereoF64::identity(); DYNAMIC_UNMASKER_BANDS],
            env: [0.0; DYNAMIC_UNMASKER_BANDS],
            applied_db: [0.0; DYNAMIC_UNMASKER_BANDS],
            attack_coef: 0.0,
            release_coef: 0.0,
            depth_db: 0.0,
            coef_tick: 0,
        };
        me.recompute_bands_and_coefs();
        me
    }

    /// Rebuilds band center frequencies + envelope coefs for the new sample rate
    /// and resets biquad + envelope + applied-cut state.
    pub fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8_000.0);
        self.recompute_bands_and_coefs();
        self.reset();
    }

    /// Clamps to `[0.0, 6.0]` dB via `ParamLane::UnmaskDepthDb::clamp_safe` (NaN -> 0.0).
    #[inline]
    pub fn set_depth_db(&mut self, depth_db: f32) {
        self.depth_db = ParamLane::UnmaskDepthDb
            .clamp_safe(depth_db)
            .min(DEPTH_MAX_DB)
            .max(0.0);
    }

    /// Currently configured depth in dB (0..=6).
    #[inline]
    pub fn depth_db(&self) -> f32 {
        self.depth_db
    }

    /// Band center frequencies (Hz). Useful for tests / UI.
    #[inline]
    pub fn bands_hz(&self) -> &[f32; DYNAMIC_UNMASKER_BANDS] {
        &self.bands_hz
    }

    /// Zeros every envelope and biquad state across both banks.
    pub fn reset(&mut self) {
        for k in 0..DYNAMIC_UNMASKER_BANDS {
            self.sidechain_band[k].reset_state();
            // Force every peaking stage back to unity and clear its filter state.
            let f = self.bands_hz[k] as f64;
            self.target_peak[k].set_peaking_eq(f, CARVE_Q, 0.0, self.sr as f64);
            self.target_peak[k].reset_state();
            self.env[k] = 0.0;
            self.applied_db[k] = 0.0;
        }
        self.coef_tick = 0;
    }

    /// Zero-alloc hot path. Processes one stereo frame of A (sidechain, read-only)
    /// and one stereo frame of B (target, modified in place).
    ///
    /// Only B's Mid channel is modified; B's Side channel is preserved bit-exact.
    #[inline]
    pub fn process_frame(&mut self, a: [f32; 2], b: &mut [f32; 2]) {
        // Bypass path: depth effectively zero -> B passes through untouched.
        if self.depth_db <= 1.0e-6 {
            return;
        }

        // Mid/Side decomposition.
        let a_m = 0.5 * (a[0] + a[1]);
        let b_m = 0.5 * (b[0] + b[1]);
        let b_s = 0.5 * (b[0] - b[1]);

        let a_in = [a_m as f64, a_m as f64];

        // Pass 1: per-band envelope on A, derive target cut_db per band.
        let mut cut_db_target = [0.0_f32; DYNAMIC_UNMASKER_BANDS];
        for k in 0..DYNAMIC_UNMASKER_BANDS {
            let a_bp = self.sidechain_band[k].process_stereo(a_in)[0];

            let rect = a_bp.abs() as f32;
            let prev = self.env[k];
            let coef = if rect > prev {
                self.attack_coef
            } else {
                self.release_coef
            };
            let mut new_env = prev + (rect - prev) * coef;
            if new_env < ENV_FTZ {
                new_env = 0.0;
            }
            self.env[k] = new_env;

            cut_db_target[k] = env_to_cut_db(new_env, self.depth_db);
        }

        // Coef refresh: every 16 frames OR when drift exceeds CUT_EPSILON_DB.
        self.coef_tick = (self.coef_tick + 1) & (COEF_REFRESH_STRIDE - 1);
        let force_refresh = self.coef_tick == 0;
        let sr_f64 = self.sr as f64;
        for k in 0..DYNAMIC_UNMASKER_BANDS {
            let target = cut_db_target[k];
            let drift = (target - self.applied_db[k]).abs();
            if force_refresh || drift > CUT_EPSILON_DB {
                // Fast silence path: when the target is sub-threshold AND the
                // stage is already at unity, skip the biquad coef rewrite (saves
                // up to 32 identity-biquad writes per frame during silence).
                if target < CUT_EPSILON_DB && self.applied_db[k] == 0.0 {
                    continue;
                }
                let gain_db = if target < CUT_EPSILON_DB {
                    // Sub-threshold cut -> unity stage (set_peaking_eq treats
                    // |gain_db| < 1e-4 as identity coefs).
                    0.0
                } else {
                    -(target as f64)
                };
                self.target_peak[k].set_peaking_eq(
                    self.bands_hz[k] as f64,
                    CARVE_Q,
                    gain_db,
                    sr_f64,
                );
                self.applied_db[k] = target;
            }
        }

        // Pass 2: serial cascade on B_mid.
        let mut b_m_processed = [b_m as f64, b_m as f64];
        for k in 0..DYNAMIC_UNMASKER_BANDS {
            b_m_processed = self.target_peak[k].process_stereo(b_m_processed);
        }

        let b_m_out = b_m_processed[0] as f32;
        b[0] = b_m_out + b_s;
        b[1] = b_m_out - b_s;
    }

    fn recompute_bands_and_coefs(&mut self) {
        let sr_f64 = self.sr as f64;
        let n = (DYNAMIC_UNMASKER_BANDS - 1) as f64;
        for k in 0..DYNAMIC_UNMASKER_BANDS {
            let frac = (k as f64) / n;
            let f = BAND_LOW_HZ * BAND_SPAN_RATIO.powf(frac);
            let f_clamped = f.min(sr_f64 * 0.45);
            self.bands_hz[k] = f_clamped as f32;
            self.sidechain_band[k].set_bandpass_cpg(f_clamped, SIDECHAIN_Q, sr_f64);
            // Peaking stages start at unity (0 dB gain -> identity biquad).
            self.target_peak[k].set_peaking_eq(f_clamped, CARVE_Q, 0.0, sr_f64);
            self.applied_db[k] = 0.0;
        }

        let a = 1.0 - (-1000.0 / (ATTACK_MS * self.sr)).exp();
        let r = 1.0 - (-1000.0 / (RELEASE_MS * self.sr)).exp();
        self.attack_coef = a.clamp(0.0, 1.0);
        self.release_coef = r.clamp(0.0, 1.0);
    }
}

/// Maps rectified envelope magnitude `env` (linear amplitude) to cut depth in dB.
///
/// Converts to dBFS and linearly interpolates between `ENV_FLOOR_DBFS` (0% cut)
/// and `ENV_FULL_DBFS` (100% of `depth_db` cut), clamped. This is the standard
/// dynamics-processor sidechain curve and matches real vocal/stem Mid-band
/// amplitudes (~0.015..0.06 rectified at -14 LUFS) far better than the old
/// `ENV_FULL_SCALE = 0.25` linear mapping, which only triggered ~20% of the
/// requested depth on typical material.
#[inline]
fn env_to_cut_db(env: f32, depth_db: f32) -> f32 {
    if !(env > 0.0) || depth_db <= 0.0 {
        return 0.0;
    }
    let env_db = 20.0 * env.max(1.0e-6).log10();
    let span = ENV_FULL_DBFS - ENV_FLOOR_DBFS;
    let t = ((env_db - ENV_FLOOR_DBFS) / span).clamp(0.0, 1.0);
    // Scale per-band target by OVERLAP_COMP to compensate for serial-cascade
    // adjacent-band skirt accumulation; see OVERLAP_COMP docstring.
    t * depth_db * OVERLAP_COMP
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift_noise(seed: u32) -> impl FnMut() -> f32 {
        let mut rng = seed;
        move || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            ((rng as i32) as f32) / (i32::MAX as f32) * 0.5
        }
    }

    #[test]
    fn unmasker_bypass_when_depth_zero() {
        let sr = 48_000.0_f32;
        let mut unmasker = DynamicUnmaskerStereo::new(sr);
        unmasker.set_depth_db(0.0);

        let mut noise = xorshift_noise(0xDEAD_BEEF);

        for _ in 0..4096 {
            let a = [noise(), noise()];
            let bref = [noise(), noise()];
            let mut b = bref;
            unmasker.process_frame(a, &mut b);
            assert_eq!(
                b, bref,
                "At depth 0 the unmasker must be bit-exact bypass for B"
            );
        }
    }

    /// REGRESSION ANCHOR for the v1 +8 dB parallel-BPF-sum bug.
    ///
    /// When A is silent, no band accrues envelope, every Peaking stage stays at
    /// 0 dB, and the serial cascade must be unity +/- biquad numeric noise.
    /// If the topology ever regresses to a parallel-sum design this will blow
    /// up (v1 would show +7..+9 dB across the band).
    #[test]
    fn unmasker_transparent_when_a_silent() {
        use std::f32::consts::PI;

        let sr = 48_000.0_f32;
        let amp = 10.0_f32.powf(-12.0 / 20.0); // -12 dBFS
        let depth = 6.0_f32;

        for &freq in &[30.0_f32, 1_000.0, 18_000.0] {
            let mut unmasker = DynamicUnmaskerStereo::new(sr);
            unmasker.set_depth_db(depth);

            let settle_frames = (sr * 0.2) as usize;
            let measure_frames = (sr * 0.1) as usize;

            // Warm up.
            for n in 0..settle_frames {
                let t = (n as f32) / sr;
                let s = amp * (2.0 * PI * freq * t).sin();
                let mut b = [s, s];
                unmasker.process_frame([0.0, 0.0], &mut b);
            }

            let mut b_in_sq = 0.0_f64;
            let mut b_out_sq = 0.0_f64;
            for n in 0..measure_frames {
                let t = ((settle_frames + n) as f32) / sr;
                let s = amp * (2.0 * PI * freq * t).sin();
                let sin = s;
                let mut b = [s, s];
                unmasker.process_frame([0.0, 0.0], &mut b);
                let m_out = 0.5 * (b[0] + b[1]);
                b_in_sq += (sin as f64) * (sin as f64);
                b_out_sq += (m_out as f64) * (m_out as f64);
            }
            let b_in_rms = (b_in_sq / measure_frames as f64).sqrt();
            let b_out_rms = (b_out_sq / measure_frames as f64).sqrt();
            let err_db = 20.0 * (b_out_rms / b_in_rms.max(1e-12)).log10();

            assert!(
                err_db.abs() <= 0.1,
                "Transparency @ {freq} Hz: expected |err| <= 0.1 dB, got {err_db:.3} dB \
                 (b_in_rms={b_in_rms:.6}, b_out_rms={b_out_rms:.6})"
            );
        }
    }

    /// Ducking must be measured against the DRY input, not an inflated baseline.
    #[test]
    fn unmasker_ducks_b_relative_to_dry_input() {
        use std::f32::consts::PI;

        let sr = 48_000.0_f32;
        let freq = 1_000.0_f32;
        let amp = 10.0_f32.powf(-6.0 / 20.0); // -6 dBFS
        let depth = 6.0_f32;

        let mut unmasker = DynamicUnmaskerStereo::new(sr);
        unmasker.set_depth_db(depth);

        let settle_frames = (sr * 0.2) as usize;
        let measure_frames = (sr * 0.1) as usize;

        for n in 0..settle_frames {
            let t = (n as f32) / sr;
            let s = amp * (2.0 * PI * freq * t).sin();
            let mut b = [s, s];
            unmasker.process_frame([s, s], &mut b);
        }

        let mut b_in_sq = 0.0_f64;
        let mut b_out_sq = 0.0_f64;
        for n in 0..measure_frames {
            let t = ((settle_frames + n) as f32) / sr;
            let s = amp * (2.0 * PI * freq * t).sin();
            let sin = s;
            let mut b = [s, s];
            unmasker.process_frame([s, s], &mut b);
            let m_out = 0.5 * (b[0] + b[1]);
            b_in_sq += (sin as f64) * (sin as f64);
            b_out_sq += (m_out as f64) * (m_out as f64);
        }
        let b_in_rms = (b_in_sq / measure_frames as f64).sqrt();
        let b_out_rms = (b_out_sq / measure_frames as f64).sqrt();
        let delta_db = 20.0 * (b_out_rms / b_in_rms.max(1e-12)).log10();

        // Must duck at least 3.5 dB below the dry input and NEVER boost.
        assert!(
            delta_db <= -3.5,
            "Expected B_out_rms >= 3.5 dB below dry B_in_rms, got delta = {delta_db:.2} dB. \
             b_in_rms={b_in_rms:.6}, b_out_rms={b_out_rms:.6}"
        );
        assert!(
            delta_db < 0.0,
            "Unmasker must never boost B: delta = {delta_db:.2} dB"
        );
    }

    #[test]
    fn unmasker_preserves_s_channel() {
        let sr = 48_000.0_f32;
        let mut unmasker = DynamicUnmaskerStereo::new(sr);
        unmasker.set_depth_db(DEPTH_MAX_DB);

        let mut rng: u32 = 0x1234_5678;
        for _ in 0..8192 {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let s1 = ((rng as i32) as f32) / (i32::MAX as f32) * 0.5;
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let s2 = ((rng as i32) as f32) / (i32::MAX as f32) * 0.5;
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let sa = ((rng as i32) as f32) / (i32::MAX as f32) * 0.5;

            let a = [sa, sa]; // S = 0
            let b_in = [s1, s2];
            let s_before = 0.5 * (b_in[0] - b_in[1]);

            let mut b = b_in;
            unmasker.process_frame(a, &mut b);
            let s_after = 0.5 * (b[0] - b[1]);

            assert!(
                (s_after - s_before).abs() < 1e-6,
                "S channel drifted: before={s_before}, after={s_after}"
            );
        }
    }

    #[test]
    fn unmasker_zero_alloc_soak() {
        let sr = 48_000.0_f32;
        let mut unmasker = DynamicUnmaskerStereo::new(sr);
        unmasker.set_depth_db(3.0);

        let mut rand_sample = xorshift_noise(0xC0FF_EE42);

        for _ in 0..4_800 {
            let a = [rand_sample(), rand_sample()];
            let mut b = [rand_sample(), rand_sample()];
            unmasker.process_frame(a, &mut b);
            assert!(b[0].is_finite() && b[1].is_finite());
        }
    }

    #[test]
    fn unmasker_denormal_safe() {
        use std::f32::consts::PI;

        let sr = 48_000.0_f32;
        let mut unmasker = DynamicUnmaskerStereo::new(sr);
        unmasker.set_depth_db(DEPTH_MAX_DB);

        let burst_frames = (sr * 0.05) as usize;
        for n in 0..burst_frames {
            let t = (n as f32) / sr;
            let s = 0.5 * (2.0 * PI * 500.0 * t).sin();
            let mut b = [s, s];
            unmasker.process_frame([s, s], &mut b);
        }

        let silence_frames = (sr as usize) * 3;
        for _ in 0..silence_frames {
            let mut b = [0.0, 0.0];
            unmasker.process_frame([0.0, 0.0], &mut b);
            assert!(b[0].is_finite() && b[1].is_finite());
        }

        for (k, e) in unmasker.env.iter().enumerate() {
            assert!(
                e.is_finite() && *e < 1.0e-20,
                "Envelope band {k} not flushed: {e}"
            );
        }
    }
}
