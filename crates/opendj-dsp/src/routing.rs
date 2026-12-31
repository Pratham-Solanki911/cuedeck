// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::FRAC_1_SQRT_2;
use serde::{Deserialize, Serialize};

/// Split-Cue Mono Matrix & Headphone Cue/Master Routing (`critic_audit.md` #4).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SplitCueMatrix {
    /// When enabled, routes Master Mono (`(L+R) * -3 dB`) to Physical Left and
    /// PFL Cue Mono (`(L+R) * -3 dB`) to Physical Right for single-jack TRS DJ splitter cables.
    pub split_cue_enabled: bool,
    /// Linear trim on Master mono / stereo output (`0.0..=2.0`, default `1.0`).
    pub master_trim: f32,
    /// Linear trim on Headphone PFL Cue output (`0.0..=2.0`, default `1.0`).
    pub pfl_trim: f32,
    /// Headphone Cue/Master blend when not in Split-Cue (`0.0` = 100% PFL Cue, `1.0` = 100% Master).
    pub cue_master_mix: f32,
}

impl Default for SplitCueMatrix {
    fn default() -> Self {
        Self {
            split_cue_enabled: false,
            master_trim: 1.0,
            pfl_trim: 1.0,
            cue_master_mix: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RoutedOutputPair {
    /// Signal sent to the physical primary stereo DAC `[Left, Right]`.
    pub physical_out: [f64; 2],
    /// Dedicated stereo headphone bus (for multi-channel 4-out club interfaces).
    pub headphone_bus: [f64; 2],
}

impl SplitCueMatrix {
    /// Routes 64-bit Master bus and 64-bit summed PFL Cue bus to physical & headphone outputs.
    #[inline]
    pub fn route(&self, master_lr: [f64; 2], pfl_cue_lr: [f64; 2]) -> RoutedOutputPair {
        let m_trim = (self.master_trim as f64).clamp(0.0, 2.0);
        let p_trim = (self.pfl_trim as f64).clamp(0.0, 2.0);
        let mix = (self.cue_master_mix as f64).clamp(0.0, 1.0);

        let headphone_bus = [
            (pfl_cue_lr[0] * (1.0 - mix) + master_lr[0] * mix) * p_trim,
            (pfl_cue_lr[1] * (1.0 - mix) + master_lr[1] * mix) * p_trim,
        ];

        let physical_out = if self.split_cue_enabled {
            // Sum Master and PFL independently to mono with -3.01 dB pan-law (1 / sqrt(2))
            let master_mono = (master_lr[0] + master_lr[1]) * FRAC_1_SQRT_2 * m_trim;
            let pfl_mono = (pfl_cue_lr[0] + pfl_cue_lr[1]) * FRAC_1_SQRT_2 * p_trim;
            [master_mono, pfl_mono]
        } else {
            [master_lr[0] * m_trim, master_lr[1] * m_trim]
        };

        RoutedOutputPair {
            physical_out,
            headphone_bus,
        }
    }
}
