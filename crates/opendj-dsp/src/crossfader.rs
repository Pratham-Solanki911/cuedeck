// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f32::consts::FRAC_PI_2;
use serde::{Deserialize, Serialize};

/// Reference turntablist crossfader physical travel in millimeters (`50.0 mm`, so `1.0 mm` = exact `2.0%` travel).
pub const CROSSFADER_TRAVEL_MM: f32 = 50.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CrossfaderCurve {
    /// Turntablist fast cut: reaches 0 dB (1.0) within 2% travel at default 1.0 mm lag (`lag_mm: 0.5..=5.0`).
    ScratchFastCut,
    /// Linear voltage blend (-6.02 dB center).
    Linear,
    /// Constant-power sine/cosine blend (-3.01 dB center).
    ConstantPower3dB,
    /// Club smooth blend (-4.5 dB center).
    SmoothBlend4_5dB,
}

impl Default for CrossfaderCurve {
    fn default() -> Self {
        Self::ConstantPower3dB
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CrossfaderSide {
    SideA,
    SideB,
    Thru,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CrossfaderState {
    /// Crossfader position in `[-1.0, +1.0]` (`-1.0` = Left / A, `+1.0` = Right / B).
    pub position: f32,
    pub curve: CrossfaderCurve,
    /// Physical cut-in deadzone/ramp lag in millimeters (`0.5..=5.0`, default `1.0 mm` = `2.0%` travel).
    pub lag_mm: f32,
    /// Swaps Side A and Side B polarity instantaneously.
    pub hamster_reverse: bool,
}

impl Default for CrossfaderState {
    fn default() -> Self {
        Self {
            position: 0.0,
            curve: CrossfaderCurve::ConstantPower3dB,
            lag_mm: 1.0,
            hamster_reverse: false,
        }
    }
}

impl CrossfaderState {
    #[inline]
    pub fn set_position(&mut self, pos: f32) {
        self.position = pos.clamp(-1.0, 1.0);
    }

    #[inline]
    pub fn set_lag_mm(&mut self, lag_mm: f32) {
        self.lag_mm = lag_mm.clamp(0.5, 5.0);
    }

    /// Evaluates `(gain_a, gain_b)` in `[0.0, 1.0]` for Side A and Side B.
    #[inline]
    pub fn gains(&self) -> (f32, f32) {
        let pos = self.position.clamp(-1.0, 1.0);
        let effective_pos = if self.hamster_reverse { -pos } else { pos };
        // Normalized travel x in [0.0, 1.0]
        let x = (effective_pos + 1.0) * 0.5;

        match self.curve {
            CrossfaderCurve::ScratchFastCut => {
                // Normalized cut-in span in [0.01, 0.10]; at default lag_mm = 1.0 mm, cut_span = 0.02 (2.0% travel).
                let cut_span = (self.lag_mm.clamp(0.5, 5.0) / CROSSFADER_TRAVEL_MM).clamp(0.01, 0.10);
                let dead = cut_span * 0.25;
                let ramp = (cut_span - dead).max(1e-4);

                let gain_b = if x <= dead {
                    0.0
                } else if x >= cut_span {
                    1.0
                } else {
                    let u = (x - dead) / ramp;
                    // Smoothstep S-ramp reaching exact 1.0 (0 dB) at x == cut_span (<= 2% travel at lag_mm <= 1.0)
                    u * u * (3.0 - 2.0 * u)
                };

                let inv_x = 1.0 - x;
                let gain_a = if inv_x <= dead {
                    0.0
                } else if inv_x >= cut_span {
                    1.0
                } else {
                    let u = (inv_x - dead) / ramp;
                    u * u * (3.0 - 2.0 * u)
                };

                (gain_a, gain_b)
            }
            CrossfaderCurve::Linear => (1.0 - x, x),
            CrossfaderCurve::ConstantPower3dB => {
                let angle = x * FRAC_PI_2;
                (angle.cos(), angle.sin())
            }
            CrossfaderCurve::SmoothBlend4_5dB => {
                let angle = x * FRAC_PI_2;
                // At center x=0.5: cos(pi/4)^1.5 = 2^(-0.75) = 0.59460356 (-4.515 dB)
                (angle.cos().powf(1.5), angle.sin().powf(1.5))
            }
        }
    }

    #[inline]
    pub fn weight_for_side(&self, side: CrossfaderSide) -> f32 {
        let (ga, gb) = self.gains();
        match side {
            CrossfaderSide::SideA => ga,
            CrossfaderSide::SideB => gb,
            CrossfaderSide::Thru => 1.0,
        }
    }
}
