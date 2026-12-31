import { ThemeMode } from '../bridge/types';

export interface RgbaTuple {
  r: number;
  g: number;
  b: number;
  a: number;
}

export interface WaveformGpuPalette {
  surfaceWell: RgbaTuple;
  borderHairline: RgbaTuple;
  beatTick: RgbaTuple;
  downbeatTick: RgbaTuple;
  waveLow: RgbaTuple;
  waveMid: RgbaTuple;
  waveHigh: RgbaTuple;
  accentCue: RgbaTuple;
  accentPlay: RgbaTuple;
  accentSlip: RgbaTuple;
  accentGhost: RgbaTuple;
  loopFill: RgbaTuple;
}

/**
 * Exact linear sRGB tuples matched to Calibrated Warm-Obsidian Dark Studio OKLCH tokens
 * (--surface-void: oklch(0.12 0.006 60)).
 */
export const THEME_GPU_PALETTES: Record<ThemeMode, WaveformGpuPalette> = {
  dark: {
    // --surface-void: oklch(0.12 0.006 60)
    surfaceWell: { r: 0.036, g: 0.033, b: 0.030, a: 1.0 },
    // --border-hairline: oklch(0.25 0.009 60)
    borderHairline: { r: 0.145, g: 0.136, b: 0.128, a: 1.0 },
    beatTick: { r: 0.22, g: 0.20, b: 0.18, a: 0.55 },
    downbeatTick: { r: 0.48, g: 0.44, b: 0.40, a: 0.85 },
    // --wave-low: oklch(0.62 0.195 32)
    waveLow: { r: 0.86, g: 0.31, b: 0.16, a: 0.95 },
    // --wave-mid: oklch(0.77 0.145 85)
    waveMid: { r: 0.89, g: 0.69, b: 0.24, a: 0.90 },
    // --wave-high: oklch(0.87 0.090 225)
    waveHigh: { r: 0.62, g: 0.84, b: 0.96, a: 0.92 },
    // --accent-cue: oklch(0.74 0.175 62)
    accentCue: { r: 0.96, g: 0.62, b: 0.11, a: 1.0 },
    // --accent-play: oklch(0.76 0.165 148)
    accentPlay: { r: 0.20, g: 0.82, b: 0.45, a: 1.0 },
    // --accent-slip: oklch(0.68 0.195 32)
    accentSlip: { r: 0.94, g: 0.35, b: 0.18, a: 1.0 },
    // --accent-ai-ghost: oklch(0.74 0.135 300)
    accentGhost: { r: 0.72, g: 0.52, b: 0.92, a: 0.90 },
    loopFill: { r: 0.20, g: 0.82, b: 0.45, a: 0.16 },
  },
};
