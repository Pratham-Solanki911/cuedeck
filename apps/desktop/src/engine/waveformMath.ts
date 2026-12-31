import { MipmapLevelSamples } from '../bridge/types';

export const MIN_WAVEFORM_ZOOM = 0.25; // 32.0s window
export const MAX_WAVEFORM_ZOOM = 16.0; // 0.5s window
export const BASE_WINDOW_SECONDS_AT_1X = 8.0;

export function clampWaveformZoom(zoom: number): number {
  if (!Number.isFinite(zoom)) return 1.0;
  return Math.max(MIN_WAVEFORM_ZOOM, Math.min(MAX_WAVEFORM_ZOOM, zoom));
}

export function getSamplesPerPixel(
  zoom: number,
  viewportWidthPx: number,
  sampleRate: number,
): number {
  const z = clampWaveformZoom(zoom);
  const visibleSeconds = BASE_WINDOW_SECONDS_AT_1X / z;
  const safeWidth = Math.max(1, viewportWidthPx);
  return (visibleSeconds * sampleRate) / safeWidth;
}

export function getPixelsPerSecond(zoom: number, viewportWidthPx: number): number {
  const z = clampWaveformZoom(zoom);
  const visibleSeconds = BASE_WINDOW_SECONDS_AT_1X / z;
  return Math.max(1, viewportWidthPx) / visibleSeconds;
}

export function sampleAtCursorX(
  cursorX: number,
  anchorSample: number,
  zoom: number,
  viewportWidthPx: number,
  sampleRate: number,
  playheadAnchorRatio = 0.25,
): number {
  const anchorX = playheadAnchorRatio * viewportWidthPx;
  const samplesPerPx = getSamplesPerPixel(zoom, viewportWidthPx, sampleRate);
  return anchorSample + (cursorX - anchorX) * samplesPerPx;
}

export function pixelXForSample(
  sample: number,
  anchorSample: number,
  zoom: number,
  viewportWidthPx: number,
  sampleRate: number,
  playheadAnchorRatio = 0.25,
): number {
  const anchorX = playheadAnchorRatio * viewportWidthPx;
  const samplesPerPx = getSamplesPerPixel(zoom, viewportWidthPx, sampleRate);
  return anchorX + (sample - anchorSample) / samplesPerPx;
}

/**
 * Focal-Point Scroll-Wheel Zoom:
 * Preserves the exact audio sample underneath `cursorX` before and after changing zoom.
 */
export function computeFocalAnchoredZoom(params: {
  currentZoom: number;
  targetZoom: number;
  currentAnchorSample: number;
  cursorX: number;
  viewportWidthPx: number;
  sampleRate: number;
  playheadAnchorRatio?: number;
}): { zoom: number; anchorSample: number; preservedSampleAtCursor: number } {
  const ratio = params.playheadAnchorRatio ?? 0.25;
  const oldZoom = clampWaveformZoom(params.currentZoom);
  const newZoom = clampWaveformZoom(params.targetZoom);

  const hoverSample = sampleAtCursorX(
    params.cursorX,
    params.currentAnchorSample,
    oldZoom,
    params.viewportWidthPx,
    params.sampleRate,
    ratio,
  );

  const anchorX = ratio * params.viewportWidthPx;
  const newSamplesPerPx = getSamplesPerPixel(newZoom, params.viewportWidthPx, params.sampleRate);
  const newAnchorSample = hoverSample - (params.cursorX - anchorX) * newSamplesPerPx;

  return {
    zoom: newZoom,
    anchorSample: newAnchorSample,
    preservedSampleAtCursor: hoverSample,
  };
}

/**
 * Selects optimal 4-level mipmap pyramid LOD (`128 | 512 | 4096 | 32768` samples/texel)
 * to avoid aliasing while keeping texel fetch density near 1-2 texels/pixel.
 */
export function selectMipmapLevel(samplesPerPixel: number): MipmapLevelSamples {
  if (samplesPerPixel < 260) return 128;
  if (samplesPerPixel < 1600) return 512;
  if (samplesPerPixel < 12000) return 4096;
  return 32768;
}

/**
 * 5ms one-pole low-pass filter for Vinyl / Slip pointer scrub velocity clamped to [-8.0x, +8.0x].
 */
export function stepScrubVelocityLpf(
  prevVelocity: number,
  dxPixels: number,
  dtSeconds: number,
  pxPerSecond: number,
): number {
  const safeDt = Math.max(0.0005, dtSeconds);
  const rawRatio = -dxPixels / (safeDt * Math.max(1, pxPerSecond));
  const alpha = 1 - Math.exp(-safeDt / 0.005);
  const filtered = alpha * rawRatio + (1 - alpha) * prevVelocity;
  return Math.max(-8.0, Math.min(8.0, filtered));
}

/**
 * 180ms exponential platter flick decay after releasing Vinyl scrub above 1.5x speed.
 */
export function computeFlickInertiaVelocity(
  releaseVelocity: number,
  nominalVelocity: number,
  elapsedMs: number,
): number {
  if (Math.abs(releaseVelocity) <= 1.5) {
    return nominalVelocity;
  }
  const decay = Math.exp(-Math.max(0, elapsedMs) / 180);
  return nominalVelocity + (releaseVelocity - nominalVelocity) * decay;
}

/**
 * Shifts Camelot Key string (e.g. '8A' -> +1 semitone -> '3A') around the Circle of Fifths.
 */
export function shiftCamelotKey(baseCamelot: string, semitones: number): string {
  const match = /^(\d{1,2})([AB])$/i.exec(baseCamelot.trim());
  if (!match) return baseCamelot;
  const num = parseInt(match[1], 10);
  const mode = match[2].toUpperCase();
  const fifthSteps = (((num - 1 + semitones * 7) % 12) + 12) % 12;
  return `${fifthSteps + 1}${mode}`;
}
