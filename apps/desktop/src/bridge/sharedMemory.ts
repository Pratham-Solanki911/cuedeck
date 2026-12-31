import { DeckId } from './types';

/**
 * Lock-free SharedArrayBuffer layout shared between Engine Bridge and 120 FPS WebGPU Renderer.
 * Total 64 Float64 slots (512 bytes) + HumanOverrideBitmask Int32 slot.
 */
export const TELEMETRY_FLOAT64_SLOTS = 64;
export const TELEMETRY_BYTE_LENGTH = TELEMETRY_FLOAT64_SLOTS * Float64Array.BYTES_PER_ELEMENT;

export const DECK_INDEX: Record<DeckId, number> = {
  A: 0,
  B: 1,
  C: 2,
  D: 3,
};

/** Per-deck stride = 10 Float64 slots (indices 0..39 for Decks A..D) */
export const DECK_STRIDE = 10;
export const SLOT_PLAYHEAD_SAMPLE = 0;
export const SLOT_SLIP_SAMPLE = 1;
export const SLOT_EFFECTIVE_BPM = 2;
export const SLOT_PITCH_RATIO = 3;
export const SLOT_PEAK_L = 4;
export const SLOT_PEAK_R = 5;
export const SLOT_RMS_L = 6;
export const SLOT_RMS_R = 7;
export const SLOT_AUDIBLE_WEIGHT = 8;
export const SLOT_PHASE_OFFSET_MS = 9;

/** Global slots (indices 40..63) */
export const GLOBAL_MASTER_BPM = 40;
export const GLOBAL_LUFS_INTEGRATED = 41;
export const GLOBAL_DBTP = 42;
export const GLOBAL_PHASE_CORRELATION = 43;
export const GLOBAL_XRUN_COUNT = 44;
export const GLOBAL_HUMAN_OVERRIDE_MASK = 45;
export const GLOBAL_BEAT_PHASE_AB_MS = 46;
export const GLOBAL_SAMPLE_CLOCK = 47;
export const GLOBAL_SAMPLE_RATE = 48;
export const GLOBAL_BUFFER_FRAMES = 49;
export const GLOBAL_CALLBACKS_EXECUTED = 50;
export const GLOBAL_CALLBACK_P50_US = 51;
export const GLOBAL_CALLBACK_P99_US = 52;
export const GLOBAL_CALLBACK_MAX_US = 53;
export const GLOBAL_LUFS_MOMENTARY = 54;
export const GLOBAL_LUFS_SHORT_TERM = 55;
export const GLOBAL_BACKEND_CODE = 56;
export const GLOBAL_NATIVE_ACTIVE = 57;
export const GLOBAL_ON_AIR_LOCK_MASK = 58;
export const GLOBAL_GHOST_STATUS_CODE = 59;

/** HumanOverrideBitmask bit flags for instant <2.67ms lane takeover */
export const OVERRIDE_LANE_DECK_A_FADER = 1 << 0;
export const OVERRIDE_LANE_DECK_B_FADER = 1 << 1;
export const OVERRIDE_LANE_DECK_A_LOW = 1 << 2;
export const OVERRIDE_LANE_DECK_A_MID = 1 << 3;
export const OVERRIDE_LANE_DECK_A_HIGH = 1 << 4;
export const OVERRIDE_LANE_DECK_B_LOW = 1 << 5;
export const OVERRIDE_LANE_DECK_B_MID = 1 << 6;
export const OVERRIDE_LANE_DECK_B_HIGH = 1 << 7;
export const OVERRIDE_LANE_CROSSFADER = 1 << 8;
export const OVERRIDE_LANE_DECK_A_FILTER = 1 << 9;
export const OVERRIDE_LANE_DECK_B_FILTER = 1 << 10;
export const OVERRIDE_ALL_MANUAL_PANIC = 0x1ff;

export function allocateSharedOrArrayBuffer(byteLength: number): SharedArrayBuffer | ArrayBuffer {
  if (typeof SharedArrayBuffer !== 'undefined') {
    try {
      return new SharedArrayBuffer(byteLength);
    } catch {
      return new ArrayBuffer(byteLength);
    }
  }
  return new ArrayBuffer(byteLength);
}

export class SharedTelemetryView {
  public readonly rawBuffer: SharedArrayBuffer | ArrayBuffer;
  public readonly f64: Float64Array;
  public readonly isShared: boolean;

  constructor(existing?: SharedArrayBuffer | ArrayBuffer) {
    this.rawBuffer = existing ?? allocateSharedOrArrayBuffer(TELEMETRY_BYTE_LENGTH);
    this.f64 = new Float64Array(this.rawBuffer);
    this.isShared =
      typeof SharedArrayBuffer !== 'undefined' && this.rawBuffer instanceof SharedArrayBuffer;
  }

  public writeDeckTelemetry(
    deck: DeckId,
    playheadSample: number,
    slipSample: number,
    effectiveBpm: number,
    pitchRatio: number,
    peakL: number,
    peakR: number,
    rmsL: number,
    rmsR: number,
    audibleWeight: number,
    phaseOffsetMs: number,
  ): void {
    const base = DECK_INDEX[deck] * DECK_STRIDE;
    this.f64[base + SLOT_PLAYHEAD_SAMPLE] = playheadSample;
    this.f64[base + SLOT_SLIP_SAMPLE] = slipSample;
    this.f64[base + SLOT_EFFECTIVE_BPM] = effectiveBpm;
    this.f64[base + SLOT_PITCH_RATIO] = pitchRatio;
    this.f64[base + SLOT_PEAK_L] = peakL;
    this.f64[base + SLOT_PEAK_R] = peakR;
    this.f64[base + SLOT_RMS_L] = rmsL;
    this.f64[base + SLOT_RMS_R] = rmsR;
    this.f64[base + SLOT_AUDIBLE_WEIGHT] = audibleWeight;
    this.f64[base + SLOT_PHASE_OFFSET_MS] = phaseOffsetMs;
  }

  public writeGlobalTelemetry(params: {
    masterBpm: number;
    lufsIntegrated: number;
    dbtp: number;
    phaseCorrelation: number;
    xrunCount: number;
    humanOverrideMask: number;
    beatPhaseAbMs: number;
  }): void {
    this.f64[GLOBAL_MASTER_BPM] = params.masterBpm;
    this.f64[GLOBAL_LUFS_INTEGRATED] = params.lufsIntegrated;
    this.f64[GLOBAL_DBTP] = params.dbtp;
    this.f64[GLOBAL_PHASE_CORRELATION] = params.phaseCorrelation;
    this.f64[GLOBAL_XRUN_COUNT] = params.xrunCount;
    this.f64[GLOBAL_HUMAN_OVERRIDE_MASK] = params.humanOverrideMask;
    this.f64[GLOBAL_BEAT_PHASE_AB_MS] = params.beatPhaseAbMs;
  }

  public writeHardwareTelemetry(params: {
    sampleClock: number;
    sampleRate: number;
    bufferFrames: number;
    callbacksExecuted: number;
    p50Us: number;
    p99Us: number;
    maxUs: number;
    lufsMomentary: number;
    lufsShortTerm: number;
    backendCode: number;
    nativeActive: boolean;
    onAirLockMask: number;
    ghostStatusCode: number;
  }): void {
    this.f64[GLOBAL_SAMPLE_CLOCK] = params.sampleClock;
    this.f64[GLOBAL_SAMPLE_RATE] = params.sampleRate;
    this.f64[GLOBAL_BUFFER_FRAMES] = params.bufferFrames;
    this.f64[GLOBAL_CALLBACKS_EXECUTED] = params.callbacksExecuted;
    this.f64[GLOBAL_CALLBACK_P50_US] = params.p50Us;
    this.f64[GLOBAL_CALLBACK_P99_US] = params.p99Us;
    this.f64[GLOBAL_CALLBACK_MAX_US] = params.maxUs;
    this.f64[GLOBAL_LUFS_MOMENTARY] = params.lufsMomentary;
    this.f64[GLOBAL_LUFS_SHORT_TERM] = params.lufsShortTerm;
    this.f64[GLOBAL_BACKEND_CODE] = params.backendCode;
    this.f64[GLOBAL_NATIVE_ACTIVE] = params.nativeActive ? 1 : 0;
    this.f64[GLOBAL_ON_AIR_LOCK_MASK] = params.onAirLockMask;
    this.f64[GLOBAL_GHOST_STATUS_CODE] = params.ghostStatusCode;
  }

  public syncFromSnapshot(snapshot: ArrayLike<number>): void {
    const len = Math.min(this.f64.length, snapshot.length);
    for (let i = 0; i < len; i++) {
      this.f64[i] = snapshot[i] ?? 0;
    }
  }

  public readHumanOverrideMask(): number {
    return Math.trunc(this.f64[GLOBAL_HUMAN_OVERRIDE_MASK] || 0);
  }

  public readDeckPlayhead(deck: DeckId): number {
    return this.f64[DECK_INDEX[deck] * DECK_STRIDE + SLOT_PLAYHEAD_SAMPLE] || 0;
  }

  public readDeckSlipPlayhead(deck: DeckId): number {
    return this.f64[DECK_INDEX[deck] * DECK_STRIDE + SLOT_SLIP_SAMPLE] || 0;
  }
}
