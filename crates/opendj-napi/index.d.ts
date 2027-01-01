// SPDX-License-Identifier: MIT OR Apache-2.0

export type DeckId = 'A' | 'B' | 'C' | 'D' | 'deck_a' | 'deck_b' | 'deck_c' | 'deck_d';
export type TransportState =
  | 'stopped_at_cue'
  | 'cue_preview_hold'
  | 'playing_latched'
  | 'paused_away'
  | 'stutter_hold'
  | 'cup_armed'
  | 'vinyl_braking'
  | 'vinyl_spinup';

export type CrossfaderCurve =
  | 'scratch_fast_cut'
  | 'linear'
  | 'constant_power3d_b'
  | 'constant_power_3db'
  | 'smooth_blend4_5d_b'
  | 'smooth_blend_4_5db';

export type QuantizeMode = 'global' | 'on' | 'off';
export type SyncMode = 'off' | 'tempo' | 'beat' | 'phrase';
export type TrackEndWarning = 'none' | 'amber30s' | 'red10s';

export interface JsEngineConfig {
  sampleRate?: number;
  bufferFrames?: number;
  preferHardwareAudio?: boolean;
  requireExplicitApprove?: boolean;
}

export interface JsAudioDeviceInfo {
  name: string;
  isDefault: boolean;
  minSampleRate: number;
  maxSampleRate: number;
  channels: number;
}

export interface JsTrackMetadata {
  trackId: number;
  filePath: string;
  title: string;
  artist: string;
  sampleRate: number;
  originalSampleRate: number;
  totalFrames: number;
  durationSec: number;
  originalBpm: number;
  firstBeatSample: number;
  integratedLufs: number;
  autogainTrimDb: number;
  samplePeakDbfs: number;
}

export interface JsWaveformMipmapLevel {
  level: number;
  samplesPerTexel: number;
  texelCount: number;
  /** Packed [min_amp, max_amp, low_rms, mid_rms, high_rms, peak_env] per texel */
  packedF32: Float32Array;
  /** Packed RGBA16F [low_rms, mid_rms, high_rms, peak_env] IEEE-754 f16 bits */
  rgba16fSpectral: Uint16Array;
}

export interface JsPhraseSegment {
  label: string;
  startSample: number;
  endSample: number;
}

export interface JsBarAcousticPoint {
  barIndex: number;
  startSample: number;
  endSample: number;
  rmsDb: number;
  subBassEnergy: number;
  vocalPresence: number;
  percussiveEnergy: number;
}

export type ChoreographyTarget =
  | 'fader'
  | 'eq_low_db'
  | 'eq_mid_db'
  | 'eq_high_db'
  | 'filter'
  | 'stem_drums'
  | 'stem_bass'
  | 'stem_vocals'
  | 'stem_other'
  | 'dub_echo_send';

export interface JsCustomKeyframe {
  beatOffset: number;
  value: number;
  curve?: string;
}

export interface JsCustomLaneEnvelope {
  deck: string;
  target: ChoreographyTarget | string;
  keyframes: JsCustomKeyframe[];
}

export interface JsTransitionAnalysis {
  fromDeck: string;
  toDeck: string;
  vocalClashScore: number;
  vocalClashBars: number[];
  bassClashScore: number;
  recommendedOutBar: number;
  recommendedInBar: number;
  recommendedKeyShiftSemitones: number;
  tempoDeltaBpm: number;
  recommendAutoCarve: boolean;
  rationale: string;
  choreographyLanes: JsCustomLaneEnvelope[];
}

export interface JsMasterVisualAnalysis {
  phaseCorrelation: number;
  spectrumDb: Float32Array;
  vectorscopePairs: Float32Array;
}

export interface JsRecordingSummary {
  filePath: string;
  sampleRate: number;
  totalFrames: number;
  durationSec: number;
  dataBytes: number;
}

export interface JsLoadedTrack {
  metadata: JsTrackMetadata;
  mipmaps: JsWaveformMipmapLevel[];
  detectedBpm: number;
  firstBeatSample: number;
  beatgridConfidence: number;
  phrases: JsPhraseSegment[];
  acousticBars: JsBarAcousticPoint[];
  optimalMixInBar: number;
  optimalMixOutBar: number;
}

export type EngineCommand =
  | { type: 'play_toggle'; deck: DeckId; shift_override?: boolean }
  | { type: 'cue_down'; deck: DeckId; shift_override?: boolean }
  | { type: 'cue_up'; deck: DeckId }
  | { type: 'stutter_cue_down'; deck: DeckId }
  | { type: 'cup_down'; deck: DeckId; shift_override?: boolean }
  | { type: 'cup_up'; deck: DeckId }
  | { type: 'set_vinyl_mode'; deck: DeckId; enabled: boolean; brake_ms?: number; spinup_ms?: number }
  | { type: 'seek_sample'; deck: DeckId; sample: number; shift_override?: boolean }
  | { type: 'scrub_start'; deck: DeckId; slip_override?: boolean }
  | { type: 'scrub_move'; deck: DeckId; velocity: number }
  | { type: 'scrub_end'; deck: DeckId }
  | { type: 'set_slip_mode'; deck: DeckId; enabled: boolean }
  | { type: 'censor_down'; deck: DeckId }
  | { type: 'censor_up'; deck: DeckId }
  | { type: 'set_pitch_ratio'; deck: DeckId; ratio: number; from_hardware?: boolean }
  | { type: 'set_key_lock'; deck: DeckId; enabled: boolean }
  | { type: 'set_semitone_shift'; deck: DeckId; semitones: number }
  | { type: 'set_deck_quantize'; deck: DeckId; mode: QuantizeMode }
  | { type: 'set_global_quantize'; enabled: boolean; grid_beats?: number }
  | { type: 'set_sync_mode'; deck: DeckId; mode: SyncMode }
  | { type: 'set_master_deck'; deck: DeckId }
  | { type: 'auto_loop'; deck: DeckId; beats: number }
  | { type: 'exit_loop'; deck: DeckId }
  | { type: 'loop_scale'; deck: DeckId; factor: number }
  | { type: 'loop_move'; deck: DeckId; beats: number }
  | { type: 'set_loop_bounds'; deck: DeckId; loop_in: number; loop_out: number }
  | { type: 'save_loop_slot'; deck: DeckId; slot: number; loop_in: number; loop_out: number; auto_engage: boolean }
  | { type: 'toggle_saved_loop_auto_engage'; deck: DeckId; slot: number; auto_engage: boolean }
  | { type: 'trigger_saved_loop'; deck: DeckId; slot: number }
  | { type: 'slip_roll_down'; deck: DeckId; beats: number }
  | { type: 'slip_roll_up'; deck: DeckId }
  | { type: 'beatjump'; deck: DeckId; beats: number }
  | { type: 'trigger_hot_cue'; deck: DeckId; index: number; shift_clear?: boolean }
  | { type: 'clear_hot_cue'; deck: DeckId; index: number }
  | { type: 'instant_doubles'; source_deck: DeckId; target_deck: DeckId }
  | { type: 'set_channel_fader'; deck: DeckId; value: number; from_hardware?: boolean }
  | { type: 'set_trim_db'; deck: DeckId; db: number }
  | { type: 'set_eq_db'; deck: DeckId; low_db: number; mid_db: number; high_db: number }
  | { type: 'set_eq_band_db'; deck: DeckId; band: 'low' | 'mid' | 'high'; db: number; from_hardware?: boolean }
  | { type: 'set_eq_kills'; deck: DeckId; low_kill: boolean; mid_kill: boolean; high_kill: boolean }
  | { type: 'set_eq_crossovers'; deck: DeckId; low_mid_hz: number; mid_high_hz: number }
  | { type: 'set_filter_norm'; deck: DeckId; norm: number; from_hardware?: boolean }
  | { type: 'set_pfl_cue'; deck: DeckId; enabled: boolean }
  | { type: 'set_crossfader_side'; deck: DeckId; side: 'side_a' | 'side_b' | 'thru' }
  | { type: 'set_on_air_lock'; deck: DeckId; enabled: boolean }
  | { type: 'set_stem_gain'; deck: DeckId; stem: 'drums' | 'bass' | 'vocals' | 'other'; gain: number; from_hardware?: boolean }
  | { type: 'set_dub_echo_send'; deck: DeckId; send: number }
  | { type: 'set_auto_carve'; enabled: boolean; vocalDuckDb?: number; bassDuckDb?: number; vocal_duck_db?: number; bass_duck_db?: number }
  | { type: 'set_crossfader_position'; position: number; from_hardware?: boolean }
  | { type: 'set_crossfader_curve'; curve: string; lag_mm?: number }
  | { type: 'set_crossfader_hamster'; enabled: boolean }
  | { type: 'set_split_cue'; enabled: boolean; master_trim?: number; pfl_trim?: number; cue_master_mix?: number }
  | { type: 'set_master_level'; level: number; ceiling_dbtp?: number }
  | { type: 'abort_automation'; tx_num_id: number }
  | { type: 'set_overdub_params'; deck: DeckId; slot: number; gain: number; muted: boolean }
  | { type: 'clear_overdub'; deck: DeckId; slot: number }
  | { type: 'clear_all_overdubs'; deck: DeckId }
  | { type: 'panic_override' };

export interface JsOverdubSlotInfo {
  slot: number;
  loaded: boolean;
  label: string;
  instrument: string;
  start_sec: number;
  duration_sec: number;
  gain: number;
  muted: boolean;
  active_now: boolean;
}

export declare class OpenDjEngine {
  constructor(config?: JsEngineConfig);
  static enumerateAudioDevices(): JsAudioDeviceInfo[];
  listAudioDevices(): JsAudioDeviceInfo[];
  loadTrack(deckId: DeckId, filePath: string, shiftOverride?: boolean): Promise<JsLoadedTrack>;
  loadDeckOverdub(
    deckId: DeckId,
    slot: number,
    filePath: string,
    startSec: number,
    gain?: number,
    label?: string,
    instrument?: string
  ): void;
  loadTrackDiscreteStems(
    deckId: DeckId,
    drumsPath: string,
    bassPath: string,
    vocalsPath: string,
    otherPath: string,
    shiftOverride?: boolean
  ): Promise<JsLoadedTrack>;
  analyzeDeckTransition(
    fromDeck: string,
    toDeck: string,
    overlapBars: number,
    camelotFrom?: string,
    camelotTo?: string
  ): JsTransitionAnalysis;
  stageCustomChoreography(
    anchorDeck: string,
    anchorBar: number,
    durationBars: number,
    summary: string,
    lanes: JsCustomLaneEnvelope[]
  ): string;
  submitTransitionPlan(planJson: string): boolean;
  dispatchCommand(cmd: EngineCommand | string): void;
  dispatchCommandsBatch(cmds: EngineCommand[] | string): number;
  stageTransaction(tx: Record<string, unknown> | string): Record<string, unknown>;
  approveTransaction(txId: string): void;
  abortTransaction(txId: string): void;
  setRequireExplicitApprove(requireApprove: boolean): void;
  setAudioBackendMode(mode: string): string;
  pollVisualAnalysis(): JsMasterVisualAnalysis;
  startRecording(filePath: string): void;
  stopRecording(): JsRecordingSummary;
  readonly isRecording: boolean;
  readonly recordedSeconds: number;
  readonly activeSampleRate: number;
  readonly backendError: string | null;
  pollTelemetryBuffer(): Float64Array;
  getSnapshot(includeVisual?: boolean): Record<string, unknown>;
}
