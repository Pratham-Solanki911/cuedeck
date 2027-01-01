import {
  AudioDriverMode,
  AutoCarveState,
  AutoMixState,
  ChoreographyLane,
  CrossfaderCurve,
  DeckId,
  DeckQuantizeMode,
  GhostCurvePoint,
  GhostTransitionState,
  LiveEngineTelemetryPacket,
  McpAuditEntry,
  McpCapabilityConfig,
  MixVibeId,
  NativeBackendMode,
  OverdubSlotTelemetry,
  OverdubVramMode,
  PadMode,
  PitchRangePct,
  PlanVerifiedTransitionResult,
  QuantizeGrid,
  StemId,
  SyncMode,
  ThemeMode,
  TrackMetadata,
  TransportState,
  ViewId,
} from '../bridge/types';

export function detectDefaultDriverMode(platformOverride?: string): AudioDriverMode {
  const plat =
    platformOverride ??
    (typeof navigator !== 'undefined' ? navigator.platform || '' : '');
  if (/darwin|mac/i.test(plat)) return 'CoreAudio (macOS)';
  if (/linux/i.test(plat)) return 'PipeWire / ALSA';
  return 'WASAPI Shared';
}

export function formatVerifiedTransitionLabel(technique?: string): string {
  switch (technique) {
    case 'lr24_eq_swap':
      return 'Silk Band Swap';
    case 'varispeed_ramp':
      return 'Tempo Glide';
    case 'half_double_pivot':
      return 'Half-Time Pivot';
    case 'drum_reset_bar':
      return 'Drum Breakdown';
    case 'pedal_drone':
      return 'Harmonic Drone Bridge';
    case 'riser_freeze_colddrop':
      return 'Riser & Cold Drop';
    default:
      return 'Studio Blend';
  }
}

export function getVibeTransitionWindowSec(vibe: MixVibeId, trackDurSec: number): number {
  const base =
    vibe === 'party_drop'
      ? 9
      : vibe === 'chill_radio'
        ? 22
        : vibe === 'vocal_mashup'
          ? 18
          : 16;
  return Math.min(base, Math.max(4, Math.round(Math.max(12, trackDurSec) * 0.35)));
}
import { engineBridge } from '../bridge/engineClient';
import {
  OVERRIDE_ALL_MANUAL_PANIC,
  OVERRIDE_LANE_CROSSFADER,
  OVERRIDE_LANE_DECK_A_FADER,
  OVERRIDE_LANE_DECK_A_FILTER,
  OVERRIDE_LANE_DECK_A_HIGH,
  OVERRIDE_LANE_DECK_A_LOW,
  OVERRIDE_LANE_DECK_A_MID,
  OVERRIDE_LANE_DECK_B_FADER,
  OVERRIDE_LANE_DECK_B_FILTER,
  OVERRIDE_LANE_DECK_B_HIGH,
  OVERRIDE_LANE_DECK_B_LOW,
  OVERRIDE_LANE_DECK_B_MID,
} from '../bridge/sharedMemory';
import { computeFocalAnchoredZoom, shiftCamelotKey } from './waveformMath';

function toRustDeck(deckId: DeckId): 'deck_a' | 'deck_b' | 'deck_c' | 'deck_d' {
  switch (deckId) {
    case 'A':
      return 'deck_a';
    case 'B':
      return 'deck_b';
    case 'C':
      return 'deck_c';
    case 'D':
      return 'deck_d';
  }
}

function quantizeGridToBeats(grid: QuantizeGrid): number {
  switch (grid) {
    case '1/16':
      return 0.0625;
    case '1/8':
      return 0.125;
    case '1/4':
      return 0.25;
    case '1/2':
      return 0.5;
    case '1':
      return 1.0;
    case '4':
      return 4.0;
  }
}

function mapDeckQuantizeToRust(mode: DeckQuantizeMode): 'global' | 'on' | 'off' {
  if (mode === 'ON') return 'on';
  if (mode === 'OFF') return 'off';
  return 'global';
}

function mapSyncModeToRust(mode: SyncMode): 'tempo' | 'beat' | 'phrase' {
  if (mode === 'Tempo') return 'tempo';
  if (mode === 'Phrase') return 'phrase';
  return 'beat';
}

function mapCrossfaderCurveToRust(
  curve: CrossfaderCurve,
): 'scratch_fast_cut' | 'linear' | 'constant_power3d_b' | 'smooth_blend4_5d_b' {
  switch (curve) {
    case 'scratch_1mm':
      return 'scratch_fast_cut';
    case 'linear':
      return 'linear';
    case 'const_3db':
      return 'constant_power3d_b';
    case 'smooth_4_5db':
      return 'smooth_blend4_5d_b';
  }
}

function dbfsToMeterNorm(dbfs: number): number {
  if (!Number.isFinite(dbfs) || dbfs <= -72) return 0;
  return Math.max(0, Math.min(1.08, (dbfs + 48) / 48));
}

export const SOFT_TAKEOVER_THRESHOLD_PCT = 0.15;
export const ON_AIR_AUDIBLE_LOCK_THRESHOLD = 0.05;

export interface StemChannelState {
  muted: boolean;
  soloed: boolean;
}

export interface DeckState {
  id: DeckId;
  track: TrackMetadata | null;
  transportState: TransportState;
  playheadSample: number;
  slipPlayheadSample: number;
  /** Viewport focal anchor sample (tracks playheadSample + zoomOffsetSamples) */
  zoomOffsetSamples: number;
  waveformZoom: number;
  cueSample: number;
  /** CDJ Hold-Cue + Tap-Play interlock state */
  cueButtonHeld: boolean;
  cdjPlayInterlockLatched: boolean;
  pitchRangePct: PitchRangePct;
  /** Software tempo offset in percent (e.g. +1.50 means +1.50%) */
  pitchPctSw: number;
  /** Physical/UI fader thumb position in percent */
  pitchPctHw: number;
  softTakeoverLocked: boolean;
  pickupFlashActive: boolean;
  syncEnabled: boolean;
  isMaster: boolean;
  slipMode: boolean;
  keylock: boolean;
  vinylMode: boolean;
  vinylBrakeDurationMs: number;
  vinylBrakeProgress: number;
  censorActive: boolean;
  pflCue: boolean;
  quantizeMode: DeckQuantizeMode;
  keyShiftSemitones: number;
  hotCues: Array<number | null>; // 4 slots in samples
  loopActive: boolean;
  loopBeats: number;
  loopInSample: number;
  loopOutSample: number;
  savedLoopAutoEngage: boolean;
  slipRollActive: boolean;
  padMode: PadMode;
  stems: Record<StemId, StemChannelState>;
  /** 100 = ready, 0..99 = progressive HTDemucs background separation ring */
  stemSeparationPct: number;
  warpAnchors: number[];
  gridOffsetMs: number;
  // Mixer channel strip parameters
  trimDb: number;
  eqHighDb: number;
  eqMidDb: number;
  eqLowDb: number;
  killHigh: boolean;
  killMid: boolean;
  killLow: boolean;
  filterBipolar: number; // -1.0 HPF .. 0.0 neutral .. +1.0 LPF
  dubEchoSend: number; // 0.0 .. 1.0 beat-synced Dub Echo send
  pitchBendDeltaPct: number; // temporary jog outer-rim pitch nudge
  channelFader: number; // 0.0 .. 1.0
  peakMeterL: number;
  peakMeterR: number;
  rmsMeterL: number;
  rmsMeterR: number;
  clipLatched: boolean;
  lockNotice: string | null;
  overdubs: OverdubSlotTelemetry[];
}

export type PreferencesTabId = 'audio' | 'controllers' | 'ai' | 'library';
export type PopoverId = 'none' | 'deck_A' | 'deck_B' | 'deck_C' | 'deck_D' | 'mixer_setup';

export interface BoothEngineState {
  activeView: ViewId;
  theme: ThemeMode;
  fourDeckMode: boolean;
  leftFocusDeck: 'A' | 'C';
  rightFocusDeck: 'B' | 'D';
  playheadAnchorRatio: 0.25 | 0.5;
  hudCollapsed: boolean;
  activePopover: PopoverId;
  masterDrawerOpen: boolean;
  quickCrateOpen: boolean;
  aiSpotlightOpen: boolean;
  preferencesOpen: boolean;
  preferencesTab: PreferencesTabId;
  lastRecordingPath: string | null;
  lastRecordingNotice: string | null;
  masterBpm: number;
  globalQuantize: boolean;
  quantizeGrid: QuantizeGrid;
  syncMode: SyncMode;
  onAirLockEnabled: boolean;
  recordingActive: boolean;
  recordingElapsedSec: number;
  crossfader: number; // -1.0 (Left) to +1.0 (Right)
  crossfaderCurve: CrossfaderCurve;
  hamsterReverse: boolean;
  masterLevelDb: number;
  cueMixBlend: number; // 0.0 Cue .. 1.0 Master
  splitCueMono: boolean;
  lowMidCrossoverHz: number;
  midHighCrossoverHz: number;
  audioDriverMode: AudioDriverMode;
  nativeEngineActive: boolean;
  nativeBackendMode: NativeBackendMode;
  sampleRateHz: number;
  bufferFrames: number;
  sampleClock: number;
  callbacksExecuted: number;
  callbackP50Us: number;
  callbackP99Us: number;
  callbackMaxUs: number;
  masterLufsIntegrated: number;
  masterLufsShortTerm: number;
  masterLufsMomentary: number;
  masterDbtp: number;
  phaseCorrelation: number;
  spectrumDb: number[] | null;
  vectorscopePairs: number[] | null;
  audioDevices: string[];
  xrunCount: number;
  gpuFrameTimeMs: number;
  gpuBackendLabel: string;
  timelinePlaying: boolean;
  crateSearchQuery: string;
  aiCommandQuery: string;
  selectedCrateTrackId: string | null;
  availableTracks: TrackMetadata[];
  autoMix: AutoMixState;
  ghostTransition: GhostTransitionState;
  manualOverrideActive: boolean;
  autoCarve: AutoCarveState;
  mcpCapabilities: McpCapabilityConfig;
  mcpAuditLog: McpAuditEntry[];
  preferredOverdubMode: OverdubVramMode;
  decks: Record<DeckId, DeckState>;
}

export function createEmptyDeck(id: DeckId): DeckState {
  return {
    id,
    track: null,
    transportState: 'UNLOADED',
    playheadSample: 0,
    slipPlayheadSample: 0,
    zoomOffsetSamples: 0,
    waveformZoom: 1.0,
    cueSample: 0,
    cueButtonHeld: false,
    cdjPlayInterlockLatched: false,
    pitchRangePct: 6,
    pitchPctSw: 0,
    pitchPctHw: 0,
    softTakeoverLocked: false,
    pickupFlashActive: false,
    syncEnabled: false,
    isMaster: id === 'A',
    slipMode: false,
    keylock: true,
    vinylMode: false,
    vinylBrakeDurationMs: 450,
    vinylBrakeProgress: 0,
    censorActive: false,
    pflCue: id === 'B',
    quantizeMode: 'Global',
    keyShiftSemitones: 0,
    hotCues: [0, null, null, null],
    loopActive: false,
    loopBeats: 4,
    loopInSample: 0,
    loopOutSample: 0,
    savedLoopAutoEngage: false,
    slipRollActive: false,
    padMode: 'stems',
    stems: {
      drums: { muted: false, soloed: false },
      bass: { muted: false, soloed: false },
      vocals: { muted: false, soloed: false },
      other: { muted: false, soloed: false },
    },
    stemSeparationPct: 100,
    warpAnchors: [],
    gridOffsetMs: 0,
    trimDb: 0,
    eqHighDb: 0,
    eqMidDb: 0,
    eqLowDb: 0,
    killHigh: false,
    killMid: false,
    killLow: false,
    filterBipolar: 0,
    dubEchoSend: 0,
    pitchBendDeltaPct: 0,
    channelFader: id === 'A' || id === 'B' ? 1.0 : 0.0,
    peakMeterL: 0,
    peakMeterR: 0,
    rmsMeterL: 0,
    rmsMeterR: 0,
    clipLatched: false,
    lockNotice: null,
    overdubs: [],
  };
}

export function computeCrossfaderGains(
  crossfader: number,
  curve: CrossfaderCurve,
  hamsterReverse: boolean,
): { leftGain: number; rightGain: number } {
  const clamped = Math.max(-1, Math.min(1, crossfader));
  const eff = hamsterReverse ? -clamped : clamped;
  const u = (eff + 1) * 0.5; // 0 = full Left, 1 = full Right

  switch (curve) {
    case 'scratch_1mm': {
      // Reaches 0 dB within 2% (1.0 mm on 50 mm fader) travel from either rail
      const cutWindow = 0.02;
      const leftGain = u <= 1 - cutWindow ? 1.0 : Math.max(0, (1 - u) / cutWindow);
      const rightGain = u >= cutWindow ? 1.0 : Math.max(0, u / cutWindow);
      return { leftGain, rightGain };
    }
    case 'linear':
      return { leftGain: 1 - u, rightGain: u };
    case 'const_3db':
      return {
        leftGain: Math.cos(u * Math.PI * 0.5),
        rightGain: Math.sin(u * Math.PI * 0.5),
      };
    case 'smooth_4_5db':
      return {
        leftGain: Math.pow(Math.cos(u * Math.PI * 0.5), 1.5),
        rightGain: Math.pow(Math.sin(u * Math.PI * 0.5), 1.5),
      };
  }
}

export function computeDeckAudibleWeight(state: BoothEngineState, deckId: DeckId): number {
  const deck = state.decks[deckId];
  const { leftGain, rightGain } = computeCrossfaderGains(
    state.crossfader,
    state.crossfaderCurve,
    state.hamsterReverse,
  );
  const sideGain = deckId === 'A' || deckId === 'C' ? leftGain : rightGain;
  return deck.channelFader * sideGain;
}

export function isDeckOnAirLocked(
  state: BoothEngineState,
  deckId: DeckId,
  shiftOverride = false,
): boolean {
  if (!state.onAirLockEnabled || shiftOverride) {
    return false;
  }
  const deck = state.decks[deckId];
  if (deck.transportState !== 'PLAYING_LATCHED') {
    return false;
  }
  return computeDeckAudibleWeight(state, deckId) > ON_AIR_AUDIBLE_LOCK_THRESHOLD;
}

export function getDeckEffectiveBpm(deck: DeckState): number {
  const base = deck.track?.bpm ?? 126.0;
  return base * (1 + (deck.pitchPctSw + deck.pitchBendDeltaPct) / 100);
}

export function getDeckDisplayCamelot(deck: DeckState): string {
  const base = deck.track?.camelotKey ?? '8A';
  return shiftCamelotKey(base, deck.keyShiftSemitones);
}

export function isDeckQuantizeActive(state: BoothEngineState, deck: DeckState): boolean {
  if (deck.quantizeMode === 'ON') return true;
  if (deck.quantizeMode === 'OFF') return false;
  return state.globalQuantize;
}

export function snapSampleToBeatGrid(
  sample: number,
  track: TrackMetadata | null,
  gridOffsetMs: number,
  subdivisionBeats = 1,
): number {
  if (!track) return Math.max(0, Math.round(sample));
  const samplesPerBeat = (track.sampleRate * 60) / track.bpm;
  const gridStep = Math.max(1, samplesPerBeat * subdivisionBeats);
  const offsetSamples = (gridOffsetMs / 1000) * track.sampleRate;
  const lookbackSamples = 0.05 * track.sampleRate; // -50ms asymmetric lookback
  const rel = sample - offsetSamples;
  const nearestIdx = Math.floor((rel + lookbackSamples) / gridStep);
  return Math.max(0, Math.min(track.totalSamples, Math.round(offsetSamples + nearestIdx * gridStep)));
}

export function buildDefaultGhostCurvePoints() {
  return [
    { t: 0.0, deckAFader: 1.0, deckBFader: 0.0, deckALowDb: 0.0, deckBLowDb: -26.0 },
    { t: 0.25, deckAFader: 1.0, deckBFader: 0.68, deckALowDb: -2.0, deckBLowDb: -18.0 },
    { t: 0.5, deckAFader: 0.92, deckBFader: 0.92, deckALowDb: -14.0, deckBLowDb: -3.0 },
    { t: 0.75, deckAFader: 0.54, deckBFader: 1.0, deckALowDb: -24.0, deckBLowDb: 0.0 },
    { t: 1.0, deckAFader: 0.0, deckBFader: 1.0, deckALowDb: -26.0, deckBLowDb: 0.0 },
  ];
}

export function createInitialBoothState(initialTracks: TrackMetadata[] = []): BoothEngineState {
  const decks: Record<DeckId, DeckState> = {
    A: createEmptyDeck('A'),
    B: createEmptyDeck('B'),
    C: createEmptyDeck('C'),
    D: createEmptyDeck('D'),
  };

  const track1 = initialTracks.find((t) => t.fileName === 'track1.wav') ?? initialTracks[0] ?? null;
  const track2 = initialTracks.find((t) => t.fileName === 'track2.wav') ?? initialTracks[1] ?? null;
  const track3 = initialTracks[2] ?? null;
  const track4 = initialTracks[4] ?? initialTracks[3] ?? null;

  if (track1) {
    decks.A = loadTrackIntoDeckObject(decks.A, track1);
  }
  if (track2) {
    decks.B = loadTrackIntoDeckObject(decks.B, track2);
  }
  if (track3) {
    decks.C = { ...loadTrackIntoDeckObject(decks.C, track3), channelFader: 0.0 };
  }
  if (track4) {
    decks.D = { ...loadTrackIntoDeckObject(decks.D, track4), channelFader: 0.0 };
  }

  const initialWinSec = getVibeTransitionWindowSec('smooth_blend', track1?.durationSeconds ?? 40);

  return {
    activeView: 'automix',
    theme: 'dark',
    fourDeckMode: false,
    leftFocusDeck: 'A',
    rightFocusDeck: 'B',
    playheadAnchorRatio: 0.25,
    hudCollapsed: false,
    activePopover: 'none',
    masterDrawerOpen: false,
    quickCrateOpen: false,
    aiSpotlightOpen: false,
    preferencesOpen: false,
    preferencesTab: 'audio',
    lastRecordingPath: null,
    lastRecordingNotice: null,
    masterBpm: track1?.bpm ?? 126.0,
    globalQuantize: true,
    quantizeGrid: '1',
    syncMode: 'Beat',
    onAirLockEnabled: false,
    recordingActive: false,
    recordingElapsedSec: 0,
    crossfader: 0.0,
    crossfaderCurve: 'const_3db',
    hamsterReverse: false,
    masterLevelDb: 0.0,
    cueMixBlend: 0.5,
    splitCueMono: false,
    lowMidCrossoverHz: 250,
    midHighCrossoverHz: 2500,
    audioDriverMode: detectDefaultDriverMode(),
    nativeEngineActive: false,
    nativeBackendMode: 'js_fallback',
    sampleRateHz: 48000,
    bufferFrames: 128,
    sampleClock: 0,
    callbacksExecuted: 0,
    callbackP50Us: 0,
    callbackP99Us: 0,
    callbackMaxUs: 0,
    masterLufsIntegrated: -14.0,
    masterLufsShortTerm: -13.9,
    masterLufsMomentary: -13.6,
    masterDbtp: -1.0,
    phaseCorrelation: 0,
    spectrumDb: null,
    vectorscopePairs: null,
    audioDevices: [],
    xrunCount: 0,
    gpuFrameTimeMs: 1.4,
    gpuBackendLabel: 'Probing WebGPU...',
    timelinePlaying: false,
    crateSearchQuery: '',
    aiCommandQuery: '',
    selectedCrateTrackId: track1?.id ?? null,
    availableTracks: [...initialTracks],
    autoMix: {
      queueTrackIds: initialTracks.map((t) => t.id),
      queueIndex: 0,
      activeDeck: 'A',
      runState: 'idle',
      vibe: 'smooth_blend',
      transitionProgress: 0,
      transitionRemainingSec: 0,
      transitionTargetTrackId: track2?.id ?? initialTracks[1]?.id ?? null,
      transitionDurationSec: initialWinSec,
      transitionStartSec: Math.max(0, (track1?.durationSeconds ?? 40) - initialWinSec),
      plainEnglishReason:
        'Key-matched blends with vocal guard. Click + Add Guitar / Stem to layer backing parts or song stems.',
      smartOrdered: false,
      aiPromptNotice: null,
      verifiedPlan: null,
    },
    ghostTransition: {
      id: 'ghost-16bar-bass-swap',
      status: 'NONE',
      sourceDeck: 'A',
      targetDeck: 'B',
      headline: 'Deck B Low EQ -26.0 dB to 0.0 dB over 16 bars (8A to 9A)',
      startSampleDeckA: track1 ? Math.floor(track1.totalSamples * 0.78) : 0,
      durationBeats: 64,
      progress: 0,
      points: buildDefaultGhostCurvePoints(),
      humanOverrideMask: 0,
    },
    manualOverrideActive: false,
    autoCarve: {
      enabled: false,
      vocalDuckDb: 3.5,
      bassDuckDb: 4.0,
      activeVocalDuckDb: 0,
      activeBassDuckDb: 0,
    },
    mcpCapabilities: {
      read_library_and_analysis: true,
      read_live_telemetry: true,
      stage_ghost_curves_and_crates: true,
      control_live_transport_and_mixer: false,
    },
    mcpAuditLog: [],
    preferredOverdubMode: 'auto',
    decks,
  };
}

function loadTrackIntoDeckObject(deck: DeckState, track: TrackMetadata): DeckState {
  const samplesPerBeat = (track.sampleRate * 60) / track.bpm;
  return {
    ...deck,
    track,
    transportState: 'STOPPED_AT_CUE',
    playheadSample: 0,
    slipPlayheadSample: 0,
    zoomOffsetSamples: 0,
    cueSample: 0,
    cueButtonHeld: false,
    cdjPlayInterlockLatched: false,
    hotCues: [
      0,
      Math.round(samplesPerBeat * 32),
      Math.round(samplesPerBeat * 64),
      Math.round(samplesPerBeat * 128),
    ],
    loopActive: false,
    loopInSample: 0,
    loopOutSample: Math.round(samplesPerBeat * 4),
    stems: {
      drums: { muted: false, soloed: false },
      bass: { muted: false, soloed: false },
      vocals: { muted: false, soloed: false },
      other: { muted: false, soloed: false },
    },
    stemSeparationPct: track.stemsReady ? 100 : 38,
    gridOffsetMs: track.gridOffsetMs,
    lockNotice: null,
    overdubs: [],
  };
}

type Listener = (state: BoothEngineState) => void;
type TrackLoadListener = (deckId: DeckId, track: TrackMetadata, shiftOverride: boolean) => void;

export class BoothStore {
  private state: BoothEngineState;
  private readonly listeners = new Set<Listener>();
  private readonly trackLoadListeners = new Set<TrackLoadListener>();
  private readonly scrubbingDecks = new Set<DeckId>();
  private readonly lastLocalDeckCmdMs: Record<DeckId, number> = { A: 0, B: 0, C: 0, D: 0 };
  private readonly rustHotCuesSynced: Record<DeckId, boolean[]> = {
    A: [false, false, false, false],
    B: [false, false, false, false],
    C: [false, false, false, false],
    D: [false, false, false, false],
  };
  private activeNativeGhostTxId: string | null = null;
  private lastGhostActionMs = 0;
  private lastAutoCarveCmdMs = 0;
  private lastAutoMixRtDispatchMs = 0;
  private lastTelemetryNotifyMs = 0;
  private lastAutoMixCmdSnapshot: Record<string, number> = {};
  private readonly nativeLoadedTrackIds: Partial<Record<DeckId, string>> = {};
  private transitionLoadingLock: { targetTrackId: string; startedMs: number } | null = null;
  private readonly pendingDeckReadyCallbacks: Partial<
    Record<DeckId, { trackId: string; fn: () => void }>
  > = {};
  private readonly pendingPlayAfterLoad = new Set<DeckId>();
  private autoMixPlayWatchdogs: number[] = [];

  constructor(initialTracks: TrackMetadata[] = []) {
    this.state = createInitialBoothState(initialTracks);
  }

  private clearPlayWatchdogs(): void {
    if (typeof window === 'undefined') return;
    for (const id of this.autoMixPlayWatchdogs) {
      window.clearTimeout(id);
    }
    this.autoMixPlayWatchdogs = [];
  }

  private ensureDeckPlaying(deckId: DeckId): void {
    const d = this.state.decks[deckId];
    if (!d.track) return;
    if (d.transportState !== 'PLAYING_LATCHED') {
      this.pressPlayPause(deckId, true);
    }
  }

  private schedulePlayWatchdogs(deckId: DeckId): void {
    this.clearPlayWatchdogs();
    if (typeof window === 'undefined') return;
    for (const delayMs of [250, 600]) {
      const id = window.setTimeout(() => {
        const am = this.state.autoMix;
        const d = this.state.decks[deckId];
        if (
          am.runState === 'playing' &&
          am.activeDeck === deckId &&
          d.track &&
          d.transportState !== 'PLAYING_LATCHED' &&
          !this.pendingPlayAfterLoad.has(deckId)
        ) {
          this.pressPlayPause(deckId, true);
        }
      }, delayMs);
      this.autoMixPlayWatchdogs.push(id);
    }
  }

  public onTrackLoadRequested(listener: TrackLoadListener): () => void {
    this.trackLoadListeners.add(listener);
    return () => {
      this.trackLoadListeners.delete(listener);
    };
  }

  private markLocalDeckCommand(deckId: DeckId): void {
    this.lastLocalDeckCmdMs[deckId] = performance.now();
  }

  public applyNativeDeckLoad(deckId: DeckId, enrichedTrack: TrackMetadata): void {
    this.nativeLoadedTrackIds[deckId] = enrichedTrack.id;
    const firstBeatSample = Math.max(
      0,
      Math.round((enrichedTrack.gridOffsetMs / 1000) * enrichedTrack.sampleRate),
    );
    const spb = (enrichedTrack.sampleRate * 60) / Math.max(30, enrichedTrack.bpm);
    const curDeck = this.state.decks[deckId];
    const willAutoPlay = this.pendingPlayAfterLoad.has(deckId);
    const atCue = curDeck.transportState === 'STOPPED_AT_CUE';
    const nextDeck: DeckState = {
      ...curDeck,
      track: enrichedTrack,
      transportState: willAutoPlay ? 'STOPPED_AT_CUE' : curDeck.transportState,
      cueSample: atCue || willAutoPlay ? firstBeatSample : curDeck.cueSample,
      playheadSample: atCue || willAutoPlay ? firstBeatSample : curDeck.playheadSample,
      slipPlayheadSample: atCue || willAutoPlay ? firstBeatSample : curDeck.slipPlayheadSample,
      hotCues: [
        firstBeatSample,
        Math.round(firstBeatSample + spb * 32),
        Math.round(firstBeatSample + spb * 64),
        Math.round(firstBeatSample + spb * 128),
      ],
      loopInSample: firstBeatSample,
      loopOutSample: Math.min(enrichedTrack.totalSamples, Math.round(firstBeatSample + spb * 4)),
      gridOffsetMs: enrichedTrack.gridOffsetMs,
    };
    this.commit({
      ...this.state,
      masterBpm: nextDeck.isMaster ? getDeckEffectiveBpm(nextDeck) : this.state.masterBpm,
      decks: {
        ...this.state.decks,
        [deckId]: nextDeck,
      },
    });

    const pending = this.pendingDeckReadyCallbacks[deckId];
    if (pending && pending.trackId === enrichedTrack.id) {
      delete this.pendingDeckReadyCallbacks[deckId];
      pending.fn();
    }
    if (willAutoPlay) {
      this.pendingPlayAfterLoad.delete(deckId);
      this.ensureDeckPlaying(deckId);
    }
  }

  public getState(): BoothEngineState {
    return this.state;
  }

  public subscribe(listener: Listener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  private commit(next: BoothEngineState): void {
    this.state = next;
    for (const l of this.listeners) {
      l(this.state);
    }
  }

  private updateDeck(deckId: DeckId, updater: (deck: DeckState) => DeckState): void {
    const nextDeck = updater(this.state.decks[deckId]);
    this.commit({
      ...this.state,
      decks: {
        ...this.state.decks,
        [deckId]: nextDeck,
      },
    });
  }

  public hydrateTracks(tracks: TrackMetadata[]): void {
    if (tracks.length === 0) return;
    const nextDecks = { ...this.state.decks };
    const t1 = tracks.find((t) => t.fileName === 'track1.wav') ?? tracks[0];
    const t2 = tracks.find((t) => t.fileName === 'track2.wav') ?? tracks[1];
    const t3 = tracks[2];
    const t4 = tracks[4] ?? tracks[3];

    if (t1 && nextDecks.A.transportState === 'UNLOADED') {
      nextDecks.A = loadTrackIntoDeckObject(nextDecks.A, t1);
    } else if (t1 && nextDecks.A.track?.id === t1.id) {
      nextDecks.A = { ...nextDecks.A, track: t1 };
    }

    if (t2 && nextDecks.B.transportState === 'UNLOADED') {
      nextDecks.B = loadTrackIntoDeckObject(nextDecks.B, t2);
    } else if (t2 && nextDecks.B.track?.id === t2.id) {
      nextDecks.B = { ...nextDecks.B, track: t2 };
    }

    if (t3 && nextDecks.C.transportState === 'UNLOADED') {
      nextDecks.C = { ...loadTrackIntoDeckObject(nextDecks.C, t3), channelFader: 0.0 };
    } else if (t3 && nextDecks.C.track?.id === t3.id) {
      nextDecks.C = { ...nextDecks.C, track: t3 };
    }

    if (t4 && nextDecks.D.transportState === 'UNLOADED') {
      nextDecks.D = { ...loadTrackIntoDeckObject(nextDecks.D, t4), channelFader: 0.0 };
    } else if (t4 && nextDecks.D.track?.id === t4.id) {
      nextDecks.D = { ...nextDecks.D, track: t4 };
    }

    const validIds = new Set(tracks.map((t) => t.id));
    const existingQueue = this.state.autoMix.queueTrackIds.filter((id) => validIds.has(id));
    const appendedIds = tracks.map((t) => t.id).filter((id) => !existingQueue.includes(id));
    const nextQueue = existingQueue.length > 0 ? [...existingQueue, ...appendedIds] : tracks.map((t) => t.id);
    const qIdx = Math.max(0, Math.min(nextQueue.length - 1, this.state.autoMix.queueIndex));
    const curTrack = tracks.find((t) => t.id === nextQueue[qIdx]) ?? t1;
    const winSec = getVibeTransitionWindowSec(this.state.autoMix.vibe, curTrack?.durationSeconds ?? 40);
    const nextTargetId =
      nextQueue.length >= 2 ? nextQueue[(qIdx + 1) % nextQueue.length] : null;

    this.commit({
      ...this.state,
      masterBpm: nextDecks.A.track?.bpm ?? this.state.masterBpm,
      selectedCrateTrackId: this.state.selectedCrateTrackId ?? t1?.id ?? null,
      availableTracks: tracks,
      autoMix: {
        ...this.state.autoMix,
        queueTrackIds: nextQueue,
        queueIndex: qIdx,
        transitionTargetTrackId:
          this.state.autoMix.runState === 'transitioning'
            ? this.state.autoMix.transitionTargetTrackId
            : nextTargetId,
        transitionDurationSec: winSec,
        transitionStartSec: Math.max(0, (curTrack?.durationSeconds ?? 40) - winSec),
      },
      decks: nextDecks,
    });
  }

  public upsertDeckOverdub(deckId: DeckId, slotInfo: OverdubSlotTelemetry): void {
    this.updateDeck(deckId, (d) => {
      const filtered = d.overdubs.filter((o) => o.slot !== slotInfo.slot);
      return {
        ...d,
        overdubs: [...filtered, slotInfo].sort((a, b) => a.slot - b.slot),
      };
    });
  }

  public setDeckOverdubParams(
    deckId: DeckId,
    slot: number,
    gain: number,
    muted: boolean,
  ): void {
    const clampedGain = Math.max(0, Math.min(1.5, gain));
    this.updateDeck(deckId, (d) => ({
      ...d,
      overdubs: d.overdubs.map((o) =>
        o.slot === slot ? { ...o, gain: clampedGain, muted } : o,
      ),
    }));
    engineBridge.dispatchRtCommand({
      type: 'set_overdub_params',
      deck: toRustDeck(deckId),
      slot,
      gain: clampedGain,
      muted,
    });
  }

  public clearDeckOverdub(deckId: DeckId, slot?: number): void {
    this.updateDeck(deckId, (d) => ({
      ...d,
      overdubs: typeof slot === 'number' ? d.overdubs.filter((o) => o.slot !== slot) : [],
    }));
    if (typeof slot === 'number') {
      engineBridge.dispatchRtCommand({
        type: 'clear_overdub',
        deck: toRustDeck(deckId),
        slot,
      });
    } else {
      engineBridge.dispatchRtCommandsBatch(
        [0, 1, 2, 3].map((s) => ({
          type: 'clear_overdub',
          deck: toRustDeck(deckId),
          slot: s,
        })),
      );
    }
  }

  public setPreferredOverdubMode(mode: OverdubVramMode): void {
    this.commit({ ...this.state, preferredOverdubMode: mode });
  }

  public auditionOverdub(deckId: DeckId, startSec: number): boolean {
    const d = this.state.decks[deckId];
    if (!d.track) return false;
    const seekSec = Math.max(0, startSec - 1.5);
    const targetSample = Math.round(seekSec * Math.max(8000, d.track.sampleRate));
    this.seekOverviewNeedleDrop(deckId, targetSample, true);
    if (
      this.state.activeView === 'automix' &&
      this.state.autoMix.activeDeck === deckId &&
      this.state.autoMix.runState !== 'transitioning' &&
      this.state.autoMix.runState !== 'playing'
    ) {
      this.commit({
        ...this.state,
        autoMix: { ...this.state.autoMix, runState: 'playing' },
      });
    }
    this.ensureDeckPlaying(deckId);
    if (typeof window !== 'undefined') {
      window.setTimeout(() => {
        if (this.state.decks[deckId].transportState !== 'PLAYING_LATCHED') {
          this.ensureDeckPlaying(deckId);
        }
      }, 200);
    }
    return true;
  }

  public setView(view: ViewId): void {
    if (this.state.activeView === view) return;
    this.commit({ ...this.state, activeView: view });
  }

  public toggleFourDeckMode(): void {
    this.commit({ ...this.state, fourDeckMode: !this.state.fourDeckMode });
  }

  public toggleLeftFocusDeck(): void {
    this.commit({
      ...this.state,
      leftFocusDeck: this.state.leftFocusDeck === 'A' ? 'C' : 'A',
    });
  }

  public toggleRightFocusDeck(): void {
    this.commit({
      ...this.state,
      rightFocusDeck: this.state.rightFocusDeck === 'B' ? 'D' : 'B',
    });
  }

  public setTheme(theme: ThemeMode): void {
    this.commit({ ...this.state, theme });
  }

  public toggleHudCollapsed(): void {
    this.commit({ ...this.state, hudCollapsed: !this.state.hudCollapsed });
  }

  public setActivePopover(popover: PopoverId): void {
    if (this.state.activePopover === popover) return;
    this.commit({ ...this.state, activePopover: popover });
  }

  public closeActivePopover(): void {
    if (this.state.activePopover === 'none') return;
    this.commit({ ...this.state, activePopover: 'none' });
  }

  public toggleMasterDrawer(open?: boolean): void {
    const next = open !== undefined ? open : !this.state.masterDrawerOpen;
    this.commit({ ...this.state, masterDrawerOpen: next });
  }

  public toggleQuickCrate(open?: boolean): void {
    const next = open !== undefined ? open : !this.state.quickCrateOpen;
    this.commit({ ...this.state, quickCrateOpen: next });
  }

  public toggleAiSpotlight(open?: boolean): void {
    const next = open !== undefined ? open : !this.state.aiSpotlightOpen;
    this.commit({ ...this.state, aiSpotlightOpen: next });
  }

  public openPreferences(tab?: PreferencesTabId): void {
    this.commit({
      ...this.state,
      preferencesOpen: true,
      preferencesTab: tab ?? this.state.preferencesTab,
    });
  }

  public closePreferences(): void {
    if (!this.state.preferencesOpen) return;
    this.commit({ ...this.state, preferencesOpen: false });
  }

  public setPlayheadAnchor(ratio: 0.25 | 0.5): void {
    if (this.state.playheadAnchorRatio === ratio) return;
    this.commit({ ...this.state, playheadAnchorRatio: ratio });
  }

  public setAudioDevices(devices: string[]): void {
    this.commit({ ...this.state, audioDevices: devices });
  }

  public appendMcpAuditEntry(entry: McpAuditEntry): void {
    this.commit({
      ...this.state,
      mcpAuditLog: [entry, ...this.state.mcpAuditLog].slice(0, 60),
    });
  }

  public setRecordingResultNotice(notice: string | null, filePath?: string | null): void {
    this.commit({
      ...this.state,
      lastRecordingNotice: notice,
      lastRecordingPath: filePath !== undefined ? filePath : this.state.lastRecordingPath,
    });
  }

  public nudgeJogPitchBend(deckId: DeckId, deltaPct: number): void {
    const clamped = Math.max(-6, Math.min(6, deltaPct));
    this.updateDeck(deckId, (d) => ({ ...d, pitchBendDeltaPct: clamped }));
    const deck = this.state.decks[deckId];
    engineBridge.dispatchRtCommand({
      type: 'set_pitch_ratio',
      deck: toRustDeck(deckId),
      ratio: 1 + (deck.pitchPctSw + clamped) / 100,
      from_hardware: true,
    });
  }

  public togglePlayheadAnchor(): void {
    this.commit({
      ...this.state,
      playheadAnchorRatio: this.state.playheadAnchorRatio === 0.25 ? 0.5 : 0.25,
    });
  }

  public toggleGlobalQuantize(): void {
    const nextVal = !this.state.globalQuantize;
    this.commit({ ...this.state, globalQuantize: nextVal });
    engineBridge.dispatchRtCommand({
      type: 'set_global_quantize',
      enabled: nextVal,
      grid_beats: quantizeGridToBeats(this.state.quantizeGrid),
    });
  }

  public setQuantizeGrid(grid: QuantizeGrid): void {
    this.commit({ ...this.state, quantizeGrid: grid });
    engineBridge.dispatchRtCommand({
      type: 'set_global_quantize',
      enabled: this.state.globalQuantize,
      grid_beats: quantizeGridToBeats(grid),
    });
  }

  public setSyncMode(syncMode: SyncMode): void {
    this.commit({ ...this.state, syncMode });
    const rustMode = mapSyncModeToRust(syncMode);
    for (const id of ['A', 'B', 'C', 'D'] as DeckId[]) {
      if (this.state.decks[id].syncEnabled) {
        engineBridge.dispatchRtCommand({
          type: 'set_sync_mode',
          deck: toRustDeck(id),
          mode: rustMode,
        });
      }
    }
  }

  public toggleOnAirLock(): void {
    const nextLock = !this.state.onAirLockEnabled;
    this.commit({ ...this.state, onAirLockEnabled: nextLock });
    for (const id of ['A', 'B', 'C', 'D'] as DeckId[]) {
      engineBridge.dispatchRtCommand({
        type: 'set_on_air_lock',
        deck: toRustDeck(id),
        enabled: nextLock,
      });
    }
  }

  public toggleRecording(): void {
    const nextActive = !this.state.recordingActive;
    const buildSnapshot = () => ({
      crossfader: this.state.crossfader,
      decks: {
        A: {
          filePath: this.state.decks.A.track?.filePath,
          playheadSample: this.state.decks.A.playheadSample,
          channelFader: this.state.decks.A.channelFader,
          playing: this.state.decks.A.transportState === 'PLAYING_LATCHED',
        },
        B: {
          filePath: this.state.decks.B.track?.filePath,
          playheadSample: this.state.decks.B.playheadSample,
          channelFader: this.state.decks.B.channelFader,
          playing: this.state.decks.B.transportState === 'PLAYING_LATCHED',
        },
      },
    });

    this.commit({
      ...this.state,
      recordingActive: nextActive,
      recordingElapsedSec: nextActive ? 0 : this.state.recordingElapsedSec,
      lastRecordingNotice: nextActive ? 'Recording live mix...' : this.state.lastRecordingNotice,
    });

    if (nextActive) {
      void engineBridge.startRecording(buildSnapshot()).then((res) => {
        if (!res.ok && res.error) {
          this.setRecordingResultNotice(res.error);
        } else if (res.filePath) {
          this.setRecordingResultNotice(`REC -> ${res.filePath}`, res.filePath);
        }
      });
    } else {
      void engineBridge.stopRecording(buildSnapshot()).then((res) => {
        if (res.ok && res.filePath) {
          this.setRecordingResultNotice(`Saved ${res.filePath}`, res.filePath);
        } else if (res.error) {
          this.setRecordingResultNotice(res.error);
        }
      });
    }
  }

  public setCrateSearchQuery(query: string): void {
    this.commit({ ...this.state, crateSearchQuery: query });
  }

  public setAiCommandQuery(query: string): void {
    this.commit({ ...this.state, aiCommandQuery: query });
  }

  public setSelectedCrateTrack(trackId: string): void {
    this.commit({ ...this.state, selectedCrateTrackId: trackId });
  }

  public setGpuStatus(label: string, frameTimeMs: number): void {
    this.commit({
      ...this.state,
      gpuBackendLabel: label,
      gpuFrameTimeMs: frameTimeMs,
    });
  }

  public toggleTimelinePlay(): void {
    if (this.state.activeView !== 'F3') return;
    this.commit({ ...this.state, timelinePlaying: !this.state.timelinePlaying });
  }

  /**
   * Track Load onto Deck (Protected by On-Air Lock unless Shift is held)
   */
  public loadTrackToDeck(deckId: DeckId, track: TrackMetadata, shiftOverride = false): boolean {
    if (isDeckOnAirLocked(this.state, deckId, shiftOverride)) {
      this.flagDeckLockNotice(deckId);
      return false;
    }
    this.rustHotCuesSynced[deckId] = [false, false, false, false];
    this.markLocalDeckCommand(deckId);
    this.updateDeck(deckId, (d) => loadTrackIntoDeckObject(d, track));
    for (const cb of this.trackLoadListeners) {
      cb(deckId, track, shiftOverride);
    }
    return true;
  }

  private flagDeckLockNotice(deckId: DeckId): void {
    this.updateDeck(deckId, (d) => ({
      ...d,
      lockNotice: 'ON-AIR LOCKED: HOLD SHIFT',
    }));
  }

  public clearDeckLockNotice(deckId: DeckId): void {
    if (!this.state.decks[deckId].lockNotice) return;
    this.updateDeck(deckId, (d) => ({ ...d, lockNotice: null }));
  }

  /**
   * Exact §4.1 CDJ Transport State Machine: Play/Pause Press
   */
  public pressPlayPause(deckId: DeckId, shiftOverride = false): boolean {
    const deck = this.state.decks[deckId];
    if (deck.transportState === 'UNLOADED' || !deck.track) return false;

    // CDJ Hold-Cue + Tap-Play Interlock Latch!
    if (deck.transportState === 'CUE_PREVIEW_HOLD' && deck.cueButtonHeld) {
      this.markLocalDeckCommand(deckId);
      this.updateDeck(deckId, (d) => ({
        ...d,
        transportState: 'PLAYING_LATCHED',
        cdjPlayInterlockLatched: true,
        zoomOffsetSamples: 0,
        lockNotice: null,
      }));
      engineBridge.dispatchRtCommand({
        type: 'play_toggle',
        deck: toRustDeck(deckId),
        shift_override: shiftOverride,
      });
      this.reconcileMasterDeck();
      return true;
    }

    if (deck.transportState === 'PLAYING_LATCHED') {
      if (isDeckOnAirLocked(this.state, deckId, shiftOverride)) {
        this.flagDeckLockNotice(deckId);
        engineBridge.dispatchRtCommand({
          type: 'play_toggle',
          deck: toRustDeck(deckId),
          shift_override: false,
        });
        return false;
      }
      this.markLocalDeckCommand(deckId);
      if (deck.vinylMode && deck.vinylBrakeDurationMs > 0) {
        this.updateDeck(deckId, (d) => ({
          ...d,
          transportState: 'VINYL_BRAKING',
          vinylBrakeProgress: 0,
          lockNotice: null,
        }));
      } else {
        this.updateDeck(deckId, (d) => ({
          ...d,
          transportState: 'PAUSED_AWAY',
          lockNotice: null,
        }));
      }
      engineBridge.dispatchRtCommand({
        type: 'play_toggle',
        deck: toRustDeck(deckId),
        shift_override: shiftOverride,
      });
      this.reconcileMasterDeck();
      return true;
    }

    if (deck.transportState === 'VINYL_BRAKING') {
      this.markLocalDeckCommand(deckId);
      this.updateDeck(deckId, (d) => ({
        ...d,
        transportState: 'PLAYING_LATCHED',
        vinylBrakeProgress: 0,
        lockNotice: null,
      }));
      engineBridge.dispatchRtCommand({
        type: 'play_toggle',
        deck: toRustDeck(deckId),
        shift_override: shiftOverride,
      });
      this.reconcileMasterDeck();
      return true;
    }

    // From STOPPED_AT_CUE or PAUSED_AWAY -> PLAYING_LATCHED
    this.markLocalDeckCommand(deckId);
    this.updateDeck(deckId, (d) => ({
      ...d,
      transportState: 'PLAYING_LATCHED',
      slipPlayheadSample: d.playheadSample,
      zoomOffsetSamples: 0,
      lockNotice: null,
    }));
    engineBridge.dispatchRtCommand({
      type: 'play_toggle',
      deck: toRustDeck(deckId),
      shift_override: shiftOverride,
    });
    this.reconcileMasterDeck();
    return true;
  }

  /**
   * Exact §4.1 CDJ Transport State Machine: CUE Keydown / Pointerdown
   * Supports normal CDJ Cue, Shift+Cue Stutter, and Alt+Cue CUP!
   */
  public pressCueDown(
    deckId: DeckId,
    modifiers: { shift?: boolean; alt?: boolean } = {},
  ): boolean {
    const deck = this.state.decks[deckId];
    if (deck.transportState === 'UNLOADED' || !deck.track) return false;

    const shiftHeld = Boolean(modifiers.shift);
    const altHeld = Boolean(modifiers.alt);

    // Alt + CUE = CUP (Cue-Play on Release)
    if (altHeld) {
      if (isDeckOnAirLocked(this.state, deckId, shiftHeld)) {
        this.flagDeckLockNotice(deckId);
        engineBridge.dispatchRtCommand({
          type: 'cup_down',
          deck: toRustDeck(deckId),
          shift_override: false,
        });
        return false;
      }
      this.markLocalDeckCommand(deckId);
      this.updateDeck(deckId, (d) => ({
        ...d,
        transportState: 'CUP_ARMED',
        playheadSample: d.cueSample,
        slipPlayheadSample: d.cueSample,
        cueButtonHeld: true,
        lockNotice: null,
      }));
      engineBridge.dispatchRtCommand({
        type: 'cup_down',
        deck: toRustDeck(deckId),
        shift_override: shiftHeld,
      });
      return true;
    }

    // Shift + CUE = Stutter Cue (or Back-Cue override when on-air)
    if (shiftHeld && deck.transportState !== 'PLAYING_LATCHED') {
      this.markLocalDeckCommand(deckId);
      this.updateDeck(deckId, (d) => ({
        ...d,
        transportState: 'STUTTER_HOLD',
        playheadSample: d.cueSample,
        slipPlayheadSample: d.cueSample,
        cueButtonHeld: true,
        lockNotice: null,
      }));
      engineBridge.dispatchRtCommand({
        type: 'stutter_cue_down',
        deck: toRustDeck(deckId),
      });
      return true;
    }

    if (deck.transportState === 'PLAYING_LATCHED') {
      if (isDeckOnAirLocked(this.state, deckId, shiftHeld)) {
        this.flagDeckLockNotice(deckId);
        engineBridge.dispatchRtCommand({
          type: 'cue_down',
          deck: toRustDeck(deckId),
          shift_override: false,
        });
        return false;
      }
      // Back-Cue to cueSample
      this.markLocalDeckCommand(deckId);
      this.updateDeck(deckId, (d) => ({
        ...d,
        transportState: 'STOPPED_AT_CUE',
        playheadSample: d.cueSample,
        slipPlayheadSample: d.cueSample,
        cueButtonHeld: false,
        cdjPlayInterlockLatched: false,
        lockNotice: null,
      }));
      engineBridge.dispatchRtCommand({
        type: 'cue_down',
        deck: toRustDeck(deckId),
        shift_override: shiftHeld,
      });
      this.reconcileMasterDeck();
      return true;
    }

    if (deck.transportState === 'PAUSED_AWAY') {
      // Set new Cue point at current playhead (quantized if active)
      const quantized = isDeckQuantizeActive(this.state, deck);
      const nextCue = quantized
        ? snapSampleToBeatGrid(deck.playheadSample, deck.track, deck.gridOffsetMs, 1)
        : Math.round(deck.playheadSample);
      this.markLocalDeckCommand(deckId);
      this.updateDeck(deckId, (d) => ({
        ...d,
        transportState: 'STOPPED_AT_CUE',
        cueSample: nextCue,
        playheadSample: nextCue,
        slipPlayheadSample: nextCue,
        cueButtonHeld: true,
        cdjPlayInterlockLatched: false,
        lockNotice: null,
      }));
      engineBridge.dispatchRtCommand({
        type: 'cue_down',
        deck: toRustDeck(deckId),
        shift_override: shiftHeld,
      });
      return true;
    }

    // STOPPED_AT_CUE -> CUE_PREVIEW_HOLD
    this.markLocalDeckCommand(deckId);
    this.updateDeck(deckId, (d) => ({
      ...d,
      transportState: 'CUE_PREVIEW_HOLD',
      playheadSample: d.cueSample,
      slipPlayheadSample: d.cueSample,
      cueButtonHeld: true,
      cdjPlayInterlockLatched: false,
      lockNotice: null,
    }));
    engineBridge.dispatchRtCommand({
      type: 'cue_down',
      deck: toRustDeck(deckId),
      shift_override: shiftHeld,
    });
    return true;
  }

  /**
   * Exact §4.1 CDJ Transport State Machine: CUE Keyup / Pointerup
   */
  public releaseCueUp(deckId: DeckId): void {
    const deck = this.state.decks[deckId];
    if (deck.transportState === 'UNLOADED') return;

    this.markLocalDeckCommand(deckId);

    if (deck.transportState === 'CUP_ARMED') {
      this.updateDeck(deckId, (d) => ({
        ...d,
        transportState: 'PLAYING_LATCHED',
        cueButtonHeld: false,
        cdjPlayInterlockLatched: false,
      }));
      engineBridge.dispatchRtCommand({
        type: 'cup_up',
        deck: toRustDeck(deckId),
      });
      this.reconcileMasterDeck();
      return;
    }

    engineBridge.dispatchRtCommand({
      type: 'cue_up',
      deck: toRustDeck(deckId),
    });

    // If Play was tapped while holding Cue, CDJ Interlock keeps PLAYING_LATCHED!
    if (deck.transportState === 'PLAYING_LATCHED' && deck.cdjPlayInterlockLatched) {
      this.updateDeck(deckId, (d) => ({
        ...d,
        cueButtonHeld: false,
        cdjPlayInterlockLatched: false,
      }));
      return;
    }

    if (deck.transportState === 'CUE_PREVIEW_HOLD' || deck.transportState === 'STUTTER_HOLD') {
      this.updateDeck(deckId, (d) => ({
        ...d,
        transportState: 'STOPPED_AT_CUE',
        playheadSample: d.cueSample,
        slipPlayheadSample: d.cueSample,
        cueButtonHeld: false,
        cdjPlayInterlockLatched: false,
      }));
      return;
    }

    if (deck.cueButtonHeld) {
      this.updateDeck(deckId, (d) => ({ ...d, cueButtonHeld: false }));
    }
  }

  /**
   * Overview Bar Needle Drop (Protected when On-Air unless Shift is held)
   */
  public seekOverviewNeedleDrop(
    deckId: DeckId,
    targetSample: number,
    shiftOverride = false,
  ): boolean {
    const deck = this.state.decks[deckId];
    if (!deck.track) return false;

    const clamped = Math.max(0, Math.min(deck.track.totalSamples, Math.round(targetSample)));

    if (deck.transportState === 'PLAYING_LATCHED' && !shiftOverride) {
      if (this.state.onAirLockEnabled) {
        this.flagDeckLockNotice(deckId);
        engineBridge.dispatchRtCommand({
          type: 'seek_sample',
          deck: toRustDeck(deckId),
          sample: clamped,
          shift_override: false,
        });
        return false;
      }
    }

    this.markLocalDeckCommand(deckId);
    this.updateDeck(deckId, (d) => ({
      ...d,
      playheadSample: clamped,
      slipPlayheadSample: clamped,
      zoomOffsetSamples: 0,
      transportState:
        d.transportState === 'STOPPED_AT_CUE' && clamped !== d.cueSample
          ? 'PAUSED_AWAY'
          : d.transportState,
      lockNotice: null,
    }));
    engineBridge.dispatchRtCommand({
      type: 'seek_sample',
      deck: toRustDeck(deckId),
      sample: clamped,
      shift_override: shiftOverride,
    });
    return true;
  }

  /**
   * Pitch Fader Movement with Mandatory 0.15% Soft-Takeover Pick-up Lock
   */
  public moveHardwarePitchFader(deckId: DeckId, newHwPct: number): void {
    const deck = this.state.decks[deckId];
    const clampedHw = Math.max(-deck.pitchRangePct, Math.min(deck.pitchRangePct, newHwPct));

    engineBridge.dispatchRtCommand({
      type: 'set_pitch_ratio',
      deck: toRustDeck(deckId),
      ratio: 1 + clampedHw / 100,
      from_hardware: true,
    });

    if (!deck.softTakeoverLocked) {
      this.updateDeck(deckId, (d) => ({
        ...d,
        pitchPctHw: clampedHw,
        pitchPctSw: clampedHw,
        pickupFlashActive: false,
      }));
      this.syncMasterBpmFromDeck(deckId);
      return;
    }

    const prevDelta = deck.pitchPctHw - deck.pitchPctSw;
    const nextDelta = clampedHw - deck.pitchPctSw;
    const crossedTarget = prevDelta * nextDelta <= 0 && Math.abs(prevDelta) < deck.pitchRangePct * 2;
    const withinThreshold = Math.abs(nextDelta) <= SOFT_TAKEOVER_THRESHOLD_PCT;

    if (withinThreshold || crossedTarget) {
      this.updateDeck(deckId, (d) => ({
        ...d,
        pitchPctHw: clampedHw,
        pitchPctSw: clampedHw,
        softTakeoverLocked: false,
        pickupFlashActive: true,
      }));
      this.syncMasterBpmFromDeck(deckId);
    } else {
      // Soft-Takeover Locked: move ghost hardware thumb only; zero audio tempo change!
      this.updateDeck(deckId, (d) => ({
        ...d,
        pitchPctHw: clampedHw,
      }));
    }
  }

  /**
   * Programmatic software tempo change (via Sync or AI) arms Soft-Takeover if delta > 0.15%
   */
  public setSoftwarePitchPct(deckId: DeckId, targetSwPct: number): void {
    const deck = this.state.decks[deckId];
    const diverged = Math.abs(deck.pitchPctHw - targetSwPct) > SOFT_TAKEOVER_THRESHOLD_PCT;
    this.updateDeck(deckId, (d) => ({
      ...d,
      pitchPctSw: targetSwPct,
      softTakeoverLocked: diverged,
      pickupFlashActive: false,
    }));
    engineBridge.dispatchRtCommand({
      type: 'set_pitch_ratio',
      deck: toRustDeck(deckId),
      ratio: 1 + targetSwPct / 100,
      from_hardware: false,
    });
  }

  public toggleDeckSync(deckId: DeckId): void {
    const deck = this.state.decks[deckId];
    if (!deck.track) return;
    const nextSync = !deck.syncEnabled;

    if (nextSync) {
      const masterDeck = this.findMasterDeck(deckId);
      const targetBpm = masterDeck ? getDeckEffectiveBpm(masterDeck) : this.state.masterBpm;
      const requiredSwPct = ((targetBpm - deck.track.bpm) / deck.track.bpm) * 100;
      const diverged = Math.abs(deck.pitchPctHw - requiredSwPct) > SOFT_TAKEOVER_THRESHOLD_PCT;

      let alignedPlayhead = deck.playheadSample;
      if (
        (this.state.syncMode === 'Beat' || this.state.syncMode === 'Phrase') &&
        masterDeck?.track
      ) {
        const masterSpb = (masterDeck.track.sampleRate * 60) / masterDeck.track.bpm;
        const slaveSpb = (deck.track.sampleRate * 60) / deck.track.bpm;
        const quantumBeats = this.state.syncMode === 'Phrase' ? 16 : 1;
        const masterPhase =
          ((masterDeck.playheadSample / masterSpb) % quantumBeats) / quantumBeats;
        const slaveCurrentBeats = deck.playheadSample / slaveSpb;
        const baseQuantum = Math.floor(slaveCurrentBeats / quantumBeats) * quantumBeats;
        alignedPlayhead = Math.max(
          0,
          Math.min(
            deck.track.totalSamples,
            Math.round((baseQuantum + masterPhase * quantumBeats) * slaveSpb),
          ),
        );
      }

      this.markLocalDeckCommand(deckId);
      this.updateDeck(deckId, (d) => ({
        ...d,
        syncEnabled: true,
        pitchPctSw: requiredSwPct,
        softTakeoverLocked: diverged,
        playheadSample: alignedPlayhead,
      }));
      engineBridge.dispatchRtCommand({
        type: 'set_sync_mode',
        deck: toRustDeck(deckId),
        mode: mapSyncModeToRust(this.state.syncMode),
      });
    } else {
      this.updateDeck(deckId, (d) => ({ ...d, syncEnabled: false }));
      engineBridge.dispatchRtCommand({
        type: 'set_sync_mode',
        deck: toRustDeck(deckId),
        mode: 'off',
      });
    }
  }

  public setMasterDeck(deckId: DeckId): void {
    const nextDecks = { ...this.state.decks };
    for (const id of ['A', 'B', 'C', 'D'] as DeckId[]) {
      nextDecks[id] = { ...nextDecks[id], isMaster: id === deckId };
    }
    const masterBpm = getDeckEffectiveBpm(nextDecks[deckId]);
    this.commit({ ...this.state, masterBpm, decks: nextDecks });
    engineBridge.dispatchRtCommand({
      type: 'set_master_deck',
      deck: toRustDeck(deckId),
    });
  }

  private findMasterDeck(excludeId?: DeckId): DeckState | null {
    for (const id of ['A', 'B', 'C', 'D'] as DeckId[]) {
      if (id !== excludeId && this.state.decks[id].isMaster) {
        return this.state.decks[id];
      }
    }
    return null;
  }

  private syncMasterBpmFromDeck(deckId: DeckId): void {
    const deck = this.state.decks[deckId];
    if (deck.isMaster) {
      this.commit({ ...this.state, masterBpm: getDeckEffectiveBpm(deck) });
    }
  }

  private reconcileMasterDeck(): void {
    const currentMaster = this.findMasterDeck();
    if (
      currentMaster &&
      currentMaster.transportState === 'PLAYING_LATCHED' &&
      computeDeckAudibleWeight(this.state, currentMaster.id) >= 0.02
    ) {
      return;
    }

    // Automatic Master Handoff to highest audible playing deck
    let bestId: DeckId | null = null;
    let bestWeight = 0.05;
    for (const id of ['A', 'B', 'C', 'D'] as DeckId[]) {
      const d = this.state.decks[id];
      if (d.transportState === 'PLAYING_LATCHED') {
        const w = computeDeckAudibleWeight(this.state, id);
        if (w > bestWeight) {
          bestWeight = w;
          bestId = id;
        }
      }
    }
    if (bestId) {
      this.setMasterDeck(bestId);
    }
  }

  /**
   * Sample-Exact Instant Doubles (`Ctrl + Shift + Left` / `Ctrl + Shift + Right`)
   * Clones track, exact playheadSample (0 sample delta), pitchPctSw, keylock, semitones, and loop.
   */
  public triggerInstantDoubles(sourceId: DeckId, targetId: DeckId): boolean {
    if (sourceId === targetId) return false;
    const src = this.state.decks[sourceId];
    if (!src.track) return false;

    const target = this.state.decks[targetId];
    const diverged = Math.abs(target.pitchPctHw - src.pitchPctSw) > SOFT_TAKEOVER_THRESHOLD_PCT;
    this.rustHotCuesSynced[targetId] = [...this.rustHotCuesSynced[sourceId]];
    this.markLocalDeckCommand(targetId);

    this.updateDeck(targetId, (d) => ({
      ...d,
      track: src.track,
      transportState: src.transportState,
      playheadSample: src.playheadSample,
      slipPlayheadSample: src.slipPlayheadSample,
      zoomOffsetSamples: 0,
      cueSample: src.cueSample,
      pitchPctSw: src.pitchPctSw,
      softTakeoverLocked: diverged,
      keylock: src.keylock,
      keyShiftSemitones: src.keyShiftSemitones,
      loopActive: src.loopActive,
      loopBeats: src.loopBeats,
      loopInSample: src.loopInSample,
      loopOutSample: src.loopOutSample,
      hotCues: [...src.hotCues],
      gridOffsetMs: src.gridOffsetMs,
      lockNotice: null,
    }));
    engineBridge.dispatchRtCommand({
      type: 'instant_doubles',
      source_deck: toRustDeck(sourceId),
      target_deck: toRustDeck(targetId),
    });
    return true;
  }

  /**
   * Momentary Censor / Slip-Reverse (`Alt + R` / `Alt + U`)
   */
  public setCensorActive(deckId: DeckId, active: boolean): void {
    const deck = this.state.decks[deckId];
    if (!deck.track) return;

    if (active && !deck.censorActive) {
      this.markLocalDeckCommand(deckId);
      this.updateDeck(deckId, (d) => ({
        ...d,
        censorActive: true,
        slipPlayheadSample: d.playheadSample,
      }));
      engineBridge.dispatchRtCommand({
        type: 'censor_down',
        deck: toRustDeck(deckId),
      });
    } else if (!active && deck.censorActive) {
      // Snap forward cleanly (4ms crossfade) to Virtual Background Playhead
      this.markLocalDeckCommand(deckId);
      this.updateDeck(deckId, (d) => ({
        ...d,
        censorActive: false,
        playheadSample: d.slipPlayheadSample,
      }));
      engineBridge.dispatchRtCommand({
        type: 'censor_up',
        deck: toRustDeck(deckId),
      });
    }
  }

  public toggleDeckFlag(
    deckId: DeckId,
    flag: 'slipMode' | 'keylock' | 'vinylMode' | 'pflCue' | 'savedLoopAutoEngage',
  ): void {
    const nextVal = !this.state.decks[deckId][flag];
    this.updateDeck(deckId, (d) => ({ ...d, [flag]: nextVal }));
    const nextDeck = this.state.decks[deckId];
    const rustDeck = toRustDeck(deckId);
    switch (flag) {
      case 'slipMode':
        engineBridge.dispatchRtCommand({
          type: 'set_slip_mode',
          deck: rustDeck,
          enabled: nextVal,
        });
        break;
      case 'keylock':
        engineBridge.dispatchRtCommand({
          type: 'set_key_lock',
          deck: rustDeck,
          enabled: nextVal,
        });
        break;
      case 'vinylMode':
        engineBridge.dispatchRtCommand({
          type: 'set_vinyl_mode',
          deck: rustDeck,
          enabled: nextVal,
          brake_ms: nextDeck.vinylBrakeDurationMs,
          spinup_ms: 180,
        });
        break;
      case 'pflCue':
        engineBridge.dispatchRtCommand({
          type: 'set_pfl_cue',
          deck: rustDeck,
          enabled: nextVal,
        });
        break;
      case 'savedLoopAutoEngage':
        engineBridge.dispatchRtCommand({
          type: 'save_loop_slot',
          deck: rustDeck,
          slot: 0,
          loop_in: Math.max(0, Math.round(nextDeck.loopInSample)),
          loop_out: Math.max(480, Math.round(nextDeck.loopOutSample)),
          auto_engage: nextVal,
        });
        engineBridge.dispatchRtCommand({
          type: 'toggle_saved_loop_auto_engage',
          deck: rustDeck,
          slot: 0,
          auto_engage: nextVal,
        });
        break;
    }
  }

  public cycleDeckQuantizeMode(deckId: DeckId): void {
    const order: DeckQuantizeMode[] = ['Global', 'ON', 'OFF'];
    const current = this.state.decks[deckId].quantizeMode;
    const next = order[(order.indexOf(current) + 1) % order.length];
    this.updateDeck(deckId, (d) => ({ ...d, quantizeMode: next }));
    engineBridge.dispatchRtCommand({
      type: 'set_deck_quantize',
      deck: toRustDeck(deckId),
      mode: mapDeckQuantizeToRust(next),
    });
  }

  public setPitchRange(deckId: DeckId, range: PitchRangePct): void {
    this.updateDeck(deckId, (d) => ({ ...d, pitchRangePct: range }));
  }

  public stepKeyShift(deckId: DeckId, deltaSemitones: number): void {
    this.updateDeck(deckId, (d) => ({
      ...d,
      keyShiftSemitones:
        deltaSemitones === 0
          ? 0
          : Math.max(-12, Math.min(12, d.keyShiftSemitones + deltaSemitones)),
    }));
    engineBridge.dispatchRtCommand({
      type: 'set_semitone_shift',
      deck: toRustDeck(deckId),
      semitones: this.state.decks[deckId].keyShiftSemitones,
    });
  }

  public triggerHotCue(deckId: DeckId, slotIndex: number, deleteMode = false): void {
    const deck = this.state.decks[deckId];
    if (!deck.track || slotIndex < 0 || slotIndex > 3) return;
    const rustDeck = toRustDeck(deckId);

    if (deleteMode) {
      this.rustHotCuesSynced[deckId][slotIndex] = false;
      this.updateDeck(deckId, (d) => {
        const next = [...d.hotCues];
        next[slotIndex] = null;
        return { ...d, hotCues: next };
      });
      engineBridge.dispatchRtCommand({
        type: 'clear_hot_cue',
        deck: rustDeck,
        index: slotIndex,
      });
      return;
    }

    const existing = deck.hotCues[slotIndex];
    if (existing === null) {
      this.rustHotCuesSynced[deckId][slotIndex] = true;
      const snapped = isDeckQuantizeActive(this.state, deck)
        ? snapSampleToBeatGrid(deck.playheadSample, deck.track, deck.gridOffsetMs, 1)
        : Math.round(deck.playheadSample);
      this.updateDeck(deckId, (d) => {
        const next = [...d.hotCues];
        next[slotIndex] = snapped;
        return { ...d, hotCues: next };
      });
      engineBridge.dispatchRtCommand({
        type: 'trigger_hot_cue',
        deck: rustDeck,
        index: slotIndex,
        shift_clear: false,
      });
    } else {
      this.markLocalDeckCommand(deckId);
      this.updateDeck(deckId, (d) => ({
        ...d,
        playheadSample: existing,
        zoomOffsetSamples: 0,
        transportState:
          d.transportState === 'STOPPED_AT_CUE' || d.transportState === 'PAUSED_AWAY'
            ? 'PLAYING_LATCHED'
            : d.transportState,
      }));
      if (!this.rustHotCuesSynced[deckId][slotIndex]) {
        this.rustHotCuesSynced[deckId][slotIndex] = true;
        engineBridge.dispatchRtCommand({
          type: 'seek_sample',
          deck: rustDeck,
          sample: Math.max(0, Math.round(existing)),
          shift_override: true,
        });
        engineBridge.dispatchRtCommand({
          type: 'trigger_hot_cue',
          deck: rustDeck,
          index: slotIndex,
          shift_clear: false,
        });
      }
      engineBridge.dispatchRtCommand({
        type: 'trigger_hot_cue',
        deck: rustDeck,
        index: slotIndex,
        shift_clear: false,
      });
    }
  }

  public toggleStemMute(deckId: DeckId, stem: StemId, soloMode = false): void {
    this.updateDeck(deckId, (d) => {
      if (soloMode) {
        const currentlySolo = d.stems[stem].soloed;
        const nextStems: Record<StemId, StemChannelState> = {
          drums: { muted: !currentlySolo && stem !== 'drums', soloed: !currentlySolo && stem === 'drums' },
          bass: { muted: !currentlySolo && stem !== 'bass', soloed: !currentlySolo && stem === 'bass' },
          vocals: { muted: !currentlySolo && stem !== 'vocals', soloed: !currentlySolo && stem === 'vocals' },
          other: { muted: !currentlySolo && stem !== 'other', soloed: !currentlySolo && stem === 'other' },
        };
        return { ...d, stems: nextStems };
      }
      return {
        ...d,
        stems: {
          ...d.stems,
          [stem]: {
            ...d.stems[stem],
            muted: !d.stems[stem].muted,
            soloed: false,
          },
        },
      };
    });
    const nextStems = this.state.decks[deckId].stems;
    const rustDeck = toRustDeck(deckId);
    for (const s of ['drums', 'bass', 'vocals', 'other'] as StemId[]) {
      engineBridge.dispatchRtCommand({
        type: 'set_stem_gain',
        deck: rustDeck,
        stem: s,
        gain: nextStems[s].muted ? 0.0 : 1.0,
        from_hardware: true,
      });
    }
  }

  public setDeckPadMode(deckId: DeckId, padMode: PadMode): void {
    this.updateDeck(deckId, (d) => ({ ...d, padMode }));
  }

  public toggleAutoLoop(deckId: DeckId, beats = 4): void {
    const deck = this.state.decks[deckId];
    if (!deck.track) return;

    if (deck.loopActive && deck.loopBeats === beats) {
      this.updateDeck(deckId, (d) => ({ ...d, loopActive: false }));
      engineBridge.dispatchRtCommand({
        type: 'exit_loop',
        deck: toRustDeck(deckId),
      });
      return;
    }

    const spb = (deck.track.sampleRate * 60) / deck.track.bpm;
    const loopIn = isDeckQuantizeActive(this.state, deck)
      ? snapSampleToBeatGrid(deck.playheadSample, deck.track, deck.gridOffsetMs, 1)
      : Math.round(deck.playheadSample);
    const span = Math.max(Math.round(spb / 32), Math.round(beats * spb));
    const loopOut = Math.min(deck.track.totalSamples, loopIn + span);

    this.updateDeck(deckId, (d) => ({
      ...d,
      loopActive: true,
      loopBeats: beats,
      loopInSample: loopIn,
      loopOutSample: loopOut,
    }));
    engineBridge.dispatchRtCommand({
      type: 'auto_loop',
      deck: toRustDeck(deckId),
      beats,
    });
  }

  public setLoopBoundary(deckId: DeckId, boundary: 'in' | 'out', sample?: number): void {
    const deck = this.state.decks[deckId];
    if (!deck.track) return;
    const spb = (deck.track.sampleRate * 60) / deck.track.bpm;
    const minSpan = Math.max(480, Math.round(spb / 32));
    const rawTarget = sample ?? deck.playheadSample;
    const target = isDeckQuantizeActive(this.state, deck)
      ? snapSampleToBeatGrid(rawTarget, deck.track, deck.gridOffsetMs, 0.25)
      : Math.round(rawTarget);

    if (boundary === 'in') {
      const clampedIn = Math.max(0, Math.min(deck.loopOutSample - minSpan, target));
      this.updateDeck(deckId, (d) => ({ ...d, loopInSample: clampedIn }));
    } else {
      const clampedOut = Math.min(
        deck.track.totalSamples,
        Math.max(deck.loopInSample + minSpan, target),
      );
      this.updateDeck(deckId, (d) => ({
        ...d,
        loopOutSample: clampedOut,
        loopActive: true,
      }));
    }
    const nextDeck = this.state.decks[deckId];
    if (nextDeck.loopActive || boundary === 'out') {
      engineBridge.dispatchRtCommand({
        type: 'set_loop_bounds',
        deck: toRustDeck(deckId),
        loop_in: Math.max(0, Math.round(nextDeck.loopInSample)),
        loop_out: Math.max(480, Math.round(nextDeck.loopOutSample)),
      });
    }
  }

  public scaleLoop(deckId: DeckId, factor: 0.5 | 2): void {
    const deck = this.state.decks[deckId];
    if (!deck.track) return;
    const spb = (deck.track.sampleRate * 60) / deck.track.bpm;
    const minSpan = Math.max(480, Math.round(spb / 32));
    const curLen = Math.max(minSpan, deck.loopOutSample - deck.loopInSample);
    const nextLen = Math.max(minSpan, Math.round(curLen * factor));
    const nextOut = Math.min(deck.track.totalSamples, deck.loopInSample + nextLen);
    let nextPlayhead = deck.playheadSample;
    if (factor === 0.5 && deck.loopActive && nextPlayhead > nextOut) {
      nextPlayhead -= nextLen;
    }
    this.updateDeck(deckId, (d) => ({
      ...d,
      loopOutSample: nextOut,
      loopBeats: Math.max(0.03125, Math.min(256, d.loopBeats * factor)),
      playheadSample: Math.max(d.loopInSample, nextPlayhead),
    }));
    engineBridge.dispatchRtCommand({
      type: 'loop_scale',
      deck: toRustDeck(deckId),
      factor,
    });
  }

  public beatJump(deckId: DeckId, beatsDelta: number): void {
    const deck = this.state.decks[deckId];
    if (!deck.track) return;
    const spb = (deck.track.sampleRate * 60) / deck.track.bpm;
    const shiftSamples = Math.round(beatsDelta * spb);
    const nextPlayhead = Math.max(
      0,
      Math.min(deck.track.totalSamples, deck.playheadSample + shiftSamples),
    );
    this.markLocalDeckCommand(deckId);

    if (deck.loopActive && Math.abs(beatsDelta) >= 1) {
      const len = deck.loopOutSample - deck.loopInSample;
      const nextIn = Math.max(
        0,
        Math.min(deck.track.totalSamples - len, deck.loopInSample + shiftSamples),
      );
      this.updateDeck(deckId, (d) => ({
        ...d,
        playheadSample: nextPlayhead,
        loopInSample: nextIn,
        loopOutSample: nextIn + len,
      }));
      engineBridge.dispatchRtCommand({
        type: 'loop_move',
        deck: toRustDeck(deckId),
        beats: beatsDelta,
      });
    } else {
      this.updateDeck(deckId, (d) => ({ ...d, playheadSample: nextPlayhead }));
      engineBridge.dispatchRtCommand({
        type: 'beatjump',
        deck: toRustDeck(deckId),
        beats: beatsDelta,
      });
    }
  }

  public setSlipRoll(deckId: DeckId, active: boolean, rollBeats = 0.5): void {
    const deck = this.state.decks[deckId];
    if (!deck.track) return;
    if (active) {
      const spb = (deck.track.sampleRate * 60) / deck.track.bpm;
      const inSample = deck.playheadSample;
      const outSample = Math.min(
        deck.track.totalSamples,
        inSample + Math.max(480, Math.round(spb * rollBeats)),
      );
      this.markLocalDeckCommand(deckId);
      this.updateDeck(deckId, (d) => ({
        ...d,
        slipRollActive: true,
        slipPlayheadSample: d.playheadSample,
        loopActive: true,
        loopInSample: inSample,
        loopOutSample: outSample,
      }));
      engineBridge.dispatchRtCommand({
        type: 'slip_roll_down',
        deck: toRustDeck(deckId),
        beats: rollBeats,
      });
    } else if (deck.slipRollActive) {
      this.markLocalDeckCommand(deckId);
      this.updateDeck(deckId, (d) => ({
        ...d,
        slipRollActive: false,
        loopActive: false,
        playheadSample: d.slipPlayheadSample,
      }));
      engineBridge.dispatchRtCommand({
        type: 'slip_roll_up',
        deck: toRustDeck(deckId),
      });
    }
  }

  /**
   * Focal-Anchored Zoom on Detail Waveform
   */
  public zoomWaveformAtCursor(
    deckId: DeckId,
    targetZoom: number,
    cursorX: number,
    viewportWidthPx: number,
  ): void {
    const deck = this.state.decks[deckId];
    const sr = deck.track?.sampleRate ?? 48000;
    const currentAnchor = deck.playheadSample + deck.zoomOffsetSamples;
    const res = computeFocalAnchoredZoom({
      currentZoom: deck.waveformZoom,
      targetZoom,
      currentAnchorSample: currentAnchor,
      cursorX,
      viewportWidthPx,
      sampleRate: sr,
      playheadAnchorRatio: this.state.playheadAnchorRatio,
    });
    this.updateDeck(deckId, (d) => ({
      ...d,
      waveformZoom: res.zoom,
      zoomOffsetSamples: res.anchorSample - d.playheadSample,
    }));
  }

  public zoomActiveWaveformsStep(multiplier: number): void {
    const ids: DeckId[] = [this.state.leftFocusDeck, this.state.rightFocusDeck];
    const nextDecks = { ...this.state.decks };
    for (const id of ids) {
      const d = nextDecks[id];
      const viewportW = 1000;
      const anchorX = this.state.playheadAnchorRatio * viewportW;
      const res = computeFocalAnchoredZoom({
        currentZoom: d.waveformZoom,
        targetZoom: d.waveformZoom * multiplier,
        currentAnchorSample: d.playheadSample + d.zoomOffsetSamples,
        cursorX: anchorX,
        viewportWidthPx: viewportW,
        sampleRate: d.track?.sampleRate ?? 48000,
        playheadAnchorRatio: this.state.playheadAnchorRatio,
      });
      nextDecks[id] = {
        ...d,
        waveformZoom: res.zoom,
        zoomOffsetSamples: res.anchorSample - d.playheadSample,
      };
    }
    this.commit({ ...this.state, decks: nextDecks });
  }

  public shiftBeatgridMs(deckId: DeckId, deltaMs: number): void {
    this.updateDeck(deckId, (d) => ({
      ...d,
      gridOffsetMs: d.gridOffsetMs + deltaMs,
    }));
  }

  public dropWarpAnchor(deckId: DeckId, sample?: number): void {
    const deck = this.state.decks[deckId];
    const s = Math.round(sample ?? deck.playheadSample);
    if (deck.warpAnchors.includes(s)) return;
    this.updateDeck(deckId, (d) => ({
      ...d,
      warpAnchors: [...d.warpAnchors, s].sort((a, b) => a - b),
    }));
  }

  public startScrub(deckId: DeckId, slipOverride: boolean): void {
    this.scrubbingDecks.add(deckId);
    this.markLocalDeckCommand(deckId);
    engineBridge.dispatchRtCommand({
      type: 'scrub_start',
      deck: toRustDeck(deckId),
      slip_override: slipOverride,
    });
  }

  public moveScrub(
    deckId: DeckId,
    velocity: number,
    nextPlayheadSample: number,
    slipModeActive: boolean,
  ): void {
    this.markLocalDeckCommand(deckId);
    this.applyScrubPlayhead(deckId, nextPlayheadSample, slipModeActive);
    engineBridge.dispatchRtCommand({
      type: 'scrub_move',
      deck: toRustDeck(deckId),
      velocity,
    });
  }

  public endScrub(deckId: DeckId, slipModeActive: boolean): void {
    this.scrubbingDecks.delete(deckId);
    this.markLocalDeckCommand(deckId);
    if (slipModeActive) {
      this.releaseSlipScrub(deckId);
    }
    engineBridge.dispatchRtCommand({
      type: 'scrub_end',
      deck: toRustDeck(deckId),
    });
  }

  public applyScrubPlayhead(
    deckId: DeckId,
    nextPlayheadSample: number,
    slipModeActive: boolean,
  ): void {
    const deck = this.state.decks[deckId];
    if (!deck.track) return;
    const clamped = Math.max(0, Math.min(deck.track.totalSamples, nextPlayheadSample));
    this.updateDeck(deckId, (d) => ({
      ...d,
      playheadSample: clamped,
      slipPlayheadSample: slipModeActive ? d.slipPlayheadSample : clamped,
      zoomOffsetSamples: 0,
    }));
  }

  public releaseSlipScrub(deckId: DeckId): void {
    const deck = this.state.decks[deckId];
    this.updateDeck(deckId, (d) => ({
      ...d,
      playheadSample: deck.slipPlayheadSample,
      zoomOffsetSamples: 0,
    }));
  }

  /**
   * Mixer Controls + Automatic HumanOverrideBitmask (<2.67ms yield when touched during AI Ghost transition!)
   */
  public setDeckMixerParam(
    deckId: DeckId,
    param:
      | 'trimDb'
      | 'eqHighDb'
      | 'eqMidDb'
      | 'eqLowDb'
      | 'filterBipolar'
      | 'dubEchoSend'
      | 'channelFader',
    value: number,
  ): void {
    let overrideBit = 0;
    if (deckId === 'A') {
      if (param === 'channelFader') overrideBit = OVERRIDE_LANE_DECK_A_FADER;
      if (param === 'eqLowDb') overrideBit = OVERRIDE_LANE_DECK_A_LOW;
      if (param === 'eqMidDb') overrideBit = OVERRIDE_LANE_DECK_A_MID;
      if (param === 'eqHighDb') overrideBit = OVERRIDE_LANE_DECK_A_HIGH;
      if (param === 'filterBipolar') overrideBit = OVERRIDE_LANE_DECK_A_FILTER;
    } else if (deckId === 'B') {
      if (param === 'channelFader') overrideBit = OVERRIDE_LANE_DECK_B_FADER;
      if (param === 'eqLowDb') overrideBit = OVERRIDE_LANE_DECK_B_LOW;
      if (param === 'eqMidDb') overrideBit = OVERRIDE_LANE_DECK_B_MID;
      if (param === 'eqHighDb') overrideBit = OVERRIDE_LANE_DECK_B_HIGH;
      if (param === 'filterBipolar') overrideBit = OVERRIDE_LANE_DECK_B_FILTER;
    }

    this.markLocalDeckCommand(deckId);
    const nextDeck = { ...this.state.decks[deckId], [param]: value };
    const ghostActive =
      this.state.ghostTransition.status === 'STAGED' ||
      this.state.ghostTransition.status === 'ARMED';
    const nextGhost =
      overrideBit !== 0 && ghostActive
        ? {
            ...this.state.ghostTransition,
            humanOverrideMask: this.state.ghostTransition.humanOverrideMask | overrideBit,
          }
        : this.state.ghostTransition;

    this.commit({
      ...this.state,
      ghostTransition: nextGhost,
      decks: {
        ...this.state.decks,
        [deckId]: nextDeck,
      },
    });

    const rustDeck = toRustDeck(deckId);
    switch (param) {
      case 'trimDb':
        engineBridge.dispatchRtCommand({ type: 'set_trim_db', deck: rustDeck, db: value });
        break;
      case 'eqLowDb':
        engineBridge.dispatchRtCommand({
          type: 'set_eq_band_db',
          deck: rustDeck,
          band: 'low',
          db: value,
          from_hardware: true,
        });
        break;
      case 'eqMidDb':
        engineBridge.dispatchRtCommand({
          type: 'set_eq_band_db',
          deck: rustDeck,
          band: 'mid',
          db: value,
          from_hardware: true,
        });
        break;
      case 'eqHighDb':
        engineBridge.dispatchRtCommand({
          type: 'set_eq_band_db',
          deck: rustDeck,
          band: 'high',
          db: value,
          from_hardware: true,
        });
        break;
      case 'filterBipolar':
        engineBridge.dispatchRtCommand({
          type: 'set_filter_norm',
          deck: rustDeck,
          norm: value,
          from_hardware: true,
        });
        break;
      case 'dubEchoSend':
        engineBridge.dispatchRtCommand({
          type: 'set_dub_echo_send',
          deck: rustDeck,
          send: Math.max(0, Math.min(1, value)),
        });
        break;
      case 'channelFader':
        engineBridge.dispatchRtCommand({
          type: 'set_channel_fader',
          deck: rustDeck,
          value,
          from_hardware: true,
        });
        this.reconcileMasterDeck();
        break;
    }
  }

  public toggleEqKill(deckId: DeckId, band: 'killHigh' | 'killMid' | 'killLow'): void {
    let overrideBit = 0;
    if (deckId === 'A') {
      if (band === 'killLow') overrideBit = OVERRIDE_LANE_DECK_A_LOW;
      if (band === 'killMid') overrideBit = OVERRIDE_LANE_DECK_A_MID;
      if (band === 'killHigh') overrideBit = OVERRIDE_LANE_DECK_A_HIGH;
    } else if (deckId === 'B') {
      if (band === 'killLow') overrideBit = OVERRIDE_LANE_DECK_B_LOW;
      if (band === 'killMid') overrideBit = OVERRIDE_LANE_DECK_B_MID;
      if (band === 'killHigh') overrideBit = OVERRIDE_LANE_DECK_B_HIGH;
    }
    const ghostActive =
      this.state.ghostTransition.status === 'STAGED' ||
      this.state.ghostTransition.status === 'ARMED';
    const nextDeck = {
      ...this.state.decks[deckId],
      [band]: !this.state.decks[deckId][band],
    };
    const nextGhost =
      overrideBit !== 0 && ghostActive
        ? {
            ...this.state.ghostTransition,
            humanOverrideMask: this.state.ghostTransition.humanOverrideMask | overrideBit,
          }
        : this.state.ghostTransition;

    this.commit({
      ...this.state,
      ghostTransition: nextGhost,
      decks: {
        ...this.state.decks,
        [deckId]: nextDeck,
      },
    });
    engineBridge.dispatchRtCommand({
      type: 'set_eq_kills',
      deck: toRustDeck(deckId),
      low_kill: nextDeck.killLow,
      mid_kill: nextDeck.killMid,
      high_kill: nextDeck.killHigh,
    });
  }

  public clearDeckClipLatch(deckId: DeckId): void {
    this.updateDeck(deckId, (d) => ({ ...d, clipLatched: false }));
  }

  public setCrossfader(value: number): void {
    const clamped = Math.max(-1, Math.min(1, value));
    const ghostActive =
      this.state.ghostTransition.status === 'STAGED' ||
      this.state.ghostTransition.status === 'ARMED';
    const nextGhost = ghostActive
      ? {
          ...this.state.ghostTransition,
          humanOverrideMask:
            this.state.ghostTransition.humanOverrideMask | OVERRIDE_LANE_CROSSFADER,
        }
      : this.state.ghostTransition;

    this.commit({
      ...this.state,
      crossfader: clamped,
      ghostTransition: nextGhost,
    });
    engineBridge.dispatchRtCommand({
      type: 'set_crossfader_position',
      position: clamped,
      from_hardware: true,
    });
    this.reconcileMasterDeck();
  }

  public setCrossfaderCurve(curve: CrossfaderCurve): void {
    this.commit({ ...this.state, crossfaderCurve: curve });
    engineBridge.dispatchRtCommand({
      type: 'set_crossfader_curve',
      curve: mapCrossfaderCurveToRust(curve),
      lag_mm: 1.0,
    });
  }

  public toggleHamsterReverse(): void {
    const nextVal = !this.state.hamsterReverse;
    this.commit({ ...this.state, hamsterReverse: nextVal });
    engineBridge.dispatchRtCommand({
      type: 'set_crossfader_hamster',
      enabled: nextVal,
    });
  }

  public setMasterLevelDb(db: number): void {
    const clampedDb = Math.max(-24, Math.min(12, db));
    this.commit({ ...this.state, masterLevelDb: clampedDb });
    engineBridge.dispatchRtCommand({
      type: 'set_master_level',
      level: Math.min(2.0, Math.pow(10, clampedDb / 20)),
      ceiling_dbtp: -1.0,
    });
  }

  public setCueMixBlend(blend: number): void {
    const clamped = Math.max(0, Math.min(1, blend));
    this.commit({ ...this.state, cueMixBlend: clamped });
    engineBridge.dispatchRtCommand({
      type: 'set_split_cue',
      enabled: this.state.splitCueMono,
      master_trim: this.state.splitCueMono ? 0.7079 : 1.0,
      pfl_trim: 1.0,
      cue_master_mix: clamped,
    });
  }

  public toggleSplitCueMono(): void {
    const nextSplit = !this.state.splitCueMono;
    this.commit({ ...this.state, splitCueMono: nextSplit });
    engineBridge.dispatchRtCommand({
      type: 'set_split_cue',
      enabled: nextSplit,
      master_trim: nextSplit ? 0.7079 : 1.0,
      pfl_trim: 1.0,
      cue_master_mix: this.state.cueMixBlend,
    });
  }

  public setCrossoverHz(lowMidHz: number, midHighHz: number): void {
    const clampedLow = Math.max(120, Math.min(450, Math.round(lowMidHz)));
    const clampedHigh = Math.max(1500, Math.min(5000, Math.round(midHighHz)));
    this.commit({
      ...this.state,
      lowMidCrossoverHz: clampedLow,
      midHighCrossoverHz: clampedHigh,
    });
    for (const id of ['A', 'B', 'C', 'D'] as DeckId[]) {
      engineBridge.dispatchRtCommand({
        type: 'set_eq_crossovers',
        deck: toRustDeck(id),
        low_mid_hz: clampedLow,
        mid_high_hz: clampedHigh,
      });
    }
  }

  public setAudioDriverMode(mode: AudioDriverMode): void {
    this.commit({ ...this.state, audioDriverMode: mode });
  }

  public setMixVibe(vibe: MixVibeId): void {
    const activeDeck = this.state.decks[this.state.autoMix.activeDeck];
    const durSec = activeDeck.track?.durationSeconds ?? 40;
    const winSec = getVibeTransitionWindowSec(vibe, durSec);
    const reasonMap: Record<MixVibeId, string> = {
      smooth_blend: 'Smooth Blend · 16s tempo glide & equal-power bass swap · Auto-Carve active',
      party_drop: 'Party Drop · 9s dub echo riser into crisp beat drop · Auto-Carve active',
      vocal_mashup: 'Vocal Mashup · Isolates outgoing vocals + echo over incoming beat',
      chill_radio: 'Chill Radio · 22s gentle harmonic crossfade · Auto-Carve active',
    };
    this.commit({
      ...this.state,
      autoMix: {
        ...this.state.autoMix,
        vibe,
        transitionDurationSec:
          this.state.autoMix.runState === 'transitioning'
            ? this.state.autoMix.transitionDurationSec
            : winSec,
        transitionStartSec: Math.max(0, durSec - winSec),
        plainEnglishReason: reasonMap[vibe],
      },
    });
  }

  public setAutoMixPromptNotice(notice: string | null): void {
    this.commit({
      ...this.state,
      autoMix: { ...this.state.autoMix, aiPromptNotice: notice },
    });
  }

  public setVerifiedTransitionPlan(result: PlanVerifiedTransitionResult | null): void {
    if (!result || !result.ok || !result.transition_plan) {
      this.commit({
        ...this.state,
        autoMix: { ...this.state.autoMix, verifiedPlan: null },
      });
      return;
    }
    const technique = String(result.transition_plan.technique ?? 'lr24_eq_swap');
    const label = formatVerifiedTransitionLabel(technique);
    const passed = result.bad_mix_report?.passed !== false;
    const anchorBar = Math.max(1, Math.round(Number(result.transition_plan.anchor_bar ?? 1)));
    this.commit({
      ...this.state,
      autoMix: {
        ...this.state.autoMix,
        verifiedPlan: {
          technique,
          label,
          passed,
          anchorBar,
          summary: result.transition_plan.summary,
        },
        plainEnglishReason: passed
          ? `${label} ready · Verified smooth blend`
          : `${label} staged · Review before mixing`,
      },
    });
  }

  public reorderAutoMixQueue(
    orderedTrackIds: string[],
    smartOrdered = false,
    aiPromptNotice?: string | null,
  ): void {
    const validIds = new Set(this.state.availableTracks.map((t) => t.id));
    const deduped = Array.from(new Set(orderedTrackIds.filter((id) => validIds.has(id))));
    for (const t of this.state.availableTracks) {
      if (!deduped.includes(t.id)) deduped.push(t.id);
    }
    if (deduped.length === 0) return;

    const activeId = this.state.decks[this.state.autoMix.activeDeck].track?.id;
    const nextIdx = activeId ? Math.max(0, deduped.indexOf(activeId)) : 0;
    const nextTargetId =
      deduped.length >= 2 ? deduped[(nextIdx + 1) % deduped.length] : null;

    this.commit({
      ...this.state,
      autoMix: {
        ...this.state.autoMix,
        queueTrackIds: deduped,
        queueIndex: nextIdx,
        smartOrdered,
        transitionTargetTrackId:
          this.state.autoMix.runState === 'transitioning'
            ? this.state.autoMix.transitionTargetTrackId
            : nextTargetId,
        aiPromptNotice:
          aiPromptNotice !== undefined ? aiPromptNotice : this.state.autoMix.aiPromptNotice,
      },
    });

    if (this.state.autoMix.runState !== 'transitioning' && nextTargetId) {
      const standbyDeck: 'A' | 'B' = this.state.autoMix.activeDeck === 'A' ? 'B' : 'A';
      const nextTrack = this.findTrackById(nextTargetId);
      if (nextTrack && this.state.decks[standbyDeck].track?.id !== nextTrack.id) {
        this.loadTrackToDeck(standbyDeck, nextTrack, true);
        this.resetDeckUnity(standbyDeck, 0.0);
      }
    }
  }

  public moveAutoMixTrack(index: number, delta: -1 | 1): void {
    const q = [...this.state.autoMix.queueTrackIds];
    const target = index + delta;
    if (index < 0 || index >= q.length || target < 0 || target >= q.length) return;
    const tmp = q[index];
    q[index] = q[target];
    q[target] = tmp;
    this.reorderAutoMixQueue(q, false);
  }

  private findTrackById(trackId: string | null): TrackMetadata | null {
    if (!trackId) return null;
    return (
      this.state.availableTracks.find((t) => t.id === trackId) ??
      (this.state.decks.A.track?.id === trackId ? this.state.decks.A.track : null) ??
      (this.state.decks.B.track?.id === trackId ? this.state.decks.B.track : null) ??
      null
    );
  }

  private commitStateThrottled(next: BoothEngineState, minIntervalMs = 32): void {
    this.state = next;
    const now = performance.now();
    if (this.listeners.size === 0 || now - this.lastTelemetryNotifyMs >= minIntervalMs) {
      this.lastTelemetryNotifyMs = now;
      for (const l of this.listeners) {
        l(this.state);
      }
    }
  }

  private buildDeckUnityCommands(
    deckId: DeckId,
    faderValue: number,
  ): Array<Record<string, unknown>> {
    const rustDeck = toRustDeck(deckId);
    const cmds: Array<Record<string, unknown>> = [
      { type: 'set_channel_fader', deck: rustDeck, value: faderValue, from_hardware: false },
      { type: 'set_eq_band_db', deck: rustDeck, band: 'low', db: 0, from_hardware: false },
      { type: 'set_eq_band_db', deck: rustDeck, band: 'mid', db: 0, from_hardware: false },
      { type: 'set_eq_band_db', deck: rustDeck, band: 'high', db: 0, from_hardware: false },
      { type: 'set_filter_norm', deck: rustDeck, norm: 0, from_hardware: false },
      { type: 'set_dub_echo_send', deck: rustDeck, send: 0 },
    ];
    for (const s of ['drums', 'bass', 'vocals', 'other'] as StemId[]) {
      cmds.push({
        type: 'set_stem_gain',
        deck: rustDeck,
        stem: s,
        gain: 1.0,
        from_hardware: false,
      });
    }
    return cmds;
  }

  private resetDeckUnity(deckId: DeckId, faderValue: number, dispatchIpc = true): void {
    this.markLocalDeckCommand(deckId);
    this.updateDeck(deckId, (d) => ({
      ...d,
      channelFader: faderValue,
      eqLowDb: 0,
      eqMidDb: 0,
      eqHighDb: 0,
      killLow: false,
      killMid: false,
      killHigh: false,
      filterBipolar: 0,
      dubEchoSend: 0,
      syncEnabled: false,
      stems: {
        drums: { muted: false, soloed: false },
        bass: { muted: false, soloed: false },
        vocals: { muted: false, soloed: false },
        other: { muted: false, soloed: false },
      },
    }));
    if (dispatchIpc) {
      engineBridge.dispatchRtCommandsBatch(this.buildDeckUnityCommands(deckId, faderValue));
    }
  }

  public toggleAutoMixPlay(): boolean {
    const am = this.state.autoMix;
    if (am.runState === 'playing' || am.runState === 'transitioning') {
      this.clearPlayWatchdogs();
      this.pendingPlayAfterLoad.clear();
      for (const id of ['A', 'B'] as const) {
        if (this.state.decks[id].transportState === 'PLAYING_LATCHED') {
          this.pressPlayPause(id, true);
        }
      }
      this.commit({
        ...this.state,
        autoMix: { ...this.state.autoMix, runState: 'paused' },
      });
      return true;
    }

    const activeDeck = am.activeDeck;
    const standbyDeck: 'A' | 'B' = activeDeck === 'A' ? 'B' : 'A';
    const queue = am.queueTrackIds;
    const curId = queue[am.queueIndex] ?? queue[0] ?? this.state.availableTracks[0]?.id ?? null;
    const curTrack = this.findTrackById(curId);
    if (!curTrack) return false;

    if (!this.state.autoCarve.enabled) {
      this.setAutoCarve(true, 3.5, 4.0);
    }
    this.setCrossfader(0);

    const activeDeckState = this.state.decks[activeDeck];
    const activeNeedsLoad =
      activeDeckState.transportState === 'UNLOADED' || activeDeckState.track?.id !== curTrack.id;
    const activeNeedsNativeAsync =
      this.state.nativeEngineActive && this.nativeLoadedTrackIds[activeDeck] !== curTrack.id;

    if (activeNeedsLoad) {
      this.loadTrackToDeck(activeDeck, curTrack, true);
    }
    if (am.runState === 'idle' || activeNeedsLoad || activeDeckState.channelFader < 0.99) {
      this.resetDeckUnity(activeDeck, 1.0);
    }
    if (!this.state.decks[activeDeck].isMaster) {
      this.setMasterDeck(activeDeck);
    }

    const nextId = queue.length >= 2 ? queue[(am.queueIndex + 1) % queue.length] : null;
    const nextTrack = this.findTrackById(nextId);
    if (
      nextTrack &&
      (this.state.decks[standbyDeck].transportState === 'UNLOADED' ||
        this.state.decks[standbyDeck].track?.id !== nextTrack.id)
    ) {
      this.loadTrackToDeck(standbyDeck, nextTrack, true);
      this.resetDeckUnity(standbyDeck, 0.0);
    }

    if (activeNeedsNativeAsync) {
      this.pendingPlayAfterLoad.add(activeDeck);
    } else {
      this.pendingPlayAfterLoad.delete(activeDeck);
      this.ensureDeckPlaying(activeDeck);
    }

    if (
      am.runState === 'paused' &&
      am.transitionTargetTrackId &&
      am.transitionProgress > 0 &&
      am.transitionProgress < 1
    ) {
      this.ensureDeckPlaying(standbyDeck);
      this.commit({
        ...this.state,
        autoMix: { ...this.state.autoMix, runState: 'transitioning' },
      });
      return true;
    }

    const durSec = curTrack.durationSeconds || 40;
    const winSec = getVibeTransitionWindowSec(am.vibe, durSec);
    this.commit({
      ...this.state,
      autoMix: {
        ...this.state.autoMix,
        runState: 'playing',
        transitionDurationSec: winSec,
        transitionStartSec: Math.max(0, durSec - winSec),
        plainEnglishReason: `Playing ${curTrack.title} · Auto-Carve vocal guard active`,
      },
    });
    this.schedulePlayWatchdogs(activeDeck);
    return true;
  }

  public seekAutoMixActiveTrack(fraction01: number): boolean {
    const activeDeck = this.state.autoMix.activeDeck;
    const d = this.state.decks[activeDeck];
    if (!d.track) return false;
    const clamped = Math.max(0, Math.min(0.995, fraction01));
    return this.seekOverviewNeedleDrop(
      activeDeck,
      Math.round(clamped * d.track.totalSamples),
      true,
    );
  }

  public mixNextNow(targetTrackId?: string): boolean {
    const am = this.state.autoMix;
    const queue = am.queueTrackIds;
    if (queue.length === 0) return false;

    let targetIdx = targetTrackId ? queue.indexOf(targetTrackId) : (am.queueIndex + 1) % queue.length;
    if (targetIdx < 0) {
      if (targetTrackId && this.findTrackById(targetTrackId)) {
        const nextQ = [...queue, targetTrackId];
        targetIdx = nextQ.length - 1;
        this.commit({
          ...this.state,
          autoMix: { ...this.state.autoMix, queueTrackIds: nextQ },
        });
      } else {
        targetIdx = (am.queueIndex + 1) % queue.length;
      }
    }

    const resolvedTargetId = this.state.autoMix.queueTrackIds[targetIdx];
    const targetTrack = this.findTrackById(resolvedTargetId);
    if (!targetTrack) return false;

    const activeDeck = this.state.autoMix.activeDeck;
    const standbyDeck: 'A' | 'B' = activeDeck === 'A' ? 'B' : 'A';
    const isCurrentlyPlaying =
      this.state.decks[activeDeck].transportState === 'PLAYING_LATCHED' &&
      (am.runState === 'playing' || am.runState === 'transitioning');

    if (!isCurrentlyPlaying || this.state.autoMix.queueTrackIds.length < 2) {
      this.loadTrackToDeck(activeDeck, targetTrack, true);
      this.resetDeckUnity(activeDeck, 1.0);
      this.setMasterDeck(activeDeck);
      if (this.state.decks[activeDeck].transportState !== 'PLAYING_LATCHED') {
        this.pressPlayPause(activeDeck, true);
      }
      const nextFollow =
        this.state.autoMix.queueTrackIds.length >= 2
          ? this.findTrackById(
              this.state.autoMix.queueTrackIds[
                (targetIdx + 1) % this.state.autoMix.queueTrackIds.length
              ],
            )
          : null;
      if (nextFollow) {
        this.loadTrackToDeck(standbyDeck, nextFollow, true);
        this.resetDeckUnity(standbyDeck, 0.0);
      }
      const durSec = targetTrack.durationSeconds || 40;
      const winSec = getVibeTransitionWindowSec(am.vibe, durSec);
      this.commit({
        ...this.state,
        autoMix: {
          ...this.state.autoMix,
          queueIndex: targetIdx,
          runState: 'playing',
          transitionProgress: 0,
          transitionRemainingSec: 0,
          transitionTargetTrackId: nextFollow?.id ?? null,
          transitionDurationSec: winSec,
          transitionStartSec: Math.max(0, durSec - winSec),
          plainEnglishReason: `Playing ${targetTrack.title} · Auto-Carve vocal guard active`,
        },
      });
      return true;
    }

    return this.beginAutoMixTransition(targetTrack, 8, targetIdx);
  }

  private beginAutoMixTransition(
    targetTrack: TrackMetadata,
    durationSec: number,
    explicitTargetIdx?: number,
  ): boolean {
    const am = this.state.autoMix;
    const nowMs = performance.now();
    if (this.transitionLoadingLock) {
      if (
        this.transitionLoadingLock.targetTrackId === targetTrack.id &&
        nowMs - this.transitionLoadingLock.startedMs < 8000
      ) {
        return false;
      }
      this.transitionLoadingLock = null;
    }

    const outDeck = am.activeDeck;
    const inDeck: 'A' | 'B' = outDeck === 'A' ? 'B' : 'A';
    const outTrack = this.state.decks[outDeck].track;
    this.lastAutoMixCmdSnapshot = {};

    if (!this.state.autoCarve.enabled) {
      this.setAutoCarve(true, 3.5, 4.0);
    }
    this.setCrossfader(0);
    this.setMasterDeck(outDeck);

    const needsNativeAsyncLoad =
      this.state.nativeEngineActive && this.nativeLoadedTrackIds[inDeck] !== targetTrack.id;

    const armAndStartIncomingDeck = () => {
      this.transitionLoadingLock = null;
      this.resetDeckUnity(inDeck, 0.0);

      // Cue incoming track to optimalMixInBar (when >= 2 and < 1/3 track) or bar 1
      if (targetTrack.optimalMixInBar && targetTrack.optimalMixInBar > 1) {
        const spb = (targetTrack.sampleRate * 60) / Math.max(60, targetTrack.bpm || 126);
        const cueSample = Math.round((targetTrack.optimalMixInBar - 1) * 4 * spb);
        if (cueSample < targetTrack.totalSamples * 0.35) {
          this.seekOverviewNeedleDrop(inDeck, cueSample, true);
        }
      }

      if (!this.state.decks[inDeck].syncEnabled) {
        this.toggleDeckSync(inDeck);
      }
      if (this.state.decks[inDeck].transportState !== 'PLAYING_LATCHED') {
        this.pressPlayPause(inDeck, true);
      }
    };

    if (this.state.decks[inDeck].track?.id !== targetTrack.id) {
      this.loadTrackToDeck(inDeck, targetTrack, true);
    }

    if (needsNativeAsyncLoad) {
      this.transitionLoadingLock = { targetTrackId: targetTrack.id, startedMs: nowMs };
      this.pendingDeckReadyCallbacks[inDeck] = {
        trackId: targetTrack.id,
        fn: armAndStartIncomingDeck,
      };
    } else {
      armAndStartIncomingDeck();
    }

    const bpmFrom = Math.round(outTrack?.bpm ?? 124);
    const bpmTo = Math.round(targetTrack.bpm ?? 126);
    const vibeLine =
      am.vibe === 'vocal_mashup'
        ? 'Floating outgoing vocals + echo over incoming beat'
        : am.vibe === 'party_drop'
          ? 'Dub echo riser into crisp beat drop'
          : am.vibe === 'chill_radio'
            ? 'Extended harmonic crossfade glide'
            : 'Smooth tempo glide & bass swap';

    const resolvedIdx =
      explicitTargetIdx !== undefined
        ? explicitTargetIdx
        : Math.max(0, am.queueTrackIds.indexOf(targetTrack.id));

    this.commit({
      ...this.state,
      autoMix: {
        ...this.state.autoMix,
        queueIndex: resolvedIdx >= 0 ? resolvedIdx : am.queueIndex,
        runState: 'transitioning',
        transitionProgress: 0,
        transitionRemainingSec: durationSec,
        transitionTargetTrackId: targetTrack.id,
        transitionDurationSec: Math.max(3, durationSec),
        plainEnglishReason: `Matching ${bpmFrom} to ${bpmTo} BPM · ${vibeLine} · Auto-Carve active`,
      },
    });
    return true;
  }

  private stepAutoMixDirector(dt: number): void {
    const am = this.state.autoMix;
    if (am.runState !== 'playing' && am.runState !== 'transitioning') {
      return;
    }

    const outDeckId = am.activeDeck;
    const inDeckId: 'A' | 'B' = outDeckId === 'A' ? 'B' : 'A';

    if (am.runState === 'playing') {
      const activeDeck = this.state.decks[outDeckId];
      if (!activeDeck.track) return;
      const sr = Math.max(8000, activeDeck.track.sampleRate);
      const posSec = activeDeck.playheadSample / sr;
      const durSec =
        activeDeck.track.durationSeconds || activeDeck.track.totalSamples / sr;
      const remSec = Math.max(0, durSec - posSec);
      const winSec = getVibeTransitionWindowSec(am.vibe, durSec);

      if (remSec <= winSec && am.queueTrackIds.length >= 2) {
        const nextIdx = (am.queueIndex + 1) % am.queueTrackIds.length;
        const nextTrack = this.findTrackById(am.queueTrackIds[nextIdx]);
        if (nextTrack) {
          this.beginAutoMixTransition(nextTrack, winSec, nextIdx);
        }
      }
      return;
    }

    if (this.transitionLoadingLock) {
      if (performance.now() - this.transitionLoadingLock.startedMs < 8000) {
        return;
      }
      this.transitionLoadingLock = null;
    }

    // Active transition interpolation
    const t = Math.min(1, am.transitionProgress + dt / Math.max(1, am.transitionDurationSec));
    const rem = Math.max(0, (1 - t) * am.transitionDurationSec);

    let faderOut = Math.cos(t * Math.PI * 0.5);
    let faderIn = Math.sin(t * Math.PI * 0.5);
    let lowOut = t < 0.3 ? 0 : -24 * ((t - 0.3) / 0.7);
    let lowIn = t < 0.45 ? -22 : -22 * (1 - (t - 0.45) / 0.55);
    let filterOut = 0;
    let echoOut = 0;
    let drumsOut = 1;
    let bassOut = 1;
    let vocalsOut = 1;

    if (am.vibe === 'party_drop') {
      echoOut = t < 0.6 ? (t / 0.6) * 0.35 : 0.35 * (1 - (t - 0.6) / 0.4);
      filterOut = t < 0.65 ? (t / 0.65) * 0.42 : 0.42;
      faderOut = t < 0.55 ? 1 - 0.25 * (t / 0.55) : Math.max(0, 0.75 * (1 - (t - 0.55) / 0.45));
      faderIn = t < 0.5 ? 0.35 * (t / 0.5) : 0.35 + 0.65 * ((t - 0.5) / 0.5);
      lowOut = t > 0.5 ? -24 * ((t - 0.5) / 0.5) : 0;
      lowIn = t < 0.52 ? -24 : 0;
    } else if (am.vibe === 'vocal_mashup') {
      faderOut = t < 0.85 ? 1 - 0.15 * (t / 0.85) : Math.max(0, 0.85 * (1 - (t - 0.85) / 0.15));
      faderIn = Math.min(1, t / 0.35);
      drumsOut = t < 0.25 ? 1 - t / 0.25 : 0;
      bassOut = t < 0.2 ? 1 - t / 0.2 : 0;
      vocalsOut = t < 0.82 ? 1.0 : Math.max(0, 1 - (t - 0.82) / 0.18);
      echoOut = t > 0.2 && t < 0.9 ? 0.22 : 0;
      lowOut = -18 * Math.min(1, t * 2.5);
      lowIn = t < 0.25 ? -16 * (1 - t / 0.25) : 0;
    } else if (am.vibe === 'chill_radio') {
      faderOut = Math.pow(Math.cos(t * Math.PI * 0.5), 1.35);
      faderIn = Math.pow(Math.sin(t * Math.PI * 0.5), 1.35);
      lowOut = -10 * t;
      lowIn = -10 * (1 - t);
    }

    const outDeck = this.state.decks[outDeckId];
    const inDeck = this.state.decks[inDeckId];
    const nextDecks = {
      ...this.state.decks,
      [outDeckId]: {
        ...outDeck,
        channelFader: faderOut,
        eqLowDb: lowOut,
        filterBipolar: filterOut,
        dubEchoSend: echoOut,
      },
      [inDeckId]: {
        ...inDeck,
        channelFader: faderIn,
        eqLowDb: lowIn,
      },
    };

    const nowMs = performance.now();
    if (nowMs - this.lastAutoMixRtDispatchMs >= 33 && t < 1) {
      this.lastAutoMixRtDispatchMs = nowMs;
      const rOut = toRustDeck(outDeckId);
      const rIn = toRustDeck(inDeckId);
      const batch: Array<Record<string, unknown>> = [];
      const pushDelta = (
        key: string,
        val: number,
        eps: number,
        cmd: Record<string, unknown>,
      ) => {
        const prev = this.lastAutoMixCmdSnapshot[key];
        if (prev === undefined || Math.abs(prev - val) > eps) {
          this.lastAutoMixCmdSnapshot[key] = val;
          batch.push(cmd);
        }
      };

      pushDelta('fOut', faderOut, 0.002, {
        type: 'set_channel_fader',
        deck: rOut,
        value: faderOut,
        from_hardware: false,
      });
      pushDelta('fIn', faderIn, 0.002, {
        type: 'set_channel_fader',
        deck: rIn,
        value: faderIn,
        from_hardware: false,
      });
      pushDelta('lOut', lowOut, 0.05, {
        type: 'set_eq_band_db',
        deck: rOut,
        band: 'low',
        db: lowOut,
        from_hardware: false,
      });
      pushDelta('lIn', lowIn, 0.05, {
        type: 'set_eq_band_db',
        deck: rIn,
        band: 'low',
        db: lowIn,
        from_hardware: false,
      });
      pushDelta('fltOut', filterOut, 0.003, {
        type: 'set_filter_norm',
        deck: rOut,
        norm: filterOut,
        from_hardware: false,
      });
      pushDelta('echoOut', echoOut, 0.003, {
        type: 'set_dub_echo_send',
        deck: rOut,
        send: echoOut,
      });
      if (am.vibe === 'vocal_mashup') {
        pushDelta('drumsOut', drumsOut, 0.003, {
          type: 'set_stem_gain',
          deck: rOut,
          stem: 'drums',
          gain: drumsOut,
          from_hardware: false,
        });
        pushDelta('bassOut', bassOut, 0.003, {
          type: 'set_stem_gain',
          deck: rOut,
          stem: 'bass',
          gain: bassOut,
          from_hardware: false,
        });
        pushDelta('vocalsOut', vocalsOut, 0.003, {
          type: 'set_stem_gain',
          deck: rOut,
          stem: 'vocals',
          gain: vocalsOut,
          from_hardware: false,
        });
      }
      if (batch.length > 0) {
        engineBridge.dispatchRtCommandsBatch(batch);
      }
    }

    if (t >= 1) {
      this.lastAutoMixCmdSnapshot = {};
      const completionBatch: Array<Record<string, unknown>> = [];
      if (this.state.decks[outDeckId].transportState === 'PLAYING_LATCHED') {
        this.markLocalDeckCommand(outDeckId);
        completionBatch.push({
          type: 'play_toggle',
          deck: toRustDeck(outDeckId),
          shift_override: true,
        });
      }
      completionBatch.push(...this.buildDeckUnityCommands(outDeckId, 0.0));
      completionBatch.push(...this.buildDeckUnityCommands(inDeckId, 1.0));
      completionBatch.push({ type: 'set_master_deck', deck: toRustDeck(inDeckId) });
      engineBridge.dispatchRtCommandsBatch(completionBatch);

      this.state = { ...this.state, decks: nextDecks };
      if (this.state.decks[outDeckId].transportState === 'PLAYING_LATCHED') {
        this.updateDeck(outDeckId, (d) => ({ ...d, transportState: 'PAUSED_AWAY' }));
      }
      this.resetDeckUnity(outDeckId, 0.0, false);
      this.resetDeckUnity(inDeckId, 1.0, false);
      this.setMasterDeck(inDeckId);

      const curIdx = am.queueIndex;
      const nextFollowId =
        am.queueTrackIds.length >= 2
          ? am.queueTrackIds[(curIdx + 1) % am.queueTrackIds.length]
          : null;
      const nextFollowTrack = this.findTrackById(nextFollowId);
      if (nextFollowTrack && am.queueTrackIds.length >= 2) {
        this.loadTrackToDeck(outDeckId, nextFollowTrack, true);
        this.resetDeckUnity(outDeckId, 0.0, false);
      }

      const promotedTrack = this.state.decks[inDeckId].track;
      const durSec = promotedTrack?.durationSeconds ?? 40;
      const winSec = getVibeTransitionWindowSec(am.vibe, durSec);
      this.commit({
        ...this.state,
        autoMix: {
          ...this.state.autoMix,
          activeDeck: inDeckId,
          runState: 'playing',
          transitionProgress: 0,
          transitionRemainingSec: 0,
          transitionTargetTrackId: nextFollowId,
          transitionDurationSec: winSec,
          transitionStartSec: Math.max(0, durSec - winSec),
          plainEnglishReason: `Playing ${promotedTrack?.title ?? 'Next Track'} · Auto-Carve vocal guard active`,
        },
      });
      return;
    }

    this.commitStateThrottled({
      ...this.state,
      autoMix: {
        ...this.state.autoMix,
        transitionProgress: t,
        transitionRemainingSec: Number(rem.toFixed(1)),
      },
      decks: nextDecks,
    });
  }

  public setAutoCarve(
    enabled: boolean,
    vocalDuckDb = this.state.autoCarve.vocalDuckDb,
    bassDuckDb = this.state.autoCarve.bassDuckDb,
  ): void {
    const vMag = Math.max(0, Math.min(9, Math.abs(Number(vocalDuckDb))));
    const bMag = Math.max(0, Math.min(9, Math.abs(Number(bassDuckDb))));
    this.lastAutoCarveCmdMs = performance.now();
    this.commit({
      ...this.state,
      autoCarve: {
        ...this.state.autoCarve,
        enabled,
        vocalDuckDb: vMag,
        bassDuckDb: bMag,
        activeVocalDuckDb: enabled ? Math.abs(this.state.autoCarve.activeVocalDuckDb) : 0,
        activeBassDuckDb: enabled ? Math.abs(this.state.autoCarve.activeBassDuckDb) : 0,
      },
    });
    engineBridge.dispatchRtCommand({
      type: 'set_auto_carve',
      enabled,
      vocal_duck_db: -vMag,
      bass_duck_db: -bMag,
    });
  }

  public seekDeckToBar(deckId: DeckId, bar: number, shiftOverride = false): boolean {
    const deck = this.state.decks[deckId];
    if (!deck.track) return false;
    const samplesPerBar = (deck.track.sampleRate * 60 * 4) / Math.max(60, deck.track.bpm || 126);
    const targetSample = Math.max(0, Math.round((Math.max(1, bar) - 1) * samplesPerBar));
    return this.seekOverviewNeedleDrop(deckId, targetSample, shiftOverride);
  }

  public stageCustomChoreography(opts: {
    sourceDeck?: DeckId;
    targetDeck?: DeckId;
    durationBeats?: number;
    headline?: string;
    points?: GhostCurvePoint[];
    choreographyLanes?: ChoreographyLane[];
    vocalClashScore?: number;
    autoCarveRecommended?: boolean;
  }): void {
    const src = opts.sourceDeck ?? 'A';
    const tgt = opts.targetDeck ?? 'B';
    const durationBeats = opts.durationBeats ?? 64;
    const headline =
      opts.headline ?? `${Math.round(durationBeats / 4)}-bar AI Stem Choreography (${src} -> ${tgt})`;
    const deckSrc = this.state.decks[src];
    this.lastGhostActionMs = performance.now();
    const nextGhost: GhostTransitionState = {
      ...this.state.ghostTransition,
      sourceDeck: src,
      targetDeck: tgt,
      durationBeats,
      headline,
      status: 'STAGED',
      startSampleDeckA: deckSrc.playheadSample,
      progress: 0,
      points:
        opts.points && opts.points.length >= 2
          ? opts.points
          : this.state.ghostTransition.points,
      choreographyLanes: opts.choreographyLanes,
      vocalClashScore: opts.vocalClashScore,
      autoCarveRecommended: opts.autoCarveRecommended,
      humanOverrideMask: 0,
    };
    this.commit({
      ...this.state,
      manualOverrideActive: false,
      ghostTransition: nextGhost,
    });
    engineBridge.dispatchRtCommand({ type: 'clear_manual_override' });
    void engineBridge.stageTransaction({
      sourceDeck: src,
      targetDeck: tgt,
      durationBeats,
      headline,
      points: nextGhost.points,
    });
  }

  /**
   * Beat-Quantized AI Ghost-Fader Lifecycle: Stage -> Arm (Enter) -> Abort (Esc) -> Panic (Shift+Esc)
   */
  public stageGhostTransition(opts?: {
    sourceDeck?: DeckId;
    targetDeck?: DeckId;
    durationBeats?: number;
    headline?: string;
  }): void {
    const src = opts?.sourceDeck ?? this.state.ghostTransition.sourceDeck ?? 'A';
    const tgt = opts?.targetDeck ?? this.state.ghostTransition.targetDeck ?? 'B';
    const durationBeats = opts?.durationBeats ?? this.state.ghostTransition.durationBeats ?? 64;
    const headline =
      opts?.headline ??
      `${Math.round(durationBeats / 4)}-bar Equal-Power Bass Swap (${src} -> ${tgt})`;
    const deckSrc = this.state.decks[src];
    this.lastGhostActionMs = performance.now();
    const nextGhost: GhostTransitionState = {
      ...this.state.ghostTransition,
      sourceDeck: src,
      targetDeck: tgt,
      durationBeats,
      headline,
      status: 'STAGED',
      startSampleDeckA: deckSrc.playheadSample,
      progress: 0,
      humanOverrideMask: 0,
    };
    this.commit({
      ...this.state,
      manualOverrideActive: false,
      ghostTransition: nextGhost,
    });
    void engineBridge
      .stageTransaction({
        sourceDeck: nextGhost.sourceDeck,
        targetDeck: nextGhost.targetDeck,
        durationBeats: nextGhost.durationBeats,
        points: nextGhost.points,
        headline: nextGhost.headline,
      })
      .then((res) => {
        if (res) {
          this.activeNativeGhostTxId = res.txId;
        }
      })
      .catch(() => {
        // Ignore when running standalone without native IPC
      });
  }

  public approveGhostTransition(): void {
    if (this.state.ghostTransition.status !== 'STAGED') return;
    this.lastGhostActionMs = performance.now();
    this.commit({
      ...this.state,
      manualOverrideActive: false,
      ghostTransition: {
        ...this.state.ghostTransition,
        status: 'ARMED',
        progress: 0,
        humanOverrideMask: this.state.ghostTransition.humanOverrideMask,
      },
    });
    void engineBridge.approveTransaction(this.activeNativeGhostTxId ?? undefined);
  }

  public setGhostCurvePoints(points: GhostCurvePoint[]): void {
    if (points.length < 2) return;
    const sanitized = points.map((p) => ({
      t: Math.max(0, Math.min(1, p.t)),
      deckAFader: Math.max(0, Math.min(1, p.deckAFader)),
      deckBFader: Math.max(0, Math.min(1, p.deckBFader)),
      deckALowDb: Math.max(-26, Math.min(6, p.deckALowDb)),
      deckBLowDb: Math.max(-26, Math.min(6, p.deckBLowDb)),
    }));
    this.commit({
      ...this.state,
      ghostTransition: {
        ...this.state.ghostTransition,
        points: sanitized,
      },
    });
    if (this.state.ghostTransition.status === 'STAGED') {
      const gt = this.state.ghostTransition;
      void engineBridge
        .stageTransaction({
          sourceDeck: gt.sourceDeck,
          targetDeck: gt.targetDeck,
          durationBeats: gt.durationBeats,
          points: sanitized,
          headline: gt.headline,
        })
        .then((res) => {
          if (res) {
            this.activeNativeGhostTxId = res.txId;
          }
        })
        .catch(() => {});
    }
  }

  public abortGhostTransition(): void {
    if (this.state.ghostTransition.status === 'NONE') return;
    const txId = this.activeNativeGhostTxId ?? undefined;
    this.activeNativeGhostTxId = null;
    this.lastGhostActionMs = performance.now();
    this.commit({
      ...this.state,
      ghostTransition: {
        ...this.state.ghostTransition,
        status: 'NONE',
        progress: 0,
      },
    });
    void engineBridge.abortTransaction(txId);
  }

  /**
   * Shift + Esc: Emergency Hardware Panic Takeover
   * Instantly clears all staged/armed AI Ghost transitions, exits stuck Slip/Roll/Censor traps,
   * latches HumanOverrideBitmask to MANUAL, and leaves live deck playback running with 0 dropped samples.
   */
  public triggerHardwarePanic(): void {
    this.activeNativeGhostTxId = null;
    this.lastGhostActionMs = performance.now();
    const nextDecks = { ...this.state.decks };
    for (const id of ['A', 'B', 'C', 'D'] as DeckId[]) {
      const d = nextDecks[id];
      this.markLocalDeckCommand(id);
      nextDecks[id] = {
        ...d,
        slipMode: false,
        slipRollActive: false,
        censorActive: false,
        playheadSample: d.censorActive || d.slipRollActive ? d.slipPlayheadSample : d.playheadSample,
      };
    }

    this.commit({
      ...this.state,
      manualOverrideActive: true,
      ghostTransition: {
        ...this.state.ghostTransition,
        status: 'NONE',
        progress: 0,
        humanOverrideMask: OVERRIDE_ALL_MANUAL_PANIC,
      },
      decks: nextDecks,
    });
    engineBridge.dispatchRtCommand({ type: 'panic_override' });
  }

  public clearManualOverride(): void {
    this.lastGhostActionMs = performance.now();
    this.commit({
      ...this.state,
      manualOverrideActive: false,
      ghostTransition: {
        ...this.state.ghostTransition,
        humanOverrideMask: 0,
      },
    });
    engineBridge.dispatchRtCommand({ type: 'clear_manual_override' });
  }

  public setMcpCapability(key: keyof McpCapabilityConfig, enabled: boolean): void {
    this.commit({
      ...this.state,
      mcpCapabilities: {
        ...this.state.mcpCapabilities,
        [key]: enabled,
      },
    });
    if (key === 'control_live_transport_and_mixer') {
      engineBridge.setRequireExplicitApprove(!enabled);
    }
  }

  /**
   * Ingests 120 Hz live telemetry from the Native Rust 4-Thread Audio Engine (`opendj-napi.node`).
   */
  public ingestNativeTelemetry(pkt: LiveEngineTelemetryPacket): void {
    if (!pkt.nativeAddonLoaded) return;

    const now = performance.now();
    let decksChanged = false;
    let urgentDeckChange = false;
    const nextDecks = { ...this.state.decks };

    for (const id of ['A', 'B', 'C', 'D'] as DeckId[]) {
      const td = pkt.decks[id];
      const cur = nextDecks[id];
      if (!td) continue;

      const rejectedNow = pkt.onAirRejectedDecks.includes(id);
      const inLocalGrace = now - this.lastLocalDeckCmdMs[id] < 45;
      const isScrubbing = this.scrubbingDecks.has(id);

      const nextTransport =
        !td.loaded || inLocalGrace ? cur.transportState : td.transportState;
      const nextPlayhead =
        !td.loaded || isScrubbing ? cur.playheadSample : td.playheadSample;
      const nextSlipPlayhead =
        !td.loaded || isScrubbing ? cur.slipPlayheadSample : td.slipPlayheadSample;
      const peakNorm = dbfsToMeterNorm(td.peakDbfs);
      const rmsNorm = dbfsToMeterNorm(td.rmsDbfs);
      const nextClip = cur.clipLatched || td.peakDbfs >= -0.05;
      const nextLockNotice = rejectedNow ? 'ON-AIR LOCKED: HOLD SHIFT' : cur.lockNotice;

      // Sync Ghost-automated fader & Low EQ smoothly when ARMED and not in human grace window
      const ghostDriving = pkt.ghostStatus === 'ARMED' && !inLocalGrace;
      const nextFader = ghostDriving ? td.channelFader : cur.channelFader;
      const nextLowDb =
        ghostDriving && Number.isFinite(td.eqLowDb)
          ? Math.max(-26, Math.min(6, td.eqLowDb))
          : cur.eqLowDb;
      const nextMasterFlag = pkt.masterDeck ? pkt.masterDeck === id : cur.isMaster;
      const incomingOverdubs = Array.isArray(td.overdubs) ? td.overdubs : cur.overdubs;
      const overdubsChanged =
        incomingOverdubs.length !== cur.overdubs.length ||
        incomingOverdubs.some((od, idx) => {
          const prev = cur.overdubs[idx];
          return (
            !prev ||
            prev.slot !== od.slot ||
            prev.activeNow !== od.activeNow ||
            prev.muted !== od.muted ||
            Math.abs(prev.gain - od.gain) > 0.01
          );
        });

      if (
        nextTransport !== cur.transportState ||
        nextClip !== cur.clipLatched ||
        nextLockNotice !== cur.lockNotice ||
        nextMasterFlag !== cur.isMaster ||
        overdubsChanged
      ) {
        urgentDeckChange = true;
      }

      if (
        Math.abs(nextPlayhead - cur.playheadSample) > 0.5 ||
        Math.abs(nextSlipPlayhead - cur.slipPlayheadSample) > 0.5 ||
        nextTransport !== cur.transportState ||
        Math.abs(peakNorm - cur.peakMeterL) > 0.008 ||
        nextClip !== cur.clipLatched ||
        nextLockNotice !== cur.lockNotice ||
        Math.abs(nextFader - cur.channelFader) > 0.004 ||
        Math.abs(nextLowDb - cur.eqLowDb) > 0.15 ||
        nextMasterFlag !== cur.isMaster ||
        overdubsChanged
      ) {
        decksChanged = true;
        nextDecks[id] = {
          ...cur,
          transportState: nextTransport,
          playheadSample: nextPlayhead,
          slipPlayheadSample: nextSlipPlayhead,
          cueSample: !inLocalGrace && td.loaded ? td.cueSample : cur.cueSample,
          peakMeterL: peakNorm,
          peakMeterR: peakNorm,
          rmsMeterL: rmsNorm,
          rmsMeterR: rmsNorm,
          clipLatched: nextClip,
          lockNotice: nextLockNotice,
          channelFader: nextFader,
          eqLowDb: nextLowDb,
          isMaster: nextMasterFlag,
          overdubs: incomingOverdubs,
        };
      }
    }

    const driverMode: AudioDriverMode =
      pkt.backendMode === 'null_clock'
        ? 'Null Clock'
        : pkt.backendMode === 'core_audio'
          ? 'CoreAudio (macOS)'
          : pkt.backendMode === 'pipe_wire_alsa'
            ? 'PipeWire / ALSA'
            : detectDefaultDriverMode() !== 'WASAPI Shared'
              ? detectDefaultDriverMode()
              : pkt.backendMode === 'wasapi_exclusive'
                ? 'WASAPI Exclusive'
                : 'WASAPI Shared';

    const inGhostGrace = now - this.lastGhostActionMs < 120;
    const nextManualOverride = inGhostGrace
      ? this.state.manualOverrideActive
      : pkt.manualOverrideActive;
    let nextGhost = this.state.ghostTransition;
    if (!inGhostGrace) {
      const mergedMask = nextManualOverride
        ? OVERRIDE_ALL_MANUAL_PANIC
        : pkt.ghostStatus === 'NONE'
          ? 0
          : this.state.ghostTransition.humanOverrideMask | pkt.uiOverrideMask;
      if (
        pkt.ghostStatus !== nextGhost.status ||
        Math.abs(pkt.ghostProgress - nextGhost.progress) > 0.005 ||
        mergedMask !== nextGhost.humanOverrideMask
      ) {
        nextGhost = {
          ...nextGhost,
          status: pkt.ghostStatus,
          progress: pkt.ghostProgress,
          humanOverrideMask: mergedMask,
        };
      }
    }

    const liveMomentary =
      pkt.masterMomentaryLufs > -69
        ? Number(pkt.masterMomentaryLufs.toFixed(2))
        : this.state.decks.A.track?.integratedLufs ?? -14.0;
    const liveShortTerm =
      pkt.masterShortTermLufs > -69
        ? Number(pkt.masterShortTermLufs.toFixed(2))
        : this.state.decks.A.track?.integratedLufs ?? -14.0;
    const liveIntegrated =
      pkt.masterShortTermLufs > -69
        ? liveShortTerm
        : this.state.decks.A.track?.integratedLufs ?? -14.0;
    const liveDbtp =
      pkt.masterTruePeakDbtp > -119
        ? Number(pkt.masterTruePeakDbtp.toFixed(2))
        : this.state.decks.A.track?.truePeakDbtp ?? -1.0;

    const nextRecordingActive =
      typeof pkt.isRecording === 'boolean' ? pkt.isRecording : this.state.recordingActive;
    const nextAutoCarveEnabled = pkt.autoCarve
      ? performance.now() - this.lastAutoCarveCmdMs < 120
        ? this.state.autoCarve.enabled
        : pkt.autoCarve.enabled
      : this.state.autoCarve.enabled;
    const nextAutoCarveVocal = pkt.autoCarve
      ? Math.abs(pkt.autoCarve.activeVocalDuckDb)
      : this.state.autoCarve.activeVocalDuckDb;
    const nextAutoCarveBass = pkt.autoCarve
      ? Math.abs(pkt.autoCarve.activeBassDuckDb)
      : this.state.autoCarve.activeBassDuckDb;
    const autoCarveChanged =
      nextAutoCarveEnabled !== this.state.autoCarve.enabled ||
      Math.abs(nextAutoCarveVocal - this.state.autoCarve.activeVocalDuckDb) > 0.15 ||
      Math.abs(nextAutoCarveBass - this.state.autoCarve.activeBassDuckDb) > 0.15;

    const visualActive =
      this.state.masterDrawerOpen &&
      (Array.isArray(pkt.spectrumDb) || Array.isArray(pkt.vectorscopePairs));

    const urgentChange =
      !this.state.nativeEngineActive ||
      urgentDeckChange ||
      nextGhost.status !== this.state.ghostTransition.status ||
      nextGhost.humanOverrideMask !== this.state.ghostTransition.humanOverrideMask ||
      pkt.xruns !== this.state.xrunCount ||
      nextManualOverride !== this.state.manualOverrideActive ||
      nextRecordingActive !== this.state.recordingActive ||
      autoCarveChanged ||
      this.state.nativeBackendMode !== pkt.backendMode;

    // Zero idle commit churn when paused and visual drawer closed
    if (
      !urgentChange &&
      !decksChanged &&
      nextGhost === this.state.ghostTransition &&
      !visualActive
    ) {
      return;
    }

    const nextState: BoothEngineState = {
      ...this.state,
      nativeEngineActive: true,
      nativeBackendMode: pkt.backendMode,
      audioDriverMode: driverMode,
      sampleRateHz: pkt.sampleRateHz,
      bufferFrames: pkt.bufferFrames,
      sampleClock: pkt.sampleClock,
      callbacksExecuted: pkt.callbacksExecuted,
      callbackP50Us: pkt.p50Us,
      callbackP99Us: pkt.p99Us,
      callbackMaxUs: pkt.maxUs,
      masterBpm: pkt.masterBpm > 30 ? pkt.masterBpm : this.state.masterBpm,
      masterLufsIntegrated: liveIntegrated,
      masterLufsShortTerm: liveShortTerm,
      masterLufsMomentary: liveMomentary,
      masterDbtp: liveDbtp,
      phaseCorrelation:
        typeof pkt.phaseCorrelation === 'number'
          ? pkt.phaseCorrelation
          : this.state.phaseCorrelation,
      spectrumDb: Array.isArray(pkt.spectrumDb) ? pkt.spectrumDb : this.state.spectrumDb,
      vectorscopePairs: Array.isArray(pkt.vectorscopePairs)
        ? pkt.vectorscopePairs
        : this.state.vectorscopePairs,
      xrunCount: pkt.xruns,
      autoCarve: pkt.autoCarve
        ? {
            ...this.state.autoCarve,
            enabled: nextAutoCarveEnabled,
            activeVocalDuckDb: nextAutoCarveVocal,
            activeBassDuckDb: nextAutoCarveBass,
          }
        : this.state.autoCarve,
      recordingActive: nextRecordingActive,
      recordingElapsedSec:
        typeof pkt.recordedSeconds === 'number' && pkt.recordedSeconds > 0
          ? pkt.recordedSeconds
          : this.state.recordingElapsedSec,
      manualOverrideActive: nextManualOverride,
      ghostTransition: nextGhost,
      decks: decksChanged ? nextDecks : this.state.decks,
    };

    if (urgentChange) {
      this.lastTelemetryNotifyMs = now;
      this.commit(nextState);
    } else {
      this.commitStateThrottled(nextState, 32);
    }
  }

  /**
   * Real-time 120Hz animation tick advancing playing decks, meters, Vinyl brake, and armed Ghost curves
   * when running in standalone browser / headless Vitest fallback mode.
   * When `nativeEngineActive` is true, Rust Thread 1 (`cpal` WASAPI) is the single source of truth!
   */
  public stepFrame(dtSeconds: number): void {
    const dt = Math.min(0.1, Math.max(0, dtSeconds));
    if (dt === 0) return;

    if (this.state.nativeEngineActive) {
      if (this.state.recordingActive) {
        this.commitStateThrottled({
          ...this.state,
          recordingElapsedSec: this.state.recordingElapsedSec + dt,
        });
      }
      this.stepAutoMixDirector(dt);
      return;
    }

    let mutated = false;
    const nextDecks = { ...this.state.decks };

    for (const id of ['A', 'B', 'C', 'D'] as DeckId[]) {
      const d = nextDecks[id];
      if (!d.track) continue;

      const sr = d.track.sampleRate;
      const pitchRatio = 1 + d.pitchPctSw / 100;
      const isPlaying =
        d.transportState === 'PLAYING_LATCHED' ||
        d.transportState === 'CUE_PREVIEW_HOLD' ||
        d.transportState === 'STUTTER_HOLD' ||
        d.transportState === 'VINYL_BRAKING';

      if (isPlaying) {
        mutated = true;
        let effectiveRatio = pitchRatio;

        if (d.transportState === 'VINYL_BRAKING') {
          const nextProg = Math.min(1, d.vinylBrakeProgress + (dt * 1000) / Math.max(50, d.vinylBrakeDurationMs));
          effectiveRatio = pitchRatio * Math.pow(1 - nextProg, 1.8);
          if (nextProg >= 1) {
            nextDecks[id] = {
              ...d,
              transportState: 'PAUSED_AWAY',
              vinylBrakeProgress: 0,
              peakMeterL: 0,
              peakMeterR: 0,
              rmsMeterL: 0,
              rmsMeterR: 0,
            };
            continue;
          }
          nextDecks[id] = { ...d, vinylBrakeProgress: nextProg };
        }

        const forwardSamples = dt * sr * effectiveRatio;
        let nextSlip = Math.min(d.track.totalSamples, d.slipPlayheadSample + forwardSamples);
        let nextPlayhead = d.censorActive
          ? Math.max(0, d.playheadSample - forwardSamples)
          : d.playheadSample + forwardSamples;

        if (d.loopActive && d.loopOutSample > d.loopInSample) {
          if (nextPlayhead >= d.loopOutSample) {
            const span = d.loopOutSample - d.loopInSample;
            nextPlayhead = d.loopInSample + ((nextPlayhead - d.loopInSample) % span);
          }
        } else if (
          d.savedLoopAutoEngage &&
          d.loopOutSample > d.loopInSample &&
          d.playheadSample < d.loopInSample &&
          nextPlayhead >= d.loopInSample
        ) {
          nextDecks[id] = { ...nextDecks[id], loopActive: true };
        }

        if (nextPlayhead >= d.track.totalSamples) {
          nextPlayhead = d.track.totalSamples;
          nextSlip = d.track.totalSamples;
          nextDecks[id] = {
            ...nextDecks[id],
            playheadSample: nextPlayhead,
            slipPlayheadSample: nextSlip,
            transportState: 'PAUSED_AWAY',
            peakMeterL: 0,
            peakMeterR: 0,
            rmsMeterL: 0,
            rmsMeterR: 0,
          };
          continue;
        }

        // Dynamic Peak/RMS meter envelope tied to beat phase + trim + EQ
        const spb = (sr * 60) / d.track.bpm;
        const beatPhase = (nextPlayhead % spb) / spb;
        const transient = Math.exp(-beatPhase * 5.2);
        const trimGain = Math.pow(10, d.trimDb / 20);
        const lowFactor = d.killLow ? 0.35 : Math.pow(10, d.eqLowDb / 40);
        const rawLevel = Math.min(1.15, (0.48 + 0.38 * transient) * trimGain * lowFactor);
        const peakL = Math.min(1.08, rawLevel * (0.96 + 0.04 * Math.sin(nextPlayhead * 0.0005)));
        const peakR = Math.min(1.08, rawLevel * (0.96 + 0.04 * Math.cos(nextPlayhead * 0.0005)));

        nextDecks[id] = {
          ...nextDecks[id],
          playheadSample: nextPlayhead,
          slipPlayheadSample: d.slipMode || d.censorActive || d.slipRollActive ? nextSlip : nextPlayhead,
          peakMeterL: peakL,
          peakMeterR: peakR,
          rmsMeterL: peakL * 0.74,
          rmsMeterR: peakR * 0.74,
          clipLatched: d.clipLatched || peakL > 1.0 || peakR > 1.0,
        };
      } else if (d.peakMeterL > 0.005 || d.peakMeterR > 0.005) {
        mutated = true;
        const decay = Math.exp(-dt * 14);
        nextDecks[id] = {
          ...d,
          peakMeterL: d.peakMeterL * decay,
          peakMeterR: d.peakMeterR * decay,
          rmsMeterL: d.rmsMeterL * decay,
          rmsMeterR: d.rmsMeterR * decay,
        };
      }
    }

    let nextGhost = this.state.ghostTransition;
    if (nextGhost.status === 'ARMED') {
      mutated = true;
      const spb = ((nextDecks.A.track?.sampleRate ?? 48000) * 60) / this.state.masterBpm;
      const durationSec = (nextGhost.durationBeats * spb) / (nextDecks.A.track?.sampleRate ?? 48000);
      const nextProg = Math.min(1, nextGhost.progress + dt / Math.max(1, durationSec));

      // Evaluate Ghost Bezier/piecewise curve ONLY on lanes NOT overridden by human touch!
      const mask = nextGhost.humanOverrideMask;
      const interp = sampleGhostCurve(nextGhost.points, nextProg);

      if ((mask & OVERRIDE_LANE_DECK_A_FADER) === 0) {
        nextDecks.A = { ...nextDecks.A, channelFader: interp.deckAFader };
      }
      if ((mask & OVERRIDE_LANE_DECK_B_FADER) === 0) {
        nextDecks.B = { ...nextDecks.B, channelFader: interp.deckBFader };
      }
      if ((mask & OVERRIDE_LANE_DECK_A_LOW) === 0) {
        nextDecks.A = { ...nextDecks.A, eqLowDb: interp.deckALowDb };
      }
      if ((mask & OVERRIDE_LANE_DECK_B_LOW) === 0) {
        nextDecks.B = { ...nextDecks.B, eqLowDb: interp.deckBLowDb };
      }

      nextGhost = {
        ...nextGhost,
        progress: nextProg,
        status: nextProg >= 1 ? 'NONE' : 'ARMED',
      };
    }

    let nextRecSec = this.state.recordingElapsedSec;
    if (this.state.recordingActive) {
      mutated = true;
      nextRecSec += dt;
    }

    if (mutated) {
      this.commit({
        ...this.state,
        recordingElapsedSec: nextRecSec,
        ghostTransition: nextGhost,
        decks: nextDecks,
      });
    }

    this.stepAutoMixDirector(dt);
  }
}

function sampleGhostCurve(
  points: GhostTransitionState['points'],
  t: number,
): { deckAFader: number; deckBFader: number; deckALowDb: number; deckBLowDb: number } {
  if (points.length === 0) {
    return { deckAFader: 1, deckBFader: 1, deckALowDb: 0, deckBLowDb: 0 };
  }
  const clamped = Math.max(0, Math.min(1, t));
  for (let i = 0; i < points.length - 1; i++) {
    const p0 = points[i];
    const p1 = points[i + 1];
    if (clamped >= p0.t && clamped <= p1.t) {
      const u = (clamped - p0.t) / Math.max(0.0001, p1.t - p0.t);
      // Smooth Hermite S-curve ease
      const s = u * u * (3 - 2 * u);
      return {
        deckAFader: p0.deckAFader + (p1.deckAFader - p0.deckAFader) * s,
        deckBFader: p0.deckBFader + (p1.deckBFader - p0.deckBFader) * s,
        deckALowDb: p0.deckALowDb + (p1.deckALowDb - p0.deckALowDb) * s,
        deckBLowDb: p0.deckBLowDb + (p1.deckBLowDb - p0.deckBLowDb) * s,
      };
    }
  }
  const last = points[points.length - 1];
  return {
    deckAFader: last.deckAFader,
    deckBFader: last.deckBFader,
    deckALowDb: last.deckALowDb,
    deckBLowDb: last.deckBLowDb,
  };
}
