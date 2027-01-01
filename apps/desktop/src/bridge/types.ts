export type DeckId = 'A' | 'B' | 'C' | 'D';
export type ViewId = 'automix' | 'F1' | 'F2' | 'F3';
export type ThemeMode = 'dark';
export type MixVibeId = 'smooth_blend' | 'party_drop' | 'vocal_mashup' | 'chill_radio';
export type AutoMixRunState = 'idle' | 'playing' | 'transitioning' | 'paused';
export type OverdubSourceMode = 'generate' | 'extract_stem';
export type OverdubStemType = 'other' | 'vocals' | 'drums' | 'bass';
export type OverdubInstrument =
  | 'electric_guitar'
  | 'drums'
  | 'guitar_and_drums'
  | 'stem_other'
  | 'stem_vocals'
  | 'stem_drums'
  | 'stem_bass';
export type OverdubStyle =
  | 'match_singer'
  | 'clean_ambient'
  | 'blues_crunch'
  | 'rock_lead'
  | 'tight_groove';
export type OverdubVramMode = 'auto' | 'fast_6gb' | 'stream_4gb' | 'instant_dsp';

export interface OverdubSlotTelemetry {
  slot: number;
  loaded: boolean;
  label: string;
  instrument: OverdubInstrument | string;
  startSec: number;
  durationSec: number;
  gain: number;
  muted: boolean;
  activeNow: boolean;
  engineUsed?: 'neural_gpu' | 'instant_dsp';
  singerTone?: string;
  detectedKey?: string;
  peakVramMb?: number;
  filePath?: string;
  trackId?: string;
  sourceMode?: OverdubSourceMode;
  stemType?: OverdubStemType;
  donorKey?: string;
  semitoneShift?: number;
}

export interface OverdubRuntimeStatus {
  neuralReady: boolean;
  deviceName: string;
  totalVramMb: number;
  recommendedVramMode: OverdubVramMode;
  modelsCached: boolean;
  installDir: string;
  workerPath: string | null;
  setupScriptPath: string | null;
}

export interface OverdubProgressEvent {
  jobId: string;
  stage: string;
  pct: number;
  message: string;
  vramMb?: number;
  peakVramMb?: number;
  singerToneClass?: string;
  detectedKey?: string;
  detectedBpm?: number;
  mode?: OverdubSourceMode;
  donorKey?: string;
  donorBpm?: number;
  semitoneShift?: number;
  done?: boolean;
  cancelled?: boolean;
  error?: string;
}

export interface DonorPickResult {
  canceled: boolean;
  filePath?: string;
  title?: string;
  durationSec?: number;
}

export interface OverdubGenerateRequest {
  deckId: DeckId;
  trackId?: string;
  startSec: number;
  endSec: number;
  instrument: OverdubInstrument;
  style: OverdubStyle;
  vramMode: OverdubVramMode;
  gain?: number;
  slot?: number;
  sourceMode?: OverdubSourceMode;
  sourceAudioPath?: string;
  sourceTitle?: string;
  sourceStartSec?: number;
  sourceEndSec?: number;
  stemType?: OverdubStemType;
  autoMatchKey?: boolean;
  autoMatchBpm?: boolean;
}

export interface OverdubGenerateResult {
  ok: boolean;
  slot?: number;
  filePath?: string;
  label?: string;
  instrument?: OverdubInstrument;
  startSec?: number;
  durationSec?: number;
  engineUsed?: 'neural_gpu' | 'instant_dsp';
  singerTone?: string;
  detectedKey?: string;
  detectedBpm?: number;
  peakVramMb?: number;
  sourceMode?: OverdubSourceMode;
  stemType?: OverdubStemType;
  donorKey?: string;
  donorBpm?: number;
  semitoneShift?: number;
  stretchRatio?: number;
  error?: string;
}
export type AudioDriverMode =
  | 'CoreAudio (macOS)'
  | 'PipeWire / ALSA'
  | 'WASAPI Shared'
  | 'WASAPI Exclusive'
  | 'Null Clock';

export type TransitionTechniqueId =
  | 'lr24_eq_swap'
  | 'varispeed_ramp'
  | 'half_double_pivot'
  | 'drum_reset_bar'
  | 'pedal_drone'
  | 'riser_freeze_colddrop'
  | string;

export interface PlanVerifiedTransitionRequest {
  trackAPath?: string;
  trackBPath?: string;
  trackAId?: string;
  trackBId?: string;
  anchorBar?: number;
  anchorDeck?: DeckId;
  applyToEngine?: boolean;
  forceApply?: boolean;
}

export interface BadMixReport {
  passed: boolean;
  failures?: string[];
  warnings?: string[];
  metrics?: Record<string, unknown>;
}

export interface VerifiedTransitionPlanData {
  technique?: TransitionTechniqueId;
  anchor_bar?: number;
  anchor_deck?: string;
  duration_bars?: number;
  summary?: string;
  [key: string]: unknown;
}

export interface PlanVerifiedTransitionResult {
  ok: boolean;
  appliedToEngine?: boolean;
  separation_policy?: Record<string, unknown>;
  collision_matrix?: Record<string, unknown>;
  transition_plan?: VerifiedTransitionPlanData;
  bad_mix_report?: BadMixReport;
  error?: string;
}

export interface SurTaalAnalyzeRequest {
  track_path: string;
  vocals_path?: string;
  bpm_hint?: number;
  is_vocal_stem?: boolean;
}

export interface SurTaalAuditRequest {
  mashup_wav_path?: string;
  plan_json_path?: string;
  host_master_path?: string;
  host_vocals_path?: string;
}

export interface SurTaalBuildRequest {
  host_master_path?: string;
  host_vocals_path?: string;
  host_bpm?: number;
  target_key?: { pc: number; mode: 'minor' | 'major' };
  target_scale_pcs?: number[];
  donor_specs?: Array<Record<string, unknown>>;
  track_pool?: Array<Record<string, unknown>>;
  auto_select_host?: boolean;
  output_wav_path?: string;
  output_mp3_path?: string;
  plan_output_path?: string;
  report_json_path?: string;
  target_lufs?: number;
  ceiling_dbtp?: number;
  unmask_depth_db?: number;
  render?: boolean;
  [key: string]: unknown;
}

export interface SurTaalToolResult {
  ok?: boolean;
  refused?: boolean;
  error_code?: string;
  message?: string;
  missing_donors?: string[];
  pair_refusals?: Array<Record<string, unknown>>;
  compatible_subsets?: Array<Record<string, unknown>>;
  passed?: boolean;
  error?: string;
  [key: string]: unknown;
}

export interface VerifiedTransitionBadgeState {
  technique: TransitionTechniqueId;
  label: string;
  passed: boolean;
  anchorBar: number;
  summary?: string;
}

export interface AutoMixState {
  queueTrackIds: string[];
  queueIndex: number;
  activeDeck: 'A' | 'B';
  runState: AutoMixRunState;
  vibe: MixVibeId;
  transitionProgress: number;
  transitionRemainingSec: number;
  transitionTargetTrackId: string | null;
  transitionDurationSec: number;
  transitionStartSec: number;
  plainEnglishReason: string;
  smartOrdered: boolean;
  aiPromptNotice: string | null;
  verifiedPlan?: VerifiedTransitionBadgeState | null;
}

export type TransportState =
  | 'UNLOADED'
  | 'STOPPED_AT_CUE'
  | 'CUE_PREVIEW_HOLD'
  | 'PLAYING_LATCHED'
  | 'PAUSED_AWAY'
  | 'STUTTER_HOLD'
  | 'CUP_ARMED'
  | 'VINYL_BRAKING'
  | 'VINYL_SPINUP';

export type SyncMode = 'Tempo' | 'Beat' | 'Phrase';
export type QuantizeGrid = '1/16' | '1/8' | '1/4' | '1/2' | '1' | '4';
export type DeckQuantizeMode = 'Global' | 'ON' | 'OFF';
export type PitchRangePct = 6 | 10 | 16 | 100;
export type CrossfaderCurve = 'scratch_1mm' | 'linear' | 'const_3db' | 'smooth_4_5db';
export type PadMode = 'hot_cue' | 'auto_loop' | 'slip_roll' | 'stems';
export type StemId = 'drums' | 'bass' | 'vocals' | 'other';
export type MipmapLevelSamples = 128 | 512 | 4096 | 32768;

export interface PhraseSegment {
  label: 'Intro' | 'Verse' | 'Build' | 'Drop' | 'Breakdown' | 'Outro';
  startSample: number;
  endSample: number;
}

export type AiProviderId =
  | 'acoustic_solver'
  | 'anthropic'
  | 'openai'
  | 'gemini'
  | 'openrouter'
  | 'ollama';

export interface AcousticBarFeature {
  barIndex: number;
  startSample: number;
  endSample: number;
  rmsDb: number;
  subBassEnergy: number;
  vocalPresence: number;
  percussiveEnergy: number;
}

export interface ChoreographyKeyframe {
  t: number; // 0..1
  value: number;
}

export interface ChoreographyLane {
  deck: DeckId;
  parameter:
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
  keyframes: ChoreographyKeyframe[];
}

export interface TransitionAnalysisResult {
  fromDeck: DeckId;
  toDeck: DeckId;
  overlapBars: number;
  recommendedOutBar: number;
  recommendedInBar: number;
  recommendedKeyShiftSemitones: number;
  harmonicRelation: string;
  harmonicScore: number;
  vocalClashScore: number;
  resolvedVocalClashScore: number;
  vocalClashBars: number[];
  bassClashScore: number;
  tempoDeltaBpm: number;
  recommendAutoCarve: boolean;
  rationale: string;
  choreographyLanes: ChoreographyLane[];
  points: GhostCurvePoint[];
}

export interface AutoCarveState {
  enabled: boolean;
  vocalDuckDb: number;
  bassDuckDb: number;
  activeVocalDuckDb: number;
  activeBassDuckDb: number;
}

export interface AiAgentStep {
  id: string;
  stepType: 'tool_call' | 'tool_result' | 'assistant_text';
  toolName?: string;
  summary: string;
  timestampMs: number;
}

export interface AiAgentRunRequest {
  prompt: string;
  provider?: AiProviderId;
  endpointUrl?: string;
  modelName?: string;
  history?: Array<{ role: 'user' | 'assistant'; content: string }>;
}

export interface AiAgentRunResponse {
  ok: boolean;
  providerUsed: AiProviderId;
  assistantText: string;
  steps: AiAgentStep[];
  error?: string;
}

export interface ExternalMcpClientStatus {
  id: 'claude-desktop' | 'cursor' | 'claude-code' | 'codex-cli';
  name: string;
  configPath: string;
  detected: boolean;
  connected: boolean;
  error?: string;
}

export interface StemCacheInfo {
  activeEngineLabel: string;
  demucsAvailable: boolean;
  demucsVersion?: string;
  cacheDir: string;
  cachedTrackIds: string[];
}

export interface SetTransitionPlan {
  index: number;
  fromTrackId: string;
  toTrackId: string;
  fromTitle: string;
  toTitle: string;
  harmonicRelation: string;
  harmonicScore: number;
  vocalClashScore: number;
  recommendedOutBar: number;
  recommendedInBar: number;
  recommendedKeyShift: number;
  recommendAutoCarve: boolean;
  overlapBars: number;
  rationale: string;
  points: GhostCurvePoint[];
  choreographyLanes: ChoreographyLane[];
}

export interface SetArchitectPlan {
  orderedTrackIds: string[];
  transitions: SetTransitionPlan[];
  averageHarmonicScore: number;
  maxVocalClashScore: number;
  summary: string;
}

export interface TrackMetadata {
  id: string;
  filePath: string;
  fileName: string;
  title: string;
  artist: string;
  sampleRate: number;
  channels: number;
  bitsPerSample: number;
  totalSamples: number;
  durationSeconds: number;
  bpm: number;
  camelotKey: string;
  integratedLufs: number;
  truePeakDbtp: number;
  bitrateKbps: number;
  gridOffsetMs: number;
  stemsReady: boolean;
  phrases: PhraseSegment[];
  /** Packed [low, mid, high] triples (40 columns = 120 floats) for F1 120x18px micro-waveform */
  microWaveform: number[];
  acousticBars?: AcousticBarFeature[];
  optimalMixInBar?: number;
  optimalMixOutBar?: number;
}

export interface MipmapLevelData {
  samplesPerTexel: MipmapLevelSamples;
  texelCount: number;
  /**
   * 6 floats per texel: [minLow, maxLow, midRms, highRms, vocalRms, bassRms]
   * Backed by zero-copy SharedArrayBuffer when crossOriginIsolated is true.
   */
  buffer: SharedArrayBuffer | ArrayBuffer;
}

export interface TrackMipmapPyramid {
  trackId: string;
  sampleRate: number;
  totalSamples: number;
  levels: Record<MipmapLevelSamples, MipmapLevelData>;
  source?: 'native-napi' | 'ipc-wav' | 'synthetic-standalone';
}

export type NativeBackendMode =
  | 'wasapi_exclusive'
  | 'wasapi_shared'
  | 'core_audio'
  | 'pipe_wire_alsa'
  | 'null_clock'
  | 'js_fallback';

export interface DeckLoadResult {
  deckId: DeckId;
  track: TrackMetadata;
  pyramid: TrackMipmapPyramid;
  source: 'native-napi' | 'ipc-wav';
}

export interface LiveDeckTelemetry {
  deckId: DeckId;
  loaded: boolean;
  transportState: TransportState;
  playheadSample: number;
  slipPlayheadSample: number;
  cueSample: number;
  originalBpm: number;
  effectiveBpm: number;
  pitchRatio: number;
  phaseOffsetMs: number;
  beatPos: number;
  bar: number;
  channelFader: number;
  audibleWeight: number;
  onAirLocked: boolean;
  onAirRejections: number;
  eqLowDb: number;
  eqMidDb: number;
  eqHighDb: number;
  filterNorm: number;
  dubEchoSend?: number;
  pflCue: boolean;
  pitchPickupLocked: boolean;
  pitchPickupDelta: number;
  peakDbfs: number;
  rmsDbfs: number;
  integratedLufs: number;
  overdubs?: OverdubSlotTelemetry[];
}

export interface LiveEngineTelemetryPacket {
  nativeAddonLoaded: boolean;
  backendMode: NativeBackendMode;
  sampleClock: number;
  sampleRateHz: number;
  bufferFrames: number;
  callbacksExecuted: number;
  xruns: number;
  p50Us: number;
  p99Us: number;
  maxUs: number;
  masterBpm: number;
  masterDeck: DeckId | null;
  masterPeakDbfs: number;
  masterRmsDbfs: number;
  masterMomentaryLufs: number;
  masterShortTermLufs: number;
  masterTruePeakDbtp: number;
  phaseCorrelation?: number;
  spectrumDb?: number[];
  vectorscopePairs?: number[];
  isRecording?: boolean;
  recordedSeconds?: number;
  crossfaderPosition: number;
  manualOverrideActive: boolean;
  uiOverrideMask: number;
  ghostStatus: 'NONE' | 'STAGED' | 'ARMED';
  ghostTxId: string | null;
  ghostProgress: number;
  onAirRejectedDecks: DeckId[];
  autoCarve?: {
    enabled: boolean;
    activeVocalDuckDb: number;
    activeBassDuckDb: number;
  };
  decks: Record<DeckId, LiveDeckTelemetry>;
}

export interface GhostStageRequest {
  txId?: string;
  sourceDeck: DeckId;
  targetDeck: DeckId;
  durationBeats: number;
  points: GhostCurvePoint[];
  headline?: string;
}

export interface GhostStageResponse {
  txId: string;
  status: string;
  anchorBar: number;
}

export interface GhostCurvePoint {
  t: number; // 0.0 to 1.0 across transition window
  deckAFader: number;
  deckBFader: number;
  deckALowDb: number;
  deckBLowDb: number;
}

export interface GhostTransitionState {
  id: string;
  status: 'NONE' | 'STAGED' | 'ARMED';
  sourceDeck: DeckId;
  targetDeck: DeckId;
  headline: string;
  startSampleDeckA: number;
  durationBeats: number;
  progress: number;
  points: GhostCurvePoint[];
  choreographyLanes?: ChoreographyLane[];
  vocalClashScore?: number;
  autoCarveRecommended?: boolean;
  /** Bitmask of lanes yielded to human control within 2.67ms */
  humanOverrideMask: number;
}

export interface McpCapabilityConfig {
  read_library_and_analysis: boolean;
  read_live_telemetry: boolean;
  stage_ghost_curves_and_crates: boolean;
  /** Strictly OFF by default; force_on_air permanently removed */
  control_live_transport_and_mixer: boolean;
}

export interface McpAuditEntry {
  id: string;
  timestampIso: string;
  client: string;
  tool: string;
  paramsSummary: string;
  status: 'OK' | 'REJECTED_ON_AIR' | 'CLAMPED_GAIN' | 'STAGE_ONLY' | 'DENIED_CAPABILITY';
  durationMs: number;
}

export interface EngineHealthSnapshot {
  backendName: 'opendj-napi (Rust Native)' | 'Node WAV Mipmap Simulation Bridge';
  audioDriver:
    | 'CoreAudio (macOS)'
    | 'PipeWire / ALSA'
    | 'WASAPI Exclusive'
    | 'WASAPI Shared'
    | 'ASIO'
    | 'CoreAudio Hog'
    | 'PipeWire RT';
  nativeAddonLoaded?: boolean;
  nativeBackendMode?: NativeBackendMode;
  sampleRateHz: number;
  bufferFrames: number;
  roundTripLatencyMs: number;
  sampleClock?: number;
  callbacksExecuted?: number;
  callbackP50Us?: number;
  callbackP99Us?: number;
  callbackMaxUs?: number;
  xrunCount: number;
  masterIntegratedLufs: number;
  masterShortTermLufs: number;
  masterMomentaryLufs: number;
  masterTruePeakDbtp: number;
  phaseCorrelation: number;
  sharedArrayBufferActive: boolean;
  audioDevices?: string[];
  watchedFolders?: string[];
  recordingsDir?: string;
  mcpEndpoint?: string;
  mcpBridgePath?: string;
}

export interface RecordingResult {
  ok: boolean;
  filePath?: string;
  durationSec?: number;
  error?: string;
}

export interface ArrangeExportRequest {
  trackAId: string;
  trackBId: string;
  durationBeats: number;
  points: GhostCurvePoint[];
}

export interface PersistedPreferences {
  audioDriverMode: AudioDriverMode;
  audioDevice: string;
  splitCueMono: boolean;
  autoGainTargetLufs: number;
  watchedFolders: string[];
  recordingsDir: string;
  aiProvider?: AiProviderId;
  aiEndpointUrl: string;
  aiModelName: string;
  aiApiKey: string;
  aiKeyStored?: boolean;
  aiKeyMasked?: string;
}

export interface OpenDjPreloadApi {
  getEngineStatus: () => Promise<EngineHealthSnapshot>;
  listTracks: () => Promise<TrackMetadata[]>;
  loadTrackMipmaps: (trackId: string) => Promise<TrackMipmapPyramid>;
  loadDeckTrack?: (
    deckId: DeckId,
    trackId: string,
    shiftOverride?: boolean,
  ) => Promise<DeckLoadResult>;
  openFilesDialog?: () => Promise<TrackMetadata[]>;
  openFolderDialog?: () => Promise<TrackMetadata[]>;
  importPaths?: (paths: string[]) => Promise<TrackMetadata[]>;
  startRecording?: (stateSnapshot?: Record<string, unknown>) => Promise<RecordingResult>;
  stopRecording?: (stateSnapshot?: Record<string, unknown>) => Promise<RecordingResult>;
  exportArrangeMix?: (req: ArrangeExportRequest) => Promise<RecordingResult>;
  exportPlaylistMix?: (req: { trackIds: string[]; vibe: MixVibeId }) => Promise<RecordingResult>;
  scanMusicFolder?: () => Promise<TrackMetadata[]>;
  exportCueSheet?: (plan: SetArchitectPlan) => Promise<RecordingResult>;
  getPreferences?: () => Promise<PersistedPreferences>;
  savePreferences?: (prefs: Partial<PersistedPreferences>) => Promise<PersistedPreferences>;
  syncMcpState?: (snapshot: Record<string, unknown>) => Promise<void>;
  getTelemetrySnapshot: () => Float64Array;
  onTelemetrySync: (listener: (snapshot: Float64Array) => void) => () => void;
  onLiveTelemetry?: (listener: (packet: LiveEngineTelemetryPacket) => void) => () => void;
  onMcpAudit?: (listener: (entry: McpAuditEntry) => void) => () => void;
  onMcpUiCommand?: (listener: (cmd: Record<string, unknown>) => void) => () => void;
  onMenuAction?: (listener: (action: string) => void) => () => void;
  onAiStep?: (listener: (step: AiAgentStep) => void) => () => void;
  runAiAgent?: (req: AiAgentRunRequest) => Promise<AiAgentRunResponse>;
  analyzeTransition?: (
    fromDeck: DeckId,
    toDeck: DeckId,
    overlapBars?: number,
  ) => Promise<TransitionAnalysisResult>;
  architectSet?: (trackIds?: string[], overlapBars?: number) => Promise<SetArchitectPlan>;
  saveAiApiKey?: (
    provider: AiProviderId,
    apiKey: string,
  ) => Promise<{ ok: boolean; keyStored: boolean; masked?: string; error?: string }>;
  clearAiApiKey?: (provider: AiProviderId) => Promise<{ ok: boolean }>;
  testAiConnection?: (
    provider: AiProviderId,
    endpointUrl: string,
    modelName: string,
  ) => Promise<{ ok: boolean; message: string }>;
  listMcpClients?: () => Promise<ExternalMcpClientStatus[]>;
  installMcpClient?: (
    clientId: ExternalMcpClientStatus['id'],
  ) => Promise<{ ok: boolean; backupPath?: string; message: string }>;
  inspectStemRuntime?: () => Promise<StemCacheInfo>;
  importDiscreteStems?: (trackId: string) => Promise<{ ok: boolean; message: string }>;
  runDemucsStems?: (trackId: string) => Promise<{ ok: boolean; message: string }>;
  getOverdubStatus?: (forceRefresh?: boolean) => Promise<OverdubRuntimeStatus>;
  installNeuralOverdub?: () => Promise<{ ok: boolean; message: string; status?: OverdubRuntimeStatus }>;
  pickOverdubDonor?: () => Promise<DonorPickResult>;
  generateOverdub?: (req: OverdubGenerateRequest) => Promise<OverdubGenerateResult>;
  cancelOverdub?: () => Promise<{ ok: boolean }>;
  planVerifiedTransition?: (req: PlanVerifiedTransitionRequest) => Promise<PlanVerifiedTransitionResult>;
  onOverdubProgress?: (listener: (ev: OverdubProgressEvent) => void) => () => void;
  getPathForFile?: (file: File) => string;
  dispatchCommand: (cmd: Record<string, unknown>) => Promise<void>;
  dispatchCommandsBatch?: (cmds: Array<Record<string, unknown>>) => void;
  setVisualMetering?: (active: boolean) => void;
  stageTransaction?: (req: GhostStageRequest) => Promise<GhostStageResponse>;
  approveTransaction?: (txId?: string) => Promise<void>;
  abortTransaction?: (txId?: string) => Promise<void>;
  setRequireExplicitApprove?: (requireApprove: boolean) => Promise<void>;
}

declare global {
  interface Window {
    opendjBridge?: OpenDjPreloadApi;
  }
}
