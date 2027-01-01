import { app, BrowserWindow, dialog, ipcMain, Menu, nativeImage, session } from 'electron';
import { execFile, spawn } from 'node:child_process';
import * as fs from 'node:fs';
import * as path from 'node:path';

app.setName('CueDeck');
if (process.platform === 'win32') {
  app.setAppUserModelId('com.cuedeck.studio');
}
import { buildPhrases, WavFallbackEngine } from './wavFallbackEngine';
import { GhostOverrideTracker, parseRustDeckId } from './ghostOverrideTracker';
import { FallbackSessionWavRecorder, renderArrangeTransitionWav, renderPlaylistAutoMixWav } from './mixdownWav';
import { McpJsonRpcRouter, McpRuntimeContext, startMcpHttpServer } from './mcpServer';
import {
  clearEncryptedApiKey,
  getApiKeyStatus,
  runMultiTurnAiAgent,
  saveEncryptedApiKey,
  testAiProviderConnection,
} from './aiAgent';
import {
  analyzeTrackSurTaal,
  auditMashupSurTaal,
  buildVerifiedMashup,
  cancelActiveOverdub,
  expandSafeUserOverdubCommand,
  generateOverdubStem,
  getOverdubRuntimeStatus,
  installNeuralOverdubRuntime,
  isUserOverdubSlot,
  overdubRegistry,
  planVerifiedTransition,
  probeDonorAudioFileAsync,
  USER_OVERDUB_SLOT_MAX,
} from './overdubManager';
import { installMcpClientConfig, listExternalMcpClients } from './mcpInstaller';
import {
  analyzeTransitionCompatibility,
  architectFullSetMix,
} from '../src/engine/acousticSolver';
import {
  AcousticBarFeature,
  AiAgentRunRequest,
  AiAgentRunResponse,
  AiProviderId,
  ArrangeExportRequest,
  ChoreographyLane,
  DeckId,
  DeckLoadResult,
  DonorPickResult,
  EngineHealthSnapshot,
  ExternalMcpClientStatus,
  GhostStageRequest,
  GhostStageResponse,
  LiveDeckTelemetry,
  LiveEngineTelemetryPacket,
  McpCapabilityConfig,
  MipmapLevelData,
  MipmapLevelSamples,
  MixVibeId,
  NativeBackendMode,
  OverdubGenerateRequest,
  OverdubGenerateResult,
  OverdubProgressEvent,
  OverdubSlotTelemetry,
  PersistedPreferences,
  PlanVerifiedTransitionRequest,
  PlanVerifiedTransitionResult,
  RecordingResult,
  SetArchitectPlan,
  StemCacheInfo,
  TrackMetadata,
  TrackMipmapPyramid,
  TransitionAnalysisResult,
  TransportState,
} from '../src/bridge/types';
import {
  DECK_INDEX,
  DECK_STRIDE,
  GLOBAL_BACKEND_CODE,
  GLOBAL_BEAT_PHASE_AB_MS,
  GLOBAL_BUFFER_FRAMES,
  GLOBAL_CALLBACK_MAX_US,
  GLOBAL_CALLBACK_P50_US,
  GLOBAL_CALLBACK_P99_US,
  GLOBAL_CALLBACKS_EXECUTED,
  GLOBAL_DBTP,
  GLOBAL_GHOST_STATUS_CODE,
  GLOBAL_HUMAN_OVERRIDE_MASK,
  GLOBAL_LUFS_INTEGRATED,
  GLOBAL_LUFS_MOMENTARY,
  GLOBAL_LUFS_SHORT_TERM,
  GLOBAL_MASTER_BPM,
  GLOBAL_NATIVE_ACTIVE,
  GLOBAL_ON_AIR_LOCK_MASK,
  GLOBAL_PHASE_CORRELATION,
  GLOBAL_SAMPLE_CLOCK,
  GLOBAL_SAMPLE_RATE,
  GLOBAL_XRUN_COUNT,
  SLOT_AUDIBLE_WEIGHT,
  SLOT_EFFECTIVE_BPM,
  SLOT_PEAK_L,
  SLOT_PEAK_R,
  SLOT_PHASE_OFFSET_MS,
  SLOT_PITCH_RATIO,
  SLOT_PLAYHEAD_SAMPLE,
  SLOT_RMS_L,
  SLOT_RMS_R,
  SLOT_SLIP_SAMPLE,
  TELEMETRY_FLOAT64_SLOTS,
} from '../src/bridge/sharedMemory';

// Enable Chromium Dawn WebGPU & high-refresh 120 FPS frame pacing
app.commandLine.appendSwitch('enable-unsafe-webgpu');
const enabledFeatures =
  process.platform === 'linux'
    ? 'Vulkan,UseSkiaRenderer,SharedArrayBuffer'
    : 'UseSkiaRenderer,SharedArrayBuffer';
app.commandLine.appendSwitch('enable-features', enabledFeatures);
app.commandLine.appendSwitch('disable-renderer-backgrounding');
app.commandLine.appendSwitch('disable-background-timer-throttling');

interface JsAudioDeviceInfo {
  name: string;
  isDefault: boolean;
  minSampleRate: number;
  maxSampleRate: number;
  channels: number;
}

interface JsWaveformMipmapLevel {
  level: number;
  samplesPerTexel: number;
  texelCount: number;
  packedF32: Float32Array;
  rgba16fSpectral: Uint16Array;
}

interface JsLoadedTrack {
  metadata: {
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
  };
  mipmaps: JsWaveformMipmapLevel[];
  detectedBpm: number;
  firstBeatSample: number;
  beatgridConfidence: number;
  phrases?: Array<{ label: string; startSample: number; endSample: number }>;
  acousticBars?: AcousticBarFeature[];
  optimalMixInBar?: number;
  optimalMixOutBar?: number;
}

interface JsCustomKeyframe {
  beatOffset: number;
  value: number;
  curve?: string;
}

interface JsCustomLaneEnvelope {
  deck: string;
  target: string;
  keyframes: JsCustomKeyframe[];
}

interface NativeOpenDjEngine {
  listAudioDevices(): JsAudioDeviceInfo[];
  loadTrack(deckId: string, filePath: string, shiftOverride?: boolean): Promise<JsLoadedTrack>;
  loadDeckOverdub?: (
    deckId: string,
    slot: number,
    filePath: string,
    startSec: number,
    gain?: number,
    label?: string,
    instrument?: string,
  ) => void;
  loadTrackDiscreteStems?: (
    deckId: string,
    drumsPath: string,
    bassPath: string,
    vocalsPath: string,
    otherPath: string,
    shiftOverride?: boolean,
  ) => Promise<JsLoadedTrack>;
  dispatchCommand(cmd: Record<string, unknown> | string): void;
  dispatchCommandsBatch?(cmds: Array<Record<string, unknown>> | string): number;
  stageTransaction(tx: Record<string, unknown> | string): Record<string, unknown>;
  approveTransaction(txId: string): void;
  abortTransaction(txId: string): void;
  setRequireExplicitApprove(requireApprove: boolean): void;
  setAudioBackendMode?: (mode: string) => string;
  analyzeDeckTransition?: (
    fromDeck: string,
    toDeck: string,
    overlapBars: number,
    camelotFrom?: string,
    camelotTo?: string,
  ) => Record<string, unknown>;
  stageCustomChoreography?: (
    anchorDeck: string,
    anchorBar: number,
    durationBars: number,
    summary: string,
    lanes: JsCustomLaneEnvelope[],
  ) => string;
  submitTransitionPlan?: (planJson: string) => unknown;
  pollVisualAnalysis?: () => {
    phaseCorrelation: number;
    spectrumDb: Float32Array;
    vectorscopePairs: Float32Array;
  };
  pollTelemetryBuffer(): Float64Array;
  getSnapshot(includeVisual?: boolean): Record<string, unknown>;
  startRecording?: (outPath: string) => void;
  stopRecording?: () => {
    filePath?: string;
    sampleRate?: number;
    totalFrames?: number;
    durationSec?: number;
    dataBytes?: number;
  } | void;
  readonly isRecording?: boolean;
  readonly recordedSeconds?: number;
}

interface NativeAddonExports {
  OpenDjEngine: {
    new (config?: {
      sampleRate?: number;
      bufferFrames?: number;
      preferHardwareAudio?: boolean;
      requireExplicitApprove?: boolean;
    }): NativeOpenDjEngine;
    enumerateAudioDevices?: () => JsAudioDeviceInfo[];
  };
}

const DECK_IDS: readonly DeckId[] = ['A', 'B', 'C', 'D'] as const;

function toRustDeck(deck: DeckId | string): string {
  switch (String(deck).trim().toUpperCase()) {
    case 'A':
    case 'DECK_A':
      return 'deck_a';
    case 'B':
    case 'DECK_B':
      return 'deck_b';
    case 'C':
    case 'DECK_C':
      return 'deck_c';
    case 'D':
    case 'DECK_D':
      return 'deck_d';
    default:
      return 'deck_a';
  }
}

function fromRustDeck(raw: unknown): DeckId | null {
  return parseRustDeckId(raw);
}

function mapTransportFromCode(code: number, loaded: boolean): TransportState {
  if (!loaded) return 'UNLOADED';
  switch (Math.trunc(code)) {
    case 0:
      return 'STOPPED_AT_CUE';
    case 1:
      return 'CUE_PREVIEW_HOLD';
    case 2:
      return 'PLAYING_LATCHED';
    case 3:
      return 'PAUSED_AWAY';
    case 4:
      return 'STUTTER_HOLD';
    case 5:
      return 'CUP_ARMED';
    case 6:
      return 'VINYL_BRAKING';
    case 7:
      return 'VINYL_SPINUP';
    default:
      return 'STOPPED_AT_CUE';
  }
}

function mapBackendDriverLabel(
  mode: NativeBackendMode,
): EngineHealthSnapshot['audioDriver'] {
  if (process.platform === 'darwin') {
    return 'CoreAudio (macOS)';
  }
  if (process.platform === 'linux') {
    return 'PipeWire / ALSA';
  }
  switch (mode) {
    case 'wasapi_exclusive':
      return 'WASAPI Exclusive';
    case 'wasapi_shared':
      return 'WASAPI Shared';
    case 'core_audio':
      return 'CoreAudio (macOS)';
    case 'pipe_wire_alsa':
      return 'PipeWire / ALSA';
    default:
      return 'WASAPI Shared';
  }
}

function mapBackendCode(mode: NativeBackendMode): number {
  switch (mode) {
    case 'wasapi_exclusive':
      return 1;
    case 'wasapi_shared':
      return 2;
    case 'core_audio':
      return 3;
    case 'pipe_wire_alsa':
      return 4;
    default:
      return 0;
  }
}

function dbfsToLinearMeter(dbfs: number): number {
  if (!Number.isFinite(dbfs) || dbfs <= -72) return 0;
  return Math.max(0, Math.min(1.08, (dbfs + 48) / 48));
}

function resolveWindowIconPath(): string | undefined {
  const iconFile = process.platform === 'win32' ? 'icon.ico' : 'icon.png';
  const candidates = [
    process.resourcesPath ? path.join(process.resourcesPath, 'build', iconFile) : '',
    process.resourcesPath ? path.join(process.resourcesPath, iconFile) : '',
    path.join(app.getAppPath(), 'build', iconFile),
    path.resolve(__dirname, '../build', iconFile),
  ].filter(Boolean);
  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  return undefined;
}

function resolveMcpBridgePath(): string {
  if (app.isPackaged && process.resourcesPath) {
    const packaged = path.join(process.resourcesPath, 'scripts', 'mcp-bridge.mjs');
    if (fs.existsSync(packaged)) return packaged;
  }
  return path.resolve(__dirname, '../scripts/mcp-bridge.mjs');
}

function tryLoadNativeEngine(): {
  engine: NativeOpenDjEngine | null;
  devices: string[];
} {
  const candidates = [
    process.resourcesPath ? path.join(process.resourcesPath, 'native', 'opendj-napi.node') : '',
    process.resourcesPath ? path.join(process.resourcesPath, 'native', 'index.js') : '',
    path.resolve(__dirname, '../../../crates/opendj-napi/opendj-napi.node'),
    path.resolve(__dirname, '../../crates/opendj-napi/opendj-napi.node'),
    path.resolve(process.cwd(), '../../crates/opendj-napi/opendj-napi.node'),
    path.resolve(process.cwd(), 'crates/opendj-napi/opendj-napi.node'),
    path.resolve(__dirname, '../../../crates/opendj-napi/index.js'),
    path.resolve(__dirname, '../../../target/release/opendj_napi.node'),
  ].filter(Boolean);

  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      try {
        // eslint-disable-next-line @typescript-eslint/no-require-imports
        const binding = require(candidate) as NativeAddonExports;
        if (binding && typeof binding.OpenDjEngine === 'function') {
          const enumerated =
            typeof binding.OpenDjEngine.enumerateAudioDevices === 'function'
              ? binding.OpenDjEngine.enumerateAudioDevices().map((d) => d.name)
              : [];
          const engine = new binding.OpenDjEngine({
            sampleRate: 48000,
            bufferFrames: 128,
            preferHardwareAudio: true,
            requireExplicitApprove: true,
          });
          // Align initial 4-deck defaults with BoothStore (vinylMode=false, keylock=true, C/D faders=0, B PFL=true)
          for (const id of DECK_IDS) {
            const dk = toRustDeck(id);
            engine.dispatchCommand({
              type: 'set_vinyl_mode',
              deck: dk,
              enabled: false,
              brake_ms: 450,
              spinup_ms: 180,
            });
            engine.dispatchCommand({ type: 'set_key_lock', deck: dk, enabled: true });
            engine.dispatchCommand({
              type: 'set_channel_fader',
              deck: dk,
              value: id === 'A' || id === 'B' ? 1.0 : 0.0,
              from_hardware: false,
            });
            engine.dispatchCommand({
              type: 'set_pfl_cue',
              deck: dk,
              enabled: id === 'B',
            });
            engine.dispatchCommand({
              type: 'set_on_air_lock',
              deck: dk,
              enabled: false,
            });
          }
          engine.dispatchCommand({ type: 'set_master_deck', deck: 'deck_a' });
          const devices =
            enumerated.length > 0 ? enumerated : engine.listAudioDevices().map((d) => d.name);
          return { engine, devices };
        }
      } catch {
        // Fall through to next candidate or WavFallbackEngine in headless CI
      }
    }
  }
  return { engine: null, devices: [] };
}

function synthesizeDemoClubWav(
  filePath: string,
  bpm: number,
  rootHz: number,
  durationSec = 40,
): void {
  if (fs.existsSync(filePath)) return;
  const sampleRate = 48000;
  const channels = 2;
  const totalFrames = Math.floor(sampleRate * durationSec);
  const dataBytes = totalFrames * channels * 2;
  const buf = Buffer.alloc(44 + dataBytes);

  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(channels, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * channels * 2, 28);
  buf.writeUInt16LE(channels * 2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataBytes, 40);

  const beatDur = 60 / bpm;
  const chordRatios = [1.0, 0.7937, 0.8909, 0.9438];
  const leadScale = [2.0, 2.3784, 2.6697, 2.9966, 3.5636];
  let noiseSeed = Math.round(rootHz * 97);

  for (let i = 0; i < totalFrames; i++) {
    const t = i / sampleRate;
    const totalBeats = t / beatDur;
    const beatIdx = Math.floor(totalBeats);
    const beatPos = totalBeats - beatIdx;
    const barIdx = Math.floor(beatIdx / 4);
    const sixteenthPos = (totalBeats * 4) % 1;

    // 1. Punchy sub-bass kick + rolling octave bassline
    const kickEnv = Math.exp(-beatPos * 10.0);
    const kickFreq = 45 + 102 * Math.exp(-beatPos * 28);
    const kick = Math.sin(2 * Math.PI * kickFreq * t) * kickEnv * 0.56;

    const chordBase = rootHz * chordRatios[barIdx % chordRatios.length];
    const bassEnv = beatPos > 0.45 ? Math.exp(-(beatPos - 0.45) * 6.5) : 0.25;
    const bass = Math.sin(2 * Math.PI * (chordBase * 0.5) * t) * bassEnv * 0.24;

    // 2. Crisp snare/clap on beats 2 & 4
    noiseSeed = (noiseSeed * 1664525 + 1013904223) >>> 0;
    const white = (noiseSeed & 0xffff) / 32768 - 1;
    const isBackbeat = beatIdx % 2 === 1;
    const clapEnv = isBackbeat ? Math.exp(-beatPos * 18.0) : 0;
    const clap = (white * 0.26 + Math.sin(2 * Math.PI * 195 * t) * 0.14) * clapEnv;

    // 3. 16th-note hi-hats
    const hatEnv = Math.exp(-sixteenthPos * 22.0) * (beatPos > 0.44 && beatPos < 0.58 ? 0.16 : 0.08);
    const hat = white * hatEnv;

    // 4. Warm stereo chord pad
    const padL =
      (Math.sin(2 * Math.PI * chordBase * t) * 0.13 +
        Math.sin(2 * Math.PI * chordBase * 1.1892 * t) * 0.09 +
        Math.sin(2 * Math.PI * chordBase * 1.4983 * t) * 0.08) *
      (0.75 + 0.25 * Math.sin(2 * Math.PI * (t / (beatDur * 4))));
    const padR =
      (Math.sin(2 * Math.PI * (chordBase * 1.003) * t) * 0.13 +
        Math.sin(2 * Math.PI * (chordBase * 1.192) * t) * 0.09 +
        Math.sin(2 * Math.PI * (chordBase * 1.501) * t) * 0.08) *
      (0.75 + 0.25 * Math.cos(2 * Math.PI * (t / (beatDur * 4))));

    // 5. Distinct melodic lead phrase in bars 5..16 (for Auto-Carve & Vocal Mashup showcase)
    let lead = 0;
    if (barIdx >= 4 && barIdx < 16) {
      const noteStep = Math.floor(totalBeats * 2) % 8;
      const noteGate = (totalBeats * 2) % 1;
      const leadFreq = chordBase * leadScale[(noteStep + barIdx) % leadScale.length];
      const leadEnv = noteGate < 0.72 ? Math.exp(-noteGate * 3.8) : 0;
      lead =
        (Math.sin(2 * Math.PI * leadFreq * t) * 0.11 +
          Math.sin(2 * Math.PI * leadFreq * 2.0 * t) * 0.03) *
        leadEnv;
    }

    const fade = Math.min(1, t / 0.05, Math.max(0, (durationSec - t) / 0.25));
    const l = Math.max(-0.94, Math.min(0.94, (kick + bass + clap * 0.9 + hat * 0.8 + padL + lead * 0.92) * fade));
    const r = Math.max(-0.94, Math.min(0.94, (kick + bass + clap * 1.05 - hat * 0.8 + padR + lead * 1.05) * fade));
    const off = 44 + i * 4;
    buf.writeInt16LE(Math.round(l * 32767), off);
    buf.writeInt16LE(Math.round(r * 32767), off + 2);
  }

  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, buf);
}

function getDemoTracksDir(): string {
  try {
    return path.join(app.getPath('userData'), 'demo-tracks');
  } catch {
    return path.join(process.cwd(), 'demo-tracks');
  }
}

function ensureSynthesizedDemoTracks(dir: string): void {
  try {
    synthesizeDemoClubWav(path.join(dir, 'cuedeck_demo_v3_midnight_drive.wav'), 124, 110, 40);
    synthesizeDemoClubWav(path.join(dir, 'cuedeck_demo_v3_velvet_horizon.wav'), 126, 123.47, 40);
    synthesizeDemoClubWav(path.join(dir, 'cuedeck_demo_v3_solar_echo.wav'), 128, 130.81, 40);
  } catch {
    // Non-fatal if userData is read-only
  }
}

let initialMusicScanPromise: Promise<void> | null = null;

function scanUserMusicLibraryAsync(): Promise<void> {
  if (initialMusicScanPromise) return initialMusicScanPromise;
  initialMusicScanPromise = (async () => {
    try {
      const musicDir = app.getPath('music');
      if (musicDir && fs.existsSync(musicDir)) {
        await fallbackEngine.addMusicFolderShallowAsync(musicDir, 60);
      }
    } catch {
      // Ignore if ~/Music is unavailable in headless env
    }
  })();
  return initialMusicScanPromise;
}

function scanUserMusicLibrary(): void {
  try {
    const musicDir = app.getPath('music');
    if (musicDir && fs.existsSync(musicDir)) {
      fallbackEngine.addMusicFolderShallow(musicDir, 60);
    }
  } catch {
    // Ignore if ~/Music is unavailable in headless env
  }
}

function resolveTracksDir(): string {
  if (!app.isPackaged) {
    const devCandidates = [
      path.resolve(__dirname, '../../../../tracks'),
      path.resolve(process.cwd(), '../../tracks'),
      path.resolve(process.cwd(), '../tracks'),
    ];
    for (const dir of devCandidates) {
      if (fs.existsSync(dir)) {
        return dir;
      }
    }
  }
  const demoDir = getDemoTracksDir();
  ensureSynthesizedDemoTracks(demoDir);
  return demoDir;
}

const tracksDir = resolveTracksDir();
const fallbackEngine = new WavFallbackEngine(tracksDir);
if (!app.isPackaged) {
  const devParentRoot = path.resolve(__dirname, '../../../..');
  if (fs.existsSync(devParentRoot) && fs.existsSync(path.join(devParentRoot, 'tracks'))) {
    fallbackEngine.addWatchedFolder(devParentRoot);
  }
}
if (fallbackEngine.listTracks().length < 3) {
  const demoDir = getDemoTracksDir();
  ensureSynthesizedDemoTracks(demoDir);
  fallbackEngine.addWatchedFolder(demoDir);
}
const fallbackRecorder = new FallbackSessionWavRecorder();
const loadedNative = tryLoadNativeEngine();
let nativeEngine: NativeOpenDjEngine | null = loadedNative.engine;
const nativeAudioDevices: string[] = loadedNative.devices;

function detectInitialDriverMode(): PersistedPreferences['audioDriverMode'] {
  if (process.platform === 'darwin') {
    if (nativeEngine) {
      try {
        const bm = String(((nativeEngine.getSnapshot(false).telemetry ?? {}) as Record<string, unknown>).backend_mode ?? '').toLowerCase();
        if (bm === 'null_clock') return 'Null Clock';
      } catch { /* ignore */ }
    }
    return 'CoreAudio (macOS)';
  }
  if (process.platform === 'linux') {
    if (nativeEngine) {
      try {
        const bm = String(((nativeEngine.getSnapshot(false).telemetry ?? {}) as Record<string, unknown>).backend_mode ?? '').toLowerCase();
        if (bm === 'null_clock') return 'Null Clock';
      } catch { /* ignore */ }
    }
    return 'PipeWire / ALSA';
  }
  if (!nativeEngine) return 'WASAPI Shared';
  try {
    const snap = nativeEngine.getSnapshot(false);
    const tel = (snap.telemetry ?? {}) as Record<string, unknown>;
    const bm = String(tel.backend_mode ?? 'wasapi_shared').toLowerCase();
    if (bm === 'wasapi_exclusive') return 'WASAPI Exclusive';
    if (bm === 'null_clock') return 'Null Clock';
    return 'WASAPI Shared';
  } catch {
    return 'WASAPI Shared';
  }
}

const nativeTrackMetaCache = new Map<string, TrackMetadata>();
const nativeMipmapCache = new Map<string, TrackMipmapPyramid>();
const loadedDeckTracks: Partial<Record<DeckId, TrackMetadata>> = {};

const ghostOverrideTracker = new GhostOverrideTracker();
let activeGhostRefDeck: DeckId = 'A';
let activeGhostAnchorBeat = 0;
let activeGhostDurationBeats = 64;
let ghostTxSeq = 0;
let activeWindow: BrowserWindow | null = null;
let telemetryTimer: ReturnType<typeof setInterval> | null = null;
let lastFullSnap: Record<string, unknown> | null = null;
let telemetryTickCount = 0;
let visualMeteringActive = false;
let mcpServerHandle: { close: () => void; port: number } | null = null;
let activeRecordingPath: string | null = null;
let latestRendererSnapshot: Record<string, unknown> = {};
let currentMcpCapabilities: McpCapabilityConfig = {
  read_library_and_analysis: true,
  read_live_telemetry: true,
  stage_ghost_curves_and_crates: true,
  control_live_transport_and_mixer: false,
};

function getDefaultRecordingsDir(): string {
  try {
    return path.join(app.getPath('music'), 'CueDeck Recordings');
  } catch {
    return path.join(process.cwd(), 'recordings');
  }
}

let persistedPreferences: PersistedPreferences = {
  audioDriverMode: detectInitialDriverMode(),
  audioDevice: nativeAudioDevices[0] ?? 'Default System Audio',
  splitCueMono: false,
  autoGainTargetLufs: -14.0,
  watchedFolders: fallbackEngine.getWatchedFolders(),
  recordingsDir: getDefaultRecordingsDir(),
  aiEndpointUrl: 'http://127.0.0.1:11434/v1',
  aiModelName: 'qwen2.5:7b',
  aiApiKey: '',
};

function getPreferencesFilePath(): string {
  try {
    return path.join(app.getPath('userData'), 'cuedeck-preferences.json');
  } catch {
    return path.join(process.cwd(), 'cuedeck-preferences.json');
  }
}

function loadPersistedPreferences(): void {
  try {
    const file = getPreferencesFilePath();
    if (fs.existsSync(file)) {
      const parsed = JSON.parse(fs.readFileSync(file, 'utf8')) as Partial<PersistedPreferences>;
      persistedPreferences = { ...persistedPreferences, ...parsed };
      if (
        (process.platform === 'darwin' || process.platform === 'linux') &&
        persistedPreferences.audioDriverMode.startsWith('WASAPI')
      ) {
        persistedPreferences.audioDriverMode = detectInitialDriverMode();
      }
      for (const dir of persistedPreferences.watchedFolders) {
        fallbackEngine.addWatchedFolder(dir);
      }
      if (parsed.audioDriverMode && nativeEngine && typeof nativeEngine.setAudioBackendMode === 'function') {
        const modeArg =
          parsed.audioDriverMode === 'WASAPI Exclusive'
            ? 'wasapi_exclusive'
            : parsed.audioDriverMode === 'Null Clock'
              ? 'null_clock'
              : 'wasapi_shared';
        try {
          nativeEngine.setAudioBackendMode(modeArg);
        } catch {
          // Ignore backend switch errors
        }
      }
    }
  } catch {
    // Keep defaults cleanly
  }
}

function savePersistedPreferences(patch: Partial<PersistedPreferences>): PersistedPreferences {
  persistedPreferences = { ...persistedPreferences, ...patch };
  if (Array.isArray(patch.watchedFolders)) {
    for (const dir of patch.watchedFolders) {
      fallbackEngine.addWatchedFolder(dir);
    }
  }
  try {
    const file = getPreferencesFilePath();
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, JSON.stringify(persistedPreferences, null, 2), 'utf8');
  } catch {
    // Ignore disk write issues in restricted test sandboxes
  }
  return persistedPreferences;
}

function copyTypedArrayToStandardArrayBuffer(view: ArrayBufferView): ArrayBuffer {
  const out = new ArrayBuffer(view.byteLength);
  new Uint8Array(out).set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
  return out;
}

function ensureIpcClonablePyramid(
  raw: TrackMipmapPyramid,
  sourceOverride?: TrackMipmapPyramid['source'],
): TrackMipmapPyramid {
  const levels = {} as Record<MipmapLevelSamples, MipmapLevelData>;
  for (const lvl of [128, 512, 4096, 32768] as const) {
    const entry = raw.levels[lvl];
    let safeBuffer: ArrayBuffer;
    if (entry.buffer instanceof ArrayBuffer) {
      safeBuffer = entry.buffer;
    } else {
      const srcView = new Uint8Array(entry.buffer);
      safeBuffer = new ArrayBuffer(srcView.byteLength);
      new Uint8Array(safeBuffer).set(srcView);
    }
    levels[lvl] = {
      samplesPerTexel: entry.samplesPerTexel,
      texelCount: entry.texelCount,
      buffer: safeBuffer,
    };
  }
  return {
    trackId: raw.trackId,
    sampleRate: raw.sampleRate,
    totalSamples: raw.totalSamples,
    levels,
    source: sourceOverride ?? raw.source ?? 'ipc-wav',
  };
}

function extractMicroWaveformFromNative(mipmaps: JsWaveformMipmapLevel[], columns = 40): number[] {
  const srcLvl = mipmaps[3] ?? mipmaps[mipmaps.length - 1];
  if (!srcLvl || srcLvl.texelCount === 0) {
    return new Array(columns * 3).fill(0.35);
  }
  const f32 = srcLvl.packedF32;
  const out: number[] = [];
  for (let c = 0; c < columns; c++) {
    const t0 = Math.floor((c / columns) * srcLvl.texelCount);
    const t1 = Math.max(t0 + 1, Math.floor(((c + 1) / columns) * srcLvl.texelCount));
    let lowMax = 0;
    let midMax = 0;
    let highMax = 0;
    for (let t = t0; t < Math.min(srcLvl.texelCount, t1); t++) {
      const base = t * 6;
      // opendj-waveform layout: [min_amp, max_amp, low_rms, mid_rms, high_rms, peak_env]
      lowMax = Math.max(lowMax, f32[base + 2] ?? 0);
      midMax = Math.max(midMax, f32[base + 3] ?? 0);
      highMax = Math.max(highMax, f32[base + 4] ?? 0);
    }
    out.push(
      Math.min(1, lowMax * 2.2),
      Math.min(1, midMax * 2.6),
      Math.min(1, highMax * 3.2),
    );
  }
  return out;
}

function buildNativePyramid(trackId: string, loaded: JsLoadedTrack): TrackMipmapPyramid {
  const levels = {} as Record<MipmapLevelSamples, MipmapLevelData>;
  for (const targetSpt of [128, 512, 4096, 32768] as const) {
    const found = loaded.mipmaps.find((m) => m.samplesPerTexel === targetSpt);
    if (!found) {
      throw new Error(`Missing mipmap level ${targetSpt} from opendj-napi`);
    }
    levels[targetSpt] = {
      samplesPerTexel: targetSpt,
      texelCount: found.texelCount,
      buffer: copyTypedArrayToStandardArrayBuffer(found.packedF32),
    };
  }
  return {
    trackId,
    sampleRate: loaded.metadata.sampleRate,
    totalSamples: Math.round(loaded.metadata.totalFrames),
    levels,
    source: 'native-napi',
  };
}

// Prevents late-arriving disk_worker LoadedOverdubAsset from resurrecting a freshly cleared slot
const clearedOverdubSlots = new Map<string, number>();

function listMergedTracks(): TrackMetadata[] {
  const baseList = fallbackEngine.listTracks();
  return baseList.map((t) => nativeTrackMetaCache.get(t.id) ?? t);
}

function pollNativeTelemetry(): {
  flat64: Float64Array;
  packet: LiveEngineTelemetryPacket;
} | null {
  if (!nativeEngine) return null;

  const raw96 = nativeEngine.pollTelemetryBuffer();
  const snapIsFresh = !lastFullSnap || telemetryTickCount % 5 === 0;
  if (snapIsFresh) {
    lastFullSnap = nativeEngine.getSnapshot(false);
  }
  telemetryTickCount++;

  const snapObj = lastFullSnap ?? {};
  const tel = (snapObj.telemetry ?? {}) as Record<string, unknown>;
  const recentEvents = Array.isArray(snapObj.recent_events)
    ? (snapObj.recent_events as Array<Record<string, unknown>>)
    : [];
  const ghostTxs = Array.isArray(snapObj.ghost_transactions)
    ? (snapObj.ghost_transactions as Array<Record<string, unknown>>)
    : [];

  const backendMode = (String(tel.backend_mode ?? 'wasapi_shared') as NativeBackendMode);
  const sampleClock = Number(raw96[0] ?? 0);
  const sampleRateHz = Number(raw96[1] ?? 48000);
  const bufferFrames = Number(raw96[2] ?? 128);
  const callbacksExecuted = Number(raw96[3] ?? 0);
  const xruns = Number(raw96[4] ?? 0);
  const p50Us = Number(raw96[5] ?? 0);
  const p99Us = Number(raw96[6] ?? 0);
  const maxUs = Number(raw96[7] ?? 0);
  const masterBpm = Number(raw96[8] ?? 120);
  const masterPeakDbfs = Number(raw96[9] ?? -120);
  const masterRmsDbfs = Number(raw96[10] ?? -120);
  const masterMomentaryLufs = Number(raw96[11] ?? -70);
  const masterShortTermLufs = Number(raw96[12] ?? -70);
  const masterTruePeakDbtp = Number(raw96[13] ?? -120);
  const crossfaderPosition = Number(raw96[14] ?? 0);
  const rawManualOverride = Number(raw96[15] ?? 0) >= 0.5;

  const reconciled = ghostOverrideTracker.reconcileTelemetry({
    rawManualOverride,
    ghostTransactions: ghostTxs,
    recentEvents,
    snapIsFresh,
  });
  const {
    manualOverrideActive,
    uiOverrideMask,
    ghostStatus,
    ghostTxId,
    onAirRejectedDecks,
  } = reconciled;

  const telDecks = Array.isArray(tel.decks)
    ? (tel.decks as Array<Record<string, unknown>>)
    : [];

  const decks = {} as Record<DeckId, LiveDeckTelemetry>;
  const flat64 = new Float64Array(TELEMETRY_FLOAT64_SLOTS);
  let onAirLockMask = 0;

  for (let d = 0; d < 4; d++) {
    const deckId = DECK_IDS[d];
    const srcBase = 16 + d * 20;
    const snapDeck = telDecks[d] ?? {};
    const loaded = Number(raw96[srcBase] ?? 0) >= 0.5;
    const transportState = mapTransportFromCode(Number(raw96[srcBase + 1] ?? 0), loaded);
    const playheadSample = Number(raw96[srcBase + 2] ?? 0);
    const slipPlayheadSample = Number(raw96[srcBase + 3] ?? playheadSample);
    const originalBpm = Number(raw96[srcBase + 6] ?? 120);
    const effectiveBpm = Number(raw96[srcBase + 7] ?? 120);
    const pitchRatio = Number(raw96[srcBase + 8] ?? 1);
    const phaseOffsetMs = Number(raw96[srcBase + 9] ?? 0);
    const beatPos = Number(raw96[srcBase + 10] ?? 0);
    const bar = Math.max(1, Math.trunc(Number(raw96[srcBase + 11] ?? 1)));
    const channelFader = Number(raw96[srcBase + 12] ?? (d < 2 ? 1 : 0));
    const audibleWeight = Number(raw96[srcBase + 13] ?? 0);
    const onAirLocked = Number(raw96[srcBase + 14] ?? 0) >= 0.5;
    const pitchPickupDelta = Number(raw96[srcBase + 15] ?? 0);
    const peakDbfs = Number(raw96[srcBase + 17] ?? -120);
    const rmsDbfs = Number(raw96[srcBase + 18] ?? -120);

    if (onAirLocked) {
      onAirLockMask |= 1 << d;
    }

    const rawSnapOverdubs = Array.isArray(snapDeck.overdubs)
      ? (snapDeck.overdubs as Array<Record<string, unknown>>)
      : null;
    const playheadSec = playheadSample / Math.max(8000, sampleRateHz || 48000);
    const regOverdubs = overdubRegistry.listDeck(deckId, playheadSec);
    const mergedOverdubs: OverdubSlotTelemetry[] = [];
    if (rawSnapOverdubs) {
      for (const o of rawSnapOverdubs) {
        const slotNum = Number(o.slot ?? 0);
        // Slots 4..5 are engine-managed PreRenderedMasker assets (submitTransitionPlan); never touch/clear them here
        if (!isUserOverdubSlot(slotNum)) {
          continue;
        }
        const slotKey = `${deckId}:${slotNum}`;
        if (!o.loaded) {
          clearedOverdubSlots.delete(slotKey);
          continue;
        }
        const reg = regOverdubs.find((r) => r.slot === slotNum);
        if (!reg || clearedOverdubSlots.has(slotKey)) {
          // Late disk_worker asset arrived after clear_overdub / loadDeckTrack; re-clear in Rust & omit
          const lastClearMs = clearedOverdubSlots.get(slotKey) ?? 0;
          const nowMs = Date.now();
          if (nowMs - lastClearMs > 120) {
            clearedOverdubSlots.set(slotKey, nowMs);
            nativeEngine?.dispatchCommand({
              type: 'clear_overdub',
              deck: toRustDeck(deckId),
              slot: slotNum,
            });
          }
          continue;
        }
        mergedOverdubs.push({
          slot: slotNum,
          loaded: true,
          label: String(reg.label || o.label || 'AI Overdub'),
          instrument: String(reg.instrument || o.instrument || 'electric_guitar'),
          startSec: Number(o.start_sec ?? reg.startSec ?? 0),
          durationSec: Number(o.duration_sec ?? reg.durationSec ?? 0),
          gain: Number(o.gain ?? reg.gain ?? 0.9),
          muted: Boolean(o.muted ?? reg.muted ?? false),
          activeNow: Boolean(o.active_now ?? false),
          engineUsed: reg.engineUsed,
          singerTone: reg.singerTone,
          detectedKey: reg.detectedKey,
          peakVramMb: reg.peakVramMb,
          filePath: reg.filePath,
          trackId: reg.trackId,
          sourceMode: reg.sourceMode,
          stemType: reg.stemType,
          donorKey: reg.donorKey,
          semitoneShift: reg.semitoneShift,
        });
      }
    } else {
      mergedOverdubs.push(...regOverdubs);
    }

    decks[deckId] = {
      deckId,
      loaded,
      transportState,
      playheadSample,
      slipPlayheadSample,
      cueSample: Number(snapDeck.cue_sample ?? 0),
      originalBpm,
      effectiveBpm,
      pitchRatio,
      phaseOffsetMs,
      beatPos,
      bar,
      channelFader,
      audibleWeight,
      onAirLocked,
      onAirRejections: Number(snapDeck.on_air_rejections ?? 0),
      eqLowDb: Number(snapDeck.eq_low_db ?? 0),
      eqMidDb: Number(snapDeck.eq_mid_db ?? 0),
      eqHighDb: Number(snapDeck.eq_high_db ?? 0),
      filterNorm: Number(snapDeck.filter_norm ?? 0),
      pflCue: Boolean(snapDeck.pfl_cue ?? (deckId === 'B')),
      pitchPickupLocked: Boolean(snapDeck.pitch_pickup_locked ?? false),
      pitchPickupDelta,
      peakDbfs,
      rmsDbfs,
      integratedLufs: Number(snapDeck.integrated_lufs ?? -70),
      overdubs: mergedOverdubs,
    };

    const dstBase = DECK_INDEX[deckId] * DECK_STRIDE;
    const peakNorm = dbfsToLinearMeter(peakDbfs);
    const rmsNorm = dbfsToLinearMeter(rmsDbfs);
    flat64[dstBase + SLOT_PLAYHEAD_SAMPLE] = playheadSample;
    flat64[dstBase + SLOT_SLIP_SAMPLE] = slipPlayheadSample;
    flat64[dstBase + SLOT_EFFECTIVE_BPM] = effectiveBpm;
    flat64[dstBase + SLOT_PITCH_RATIO] = pitchRatio;
    flat64[dstBase + SLOT_PEAK_L] = peakNorm;
    flat64[dstBase + SLOT_PEAK_R] = peakNorm;
    flat64[dstBase + SLOT_RMS_L] = rmsNorm;
    flat64[dstBase + SLOT_RMS_R] = rmsNorm;
    flat64[dstBase + SLOT_AUDIBLE_WEIGHT] = audibleWeight;
    flat64[dstBase + SLOT_PHASE_OFFSET_MS] = phaseOffsetMs;
  }

  let ghostProgress = 0;
  if (ghostStatus === 'ARMED' && activeGhostDurationBeats > 0) {
    const refBeat = decks[activeGhostRefDeck]?.beatPos ?? 0;
    ghostProgress = Math.max(
      0,
      Math.min(1, (refBeat - activeGhostAnchorBeat) / activeGhostDurationBeats),
    );
  }

  const effectiveLufs =
    masterShortTermLufs > -69
      ? masterShortTermLufs
      : masterMomentaryLufs > -69
        ? masterMomentaryLufs
        : decks.A.loaded && decks.A.integratedLufs > -69
          ? decks.A.integratedLufs
          : -14.0;
  const effectiveDbtp = masterTruePeakDbtp > -119 ? masterTruePeakDbtp : -1.0;

  let phaseCorrelation = 0;
  let spectrumDb: number[] | undefined;
  let vectorscopePairs: number[] | undefined;

  if (visualMeteringActive && typeof nativeEngine.pollVisualAnalysis === 'function') {
    try {
      const vis = nativeEngine.pollVisualAnalysis();
      if (vis) {
        if (Number.isFinite(vis.phaseCorrelation)) {
          phaseCorrelation = Math.max(-1, Math.min(1, vis.phaseCorrelation));
        }
        if (vis.spectrumDb && vis.spectrumDb.length > 0) {
          spectrumDb = Array.from(vis.spectrumDb);
        }
        if (vis.vectorscopePairs && vis.vectorscopePairs.length > 0) {
          vectorscopePairs = Array.from(vis.vectorscopePairs);
        }
      }
    } catch {
      // Fallback to snapshot visual block if pollVisualAnalysis throws
    }
  }

  const snapRec = (snapObj.recording ?? {}) as Record<string, unknown>;
  const isRecording = Boolean(
    nativeEngine.isRecording ?? snapRec.is_recording ?? fallbackRecorder.isActive(),
  );
  const recordedSeconds = Number(
    nativeEngine.recordedSeconds ?? snapRec.recorded_seconds ?? 0,
  );
  const snapCarve = (snapObj.auto_carve ?? {}) as Record<string, unknown>;
  const autoCarve = {
    enabled: Boolean(snapCarve.enabled ?? false),
    activeVocalDuckDb: Number(snapCarve.active_vocal_duck_db ?? 0),
    activeBassDuckDb: Number(snapCarve.active_bass_duck_db ?? 0),
  };

  flat64[GLOBAL_MASTER_BPM] = masterBpm;
  flat64[GLOBAL_LUFS_INTEGRATED] = effectiveLufs;
  flat64[GLOBAL_DBTP] = effectiveDbtp;
  flat64[GLOBAL_PHASE_CORRELATION] = phaseCorrelation;
  flat64[GLOBAL_XRUN_COUNT] = xruns;
  flat64[GLOBAL_HUMAN_OVERRIDE_MASK] = uiOverrideMask;
  flat64[GLOBAL_BEAT_PHASE_AB_MS] = decks.B.phaseOffsetMs;
  flat64[GLOBAL_SAMPLE_CLOCK] = sampleClock;
  flat64[GLOBAL_SAMPLE_RATE] = sampleRateHz;
  flat64[GLOBAL_BUFFER_FRAMES] = bufferFrames;
  flat64[GLOBAL_CALLBACKS_EXECUTED] = callbacksExecuted;
  flat64[GLOBAL_CALLBACK_P50_US] = p50Us;
  flat64[GLOBAL_CALLBACK_P99_US] = p99Us;
  flat64[GLOBAL_CALLBACK_MAX_US] = maxUs;
  flat64[GLOBAL_LUFS_MOMENTARY] = masterMomentaryLufs;
  flat64[GLOBAL_LUFS_SHORT_TERM] = masterShortTermLufs;
  flat64[GLOBAL_BACKEND_CODE] = mapBackendCode(backendMode);
  flat64[GLOBAL_NATIVE_ACTIVE] = 1;
  flat64[GLOBAL_ON_AIR_LOCK_MASK] = onAirLockMask;
  flat64[GLOBAL_GHOST_STATUS_CODE] =
    ghostStatus === 'ARMED' ? 2 : ghostStatus === 'STAGED' ? 1 : 0;

  const packet: LiveEngineTelemetryPacket = {
    nativeAddonLoaded: true,
    backendMode,
    sampleClock,
    sampleRateHz,
    bufferFrames,
    callbacksExecuted,
    xruns,
    p50Us,
    p99Us,
    maxUs,
    masterBpm,
    masterDeck: fromRustDeck(tel.master_deck),
    masterPeakDbfs,
    masterRmsDbfs,
    masterMomentaryLufs,
    masterShortTermLufs,
    masterTruePeakDbtp,
    phaseCorrelation,
    spectrumDb,
    vectorscopePairs,
    isRecording,
    recordedSeconds,
    autoCarve,
    crossfaderPosition,
    manualOverrideActive,
    uiOverrideMask,
    ghostStatus,
    ghostTxId,
    ghostProgress,
    onAirRejectedDecks,
    decks,
  };

  return { flat64, packet };
}

function broadcastTelemetryNow(): void {
  lastFullSnap = null;
  if (!activeWindow || activeWindow.isDestroyed() || activeWindow.webContents.isDestroyed()) {
    return;
  }
  if (activeWindow.webContents.isLoadingMainFrame()) {
    return;
  }
  if (nativeEngine) {
    const polled = pollNativeTelemetry();
    if (!polled) return;
    activeWindow.webContents.send('opendj:live-telemetry', polled.packet);
    return;
  }
  const fallbackFlat = new Float64Array(TELEMETRY_FLOAT64_SLOTS);
  fallbackFlat[GLOBAL_HUMAN_OVERRIDE_MASK] = ghostOverrideTracker.getUiOverrideMask();
  activeWindow.webContents.send('opendj:telemetry-sync', fallbackFlat);
}

function startTelemetryPump(win: BrowserWindow): void {
  activeWindow = win;
  if (telemetryTimer) {
    clearInterval(telemetryTimer);
    telemetryTimer = null;
  }
  if (!nativeEngine) return;

  // ~30 Hz (33 ms) merged telemetry broadcaster (full snapshot every ~165 ms; visual FFT strictly gated)
  telemetryTimer = setInterval(() => {
    if (!nativeEngine || win.isDestroyed() || win.webContents.isDestroyed()) {
      return;
    }
    if (win.webContents.isLoadingMainFrame()) {
      return;
    }
    const polled = pollNativeTelemetry();
    if (!polled) return;
    win.webContents.send('opendj:live-telemetry', polled.packet);
  }, 33);
}

function stopTelemetryPump(): void {
  if (telemetryTimer) {
    clearInterval(telemetryTimer);
    telemetryTimer = null;
  }
  activeWindow = null;
}

function normalizeIncomingCommand(
  raw: Record<string, unknown>,
): Record<string, unknown> {
  const cmd: Record<string, unknown> =
    raw.payload && typeof raw.payload === 'object' && !('deck' in raw)
      ? { type: raw.type, ...(raw.payload as Record<string, unknown>) }
      : { ...raw };

  if (cmd.type === 'set_auto_carve') {
    const vRaw = cmd.vocalDuckDb ?? cmd.vocal_duck_db ?? 3.5;
    const bRaw = cmd.bassDuckDb ?? cmd.bass_duck_db ?? 4.0;
    const vCut = -Math.min(9, Math.abs(Number(vRaw) || 0));
    const bCut = -Math.min(9, Math.abs(Number(bRaw) || 0));
    return {
      type: 'set_auto_carve',
      enabled: Boolean(cmd.enabled),
      vocal_duck_db: vCut,
      bass_duck_db: bCut,
    };
  }
  if (cmd.type === 'set_overdub_params') {
    const dk = fromRustDeck(cmd.deck);
    if (dk) {
      overdubRegistry.updateParams(
        dk,
        Number(cmd.slot ?? 0),
        Number(cmd.gain ?? 0.9),
        Boolean(cmd.muted),
      );
    }
  } else if (cmd.type === 'clear_overdub') {
    const dk = fromRustDeck(cmd.deck);
    const sl = Number(cmd.slot ?? 0);
    if (dk && isUserOverdubSlot(sl)) {
      clearedOverdubSlots.set(`${dk}:${sl}`, Date.now());
      overdubRegistry.clearSlot(dk, sl);
    }
  } else if (cmd.type === 'clear_all_overdubs') {
    const dk = fromRustDeck(cmd.deck);
    if (dk) {
      for (let s = 0; s <= USER_OVERDUB_SLOT_MAX; s++) clearedOverdubSlots.set(`${dk}:${s}`, Date.now());
      overdubRegistry.clearDeck(dk);
    }
  }
  return cmd;
}

function registerIpcHandlers(): void {
  ipcMain.handle('opendj:get-status', (): EngineHealthSnapshot => {
    if (nativeEngine) {
      const polled = pollNativeTelemetry();
      if (polled) {
        const pkt = polled.packet;
        const roundTripLatencyMs = Number(
          ((pkt.bufferFrames / Math.max(1, pkt.sampleRateHz)) * 1000).toFixed(2),
        );
        return {
          backendName: 'opendj-napi (Rust Native)',
          audioDriver: mapBackendDriverLabel(pkt.backendMode),
          nativeAddonLoaded: true,
          nativeBackendMode: pkt.backendMode,
          sampleRateHz: pkt.sampleRateHz,
          bufferFrames: pkt.bufferFrames,
          roundTripLatencyMs,
          sampleClock: pkt.sampleClock,
          callbacksExecuted: pkt.callbacksExecuted,
          callbackP50Us: pkt.p50Us,
          callbackP99Us: pkt.p99Us,
          callbackMaxUs: pkt.maxUs,
          xrunCount: pkt.xruns,
          masterIntegratedLufs:
            pkt.decks.A.loaded && pkt.decks.A.integratedLufs > -69
              ? Number(pkt.decks.A.integratedLufs.toFixed(2))
              : -14.0,
          masterShortTermLufs:
            pkt.masterShortTermLufs > -69
              ? Number(pkt.masterShortTermLufs.toFixed(2))
              : -14.0,
          masterMomentaryLufs:
            pkt.masterMomentaryLufs > -69
              ? Number(pkt.masterMomentaryLufs.toFixed(2))
              : -14.0,
          masterTruePeakDbtp:
            pkt.masterTruePeakDbtp > -119
              ? Number(pkt.masterTruePeakDbtp.toFixed(2))
              : -1.0,
          phaseCorrelation: pkt.phaseCorrelation ?? 0.94,
          sharedArrayBufferActive: typeof SharedArrayBuffer !== 'undefined',
          audioDevices: nativeAudioDevices,
          watchedFolders: fallbackEngine.getWatchedFolders(),
          recordingsDir: persistedPreferences.recordingsDir,
          mcpEndpoint: 'http://127.0.0.1:49200/mcp',
          mcpBridgePath: resolveMcpBridgePath(),
        };
      }
    }
    return {
      ...fallbackEngine.getStatus(),
      nativeAddonLoaded: false,
      nativeBackendMode: 'js_fallback',
      watchedFolders: fallbackEngine.getWatchedFolders(),
      recordingsDir: persistedPreferences.recordingsDir,
      mcpEndpoint: 'http://127.0.0.1:49200/mcp',
      mcpBridgePath: resolveMcpBridgePath(),
    };
  });

  ipcMain.handle('opendj:list-tracks', async (): Promise<TrackMetadata[]> => {
    await scanUserMusicLibraryAsync();
    return listMergedTracks();
  });

  ipcMain.handle('opendj:open-files-dialog', async (): Promise<TrackMetadata[]> => {
    const win = activeWindow ?? BrowserWindow.getFocusedWindow() ?? undefined;
    const res = await dialog.showOpenDialog(win as BrowserWindow, {
      title: 'Import Audio Files to CueDeck',
      properties: ['openFile', 'multiSelections'],
      filters: [
        { name: 'Audio Files', extensions: ['wav', 'mp3', 'flac', 'ogg', 'm4a'] },
      ],
    });
    if (res.canceled || res.filePaths.length === 0) {
      return listMergedTracks();
    }
    fallbackEngine.addImportedPaths(res.filePaths);
    return listMergedTracks();
  });

  ipcMain.handle('opendj:open-folder-dialog', async (): Promise<TrackMetadata[]> => {
    const win = activeWindow ?? BrowserWindow.getFocusedWindow() ?? undefined;
    const res = await dialog.showOpenDialog(win as BrowserWindow, {
      title: 'Add Music Folder to CueDeck Library',
      properties: ['openDirectory'],
    });
    if (res.canceled || res.filePaths.length === 0) {
      return listMergedTracks();
    }
    const nextFolders = Array.from(
      new Set([...persistedPreferences.watchedFolders, ...res.filePaths]),
    );
    savePersistedPreferences({ watchedFolders: nextFolders });
    return listMergedTracks();
  });

  ipcMain.handle('opendj:import-paths', (_event, paths: string[]): TrackMetadata[] => {
    if (Array.isArray(paths) && paths.length > 0) {
      fallbackEngine.addImportedPaths(paths);
    }
    return listMergedTracks();
  });

  ipcMain.handle('opendj:scan-music-folder', async (): Promise<TrackMetadata[]> => {
    try {
      const musicDir = app.getPath('music');
      if (musicDir && fs.existsSync(musicDir)) {
        await fallbackEngine.addMusicFolderShallowAsync(musicDir, 60);
      }
    } catch {
      scanUserMusicLibrary();
    }
    return listMergedTracks();
  });

  ipcMain.handle(
    'opendj:export-playlist-mix',
    async (_event, req: { trackIds: string[]; vibe: MixVibeId }): Promise<RecordingResult> => {
      try {
        const all = listMergedTracks();
        const byId = new Map(all.map((t) => [t.id, t]));
        const queue = (req.trackIds ?? [])
          .map((id) => byId.get(id))
          .filter((t): t is TrackMetadata => Boolean(t));
        const selected = queue.length > 0 ? queue : all;
        const win = activeWindow ?? BrowserWindow.getFocusedWindow() ?? undefined;
        const recDir = persistedPreferences.recordingsDir || getDefaultRecordingsDir();
        fs.mkdirSync(recDir, { recursive: true });
        const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 16);
        const saveRes = await dialog.showSaveDialog(win as BrowserWindow, {
          title: 'Export CueDeck AutoMix (.wav)',
          defaultPath: path.join(recDir, `cuedeck-automix-${stamp}.wav`),
          filters: [{ name: 'WAV Audio', extensions: ['wav'] }],
        });
        if (saveRes.canceled || !saveRes.filePath) {
          return { ok: false, error: 'Export cancelled' };
        }
        const rendered = renderPlaylistAutoMixWav({
          tracks: selected.map((t) => ({
            id: t.id,
            filePath: t.filePath,
            bpm: t.bpm,
            overdubs: overdubRegistry.listForTrack(t.id).map((od) => ({
              filePath: od.filePath ?? '',
              startSec: od.startSec,
              gain: od.gain,
              muted: od.muted,
            })),
          })),
          vibe: req.vibe ?? 'smooth_blend',
          outFilePath: saveRes.filePath,
        });
        return { ok: true, filePath: rendered.filePath, durationSec: rendered.durationSec };
      } catch (err) {
        return { ok: false, error: err instanceof Error ? err.message : String(err) };
      }
    },
  );

  ipcMain.handle('opendj:get-preferences', (): PersistedPreferences => {
    const prov: AiProviderId = persistedPreferences.aiProvider ?? 'acoustic_solver';
    const keyStatus = getApiKeyStatus(prov);
    return {
      ...persistedPreferences,
      aiProvider: prov,
      aiApiKey: '',
      aiKeyStored: keyStatus.keyStored,
      aiKeyMasked: keyStatus.masked,
    };
  });

  ipcMain.handle(
    'opendj:save-preferences',
    (_event, patch: Partial<PersistedPreferences>): PersistedPreferences => {
      const updated = savePersistedPreferences(patch);
      if (patch.audioDriverMode && nativeEngine && typeof nativeEngine.setAudioBackendMode === 'function') {
        const modeArg =
          patch.audioDriverMode === 'WASAPI Exclusive'
            ? 'wasapi_exclusive'
            : patch.audioDriverMode === 'Null Clock'
              ? 'null_clock'
              : 'wasapi_shared';
        try {
          nativeEngine.setAudioBackendMode(modeArg);
        } catch {
          // Ignore backend switch errors in headless mode
        }
      }
      return updated;
    },
  );

  ipcMain.handle(
    'opendj:start-recording',
    (_event, stateSnapshot?: Record<string, unknown>): RecordingResult => {
      try {
        const recDir = persistedPreferences.recordingsDir || getDefaultRecordingsDir();
        fs.mkdirSync(recDir, { recursive: true });
        const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
        const outPath = path.join(recDir, `cuedeck-mix-${stamp}.wav`);
        activeRecordingPath = outPath;
        if (nativeEngine && typeof nativeEngine.startRecording === 'function') {
          nativeEngine.startRecording(outPath);
        } else {
          fallbackRecorder.start(stateSnapshot);
        }
        return { ok: true, filePath: outPath };
      } catch (err) {
        return { ok: false, error: err instanceof Error ? err.message : String(err) };
      }
    },
  );

  ipcMain.handle(
    'opendj:stop-recording',
    (_event, stateSnapshot?: Record<string, unknown>): RecordingResult => {
      try {
        const recDir = persistedPreferences.recordingsDir || getDefaultRecordingsDir();
        const outPath =
          activeRecordingPath ??
          path.join(recDir, `cuedeck-mix-${Date.now()}.wav`);
        activeRecordingPath = null;
        if (nativeEngine && typeof nativeEngine.stopRecording === 'function') {
          const nativeRes = nativeEngine.stopRecording();
          return {
            ok: true,
            filePath: nativeRes?.filePath ?? outPath,
            durationSec: nativeRes?.durationSec,
          };
        }
        const res = fallbackRecorder.stop(outPath, stateSnapshot);
        return { ok: true, filePath: res.filePath, durationSec: res.durationSec };
      } catch (err) {
        return { ok: false, error: err instanceof Error ? err.message : String(err) };
      }
    },
  );

  ipcMain.handle(
    'opendj:export-arrange-mix',
    async (_event, req: ArrangeExportRequest): Promise<RecordingResult> => {
      try {
        const tracks = listMergedTracks();
        const trackA = tracks.find((t) => t.id === req.trackAId) ?? tracks[0];
        const trackB = tracks.find((t) => t.id === req.trackBId) ?? tracks[1] ?? tracks[0];
        if (!trackA || !trackB) {
          return { ok: false, error: 'Two tracks are required to export an Arrange transition.' };
        }
        const win = activeWindow ?? BrowserWindow.getFocusedWindow() ?? undefined;
        const recDir = persistedPreferences.recordingsDir || getDefaultRecordingsDir();
        fs.mkdirSync(recDir, { recursive: true });
        const defaultName = `${trackA.id}_x_${trackB.id}_transition.wav`;
        const saveRes = await dialog.showSaveDialog(win as BrowserWindow, {
          title: 'Export Mixed Transition WAV',
          defaultPath: path.join(recDir, defaultName),
          filters: [{ name: 'WAV Audio', extensions: ['wav'] }],
        });
        if (saveRes.canceled || !saveRes.filePath) {
          return { ok: false, error: 'Export cancelled' };
        }
        const rendered = renderArrangeTransitionWav({
          trackAPath: trackA.filePath,
          trackBPath: trackB.filePath,
          bpmA: trackA.bpm,
          bpmB: trackB.bpm,
          durationBeats: Math.max(4, req.durationBeats || 64),
          points: req.points ?? [],
          outFilePath: saveRes.filePath,
          overdubsA: overdubRegistry.listForTrack(trackA.id).map((od) => ({
            filePath: od.filePath ?? '',
            startSec: od.startSec,
            gain: od.gain,
            muted: od.muted,
          })),
          overdubsB: overdubRegistry.listForTrack(trackB.id).map((od) => ({
            filePath: od.filePath ?? '',
            startSec: od.startSec,
            gain: od.gain,
            muted: od.muted,
          })),
        });
        return { ok: true, filePath: rendered.filePath, durationSec: rendered.durationSec };
      } catch (err) {
        return { ok: false, error: err instanceof Error ? err.message : String(err) };
      }
    },
  );

  ipcMain.handle('opendj:sync-mcp-state', (_event, snapshot: Record<string, unknown>): void => {
    if (snapshot && typeof snapshot === 'object') {
      latestRendererSnapshot = snapshot;
      if (snapshot.mcpCapabilities && typeof snapshot.mcpCapabilities === 'object') {
        currentMcpCapabilities = snapshot.mcpCapabilities as McpCapabilityConfig;
      }
    }
  });

  async function loadDeckTrackInternal(
    deckId: DeckId,
    trackId: string,
    shiftOverride = false,
  ): Promise<DeckLoadResult> {
    const baseTrack = fallbackEngine.getTrackById(trackId);
    if (!baseTrack) {
      throw new Error(`Track not found: ${trackId}`);
    }
    overdubRegistry.clearDeck(deckId);
    for (let s = 0; s <= USER_OVERDUB_SLOT_MAX; s++) {
      clearedOverdubSlots.set(`${deckId}:${s}`, Date.now());
    }

    if (nativeEngine) {
      const loaded = await nativeEngine.loadTrack(
        toRustDeck(deckId),
        baseTrack.filePath,
        Boolean(shiftOverride),
      );
      const totalSamples = Math.max(1, Math.round(loaded.metadata.totalFrames));
      const sr = Math.max(8000, loaded.metadata.sampleRate);
      const nativePhrases =
        Array.isArray(loaded.phrases) && loaded.phrases.length > 0
          ? loaded.phrases.map((p) => {
              const rawLabel = String(p.label ?? 'Drop');
              const label = (
                ['Intro', 'Verse', 'Build', 'Drop', 'Breakdown', 'Outro'].includes(rawLabel)
                  ? rawLabel
                  : 'Drop'
              ) as TrackMetadata['phrases'][number]['label'];
              return {
                label,
                startSample: Math.max(0, Math.round(p.startSample)),
                endSample: Math.max(0, Math.round(p.endSample)),
              };
            })
          : buildPhrases(totalSamples);
      const enrichedTrack: TrackMetadata = {
        ...baseTrack,
        sampleRate: sr,
        totalSamples,
        durationSeconds: loaded.metadata.durationSec,
        bpm: Number(loaded.detectedBpm.toFixed(2)),
        integratedLufs: Number(loaded.metadata.integratedLufs.toFixed(2)),
        truePeakDbtp: Number(loaded.metadata.samplePeakDbfs.toFixed(2)),
        gridOffsetMs: Number(((loaded.firstBeatSample / sr) * 1000).toFixed(2)),
        phrases: nativePhrases,
        microWaveform: extractMicroWaveformFromNative(loaded.mipmaps, 40),
        acousticBars: Array.isArray(loaded.acousticBars) ? loaded.acousticBars : undefined,
        optimalMixInBar:
          typeof loaded.optimalMixInBar === 'number' ? loaded.optimalMixInBar : undefined,
        optimalMixOutBar:
          typeof loaded.optimalMixOutBar === 'number' ? loaded.optimalMixOutBar : undefined,
      };
      const pyramid = buildNativePyramid(trackId, loaded);
      nativeTrackMetaCache.set(trackId, enrichedTrack);
      nativeMipmapCache.set(trackId, pyramid);
      loadedDeckTracks[deckId] = enrichedTrack;
      return {
        deckId,
        track: enrichedTrack,
        pyramid,
        source: 'native-napi',
      };
    }

    const pyramid = ensureIpcClonablePyramid(fallbackEngine.loadTrackMipmaps(trackId), 'ipc-wav');
    loadedDeckTracks[deckId] = baseTrack;
    return {
      deckId,
      track: baseTrack,
      pyramid,
      source: 'ipc-wav',
    };
  }

  function stageTransactionInternal(req: GhostStageRequest): GhostStageResponse {
    const txId = req.txId || `ghost_tx_${++ghostTxSeq}`;
    if (!nativeEngine) {
      ghostOverrideTracker.onStage(txId);
      broadcastTelemetryNow();
      return { txId, status: 'staged', anchorBar: 2 };
    }

    const prevActiveId = ghostOverrideTracker.getActiveGhostTxId();
    if (prevActiveId) {
      try {
        nativeEngine.abortTransaction(prevActiveId);
      } catch {
        // Previous tx already completed or aborted
      }
    }

    const snap = nativeEngine.getSnapshot(false);
    const existingTxs = Array.isArray(snap.ghost_transactions)
      ? (snap.ghost_transactions as Array<Record<string, unknown>>)
      : [];
    for (const g of existingTxs) {
      const st = String(g.status ?? '').trim().toLowerCase();
      if (st === 'staged' || st === 'armed' || st === 'executing' || st === 'yielded_to_human') {
        const spec = (g.spec ?? {}) as Record<string, unknown>;
        const existingId = String(spec.tx_id ?? g.tx_id ?? '').trim();
        if (existingId && existingId !== prevActiveId) {
          try {
            nativeEngine.abortTransaction(existingId);
          } catch {
            // Already aborted
          }
        }
      }
    }

    const tel = (snap.telemetry ?? {}) as Record<string, unknown>;
    const telDecks = Array.isArray(tel.decks)
      ? (tel.decks as Array<Record<string, unknown>>)
      : [];
    const srcDeck = req.sourceDeck ?? 'A';
    const tgtDeck = req.targetDeck ?? 'B';
    const srcIdx = DECK_INDEX[srcDeck];
    const currentBeat = Number(telDecks[srcIdx]?.beat_pos ?? 0);
    const anchorBar = Math.max(1, Math.floor(Math.max(0, currentBeat) / 4) + 2);
    const totalBeats = Math.max(4, req.durationBeats || 64);

    const srcRust = toRustDeck(srcDeck);
    const tgtRust = toRustDeck(tgtDeck);
    const envelopes: Array<Record<string, unknown>> = [
      {
        target: `${tgtRust}.transport`,
        start_beat_offset: 0.0,
        op: 'play',
      },
    ];

    const pts = req.points && req.points.length >= 2 ? req.points : [];
    if (pts.length >= 2) {
      for (let i = 0; i < pts.length - 1; i++) {
        const p0 = pts[i];
        const p1 = pts[i + 1];
        const startOffset = Number((Math.max(0, p0.t) * totalBeats).toFixed(4));
        const segDur = Number((Math.max(0.01, p1.t - p0.t) * totalBeats).toFixed(4));
        envelopes.push(
          {
            target: `${srcRust}.fader`,
            start_beat_offset: startOffset,
            duration_beats: segDur,
            from: p0.deckAFader,
            to: p1.deckAFader,
            curve: 's_curve',
          },
          {
            target: `${tgtRust}.fader`,
            start_beat_offset: startOffset,
            duration_beats: segDur,
            from: p0.deckBFader,
            to: p1.deckBFader,
            curve: 's_curve',
          },
          {
            target: `${srcRust}.eq.low_db`,
            start_beat_offset: startOffset,
            duration_beats: segDur,
            from: p0.deckALowDb,
            to: p1.deckALowDb,
            curve: 's_curve',
          },
          {
            target: `${tgtRust}.eq.low_db`,
            start_beat_offset: startOffset,
            duration_beats: segDur,
            from: p0.deckBLowDb,
            to: p1.deckBLowDb,
            curve: 's_curve',
          },
        );
      }
    } else {
      envelopes.push(
        {
          target: `${srcRust}.fader`,
          start_beat_offset: 0.0,
          duration_beats: totalBeats,
          from: 1.0,
          to: 0.0,
          curve: 's_curve',
        },
        {
          target: `${tgtRust}.fader`,
          start_beat_offset: 0.0,
          duration_beats: totalBeats,
          from: 0.0,
          to: 1.0,
          curve: 's_curve',
        },
      );
    }

    const rec = nativeEngine.stageTransaction({
      tx_id: txId,
      summary: req.headline ?? '16-bar Equal-Power Bass Swap',
      anchor: {
        reference_deck: srcRust,
        bar: anchorBar,
        beat: 1,
        quantize_grid: 'bar',
      },
      envelopes,
    });

    ghostOverrideTracker.onStage(txId);
    activeGhostRefDeck = srcDeck;
    activeGhostAnchorBeat = Number(rec.anchor_beat ?? (anchorBar - 1) * 4);
    activeGhostDurationBeats = totalBeats;
    broadcastTelemetryNow();

    return {
      txId,
      status: String(rec.status ?? 'staged'),
      anchorBar,
    };
  }

  function approveTransactionInternal(txId?: string): void {
    const id = ghostOverrideTracker.onApprove(txId);
    if (!nativeEngine || !id) return;
    nativeEngine.approveTransaction(id);
    broadcastTelemetryNow();
  }

  function abortTransactionInternal(txId?: string): void {
    const id = ghostOverrideTracker.onAbort(txId);
    if (!nativeEngine || !id) return;
    try {
      nativeEngine.abortTransaction(id);
    } finally {
      broadcastTelemetryNow();
    }
  }

  ipcMain.handle(
    'opendj:load-deck-track',
    async (
      _event,
      deckId: DeckId,
      trackId: string,
      shiftOverride = false,
    ): Promise<DeckLoadResult> => {
      return loadDeckTrackInternal(deckId, trackId, shiftOverride);
    },
  );

  ipcMain.handle('opendj:load-mipmaps', (_event, trackId: string): TrackMipmapPyramid => {
    const nativeCached = nativeMipmapCache.get(trackId);
    if (nativeCached) {
      return ensureIpcClonablePyramid(nativeCached, 'native-napi');
    }
    return ensureIpcClonablePyramid(fallbackEngine.loadTrackMipmaps(trackId), 'ipc-wav');
  });

  ipcMain.on('opendj:set-visual-metering', (_event, active: boolean): void => {
    visualMeteringActive = Boolean(active);
    if (!visualMeteringActive) {
      lastFullSnap = null;
    }
  });

  ipcMain.on('opendj:commands-batch', (_event, rawCmds: unknown): void => {
    if (!Array.isArray(rawCmds) || rawCmds.length === 0) return;
    const normalizedBatch: Array<Record<string, unknown>> = [];
    for (const rawCmd of rawCmds) {
      if (!rawCmd || typeof rawCmd !== 'object') continue;
      const cmd = normalizeIncomingCommand(rawCmd as Record<string, unknown>);
      for (const safeCmd of expandSafeUserOverdubCommand(cmd)) {
        ghostOverrideTracker.onCommand(safeCmd);
        normalizedBatch.push(safeCmd);
      }
    }
    if (!nativeEngine || normalizedBatch.length === 0) return;
    if (typeof nativeEngine.dispatchCommandsBatch === 'function') {
      nativeEngine.dispatchCommandsBatch(normalizedBatch);
    } else {
      for (const cmd of normalizedBatch) {
        nativeEngine.dispatchCommand(cmd);
      }
    }
  });

  ipcMain.handle('opendj:command', (_event, rawCmd: Record<string, unknown>): void => {
    if (!rawCmd) return;
    const cmd = normalizeIncomingCommand(rawCmd);
    for (const safeCmd of expandSafeUserOverdubCommand(cmd)) {
      ghostOverrideTracker.onCommand(safeCmd);
      if (nativeEngine) {
        nativeEngine.dispatchCommand(safeCmd);
      }
    }
  });

  ipcMain.handle(
    'opendj:stage-tx',
    (_event, req: GhostStageRequest): GhostStageResponse => {
      return stageTransactionInternal(req);
    },
  );

  ipcMain.handle('opendj:approve-tx', (_event, txId?: string): void => {
    approveTransactionInternal(txId);
  });

  ipcMain.handle('opendj:abort-tx', (_event, txId?: string): void => {
    abortTransactionInternal(txId);
  });

  ipcMain.handle('opendj:set-explicit-approve', (_event, requireApprove: boolean): void => {
    if (!nativeEngine) return;
    nativeEngine.setRequireExplicitApprove(Boolean(requireApprove));
  });

  const sendUiCmd = (cmd: Record<string, unknown>) => {
    if (activeWindow && !activeWindow.isDestroyed() && !activeWindow.webContents.isDestroyed()) {
      activeWindow.webContents.send('opendj:mcp-ui-command', cmd);
    }
  };

  function resolveDeckTrack(deckId: DeckId): TrackMetadata | null {
    if (loadedDeckTracks[deckId]) return loadedDeckTracks[deckId]!;
    const list = listMergedTracks();
    const idx = DECK_INDEX[deckId];
    return list[idx] ?? list[0] ?? null;
  }

  function normalizeNativeLanes(
    rawLanes: unknown,
    durationBeats: number,
  ): ChoreographyLane[] {
    if (!Array.isArray(rawLanes)) return [];
    const span = Math.max(1, durationBeats);
    return rawLanes.map((item) => {
      const l = (item ?? {}) as Record<string, unknown>;
      const deck = fromRustDeck(l.deck) ?? 'A';
      const parameter = String(l.target ?? l.parameter ?? 'fader') as ChoreographyLane['parameter'];
      const rawKfs = Array.isArray(l.keyframes) ? (l.keyframes as Array<Record<string, unknown>>) : [];
      const keyframes = rawKfs.map((k) => {
        const beatOffset =
          typeof k.beatOffset === 'number'
            ? k.beatOffset
            : typeof k.offsetBeats === 'number'
              ? k.offsetBeats
              : Number(k.t ?? 0) * span;
        return {
          t: Math.max(0, Math.min(1, Number((beatOffset / span).toFixed(4)))),
          value: Number(k.value ?? 0),
        };
      });
      return { deck, parameter, keyframes };
    });
  }

  function toNativeLaneEnvelopes(
    lanes: ChoreographyLane[],
    durationBars: number,
  ): JsCustomLaneEnvelope[] {
    const totalBeats = Math.max(4, durationBars * 4);
    return lanes.map((lane) => {
      const rawLane = lane as unknown as Record<string, unknown>;
      const target = String(rawLane.target ?? rawLane.param ?? lane.parameter ?? 'fader');
      const keyframes: JsCustomKeyframe[] = (lane.keyframes ?? []).map((kf) => {
        const rawKf = kf as unknown as Record<string, unknown>;
        const beatOffset =
          typeof rawKf.beatOffset === 'number'
            ? rawKf.beatOffset
            : typeof rawKf.offsetBeats === 'number'
              ? rawKf.offsetBeats
              : Number(((kf.t ?? 0) * totalBeats).toFixed(3));
        return {
          beatOffset,
          value: Number(kf.value ?? 0),
          curve: typeof rawKf.curve === 'string' ? rawKf.curve : 's_curve',
        };
      });
      return {
        deck: toRustDeck(lane.deck),
        target,
        keyframes,
      };
    });
  }

  function analyzeTransitionInternal(
    fromDeck: DeckId,
    toDeck: DeckId,
    overlapBars = 16,
  ): TransitionAnalysisResult | null {
    const tA = resolveDeckTrack(fromDeck);
    const tB = resolveDeckTrack(toDeck);
    if (!tA || !tB) return null;
    const pA = nativeMipmapCache.get(tA.id);
    const pB = nativeMipmapCache.get(tB.id);
    const fallback = analyzeTransitionCompatibility(tA, tB, pA, pB, overlapBars, fromDeck, toDeck);

    if (nativeEngine && typeof nativeEngine.analyzeDeckTransition === 'function') {
      try {
        const nat = nativeEngine.analyzeDeckTransition(
          toRustDeck(fromDeck),
          toRustDeck(toDeck),
          overlapBars,
          tA.camelotKey,
          tB.camelotKey,
        );
        const vocalClashScore = Number(nat.vocalClashScore ?? fallback.vocalClashScore);
        const recommendAutoCarve = Boolean(nat.recommendAutoCarve ?? fallback.recommendAutoCarve);
        const resolvedVocalClashScore =
          typeof nat.resolvedVocalClashScore === 'number'
            ? nat.resolvedVocalClashScore
            : recommendAutoCarve
              ? Number((vocalClashScore * 0.22).toFixed(2))
              : vocalClashScore;
        const normalizedLanes = normalizeNativeLanes(nat.choreographyLanes, overlapBars * 4);
        return {
          ...fallback,
          overlapBars,
          recommendedOutBar: Number(nat.recommendedOutBar ?? fallback.recommendedOutBar),
          recommendedInBar: Number(nat.recommendedInBar ?? fallback.recommendedInBar),
          recommendedKeyShiftSemitones: Number(
            nat.recommendedKeyShiftSemitones ?? fallback.recommendedKeyShiftSemitones,
          ),
          vocalClashScore,
          resolvedVocalClashScore,
          vocalClashBars: Array.isArray(nat.vocalClashBars)
            ? (nat.vocalClashBars as number[])
            : fallback.vocalClashBars,
          bassClashScore: Number(nat.bassClashScore ?? fallback.bassClashScore),
          tempoDeltaBpm: Number(nat.tempoDeltaBpm ?? fallback.tempoDeltaBpm),
          recommendAutoCarve,
          rationale:
            typeof nat.rationale === 'string' && nat.rationale ? nat.rationale : fallback.rationale,
          choreographyLanes:
            normalizedLanes.length > 0 ? normalizedLanes : fallback.choreographyLanes,
        };
      } catch {
        // Fallback to mipmap acoustic solver
      }
    }
    return fallback;
  }

  async function generateAndLoadOverdubInternal(
    req: OverdubGenerateRequest,
  ): Promise<OverdubGenerateResult> {
    const deckId = req.deckId ?? 'A';
    const track =
      (req.trackId ? fallbackEngine.getTrackById(req.trackId) : null) ??
      resolveDeckTrack(deckId);
    if (!track) {
      return { ok: false, error: `No track loaded on Deck ${deckId}` };
    }

    const emitProgress = (ev: OverdubProgressEvent) => {
      if (activeWindow && !activeWindow.isDestroyed() && !activeWindow.webContents.isDestroyed()) {
        activeWindow.webContents.send('opendj:overdub-progress', ev);
      }
    };

    let resolvedReq = req;
    if (req.sourceMode === 'extract_stem' && req.sourceAudioPath) {
      const matchedTrack = listMergedTracks().find(
        (t) =>
          t.id === req.sourceAudioPath ||
          t.fileName === req.sourceAudioPath ||
          (t.filePath && path.resolve(t.filePath) === path.resolve(req.sourceAudioPath!)),
      );
      if (matchedTrack?.filePath) {
        resolvedReq = {
          ...req,
          sourceAudioPath: matchedTrack.filePath,
          sourceTitle: req.sourceTitle || matchedTrack.title,
        };
      }
    }

    const res = await generateOverdubStem({
      req: resolvedReq,
      track,
      onProgress: emitProgress,
    });
    if (!res.ok || !res.filePath) {
      return res;
    }

    const slot = overdubRegistry.pickFreeSlot(deckId, req.slot);
    clearedOverdubSlots.delete(`${deckId}:${slot}`);
    const gain = Math.max(0, Math.min(1.5, Number(req.gain ?? 0.9)));
    const startSec = Number(res.startSec ?? req.startSec ?? 0);
    const durationSec = Number(res.durationSec ?? Math.max(4, req.endSec - startSec));
    const label = res.label ?? 'AI Overdub';
    const instrument =
      res.instrument ??
      (req.sourceMode === 'extract_stem' ? `stem_${req.stemType ?? 'other'}` : req.instrument);

    if (nativeEngine && typeof nativeEngine.loadDeckOverdub === 'function') {
      nativeEngine.loadDeckOverdub(
        toRustDeck(deckId),
        slot,
        res.filePath,
        startSec,
        gain,
        label,
        instrument,
      );
    }

    overdubRegistry.setSlot(deckId, {
      slot,
      loaded: true,
      label,
      instrument,
      startSec,
      durationSec,
      gain,
      muted: false,
      activeNow: false,
      engineUsed: res.engineUsed,
      singerTone: res.singerTone,
      detectedKey: res.detectedKey,
      peakVramMb: res.peakVramMb,
      filePath: res.filePath,
      trackId: track.id,
      sourceMode: res.sourceMode ?? req.sourceMode,
      stemType: res.stemType ?? req.stemType,
      donorKey: res.donorKey,
      semitoneShift: res.semitoneShift,
    });
    broadcastTelemetryNow();

    return {
      ...res,
      slot,
    };
  }

  function clearOverdubInternal(deckId: DeckId, slot?: number): { ok: boolean } {
    if (typeof slot === 'number') {
      if (!isUserOverdubSlot(slot)) {
        return { ok: false };
      }
      clearedOverdubSlots.set(`${deckId}:${slot}`, Date.now());
      overdubRegistry.clearSlot(deckId, slot);
      nativeEngine?.dispatchCommand({
        type: 'clear_overdub',
        deck: toRustDeck(deckId),
        slot,
      });
    } else {
      for (let s = 0; s <= USER_OVERDUB_SLOT_MAX; s++) {
        clearedOverdubSlots.set(`${deckId}:${s}`, Date.now());
        nativeEngine?.dispatchCommand({
          type: 'clear_overdub',
          deck: toRustDeck(deckId),
          slot: s,
        });
      }
      overdubRegistry.clearDeck(deckId);
    }
    broadcastTelemetryNow();
    return { ok: true };
  }

  async function planVerifiedTransitionInternal(
    req: PlanVerifiedTransitionRequest,
  ): Promise<PlanVerifiedTransitionResult> {
    const trackA =
      (req.trackAId ? fallbackEngine.getTrackById(req.trackAId) : null) ??
      resolveDeckTrack('A');
    const trackB =
      (req.trackBId ? fallbackEngine.getTrackById(req.trackBId) : null) ??
      resolveDeckTrack('B');
    const trackAPath = req.trackAPath?.trim() || trackA?.filePath || '';
    const trackBPath = req.trackBPath?.trim() || trackB?.filePath || '';

    const res = await planVerifiedTransition({
      trackAPath,
      trackBPath,
      anchorBar: req.anchorBar,
      anchorDeck: req.anchorDeck,
    });
    if (!res.ok || !res.transition_plan) {
      return res;
    }

    let appliedToEngine = false;
    const shouldApply = req.applyToEngine !== false;
    const gatePassed = res.bad_mix_report?.passed !== false;
    if (shouldApply && (gatePassed || req.forceApply)) {
      if (nativeEngine && typeof nativeEngine.submitTransitionPlan === 'function') {
        try {
          nativeEngine.submitTransitionPlan(JSON.stringify(res.transition_plan));
          appliedToEngine = true;
          broadcastTelemetryNow();
        } catch (err) {
          return {
            ...res,
            ok: false,
            appliedToEngine: false,
            error: err instanceof Error ? err.message : String(err),
          };
        }
      }
    }

    const finalResult: PlanVerifiedTransitionResult = {
      ...res,
      appliedToEngine,
    };
    sendUiCmd({ action: 'verified_transition_planned', result: finalResult });
    return finalResult;
  }

  const mcpRuntimeCtx: McpRuntimeContext = {
    getLiveState: () => {
      if (nativeEngine) {
        const polled = pollNativeTelemetry();
        if (polled) {
          return { ...latestRendererSnapshot, nativeTelemetry: polled.packet };
        }
      }
      return latestRendererSnapshot;
    },
    listLibraryTracks: () => listMergedTracks(),
    getDeckTrack: (deckId) => resolveDeckTrack(deckId),
    getCapabilities: () => currentMcpCapabilities,
    isDeckOnAirLocked: (deckId) => {
      if (nativeEngine) {
        const polled = pollNativeTelemetry();
        if (polled) {
          return Boolean(polled.packet.decks[deckId]?.onAirLocked);
        }
      }
      const decks = (latestRendererSnapshot.decks ?? {}) as Record<string, Record<string, unknown>>;
      const d = decks[deckId];
      if (!d) return false;
      return Boolean(d.onAirLocked);
    },
    loadTrackToDeck: async (deckId, trackIdOrPath) => {
      try {
        let resolvedId = trackIdOrPath;
        if (!fallbackEngine.getTrackById(resolvedId)) {
          const byPath = fallbackEngine
            .listTracks()
            .find(
              (t) =>
                path.resolve(t.filePath).toLowerCase() ===
                path.resolve(trackIdOrPath).toLowerCase(),
            );
          if (byPath) {
            resolvedId = byPath.id;
          } else if (fs.existsSync(trackIdOrPath) && fs.statSync(trackIdOrPath).isFile()) {
            const added = fallbackEngine.addImportedPaths([trackIdOrPath]);
            if (added.length > 0) {
              resolvedId = added[0].id;
            }
          }
        }
        const loaded = await loadDeckTrackInternal(deckId, resolvedId, false);
        sendUiCmd({
          action: 'load_track',
          deck: deckId,
          trackId: resolvedId,
          track: loaded.track,
        });
        return { ok: true };
      } catch (err) {
        return { ok: false, error: err instanceof Error ? err.message : String(err) };
      }
    },
    seekDeckToBar: async (deckId, bar) => {
      const trk = resolveDeckTrack(deckId);
      if (!trk) return { ok: false, error: `No track loaded on Deck ${deckId}` };
      const samplesPerBar = (trk.sampleRate * 60 * 4) / Math.max(60, trk.bpm || 126);
      const sample = Math.max(0, Math.round((Math.max(1, bar) - 1) * samplesPerBar));
      if (nativeEngine) {
        nativeEngine.dispatchCommand({
          type: 'seek_sample',
          deck: toRustDeck(deckId),
          sample,
          shift_override: false,
        });
        broadcastTelemetryNow();
      }
      sendUiCmd({ action: 'seek_deck_to_bar', deck: deckId, bar });
      return { ok: true };
    },
    setDeckKeyShift: (deckId, semitones) => {
      const st = Math.max(-12, Math.min(12, Math.round(semitones)));
      if (nativeEngine) {
        nativeEngine.dispatchCommand({
          type: 'set_semitone_shift',
          deck: toRustDeck(deckId),
          semitones: st,
        });
        broadcastTelemetryNow();
      }
      sendUiCmd({ action: 'set_deck_key_shift', deck: deckId, semitones: st });
      return { ok: true };
    },
    setAutoCarve: (enabled, vocalDuckDb, bassDuckDb) => {
      const vMag = Math.min(9, Math.abs(Number(vocalDuckDb ?? 3.5)));
      const bMag = Math.min(9, Math.abs(Number(bassDuckDb ?? 4.0)));
      if (nativeEngine) {
        nativeEngine.dispatchCommand({
          type: 'set_auto_carve',
          enabled,
          vocal_duck_db: -vMag,
          bass_duck_db: -bMag,
        });
        broadcastTelemetryNow();
      }
      sendUiCmd({ action: 'set_auto_carve', enabled, vocalDuckDb: vMag, bassDuckDb: bMag });
      return { ok: true };
    },
    analyzeTransition: (fromDeck, toDeck, overlapBars) =>
      analyzeTransitionInternal(fromDeck, toDeck, overlapBars),
    stageCustomChoreography: async (req) => {
      let txId = '';
      if (nativeEngine && typeof nativeEngine.stageCustomChoreography === 'function') {
        try {
          const nativeLanes = toNativeLaneEnvelopes(req.lanes, req.durationBars);
          txId = nativeEngine.stageCustomChoreography(
            toRustDeck(req.anchorDeck),
            req.anchorBar,
            req.durationBars,
            req.headline,
            nativeLanes,
          );
          ghostOverrideTracker.onStage(txId);
          activeGhostRefDeck = req.anchorDeck;
          activeGhostDurationBeats = req.durationBars * 4;
          broadcastTelemetryNow();
        } catch {
          txId = '';
        }
      }
      if (!txId) {
        const res = stageTransactionInternal({
          sourceDeck: req.anchorDeck,
          targetDeck: req.anchorDeck === 'A' ? 'B' : 'A',
          durationBeats: req.durationBars * 4,
          headline: req.headline,
          points: req.points ?? [],
        });
        txId = res.txId;
      }
      sendUiCmd({ action: 'stage_custom_choreography', req, txId });
      return { txId, status: 'staged', anchorBar: req.anchorBar };
    },
    architectSet: (trackIds, overlapBars = 16) => {
      const all = listMergedTracks();
      const targetTracks =
        trackIds && trackIds.length > 0 ? all.filter((t) => trackIds.includes(t.id)) : all;
      const pyrMap: Record<string, TrackMipmapPyramid | undefined> = {};
      for (const [k, v] of nativeMipmapCache.entries()) {
        pyrMap[k] = v;
      }
      return architectFullSetMix(targetTracks.length > 0 ? targetTracks : all, pyrMap, overlapBars);
    },
    setMixerParams: (params) => {
      const deck = (params.deck as DeckId | undefined) ?? 'A';
      const rustDeck = toRustDeck(deck);
      if (nativeEngine) {
        if (typeof params.channelFader === 'number') {
          nativeEngine.dispatchCommand({
            type: 'set_channel_fader',
            deck: rustDeck,
            value: params.channelFader,
            from_hardware: false,
          });
        }
        if (typeof params.eqLowDb === 'number') {
          nativeEngine.dispatchCommand({
            type: 'set_eq_band_db',
            deck: rustDeck,
            band: 'low',
            db: params.eqLowDb,
            from_hardware: false,
          });
        }
        if (typeof params.eqMidDb === 'number') {
          nativeEngine.dispatchCommand({
            type: 'set_eq_band_db',
            deck: rustDeck,
            band: 'mid',
            db: params.eqMidDb,
            from_hardware: false,
          });
        }
        if (typeof params.eqHighDb === 'number') {
          nativeEngine.dispatchCommand({
            type: 'set_eq_band_db',
            deck: rustDeck,
            band: 'high',
            db: params.eqHighDb,
            from_hardware: false,
          });
        }
        if (typeof params.filterBipolar === 'number') {
          nativeEngine.dispatchCommand({
            type: 'set_filter_norm',
            deck: rustDeck,
            norm: params.filterBipolar,
            from_hardware: false,
          });
        }
        if (typeof params.dubEchoSend === 'number') {
          nativeEngine.dispatchCommand({
            type: 'set_dub_echo_send',
            deck: rustDeck,
            send: params.dubEchoSend,
          });
        }
        if (typeof params.crossfader === 'number') {
          nativeEngine.dispatchCommand({
            type: 'set_crossfader_position',
            position: params.crossfader,
            from_hardware: false,
          });
        }
        broadcastTelemetryNow();
      }
      sendUiCmd({ action: 'set_mixer_params', ...params });
      return { ok: true, applied: params };
    },
    stageGhostTransition: async (req) => {
      const res = stageTransactionInternal(req);
      sendUiCmd({ action: 'stage_ghost', req, txId: res.txId });
      return res;
    },
    approveStagedTransition: async (txId) => {
      approveTransactionInternal(txId);
      sendUiCmd({ action: 'approve_ghost', txId });
      return { ok: true };
    },
    abortTransition: async (txId) => {
      abortTransactionInternal(txId);
      sendUiCmd({ action: 'abort_ghost', txId });
      return { ok: true };
    },
    generateOverdub: async (req) => generateAndLoadOverdubInternal(req),
    clearOverdub: (deckId, slot) => clearOverdubInternal(deckId, slot),
    planVerifiedTransition: async (req) => planVerifiedTransitionInternal(req),
    analyzeTrackSurTaal: async (req) => analyzeTrackSurTaal(req),
    auditMashupSurTaal: async (req) => auditMashupSurTaal(req),
    buildVerifiedMashup: async (req) => buildVerifiedMashup(req),
    onAuditEntry: (entry) => {
      if (activeWindow && !activeWindow.isDestroyed() && !activeWindow.webContents.isDestroyed()) {
        activeWindow.webContents.send('opendj:mcp-audit', entry);
      }
    },
  };

  const agentRouter = new McpJsonRpcRouter(mcpRuntimeCtx);
  mcpServerHandle = startMcpHttpServer(mcpRuntimeCtx);

  ipcMain.handle(
    'opendj:run-ai-agent',
    async (_event, req: AiAgentRunRequest): Promise<AiAgentRunResponse> => {
      return runMultiTurnAiAgent(req, agentRouter, (step) => {
        if (activeWindow && !activeWindow.isDestroyed() && !activeWindow.webContents.isDestroyed()) {
          activeWindow.webContents.send('opendj:ai-step', step);
        }
      });
    },
  );

  ipcMain.handle(
    'opendj:analyze-transition',
    (_event, fromDeck: DeckId, toDeck: DeckId, overlapBars = 16): TransitionAnalysisResult | null => {
      return analyzeTransitionInternal(fromDeck, toDeck, overlapBars);
    },
  );

  ipcMain.handle(
    'opendj:architect-set',
    (_event, trackIds?: string[], overlapBars = 16): SetArchitectPlan => {
      return mcpRuntimeCtx.architectSet!(trackIds, overlapBars);
    },
  );

  ipcMain.handle('opendj:save-ai-key', (_event, provider: AiProviderId, apiKey: string) => {
    return saveEncryptedApiKey(provider, apiKey);
  });

  ipcMain.handle('opendj:clear-ai-key', (_event, provider: AiProviderId) => {
    return clearEncryptedApiKey(provider);
  });

  ipcMain.handle(
    'opendj:test-ai-connection',
    (_event, provider: AiProviderId, endpointUrl: string, modelName: string) => {
      return testAiProviderConnection(provider, endpointUrl, modelName);
    },
  );

  ipcMain.handle('opendj:list-mcp-clients', (): ExternalMcpClientStatus[] => {
    return listExternalMcpClients();
  });

  ipcMain.handle('opendj:install-mcp-client', (_event, clientId: ExternalMcpClientStatus['id']) => {
    return installMcpClientConfig(clientId, resolveMcpBridgePath());
  });

  ipcMain.handle('opendj:export-cue-sheet', async (_event, plan: SetArchitectPlan): Promise<RecordingResult> => {
    try {
      const win = activeWindow ?? BrowserWindow.getFocusedWindow() ?? undefined;
      const recDir = persistedPreferences.recordingsDir || getDefaultRecordingsDir();
      fs.mkdirSync(recDir, { recursive: true });
      const saveRes = await dialog.showSaveDialog(win as BrowserWindow, {
        title: 'Export AI Set Tracklist (.cue)',
        defaultPath: path.join(recDir, 'cuedeck-ai-set.cue'),
        filters: [{ name: 'CUE Sheet', extensions: ['cue'] }],
      });
      if (saveRes.canceled || !saveRes.filePath) {
        return { ok: false, error: 'CUE export cancelled' };
      }
      const allTracks = listMergedTracks();
      const byId = new Map(allTracks.map((t) => [t.id, t]));
      const lines = ['REM COMMENT "Generated by CueDeck AI Set Architect"', 'TITLE "CueDeck AI Set"', 'FILE "cuedeck-mix.wav" WAVE'];
      let accSec = 0;
      plan.orderedTrackIds.forEach((tid, idx) => {
        const trk = byId.get(tid);
        const mm = Math.floor(accSec / 60);
        const ss = Math.floor(accSec % 60);
        const ff = Math.floor((accSec % 1) * 75);
        lines.push(`  TRACK ${String(idx + 1).padStart(2, '0')} AUDIO`);
        lines.push(`    TITLE "${trk?.title ?? tid}"`);
        lines.push(`    PERFORMER "${trk?.artist ?? 'CueDeck'}"`);
        lines.push(`    INDEX 01 ${String(mm).padStart(2, '0')}:${String(ss).padStart(2, '0')}:${String(ff).padStart(2, '0')}`);
        accSec += Math.max(30, trk?.durationSeconds ?? 180) - 24;
      });
      fs.writeFileSync(saveRes.filePath, `${lines.join('\n')}\n`, 'utf8');
      return { ok: true, filePath: saveRes.filePath };
    } catch (err) {
      return { ok: false, error: err instanceof Error ? err.message : String(err) };
    }
  });

  ipcMain.handle('opendj:inspect-stem-runtime', async (): Promise<StemCacheInfo> => {
    const cacheDir = path.join(app.getPath('userData'), 'stem-cache');
    fs.mkdirSync(cacheDir, { recursive: true });
    const cachedTrackIds = fs
      .readdirSync(cacheDir, { withFileTypes: true })
      .filter((d) => d.isDirectory())
      .map((d) => d.name);

    const demucsCheck = await new Promise<{ ok: boolean; version?: string }>((resolve) => {
      execFile('demucs', ['--version'], { timeout: 1500 }, (err, stdout) => {
        if (err) {
          resolve({ ok: false });
        } else {
          resolve({ ok: true, version: stdout.trim() || 'installed' });
        }
      });
    });

    return {
      activeEngineLabel: 'Real-Time Zero-Latency DSP Isolator (Discrete Demucs Cache Optional)',
      demucsAvailable: demucsCheck.ok,
      demucsVersion: demucsCheck.version,
      cacheDir,
      cachedTrackIds,
    };
  });

  ipcMain.handle('opendj:import-discrete-stems', async (_event, trackId: string) => {
    const win = activeWindow ?? BrowserWindow.getFocusedWindow() ?? undefined;
    const res = await dialog.showOpenDialog(win as BrowserWindow, {
      title: 'Select 4 Discrete Stem WAVs (drums, bass, vocals, other)',
      properties: ['openFile', 'multiSelections'],
      filters: [{ name: 'WAV Stems', extensions: ['wav'] }],
    });
    if (res.canceled || res.filePaths.length < 4) {
      return { ok: false, message: 'Select 4 stem files containing drums, bass, vocals, and other in filenames.' };
    }
    const findStem = (kw: string) => res.filePaths.find((p) => path.basename(p).toLowerCase().includes(kw));
    const drums = findStem('drum') ?? res.filePaths[0];
    const bass = findStem('bass') ?? res.filePaths[1];
    const vocals = findStem('vocal') ?? res.filePaths[2];
    const other = findStem('other') ?? res.filePaths[3];
    if (nativeEngine && typeof nativeEngine.loadTrackDiscreteStems === 'function') {
      await nativeEngine.loadTrackDiscreteStems('deck_a', drums, bass, vocals, other, false);
    }
    return { ok: true, message: `Loaded discrete 4-stem WAV cache for ${trackId}.` };
  });

  ipcMain.handle('opendj:overdub-status', async (_event, forceRefresh = false) => {
    return getOverdubRuntimeStatus(Boolean(forceRefresh));
  });

  ipcMain.handle('opendj:overdub-install', async () => {
    return installNeuralOverdubRuntime((ev) => {
      if (activeWindow && !activeWindow.isDestroyed() && !activeWindow.webContents.isDestroyed()) {
        activeWindow.webContents.send('opendj:overdub-progress', ev);
      }
    });
  });

  ipcMain.handle('opendj:overdub-pick-donor', async (): Promise<DonorPickResult> => {
    const win = activeWindow ?? BrowserWindow.getFocusedWindow() ?? undefined;
    const res = await dialog.showOpenDialog(win as BrowserWindow, {
      title: 'Choose Source Song to Extract Stem From',
      properties: ['openFile'],
      filters: [
        { name: 'Audio Files', extensions: ['wav', 'mp3', 'flac', 'ogg', 'm4a', 'aac'] },
      ],
    });
    if (res.canceled || res.filePaths.length === 0) {
      return { canceled: true };
    }
    const filePath = res.filePaths[0];
    const existing = listMergedTracks().find(
      (t) => t.filePath && path.resolve(t.filePath) === path.resolve(filePath),
    );
    if (existing) {
      return {
        canceled: false,
        filePath,
        title: existing.title,
        durationSec: existing.durationSeconds,
      };
    }
    const probed = await probeDonorAudioFileAsync(filePath);
    return {
      canceled: false,
      filePath,
      title: probed.title,
      durationSec: probed.durationSec,
    };
  });

  ipcMain.handle('opendj:overdub-generate', async (_event, req: OverdubGenerateRequest) => {
    return generateAndLoadOverdubInternal(req);
  });

  ipcMain.handle('opendj:overdub-cancel', () => {
    return { ok: cancelActiveOverdub() };
  });

  ipcMain.handle(
    'automix:plan-verified-transition',
    async (_event, req: PlanVerifiedTransitionRequest): Promise<PlanVerifiedTransitionResult> => {
      return planVerifiedTransitionInternal(req ?? {});
    },
  );

  ipcMain.handle('opendj:run-demucs-stems', async (_event, trackId: string) => {
    const trk = fallbackEngine.getTrackById(trackId);
    if (!trk) return { ok: false, message: 'Track not found.' };
    const cacheDir = path.join(app.getPath('userData'), 'stem-cache', trackId);
    fs.mkdirSync(cacheDir, { recursive: true });
    return new Promise<{ ok: boolean; message: string }>((resolve) => {
      const child = spawn('demucs', ['-o', cacheDir, trk.filePath], { stdio: 'ignore' });
      child.on('error', () => {
        resolve({ ok: false, message: 'demucs CLI not found on PATH; DSP isolator remains active.' });
      });
      child.on('exit', (code) => {
        resolve(
          code === 0
            ? { ok: true, message: `Demucs stems cached for ${trk.title}.` }
            : { ok: false, message: `Demucs exited with code ${code}.` },
        );
      });
    });
  });
}

function buildNativeApplicationMenu(): void {
  const sendAction = (action: string) => {
    const win = activeWindow ?? BrowserWindow.getFocusedWindow();
    if (win && !win.isDestroyed() && !win.webContents.isDestroyed()) {
      win.webContents.send('opendj:menu-action', action);
    }
  };

  const template: Electron.MenuItemConstructorOptions[] = [
    {
      label: 'File',
      submenu: [
        { label: 'Add Songs...', accelerator: 'CmdOrCtrl+O', click: () => sendAction('import-files') },
        { label: 'Add Music Folder...', click: () => sendAction('import-folder') },
        { label: 'Scan ~/Music Library', click: () => sendAction('scan-music') },
        { type: 'separator' },
        { label: 'Start / Stop Mix Recording', accelerator: 'CmdOrCtrl+R', click: () => sendAction('toggle-recording') },
        { type: 'separator' },
        { label: 'Preferences...', accelerator: 'CmdOrCtrl+,', click: () => sendAction('open-preferences') },
        { type: 'separator' },
        { role: 'quit' },
      ],
    },
    {
      label: 'View',
      submenu: [
        { label: 'AutoMix (Home)', click: () => sendAction('view-automix') },
        { label: 'Library', accelerator: 'F1', click: () => sendAction('view-library') },
        { label: 'Studio (Timeline)', accelerator: 'F3', click: () => sendAction('view-arrange') },
        { label: 'Pro Decks (Manual DJ)', accelerator: 'F2', click: () => sendAction('view-perform') },
        { type: 'separator' },
        { label: 'Toggle 2-Deck / 4-Deck', accelerator: 'Shift+F2', click: () => sendAction('toggle-4deck') },
        { label: 'Toggle Quick Crate Drawer', click: () => sendAction('toggle-quick-crate') },
        { label: 'Master & Metering Drawer', accelerator: 'F4', click: () => sendAction('toggle-master-drawer') },
        { type: 'separator' },
        { role: 'togglefullscreen' },
        { role: 'toggleDevTools' },
      ],
    },
    {
      label: 'Playback',
      submenu: [
        { label: 'Play / Pause AutoMix', click: () => sendAction('toggle-automix-play') },
        { label: 'Mix Next Song Now', click: () => sendAction('mix-next-now') },
        { type: 'separator' },
        { label: 'Emergency Manual Override', accelerator: 'Shift+Esc', click: () => sendAction('panic-override') },
      ],
    },
    {
      label: 'Audio',
      submenu: [
        { label: 'Toggle Split-Cue Mono', click: () => sendAction('toggle-split-cue') },
        { label: 'Toggle On-Air Deck Lock', click: () => sendAction('toggle-on-air-lock') },
        { label: 'Audio & Routing Preferences...', click: () => sendAction('open-preferences-audio') },
      ],
    },
    {
      label: 'AI',
      submenu: [
        { label: 'AI Mix Assistant', accelerator: 'CmdOrCtrl+K', click: () => sendAction('open-ai-spotlight') },
        { label: 'Stage 16-Bar Bass Swap', click: () => sendAction('stage-ghost') },
        { label: 'Approve Staged Ghost', click: () => sendAction('approve-ghost') },
        { label: 'Abort Staged Ghost', click: () => sendAction('abort-ghost') },
        { type: 'separator' },
        { label: 'MCP Bridge Settings...', click: () => sendAction('open-preferences-ai') },
      ],
    },
    {
      label: 'Help',
      submenu: [
        { label: 'Keyboard Shortcuts & Controllers...', click: () => sendAction('open-preferences-controllers') },
        { type: 'separator' },
        {
          label: 'About CueDeck',
          click: () => {
            const iconPath = resolveWindowIconPath();
            const iconImg = iconPath ? nativeImage.createFromPath(iconPath) : undefined;
            const win = activeWindow ?? BrowserWindow.getFocusedWindow() ?? undefined;
            void dialog.showMessageBox(win as BrowserWindow, {
              type: 'info',
              title: 'About CueDeck',
              message: 'CueDeck v0.5.0',
              detail:
                'Effortless AI AutoMix Player, AI Bandmate Overdubs, Psychoacoustic Verified Transitions & Real-Time Rust Mixing Studio\n\nLicense: MIT OR Apache-2.0\nhttps://github.com/Pratham-Solanki911/cuedeck',
              icon: iconImg && !iconImg.isEmpty() ? iconImg : undefined,
              buttons: ['OK'],
            });
          },
        },
      ],
    },
  ];

  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

function createMainWindow(): BrowserWindow {
  // Enforce COOP/COEP headers so zero-copy SharedArrayBuffer works in Electron renderer
  session.defaultSession.webRequest.onHeadersReceived((details, callback) => {
    callback({
      responseHeaders: {
        ...details.responseHeaders,
        'Cross-Origin-Opener-Policy': ['same-origin'],
        'Cross-Origin-Embedder-Policy': ['require-corp'],
      },
    });
  });

  const windowIconPath = resolveWindowIconPath();
  const win = new BrowserWindow({
    width: 1440,
    height: 860,
    minWidth: 1024,
    minHeight: 640,
    backgroundColor: '#0e0d0c',
    icon: windowIconPath,
    title: 'CueDeck — Live Performance & Mastering Console',
    autoHideMenuBar: false,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
      backgroundThrottling: false,
    },
  });

  win.webContents.setFrameRate(120);

  win.webContents.on('did-finish-load', () => {
    startTelemetryPump(win);
  });

  win.on('closed', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      stopTelemetryPump();
    }
  });

  const devServerUrl = process.env.VITE_DEV_SERVER_URL;
  if (devServerUrl) {
    void win.loadURL(devServerUrl);
  } else {
    void win.loadFile(path.join(__dirname, '../dist/index.html'));
  }

  return win;
}

void app.whenReady().then(() => {
  loadPersistedPreferences();
  registerIpcHandlers();
  buildNativeApplicationMenu();
  createMainWindow();
  void getOverdubRuntimeStatus(false);
  setTimeout(() => {
    void scanUserMusicLibraryAsync();
  }, 50);

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createMainWindow();
    }
  });
});

app.on('before-quit', () => {
  stopTelemetryPump();
  mcpServerHandle?.close();
  mcpServerHandle = null;
  nativeEngine = null;
});

app.on('will-quit', () => {
  stopTelemetryPump();
  mcpServerHandle?.close();
  mcpServerHandle = null;
  nativeEngine = null;
  setImmediate(() => {
    app.exit(0);
  });
});

app.on('window-all-closed', () => {
  stopTelemetryPump();
  mcpServerHandle?.close();
  mcpServerHandle = null;
  nativeEngine = null;
  if (process.platform !== 'darwin') {
    app.quit();
  }
});
