import {
  AiAgentRunRequest,
  AiAgentRunResponse,
  AiAgentStep,
  AiProviderId,
  ArrangeExportRequest,
  DeckId,
  DeckLoadResult,
  DonorPickResult,
  EngineHealthSnapshot,
  ExternalMcpClientStatus,
  GhostStageRequest,
  GhostStageResponse,
  LiveEngineTelemetryPacket,
  McpAuditEntry,
  MipmapLevelData,
  MipmapLevelSamples,
  MixVibeId,
  OverdubGenerateRequest,
  OverdubGenerateResult,
  OverdubProgressEvent,
  OverdubRuntimeStatus,
  PersistedPreferences,
  PhraseSegment,
  PlanVerifiedTransitionRequest,
  PlanVerifiedTransitionResult,
  RecordingResult,
  SetArchitectPlan,
  StemCacheInfo,
  TrackMetadata,
  TrackMipmapPyramid,
  TransitionAnalysisResult,
} from './types';
import { allocateSharedOrArrayBuffer, SharedTelemetryView } from './sharedMemory';
import { analyzeTransitionCompatibility, architectFullSetMix } from '../engine/acousticSolver';

function createPhrases(totalSamples: number): PhraseSegment[] {
  return [
    { label: 'Intro', startSample: 0, endSample: Math.floor(totalSamples * 0.14) },
    { label: 'Build', startSample: Math.floor(totalSamples * 0.14), endSample: Math.floor(totalSamples * 0.28) },
    { label: 'Drop', startSample: Math.floor(totalSamples * 0.28), endSample: Math.floor(totalSamples * 0.56) },
    { label: 'Breakdown', startSample: Math.floor(totalSamples * 0.56), endSample: Math.floor(totalSamples * 0.72) },
    { label: 'Drop', startSample: Math.floor(totalSamples * 0.72), endSample: Math.floor(totalSamples * 0.86) },
    { label: 'Outro', startSample: Math.floor(totalSamples * 0.86), endSample: totalSamples },
  ];
}

function makeMicroWave(seed: number, columns = 40): number[] {
  const out: number[] = [];
  for (let i = 0; i < columns; i++) {
    const pos = i / columns;
    const env = pos < 0.14 || pos > 0.86 ? 0.45 : pos > 0.56 && pos < 0.72 ? 0.52 : 0.92;
    const pulse = 0.65 + 0.35 * Math.abs(Math.sin(i * 1.7 + seed));
    out.push(
      Math.min(1, env * pulse * 0.95),
      Math.min(1, env * (0.55 + 0.4 * Math.abs(Math.cos(i * 2.3 + seed)))),
      Math.min(1, env * (0.4 + 0.45 * Math.abs(Math.sin(i * 3.1 + seed * 1.4)))),
    );
  }
  return out;
}

export const STANDALONE_FIXTURE_TRACKS: TrackMetadata[] = [
  {
    id: 'track1',
    filePath: 'track1.wav',
    fileName: 'track1.wav',
    title: 'Obsidian Pulse (Original Club Mix)',
    artist: 'Kessler & Vance',
    sampleRate: 48000,
    channels: 2,
    bitsPerSample: 16,
    totalSamples: 8460000,
    durationSeconds: 176.25,
    bpm: 126.0,
    camelotKey: '8A',
    integratedLufs: -13.8,
    truePeakDbtp: -1.1,
    bitrateKbps: 1536,
    gridOffsetMs: 0,
    stemsReady: true,
    phrases: createPhrases(8460000),
    microWaveform: makeMicroWave(1.1),
  },
  {
    id: 'track2',
    filePath: 'track2.wav',
    fileName: 'track2.wav',
    title: 'Subterranean Drift (Dub Tool)',
    artist: 'Mira Solis',
    sampleRate: 48000,
    channels: 2,
    bitsPerSample: 16,
    totalSamples: 10503538,
    durationSeconds: 218.82,
    bpm: 126.0,
    camelotKey: '9A',
    integratedLufs: -14.1,
    truePeakDbtp: -1.0,
    bitrateKbps: 1536,
    gridOffsetMs: 0,
    stemsReady: true,
    phrases: createPhrases(10503538),
    microWaveform: makeMicroWave(2.7),
  },
  {
    id: 'track3',
    filePath: 'cuedeck_demo_analog_skyline.wav',
    fileName: 'cuedeck_demo_analog_skyline.wav',
    title: 'Analog Skyline (Dub Revision)',
    artist: 'Nadia Vane',
    sampleRate: 48000,
    channels: 2,
    bitsPerSample: 16,
    totalSamples: 7503880,
    durationSeconds: 156.33,
    bpm: 128.0,
    camelotKey: '8A',
    integratedLufs: -14.0,
    truePeakDbtp: -1.2,
    bitrateKbps: 1536,
    gridOffsetMs: 0,
    stemsReady: true,
    phrases: createPhrases(7503880),
    microWaveform: makeMicroWave(4.2),
  },
  {
    id: 'track4',
    filePath: 'cuedeck_demo_nocturne_808.wav',
    fileName: 'cuedeck_demo_nocturne_808.wav',
    title: 'Nocturne 808 (Warehouse Tool)',
    artist: 'CueDeck Sound Lab',
    sampleRate: 48000,
    channels: 2,
    bitsPerSample: 24,
    totalSamples: 8460000,
    durationSeconds: 176.25,
    bpm: 124.0,
    camelotKey: '7A',
    integratedLufs: -13.9,
    truePeakDbtp: -0.9,
    bitrateKbps: 2304,
    gridOffsetMs: 0,
    stemsReady: true,
    phrases: createPhrases(8460000),
    microWaveform: makeMicroWave(7.4),
  },
];

function buildSyntheticPyramid(track: TrackMetadata): TrackMipmapPyramid {
  const seed = track.id.charCodeAt(0) + track.id.length * 7;
  const samplesPerBeat = (track.sampleRate * 60) / track.bpm;

  const buildLevel = (samplesPerTexel: MipmapLevelSamples): MipmapLevelData => {
    const texelCount = Math.max(1, Math.ceil(track.totalSamples / samplesPerTexel));
    const buffer = allocateSharedOrArrayBuffer(texelCount * 6 * Float32Array.BYTES_PER_ELEMENT);
    const f32 = new Float32Array(buffer);

    for (let i = 0; i < texelCount; i++) {
      const samplePos = i * samplesPerTexel;
      const normPos = samplePos / Math.max(1, track.totalSamples);
      const phraseEnv =
        normPos < 0.14 ? 0.55 : normPos > 0.86 ? 0.48 : normPos > 0.56 && normPos < 0.72 ? 0.42 : 0.96;
      const beatPhase = (samplePos % samplesPerBeat) / samplesPerBeat;
      const kickTransient = Math.exp(-beatPhase * 6.5);
      const offbeatHat = beatPhase > 0.46 && beatPhase < 0.62 ? 0.78 : 0.24;
      const harmonicSwirl = 0.5 + 0.45 * Math.sin(i * 0.09 + seed);

      const bassAmp = Math.min(1, phraseEnv * (0.35 + 0.65 * kickTransient));
      const midAmp = Math.min(1, phraseEnv * (0.28 + 0.55 * harmonicSwirl));
      const highAmp = Math.min(1, phraseEnv * (0.18 + 0.68 * offbeatHat));

      const o = i * 6;
      f32[o + 0] = -bassAmp;
      f32[o + 1] = bassAmp;
      f32[o + 2] = midAmp;
      f32[o + 3] = highAmp;
      f32[o + 4] = Math.min(1, midAmp * 0.92);
      f32[o + 5] = bassAmp;
    }

    return { samplesPerTexel, texelCount, buffer };
  };

  return {
    trackId: track.id,
    sampleRate: track.sampleRate,
    totalSamples: track.totalSamples,
    levels: {
      128: buildLevel(128),
      512: buildLevel(512),
      4096: buildLevel(4096),
      32768: buildLevel(32768),
    },
    source: 'synthetic-standalone',
  };
}

export class EngineBridgeClient {
  public readonly telemetryView: SharedTelemetryView;
  private readonly pyramidCache = new Map<string, TrackMipmapPyramid>();

  constructor() {
    // Allocate SharedArrayBuffer strictly inside the Renderer main world (never across contextBridge!)
    this.telemetryView = new SharedTelemetryView();
    if (typeof window !== 'undefined' && window.opendjBridge) {
      if (typeof window.opendjBridge.getTelemetrySnapshot === 'function') {
        const snap = window.opendjBridge.getTelemetrySnapshot();
        if (snap && snap.length > 0) {
          this.telemetryView.syncFromSnapshot(snap);
        }
      }
      if (typeof window.opendjBridge.onTelemetrySync === 'function') {
        window.opendjBridge.onTelemetrySync((snap) => {
          this.telemetryView.syncFromSnapshot(snap);
        });
      }
    }
  }

  public async getEngineStatus(): Promise<EngineHealthSnapshot> {
    if (typeof window !== 'undefined' && window.opendjBridge) {
      return window.opendjBridge.getEngineStatus();
    }
    return {
      backendName: 'Node WAV Mipmap Simulation Bridge',
      audioDriver:
        typeof navigator !== 'undefined' && /mac/i.test(navigator.platform)
          ? 'CoreAudio (macOS)'
          : typeof navigator !== 'undefined' && /linux/i.test(navigator.platform)
            ? 'PipeWire / ALSA'
            : 'WASAPI Shared',
      sampleRateHz: 48000,
      bufferFrames: 128,
      roundTripLatencyMs: 2.67,
      xrunCount: 0,
      masterIntegratedLufs: -14.0,
      masterShortTermLufs: -13.9,
      masterMomentaryLufs: -13.7,
      masterTruePeakDbtp: -1.0,
      phaseCorrelation: 0.88,
      sharedArrayBufferActive: this.telemetryView.isShared,
    };
  }

  public async listTracks(): Promise<TrackMetadata[]> {
    if (typeof window !== 'undefined' && window.opendjBridge) {
      const tracks = await window.opendjBridge.listTracks();
      if (tracks.length > 0) {
        return tracks;
      }
    }
    return STANDALONE_FIXTURE_TRACKS;
  }

  public async loadTrackMipmaps(track: TrackMetadata): Promise<TrackMipmapPyramid> {
    const cached = this.pyramidCache.get(track.id);
    if (cached) {
      return cached;
    }

    if (typeof window !== 'undefined' && window.opendjBridge) {
      const pyramid = await window.opendjBridge.loadTrackMipmaps(track.id);
      const promoted: TrackMipmapPyramid = {
        ...pyramid,
        source: pyramid.source ?? 'ipc-wav',
      };
      this.pyramidCache.set(track.id, promoted);
      return promoted;
    }

    const synth = buildSyntheticPyramid(track);
    this.pyramidCache.set(track.id, synth);
    return synth;
  }

  public async loadDeckTrack(
    deckId: DeckId,
    track: TrackMetadata,
    shiftOverride = false,
  ): Promise<DeckLoadResult> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.loadDeckTrack === 'function'
    ) {
      const res = await window.opendjBridge.loadDeckTrack(deckId, track.id, shiftOverride);
      this.pyramidCache.set(res.track.id, res.pyramid);
      return res;
    }

    const pyramid = await this.loadTrackMipmaps(track);
    return {
      deckId,
      track,
      pyramid,
      source: pyramid.source === 'native-napi' ? 'native-napi' : 'ipc-wav',
    };
  }

  public onLiveTelemetry(listener: (packet: LiveEngineTelemetryPacket) => void): () => void {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.onLiveTelemetry === 'function'
    ) {
      return window.opendjBridge.onLiveTelemetry(listener);
    }
    return () => {};
  }

  public dispatchRtCommand(cmd: Record<string, unknown>): void {
    if (typeof window !== 'undefined' && window.opendjBridge) {
      if (typeof window.opendjBridge.dispatchCommandsBatch === 'function') {
        window.opendjBridge.dispatchCommandsBatch([cmd]);
      } else {
        void window.opendjBridge.dispatchCommand(cmd);
      }
    }
  }

  public dispatchRtCommandsBatch(cmds: Array<Record<string, unknown>>): void {
    if (cmds.length === 0) return;
    if (typeof window !== 'undefined' && window.opendjBridge) {
      if (typeof window.opendjBridge.dispatchCommandsBatch === 'function') {
        window.opendjBridge.dispatchCommandsBatch(cmds);
      } else {
        for (const cmd of cmds) {
          void window.opendjBridge.dispatchCommand(cmd);
        }
      }
    }
  }

  public setVisualMetering(active: boolean): void {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.setVisualMetering === 'function'
    ) {
      window.opendjBridge.setVisualMetering(active);
    }
  }

  public dispatchCommand(type: string, payload?: Record<string, unknown>): void {
    if (typeof window !== 'undefined' && window.opendjBridge) {
      void window.opendjBridge.dispatchCommand(payload ? { type, ...payload } : { type });
    }
  }

  public async stageTransaction(req: GhostStageRequest): Promise<GhostStageResponse | null> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.stageTransaction === 'function'
    ) {
      return window.opendjBridge.stageTransaction(req);
    }
    return null;
  }

  public async approveTransaction(txId?: string): Promise<void> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.approveTransaction === 'function'
    ) {
      await window.opendjBridge.approveTransaction(txId);
    }
  }

  public async abortTransaction(txId?: string): Promise<void> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.abortTransaction === 'function'
    ) {
      await window.opendjBridge.abortTransaction(txId);
    }
  }

  public setRequireExplicitApprove(requireApprove: boolean): void {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.setRequireExplicitApprove === 'function'
    ) {
      void window.opendjBridge.setRequireExplicitApprove(requireApprove);
    }
  }

  public async openFilesDialog(): Promise<TrackMetadata[]> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.openFilesDialog === 'function'
    ) {
      return window.opendjBridge.openFilesDialog();
    }
    return [];
  }

  public async openFolderDialog(): Promise<TrackMetadata[]> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.openFolderDialog === 'function'
    ) {
      return window.opendjBridge.openFolderDialog();
    }
    return [];
  }

  public async importPaths(paths: string[]): Promise<TrackMetadata[]> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.importPaths === 'function'
    ) {
      return window.opendjBridge.importPaths(paths);
    }
    return [];
  }

  public async startRecording(stateSnapshot?: Record<string, unknown>): Promise<RecordingResult> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.startRecording === 'function'
    ) {
      return window.opendjBridge.startRecording(stateSnapshot);
    }
    return { ok: true };
  }

  public async stopRecording(stateSnapshot?: Record<string, unknown>): Promise<RecordingResult> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.stopRecording === 'function'
    ) {
      return window.opendjBridge.stopRecording(stateSnapshot);
    }
    return { ok: false, error: 'Recording bridge unavailable in standalone browser mode' };
  }

  public async exportArrangeMix(req: ArrangeExportRequest): Promise<RecordingResult> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.exportArrangeMix === 'function'
    ) {
      return window.opendjBridge.exportArrangeMix(req);
    }
    return { ok: false, error: 'WAV mixdown requires Electron desktop runtime' };
  }

  public async exportPlaylistMix(req: {
    trackIds: string[];
    vibe: MixVibeId;
  }): Promise<RecordingResult> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.exportPlaylistMix === 'function'
    ) {
      return window.opendjBridge.exportPlaylistMix(req);
    }
    return { ok: false, error: 'Playlist WAV export requires Electron desktop runtime' };
  }

  public async scanMusicFolder(): Promise<TrackMetadata[]> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.scanMusicFolder === 'function'
    ) {
      return window.opendjBridge.scanMusicFolder();
    }
    return [];
  }

  public async exportCueSheet(plan: SetArchitectPlan): Promise<RecordingResult> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.exportCueSheet === 'function'
    ) {
      return window.opendjBridge.exportCueSheet(plan);
    }
    return { ok: false, error: 'CUE export requires Electron desktop runtime' };
  }

  public async runAiAgent(req: AiAgentRunRequest): Promise<AiAgentRunResponse> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.runAiAgent === 'function'
    ) {
      return window.opendjBridge.runAiAgent(req);
    }
    return {
      ok: true,
      providerUsed: 'acoustic_solver',
      assistantText: 'Acoustic solver ready (Electron IPC offline in unit mode).',
      steps: [],
    };
  }

  public onAiStep(listener: (step: AiAgentStep) => void): () => void {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.onAiStep === 'function'
    ) {
      return window.opendjBridge.onAiStep(listener);
    }
    return () => {};
  }

  public async analyzeTransition(
    fromDeck: DeckId,
    toDeck: DeckId,
    trackA: TrackMetadata | null,
    trackB: TrackMetadata | null,
    overlapBars = 16,
  ): Promise<TransitionAnalysisResult | null> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.analyzeTransition === 'function'
    ) {
      return window.opendjBridge.analyzeTransition(fromDeck, toDeck, overlapBars);
    }
    if (trackA && trackB) {
      return analyzeTransitionCompatibility(
        trackA,
        trackB,
        this.pyramidCache.get(trackA.id),
        this.pyramidCache.get(trackB.id),
        overlapBars,
        fromDeck,
        toDeck,
      );
    }
    return null;
  }

  public async architectSet(
    tracks: TrackMetadata[],
    overlapBars = 16,
  ): Promise<SetArchitectPlan> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.architectSet === 'function'
    ) {
      return window.opendjBridge.architectSet(
        tracks.map((t) => t.id),
        overlapBars,
      );
    }
    const pyrMap: Record<string, TrackMipmapPyramid | undefined> = {};
    for (const t of tracks) {
      pyrMap[t.id] = this.pyramidCache.get(t.id);
    }
    return architectFullSetMix(tracks, pyrMap, overlapBars);
  }

  public async saveAiApiKey(
    provider: AiProviderId,
    apiKey: string,
  ): Promise<{ ok: boolean; keyStored: boolean; masked?: string; error?: string }> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.saveAiApiKey === 'function'
    ) {
      return window.opendjBridge.saveAiApiKey(provider, apiKey);
    }
    return { ok: false, keyStored: false, error: 'Keychain requires Electron runtime.' };
  }

  public async clearAiApiKey(provider: AiProviderId): Promise<{ ok: boolean }> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.clearAiApiKey === 'function'
    ) {
      return window.opendjBridge.clearAiApiKey(provider);
    }
    return { ok: false };
  }

  public async testAiConnection(
    provider: AiProviderId,
    endpointUrl: string,
    modelName: string,
  ): Promise<{ ok: boolean; message: string }> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.testAiConnection === 'function'
    ) {
      return window.opendjBridge.testAiConnection(provider, endpointUrl, modelName);
    }
    return { ok: provider === 'acoustic_solver', message: 'Offline mode' };
  }

  public async listMcpClients(): Promise<ExternalMcpClientStatus[]> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.listMcpClients === 'function'
    ) {
      return window.opendjBridge.listMcpClients();
    }
    return [];
  }

  public async installMcpClient(
    clientId: ExternalMcpClientStatus['id'],
  ): Promise<{ ok: boolean; backupPath?: string; message: string }> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.installMcpClient === 'function'
    ) {
      return window.opendjBridge.installMcpClient(clientId);
    }
    return { ok: false, message: 'Electron runtime required.' };
  }

  public async inspectStemRuntime(): Promise<StemCacheInfo> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.inspectStemRuntime === 'function'
    ) {
      return window.opendjBridge.inspectStemRuntime();
    }
    return {
      activeEngineLabel: 'Real-Time Zero-Latency DSP Isolator (Discrete Demucs Cache Optional)',
      demucsAvailable: false,
      cacheDir: '',
      cachedTrackIds: [],
    };
  }

  public async importDiscreteStems(trackId: string): Promise<{ ok: boolean; message: string }> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.importDiscreteStems === 'function'
    ) {
      return window.opendjBridge.importDiscreteStems(trackId);
    }
    return { ok: false, message: 'Electron runtime required.' };
  }

  public async runDemucsStems(trackId: string): Promise<{ ok: boolean; message: string }> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.runDemucsStems === 'function'
    ) {
      return window.opendjBridge.runDemucsStems(trackId);
    }
    return { ok: false, message: 'Electron runtime required.' };
  }

  public async getOverdubStatus(forceRefresh = false): Promise<OverdubRuntimeStatus> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.getOverdubStatus === 'function'
    ) {
      return window.opendjBridge.getOverdubStatus(forceRefresh);
    }
    return {
      neuralReady: false,
      deviceName: 'Instant DSP Ready (Browser Mode)',
      totalVramMb: 0,
      recommendedVramMode: 'instant_dsp',
      modelsCached: false,
      installDir: '',
      workerPath: null,
      setupScriptPath: null,
    };
  }

  public async installNeuralOverdub(): Promise<{
    ok: boolean;
    message: string;
    status?: OverdubRuntimeStatus;
  }> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.installNeuralOverdub === 'function'
    ) {
      return window.opendjBridge.installNeuralOverdub();
    }
    return { ok: false, message: 'Neural GPU installer requires Electron desktop runtime.' };
  }

  public async pickOverdubDonor(): Promise<DonorPickResult> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.pickOverdubDonor === 'function'
    ) {
      return window.opendjBridge.pickOverdubDonor();
    }
    return { canceled: true };
  }

  public async generateOverdub(req: OverdubGenerateRequest): Promise<OverdubGenerateResult> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.generateOverdub === 'function'
    ) {
      return window.opendjBridge.generateOverdub(req);
    }
    return { ok: false, error: 'Overdub generator requires Electron desktop runtime.' };
  }

  public async cancelOverdub(): Promise<{ ok: boolean }> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.cancelOverdub === 'function'
    ) {
      return window.opendjBridge.cancelOverdub();
    }
    return { ok: false };
  }

  public async planVerifiedTransition(
    req: PlanVerifiedTransitionRequest,
  ): Promise<PlanVerifiedTransitionResult> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.planVerifiedTransition === 'function'
    ) {
      return window.opendjBridge.planVerifiedTransition(req);
    }
    return {
      ok: false,
      error: 'Verified transition planner requires Electron desktop runtime.',
    };
  }

  public onOverdubProgress(listener: (ev: OverdubProgressEvent) => void): () => void {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.onOverdubProgress === 'function'
    ) {
      return window.opendjBridge.onOverdubProgress(listener);
    }
    return () => {};
  }

  public async getPreferences(): Promise<PersistedPreferences | null> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.getPreferences === 'function'
    ) {
      return window.opendjBridge.getPreferences();
    }
    return null;
  }

  public async savePreferences(prefs: Partial<PersistedPreferences>): Promise<PersistedPreferences | null> {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.savePreferences === 'function'
    ) {
      return window.opendjBridge.savePreferences(prefs);
    }
    return null;
  }

  public syncMcpState(snapshot: Record<string, unknown>): void {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.syncMcpState === 'function'
    ) {
      void window.opendjBridge.syncMcpState(snapshot);
    }
  }

  public onMcpAudit(listener: (entry: McpAuditEntry) => void): () => void {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.onMcpAudit === 'function'
    ) {
      return window.opendjBridge.onMcpAudit(listener);
    }
    return () => {};
  }

  public onMcpUiCommand(listener: (cmd: Record<string, unknown>) => void): () => void {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.onMcpUiCommand === 'function'
    ) {
      return window.opendjBridge.onMcpUiCommand(listener);
    }
    return () => {};
  }

  public onMenuAction(listener: (action: string) => void): () => void {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.onMenuAction === 'function'
    ) {
      return window.opendjBridge.onMenuAction(listener);
    }
    return () => {};
  }

  public getPathForFile(file: File): string {
    if (
      typeof window !== 'undefined' &&
      window.opendjBridge &&
      typeof window.opendjBridge.getPathForFile === 'function'
    ) {
      return window.opendjBridge.getPathForFile(file);
    }
    return (file as File & { path?: string }).path ?? '';
  }
}

export const engineBridge = new EngineBridgeClient();
