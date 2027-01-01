import { contextBridge, ipcRenderer, IpcRendererEvent, webUtils } from 'electron';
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
  MixVibeId,
  OpenDjPreloadApi,
  OverdubGenerateRequest,
  OverdubGenerateResult,
  OverdubProgressEvent,
  OverdubRuntimeStatus,
  PersistedPreferences,
  PlanVerifiedTransitionRequest,
  PlanVerifiedTransitionResult,
  RecordingResult,
  SetArchitectPlan,
  StemCacheInfo,
  TrackMetadata,
  TrackMipmapPyramid,
  TransitionAnalysisResult,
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
  TELEMETRY_BYTE_LENGTH,
  TELEMETRY_FLOAT64_SLOTS,
} from '../src/bridge/sharedMemory';

// Strictly standard ArrayBuffer inside preload — NEVER pass SharedArrayBuffer across contextBridge!
const preloadTelemetryBuffer = new ArrayBuffer(TELEMETRY_BYTE_LENGTH);
const preloadTelemetryView = new Float64Array(preloadTelemetryBuffer);
const syncListeners = new Set<(snapshot: Float64Array) => void>();
const liveTelemetryListeners = new Set<(packet: LiveEngineTelemetryPacket) => void>();
const mcpAuditListeners = new Set<(entry: McpAuditEntry) => void>();
const mcpUiCmdListeners = new Set<(cmd: Record<string, unknown>) => void>();
const menuActionListeners = new Set<(action: string) => void>();
const aiStepListeners = new Set<(step: AiAgentStep) => void>();
const overdubProgressListeners = new Set<(ev: OverdubProgressEvent) => void>();

function dbfsToLinearMeter(dbfs: number): number {
  if (!Number.isFinite(dbfs) || dbfs <= -72) return 0;
  return Math.max(0, Math.min(1.08, (dbfs + 48) / 48));
}

function populatePreloadTelemetryFromPacket(packet: LiveEngineTelemetryPacket): void {
  preloadTelemetryView[GLOBAL_MASTER_BPM] = packet.masterBpm;
  preloadTelemetryView[GLOBAL_LUFS_INTEGRATED] = packet.masterShortTermLufs;
  preloadTelemetryView[GLOBAL_DBTP] = packet.masterTruePeakDbtp;
  preloadTelemetryView[GLOBAL_PHASE_CORRELATION] = packet.phaseCorrelation ?? 0;
  preloadTelemetryView[GLOBAL_XRUN_COUNT] = packet.xruns;
  preloadTelemetryView[GLOBAL_HUMAN_OVERRIDE_MASK] = packet.uiOverrideMask;
  preloadTelemetryView[GLOBAL_BEAT_PHASE_AB_MS] = packet.decks?.B?.phaseOffsetMs ?? 0;
  preloadTelemetryView[GLOBAL_SAMPLE_CLOCK] = packet.sampleClock;
  preloadTelemetryView[GLOBAL_SAMPLE_RATE] = packet.sampleRateHz;
  preloadTelemetryView[GLOBAL_BUFFER_FRAMES] = packet.bufferFrames;
  preloadTelemetryView[GLOBAL_CALLBACKS_EXECUTED] = packet.callbacksExecuted;
  preloadTelemetryView[GLOBAL_CALLBACK_P50_US] = packet.p50Us;
  preloadTelemetryView[GLOBAL_CALLBACK_P99_US] = packet.p99Us;
  preloadTelemetryView[GLOBAL_CALLBACK_MAX_US] = packet.maxUs;
  preloadTelemetryView[GLOBAL_LUFS_MOMENTARY] = packet.masterMomentaryLufs;
  preloadTelemetryView[GLOBAL_LUFS_SHORT_TERM] = packet.masterShortTermLufs;
  preloadTelemetryView[GLOBAL_BACKEND_CODE] =
    packet.backendMode === 'wasapi_exclusive'
      ? 1
      : packet.backendMode === 'wasapi_shared'
        ? 2
        : packet.backendMode === 'core_audio'
          ? 3
          : packet.backendMode === 'pipe_wire_alsa'
            ? 4
            : 0;
  preloadTelemetryView[GLOBAL_NATIVE_ACTIVE] = packet.nativeAddonLoaded ? 1 : 0;
  preloadTelemetryView[GLOBAL_GHOST_STATUS_CODE] =
    packet.ghostStatus === 'ARMED' ? 2 : packet.ghostStatus === 'STAGED' ? 1 : 0;

  let onAirLockMask = 0;
  for (const id of ['A', 'B', 'C', 'D'] as const) {
    const dk = packet.decks?.[id];
    if (!dk) continue;
    if (dk.onAirLocked) onAirLockMask |= 1 << DECK_INDEX[id];
    const dstBase = DECK_INDEX[id] * DECK_STRIDE;
    const peakNorm = dbfsToLinearMeter(dk.peakDbfs);
    const rmsNorm = dbfsToLinearMeter(dk.rmsDbfs);
    preloadTelemetryView[dstBase + SLOT_PLAYHEAD_SAMPLE] = dk.playheadSample;
    preloadTelemetryView[dstBase + SLOT_SLIP_SAMPLE] = dk.slipPlayheadSample;
    preloadTelemetryView[dstBase + SLOT_EFFECTIVE_BPM] = dk.effectiveBpm;
    preloadTelemetryView[dstBase + SLOT_PITCH_RATIO] = dk.pitchRatio;
    preloadTelemetryView[dstBase + SLOT_PEAK_L] = peakNorm;
    preloadTelemetryView[dstBase + SLOT_PEAK_R] = peakNorm;
    preloadTelemetryView[dstBase + SLOT_RMS_L] = rmsNorm;
    preloadTelemetryView[dstBase + SLOT_RMS_R] = rmsNorm;
    preloadTelemetryView[dstBase + SLOT_AUDIBLE_WEIGHT] = dk.audibleWeight;
    preloadTelemetryView[dstBase + SLOT_PHASE_OFFSET_MS] = dk.phaseOffsetMs;
  }
  preloadTelemetryView[GLOBAL_ON_AIR_LOCK_MASK] = onAirLockMask;
}

function cloneStandardFloat64Snapshot(): Float64Array {
  const out = new Float64Array(new ArrayBuffer(TELEMETRY_BYTE_LENGTH));
  out.set(preloadTelemetryView);
  return out;
}

ipcRenderer.on('opendj:telemetry-sync', (_event: IpcRendererEvent, snapshot: ArrayLike<number>) => {
  const len = Math.min(TELEMETRY_FLOAT64_SLOTS, snapshot?.length ?? 0);
  for (let i = 0; i < len; i++) {
    preloadTelemetryView[i] = Number(snapshot[i] ?? 0);
  }
  if (syncListeners.size > 0) {
    const cloned = cloneStandardFloat64Snapshot();
    for (const listener of syncListeners) {
      listener(cloned);
    }
  }
});

ipcRenderer.on(
  'opendj:live-telemetry',
  (_event: IpcRendererEvent, packet: LiveEngineTelemetryPacket) => {
    if (!packet) return;
    populatePreloadTelemetryFromPacket(packet);
    if (syncListeners.size > 0) {
      const cloned = cloneStandardFloat64Snapshot();
      for (const listener of syncListeners) {
        listener(cloned);
      }
    }
    if (liveTelemetryListeners.size > 0) {
      for (const listener of liveTelemetryListeners) {
        listener(packet);
      }
    }
  },
);

ipcRenderer.on('opendj:mcp-audit', (_event: IpcRendererEvent, entry: McpAuditEntry) => {
  if (mcpAuditListeners.size > 0 && entry) {
    for (const listener of mcpAuditListeners) {
      listener(entry);
    }
  }
});

ipcRenderer.on('opendj:mcp-ui-command', (_event: IpcRendererEvent, cmd: Record<string, unknown>) => {
  if (mcpUiCmdListeners.size > 0 && cmd) {
    for (const listener of mcpUiCmdListeners) {
      listener(cmd);
    }
  }
});

ipcRenderer.on('opendj:menu-action', (_event: IpcRendererEvent, action: string) => {
  if (menuActionListeners.size > 0 && action) {
    for (const listener of menuActionListeners) {
      listener(action);
    }
  }
});

ipcRenderer.on('opendj:ai-step', (_event: IpcRendererEvent, step: AiAgentStep) => {
  if (aiStepListeners.size > 0 && step) {
    for (const listener of aiStepListeners) {
      listener(step);
    }
  }
});

ipcRenderer.on('opendj:overdub-progress', (_event: IpcRendererEvent, ev: OverdubProgressEvent) => {
  if (overdubProgressListeners.size > 0 && ev) {
    for (const listener of overdubProgressListeners) {
      listener(ev);
    }
  }
});

const api: OpenDjPreloadApi = {
  getEngineStatus: (): Promise<EngineHealthSnapshot> => ipcRenderer.invoke('opendj:get-status'),
  listTracks: (): Promise<TrackMetadata[]> => ipcRenderer.invoke('opendj:list-tracks'),
  loadTrackMipmaps: (trackId: string): Promise<TrackMipmapPyramid> =>
    ipcRenderer.invoke('opendj:load-mipmaps', trackId),
  loadDeckTrack: (
    deckId: DeckId,
    trackId: string,
    shiftOverride = false,
  ): Promise<DeckLoadResult> =>
    ipcRenderer.invoke('opendj:load-deck-track', deckId, trackId, shiftOverride),
  openFilesDialog: (): Promise<TrackMetadata[]> => ipcRenderer.invoke('opendj:open-files-dialog'),
  openFolderDialog: (): Promise<TrackMetadata[]> => ipcRenderer.invoke('opendj:open-folder-dialog'),
  importPaths: (paths: string[]): Promise<TrackMetadata[]> =>
    ipcRenderer.invoke('opendj:import-paths', paths),
  startRecording: (stateSnapshot?: Record<string, unknown>): Promise<RecordingResult> =>
    ipcRenderer.invoke('opendj:start-recording', stateSnapshot),
  stopRecording: (stateSnapshot?: Record<string, unknown>): Promise<RecordingResult> =>
    ipcRenderer.invoke('opendj:stop-recording', stateSnapshot),
  exportArrangeMix: (req: ArrangeExportRequest): Promise<RecordingResult> =>
    ipcRenderer.invoke('opendj:export-arrange-mix', req),
  exportPlaylistMix: (req: { trackIds: string[]; vibe: MixVibeId }): Promise<RecordingResult> =>
    ipcRenderer.invoke('opendj:export-playlist-mix', req),
  scanMusicFolder: (): Promise<TrackMetadata[]> =>
    ipcRenderer.invoke('opendj:scan-music-folder'),
  exportCueSheet: (plan: SetArchitectPlan): Promise<RecordingResult> =>
    ipcRenderer.invoke('opendj:export-cue-sheet', plan),
  getPreferences: (): Promise<PersistedPreferences> => ipcRenderer.invoke('opendj:get-preferences'),
  savePreferences: (prefs: Partial<PersistedPreferences>): Promise<PersistedPreferences> =>
    ipcRenderer.invoke('opendj:save-preferences', prefs),
  syncMcpState: (snapshot: Record<string, unknown>): Promise<void> =>
    ipcRenderer.invoke('opendj:sync-mcp-state', snapshot),
  runAiAgent: (req: AiAgentRunRequest): Promise<AiAgentRunResponse> =>
    ipcRenderer.invoke('opendj:run-ai-agent', req),
  onAiStep: (listener: (step: AiAgentStep) => void): (() => void) => {
    aiStepListeners.add(listener);
    return () => {
      aiStepListeners.delete(listener);
    };
  },
  analyzeTransition: (
    fromDeck: DeckId,
    toDeck: DeckId,
    overlapBars?: number,
  ): Promise<TransitionAnalysisResult> =>
    ipcRenderer.invoke('opendj:analyze-transition', fromDeck, toDeck, overlapBars),
  architectSet: (trackIds?: string[], overlapBars?: number): Promise<SetArchitectPlan> =>
    ipcRenderer.invoke('opendj:architect-set', trackIds, overlapBars),
  saveAiApiKey: (provider: AiProviderId, apiKey: string) =>
    ipcRenderer.invoke('opendj:save-ai-key', provider, apiKey),
  clearAiApiKey: (provider: AiProviderId) =>
    ipcRenderer.invoke('opendj:clear-ai-key', provider),
  testAiConnection: (provider: AiProviderId, endpointUrl: string, modelName: string) =>
    ipcRenderer.invoke('opendj:test-ai-connection', provider, endpointUrl, modelName),
  listMcpClients: (): Promise<ExternalMcpClientStatus[]> =>
    ipcRenderer.invoke('opendj:list-mcp-clients'),
  installMcpClient: (clientId: ExternalMcpClientStatus['id']) =>
    ipcRenderer.invoke('opendj:install-mcp-client', clientId),
  inspectStemRuntime: (): Promise<StemCacheInfo> =>
    ipcRenderer.invoke('opendj:inspect-stem-runtime'),
  importDiscreteStems: (trackId: string) =>
    ipcRenderer.invoke('opendj:import-discrete-stems', trackId),
  runDemucsStems: (trackId: string) =>
    ipcRenderer.invoke('opendj:run-demucs-stems', trackId),
  getOverdubStatus: (forceRefresh = false): Promise<OverdubRuntimeStatus> =>
    ipcRenderer.invoke('opendj:overdub-status', forceRefresh),
  installNeuralOverdub: () =>
    ipcRenderer.invoke('opendj:overdub-install'),
  pickOverdubDonor: (): Promise<DonorPickResult> =>
    ipcRenderer.invoke('opendj:overdub-pick-donor'),
  generateOverdub: (req: OverdubGenerateRequest): Promise<OverdubGenerateResult> =>
    ipcRenderer.invoke('opendj:overdub-generate', req),
  cancelOverdub: (): Promise<{ ok: boolean }> =>
    ipcRenderer.invoke('opendj:overdub-cancel'),
  planVerifiedTransition: (
    req: PlanVerifiedTransitionRequest,
  ): Promise<PlanVerifiedTransitionResult> =>
    ipcRenderer.invoke('automix:plan-verified-transition', req),
  onOverdubProgress: (listener: (ev: OverdubProgressEvent) => void): (() => void) => {
    overdubProgressListeners.add(listener);
    return () => {
      overdubProgressListeners.delete(listener);
    };
  },
  getTelemetrySnapshot: (): Float64Array => cloneStandardFloat64Snapshot(),
  onTelemetrySync: (listener: (snapshot: Float64Array) => void): (() => void) => {
    syncListeners.add(listener);
    return () => {
      syncListeners.delete(listener);
    };
  },
  onLiveTelemetry: (listener: (packet: LiveEngineTelemetryPacket) => void): (() => void) => {
    liveTelemetryListeners.add(listener);
    return () => {
      liveTelemetryListeners.delete(listener);
    };
  },
  onMcpAudit: (listener: (entry: McpAuditEntry) => void): (() => void) => {
    mcpAuditListeners.add(listener);
    return () => {
      mcpAuditListeners.delete(listener);
    };
  },
  onMcpUiCommand: (listener: (cmd: Record<string, unknown>) => void): (() => void) => {
    mcpUiCmdListeners.add(listener);
    return () => {
      mcpUiCmdListeners.delete(listener);
    };
  },
  onMenuAction: (listener: (action: string) => void): (() => void) => {
    menuActionListeners.add(listener);
    return () => {
      menuActionListeners.delete(listener);
    };
  },
  getPathForFile: (file: File): string => {
    try {
      return webUtils.getPathForFile(file);
    } catch {
      return (file as File & { path?: string }).path ?? '';
    }
  },
  dispatchCommand: (cmd: Record<string, unknown>): Promise<void> =>
    ipcRenderer.invoke('opendj:command', cmd),
  dispatchCommandsBatch: (cmds: Array<Record<string, unknown>>): void =>
    ipcRenderer.send('opendj:commands-batch', cmds),
  setVisualMetering: (active: boolean): void =>
    ipcRenderer.send('opendj:set-visual-metering', Boolean(active)),
  stageTransaction: (req: GhostStageRequest): Promise<GhostStageResponse> =>
    ipcRenderer.invoke('opendj:stage-tx', req),
  approveTransaction: (txId?: string): Promise<void> =>
    ipcRenderer.invoke('opendj:approve-tx', txId),
  abortTransaction: (txId?: string): Promise<void> =>
    ipcRenderer.invoke('opendj:abort-tx', txId),
  setRequireExplicitApprove: (requireApprove: boolean): Promise<void> =>
    ipcRenderer.invoke('opendj:set-explicit-approve', requireApprove),
};

contextBridge.exposeInMainWorld('opendjBridge', api);
