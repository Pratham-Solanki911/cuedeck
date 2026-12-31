import { contextBridge, ipcRenderer, IpcRendererEvent, webUtils } from 'electron';
import {
  ArrangeExportRequest,
  DeckId,
  DeckLoadResult,
  EngineHealthSnapshot,
  GhostStageRequest,
  GhostStageResponse,
  LiveEngineTelemetryPacket,
  McpAuditEntry,
  OpenDjPreloadApi,
  PersistedPreferences,
  RecordingResult,
  TrackMetadata,
  TrackMipmapPyramid,
} from '../src/bridge/types';
import { TELEMETRY_BYTE_LENGTH, TELEMETRY_FLOAT64_SLOTS } from '../src/bridge/sharedMemory';

// Strictly standard ArrayBuffer inside preload — NEVER pass SharedArrayBuffer across contextBridge!
const preloadTelemetryBuffer = new ArrayBuffer(TELEMETRY_BYTE_LENGTH);
const preloadTelemetryView = new Float64Array(preloadTelemetryBuffer);
const syncListeners = new Set<(snapshot: Float64Array) => void>();
const liveTelemetryListeners = new Set<(packet: LiveEngineTelemetryPacket) => void>();
const mcpAuditListeners = new Set<(entry: McpAuditEntry) => void>();
const mcpUiCmdListeners = new Set<(cmd: Record<string, unknown>) => void>();
const menuActionListeners = new Set<(action: string) => void>();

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
    if (liveTelemetryListeners.size > 0 && packet) {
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
  getPreferences: (): Promise<PersistedPreferences> => ipcRenderer.invoke('opendj:get-preferences'),
  savePreferences: (prefs: Partial<PersistedPreferences>): Promise<PersistedPreferences> =>
    ipcRenderer.invoke('opendj:save-preferences', prefs),
  syncMcpState: (snapshot: Record<string, unknown>): Promise<void> =>
    ipcRenderer.invoke('opendj:sync-mcp-state', snapshot),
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
