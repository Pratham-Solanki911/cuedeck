import React, { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { engineBridge, STANDALONE_FIXTURE_TRACKS } from './bridge/engineClient';
import {
  DeckId,
  PlanVerifiedTransitionResult,
  TrackMetadata,
  TrackMipmapPyramid,
} from './bridge/types';
import {
  BoothEngineState,
  BoothStore,
  computeDeckAudibleWeight,
  detectDefaultDriverMode,
  getDeckEffectiveBpm,
  isDeckOnAirLocked,
} from './engine/boothStore';
import { BoothKeyboardController } from './input/keyboardController';
import { WebAudioFallbackPlayer } from './engine/webAudioFallback';
import { GLOBAL_HUMAN_OVERRIDE_MASK } from './bridge/sharedMemory';
import { GlobalTopRail } from './components/GlobalTopRail';
import { AutoMixView } from './components/AutoMixView';
import { BoothView } from './components/BoothView';
import { CrateView } from './components/CrateView';
import { TimelineView } from './components/TimelineView';
import { MasterDrawer } from './components/MasterDrawer';
import { AiSpotlightModal } from './components/AiSpotlightModal';
import { PreferencesModal } from './components/PreferencesModal';

export function areViewPropsEqualWhenActiveViewChanges<
  P extends {
    isActive?: boolean;
    state: BoothEngineState;
  },
>(prev: P, next: P, extraCheck?: (a: P, b: P) => boolean): boolean {
  if (!next.isActive) {
    return true;
  }
  const a = prev.state;
  const b = next.state;
  const sameCore =
    a.fourDeckMode === b.fourDeckMode &&
    a.leftFocusDeck === b.leftFocusDeck &&
    a.rightFocusDeck === b.rightFocusDeck &&
    a.playheadAnchorRatio === b.playheadAnchorRatio &&
    a.quickCrateOpen === b.quickCrateOpen &&
    a.masterBpm === b.masterBpm &&
    a.crateSearchQuery === b.crateSearchQuery &&
    a.selectedCrateTrackId === b.selectedCrateTrackId &&
    a.timelinePlaying === b.timelinePlaying &&
    a.audioDriverMode === b.audioDriverMode &&
    a.splitCueMono === b.splitCueMono &&
    a.lowMidCrossoverHz === b.lowMidCrossoverHz &&
    a.midHighCrossoverHz === b.midHighCrossoverHz &&
    a.manualOverrideActive === b.manualOverrideActive &&
    a.masterLevelDb === b.masterLevelDb &&
    a.autoMix === b.autoMix &&
    a.ghostTransition === b.ghostTransition &&
    a.mcpCapabilities === b.mcpCapabilities &&
    a.preferredOverdubMode === b.preferredOverdubMode &&
    a.decks === b.decks;
  if (!sameCore) return false;
  return extraCheck ? extraCheck(prev, next) : true;
}

function syncSharedTelemetry(cur: BoothEngineState): void {
  if (cur.nativeEngineActive) {
    engineBridge.telemetryView.f64[GLOBAL_HUMAN_OVERRIDE_MASK] =
      cur.ghostTransition.humanOverrideMask;
    return;
  }

  const leftDeck = cur.decks[cur.leftFocusDeck];
  const rightDeck = cur.decks[cur.rightFocusDeck];
  let beatPhaseAbMs = 0;
  if (leftDeck.track && rightDeck.track) {
    const spbA = (leftDeck.track.sampleRate * 60) / getDeckEffectiveBpm(leftDeck);
    const spbB = (rightDeck.track.sampleRate * 60) / getDeckEffectiveBpm(rightDeck);
    const phaseA = (leftDeck.playheadSample % spbA) / spbA;
    const phaseB = (rightDeck.playheadSample % spbB) / spbB;
    let diff = phaseB - phaseA;
    if (diff > 0.5) diff -= 1;
    if (diff < -0.5) diff += 1;
    beatPhaseAbMs = Math.max(-50, Math.min(50, diff * (60000 / Math.max(60, cur.masterBpm))));
  }

  for (const id of ['A', 'B', 'C', 'D'] as DeckId[]) {
    const d = cur.decks[id];
    engineBridge.telemetryView.writeDeckTelemetry(
      id,
      d.playheadSample,
      d.slipPlayheadSample,
      getDeckEffectiveBpm(d),
      1 + d.pitchPctSw / 100,
      d.peakMeterL,
      d.peakMeterR,
      d.rmsMeterL,
      d.rmsMeterR,
      computeDeckAudibleWeight(cur, id),
      id === cur.rightFocusDeck ? beatPhaseAbMs : 0,
    );
  }

  engineBridge.telemetryView.writeGlobalTelemetry({
    masterBpm: cur.masterBpm,
    lufsIntegrated: cur.masterLufsIntegrated,
    dbtp: cur.masterDbtp,
    phaseCorrelation: cur.phaseCorrelation,
    xrunCount: cur.xrunCount,
    humanOverrideMask: cur.ghostTransition.humanOverrideMask,
    beatPhaseAbMs,
  });
}

export const App: React.FC = () => {
  const store = useMemo(() => new BoothStore(STANDALONE_FIXTURE_TRACKS), []);
  const state = useSyncExternalStore(
    useCallback((cb) => store.subscribe(cb), [store]),
    useCallback(() => store.getState(), [store]),
  );

  const [layoutWarmed, setLayoutWarmed] = useState(false);
  useEffect(() => {
    const id = window.requestAnimationFrame(() => {
      setLayoutWarmed(true);
    });
    return () => window.cancelAnimationFrame(id);
  }, []);

  const [tracks, setTracks] = useState<TrackMetadata[]>(STANDALONE_FIXTURE_TRACKS);
  const [pyramids, setPyramids] = useState<Record<string, TrackMipmapPyramid>>({});

  const shellRef = useRef<HTMLDivElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const aiInputRef = useRef<HTMLInputElement | null>(null);
  const webFallbackRef = useRef<WebAudioFallbackPlayer | null>(null);
  if (!webFallbackRef.current) {
    webFallbackRef.current = new WebAudioFallbackPlayer();
  }
  const tracksRef = useRef<TrackMetadata[]>(tracks);
  tracksRef.current = tracks;

  const hydrateDiscoveredTracks = useCallback(
    async (discovered: TrackMetadata[]) => {
      setTracks(discovered);
      store.hydrateTracks(discovered);
    },
    [store],
  );

  const refreshTracksFromMain = useCallback(() => {
    void engineBridge.listTracks().then((discovered) => {
      void hydrateDiscoveredTracks(discovered);
    });
  }, [hydrateDiscoveredTracks]);

  // Subscribe to 120 Hz live telemetry from Native Rust 4-Thread Audio Engine
  useEffect(() => {
    return engineBridge.onLiveTelemetry((pkt) => {
      store.ingestNativeTelemetry(pkt);
    });
  }, [store]);

  // Subscribe to real incoming HTTP MCP Audit Log entries & UI commands
  useEffect(() => {
    const unsubAudit = engineBridge.onMcpAudit((entry) => {
      store.appendMcpAuditEntry(entry);
    });
    const unsubCmd = engineBridge.onMcpUiCommand((cmd) => {
      const action = String(cmd.action ?? '');
      if (action === 'load_track') {
        const dk = cmd.deck as DeckId;
        const payloadTrack = cmd.track as TrackMetadata | undefined;
        const found =
          tracksRef.current.find((t) => t.id === cmd.trackId) ??
          (payloadTrack && payloadTrack.id ? payloadTrack : undefined);
        if (found) {
          if (!tracksRef.current.some((t) => t.id === found.id)) {
            setTracks((prev) => [...prev, found]);
          }
          store.loadTrackToDeck(dk, found, false);
        }
      } else if (action === 'set_mixer_params') {
        const dk = (cmd.deck as DeckId) ?? 'A';
        if (typeof cmd.channelFader === 'number') store.setDeckMixerParam(dk, 'channelFader', cmd.channelFader);
        if (typeof cmd.eqLowDb === 'number') store.setDeckMixerParam(dk, 'eqLowDb', cmd.eqLowDb);
        if (typeof cmd.eqMidDb === 'number') store.setDeckMixerParam(dk, 'eqMidDb', cmd.eqMidDb);
        if (typeof cmd.eqHighDb === 'number') store.setDeckMixerParam(dk, 'eqHighDb', cmd.eqHighDb);
        if (typeof cmd.filterBipolar === 'number') store.setDeckMixerParam(dk, 'filterBipolar', cmd.filterBipolar);
        if (typeof cmd.dubEchoSend === 'number') store.setDeckMixerParam(dk, 'dubEchoSend', cmd.dubEchoSend);
        if (typeof cmd.crossfader === 'number') store.setCrossfader(cmd.crossfader);
      } else if (action === 'stage_ghost') {
        const req = (cmd.req ?? {}) as Record<string, unknown>;
        store.stageGhostTransition({
          sourceDeck: (req.sourceDeck as DeckId) ?? 'A',
          targetDeck: (req.targetDeck as DeckId) ?? 'B',
          durationBeats: Number(req.durationBeats ?? 64),
          headline: typeof req.headline === 'string' ? req.headline : undefined,
        });
      } else if (action === 'stage_custom_choreography') {
        const req = (cmd.req ?? {}) as Record<string, unknown>;
        const src = (req.anchorDeck as DeckId) ?? 'A';
        const tgt: DeckId = src === 'A' ? 'B' : 'A';
        store.stageCustomChoreography({
          sourceDeck: src,
          targetDeck: tgt,
          durationBeats: Number(req.durationBars ?? 16) * 4,
          headline: typeof req.headline === 'string' ? req.headline : undefined,
          points: Array.isArray(req.points) ? (req.points as never) : undefined,
          choreographyLanes: Array.isArray(req.lanes) ? (req.lanes as never) : undefined,
          vocalClashScore: typeof req.vocalClashScore === 'number' ? req.vocalClashScore : undefined,
          autoCarveRecommended: Boolean(req.recommendAutoCarve),
        });
      } else if (action === 'set_auto_carve') {
        store.setAutoCarve(
          Boolean(cmd.enabled),
          typeof cmd.vocalDuckDb === 'number' ? cmd.vocalDuckDb : undefined,
          typeof cmd.bassDuckDb === 'number' ? cmd.bassDuckDb : undefined,
        );
      } else if (action === 'seek_deck_to_bar') {
        store.seekDeckToBar((cmd.deck as DeckId) ?? 'B', Number(cmd.bar ?? 1), false);
      } else if (action === 'set_deck_key_shift') {
        const dk = (cmd.deck as DeckId) ?? 'B';
        const target = Math.max(-12, Math.min(12, Math.round(Number(cmd.semitones ?? 0))));
        const cur = store.getState().decks[dk].keyShiftSemitones;
        store.stepKeyShift(dk, target - cur);
      } else if (action === 'approve_ghost') {
        store.approveGhostTransition();
      } else if (action === 'abort_ghost') {
        store.abortGhostTransition();
      } else if (action === 'verified_transition_planned') {
        const result = cmd.result as PlanVerifiedTransitionResult | undefined;
        if (result) {
          store.setVerifiedTransitionPlan(result);
        }
      }
    });
    return () => {
      unsubAudit();
      unsubCmd();
    };
  }, [store]);

  // Subscribe to Native Electron Menu Bar actions
  useEffect(() => {
    return engineBridge.onMenuAction((action) => {
      switch (action) {
        case 'import-files':
          void engineBridge.openFilesDialog().then((next) => {
            if (next.length > 0) void hydrateDiscoveredTracks(next);
          });
          break;
        case 'import-folder':
          void engineBridge.openFolderDialog().then((next) => {
            if (next.length > 0) void hydrateDiscoveredTracks(next);
          });
          break;
        case 'scan-music':
          void engineBridge.scanMusicFolder().then((next) => {
            if (next.length > 0) void hydrateDiscoveredTracks(next);
          });
          break;
        case 'toggle-automix-play':
          store.toggleAutoMixPlay();
          break;
        case 'mix-next-now':
          store.mixNextNow();
          break;
        case 'view-automix':
          store.setView('automix');
          break;
        case 'toggle-recording':
          store.toggleRecording();
          break;
        case 'open-preferences':
          store.openPreferences('audio');
          break;
        case 'open-preferences-audio':
          store.openPreferences('audio');
          break;
        case 'open-preferences-ai':
          store.openPreferences('ai');
          break;
        case 'open-preferences-controllers':
          store.openPreferences('controllers');
          break;
        case 'view-perform':
          store.setView('F2');
          break;
        case 'view-library':
          store.setView('F1');
          break;
        case 'view-arrange':
          store.setView('F3');
          break;
        case 'toggle-4deck':
          if (store.getState().activeView !== 'F2') store.setView('F2');
          store.toggleFourDeckMode();
          break;
        case 'toggle-quick-crate':
          if (store.getState().activeView !== 'F2') store.setView('F2');
          store.toggleQuickCrate();
          break;
        case 'toggle-master-drawer':
          store.toggleMasterDrawer();
          break;
        case 'panic-override':
          store.triggerHardwarePanic();
          break;
        case 'toggle-split-cue':
          store.toggleSplitCueMono();
          break;
        case 'toggle-on-air-lock':
          store.toggleOnAirLock();
          break;
        case 'open-ai-spotlight':
          store.toggleAiSpotlight(true);
          break;
        case 'stage-ghost':
          store.stageGhostTransition();
          break;
        case 'approve-ghost':
          store.approveGhostTransition();
          break;
        case 'abort-ghost':
          store.abortGhostTransition();
          break;
      }
    });
  }, [hydrateDiscoveredTracks, store]);

  // Forward interactive UI deck track loads to Native Rust Thread 2
  useEffect(() => {
    let active = true;
    return store.onTrackLoadRequested((deckId, track, shiftOverride) => {
      void engineBridge
        .loadDeckTrack(deckId, track, shiftOverride)
        .then((res) => {
          if (!active) return;
          setTracks((prev) => prev.map((t) => (t.id === res.track.id ? res.track : t)));
          setPyramids((prev) => ({ ...prev, [res.track.id]: res.pyramid }));
          store.applyNativeDeckLoad(deckId, res.track);
        })
        .catch(() => {
          // Handled cleanly if rejected by On-Air Lock
        });
    });
  }, [store]);

  // Initial track discovery & 4-deck hydration + audio backend sync
  useEffect(() => {
    let active = true;
    void (async () => {
      const [statusSnap, loadedPrefs] = await Promise.all([
        engineBridge.getEngineStatus(),
        engineBridge.getPreferences(),
      ]);
      if (!active) return;
      if (statusSnap.audioDevices && statusSnap.audioDevices.length > 0) {
        store.setAudioDevices(statusSnap.audioDevices);
      }
      if (loadedPrefs?.audioDriverMode) {
        store.setAudioDriverMode(loadedPrefs.audioDriverMode);
      } else if (statusSnap.nativeBackendMode) {
        const hostDefault = detectDefaultDriverMode();
        store.setAudioDriverMode(
          statusSnap.nativeBackendMode === 'null_clock'
            ? 'Null Clock'
            : hostDefault !== 'WASAPI Shared'
              ? hostDefault
              : statusSnap.nativeBackendMode === 'wasapi_exclusive'
                ? 'WASAPI Exclusive'
                : 'WASAPI Shared',
        );
      }

      const discovered = await engineBridge.listTracks();
      if (!active) return;
      setTracks(discovered);
      store.hydrateTracks(discovered);

      const t1 = discovered.find((t) => t.fileName === 'track1.wav') ?? discovered[0];
      const t2 = discovered.find((t) => t.fileName === 'track2.wav') ?? discovered[1];
      const t3 = discovered[2];
      const t4 = discovered[4] ?? discovered[3];

      const applyDeckResult = (deckId: DeckId, target: TrackMetadata | undefined) => {
        if (!target) return Promise.resolve();
        return engineBridge.loadDeckTrack(deckId, target, true).then((res) => {
          if (!active) return;
          setTracks((prev) => prev.map((t) => (t.id === res.track.id ? res.track : t)));
          setPyramids((prev) => ({ ...prev, [res.track.id]: res.pyramid }));
          store.applyNativeDeckLoad(deckId, res.track);
        });
      };

      await Promise.all([applyDeckResult('A', t1), applyDeckResult('B', t2)]);
      if (!active) return;

      await Promise.all([applyDeckResult('C', t3), applyDeckResult('D', t4)]);
    })();
    return () => {
      active = false;
    };
  }, [store]);

  // Attach Strict Conflict-Free QWERTY Keyboard Controller + Focus-Trap
  useEffect(() => {
    const controller = new BoothKeyboardController(store, {
      focusSearchInput: () => searchInputRef.current?.focus(),
      focusAiCommandInput: () => aiInputRef.current?.focus(),
      returnFocusToBooth: () => shellRef.current?.focus(),
      getAvailableTracks: () => tracksRef.current,
    });
    return controller.attach(window);
  }, [store]);

  // Sync SharedArrayBuffer telemetry + WebAudio Zero-Silence Safety Net
  useEffect(() => {
    syncSharedTelemetry(state);
    webFallbackRef.current?.sync(state);
  }, [state]);

  // Gate 2048-pt visual FFT + vectorscope strictly while Master & Metering Drawer is open
  useEffect(() => {
    engineBridge.setVisualMetering(state.masterDrawerOpen);
  }, [state.masterDrawerOpen]);

  useEffect(() => {
    return () => {
      webFallbackRef.current?.dispose();
    };
  }, []);

  useEffect(() => {
    const timer = window.setInterval(() => {
      const cur = store.getState();
      engineBridge.syncMcpState({
        masterBpm: cur.masterBpm,
        crossfader: cur.crossfader,
        masterLufsIntegrated: cur.masterLufsIntegrated,
        masterDbtp: cur.masterDbtp,
        autoCarve: cur.autoCarve,
        ghostStatus: cur.ghostTransition.status,
        mcpCapabilities: cur.mcpCapabilities,
        decks: {
          A: {
            trackTitle: cur.decks.A.track?.title ?? null,
            transportState: cur.decks.A.transportState,
            channelFader: cur.decks.A.channelFader,
            onAirLocked: isDeckOnAirLocked(cur, 'A', false),
          },
          B: {
            trackTitle: cur.decks.B.track?.title ?? null,
            transportState: cur.decks.B.transportState,
            channelFader: cur.decks.B.channelFader,
            onAirLocked: isDeckOnAirLocked(cur, 'B', false),
          },
          C: {
            trackTitle: cur.decks.C.track?.title ?? null,
            transportState: cur.decks.C.transportState,
            channelFader: cur.decks.C.channelFader,
            onAirLocked: isDeckOnAirLocked(cur, 'C', false),
          },
          D: {
            trackTitle: cur.decks.D.track?.title ?? null,
            transportState: cur.decks.D.transportState,
            channelFader: cur.decks.D.channelFader,
            onAirLocked: isDeckOnAirLocked(cur, 'D', false),
          },
        },
      });
    }, 250);
    return () => window.clearInterval(timer);
  }, [store]);

  // 120 FPS VSync Animation Loop
  useEffect(() => {
    let rafId = 0;
    let prevMs = performance.now();

    const tick = (nowMs: number) => {
      const dtSec = Math.min(0.05, Math.max(0, (nowMs - prevMs) / 1000));
      prevMs = nowMs;
      store.stepFrame(dtSec);
      syncSharedTelemetry(store.getState());
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [store]);

  return (
    <div ref={shellRef} className="app-shell" tabIndex={-1}>
      <GlobalTopRail
        state={state}
        store={store}
        onAddMusic={() => {
          void engineBridge.openFilesDialog().then((next) => {
            if (next.length > 0) void hydrateDiscoveredTracks(next);
          });
        }}
      />

      {/* Workspace + Docked Master & Metering Column */}
      <div className="workspace-with-drawer">
        <div className="workspace-main-col">
          {(
            [
              {
                id: 'automix' as const,
                node: (
                  <AutoMixView
                    isActive={state.activeView === 'automix'}
                    state={state}
                    store={store}
                    tracks={tracks}
                    pyramids={pyramids}
                    onTracksImported={(next) => void hydrateDiscoveredTracks(next)}
                  />
                ),
              },
              {
                id: 'F2' as const,
                node: (
                  <BoothView
                    isActive={state.activeView === 'F2'}
                    state={state}
                    store={store}
                    tracks={tracks}
                    pyramids={pyramids}
                    searchInputRef={searchInputRef}
                    onTracksImported={(next) => void hydrateDiscoveredTracks(next)}
                  />
                ),
              },
              {
                id: 'F1' as const,
                node: (
                  <CrateView
                    isActive={state.activeView === 'F1'}
                    state={state}
                    store={store}
                    tracks={tracks}
                    onTracksImported={(next) => void hydrateDiscoveredTracks(next)}
                  />
                ),
              },
              {
                id: 'F3' as const,
                node: (
                  <TimelineView
                    isActive={state.activeView === 'F3'}
                    state={state}
                    store={store}
                    tracks={tracks}
                    pyramids={pyramids}
                  />
                ),
              },
            ]
          ).map(({ id, node }) => {
            const visible = state.activeView === id;
            const warming = !layoutWarmed && !visible;
            return (
              <div
                key={id}
                className="view-slot"
                hidden={!visible && !warming}
                style={
                  visible
                    ? { display: 'flex', flexDirection: 'column', flex: 1, minHeight: 0 }
                    : warming
                      ? {
                          display: 'flex',
                          flexDirection: 'column',
                          position: 'fixed',
                          inset: '40px 0 0 0',
                          visibility: 'hidden',
                          pointerEvents: 'none',
                          zIndex: -1,
                        }
                      : { display: 'none', flexDirection: 'column', flex: 1, minHeight: 0 }
                }
              >
                {node}
              </div>
            );
          })}
        </div>

        {/* Docked Master & Metering Column (F4 / LUFS Pill) */}
        <MasterDrawer state={state} store={store} pyramids={pyramids} />
      </div>

      {/* Centered AI Command Spotlight (\ / Ctrl+K) */}
      <AiSpotlightModal
        state={state}
        store={store}
        tracks={tracks}
        aiInputRef={aiInputRef}
      />

      {/* 4-Tab Preferences & MCP Governance Modal (Ctrl+,) */}
      <PreferencesModal
        state={state}
        store={store}
        onTracksChanged={refreshTracksFromMain}
      />
    </div>
  );
};
