import React, { useEffect, useRef, useState } from 'react';
import {
  BoothEngineState,
  BoothStore,
  DeckState,
  getDeckDisplayCamelot,
  getDeckEffectiveBpm,
} from '../engine/boothStore';
import { DeckId, TrackMetadata, TrackMipmapPyramid } from '../bridge/types';
import {
  computeFlickInertiaVelocity,
  getPixelsPerSecond,
  getSamplesPerPixel,
  pixelXForSample,
  sampleAtCursorX,
  stepScrubVelocityLpf,
} from '../engine/waveformMath';
import { safeReleasePointerCapture, safeSetPointerCapture } from '../utils/pointerCapture';
import { WaveformWebGpuRenderer } from '../gpu/WaveformWebGpuRenderer';
import { CenterMixer } from './CenterMixer';
import { DeckPanel, formatRemainingTime } from './DeckPanel';
import { CueGlyph, PauseGlyph, PlayGlyph } from './Icons';
import { QuickCrateDrawer } from './QuickCrateDrawer';

interface BoothViewProps {
  isActive?: boolean;
  state: BoothEngineState;
  store: BoothStore;
  tracks: TrackMetadata[];
  pyramids: Record<string, TrackMipmapPyramid>;
  searchInputRef: React.RefObject<HTMLInputElement | null>;
  onTracksImported: (nextTracks: TrackMetadata[]) => void;
}

interface DragSession {
  mode: 'vinyl' | 'slip' | 'beatgrid';
  lastX: number;
  lastTimeMs: number;
  velocityRatio: number;
  wasPlaying: boolean;
}

const CompactFourDeckStrip: React.FC<{
  deck: DeckState;
  store: BoothStore;
  hotkeyLabel: 'G' | 'H';
  onPromote: () => void;
}> = ({ deck, store, hotkeyLabel, onPromote }) => {
  const totalSamples = Math.max(1, deck.track?.totalSamples ?? 1);
  const playheadPct = (deck.playheadSample / totalSamples) * 100;
  const rem = formatRemainingTime(deck);
  const micro = deck.track?.microWaveform ?? [];
  const isPlaying =
    deck.transportState === 'PLAYING_LATCHED' ||
    deck.transportState === 'CUE_PREVIEW_HOLD';

  return (
    <div
      className="compact-4deck-strip"
      onClick={onPromote}
      title={`Click or press ${hotkeyLabel} to promote Deck ${deck.id} to primary detail waveform`}
    >
      <span className="deck-letter-tag">DECK {deck.id}</span>

      <div className="compact-4deck-transport" onClick={(e) => e.stopPropagation()}>
        <button
          type="button"
          className="compact-micro-btn"
          aria-label={`Deck ${deck.id} Cue`}
          title={`Deck ${deck.id} Cue`}
          onPointerDown={(e) => {
            safeSetPointerCapture(e.currentTarget, e.pointerId);
            store.pressCueDown(deck.id, { shift: e.shiftKey, alt: e.altKey });
          }}
          onPointerUp={(e) => {
            safeReleasePointerCapture(e.currentTarget, e.pointerId);
            store.releaseCueUp(deck.id);
          }}
        >
          <CueGlyph size={11} />
        </button>
        <button
          type="button"
          className={`compact-micro-btn ${isPlaying ? 'is-playing' : ''}`}
          aria-label={`Deck ${deck.id} Play`}
          title={`Deck ${deck.id} Play/Pause`}
          onClick={(e) => store.pressPlayPause(deck.id, e.shiftKey)}
        >
          {isPlaying ? <PauseGlyph size={11} /> : <PlayGlyph size={11} />}
        </button>
      </div>

      <span className="compact-4deck-title">
        {deck.track?.title ?? `Unloaded (${hotkeyLabel})`}
      </span>
      <span className="camelot-pill telemetry-num">{getDeckDisplayCamelot(deck)}</span>

      <div className="compact-4deck-overview" aria-label={`Deck ${deck.id} Compact Overview`}>
        <div className="overview-phrases">
          {(deck.track?.phrases ?? []).map((ph, idx) => {
            const wPct = ((ph.endSample - ph.startSample) / totalSamples) * 100;
            return (
              <div
                key={`${ph.label}-${idx}`}
                className={`phrase-band phrase-${ph.label}`}
                style={{ width: `${wPct}%` }}
              />
            );
          })}
        </div>

        {micro.length > 0 && (
          <svg
            className="compact-4deck-wave-svg"
            viewBox="0 0 120 18"
            preserveAspectRatio="none"
            aria-hidden="true"
          >
            {Array.from({ length: 40 }, (_, idx) => {
              const low = micro[idx * 3] ?? 0.35;
              const mid = micro[idx * 3 + 1] ?? 0.3;
              const high = micro[idx * 3 + 2] ?? 0.2;
              const hTotal = Math.max(2, Math.round(Math.max(low, mid, high) * 16));
              const hMid = Math.max(1.5, Math.round(mid * 12));
              const hLow = Math.max(1, Math.round(low * 9));
              return (
                <g key={idx}>
                  <rect
                    x={idx * 3 + 0.3}
                    y={9 - hTotal / 2}
                    width="2.4"
                    height={hTotal}
                    fill="var(--wave-high)"
                    opacity="0.72"
                  />
                  <rect
                    x={idx * 3 + 0.3}
                    y={9 - hMid / 2}
                    width="2.4"
                    height={hMid}
                    fill="var(--wave-mid)"
                    opacity="0.9"
                  />
                  <rect
                    x={idx * 3 + 0.3}
                    y={9 - hLow / 2}
                    width="2.4"
                    height={hLow}
                    fill="var(--wave-low)"
                  />
                </g>
              );
            })}
          </svg>
        )}

        <div className="overview-playhead" style={{ left: `${playheadPct}%` }} />
      </div>

      <span className="telemetry-num rotary-val">
        {getDeckEffectiveBpm(deck).toFixed(2)}
      </span>
      <span className="telemetry-num rotary-val">{rem.text}</span>
    </div>
  );
};

const WaveformBarRuler: React.FC<{
  deck: DeckState;
  playheadAnchorRatio: 0.25 | 0.5;
}> = ({ deck, playheadAnchorRatio }) => {
  const rulerWidth = 1000;
  const sr = deck.track?.sampleRate ?? 48000;
  const bpm = deck.track?.bpm ?? 126;
  const samplesPerBeat = (sr * 60) / Math.max(30, bpm);
  const samplesPerBar = samplesPerBeat * 4;
  const anchorSample = deck.playheadSample + deck.zoomOffsetSamples;
  const samplesPerPx = getSamplesPerPixel(deck.waveformZoom, rulerWidth, sr);
  const gridOffsetSamples = (deck.gridOffsetMs / 1000) * sr;
  const anchorX = playheadAnchorRatio * rulerWidth;
  const startSample = anchorSample - anchorX * samplesPerPx;
  const endSample = startSample + rulerWidth * samplesPerPx;

  const firstBar = Math.max(0, Math.floor((startSample - gridOffsetSamples) / samplesPerBar));
  const lastBar = Math.max(firstBar, Math.ceil((endSample - gridOffsetSamples) / samplesPerBar));
  const totalBars = lastBar - firstBar;
  const barStep = totalBars > 28 ? 4 : totalBars > 14 ? 2 : 1;

  const ticks: Array<{ barNum: number; leftPct: number }> = [];
  for (let b = firstBar; b <= lastBar; b++) {
    if (b % barStep !== 0) continue;
    const bs = gridOffsetSamples + b * samplesPerBar;
    if (bs < 0) continue;
    const xPx = anchorX + (bs - anchorSample) / samplesPerPx;
    const pct = (xPx / rulerWidth) * 100;
    if (pct >= 1 && pct <= 98) {
      ticks.push({ barNum: b + 1, leftPct: pct });
    }
  }

  return (
    <div className="waveform-bar-ruler telemetry-num" aria-hidden="true">
      {ticks.map((t) => (
        <span key={t.barNum} className="bar-ruler-tick" style={{ left: `${t.leftPct}%` }}>
          {t.barNum}
        </span>
      ))}
      <span
        className="bar-ruler-needle"
        style={{ left: `${playheadAnchorRatio * 100}%` }}
      />
    </div>
  );
};

const DeckWaveformLane: React.FC<{
  isActive: boolean;
  deck: DeckState;
  state: BoothEngineState;
  store: BoothStore;
  pyramid: TrackMipmapPyramid | null;
}> = ({ isActive, deck, state, store, pyramid }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const rendererRef = useRef<WaveformWebGpuRenderer | null>(null);
  const dragRef = useRef<DragSession | null>(null);
  const inertiaRef = useRef<{ releaseVel: number; startMs: number } | null>(null);
  const [slipDragging, setSlipDragging] = useState(false);
  const [gpuMode, setGpuMode] = useState<'initializing' | 'webgpu' | 'canvas2d'>('initializing');
  const loopDragRef = useRef<'in' | 'out' | null>(null);

  const wheelStateRef = useRef({ deckId: deck.id, zoom: deck.waveformZoom, store });
  wheelStateRef.current = { deckId: deck.id, zoom: deck.waveformZoom, store };

  useEffect(() => {
    const wrap = wrapRef.current;
    if (!wrap) return;
    const onNativeWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = wrap.getBoundingClientRect();
      const cursorX = e.clientX - rect.left;
      const factor = e.deltaY < 0 ? 1.2 : 1 / 1.2;
      const { deckId, zoom, store: st } = wheelStateRef.current;
      st.zoomWaveformAtCursor(deckId, zoom * factor, cursorX, rect.width);
    };
    wrap.addEventListener('wheel', onNativeWheel, { passive: false });
    return () => {
      wrap.removeEventListener('wheel', onNativeWheel);
    };
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const renderer = new WaveformWebGpuRenderer(canvas);
    rendererRef.current = renderer;
    void renderer.init().then((backend) => {
      setGpuMode(renderer.getMode());
      store.setGpuStatus(backend, store.getState().gpuFrameTimeMs);
    });
    return () => {
      renderer.destroy();
      rendererRef.current = null;
    };
  }, [store]);

  const latestRenderInputRef = useRef({
    isActive,
    deck,
    pyramid,
    slipDragging,
    theme: state.theme,
    playheadAnchorRatio: state.playheadAnchorRatio,
    ghostTransition: state.ghostTransition,
    gpuBackendLabel: state.gpuBackendLabel,
    gpuFrameTimeMs: state.gpuFrameTimeMs,
    leftFocusDeck: state.leftFocusDeck,
  });
  latestRenderInputRef.current = {
    isActive,
    deck,
    pyramid,
    slipDragging,
    theme: state.theme,
    playheadAnchorRatio: state.playheadAnchorRatio,
    ghostTransition: state.ghostTransition,
    gpuBackendLabel: state.gpuBackendLabel,
    gpuFrameTimeMs: state.gpuFrameTimeMs,
    leftFocusDeck: state.leftFocusDeck,
  };

  const playheadAnchorRef = useRef<{ sample: number; timeMs: number }>({
    sample: deck.playheadSample,
    timeMs: performance.now(),
  });
  useEffect(() => {
    playheadAnchorRef.current = {
      sample: deck.playheadSample,
      timeMs: performance.now(),
    };
  }, [deck.playheadSample, deck.track?.id]);

  // Smooth VSync extrapolation between 30 Hz telemetry ticks (0 React commits)
  const isPlayingDeck =
    isActive &&
    (deck.transportState === 'PLAYING_LATCHED' ||
      deck.transportState === 'CUE_PREVIEW_HOLD');

  useEffect(() => {
    if (!isPlayingDeck) return;
    let rafId = 0;
    const renderSmooth = () => {
      const renderer = rendererRef.current;
      const cur = latestRenderInputRef.current;
      if (renderer && cur.isActive && cur.deck.track) {
        const sr = cur.deck.track.sampleRate || 48000;
        const rate = 1 + cur.deck.pitchPctSw / 100;
        const dtSec = Math.min(0.1, Math.max(0, (performance.now() - playheadAnchorRef.current.timeMs) / 1000));
        let extrapolated = playheadAnchorRef.current.sample + dtSec * sr * rate;
        if (cur.deck.loopActive && cur.deck.loopOutSample > cur.deck.loopInSample) {
          const span = cur.deck.loopOutSample - cur.deck.loopInSample;
          if (extrapolated >= cur.deck.loopOutSample) {
            extrapolated = cur.deck.loopInSample + ((extrapolated - cur.deck.loopInSample) % span);
          }
        } else {
          extrapolated = Math.min(cur.deck.track.totalSamples, extrapolated);
        }
        const slipVisible =
          cur.deck.slipMode || cur.deck.censorActive || cur.deck.slipRollActive || cur.slipDragging;
        renderer.render({
          deck: { ...cur.deck, playheadSample: extrapolated },
          pyramid: cur.pyramid,
          theme: cur.theme,
          playheadAnchorRatio: cur.playheadAnchorRatio,
          slipOverlayVisible: slipVisible,
          ghostTransition: cur.ghostTransition,
        });
      }
      rafId = window.requestAnimationFrame(renderSmooth);
    };
    rafId = window.requestAnimationFrame(renderSmooth);
    return () => window.cancelAnimationFrame(rafId);
  }, [isPlayingDeck]);

  useEffect(() => {
    const renderer = rendererRef.current;
    if (!renderer || !isActive || isPlayingDeck) return;

    if (inertiaRef.current && deck.track) {
      const elapsed = performance.now() - inertiaRef.current.startMs;
      if (elapsed > 600) {
        inertiaRef.current = null;
      } else {
        const nom = 1 + deck.pitchPctSw / 100;
        const v = computeFlickInertiaVelocity(inertiaRef.current.releaseVel, nom, elapsed);
        if (Math.abs(v - nom) > 0.05) {
          store.applyScrubPlayhead(
            deck.id,
            deck.playheadSample + (v - nom) * 0.0083 * deck.track.sampleRate,
            false,
          );
        }
      }
    }

    const slipVisible =
      deck.slipMode || deck.censorActive || deck.slipRollActive || slipDragging;

    const frameMs = renderer.render({
      deck,
      pyramid,
      theme: state.theme,
      playheadAnchorRatio: state.playheadAnchorRatio,
      slipOverlayVisible: slipVisible,
      ghostTransition: state.ghostTransition,
    });

    const curMode = renderer.getMode();
    if (curMode !== 'initializing') {
      if (
        deck.id === state.leftFocusDeck &&
        (state.gpuBackendLabel !== renderer.getBackendLabel() ||
          Math.abs(frameMs - state.gpuFrameTimeMs) > 0.4)
      ) {
        store.setGpuStatus(renderer.getBackendLabel(), Math.max(0.2, frameMs));
      }
    }
  }, [
    isActive,
    isPlayingDeck,
    gpuMode,
    deck,
    pyramid,
    slipDragging,
    state.ghostTransition,
    state.gpuBackendLabel,
    state.gpuFrameTimeMs,
    state.leftFocusDeck,
    state.playheadAnchorRatio,
    state.theme,
    store,
  ]);

  const rem = formatRemainingTime(deck);
  const totalSamples = Math.max(1, deck.track?.totalSamples ?? 1);
  const playheadPct = (deck.playheadSample / totalSamples) * 100;
  const slipPct = (deck.slipPlayheadSample / totalSamples) * 100;
  const slipVisible = deck.slipMode || deck.censorActive || deck.slipRollActive || slipDragging;

  const handleOverviewClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!deck.track) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    store.seekOverviewNeedleDrop(deck.id, ratio * deck.track.totalSamples, e.shiftKey);
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || loopDragRef.current) return;
    safeSetPointerCapture(e.currentTarget, e.pointerId);
    inertiaRef.current = null;
    const mode: DragSession['mode'] = e.altKey
      ? 'beatgrid'
      : e.ctrlKey || deck.slipMode
        ? 'slip'
        : 'vinyl';
    if (mode === 'slip') {
      setSlipDragging(true);
    }
    if (mode === 'vinyl' || mode === 'slip') {
      store.startScrub(deck.id, mode === 'slip');
    }
    dragRef.current = {
      mode,
      lastX: e.clientX,
      lastTimeMs: performance.now(),
      velocityRatio: 0,
      wasPlaying: deck.transportState === 'PLAYING_LATCHED',
    };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (loopDragRef.current && deck.track) {
      const cursorX = e.clientX - rect.left;
      const sample = sampleAtCursorX(
        cursorX,
        deck.playheadSample + deck.zoomOffsetSamples,
        deck.waveformZoom,
        rect.width,
        deck.track.sampleRate,
        state.playheadAnchorRatio,
      );
      store.setLoopBoundary(deck.id, loopDragRef.current, sample);
      return;
    }

    const session = dragRef.current;
    if (!session || !deck.track) return;

    const now = performance.now();
    const dx = e.clientX - session.lastX;
    const dtSec = Math.max(0.001, (now - session.lastTimeMs) / 1000);
    const pxPerSec = getPixelsPerSecond(deck.waveformZoom, rect.width);

    if (session.mode === 'beatgrid') {
      const deltaMs = (-dx / Math.max(1, pxPerSec)) * 1000;
      store.shiftBeatgridMs(deck.id, deltaMs);
    } else {
      const vel = stepScrubVelocityLpf(session.velocityRatio, dx, dtSec, pxPerSec);
      session.velocityRatio = vel;
      const deltaSamples = (-dx / Math.max(1, pxPerSec)) * deck.track.sampleRate;
      store.moveScrub(deck.id, vel, deck.playheadSample + deltaSamples, session.mode === 'slip');
    }

    session.lastX = e.clientX;
    session.lastTimeMs = now;
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (loopDragRef.current) {
      loopDragRef.current = null;
      safeReleasePointerCapture(e.currentTarget, e.pointerId);
      return;
    }

    const session = dragRef.current;
    dragRef.current = null;
    safeReleasePointerCapture(e.currentTarget, e.pointerId);
    if (!session) return;

    if (session.mode === 'slip') {
      setSlipDragging(false);
      store.endScrub(deck.id, true);
    } else if (session.mode === 'vinyl') {
      store.endScrub(deck.id, false);
      if (session.wasPlaying && Math.abs(session.velocityRatio) > 1.5) {
        inertiaRef.current = {
          releaseVel: session.velocityRatio,
          startMs: performance.now(),
        };
      }
    }
  };

  const wrapWidth = wrapRef.current?.clientWidth || 1000;
  const sr = deck.track?.sampleRate ?? 48000;
  const anchorSample = deck.playheadSample + deck.zoomOffsetSamples;
  const loopInX = pixelXForSample(
    deck.loopInSample,
    anchorSample,
    deck.waveformZoom,
    wrapWidth,
    sr,
    state.playheadAnchorRatio,
  );
  const loopOutX = pixelXForSample(
    deck.loopOutSample,
    anchorSample,
    deck.waveformZoom,
    wrapWidth,
    sr,
    state.playheadAnchorRatio,
  );

  return (
    <div className="waveform-deck-lane">
      {/* 20px Full-Track Overview Strip with Named Phrase Tags */}
      <div
        className={`overview-bar ${rem.warn10 ? 'warn-10s' : rem.warn30 ? 'warn-30s' : ''}`}
        onClick={handleOverviewClick}
        title="Full-Track Overview (Hold Shift+Click to needle-drop while On-Air)"
      >
        <div className="overview-phrases">
          {(deck.track?.phrases ?? []).map((ph, idx) => {
            const wPct = ((ph.endSample - ph.startSample) / totalSamples) * 100;
            return (
              <div
                key={`${ph.label}-${idx}`}
                className={`phrase-band phrase-${ph.label}`}
                style={{ width: `${wPct}%` }}
              >
                {wPct >= 8 && <span className="phrase-band-label">{ph.label.toUpperCase()}</span>}
              </div>
            );
          })}
        </div>

        {deck.hotCues.map((hc, idx) =>
          hc !== null ? (
            <div
              key={idx}
              className="overview-cue-flag"
              style={{ left: `${(hc / totalSamples) * 100}%` }}
            />
          ) : null,
        )}

        {slipVisible && <div className="overview-slip-head" style={{ left: `${slipPct}%` }} />}
        <div className="overview-playhead" style={{ left: `${playheadPct}%` }} />
      </div>

      {/* 120 FPS WebGPU WGSL Scrolling Detail Waveform */}
      <div
        ref={wrapRef}
        className="detail-canvas-wrap"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
      >
        <span className="waveform-deck-letter telemetry-num">{deck.id}</span>

        {(rem.warn10 || rem.warn30) && (
          <div className="waveform-overlay-meta">
            {rem.warn10 && <span className="warn-10s-pill telemetry-num">&lt; 10s END</span>}
            {rem.warn30 && <span className="hw-pill is-cue-active telemetry-num">&lt; 30s</span>}
          </div>
        )}

        {deck.loopActive && loopInX >= -12 && loopInX <= wrapWidth + 12 && (
          <div
            className="loop-bracket-handle"
            style={{ left: `${loopInX}px` }}
            title="Drag Loop In Boundary"
            onPointerDown={(e) => {
              e.stopPropagation();
              loopDragRef.current = 'in';
              safeSetPointerCapture(wrapRef.current, e.pointerId);
            }}
          >
            <span className="loop-bracket-tag">IN</span>
          </div>
        )}
        {deck.loopActive && loopOutX >= -12 && loopOutX <= wrapWidth + 12 && (
          <div
            className="loop-bracket-handle"
            style={{ left: `${loopOutX}px` }}
            title="Drag Loop Out Boundary"
            onPointerDown={(e) => {
              e.stopPropagation();
              loopDragRef.current = 'out';
              safeSetPointerCapture(wrapRef.current, e.pointerId);
            }}
          >
            <span className="loop-bracket-tag">OUT</span>
          </div>
        )}

        <canvas
          ref={canvasRef}
          className="detail-waveform-canvas"
          data-gpu-mode={gpuMode}
          data-track-source={pyramid?.source ?? 'none'}
        />
      </div>
    </div>
  );
};

export function resolveHudMatchTrack(
  state: BoothEngineState,
  tracks: TrackMetadata[],
): { title: string; camelotKey: string; bpm: number } {
  const leftDeck = state.decks[state.leftFocusDeck];
  const rightDeck = state.decks[state.rightFocusDeck];
  const rightIsPrimaryPlaying =
    rightDeck.transportState === 'PLAYING_LATCHED' &&
    leftDeck.transportState !== 'PLAYING_LATCHED';
  const primaryDeck = rightIsPrimaryPlaying ? rightDeck : leftDeck;
  const candidateDeck = rightIsPrimaryPlaying ? leftDeck : rightDeck;

  if (candidateDeck.track) {
    return {
      title: candidateDeck.track.title,
      camelotKey: getDeckDisplayCamelot(candidateDeck),
      bpm: getDeckEffectiveBpm(candidateDeck),
    };
  }

  const fallbackLibraryTrack =
    tracks.find((t) => t.id !== primaryDeck.track?.id) ?? tracks[0] ?? primaryDeck.track;
  if (fallbackLibraryTrack) {
    return {
      title: fallbackLibraryTrack.title,
      camelotKey: fallbackLibraryTrack.camelotKey,
      bpm: fallbackLibraryTrack.bpm,
    };
  }

  return {
    title: 'Unloaded Deck',
    camelotKey: getDeckDisplayCamelot(candidateDeck),
    bpm: state.masterBpm,
  };
}

const BoothViewInner: React.FC<BoothViewProps> = ({
  isActive = true,
  state,
  store,
  tracks,
  pyramids,
  searchInputRef,
  onTracksImported,
}) => {
  const leftDeck = state.decks[state.leftFocusDeck];
  const rightDeck = state.decks[state.rightFocusDeck];
  const inactiveLeftId: DeckId = state.leftFocusDeck === 'A' ? 'C' : 'A';
  const inactiveRightId: DeckId = state.rightFocusDeck === 'B' ? 'D' : 'B';

  let phaseOffsetMs = 0;
  if (leftDeck.track && rightDeck.track) {
    const spbA = (leftDeck.track.sampleRate * 60) / getDeckEffectiveBpm(leftDeck);
    const spbB = (rightDeck.track.sampleRate * 60) / getDeckEffectiveBpm(rightDeck);
    const phaseA = (leftDeck.playheadSample % spbA) / spbA;
    const phaseB = (rightDeck.playheadSample % spbB) / spbB;
    let diff = phaseB - phaseA;
    if (diff > 0.5) diff -= 1;
    if (diff < -0.5) diff += 1;
    const beatMs = 60000 / Math.max(60, state.masterBpm);
    phaseOffsetMs = Math.max(-50, Math.min(50, diff * beatMs));
  }

  const phaseBarHeightPct = Math.min(50, Math.abs(phaseOffsetMs));
  const phaseBarTopPct = phaseOffsetMs >= 0 ? 50 - phaseBarHeightPct : 50;
  const ghostStatus = state.ghostTransition.status;
  const ghostBars = Math.max(1, Math.round(state.ghostTransition.durationBeats / 4));
  const showGhostSeam =
    ghostStatus !== 'NONE' && !state.preferencesOpen && !state.aiSpotlightOpen;

  return (
    <main className="booth-view" aria-label="Perform Live Booth">
      {/* Breathing 36–40% Dual-Zoom Mipmap Waveform Stage */}
      <section
        className={`waveform-stage ${state.fourDeckMode ? 'is-4deck' : ''}`}
        aria-label="Dual-Zoom Waveform Stage"
      >
        {state.fourDeckMode && (
          <CompactFourDeckStrip
            deck={state.decks[inactiveLeftId]}
            store={store}
            hotkeyLabel="G"
            onPromote={() => store.toggleLeftFocusDeck()}
          />
        )}

        <div className="waveform-main-stack">
          <div className="waveform-lanes">
            <DeckWaveformLane
              isActive={isActive}
              deck={leftDeck}
              state={state}
              store={store}
              pyramid={leftDeck.track ? pyramids[leftDeck.track.id] ?? null : null}
            />

            {/* Shared Bar-Number Beatgrid Ruler between Deck A and Deck B */}
            <WaveformBarRuler
              deck={leftDeck}
              playheadAnchorRatio={state.playheadAnchorRatio}
            />

            <DeckWaveformLane
              isActive={isActive}
              deck={rightDeck}
              state={state}
              store={store}
              pyramid={rightDeck.track ? pyramids[rightDeck.track.id] ?? null : null}
            />
          </div>

          {/* Slim Center +-50ms Vertical Beat-Phase Alignment Meter (+50ms top / 0 mid / -50ms bottom) */}
          <div className="phase-meter-col" title="Beat-Phase Alignment Meter (±50 ms)">
            <span className="phase-live-pill telemetry-num" title="Live Beat-Phase Offset">
              {Math.abs(phaseOffsetMs) < 1
                ? '0ms'
                : `${phaseOffsetMs >= 0 ? '+' : ''}${phaseOffsetMs.toFixed(0)}ms`}
            </span>
            <span className="phase-scale-label telemetry-num">+50ms</span>
            <div className="phase-meter-scale-wrap">
              <div className="phase-meter-track">
                <div className="phase-center-tick" />
                <div
                  className="phase-offset-bar"
                  style={{
                    top: `${phaseBarTopPct}%`,
                    height: `${Math.max(2, phaseBarHeightPct)}%`,
                  }}
                />
              </div>
              <span className="phase-zero-tag telemetry-num">0</span>
            </div>
            <span className="phase-scale-label telemetry-num">-50ms</span>
          </div>
        </div>

        {state.fourDeckMode && (
          <CompactFourDeckStrip
            deck={state.decks[inactiveRightId]}
            store={store}
            hotkeyLabel="H"
            onPromote={() => store.toggleRightFocusDeck()}
          />
        )}

        {/* Seam-Docked Ghost Mix Review Bar (Centered on Waveform Seam, Reflows Clear of Open Drawer) */}
        {showGhostSeam && (
          <div
            className={`ghost-seam-bar ${state.masterDrawerOpen ? 'is-drawer-open' : ''}`}
            role="status"
            aria-live="polite"
          >
            <span className="ghost-toast-badge telemetry-num">
              {ghostStatus === 'ARMED'
                ? `Ghost Armed · ${Math.round(state.ghostTransition.progress * 100)}%`
                : `Ghost Staged · ${ghostBars}-Bar AI Stem Mix`}
            </span>
            <span
              className={`ghost-clash-pill telemetry-num ${
                state.autoCarve.enabled || state.ghostTransition.autoCarveRecommended
                  ? 'is-carve-armed'
                  : 'is-clash-free'
              }`}
            >
              {state.autoCarve.enabled
                ? `Vocal Clash Guard: Auto-Carve -${state.autoCarve.vocalDuckDb.toFixed(1)} dB`
                : 'Clash-Free Phrase ✓'}
            </span>
            <span className="ghost-legend-chip telemetry-num">
              <svg width="16" height="8" viewBox="0 0 16 8" aria-hidden="true">
                <line
                  x1="0"
                  y1="4"
                  x2="16"
                  y2="4"
                  stroke="var(--accent-ai-ghost)"
                  strokeWidth="2.2"
                />
              </svg>
              <span>VOL</span>
            </span>
            <span className="ghost-legend-chip telemetry-num">
              <svg width="16" height="8" viewBox="0 0 16 8" aria-hidden="true">
                <line
                  x1="0"
                  y1="4"
                  x2="16"
                  y2="4"
                  stroke="var(--stem-vocals)"
                  strokeWidth="2"
                />
              </svg>
              <span>STEMS</span>
            </span>
            <span className="ghost-legend-chip telemetry-num">
              <svg width="16" height="8" viewBox="0 0 16 8" aria-hidden="true">
                <line
                  x1="0"
                  y1="4"
                  x2="16"
                  y2="4"
                  stroke="var(--accent-play)"
                  strokeWidth="2"
                  strokeDasharray="3 2"
                />
              </svg>
              <span>LOW EQ</span>
            </span>
            {ghostStatus === 'STAGED' && (
              <button
                type="button"
                className="hw-btn is-play-active"
                onClick={() => store.approveGhostTransition()}
              >
                Approve [Enter]
              </button>
            )}
            <button
              type="button"
              className="hw-btn"
              onClick={() => store.abortGhostTransition()}
            >
              Cancel [Esc]
            </button>
          </div>
        )}
      </section>

      {/* Deck A/C Left Flank + Center Mixer + Deck B/D Right Flank */}
      <div
        className={`booth-console-grid booth-lower-console ${
          state.fourDeckMode ? 'is-4deck' : ''
        }`}
      >
        <DeckPanel
          deck={leftDeck}
          state={state}
          store={store}
          tracks={tracks}
          onTracksImported={onTracksImported}
          side="left"
        />
        <CenterMixer state={state} store={store} />
        <DeckPanel
          deck={rightDeck}
          state={state}
          store={store}
          tracks={tracks}
          onTracksImported={onTracksImported}
          side="right"
        />
      </div>

      {/* Collapsible Bottom Quick-Crate Drawer (Tab) */}
      <QuickCrateDrawer
        state={state}
        store={store}
        tracks={tracks}
        searchInputRef={searchInputRef}
        onTracksImported={onTracksImported}
      />
    </main>
  );
};

import { areViewPropsEqualWhenActiveViewChanges } from '../App';

export const BoothView = React.memo(BoothViewInner, (prev, next) =>
  areViewPropsEqualWhenActiveViewChanges(
    prev,
    next,
    (a, b) => a.tracks === b.tracks && a.pyramids === b.pyramids,
  ),
);
