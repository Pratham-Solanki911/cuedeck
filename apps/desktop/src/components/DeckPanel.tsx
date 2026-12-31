import React, { useEffect, useRef, useState } from 'react';
import {
  BoothEngineState,
  BoothStore,
  DeckState,
  PopoverId,
  getDeckDisplayCamelot,
  getDeckEffectiveBpm,
} from '../engine/boothStore';
import { engineBridge } from '../bridge/engineClient';
import { DeckId, PadMode, PitchRangePct, StemId, TrackMetadata } from '../bridge/types';
import { safeReleasePointerCapture, safeSetPointerCapture } from '../utils/pointerCapture';
import { ChevronGlyph, CueGlyph, MoreDotsGlyph, PauseGlyph, PlayGlyph } from './Icons';
import { JogPlatter } from './JogPlatter';
import { StudioPopoverPortal } from './StudioPopoverPortal';
import { StudioSelect } from './StudioSelect';

interface DeckPanelProps {
  deck: DeckState;
  state: BoothEngineState;
  store: BoothStore;
  tracks: TrackMetadata[];
  onTracksImported?: (nextTracks: TrackMetadata[]) => void;
  side: 'left' | 'right';
}

const PITCH_RANGES: PitchRangePct[] = [6, 10, 16, 100];
const ROLL_SIZES = [0.125, 0.25, 0.5, 1];
const STEM_ORDER: Array<{ id: StemId; badge: string; label: string }> = [
  { id: 'drums', badge: 'D', label: 'Drums' },
  { id: 'bass', badge: 'B', label: 'Bass' },
  { id: 'vocals', badge: 'V', label: 'Vocals' },
  { id: 'other', badge: 'O', label: 'Other' },
];

function isCamelotCompatible(keyA: string, keyB: string): boolean {
  const mA = /^(\d{1,2})([AB])$/i.exec(keyA.trim());
  const mB = /^(\d{1,2})([AB])$/i.exec(keyB.trim());
  if (!mA || !mB) return false;
  const nA = parseInt(mA[1], 10);
  const nB = parseInt(mB[1], 10);
  const lA = mA[2].toUpperCase();
  const lB = mB[2].toUpperCase();
  if (nA === nB) return true;
  if (lA !== lB) return false;
  const diff = Math.abs(nA - nB);
  return diff === 1 || diff === 11;
}

export function formatRemainingTime(deck: DeckState): {
  text: string;
  warn30: boolean;
  warn10: boolean;
} {
  if (!deck.track) {
    return { text: '-00:00.0', warn30: false, warn10: false };
  }
  const remSamples = Math.max(0, deck.track.totalSamples - deck.playheadSample);
  const remSec = remSamples / deck.track.sampleRate;
  const mins = Math.floor(remSec / 60);
  const secs = Math.floor(remSec % 60);
  const tenths = Math.floor((remSec * 10) % 10);
  const warn10 = !deck.loopActive && remSec > 0 && remSec < 10;
  const warn30 = !deck.loopActive && !warn10 && remSec > 0 && remSec < 30;
  return {
    text: `-${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}.${tenths}`,
    warn30,
    warn10,
  };
}

export const DeckPanel: React.FC<DeckPanelProps> = ({
  deck,
  state,
  store,
  tracks,
  onTracksImported,
  side,
}) => {
  const pitchDragRef = useRef<boolean>(false);
  const optionsBtnRef = useRef<HTMLButtonElement | null>(null);
  const [dragOver, setDragOver] = useState(false);

  const popoverId: PopoverId = `deck_${deck.id}` as PopoverId;
  const optionsOpen = state.activePopover === popoverId;

  // Auto-clear On-Air Lock notice after 900ms
  useEffect(() => {
    if (!deck.lockNotice) return;
    const timer = window.setTimeout(() => {
      store.clearDeckLockNotice(deck.id);
    }, 900);
    return () => window.clearTimeout(timer);
  }, [deck.id, deck.lockNotice, store]);

  const effectiveBpm = getDeckEffectiveBpm(deck);
  const camelot = getDeckDisplayCamelot(deck);
  const oppositeId: DeckId = side === 'left' ? state.rightFocusDeck : state.leftFocusDeck;
  const oppositeDeck = state.decks[oppositeId];
  const harmonicMatch =
    Boolean(deck.track && oppositeDeck.track) &&
    isCamelotCompatible(camelot, getDeckDisplayCamelot(oppositeDeck));

  const rem = formatRemainingTime(deck);
  const isPlaying =
    deck.transportState === 'PLAYING_LATCHED' ||
    deck.transportState === 'CUE_PREVIEW_HOLD' ||
    deck.transportState === 'STUTTER_HOLD';
  const isCueHolding =
    deck.transportState === 'CUE_PREVIEW_HOLD' ||
    deck.transportState === 'STUTTER_HOLD' ||
    deck.transportState === 'CUP_ARMED';

  const updatePitchFromPointer = (clientY: number, rect: DOMRect) => {
    const norm = Math.max(0, Math.min(1, (clientY - rect.top) / Math.max(1, rect.height)));
    const pct = (norm * 2 - 1) * deck.pitchRangePct;
    store.moveHardwarePitchFader(deck.id, Number(pct.toFixed(2)));
  };

  const swTopPct = Math.max(
    0,
    Math.min(100, ((deck.pitchPctSw / deck.pitchRangePct + 1) * 0.5) * 100),
  );
  const hwTopPct = Math.max(
    0,
    Math.min(100, ((deck.pitchPctHw / deck.pitchRangePct + 1) * 0.5) * 100),
  );

  const pairDeckId: DeckId =
    side === 'left' ? (deck.id === 'A' ? 'C' : 'A') : deck.id === 'B' ? 'D' : 'B';

  const handleDrop = async (e: React.DragEvent<HTMLElement>) => {
    e.preventDefault();
    setDragOver(false);

    const draggedTrackId = e.dataTransfer.getData('application/x-opendj-track-id');
    if (draggedTrackId) {
      const found = tracks.find((t) => t.id === draggedTrackId);
      if (found) {
        store.loadTrackToDeck(deck.id, found, e.shiftKey);
      }
      return;
    }

    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      const filePaths: string[] = [];
      for (let i = 0; i < e.dataTransfer.files.length; i++) {
        const f = e.dataTransfer.files[i];
        const p = engineBridge.getPathForFile(f);
        if (p) filePaths.push(p);
      }
      if (filePaths.length > 0) {
        const updatedTracks = await engineBridge.importPaths(filePaths);
        if (updatedTracks.length > 0) {
          onTracksImported?.(updatedTracks);
          const imported =
            updatedTracks.find((t) =>
              filePaths.some((fp) => fp.toLowerCase() === t.filePath.toLowerCase()),
            ) ?? updatedTracks[updatedTracks.length - 1];
          if (imported) {
            store.loadTrackToDeck(deck.id, imported, e.shiftKey);
          }
        }
      }
    }
  };

  const totalSamples = Math.max(1, deck.track?.totalSamples ?? 1);
  const playRatio = Math.max(0, Math.min(1, deck.playheadSample / totalSamples));
  const micro = deck.track?.microWaveform ?? [];

  return (
    <section
      className={`deck-panel ${side === 'left' ? 'deck-panel-left' : 'deck-panel-right'} ${
        dragOver ? 'is-drop-target' : ''
      }`}
      aria-label={`Deck ${deck.id}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => void handleDrop(e)}
    >
      {/* 2-Line Full-Width Deck Header (Zero Premature Title Truncation at 1280px & 4D) */}
      <div className="deck-header-2line">
        <div className="deck-header-top">
          <div className="deck-header-badges">
            <span className="deck-letter-tag">DECK {deck.id}</span>
            {state.fourDeckMode && (
              <button
                type="button"
                className="hw-btn"
                title={`Switch focus to Deck ${pairDeckId} (${side === 'left' ? 'G' : 'H'})`}
                onClick={() =>
                  side === 'left' ? store.toggleLeftFocusDeck() : store.toggleRightFocusDeck()
                }
              >
                Swap {pairDeckId}
              </button>
            )}
            <span
              className={`camelot-pill telemetry-num ${
                harmonicMatch ? 'is-harmonic-match' : ''
              } ${Math.abs(deck.keyShiftSemitones) > 4 ? 'semitone-warn' : ''}`}
              title={
                harmonicMatch
                  ? 'Harmonically Compatible with Opposite Deck'
                  : 'Camelot Musical Key'
              }
            >
              {camelot}
              {deck.keyShiftSemitones !== 0
                ? `${deck.keyShiftSemitones > 0 ? '+' : ''}${deck.keyShiftSemitones}`
                : ''}
            </span>
          </div>

          <div className="deck-header-right">
            <div className="deck-telemetry-cluster">
              <span
                className="deck-primary-num telemetry-num"
                title="Effective Deck Tempo (0.01 BPM)"
              >
                {effectiveBpm.toFixed(2)}
              </span>
              <span
                className={`deck-primary-num telemetry-num ${
                  rem.warn10 ? 'warn-10s' : rem.warn30 ? 'warn-30s' : ''
                }`}
                title="Remaining Track Time"
              >
                {rem.text}
              </span>
            </div>

            <button
              ref={optionsBtnRef}
              type="button"
              className={`hw-btn deck-options-btn ${optionsOpen ? 'is-cue-active' : ''}`}
              aria-label={`Deck ${deck.id} Options`}
              aria-expanded={optionsOpen}
              title={`Deck ${deck.id} Options (Key Shift, Pitch Range, Quantize, Slip, Vinyl, Doubles)`}
              onClick={() =>
                store.setActivePopover(optionsOpen ? 'none' : popoverId)
              }
            >
              <MoreDotsGlyph size={14} />
            </button>

            <StudioPopoverPortal
              open={optionsOpen}
              anchorEl={optionsBtnRef.current}
              onClose={() => store.closeActivePopover()}
              preferredAlign="right"
              preferredVertical="down"
              width={284}
              ariaLabel={`Deck ${deck.id} Secondary Controls`}
            >
              <div className="popover-section">
                <span className="popover-label">Load Track</span>
                <StudioSelect
                  ariaLabel={`Deck ${deck.id} Track Selector`}
                  value={deck.track?.id ?? ''}
                  options={tracks.map((t) => ({
                    value: t.id,
                    label: t.title,
                    hint: `${t.bpm.toFixed(0)} · ${t.camelotKey}`,
                  }))}
                  onChange={(tid) => {
                    const found = tracks.find((t) => t.id === tid);
                    if (found) store.loadTrackToDeck(deck.id, found, false);
                  }}
                />
              </div>

              <div className="popover-section">
                <span className="popover-label">Key Shift (-12..+12 st)</span>
                <div className="popover-btn-row">
                  <button
                    type="button"
                    className="hw-btn telemetry-num"
                    onClick={() => store.stepKeyShift(deck.id, -1)}
                  >
                    -1st
                  </button>
                  <button
                    type="button"
                    className="hw-btn telemetry-num"
                    onClick={() => store.stepKeyShift(deck.id, 0)}
                  >
                    0st ({deck.keyShiftSemitones >= 0 ? '+' : ''}
                    {deck.keyShiftSemitones})
                  </button>
                  <button
                    type="button"
                    className="hw-btn telemetry-num"
                    onClick={() => store.stepKeyShift(deck.id, 1)}
                  >
                    +1st
                  </button>
                </div>
              </div>

              <div className="popover-section">
                <span className="popover-label">Pitch Range</span>
                <div className="popover-btn-row">
                  {PITCH_RANGES.map((rng) => (
                    <button
                      key={rng}
                      type="button"
                      className={`hw-btn telemetry-num ${
                        deck.pitchRangePct === rng ? 'is-cue-active' : ''
                      }`}
                      onClick={() => store.setPitchRange(deck.id, rng)}
                    >
                      {rng === 100 ? 'WIDE' : `±${rng}%`}
                    </button>
                  ))}
                </div>
              </div>

              <div className="popover-section">
                <span className="popover-label">Deck Modes &amp; Actions</span>
                <div className="popover-btn-row">
                  <button
                    type="button"
                    className={`hw-btn ${deck.quantizeMode === 'ON' ? 'is-cue-active' : ''}`}
                    onClick={() => store.cycleDeckQuantizeMode(deck.id)}
                  >
                    Q:{deck.quantizeMode === 'Global' ? 'GLB' : deck.quantizeMode}
                  </button>
                  <button
                    type="button"
                    className={`hw-btn ${deck.slipMode ? 'is-slip-active' : ''}`}
                    onClick={() => store.toggleDeckFlag(deck.id, 'slipMode')}
                  >
                    SLIP
                  </button>
                  <button
                    type="button"
                    className={`hw-btn ${deck.vinylMode ? 'is-slip-active' : ''}`}
                    onClick={() => store.toggleDeckFlag(deck.id, 'vinylMode')}
                  >
                    VINYL
                  </button>
                </div>

                <div className="popover-btn-row">
                  <button
                    type="button"
                    className={`hw-btn ${deck.censorActive ? 'is-slip-active' : ''}`}
                    onPointerDown={(e) => {
                      safeSetPointerCapture(e.currentTarget, e.pointerId);
                      store.setCensorActive(deck.id, true);
                    }}
                    onPointerUp={(e) => {
                      safeReleasePointerCapture(e.currentTarget, e.pointerId);
                      store.setCensorActive(deck.id, false);
                    }}
                  >
                    CENSOR
                  </button>
                  <button
                    type="button"
                    className="hw-btn"
                    onClick={() =>
                      store.triggerInstantDoubles(
                        deck.id,
                        side === 'left' ? state.rightFocusDeck : state.leftFocusDeck,
                      )
                    }
                  >
                    2X DOUBLES
                  </button>
                  <button
                    type="button"
                    className="hw-btn telemetry-num"
                    onClick={() => store.togglePlayheadAnchor()}
                  >
                    Anchor {Math.round(state.playheadAnchorRatio * 100)}%
                  </button>
                </div>
              </div>
            </StudioPopoverPortal>
          </div>
        </div>

        <div
          className="deck-header-title-row"
          onClick={() => store.toggleQuickCrate(true)}
          title="Click to open Quick Crate (Tab) or drop audio files directly onto deck"
        >
          <h2 className="deck-track-title">
            {deck.track ? deck.track.title : 'Drop audio file or open Quick Crate (Tab)'}
          </h2>
          <span className="deck-track-artist">
            {deck.track ? deck.track.artist : 'Unloaded Deck'}
          </span>
          {deck.lockNotice && (
            <span className="deck-lock-banner" role="status" aria-live="polite">
              {deck.lockNotice}
            </span>
          )}
        </div>
      </div>

      {/* Balanced 2-Zone Industrial Deck Body (Zero Dead Black Void) */}
      <div className="deck-body-2zone">
        {/* Left Zone: Large Hardware Jog Platter + Pitch Bend +/- + Transport Cluster */}
        <div className="deck-platter-zone">
          <JogPlatter deck={deck} store={store} size={166} />

          <div className="nudge-bend-row" role="group" aria-label={`Deck ${deck.id} Pitch Bend`}>
            <button
              type="button"
              className="hw-btn nudge-btn telemetry-num"
              title="Hold to nudge tempo slower (-2.5%)"
              onPointerDown={(e) => {
                safeSetPointerCapture(e.currentTarget, e.pointerId);
                store.nudgeJogPitchBend(deck.id, -2.5);
              }}
              onPointerUp={(e) => {
                safeReleasePointerCapture(e.currentTarget, e.pointerId);
                store.nudgeJogPitchBend(deck.id, 0);
              }}
            >
              − BEND
            </button>
            <button
              type="button"
              className="hw-btn nudge-btn telemetry-num"
              title="Hold to nudge tempo faster (+2.5%)"
              onPointerDown={(e) => {
                safeSetPointerCapture(e.currentTarget, e.pointerId);
                store.nudgeJogPitchBend(deck.id, 2.5);
              }}
              onPointerUp={(e) => {
                safeReleasePointerCapture(e.currentTarget, e.pointerId);
                store.nudgeJogPitchBend(deck.id, 0);
              }}
            >
              + BEND
            </button>
          </div>

          <div className="transport-cluster">
            <div className="transport-primary-pads">
              <button
                type="button"
                className={`tactile-48 tactile-cue ${
                  isCueHolding ? 'is-holding' : 'is-armed'
                }`}
                aria-label={`Deck ${deck.id} Cue`}
                title="CDJ Cue (Hold to preview; Hold Cue + Tap Play to latch; Shift+Cue Stutter; Alt+Cue CUP)"
                onPointerDown={(e) => {
                  safeSetPointerCapture(e.currentTarget, e.pointerId);
                  store.pressCueDown(deck.id, { shift: e.shiftKey, alt: e.altKey });
                }}
                onPointerUp={(e) => {
                  safeReleasePointerCapture(e.currentTarget, e.pointerId);
                  store.releaseCueUp(deck.id);
                }}
              >
                <CueGlyph size={14} />
                <span>CUE</span>
              </button>

              <button
                type="button"
                className={`tactile-48 tactile-play ${isPlaying ? 'is-playing' : ''}`}
                aria-label={`Deck ${deck.id} Play Pause`}
                aria-pressed={deck.transportState === 'PLAYING_LATCHED'}
                title="Play / Pause (Hold Shift to override On-Air Lock)"
                onPointerDown={(e) => {
                  store.pressPlayPause(deck.id, e.shiftKey);
                }}
              >
                {isPlaying ? <PauseGlyph size={14} /> : <PlayGlyph size={14} />}
                <span>PLAY</span>
              </button>
            </div>

            <div className="transport-pills-row">
              <button
                type="button"
                className={`hw-btn ${deck.syncEnabled ? 'is-sync-active' : ''}`}
                aria-pressed={deck.syncEnabled}
                onClick={() => store.toggleDeckSync(deck.id)}
              >
                SYNC
              </button>
              <button
                type="button"
                className={`hw-btn ${deck.isMaster ? 'is-sync-active' : ''}`}
                aria-pressed={deck.isMaster}
                onClick={() => store.setMasterDeck(deck.id)}
              >
                MST
              </button>
              <button
                type="button"
                className={`hw-btn ${
                  deck.keylock
                    ? Math.abs(deck.pitchPctSw) > 8
                      ? 'is-cue-active'
                      : 'is-play-active'
                    : ''
                }`}
                aria-pressed={deck.keylock}
                onClick={() => store.toggleDeckFlag(deck.id, 'keylock')}
              >
                KEY
              </button>
            </div>
          </div>
        </div>

        {/* Right Zone: Loop Bar + Inline Track Scrub + Stem/FX Telemetry + Tactile Pads + Pitch Fader */}
        <div className="deck-perf-pitch-zone">
          <div className="deck-perf-col">
            {/* Compact Loop & Beatjump Strip */}
            <div className="loop-jump-bar">
              <button
                type="button"
                className="hw-btn"
                onClick={() => store.setLoopBoundary(deck.id, 'in')}
              >
                IN
              </button>
              <button
                type="button"
                className="hw-btn"
                onClick={() => store.setLoopBoundary(deck.id, 'out')}
              >
                OUT
              </button>
              <button
                type="button"
                className="hw-btn telemetry-num"
                onClick={() => store.scaleLoop(deck.id, 0.5)}
              >
                ½
              </button>
              <button
                type="button"
                className={`hw-btn telemetry-num ${deck.loopActive ? 'is-play-active' : ''}`}
                onClick={() => store.toggleAutoLoop(deck.id, 4)}
              >
                4
              </button>
              <button
                type="button"
                className="hw-btn telemetry-num"
                onClick={() => store.scaleLoop(deck.id, 2)}
              >
                2x
              </button>
              <button
                type="button"
                className="hw-btn telemetry-num"
                title="Beatjump -4 Beats"
                onClick={() => store.beatJump(deck.id, -4)}
              >
                ◀
              </button>
              <button
                type="button"
                className="hw-btn telemetry-num"
                title="Beatjump +4 Beats"
                onClick={() => store.beatJump(deck.id, 4)}
              >
                ▶
              </button>
            </div>

            {/* Inline Deck Scrub Overview & Stem/FX Status Rack (Reclaims Dead Void) */}
            <div className="deck-inline-rack">
              <div
                className="deck-inline-scrub"
                title="Click to needle-drop (Hold Shift while On-Air)"
                onClick={(e) => {
                  if (!deck.track) return;
                  const rect = e.currentTarget.getBoundingClientRect();
                  const r = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
                  store.seekOverviewNeedleDrop(deck.id, r * deck.track.totalSamples, e.shiftKey);
                }}
              >
                {micro.length > 0 && (
                  <svg
                    className="deck-inline-wave-svg"
                    viewBox="0 0 120 28"
                    preserveAspectRatio="none"
                    aria-hidden="true"
                  >
                    {Array.from({ length: 40 }, (_, idx) => {
                      const low = micro[idx * 3] ?? 0.3;
                      const mid = micro[idx * 3 + 1] ?? 0.25;
                      const high = micro[idx * 3 + 2] ?? 0.2;
                      const hTotal = Math.max(3, Math.round(Math.max(low, mid, high) * 24));
                      const hLow = Math.max(2, Math.round(low * 14));
                      const played = idx / 40 < playRatio;
                      return (
                        <g key={idx} opacity={played ? 0.45 : 0.92}>
                          <rect
                            x={idx * 3 + 0.3}
                            y={14 - hTotal / 2}
                            width="2.2"
                            height={hTotal}
                            fill="var(--wave-mid)"
                          />
                          <rect
                            x={idx * 3 + 0.3}
                            y={14 - hLow / 2}
                            width="2.2"
                            height={hLow}
                            fill="var(--wave-low)"
                          />
                        </g>
                      );
                    })}
                  </svg>
                )}
                {deck.hotCues.map((hc, idx) =>
                  hc !== null ? (
                    <div
                      key={idx}
                      className="overview-cue-flag"
                      style={{ left: `${(hc / totalSamples) * 100}%` }}
                    />
                  ) : null,
                )}
                <div className="overview-playhead" style={{ left: `${playRatio * 100}%` }} />
              </div>

              <div className="deck-quick-perf-row">
                <div className="deck-quick-pills">
                  <button
                    type="button"
                    className={`hw-btn ${deck.slipMode ? 'is-slip-active' : ''}`}
                    aria-pressed={deck.slipMode}
                    title="Slip Mode"
                    onClick={() => store.toggleDeckFlag(deck.id, 'slipMode')}
                  >
                    SLIP
                  </button>
                  <button
                    type="button"
                    className={`hw-btn ${deck.vinylMode ? 'is-cue-active' : ''}`}
                    aria-pressed={deck.vinylMode}
                    title="Vinyl / CDJ Platter Mode"
                    onClick={() => store.toggleDeckFlag(deck.id, 'vinylMode')}
                  >
                    {deck.vinylMode ? 'VINYL' : 'CDJ'}
                  </button>
                  <button
                    type="button"
                    className={`hw-btn ${deck.censorActive ? 'is-slip-active' : ''}`}
                    title="Hold for Censor Reverse"
                    onPointerDown={(e) => {
                      safeSetPointerCapture(e.currentTarget, e.pointerId);
                      store.setCensorActive(deck.id, true);
                    }}
                    onPointerUp={(e) => {
                      safeReleasePointerCapture(e.currentTarget, e.pointerId);
                      store.setCensorActive(deck.id, false);
                    }}
                  >
                    CENSOR
                  </button>
                  <button
                    type="button"
                    className="hw-btn telemetry-num"
                    title="Key Shift -1 Semitone"
                    onClick={() => store.stepKeyShift(deck.id, -1)}
                  >
                    KEY-
                  </button>
                  <button
                    type="button"
                    className="hw-btn telemetry-num"
                    title="Key Shift +1 Semitone"
                    onClick={() => store.stepKeyShift(deck.id, 1)}
                  >
                    KEY+
                  </button>
                </div>
                <span className="deck-fx-readout telemetry-num">
                  ECHO {Math.round(deck.dubEchoSend * 100)}%
                </span>
              </div>
            </div>

            {/* Mode Selector + 4 Tall MPC/CDJ Tactile Performance Pads */}
            <div className="pad-section">
              <div className="pad-mode-tabs" role="tablist" aria-label={`Deck ${deck.id} Pad Modes`}>
                {(
                  [
                    { id: 'stems', label: 'Stems' },
                    { id: 'hot_cue', label: 'Hot Cues' },
                    { id: 'slip_roll', label: 'Loop Roll' },
                  ] as Array<{ id: PadMode; label: string }>
                ).map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    role="tab"
                    aria-selected={deck.padMode === m.id}
                    className={`pad-mode-tab ${deck.padMode === m.id ? 'is-active' : ''}`}
                    onClick={() => store.setDeckPadMode(deck.id, m.id)}
                  >
                    {m.label}
                  </button>
                ))}
              </div>

              <div className="pad-grid-4">
                {deck.padMode === 'stems' &&
                  STEM_ORDER.map((stem) => {
                    const st = deck.stems[stem.id];
                    return (
                      <div
                        key={stem.id}
                        className={`stem-pad-module stem-pad-${stem.id} ${
                          st.muted ? 'is-stem-muted' : ''
                        } ${st.soloed ? 'is-stem-solo' : ''}`}
                      >
                        <button
                          type="button"
                          className="stem-pad-main"
                          aria-pressed={!st.muted}
                          title={`${stem.label} Stem — Click to Mute/Unmute`}
                          onClick={(e) => store.toggleStemMute(deck.id, stem.id, e.shiftKey)}
                        >
                          <span className="stem-geom-badge">{stem.badge}</span>
                          <span className="pad-main-label">{stem.label}</span>
                        </button>
                        <div className="stem-pad-footer">
                          <div className="stem-level-track" aria-hidden="true">
                            <div
                              className="stem-level-fill"
                              style={{ width: st.muted ? '0%' : '100%' }}
                            />
                          </div>
                          <div className="stem-pad-actions">
                            <button
                              type="button"
                              className={`pad-action-btn ${st.muted ? 'is-muted' : ''}`}
                              aria-label={`Mute ${stem.label}`}
                              title={`Mute ${stem.label}`}
                              onClick={() => store.toggleStemMute(deck.id, stem.id, false)}
                            >
                              M
                            </button>
                            <button
                              type="button"
                              className={`pad-action-btn ${st.soloed ? 'is-solo' : ''}`}
                              aria-label={`Solo ${stem.label}`}
                              title={`Solo ${stem.label}`}
                              onClick={() => store.toggleStemMute(deck.id, stem.id, true)}
                            >
                              S
                            </button>
                          </div>
                        </div>
                      </div>
                    );
                  })}

                {deck.padMode === 'hot_cue' &&
                  [0, 1, 2, 3].map((idx) => {
                    const sample = deck.hotCues[idx];
                    return (
                      <div
                        key={idx}
                        className={`stem-pad-module ${sample !== null ? 'is-cue-active' : ''}`}
                      >
                        <button
                          type="button"
                          className="stem-pad-main"
                          onClick={(e) => store.triggerHotCue(deck.id, idx, e.shiftKey)}
                        >
                          <span className="pad-main-label">CUE {idx + 1}</span>
                          <span className="telemetry-num pad-sub-label">
                            {sample !== null && deck.track
                              ? `${(sample / deck.track.sampleRate).toFixed(1)}s`
                              : '—'}
                          </span>
                        </button>
                        <div className="stem-pad-footer">
                          <div className="stem-level-track" aria-hidden="true">
                            <div
                              className="stem-level-fill"
                              style={{ width: sample !== null ? '100%' : '0%' }}
                            />
                          </div>
                          {sample !== null && (
                            <div className="stem-pad-actions">
                              <button
                                type="button"
                                className="pad-action-btn"
                                aria-label={`Clear Cue ${idx + 1}`}
                                title={`Clear Cue ${idx + 1}`}
                                onClick={() => store.triggerHotCue(deck.id, idx, true)}
                              >
                                ×
                              </button>
                            </div>
                          )}
                        </div>
                      </div>
                    );
                  })}

                {(deck.padMode === 'slip_roll' || deck.padMode === 'auto_loop') &&
                  ROLL_SIZES.map((beats) => (
                    <button
                      key={beats}
                      type="button"
                      className={`perf-pad-clean telemetry-num ${
                        deck.slipRollActive ? 'is-slip-active' : ''
                      }`}
                      onPointerDown={(e) => {
                        safeSetPointerCapture(e.currentTarget, e.pointerId);
                        store.setSlipRoll(deck.id, true, beats);
                      }}
                      onPointerUp={(e) => {
                        safeReleasePointerCapture(e.currentTarget, e.pointerId);
                        store.setSlipRoll(deck.id, false);
                      }}
                    >
                      <span className="pad-main-label">
                        {beats < 1 ? `1/${Math.round(1 / beats)}` : `${beats}`}
                      </span>
                      <span className="pad-sub-label">ROLL</span>
                    </button>
                  ))}
              </div>
            </div>
          </div>

          {/* Smooth Vertical Pitch Fader with 3D Metallic Cap & Soft-Takeover Chevron */}
          <div className="pitch-column">
            <span className="pitch-range-label telemetry-num">
              {deck.pitchRangePct === 100 ? 'WIDE' : `±${deck.pitchRangePct}%`}
            </span>

            <div
              className="pitch-track-slot"
              role="slider"
              tabIndex={0}
              aria-label={`Deck ${deck.id} Pitch Fader`}
              aria-valuemin={-deck.pitchRangePct}
              aria-valuemax={deck.pitchRangePct}
              aria-valuenow={deck.pitchPctSw}
              aria-valuetext={`${deck.pitchPctSw >= 0 ? '+' : ''}${deck.pitchPctSw.toFixed(2)}%${
                deck.softTakeoverLocked ? ' (Soft-Takeover Pickup Locked)' : ''
              }`}
              title="Pitch Fader (Double-Click to reset 0.00%)"
              onPointerDown={(e) => {
                safeSetPointerCapture(e.currentTarget, e.pointerId);
                pitchDragRef.current = true;
                updatePitchFromPointer(e.clientY, e.currentTarget.getBoundingClientRect());
              }}
              onPointerMove={(e) => {
                if (!pitchDragRef.current) return;
                updatePitchFromPointer(e.clientY, e.currentTarget.getBoundingClientRect());
              }}
              onPointerUp={(e) => {
                pitchDragRef.current = false;
                safeReleasePointerCapture(e.currentTarget, e.pointerId);
              }}
              onDoubleClick={() => store.moveHardwarePitchFader(deck.id, 0)}
            >
              <div className="pitch-zero-tick" />
              <div className="pitch-sw-bar" style={{ top: `${swTopPct}%` }} />
              <div
                className={`pitch-hw-thumb ${
                  deck.softTakeoverLocked
                    ? 'is-pickup-ghost'
                    : deck.pickupFlashActive
                      ? 'is-pickup-flash'
                      : ''
                }`}
                style={{ top: `${hwTopPct}%` }}
              />
            </div>

            <div className="pitch-readout-row">
              <span className="telemetry-num pitch-readout">
                {deck.pitchPctSw >= 0 ? '+' : ''}
                {deck.pitchPctSw.toFixed(2)}%
              </span>
              {deck.softTakeoverLocked && (
                <span
                  className="pitch-pickup-hint telemetry-num"
                  title="Soft-Takeover Locked: Move fader toward target within 0.15% to pick up"
                >
                  <ChevronGlyph direction={deck.pitchPctSw < deck.pitchPctHw ? 'up' : 'down'} size={10} />
                </span>
              )}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
