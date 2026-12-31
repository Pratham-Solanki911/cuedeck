import React, { useRef } from 'react';
import { BoothEngineState, BoothStore, DeckState } from '../engine/boothStore';
import {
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
import { CrossfaderCurve, DeckId } from '../bridge/types';
import { safeReleasePointerCapture, safeSetPointerCapture } from '../utils/pointerCapture';
import { HeadphoneGlyph, SlidersGlyph } from './Icons';
import { RotaryKnob } from './RotaryKnob';
import { StudioPopoverPortal } from './StudioPopoverPortal';

interface CenterMixerProps {
  state: BoothEngineState;
  store: BoothStore;
}

const LED_SEGMENT_COUNT = 18;
const DB_LADDER_TICKS = ['+6', '0', '-6', '-12', '-24', '-∞'];

const CROSSFADER_CURVES: Array<{ id: CrossfaderCurve; label: string }> = [
  { id: 'scratch_1mm', label: 'Scratch 1mm' },
  { id: 'linear', label: 'Linear' },
  { id: 'const_3db', label: 'Const -3dB' },
  { id: 'smooth_4_5db', label: 'Smooth -4.5dB' },
];

function getDeckLaneOverrideFlags(
  deckId: DeckId,
  mask: number,
  showOverrides: boolean,
): { high: boolean; mid: boolean; low: boolean; filter: boolean; fader: boolean } {
  if (!showOverrides) {
    return { high: false, mid: false, low: false, filter: false, fader: false };
  }
  if (deckId === 'A') {
    return {
      high: (mask & OVERRIDE_LANE_DECK_A_HIGH) !== 0,
      mid: (mask & OVERRIDE_LANE_DECK_A_MID) !== 0,
      low: (mask & OVERRIDE_LANE_DECK_A_LOW) !== 0,
      filter: (mask & OVERRIDE_LANE_DECK_A_FILTER) !== 0,
      fader: (mask & OVERRIDE_LANE_DECK_A_FADER) !== 0,
    };
  }
  if (deckId === 'B') {
    return {
      high: (mask & OVERRIDE_LANE_DECK_B_HIGH) !== 0,
      mid: (mask & OVERRIDE_LANE_DECK_B_MID) !== 0,
      low: (mask & OVERRIDE_LANE_DECK_B_LOW) !== 0,
      filter: (mask & OVERRIDE_LANE_DECK_B_FILTER) !== 0,
      fader: (mask & OVERRIDE_LANE_DECK_B_FADER) !== 0,
    };
  }
  return { high: false, mid: false, low: false, filter: false, fader: false };
}

const ChannelStrip: React.FC<{
  deck: DeckState;
  store: BoothStore;
  fourDeckMode: boolean;
  isFocusChannel: boolean;
  ghostTargetFader: number | null;
  overrideFlags: { high: boolean; mid: boolean; low: boolean; filter: boolean; fader: boolean };
}> = ({
  deck,
  store,
  fourDeckMode,
  isFocusChannel,
  ghostTargetFader,
  overrideFlags,
}) => {
  const faderDragRef = useRef<boolean>(false);
  const knobSize = fourDeckMode ? 32 : 40;
  const anyChannelManual =
    overrideFlags.high ||
    overrideFlags.mid ||
    overrideFlags.low ||
    overrideFlags.filter ||
    overrideFlags.fader;

  const updateFaderFromPointer = (clientY: number, rect: DOMRect) => {
    const norm = 1 - Math.max(0, Math.min(1, (clientY - rect.top) / Math.max(1, rect.height)));
    store.setDeckMixerParam(deck.id, 'channelFader', Number(norm.toFixed(3)));
  };

  const renderMeterColumn = (level: number) => {
    const litCount = Math.round(Math.min(1, Math.max(0, level)) * LED_SEGMENT_COUNT);
    return (
      <div className="led-col" aria-hidden="true">
        {Array.from({ length: LED_SEGMENT_COUNT }, (_, idx) => {
          const isLit = idx < litCount;
          const segClass = !isLit
            ? ''
            : idx >= 16
              ? 'lit-clip'
              : idx >= 12
                ? 'lit-headroom'
                : 'lit-nominal';
          return <div key={idx} className={`led-seg ${segClass}`} />;
        })}
      </div>
    );
  };

  return (
    <div
      className={`mixer-strip ${fourDeckMode ? 'is-4deck' : ''} ${
        isFocusChannel ? 'is-focus-channel' : ''
      }`}
      aria-label={`Channel ${deck.id} Mixer Strip`}
    >
      <div className="mixer-strip-header">
        <span className="rotary-label">CH {deck.id}</span>
        {anyChannelManual && (
          <span className="man-override-badge" title={`Channel ${deck.id} Manual Override Active`}>
            {fourDeckMode ? 'MAN' : 'MANUAL'}
          </span>
        )}
      </div>

      {/* Sculpted Rotary EQ + Trim + Filter + Dub Echo */}
      <div className={`mixer-knob-stack ${fourDeckMode ? 'is-4deck' : ''}`}>
        <RotaryKnob
          label="TRIM"
          value={deck.trimDb}
          min={-12}
          max={12}
          defaultValue={0}
          size={knobSize}
          compact={fourDeckMode}
          onChange={(v) => store.setDeckMixerParam(deck.id, 'trimDb', v)}
        />

        <RotaryKnob
          label="HI"
          value={deck.eqHighDb}
          min={-26}
          max={6}
          defaultValue={0}
          size={knobSize}
          compact={fourDeckMode}
          killActive={deck.killHigh}
          manualOverride={overrideFlags.high}
          onToggleKill={() => store.toggleEqKill(deck.id, 'killHigh')}
          onChange={(v) => store.setDeckMixerParam(deck.id, 'eqHighDb', v)}
        />

        <RotaryKnob
          label="MID"
          value={deck.eqMidDb}
          min={-26}
          max={6}
          defaultValue={0}
          size={knobSize}
          compact={fourDeckMode}
          killActive={deck.killMid}
          manualOverride={overrideFlags.mid}
          onToggleKill={() => store.toggleEqKill(deck.id, 'killMid')}
          onChange={(v) => store.setDeckMixerParam(deck.id, 'eqMidDb', v)}
        />

        <RotaryKnob
          label="LOW"
          value={deck.eqLowDb}
          min={-26}
          max={6}
          defaultValue={0}
          size={knobSize}
          compact={fourDeckMode}
          killActive={deck.killLow}
          manualOverride={overrideFlags.low}
          onToggleKill={() => store.toggleEqKill(deck.id, 'killLow')}
          onChange={(v) => store.setDeckMixerParam(deck.id, 'eqLowDb', v)}
        />

        <RotaryKnob
          label="FLTR"
          value={deck.filterBipolar}
          min={-1}
          max={1}
          defaultValue={0}
          size={knobSize}
          compact={fourDeckMode}
          manualOverride={overrideFlags.filter}
          accentColor="var(--accent-sync)"
          formatValue={(v) =>
            Math.abs(v) < 0.04
              ? 'OFF'
              : v < 0
                ? `HP${Math.round(Math.abs(v) * 99)}`
                : `LP${Math.round(v * 99)}`
          }
          onChange={(v) => store.setDeckMixerParam(deck.id, 'filterBipolar', v)}
        />

        <RotaryKnob
          label="ECHO"
          value={deck.dubEchoSend}
          min={0}
          max={1}
          defaultValue={0}
          bipolar={false}
          size={knobSize}
          compact={fourDeckMode}
          accentColor="var(--accent-ai-ghost)"
          formatValue={(v) => `${Math.round(v * 100)}%`}
          onChange={(v) => store.setDeckMixerParam(deck.id, 'dubEchoSend', v)}
        />
      </div>

      <button
        type="button"
        className={`hw-btn pfl-cue-btn ${deck.pflCue ? 'is-cue-active' : ''}`}
        aria-pressed={deck.pflCue}
        aria-label={`Channel ${deck.id} Headphone PFL`}
        onClick={() => store.toggleDeckFlag(deck.id, 'pflCue')}
      >
        <HeadphoneGlyph size={11} />
        <span>CUE</span>
      </button>

      {/* Tall Smooth Channel Fader + Calibrated dB Ladder + 18-Segment Stereo LED Meter */}
      <div className="fader-meter-bay">
        <div
          className={`channel-fader-slot ${overrideFlags.fader ? 'is-manual-latched' : ''}`}
          role="slider"
          tabIndex={0}
          aria-label={`Channel ${deck.id} Volume Fader`}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(deck.channelFader * 100)}
          aria-valuetext={`${Math.round(deck.channelFader * 100)}%${
            overrideFlags.fader ? ' (Manual Override)' : ''
          }`}
          onPointerDown={(e) => {
            safeSetPointerCapture(e.currentTarget, e.pointerId);
            faderDragRef.current = true;
            updateFaderFromPointer(e.clientY, e.currentTarget.getBoundingClientRect());
          }}
          onPointerMove={(e) => {
            if (!faderDragRef.current) return;
            updateFaderFromPointer(e.clientY, e.currentTarget.getBoundingClientRect());
          }}
          onPointerUp={(e) => {
            faderDragRef.current = false;
            safeReleasePointerCapture(e.currentTarget, e.pointerId);
          }}
        >
          <div className="fader-rail-line" />
          {ghostTargetFader !== null && !overrideFlags.fader && (
            <div
              className="channel-ghost-cap"
              style={{ top: `${(1 - ghostTargetFader) * 100}%` }}
              title="Staged Ghost-Fader Target"
            />
          )}
          <div
            className="channel-fader-cap"
            style={{ top: `${(1 - deck.channelFader) * 100}%` }}
          />
        </div>

        {!fourDeckMode && (
          <div className="db-ladder-ticks telemetry-num" aria-hidden="true">
            {DB_LADDER_TICKS.map((t) => (
              <span key={t}>{t}</span>
            ))}
          </div>
        )}

        <div className="led-meter-pair">
          <button
            type="button"
            className={`clip-latch-cap ${deck.clipLatched ? 'is-clipped' : ''}`}
            aria-label={`Channel ${deck.id} Clip Indicator — Click to clear`}
            title={deck.clipLatched ? 'Over 0.0 dBFS Clip Latched (Click to clear)' : 'Headroom OK'}
            onClick={() => store.clearDeckClipLatch(deck.id)}
          />
          <div className="led-columns">
            {renderMeterColumn(deck.peakMeterL)}
            {renderMeterColumn(deck.peakMeterR)}
          </div>
        </div>
      </div>
    </div>
  );
};

export const CenterMixer: React.FC<CenterMixerProps> = ({ state, store }) => {
  const xfaderDragRef = useRef<boolean>(false);
  const mixerRef = useRef<HTMLElement | null>(null);
  const setupBtnRef = useRef<HTMLButtonElement | null>(null);
  const setupOpen = state.activePopover === 'mixer_setup';

  const leftId: DeckId = state.leftFocusDeck;
  const rightId: DeckId = state.rightFocusDeck;

  const channelOrder: DeckId[] = state.fourDeckMode
    ? ['C', 'A', 'B', 'D']
    : [leftId, rightId];

  const ghostActive = state.ghostTransition.status !== 'NONE';
  const showOverrides = ghostActive || state.manualOverrideActive;
  const mask = state.ghostTransition.humanOverrideMask;
  const xfaderManual = showOverrides && (mask & OVERRIDE_LANE_CROSSFADER) !== 0;

  const updateCrossfaderFromPointer = (clientX: number, rect: DOMRect) => {
    const norm = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    store.setCrossfader(Number((norm * 2 - 1).toFixed(3)));
  };

  const xfaderLeftPct = ((state.crossfader + 1) * 0.5) * 100;
  const cueMixLabel =
    state.cueMixBlend <= 0.05
      ? 'CUE'
      : state.cueMixBlend >= 0.95
        ? 'MST'
        : `${Math.round((1 - state.cueMixBlend) * 100)}/${Math.round(state.cueMixBlend * 100)}`;

  return (
    <aside
      ref={mixerRef}
      className={`center-mixer ${state.fourDeckMode ? 'is-4deck' : ''}`}
      aria-label={state.fourDeckMode ? '4-Channel Club Center Mixer' : 'Center Mixer'}
    >
      <div className={`mixer-channels-grid ${state.fourDeckMode ? 'is-4deck' : ''}`}>
        {channelOrder.map((chId) => {
          const ghostTarget =
            !ghostActive
              ? null
              : chId === 'A'
                ? 0.0
                : chId === 'B'
                  ? 1.0
                  : null;
          const isFocus = chId === leftId || chId === rightId;
          return (
            <ChannelStrip
              key={chId}
              deck={state.decks[chId]}
              store={store}
              fourDeckMode={state.fourDeckMode}
              isFocusChannel={isFocus}
              ghostTargetFader={ghostTarget}
              overrideFlags={getDeckLaneOverrideFlags(chId, mask, showOverrides)}
            />
          );
        })}
      </div>

      {/* Crossfader Deck + Portaled Mixer Setup (SlidersGlyph) */}
      <div className="mixer-footer">
        <div className="crossfader-row">
          <div
            className={`crossfader-slot ${xfaderManual ? 'is-manual-latched' : ''}`}
            role="slider"
            tabIndex={0}
            aria-label="Crossfader"
            aria-valuemin={-100}
            aria-valuemax={100}
            aria-valuenow={Math.round(state.crossfader * 100)}
            aria-valuetext={`${Math.round(state.crossfader * 100)}%${
              state.hamsterReverse ? ' (Hamster Reverse)' : ''
            }`}
            title="Crossfader (Double-Click to center)"
            onPointerDown={(e) => {
              safeSetPointerCapture(e.currentTarget, e.pointerId);
              xfaderDragRef.current = true;
              updateCrossfaderFromPointer(e.clientX, e.currentTarget.getBoundingClientRect());
            }}
            onPointerMove={(e) => {
              if (!xfaderDragRef.current) return;
              updateCrossfaderFromPointer(e.clientX, e.currentTarget.getBoundingClientRect());
            }}
            onPointerUp={(e) => {
              xfaderDragRef.current = false;
              safeReleasePointerCapture(e.currentTarget, e.pointerId);
            }}
            onDoubleClick={() => store.setCrossfader(0)}
          >
            <div className="crossfader-center-tick" />
            <div className="crossfader-cap" style={{ left: `${xfaderLeftPct}%` }} />
          </div>

          <button
            ref={setupBtnRef}
            type="button"
            className={`hw-btn mixer-setup-btn ${setupOpen ? 'is-cue-active' : ''}`}
            aria-label="Mixer Setup"
            aria-expanded={setupOpen}
            title="Mixer Setup (Crossfader Curve, Hamster, Master Trim, Cue/Mix, Split-Cue)"
            onClick={() =>
              store.setActivePopover(setupOpen ? 'none' : 'mixer_setup')
            }
          >
            <SlidersGlyph size={13} />
          </button>

          <StudioPopoverPortal
            open={setupOpen}
            anchorEl={setupBtnRef.current}
            centerWithinEl={mixerRef.current}
            onClose={() => store.closeActivePopover()}
            preferredAlign="left"
            preferredVertical="up"
            width={248}
            ariaLabel="Mixer Setup Popover"
          >
            <div className="popover-section">
              <span className="popover-label">Crossfader Curve</span>
              <div className="popover-btn-grid">
                {CROSSFADER_CURVES.map((c) => (
                  <button
                    key={c.id}
                    type="button"
                    className={`hw-btn ${
                      state.crossfaderCurve === c.id ? 'is-cue-active' : ''
                    }`}
                    onClick={() => store.setCrossfaderCurve(c.id)}
                  >
                    {c.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="popover-section">
              <div className="popover-knobs-row">
                <div className="popover-knob-readout">
                  <RotaryKnob
                    label="MASTER"
                    value={state.masterLevelDb}
                    min={-24}
                    max={6}
                    defaultValue={0}
                    size={40}
                    onChange={(v) => store.setMasterLevelDb(v)}
                  />
                  <span className="telemetry-num rotary-val">
                    {state.masterLevelDb >= 0 ? '+' : ''}
                    {state.masterLevelDb.toFixed(1)} dB
                  </span>
                </div>

                <div className="popover-knob-readout">
                  <RotaryKnob
                    label="CUE MIX"
                    value={state.cueMixBlend}
                    min={0}
                    max={1}
                    defaultValue={0.5}
                    bipolar={false}
                    size={40}
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => store.setCueMixBlend(v)}
                  />
                  <span className="telemetry-num rotary-val">{cueMixLabel}</span>
                </div>
              </div>
            </div>

            <div className="popover-section">
              <div className="popover-btn-row">
                <button
                  type="button"
                  className={`hw-btn ${state.hamsterReverse ? 'is-slip-active' : ''}`}
                  aria-pressed={state.hamsterReverse}
                  onClick={() => store.toggleHamsterReverse()}
                >
                  Hamster Reverse
                </button>
                <button
                  type="button"
                  className={`hw-btn ${state.splitCueMono ? 'is-cue-active' : ''}`}
                  aria-pressed={state.splitCueMono}
                  onClick={() => store.toggleSplitCueMono()}
                >
                  Split-Cue Mono
                </button>
              </div>
              <div className="popover-btn-row">
                <button
                  type="button"
                  className={`hw-btn ${state.autoCarve.enabled ? 'is-ghost-active' : ''}`}
                  aria-pressed={state.autoCarve.enabled}
                  onClick={() => store.setAutoCarve(!state.autoCarve.enabled)}
                >
                  AI Auto-Carve {state.autoCarve.enabled ? 'ON' : 'OFF'}
                </button>
              </div>
            </div>
          </StudioPopoverPortal>
        </div>
      </div>
    </aside>
  );
};
