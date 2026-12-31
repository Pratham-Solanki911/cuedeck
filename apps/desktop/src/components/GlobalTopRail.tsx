import React from 'react';
import { BoothEngineState, BoothStore } from '../engine/boothStore';
import { MixVibeId, ViewId } from '../bridge/types';
import { CommandGlyph, GearGlyph, LockGlyph, PlusGlyph, RecordDotGlyph } from './Icons';

interface GlobalTopRailProps {
  state: BoothEngineState;
  store: BoothStore;
  onAddMusic?: () => void;
}

const WORKSPACE_TABS: Array<{ id: ViewId; label: string }> = [
  { id: 'automix', label: 'AutoMix' },
  { id: 'F1', label: 'Library' },
  { id: 'F3', label: 'Studio' },
  { id: 'F2', label: 'Pro Decks' },
];

const VIBE_LABELS: Record<MixVibeId, string> = {
  smooth_blend: 'Smooth Blend',
  party_drop: 'Party Drop',
  vocal_mashup: 'Vocal Mashup',
  chill_radio: 'Chill Radio',
};

function formatRecTimer(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

export const GlobalTopRail: React.FC<GlobalTopRailProps> = ({ state, store, onAddMusic }) => {
  const leftLevel = Math.max(state.decks.A.peakMeterL, state.decks.B.peakMeterL);
  const rightLevel = Math.max(state.decks.A.peakMeterR, state.decks.B.peakMeterR);
  const ghostStaged = state.ghostTransition.status !== 'NONE';
  const isProDecks = state.activeView === 'F2';
  const am = state.autoMix;

  return (
    <header className="global-rail" role="banner">
      {/* Left: CueDeck Brand Mark + 4 Progressive Workspace Tabs + Pro Decks 2D/4D */}
      <div className="rail-zone rail-zone-left">
        <div className="rail-brand-lockup" title="CueDeck — AI AutoMix & Audio Studio">
          <img
            src="./brand/cuedeck-mark.svg"
            width={18}
            height={18}
            alt=""
            className="rail-brand-mark"
          />
          <span className="rail-brand-name">CueDeck</span>
        </div>

        <nav className="rail-tabs" role="tablist" aria-label="Workspace Views">
          {WORKSPACE_TABS.map((tab) => {
            const active = state.activeView === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={active}
                className="view-tab"
                onClick={() => store.setView(tab.id)}
              >
                <span className="tab-label-lock" data-label={tab.label}>
                  <span>{tab.label}</span>
                </span>
              </button>
            );
          })}
        </nav>

        {isProDecks && (
          <div className="rail-deck-layout-switch" role="group" aria-label="Deck Layout Mode">
            <button
              type="button"
              className={`rail-layout-seg telemetry-num ${!state.fourDeckMode ? 'is-active' : ''}`}
              aria-pressed={!state.fourDeckMode}
              title="2-Deck Performance Layout (Shift+F2)"
              onClick={() => {
                if (state.fourDeckMode) store.toggleFourDeckMode();
              }}
            >
              2D
            </button>
            <button
              type="button"
              className={`rail-layout-seg telemetry-num ${state.fourDeckMode ? 'is-active' : ''}`}
              aria-pressed={state.fourDeckMode}
              title="4-Deck Club Layout (Shift+F2)"
              onClick={() => {
                if (!state.fourDeckMode) store.toggleFourDeckMode();
              }}
            >
              4D
            </button>
          </div>
        )}
      </div>

      {/* Center: Pro Tempo/REC in Pro Decks, Calm Vibe Status in Consumer Tabs */}
      <div className="rail-zone rail-zone-center">
        {isProDecks ? (
          <>
            <div className="hw-pill rail-bpm-pill" title="Master Tempo Clock">
              <span className="telemetry-num">{state.masterBpm.toFixed(2)} BPM</span>
            </div>

            <button
              type="button"
              className={`hw-btn rail-q-btn ${state.globalQuantize ? 'is-q-armed' : ''}`}
              aria-pressed={state.globalQuantize}
              title="Toggle Beat Quantize (Shift+Q)"
              onClick={() => store.toggleGlobalQuantize()}
            >
              <span className={`q-led-dot ${state.globalQuantize ? 'is-on' : ''}`} aria-hidden="true" />
              <span className="telemetry-num">Q</span>
            </button>

            <button
              type="button"
              className={`hw-btn rail-rec-btn ${state.recordingActive ? 'is-clip-active' : ''}`}
              aria-pressed={state.recordingActive}
              title={
                state.lastRecordingNotice ??
                'Record Live Mix to Stereo WAV (Ctrl+R)'
              }
              onClick={() => store.toggleRecording()}
            >
              <RecordDotGlyph active={state.recordingActive} size={10} />
              <span>REC</span>
              {state.recordingActive && (
                <span className="telemetry-num">{formatRecTimer(state.recordingElapsedSec)}</span>
              )}
            </button>
          </>
        ) : (
          <div
            className={`hw-pill rail-vibe-pill ${
              am.runState === 'transitioning' ? 'is-ghost-active' : ''
            }`}
          >
            <span className="rail-divider-span">
              {am.runState === 'transitioning'
                ? `Mixing Now · ${Math.round(am.transitionProgress * 100)}%`
                : VIBE_LABELS[am.vibe]}
            </span>
            <span className="telemetry-num">
              {Math.round(state.masterBpm)} BPM
            </span>
          </div>
        )}
      </div>

      {/* Right: Pro Metering + LOCK in Pro Decks; + Add Music, AI & Preferences everywhere */}
      <div className="rail-zone rail-zone-right">
        {!isProDecks && onAddMusic && (
          <button
            type="button"
            className="hw-btn"
            title="Add songs from your computer (Ctrl+O)"
            onClick={onAddMusic}
          >
            <PlusGlyph size={12} />
            <span>Add Music</span>
          </button>
        )}

        {isProDecks && (
          <button
            type="button"
            className={`hw-btn rail-meter-pill ${
              state.masterDrawerOpen ? 'is-play-active' : ''
            }`}
            aria-expanded={state.masterDrawerOpen}
            title="Toggle Master & Metering Drawer (F4)"
            onClick={() => store.toggleMasterDrawer()}
          >
            <span className="mini-stereo-bars" aria-hidden="true">
              <span className="mini-bar-track">
                <span
                  className="mini-bar-fill"
                  style={{ width: `${Math.min(100, Math.round(leftLevel * 100))}%` }}
                />
              </span>
              <span className="mini-bar-track">
                <span
                  className="mini-bar-fill"
                  style={{ width: `${Math.min(100, Math.round(rightLevel * 100))}%` }}
                />
              </span>
            </span>
            <span className="telemetry-num rail-divider-span">
              {state.masterLufsIntegrated.toFixed(1)} LUFS
            </span>
            <span className="telemetry-num">{state.masterDbtp.toFixed(1)} dBTP</span>
          </button>
        )}

        <button
          type="button"
          className={`hw-btn rail-ai-btn ${
            ghostStaged || state.aiSpotlightOpen ? 'is-ghost-active' : ''
          }`}
          aria-expanded={state.aiSpotlightOpen}
          title="Open AI Mix Assistant (\ or Ctrl+K)"
          onClick={() => store.toggleAiSpotlight(true)}
        >
          <CommandGlyph size={12} />
          <span>AI</span>
          {ghostStaged && <span className="ai-staged-dot" aria-label="Ghost Transition Staged" />}
        </button>

        {state.manualOverrideActive && (
          <button
            type="button"
            className="hw-btn is-clip-active"
            title="Manual Override Active — Click to clear panic state"
            onClick={() => store.clearManualOverride()}
          >
            MANUAL OVERRIDE
          </button>
        )}

        {isProDecks && (
          <button
            type="button"
            className={`hw-btn rail-lock-btn ${state.onAirLockEnabled ? 'is-lock-armed' : ''}`}
            aria-pressed={state.onAirLockEnabled}
            aria-label="On-Air Deck Lock"
            title="On-Air Deck Lock (Optional gig guard — Hold Shift to stop/load playing decks)"
            onClick={() => store.toggleOnAirLock()}
          >
            <LockGlyph size={12} />
            <span className="rail-lock-label">LOCK</span>
          </button>
        )}

        <button
          type="button"
          className={`hw-btn rail-icon-btn ${state.preferencesOpen ? 'is-cue-active' : ''}`}
          aria-label="Preferences"
          aria-expanded={state.preferencesOpen}
          title="Preferences (Ctrl+,)"
          onClick={() => store.openPreferences()}
        >
          <GearGlyph size={14} />
        </button>
      </div>
    </header>
  );
};
