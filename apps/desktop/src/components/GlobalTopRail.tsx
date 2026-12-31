import React from 'react';
import { BoothEngineState, BoothStore } from '../engine/boothStore';
import { ViewId } from '../bridge/types';
import { CommandGlyph, GearGlyph, LockGlyph, RecordDotGlyph } from './Icons';

interface GlobalTopRailProps {
  state: BoothEngineState;
  store: BoothStore;
}

const WORKSPACE_TABS: Array<{ id: ViewId; label: string }> = [
  { id: 'F2', label: 'Perform' },
  { id: 'F1', label: 'Library' },
  { id: 'F3', label: 'Arrange' },
];

function formatRecTimer(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

export const GlobalTopRail: React.FC<GlobalTopRailProps> = ({ state, store }) => {
  const leftLevel = Math.max(state.decks.A.peakMeterL, state.decks.B.peakMeterL);
  const rightLevel = Math.max(state.decks.A.peakMeterR, state.decks.B.peakMeterR);
  const ghostStaged = state.ghostTransition.status !== 'NONE';

  return (
    <header className="global-rail" role="banner">
      {/* Cluster 1 (Left): CueDeck Brand Mark + Pure 3-Workspace Switcher + 2D|4D Segment */}
      <div className="rail-zone rail-zone-left">
        <div className="rail-brand-lockup" title="CueDeck — Real-Time Audio Mixing Workstation">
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

        {state.activeView === 'F2' && (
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

      {/* Cluster 2 (Center): Master Tempo + Restrained Quantize + Live Mix Recorder */}
      <div className="rail-zone rail-zone-center">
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
      </div>

      {/* Cluster 3–5 (Right): Live Headroom Pill | AI | Deck Lock | Preferences Cog */}
      <div className="rail-zone rail-zone-right">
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

        <button
          type="button"
          className={`hw-btn rail-ai-btn ${
            ghostStaged || state.aiSpotlightOpen ? 'is-ghost-active' : ''
          }`}
          aria-expanded={state.aiSpotlightOpen}
          title="Open AI Command Spotlight (\ or Ctrl+K)"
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

        <button
          type="button"
          className={`hw-btn rail-lock-btn ${state.onAirLockEnabled ? 'is-lock-armed' : ''}`}
          aria-pressed={state.onAirLockEnabled}
          aria-label="On-Air Deck Lock"
          title="On-Air Deck Lock (Hold Shift to cue/load playing decks >5% audible)"
          onClick={() => store.toggleOnAirLock()}
        >
          <LockGlyph size={12} />
          <span className="rail-lock-label">LOCK</span>
        </button>

        <button
          type="button"
          className={`hw-btn rail-icon-btn ${state.preferencesOpen ? 'is-cue-active' : ''}`}
          aria-label="Preferences"
          aria-expanded={state.preferencesOpen}
          title="Preferences & MCP Bridge (Ctrl+,)"
          onClick={() => store.openPreferences()}
        >
          <GearGlyph size={14} />
        </button>
      </div>
    </header>
  );
};
