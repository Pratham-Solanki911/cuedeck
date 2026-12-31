import React, { useEffect, useState } from 'react';
import { BoothEngineState, BoothStore } from '../engine/boothStore';
import { engineBridge } from '../bridge/engineClient';
import {
  DeckId,
  OverdubInstrument,
  OverdubProgressEvent,
  OverdubRuntimeStatus,
  OverdubSlotTelemetry,
  OverdubStyle,
} from '../bridge/types';
import { CloseGlyph, PlayGlyph } from './Icons';

export interface OverdubRegionRange {
  startSec: number;
  endSec: number;
}

interface OverdubBandmateTrayProps {
  open: boolean;
  deckId: DeckId;
  state: BoothEngineState;
  store: BoothStore;
  region: OverdubRegionRange;
  onRegionChange: (next: OverdubRegionRange) => void;
  onClose: () => void;
  allowDeckSwitch?: boolean;
  onSwitchDeck?: (deckId: DeckId) => void;
}

const INSTRUMENTS: Array<{ id: OverdubInstrument; label: string; cta: string }> = [
  { id: 'electric_guitar', label: 'Electric Guitar', cta: 'Add Guitar to Song' },
  { id: 'drums', label: 'Drum Beat', cta: 'Add Drums to Song' },
  { id: 'guitar_and_drums', label: 'Guitar + Drums', cta: 'Add Guitar & Drums' },
];

const STYLES_BY_INSTRUMENT: Record<
  OverdubInstrument,
  Array<{ id: OverdubStyle; label: string }>
> = {
  electric_guitar: [
    { id: 'match_singer', label: "Match Singer's Voice" },
    { id: 'clean_ambient', label: 'Clean Shimmer' },
    { id: 'blues_crunch', label: 'Warm Blues Crunch' },
    { id: 'rock_lead', label: 'Rock Tube Lead' },
  ],
  drums: [
    { id: 'match_singer', label: "Match Singer's Energy" },
    { id: 'tight_groove', label: 'Tight Pop Groove' },
    { id: 'clean_ambient', label: 'Warm Acoustic Kit' },
    { id: 'rock_lead', label: 'Punchy Rock Beat' },
  ],
  guitar_and_drums: [
    { id: 'match_singer', label: "Match Singer's Voice" },
    { id: 'blues_crunch', label: 'Warm Indie Band' },
    { id: 'rock_lead', label: 'Punchy Rock Band' },
    { id: 'clean_ambient', label: 'Clean Chill Groove' },
  ],
};

function formatSec(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${String(rem).padStart(2, '0')}`;
}

function toTitleCase(raw: string): string {
  return raw
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function formatOverdubDisplayLabel(label: string): string {
  return label
    .replace(/\bsoft intimate\b/gi, 'Soft Intimate')
    .replace(/\bwarm melodic\b/gi, 'Warm Melodic')
    .replace(/\bintense raspy\b/gi, 'Intense Raspy');
}

function humanizeStageMessage(stage: string, pct: number): string {
  const s = stage.toLowerCase();
  const p = Math.max(0, Math.min(100, Math.round(pct)));
  if (s.includes('htdemucs_separate') || s.includes('instant_analyze')) {
    return `Isolating singer's voice (${p}%)...`;
  }
  if (s.includes('analysis_complete')) {
    return `Matched voice & key — composing (${p}%)...`;
  }
  if (s.includes('load_musicgen') || s.includes('text_melody')) {
    return `Writing backing performance (${p}%)...`;
  }
  if (s.includes('decoder_generate') || s.includes('instant_synthesize')) {
    return `Generating guitar & drum notes (${p}%)...`;
  }
  if (s.includes('encodec_decode')) {
    return `Rendering studio audio (${p}%)...`;
  }
  if (s.includes('htdemucs_strip')) {
    return `Blending around the vocals (${p}%)...`;
  }
  if (s === 'complete') {
    return `Ready (${p}%)`;
  }
  if (s === 'installing') {
    return `Installing Neural GPU Pack (${p}%)...`;
  }
  return `Preparing backing audio (${p}%)...`;
}

export const ActiveOverdubRibbons: React.FC<{
  deckId: DeckId;
  overdubs: OverdubSlotTelemetry[];
  store: BoothStore;
}> = ({ deckId, overdubs, store }) => {
  if (!overdubs || overdubs.length === 0) return null;

  return (
    <div className="overdub-ribbons-stack" aria-label="Active Overdub Stems">
      {overdubs.map((od) => {
        const tagClass =
          od.instrument === 'drums'
            ? 'is-drums'
            : od.instrument === 'guitar_and_drums'
              ? 'is-band'
              : 'is-guitar';
        const shortTag =
          od.instrument === 'drums'
            ? 'DRM'
            : od.instrument === 'guitar_and_drums'
              ? 'BND'
              : 'GTR';
        const endSec = od.startSec + od.durationSec;
        const displayLabel = formatOverdubDisplayLabel(od.label);
        const isLive = od.activeNow && !od.muted;
        return (
          <div
            key={`${deckId}-${od.slot}`}
            className={`overdub-ribbon ${isLive ? 'is-live' : ''} ${od.muted ? 'is-muted' : ''}`}
          >
            <div className="overdub-ribbon-left">
              <span className={`overdub-instr-tag telemetry-num ${tagClass}`}>
                {shortTag}
              </span>
              <span className="overdub-ribbon-label" title={displayLabel}>
                {displayLabel}
              </span>
              <span className="telemetry-num overdub-time-range">
                {formatSec(od.startSec)}–{formatSec(endSec)}
              </span>
              {isLive && (
                <span
                  className="hw-pill is-play-active overdub-live-pill"
                  data-active="true"
                >
                  <span className="overdub-live-dot" aria-hidden="true" />
                  <span>LIVE</span>
                </span>
              )}
            </div>

            <div className="overdub-ribbon-controls">
              <button
                type="button"
                className="hw-btn"
                aria-label={`Audition ${displayLabel}`}
                title="Jump 1.5s before overdub and play"
                onClick={() => store.auditionOverdub(deckId, od.startSec)}
              >
                <PlayGlyph size={11} />
                <span>Audition</span>
              </button>

              <label className="overdub-gain-wrap">
                <span className="telemetry-num overdub-gain-pct">
                  {Math.round(od.gain * 100)}%
                </span>
                <input
                  type="range"
                  aria-label={`Level for ${displayLabel}`}
                  className="overdub-gain-slider"
                  min={0}
                  max={150}
                  value={Math.round(od.gain * 100)}
                  onChange={(e) =>
                    store.setDeckOverdubParams(
                      deckId,
                      od.slot,
                      Number(e.target.value) / 100,
                      od.muted,
                    )
                  }
                />
              </label>

              <button
                type="button"
                className={`hw-btn ${od.muted ? 'is-cue-active' : ''}`}
                aria-pressed={od.muted}
                aria-label={`Mute ${displayLabel}`}
                onClick={() =>
                  store.setDeckOverdubParams(deckId, od.slot, od.gain, !od.muted)
                }
              >
                {od.muted ? 'Unmute' : 'Mute'}
              </button>

              <button
                type="button"
                className="hw-btn"
                aria-label={`Remove ${displayLabel}`}
                onClick={() => store.clearDeckOverdub(deckId, od.slot)}
              >
                Remove
              </button>
            </div>
          </div>
        );
      })}
    </div>
  );
};

export const OverdubBandmateTray: React.FC<OverdubBandmateTrayProps> = ({
  open,
  deckId,
  state,
  store,
  region,
  onRegionChange,
  onClose,
  allowDeckSwitch = false,
  onSwitchDeck,
}) => {
  const [instrument, setInstrument] = useState<OverdubInstrument>('electric_guitar');
  const [style, setStyle] = useState<OverdubStyle>('match_singer');
  const [consumerMode, setConsumerMode] = useState<'studio_ai' | 'instant'>('studio_ai');
  const [runtime, setRuntime] = useState<OverdubRuntimeStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [installing, setInstalling] = useState(false);
  const [progress, setProgress] = useState<OverdubProgressEvent | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const deck = state.decks[deckId];
  const track = deck.track;
  const durSec = Math.max(8, track?.durationSeconds ?? 40);
  const sr = Math.max(8000, track?.sampleRate ?? 48000);
  const bpm = Math.max(60, track?.bpm ?? 124);
  const barSec = (60 / bpm) * 4;

  useEffect(() => {
    if (!open) return;
    void engineBridge.getOverdubStatus(false).then(setRuntime);
    return engineBridge.onOverdubProgress((ev) => setProgress(ev));
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const clampRegion = (s: number, e: number): OverdubRegionRange => {
    const startSec = Math.max(0, Math.min(durSec - 4, Number(s.toFixed(1))));
    const endSec = Math.min(durSec, Math.max(startSec + 4, Number(e.toFixed(1))));
    return { startSec, endSec };
  };

  const applyPresetRegion = (preset: '8bars' | '16bars' | 'chorus' | 'minus4' | 'plus4') => {
    const curSec = deck.playheadSample / sr;
    if (preset === '8bars') {
      onRegionChange(clampRegion(curSec, curSec + barSec * 8));
    } else if (preset === '16bars') {
      onRegionChange(clampRegion(curSec, curSec + barSec * 16));
    } else if (preset === 'chorus') {
      const bars = track?.acousticBars ?? [];
      let bestStart = durSec * 0.35;
      if (bars.length > 0) {
        let maxE = -Infinity;
        for (const b of bars) {
          const score = b.vocalPresence * 0.6 + b.percussiveEnergy * 0.4;
          if (score > maxE) {
            maxE = score;
            bestStart = b.startSample / sr;
          }
        }
      }
      onRegionChange(clampRegion(bestStart, bestStart + barSec * 8));
    } else if (preset === 'minus4') {
      onRegionChange(clampRegion(region.startSec - 4, region.endSec - 4));
    } else {
      onRegionChange(clampRegion(region.startSec + 4, region.endSec + 4));
    }
  };

  const activeStyles = STYLES_BY_INSTRUMENT[instrument];
  const ctaLabel =
    INSTRUMENTS.find((i) => i.id === instrument)?.cta ?? 'Add Guitar to Song';

  const handleInstrumentChange = (nextInstr: OverdubInstrument) => {
    setInstrument(nextInstr);
    const valid = STYLES_BY_INSTRUMENT[nextInstr].some((s) => s.id === style);
    if (!valid) {
      setStyle('match_singer');
    }
  };

  const handleInstallPack = async () => {
    setInstalling(true);
    setErrorMsg(null);
    try {
      const res = await engineBridge.installNeuralOverdub();
      if (res.status) setRuntime(res.status);
      if (!res.ok) setErrorMsg(res.message);
    } finally {
      setInstalling(false);
    }
  };

  const handleGenerate = async () => {
    if (!track) return;
    setBusy(true);
    setErrorMsg(null);
    setProgress({
      jobId: 'pending',
      stage: 'preparing',
      pct: 5,
      message: 'Preparing backing audio...',
    });
    const effectiveMode =
      consumerMode === 'instant' ? 'instant_dsp' : state.preferredOverdubMode;
    try {
      const res = await engineBridge.generateOverdub({
        deckId,
        trackId: track.id,
        startSec: region.startSec,
        endSec: region.endSec,
        instrument,
        style,
        vramMode: effectiveMode,
        gain: 0.9,
      });
      if (!res.ok) {
        setErrorMsg(res.error ?? 'Could not add backing track');
        return;
      }
      store.upsertDeckOverdub(deckId, {
        slot: res.slot ?? 0,
        loaded: true,
        label: res.label ?? 'Guitar Layer',
        instrument: res.instrument ?? instrument,
        startSec: res.startSec ?? region.startSec,
        durationSec: res.durationSec ?? region.endSec - region.startSec,
        gain: 0.9,
        muted: false,
        activeNow: false,
        engineUsed: res.engineUsed,
        singerTone: res.singerTone,
        detectedKey: res.detectedKey,
        peakVramMb: res.peakVramMb,
        filePath: res.filePath,
        trackId: track.id,
      });
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="overdub-tray" aria-label="Add Guitar or Drums">
      <div className="overdub-tray-header">
        <div className="hud-left">
          <span className="rotary-label">Add Guitar or Drums</span>
          {allowDeckSwitch && onSwitchDeck && (
            <div className="overdub-seg-group" role="radiogroup" aria-label="Target Deck">
              {(['A', 'B'] as const).map((dk) => (
                <button
                  key={dk}
                  type="button"
                  role="radio"
                  aria-checked={deckId === dk}
                  aria-label={`Target Deck ${dk}`}
                  className={`hw-btn ${deckId === dk ? 'is-play-active' : ''}`}
                  onClick={() => onSwitchDeck(dk)}
                >
                  Deck {dk}
                </button>
              ))}
            </div>
          )}
          <span className="hw-pill automix-status-pill telemetry-num">
            {formatSec(region.startSec)}–{formatSec(region.endSec)} (
            {Math.round(region.endSec - region.startSec)}s)
          </span>
        </div>

        <button
          type="button"
          className="hw-btn"
          aria-label="Close Overdub Tray"
          onClick={onClose}
        >
          <CloseGlyph size={12} />
        </button>
      </div>

      {/* Region Presets */}
      <div className="overdub-control-row">
        <span className="overdub-row-label">Region</span>
        <div className="overdub-seg-group" role="group" aria-label="Region Presets">
          <button
            type="button"
            className="hw-btn"
            aria-label="Select Current 8 Bars"
            onClick={() => applyPresetRegion('8bars')}
          >
            Current 8 Bars
          </button>
          <button
            type="button"
            className="hw-btn"
            aria-label="Select Next 16 Bars"
            onClick={() => applyPresetRegion('16bars')}
          >
            Next 16 Bars
          </button>
          <button
            type="button"
            className="hw-btn"
            aria-label="Select Peak or Chorus"
            onClick={() => applyPresetRegion('chorus')}
          >
            Peak / Chorus
          </button>
          <button
            type="button"
            className="hw-btn"
            aria-label="Shift Region 4 Seconds Earlier"
            onClick={() => applyPresetRegion('minus4')}
          >
            -4s
          </button>
          <button
            type="button"
            className="hw-btn"
            aria-label="Shift Region 4 Seconds Later"
            onClick={() => applyPresetRegion('plus4')}
          >
            +4s
          </button>
        </div>
      </div>

      {/* Instrument Selector */}
      <div className="overdub-control-row">
        <span className="overdub-row-label">Instrument</span>
        <div className="overdub-seg-group" role="radiogroup" aria-label="Overdub Instrument">
          {INSTRUMENTS.map((item) => (
            <button
              key={item.id}
              type="button"
              role="radio"
              aria-checked={instrument === item.id}
              aria-label={item.label}
              className={`hw-btn ${instrument === item.id ? 'is-ghost-active' : ''}`}
              onClick={() => handleInstrumentChange(item.id)}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      {/* Dynamic Instrument-Aware Style Selector */}
      <div className="overdub-control-row">
        <span className="overdub-row-label">Style</span>
        <div className="overdub-seg-group" role="radiogroup" aria-label="Overdub Style">
          {activeStyles.map((item) => (
            <button
              key={item.id}
              type="button"
              role="radio"
              aria-checked={style === item.id}
              aria-label={item.label}
              className={`hw-btn ${style === item.id ? 'is-ghost-active' : ''}`}
              onClick={() => setStyle(item.id)}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      {/* Clean 2-Option Consumer Mode Toggle */}
      <div className="overdub-control-row">
        <span className="overdub-row-label">Mode</span>
        <div className="overdub-seg-group" role="radiogroup" aria-label="Overdub Engine Mode">
          <button
            type="button"
            role="radio"
            aria-checked={consumerMode === 'studio_ai'}
            aria-label="Studio AI"
            className={`hw-btn ${consumerMode === 'studio_ai' ? 'is-play-active' : ''}`}
            onClick={() => setConsumerMode('studio_ai')}
          >
            Studio AI
          </button>
          <button
            type="button"
            role="radio"
            aria-checked={consumerMode === 'instant'}
            aria-label="Instant"
            className={`hw-btn ${consumerMode === 'instant' ? 'is-play-active' : ''}`}
            onClick={() => setConsumerMode('instant')}
          >
            Instant
          </button>
        </div>
      </div>

      {/* Optional On-Demand GPU Pack Installer when Studio AI is chosen without Neural Pack */}
      {consumerMode === 'studio_ai' && runtime && !runtime.neuralReady && (
        <div className="overdub-gpu-banner">
          <div className="overdub-gpu-text">
            <span>Studio AI Pack not installed — Instant mode runs automatically until installed.</span>
            <span className="rotary-val">
              HTDemucs MIT · MusicGen-Melody CC-BY-NC 4.0 downloaded on demand.
            </span>
          </div>
          <button
            type="button"
            className="hw-btn is-cue-active"
            disabled={installing}
            aria-label="Install Neural GPU Pack"
            onClick={() => void handleInstallPack()}
          >
            {installing ? 'Installing Pack...' : 'Install Neural GPU Pack'}
          </button>
        </div>
      )}

      {/* Generate / Humanized Progress Card */}
      {(busy || installing) && progress ? (
        <div className="overdub-progress-card" role="status">
          <div className="automix-card-topline">
            <span className="telemetry-num">
              {humanizeStageMessage(progress.stage, progress.pct)}
            </span>
            <div className="hud-right">
              {progress.singerToneClass && progress.detectedKey && (
                <span className="hw-pill automix-status-pill is-play-active">
                  {toTitleCase(progress.singerToneClass)} · {progress.detectedKey}
                  {progress.detectedBpm ? ` · ${Math.round(progress.detectedBpm)} BPM` : ''}
                </span>
              )}
              <button
                type="button"
                className="hw-btn is-clip-active"
                aria-label="Cancel Overdub Generation"
                onClick={() => void engineBridge.cancelOverdub()}
              >
                Cancel
              </button>
            </div>
          </div>
          <div className="automix-blend-bar" aria-hidden="true">
            <div
              className="automix-blend-fill"
              style={{ width: `${Math.max(4, Math.min(100, progress.pct))}%` }}
            />
          </div>
        </div>
      ) : (
        <div className="overdub-action-footer">
          <span className="rotary-val">
            {consumerMode === 'instant'
              ? 'Instant Synth: matches song key and vocal pauses in under 1 second.'
              : runtime?.neuralReady
                ? 'Studio AI: matches the singer’s voice, key, and rhythm.'
                : 'Auto-fallback: uses Instant Synth until Neural GPU Pack is installed.'}
          </span>
          <button
            type="button"
            className="hw-btn overdub-primary-cta"
            disabled={!track || busy}
            aria-label={ctaLabel}
            onClick={() => void handleGenerate()}
          >
            {ctaLabel}
          </button>
        </div>
      )}

      {errorMsg && (
        <div className="automix-prompt-notice overdub-error-bar" role="alert">
          <span>{errorMsg}</span>
        </div>
      )}
    </section>
  );
};
