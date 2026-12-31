import React, { useEffect, useMemo, useState } from 'react';
import { BoothEngineState, BoothStore } from '../engine/boothStore';
import { engineBridge } from '../bridge/engineClient';
import {
  DeckId,
  OverdubInstrument,
  OverdubProgressEvent,
  OverdubRuntimeStatus,
  OverdubSlotTelemetry,
  OverdubSourceMode,
  OverdubStemType,
  OverdubStyle,
} from '../bridge/types';
import { CloseGlyph, PlayGlyph } from './Icons';

export interface OverdubRegionRange {
  startSec: number;
  endSec: number;
}

interface DonorSongSelection {
  filePath: string;
  title: string;
  durationSec: number;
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

const INSTRUMENTS: Array<{
  id: 'electric_guitar' | 'drums' | 'guitar_and_drums';
  label: string;
  cta: string;
}> = [
  { id: 'electric_guitar', label: 'Electric Guitar', cta: 'Add Guitar to Song' },
  { id: 'drums', label: 'Drum Beat', cta: 'Add Drums to Song' },
  { id: 'guitar_and_drums', label: 'Guitar + Drums', cta: 'Add Guitar & Drums' },
];

const STEM_TYPES: Array<{ id: OverdubStemType; label: string }> = [
  { id: 'other', label: 'Melody / Violin' },
  { id: 'vocals', label: 'Vocals' },
  { id: 'drums', label: 'Drum Groove' },
  { id: 'bass', label: 'Bassline' },
];

const STYLES_BY_INSTRUMENT: Record<
  'electric_guitar' | 'drums' | 'guitar_and_drums',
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

function parseTimeToSec(raw: string): number | null {
  const t = raw.trim();
  if (!t) return null;
  const mmss = /^(\d+):(\d{1,2})$/.exec(t);
  if (mmss) {
    return parseInt(mmss[1], 10) * 60 + Math.min(59, parseInt(mmss[2], 10));
  }
  const num = Number(t);
  return Number.isFinite(num) && num >= 0 ? num : null;
}

function formatTrackTitle(raw: string): string {
  const cleaned = raw.replace(/[_-]+/g, ' ').replace(/\s+/g, ' ').trim();
  if (!cleaned) return 'Song';
  return cleaned
    .split(' ')
    .map((w) => (w.length > 0 ? w[0].toUpperCase() + w.slice(1) : w))
    .join(' ');
}

function toTitleCase(raw: string): string {
  return raw
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function formatOverdubDisplayLabel(label: string): string {
  return label
    .replace(/\bElectric Guitar\b/g, 'Guitar')
    .replace(/\bDrum Beat\b/g, 'Drums')
    .replace(/\bMelody Stem\b/g, 'Melody')
    .replace(/\bminor\b/gi, 'min')
    .replace(/\bmajor\b/gi, 'maj')
    .replace(/\bsoft intimate\b/gi, 'Soft Intimate')
    .replace(/\bwarm melodic\b/gi, 'Warm Melodic')
    .replace(/\bintense raspy\b/gi, 'Intense Raspy');
}

function humanizeStageMessage(stage: string, pct: number): string {
  const s = stage.toLowerCase();
  const p = Math.max(0, Math.min(100, Math.round(pct)));
  if (s.includes('target_analyze')) {
    return `Analyzing target song key & vocals (${p}%)...`;
  }
  if (s.includes('donor_extract')) {
    return `Isolating stem from donor song (${p}%)...`;
  }
  if (s.includes('pitch_time_shape')) {
    return `Matching key & tempo (${p}%)...`;
  }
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

function computeEndingClimaxRange(donorDur: number): OverdubRegionRange {
  const dur = Math.max(8, donorDur);
  const s = Math.max(0, Math.round(dur * 0.82));
  const e = Math.min(dur, Math.max(s + 4, Math.round(dur * 0.95)));
  return { startSec: s, endSec: Math.min(dur, Math.min(s + 24, e)) };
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
        const isStem = od.instrument.startsWith('stem_');
        const tagClass = isStem
          ? 'is-stem'
          : od.instrument === 'drums'
            ? 'is-drums'
            : od.instrument === 'guitar_and_drums'
              ? 'is-band'
              : 'is-guitar';
        const shortTag = isStem
          ? 'STM'
          : od.instrument === 'drums'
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
  const [sourceMode, setSourceMode] = useState<OverdubSourceMode>('generate');
  const [instrument, setInstrument] = useState<
    'electric_guitar' | 'drums' | 'guitar_and_drums'
  >('electric_guitar');
  const [style, setStyle] = useState<OverdubStyle>('match_singer');
  const [stemType, setStemType] = useState<OverdubStemType>('other');
  const [donorSelection, setDonorSelection] = useState<DonorSongSelection | null>(null);
  const [sourceSlice, setSourceSlice] = useState<OverdubRegionRange>({
    startSec: 20,
    endSec: 29,
  });
  const [sliceStartInput, setSliceStartInput] = useState<string>('0:20');
  const [sliceEndInput, setSliceEndInput] = useState<string>('0:29');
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
    setSliceStartInput(formatSec(sourceSlice.startSec));
    setSliceEndInput(formatSec(sourceSlice.endSec));
  }, [sourceSlice.startSec, sourceSlice.endSec]);

  const quickDonorTracks = useMemo(() => {
    const candidates = state.availableTracks.filter(
      (t) => t.id !== track?.id && Boolean(t.filePath),
    );
    // Prioritize full songs (>= 25s) ahead of short <25s stem/loop clips
    const sorted = [...candidates].sort((a, b) => {
      const aFull = (a.durationSeconds ?? 0) >= 25 ? 1 : 0;
      const bFull = (b.durationSeconds ?? 0) >= 25 ? 1 : 0;
      if (aFull !== bFull) return bFull - aFull;
      return (b.durationSeconds ?? 0) - (a.durationSeconds ?? 0);
    });
    const seen = new Set<string>();
    const out: Array<typeof sorted[number] & { displayTitle: string }> = [];
    for (const t of sorted) {
      const displayTitle = formatTrackTitle(t.title);
      const normKey = displayTitle.toLowerCase();
      if (seen.has(normKey)) continue;
      seen.add(normKey);
      out.push({ ...t, displayTitle });
      if (out.length >= 6) break;
    }
    return out;
  }, [state.availableTracks, track?.id]);

  // Auto-select first available donor song when switching into From Another Song
  useEffect(() => {
    if (!open || sourceMode !== 'extract_stem') return;
    if (!donorSelection && quickDonorTracks.length > 0) {
      const first = quickDonorTracks[0];
      const dDur = Math.max(8, first.durationSeconds || 40);
      setDonorSelection({
        filePath: first.filePath,
        title: first.displayTitle,
        durationSec: dDur,
      });
      setSourceSlice(computeEndingClimaxRange(dDur));
    }
  }, [open, sourceMode, donorSelection, quickDonorTracks]);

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

  const donorDur = Math.max(8, donorSelection?.durationSec ?? 40);
  const clampSourceSlice = (s: number, e: number): OverdubRegionRange => {
    const startSec = Math.max(0, Math.min(donorDur - 2, Number(s.toFixed(1))));
    const endSec = Math.min(donorDur, Math.max(startSec + 2, Number(e.toFixed(1))));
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

  const applySourceSlicePreset = (
    preset: 'climax' | 'mid' | 'intro' | 'minus5' | 'plus5' | 'shorter' | 'longer',
  ) => {
    if (preset === 'climax') {
      setSourceSlice(computeEndingClimaxRange(donorDur));
    } else if (preset === 'mid') {
      const s = Math.round(donorDur * 0.45);
      setSourceSlice(clampSourceSlice(s, Math.min(donorDur, s + Math.max(8, Math.round(donorDur * 0.12)))));
    } else if (preset === 'intro') {
      const s = Math.round(donorDur * 0.08);
      setSourceSlice(clampSourceSlice(s, Math.min(donorDur, s + Math.max(8, Math.round(donorDur * 0.12)))));
    } else if (preset === 'minus5') {
      setSourceSlice(clampSourceSlice(sourceSlice.startSec - 5, sourceSlice.endSec - 5));
    } else if (preset === 'plus5') {
      setSourceSlice(clampSourceSlice(sourceSlice.startSec + 5, sourceSlice.endSec + 5));
    } else if (preset === 'shorter') {
      setSourceSlice(clampSourceSlice(sourceSlice.startSec, Math.max(sourceSlice.startSec + 3, sourceSlice.endSec - 3)));
    } else {
      setSourceSlice(clampSourceSlice(sourceSlice.startSec, Math.min(donorDur, sourceSlice.endSec + 3)));
    }
  };

  const activeStyles = STYLES_BY_INSTRUMENT[instrument];
  const ctaLabel =
    sourceMode === 'extract_stem'
      ? 'Extract & Add to Song'
      : INSTRUMENTS.find((i) => i.id === instrument)?.cta ?? 'Add Guitar to Song';

  const handleInstrumentChange = (
    nextInstr: 'electric_guitar' | 'drums' | 'guitar_and_drums',
  ) => {
    setInstrument(nextInstr);
    const valid = STYLES_BY_INSTRUMENT[nextInstr].some((s) => s.id === style);
    if (!valid) {
      setStyle('match_singer');
    }
  };

  const handlePickDonorFile = async () => {
    const picked = await engineBridge.pickOverdubDonor();
    if (!picked.canceled && picked.filePath) {
      const dDur = Math.max(8, picked.durationSec ?? 120);
      setDonorSelection({
        filePath: picked.filePath,
        title: formatTrackTitle(picked.title ?? 'Selected Song'),
        durationSec: dDur,
      });
      setSourceSlice(computeEndingClimaxRange(dDur));
      setErrorMsg(null);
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
    if (sourceMode === 'extract_stem' && !donorSelection?.filePath) {
      setErrorMsg('Choose a source song first.');
      return;
    }

    setBusy(true);
    setErrorMsg(null);
    setProgress({
      jobId: 'pending',
      stage: sourceMode === 'extract_stem' ? 'stage1_target_analyze' : 'preparing',
      pct: 5,
      mode: sourceMode,
      message:
        sourceMode === 'extract_stem'
          ? 'Analyzing target song key & vocals...'
          : 'Preparing backing audio...',
    });

    const effectiveMode =
      consumerMode === 'instant' ? 'instant_dsp' : state.preferredOverdubMode;

    try {
      const res = await engineBridge.generateOverdub(
        sourceMode === 'extract_stem'
          ? {
              deckId,
              trackId: track.id,
              startSec: region.startSec,
              endSec: region.endSec,
              instrument: `stem_${stemType}` as OverdubInstrument,
              style: 'match_singer',
              vramMode: effectiveMode,
              gain: 0.9,
              sourceMode: 'extract_stem',
              sourceAudioPath: donorSelection!.filePath,
              sourceTitle: donorSelection!.title,
              sourceStartSec: sourceSlice.startSec,
              sourceEndSec: sourceSlice.endSec,
              stemType,
              autoMatchKey: true,
              autoMatchBpm: true,
            }
          : {
              deckId,
              trackId: track.id,
              startSec: region.startSec,
              endSec: region.endSec,
              instrument,
              style,
              vramMode: effectiveMode,
              gain: 0.9,
              sourceMode: 'generate',
            },
      );
      if (!res.ok) {
        setErrorMsg(res.error ?? 'Could not add backing layer');
        return;
      }
      store.upsertDeckOverdub(deckId, {
        slot: res.slot ?? 0,
        loaded: true,
        label: res.label ?? (sourceMode === 'extract_stem' ? 'Extracted Stem' : 'Guitar Layer'),
        instrument:
          res.instrument ??
          (sourceMode === 'extract_stem' ? `stem_${stemType}` : instrument),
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
        sourceMode: res.sourceMode ?? sourceMode,
        stemType: res.stemType ?? (sourceMode === 'extract_stem' ? stemType : undefined),
        donorKey: res.donorKey,
        semitoneShift: res.semitoneShift,
      });
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="overdub-tray" aria-label="Add Guitar, Drums, or Stem">
      <div className="overdub-tray-header">
        <div className="hud-left">
          <span className="rotary-label">Add Guitar, Drums, or Stem</span>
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

      {/* 2-Tab Source Switch */}
      <div className="overdub-control-row">
        <span className="overdub-row-label">Source</span>
        <div className="overdub-seg-group overdub-source-tabs" role="radiogroup" aria-label="Layer Source">
          <button
            type="button"
            role="radio"
            aria-checked={sourceMode === 'generate'}
            aria-label="Create Instrument"
            className={`hw-btn ${sourceMode === 'generate' ? 'is-ghost-active' : ''}`}
            onClick={() => setSourceMode('generate')}
          >
            Create Instrument
          </button>
          <button
            type="button"
            role="radio"
            aria-checked={sourceMode === 'extract_stem'}
            aria-label="From Another Song"
            className={`hw-btn ${sourceMode === 'extract_stem' ? 'is-stem-active' : ''}`}
            onClick={() => setSourceMode('extract_stem')}
          >
            From Another Song
          </button>
        </div>
      </div>

      {sourceMode === 'extract_stem' ? (
        <>
          {/* Donor Song Picker */}
          <div className="overdub-control-row">
            <span className="overdub-row-label">Source Song</span>
            <div className="overdub-seg-group" role="group" aria-label="Source Song Picker">
              {quickDonorTracks.map((t) => {
                const selected =
                  donorSelection &&
                  donorSelection.filePath === t.filePath;
                return (
                  <button
                    key={t.id}
                    type="button"
                    aria-pressed={Boolean(selected)}
                    aria-label={`Select source song ${t.displayTitle}`}
                    className={`hw-btn overdub-donor-chip ${selected ? 'is-stem-active' : ''}`}
                    onClick={() => {
                      const dDur = Math.max(8, t.durationSeconds || 40);
                      setDonorSelection({
                        filePath: t.filePath,
                        title: t.displayTitle,
                        durationSec: dDur,
                      });
                      setSourceSlice(computeEndingClimaxRange(dDur));
                      setErrorMsg(null);
                    }}
                  >
                    {t.displayTitle}
                  </button>
                );
              })}
              <button
                type="button"
                className="hw-btn"
                aria-label="Browse Source Song File"
                onClick={() => void handlePickDonorFile()}
              >
                Browse Song...
              </button>
              {donorSelection && (
                <span className="hw-pill automix-status-pill telemetry-num overdub-donor-badge">
                  {donorSelection.title} · {formatSec(donorSelection.durationSec)}
                </span>
              )}
            </div>
          </div>

          {/* Part to Extract */}
          <div className="overdub-control-row">
            <span className="overdub-row-label">Extract Part</span>
            <div className="overdub-seg-group" role="radiogroup" aria-label="Part to Extract">
              {STEM_TYPES.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  role="radio"
                  aria-checked={stemType === item.id}
                  aria-label={item.label}
                  className={`hw-btn ${stemType === item.id ? 'is-stem-active' : ''}`}
                  onClick={() => setStemType(item.id)}
                >
                  {item.label}
                </button>
              ))}
            </div>
          </div>

          {/* Source Timestamp Window */}
          <div className="overdub-control-row">
            <span className="overdub-row-label">Source Slice</span>
            <div className="overdub-seg-group" role="group" aria-label="Source Slice Presets">
              <button
                type="button"
                className="hw-btn"
                aria-label="Select Donor Ending Climax"
                onClick={() => applySourceSlicePreset('climax')}
              >
                Ending Climax
              </button>
              <button
                type="button"
                className="hw-btn"
                aria-label="Select Donor Mid Hook"
                onClick={() => applySourceSlicePreset('mid')}
              >
                Mid Hook
              </button>
              <button
                type="button"
                className="hw-btn"
                aria-label="Select Donor Intro Hook"
                onClick={() => applySourceSlicePreset('intro')}
              >
                Intro Hook
              </button>
              <button
                type="button"
                className="hw-btn"
                aria-label="Shift Source Slice 5 Seconds Earlier"
                onClick={() => applySourceSlicePreset('minus5')}
              >
                -5s
              </button>
              <button
                type="button"
                className="hw-btn"
                aria-label="Shift Source Slice 5 Seconds Later"
                onClick={() => applySourceSlicePreset('plus5')}
              >
                +5s
              </button>
              <div className="overdub-slice-inputs">
                <input
                  type="text"
                  inputMode="numeric"
                  aria-label="Source Slice Start Time"
                  className="overdub-time-input telemetry-num"
                  value={sliceStartInput}
                  onChange={(e) => setSliceStartInput(e.target.value)}
                  onBlur={() => {
                    const parsed = parseTimeToSec(sliceStartInput);
                    if (parsed !== null) {
                      setSourceSlice(clampSourceSlice(parsed, sourceSlice.endSec));
                    } else {
                      setSliceStartInput(formatSec(sourceSlice.startSec));
                    }
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      const parsed = parseTimeToSec(sliceStartInput);
                      if (parsed !== null) {
                        setSourceSlice(clampSourceSlice(parsed, sourceSlice.endSec));
                      }
                      e.currentTarget.blur();
                    }
                  }}
                />
                <span className="rotary-val">to</span>
                <input
                  type="text"
                  inputMode="numeric"
                  aria-label="Source Slice End Time"
                  className="overdub-time-input telemetry-num"
                  value={sliceEndInput}
                  onChange={(e) => setSliceEndInput(e.target.value)}
                  onBlur={() => {
                    const parsed = parseTimeToSec(sliceEndInput);
                    if (parsed !== null) {
                      setSourceSlice(clampSourceSlice(sourceSlice.startSec, parsed));
                    } else {
                      setSliceEndInput(formatSec(sourceSlice.endSec));
                    }
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      const parsed = parseTimeToSec(sliceEndInput);
                      if (parsed !== null) {
                        setSourceSlice(clampSourceSlice(sourceSlice.startSec, parsed));
                      }
                      e.currentTarget.blur();
                    }
                  }}
                />
                <span className="hw-pill automix-status-pill telemetry-num">
                  ({Math.max(1, Math.round(sourceSlice.endSec - sourceSlice.startSec))}s)
                </span>
              </div>
            </div>
          </div>
        </>
      ) : (
        <>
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
        </>
      )}

      {/* Target Drop-In Region Presets */}
      <div className="overdub-control-row">
        <span className="overdub-row-label">
          {sourceMode === 'extract_stem' ? 'Drop Into' : 'Region'}
        </span>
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
              {!progress.singerToneClass && progress.detectedKey && (
                <span className="hw-pill automix-status-pill is-play-active">
                  {progress.semitoneShift
                    ? `${progress.semitoneShift > 0 ? '+' : ''}${Math.round(progress.semitoneShift)} st · `
                    : ''}
                  {progress.detectedKey}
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
            {sourceMode === 'extract_stem'
              ? consumerMode === 'instant'
                ? 'Instant Stem: isolates & time-aligns the selected song slice locally.'
                : runtime?.neuralReady
                  ? 'Studio AI: HTDemucs stem isolation + phase-locked key & BPM match.'
                  : 'Instant Stem active · Isolates and key-syncs the part locally.'
              : consumerMode === 'instant'
                ? 'Instant Synth: matches song key and vocal pauses in under 1 second.'
                : runtime?.neuralReady
                  ? 'Studio AI: matches the singer’s voice, key, and rhythm.'
                  : 'Instant Synth active · Matches song key and vocal pauses locally.'}
          </span>
          <button
            type="button"
            className="hw-btn overdub-primary-cta"
            disabled={!track || busy}
            aria-label={sourceMode === 'extract_stem' ? 'Extract and Add Stem to Song' : ctaLabel}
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
