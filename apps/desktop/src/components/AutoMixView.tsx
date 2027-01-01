import React, { useMemo, useState } from 'react';
import {
  BoothEngineState,
  BoothStore,
  getDeckEffectiveBpm,
  getVibeTransitionWindowSec,
} from '../engine/boothStore';
import { engineBridge } from '../bridge/engineClient';
import { MixVibeId, TrackMetadata, TrackMipmapPyramid } from '../bridge/types';
import {
  ChevronGlyph,
  CommandGlyph,
  NextMixGlyph,
  PauseGlyph,
  PlayGlyph,
  PlusGlyph,
  VolumeGlyph,
} from './Icons';
import {
  ActiveOverdubRibbons,
  OverdubBandmateTray,
  OverdubRegionRange,
} from './OverdubBandmateTray';

interface AutoMixViewProps {
  isActive?: boolean;
  state: BoothEngineState;
  store: BoothStore;
  tracks: TrackMetadata[];
  pyramids: Record<string, TrackMipmapPyramid>;
  onTracksImported?: (nextTracks: TrackMetadata[]) => void;
}

const VIBE_OPTIONS: Array<{
  id: MixVibeId;
  label: string;
  desc: string;
}> = [
  { id: 'smooth_blend', label: 'Smooth Blend', desc: '16s bass swap glide' },
  { id: 'party_drop', label: 'Party Drop', desc: '9s echo riser drop' },
  { id: 'vocal_mashup', label: 'Vocal Mashup', desc: '18s vocals over beat' },
  { id: 'chill_radio', label: 'Chill Radio', desc: '22s gentle crossfade' },
];

const VibeCurveGlyph: React.FC<{ vibe: MixVibeId }> = ({ vibe }) => {
  switch (vibe) {
    case 'smooth_blend':
      return (
        <svg width="28" height="14" viewBox="0 0 28 14" fill="none" aria-hidden="true">
          <path d="M1 3 C10 3, 18 11, 27 11" stroke="currentColor" strokeWidth="1.4" opacity="0.55" />
          <path d="M1 11 C10 11, 18 3, 27 3" stroke="currentColor" strokeWidth="1.6" />
        </svg>
      );
    case 'party_drop':
      return (
        <svg width="28" height="14" viewBox="0 0 28 14" fill="none" aria-hidden="true">
          <path d="M1 10 L13 4 L14 12 L27 2" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
        </svg>
      );
    case 'vocal_mashup':
      return (
        <svg width="28" height="14" viewBox="0 0 28 14" fill="none" aria-hidden="true">
          <path d="M1 4 C9 4, 17 4, 27 11" stroke="currentColor" strokeWidth="1.5" />
          <path d="M1 11 L10 6 L27 6" stroke="currentColor" strokeWidth="1.3" strokeDasharray="2 2" opacity="0.7" />
        </svg>
      );
    case 'chill_radio':
      return (
        <svg width="28" height="14" viewBox="0 0 28 14" fill="none" aria-hidden="true">
          <path d="M1 4 L27 10" stroke="currentColor" strokeWidth="1.3" opacity="0.55" />
          <path d="M1 10 L27 4" stroke="currentColor" strokeWidth="1.5" />
        </svg>
      );
  }
};

function formatClock(sec: number): string {
  const safe = Math.max(0, Math.floor(sec));
  const m = Math.floor(safe / 60);
  const s = safe % 60;
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

function formatCountdownHuman(sec: number): string {
  const safe = Math.max(0, Math.round(sec));
  if (safe >= 60) {
    const m = Math.floor(safe / 60);
    const s = safe % 60;
    return `${m}:${String(s).padStart(2, '0')}`;
  }
  return `${safe}s`;
}

function getConsumerKeyRelation(aKey: string, bKey: string): string {
  const ma = /^(\d{1,2})([AB])$/i.exec(aKey.trim());
  const mb = /^(\d{1,2})([AB])$/i.exec(bKey.trim());
  if (!ma || !mb) return 'Key Match';
  const na = parseInt(ma[1], 10);
  const nb = parseInt(mb[1], 10);
  const modeA = ma[2].toUpperCase();
  const modeB = mb[2].toUpperCase();
  const diff = Math.min((na - nb + 12) % 12, (nb - na + 12) % 12);
  if (na === nb && modeA === modeB) return 'Exact Key Match';
  if (na === nb && modeA !== modeB) return 'Harmonic Lift';
  if (diff <= 1 && modeA === modeB) return 'Smooth Key Match';
  return 'Energy Key Shift';
}

function getTrackMonogram(title: string): string {
  const words = title.trim().split(/\s+/).filter(Boolean);
  if (words.length >= 2) {
    return `${words[0][0] ?? 'C'}${words[1][0] ?? 'D'}`.toUpperCase();
  }
  return (title.slice(0, 2) || 'CD').toUpperCase();
}

function getMoodVariant(trackId: string): number {
  let acc = 0;
  for (let i = 0; i < trackId.length; i++) {
    acc = (acc + trackId.charCodeAt(i)) % 6;
  }
  return acc;
}

function extractWaveformBars(
  track: TrackMetadata | null,
  pyramid: TrackMipmapPyramid | undefined,
  barCount = 96,
): Array<{ low: number; mid: number; high: number }> {
  const out: Array<{ low: number; mid: number; high: number }> = [];
  if (!track) {
    for (let i = 0; i < barCount; i++) {
      out.push({ low: 0.2, mid: 0.15, high: 0.1 });
    }
    return out;
  }

  const lvl = pyramid?.levels?.[4096] ?? pyramid?.levels?.[32768];
  if (lvl && lvl.texelCount > 0) {
    const f32 = new Float32Array(lvl.buffer);
    for (let i = 0; i < barCount; i++) {
      const idx = Math.min(lvl.texelCount - 1, Math.floor((i / barCount) * lvl.texelCount));
      const base = idx * 6;
      const low = Math.min(1, Math.max(0.08, Math.abs(f32[base + 1] ?? 0.35)));
      const mid = Math.min(1, Math.max(0.06, f32[base + 2] ?? 0.3));
      const high = Math.min(1, Math.max(0.05, f32[base + 3] ?? 0.2));
      out.push({ low, mid, high });
    }
    return out;
  }

  const micro = track.microWaveform ?? [];
  for (let i = 0; i < barCount; i++) {
    const pos = (i / Math.max(1, barCount - 1)) * 39;
    const i0 = Math.floor(pos);
    const i1 = Math.min(39, i0 + 1);
    const frac = pos - i0;
    const low = (micro[i0 * 3] ?? 0.4) * (1 - frac) + (micro[i1 * 3] ?? 0.4) * frac;
    const mid = (micro[i0 * 3 + 1] ?? 0.3) * (1 - frac) + (micro[i1 * 3 + 1] ?? 0.3) * frac;
    const high = (micro[i0 * 3 + 2] ?? 0.2) * (1 - frac) + (micro[i1 * 3 + 2] ?? 0.2) * frac;
    out.push({
      low: Math.max(0.08, low),
      mid: Math.max(0.06, mid),
      high: Math.max(0.05, high),
    });
  }
  return out;
}

const AutoMixViewInner: React.FC<AutoMixViewProps> = ({
  state,
  store,
  tracks,
  pyramids,
  onTracksImported,
}) => {
  const [aiPrompt, setAiPrompt] = useState('');
  const [busyAi, setBusyAi] = useState(false);
  const [exportStatus, setExportStatus] = useState<string | null>(null);
  const [exporting, setExporting] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [overdubTrayOpen, setOverdubTrayOpen] = useState(false);
  const [overdubRegion, setOverdubRegion] = useState<OverdubRegionRange>({
    startSec: 8,
    endSec: 24,
  });

  const am = state.autoMix;
  const trackMap = useMemo(() => new Map(tracks.map((t) => [t.id, t])), [tracks]);

  const queueTracks = useMemo(() => {
    const resolved = am.queueTrackIds
      .map((id) => trackMap.get(id))
      .filter((t): t is TrackMetadata => Boolean(t));
    return resolved.length > 0 ? resolved : tracks;
  }, [am.queueTrackIds, trackMap, tracks]);

  const activeDeck = state.decks[am.activeDeck];
  const currentTrack = activeDeck.track ?? queueTracks[am.queueIndex] ?? queueTracks[0] ?? null;
  const nextIndex = queueTracks.length > 0 ? (am.queueIndex + 1) % queueTracks.length : 0;
  const nextTrack =
    (am.transitionTargetTrackId ? trackMap.get(am.transitionTargetTrackId) : null) ??
    (queueTracks.length >= 2 ? queueTracks[nextIndex] : null);

  const sr = Math.max(8000, currentTrack?.sampleRate ?? 48000);
  const durSec = currentTrack
    ? currentTrack.durationSeconds || currentTrack.totalSamples / sr
    : 40;
  const posSec = currentTrack ? Math.min(durSec, activeDeck.playheadSample / sr) : 0;
  const progressRatio = durSec > 0 ? Math.max(0, Math.min(1, posSec / durSec)) : 0;
  const remSec = Math.max(0, durSec - posSec);
  const vibeWindowSec = getVibeTransitionWindowSec(am.vibe, durSec);
  const mixZonePct = durSec > 0 ? Math.min(40, (vibeWindowSec / durSec) * 100) : 25;
  const secondsUntilMix = Math.max(0, Math.round(remSec - vibeWindowSec));

  const isPlaying = am.runState === 'playing' || am.runState === 'transitioning';
  const isTransitioning = am.runState === 'transitioning';
  const totalPlaylistSec = useMemo(
    () => queueTracks.reduce((acc, t) => acc + (t.durationSeconds || 40), 0),
    [queueTracks],
  );

  const heroBars = useMemo(
    () => extractWaveformBars(currentTrack, currentTrack ? pyramids[currentTrack.id] : undefined, 96),
    [currentTrack, pyramids],
  );
  const nextBars = useMemo(
    () => extractWaveformBars(nextTrack, nextTrack ? pyramids[nextTrack.id] : undefined, 42),
    [nextTrack, pyramids],
  );

  // Memoize static 96-bar & 42-bar SVG bar layers so playback ticks only update the clip width + needle
  const heroWaveDimLayer = useMemo(
    () =>
      heroBars.map((b, i) => {
        const x = i * 8 + 1.5;
        const hTot = Math.max(6, Math.round(Math.max(b.low, b.mid, b.high) * 46));
        const hLow = Math.max(4, Math.round(b.low * 30));
        return (
          <g key={i} opacity={0.45}>
            <rect x={x} y={28 - hTot / 2} width="5" height={hTot} rx="1.2" fill="var(--wave-mid)" />
            <rect
              x={x}
              y={28 - hLow / 2}
              width="5"
              height={hLow}
              rx="1"
              fill="var(--wave-low)"
              opacity="0.72"
            />
          </g>
        );
      }),
    [heroBars],
  );

  const heroWavePlayedLayer = useMemo(
    () =>
      heroBars.map((b, i) => {
        const x = i * 8 + 1.5;
        const hTot = Math.max(6, Math.round(Math.max(b.low, b.mid, b.high) * 46));
        const hLow = Math.max(4, Math.round(b.low * 30));
        return (
          <g key={i}>
            <rect x={x} y={28 - hTot / 2} width="5" height={hTot} rx="1.2" fill="var(--accent-play)" />
            <rect
              x={x}
              y={28 - hLow / 2}
              width="5"
              height={hLow}
              rx="1"
              fill="var(--wave-high)"
              opacity="0.72"
            />
          </g>
        );
      }),
    [heroBars],
  );

  const nextWaveRects = useMemo(
    () =>
      nextBars.map((b, i) => {
        const h = Math.max(4, Math.round(Math.max(b.low, b.mid) * 22));
        return (
          <rect
            key={i}
            x={i * 5 + 0.8}
            y={13 - h / 2}
            width="3.2"
            height={h}
            rx="1"
            fill="var(--wave-mid)"
            opacity="0.62"
          />
        );
      }),
    [nextBars],
  );

  const handleSmartOrder = async () => {
    setBusyAi(true);
    try {
      const plan = await engineBridge.architectSet(queueTracks, 16);
      store.reorderAutoMixQueue(
        plan.orderedTrackIds,
        true,
        `Smart Harmonic Order applied: ${plan.averageHarmonicScore}% key flow across ${plan.orderedTrackIds.length} songs.`,
      );
    } finally {
      setBusyAi(false);
    }
  };

  const handleAiPromptSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const q = aiPrompt.trim();
    if (!q) return;
    setBusyAi(true);
    try {
      const lower = q.toLowerCase();
      if (lower.includes('party') || lower.includes('energy') || lower.includes('drop')) {
        store.setMixVibe('party_drop');
        const sortedIds = [...queueTracks].sort((a, b) => a.bpm - b.bpm).map((t) => t.id);
        store.reorderAutoMixQueue(sortedIds, true, 'Set vibe to Party Drop & sorted rising tempo.');
      } else if (lower.includes('chill') || lower.includes('study') || lower.includes('radio')) {
        store.setMixVibe('chill_radio');
        store.setAutoMixPromptNotice('Set vibe to Chill Radio (22s gentle crossfades).');
      } else if (lower.includes('vocal') || lower.includes('mashup')) {
        store.setMixVibe('vocal_mashup');
        if (lower.includes('now') && queueTracks.length >= 2) {
          store.mixNextNow();
        }
        store.setAutoMixPromptNotice('Set vibe to Vocal Mashup (isolating vocals over beat).');
      } else if (lower.includes('smooth') || lower.includes('blend')) {
        store.setMixVibe('smooth_blend');
        store.setAutoMixPromptNotice('Set vibe to Smooth Blend (16s tempo & bass glide).');
      } else if (lower.includes('next') || lower.includes('mix now')) {
        store.mixNextNow();
      } else if (lower.includes('smart') || lower.includes('order') || lower.includes('harmonic')) {
        await handleSmartOrder();
      } else {
        const plan = await engineBridge.architectSet(queueTracks, 16);
        store.reorderAutoMixQueue(plan.orderedTrackIds, true, `AI reordered playlist: ${plan.summary}`);
      }
      setAiPrompt('');
    } finally {
      setBusyAi(false);
    }
  };

  const handleExportFullMix = async () => {
    if (queueTracks.length === 0) return;
    setExporting(true);
    setExportStatus('Rendering mix...');
    try {
      const res = await engineBridge.exportPlaylistMix({
        trackIds: queueTracks.map((t) => t.id),
        vibe: am.vibe,
      });
      setExportStatus(
        res.ok && res.filePath
          ? `Saved WAV (${res.durationSec ?? 0}s)`
          : res.error ?? 'Export cancelled',
      );
    } finally {
      setExporting(false);
    }
  };

  const handleDropFiles = async (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const files = Array.from(e.dataTransfer.files ?? []);
    const paths = files
      .map((f) => engineBridge.getPathForFile(f))
      .filter((p) => p.length > 0);
    if (paths.length > 0) {
      const next = await engineBridge.importPaths(paths);
      if (next.length > 0) {
        onTracksImported?.(next);
        store.setAutoMixPromptNotice(`Added ${files.length} local file(s) to AutoMix queue.`);
      }
    }
  };

  return (
    <main
      className={`automix-view ${dragOver ? 'is-drag-over' : ''}`}
      aria-label="AutoMix Home Player"
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => void handleDropFiles(e)}
    >
      <div className="automix-scroll-body">
        {/* Zone 1: Hero Now Mixing Stage */}
        <section className="automix-hero-grid" aria-label="Now Mixing Stage">
          <div className={`automix-hero-card ${isTransitioning ? 'is-transitioning' : ''}`}>
            <div className="automix-card-topline">
              <div className="hud-left">
                <span
                  className={`hw-pill automix-status-pill ${
                    isTransitioning
                      ? 'is-ghost-soft'
                      : isPlaying
                        ? 'is-play-soft'
                        : ''
                  }`}
                >
                  {isTransitioning
                    ? `MIXING LIVE · ${Math.round(am.transitionProgress * 100)}%`
                    : isPlaying
                      ? 'NOW PLAYING'
                      : 'READY TO MIX'}
                </span>
                {currentTrack && (
                  <span
                    className="hw-pill automix-status-pill telemetry-num"
                    title={`Key ${currentTrack.camelotKey}`}
                  >
                    {Math.round(getDeckEffectiveBpm(activeDeck))} BPM
                  </span>
                )}
              </div>
              <div className="hud-right">
                <button
                  type="button"
                  className={`hw-btn ${overdubTrayOpen || activeDeck.overdubs.length > 0 ? 'is-ghost-active' : ''}`}
                  aria-expanded={overdubTrayOpen}
                  aria-label="Toggle AI Guitar and Drums Overdub Tray"
                  onClick={() => {
                    if (!overdubTrayOpen && currentTrack) {
                      const s = Math.max(0, Math.min(durSec - 8, Math.round(posSec)));
                      setOverdubRegion({ startSec: s, endSec: Math.min(durSec, s + 16) });
                    }
                    setOverdubTrayOpen((v) => !v);
                  }}
                >
                  <PlusGlyph size={11} />
                  <span>
                    {activeDeck.overdubs.length > 0
                      ? `Layers / Stems (${activeDeck.overdubs.length})`
                      : 'Add Guitar / Stem'}
                  </span>
                </button>
                <span className="hw-pill automix-status-pill is-play-soft">Vocal Guard ON</span>
              </div>
            </div>

            <div className="automix-track-headline">
              <h1 className="automix-track-title">
                {currentTrack?.title ?? 'Add Songs to Start Mixing'}
              </h1>
              <p className="automix-track-artist">
                {currentTrack?.artist ?? 'Drop MP3, WAV, FLAC, or M4A files anywhere'}
              </p>
            </div>

            {/* Interactive Clickable Full-Song Progress Waveform */}
            <div
              className="automix-wave-well"
              role="slider"
              tabIndex={0}
              aria-label="Song Progress Waveform"
              aria-valuemin={0}
              aria-valuemax={Math.round(durSec)}
              aria-valuenow={Math.round(posSec)}
              title="Click anywhere to seek immediately"
              onClick={(e) => {
                const rect = e.currentTarget.getBoundingClientRect();
                const ratio = Math.max(
                  0,
                  Math.min(0.99, (e.clientX - rect.left) / Math.max(1, rect.width)),
                );
                store.seekAutoMixActiveTrack(ratio);
              }}
            >
              <div
                className="automix-mix-zone-band"
                style={{ width: `${mixZonePct}%` }}
                aria-hidden="true"
              />
              {overdubTrayOpen && (
                <div
                  className="overdub-region-band"
                  style={{
                    left: `${Math.max(0, Math.min(100, (overdubRegion.startSec / Math.max(1, durSec)) * 100))}%`,
                    width: `${Math.max(2, Math.min(100, ((overdubRegion.endSec - overdubRegion.startSec) / Math.max(1, durSec)) * 100))}%`,
                  }}
                  aria-hidden="true"
                />
              )}
              {activeDeck.overdubs.map((od, idx) => {
                const leftPct = Math.max(0, Math.min(98, (od.startSec / Math.max(1, durSec)) * 100));
                const widthPct = Math.max(
                  2.5,
                  Math.min(100 - leftPct, (od.durationSec / Math.max(1, durSec)) * 100),
                );
                const instrClass =
                  od.instrument.startsWith('stem_')
                    ? 'is-stem'
                    : od.instrument === 'drums'
                      ? 'is-drums'
                      : od.instrument === 'guitar_and_drums'
                        ? 'is-band'
                        : 'is-guitar';
                return (
                  <div
                    key={`marker-${od.slot}`}
                    className={`overdub-wave-marker ${instrClass} ${od.muted ? 'is-muted' : ''}`}
                    style={{
                      left: `${leftPct}%`,
                      width: `${widthPct}%`,
                      bottom: `${idx * 4}px`,
                    }}
                    title={`${od.label} (${formatClock(od.startSec)}–${formatClock(od.startSec + od.durationSec)})`}
                    aria-hidden="true"
                  />
                );
              })}
              <svg
                width="100%"
                height="56"
                viewBox="0 0 768 56"
                preserveAspectRatio="none"
                aria-hidden="true"
              >
                <defs>
                  <clipPath id="automix-hero-played-clip">
                    <rect x="0" y="0" width={progressRatio * 768} height="56" />
                  </clipPath>
                </defs>
                {heroWaveDimLayer}
                <g clipPath="url(#automix-hero-played-clip)">{heroWavePlayedLayer}</g>
                <line
                  x1={progressRatio * 768}
                  y1="0"
                  x2={progressRatio * 768}
                  y2="56"
                  stroke="var(--accent-cue)"
                  strokeWidth="2.2"
                />
              </svg>
            </div>

            <div className="automix-time-row telemetry-num">
              <span>{formatClock(posSec)}</span>
              <span className="automix-mix-zone-label">
                {isTransitioning
                  ? `Transitioning (${formatCountdownHuman(am.transitionRemainingSec)} left)`
                  : queueTracks.length >= 2
                    ? `Auto-mix starts in ${formatCountdownHuman(secondsUntilMix)}`
                    : 'Add another song to mix transitions'}
              </span>
              <span>-{formatClock(remSec)}</span>
            </div>

            <div className="automix-reason-pill" role="status">
              <div className="automix-reason-top">
                <span className="automix-reason-text">{am.plainEnglishReason}</span>
                {am.verifiedPlan && (
                  <span
                    className={`hw-pill automix-status-pill automix-verified-badge ${
                      am.verifiedPlan.passed ? 'is-play-soft' : ''
                    }`}
                    aria-label={`Studio transition style: ${am.verifiedPlan.label}${
                      am.verifiedPlan.passed ? ', Verified Smooth' : ''
                    }`}
                  >
                    <span>{am.verifiedPlan.label}</span>
                    {am.verifiedPlan.passed && (
                      <>
                        <span className="automix-verified-dot" aria-hidden="true" />
                        <span>Verified Smooth</span>
                      </>
                    )}
                  </span>
                )}
              </div>
              {isTransitioning && (
                <div className="automix-blend-bar" aria-hidden="true">
                  <div
                    className="automix-blend-fill"
                    style={{ width: `${Math.round(am.transitionProgress * 100)}%` }}
                  />
                </div>
              )}
            </div>

            <OverdubBandmateTray
              open={overdubTrayOpen}
              deckId={am.activeDeck}
              state={state}
              store={store}
              region={overdubRegion}
              onRegionChange={setOverdubRegion}
              onClose={() => setOverdubTrayOpen(false)}
            />

            <ActiveOverdubRibbons
              deckId={am.activeDeck}
              overdubs={activeDeck.overdubs}
              store={store}
            />
          </div>

          {/* Right: Up Next Card with Mood Tile + Mini Preview Waveform */}
          <aside className="automix-upnext-card" aria-label="Up Next Song">
            <div className="automix-card-topline">
              <span className="rotary-label">UP NEXT</span>
              {currentTrack && nextTrack && (
                <span
                  className="hw-pill automix-status-pill is-play-soft"
                  title={`${currentTrack.camelotKey} -> ${nextTrack.camelotKey}`}
                >
                  {getConsumerKeyRelation(currentTrack.camelotKey, nextTrack.camelotKey)}
                </span>
              )}
            </div>

            {nextTrack ? (
              <>
                <div className="automix-upnext-body">
                  <div className="automix-upnext-header-row">
                    <span
                      className={`automix-mood-tile is-lg mood-tile-${getMoodVariant(nextTrack.id)}`}
                      aria-hidden="true"
                    >
                      {getTrackMonogram(nextTrack.title)}
                    </span>
                    <div className="automix-upnext-meta">
                      <h2 className="automix-upnext-title">{nextTrack.title}</h2>
                      <p className="automix-track-artist">{nextTrack.artist}</p>
                      <span className="telemetry-num rotary-val">
                        {Math.round(nextTrack.bpm)} BPM · {formatClock(nextTrack.durationSeconds)}
                      </span>
                    </div>
                  </div>

                  <div className="automix-upnext-preview" aria-hidden="true">
                    <svg width="100%" height="26" viewBox="0 0 210 26" preserveAspectRatio="none">
                      {nextWaveRects}
                    </svg>
                  </div>
                </div>

                <div className="automix-upnext-footer">
                  <span className="telemetry-num rotary-val">
                    {isTransitioning
                      ? `Blending (${formatCountdownHuman(am.transitionRemainingSec)} left)`
                      : isPlaying
                        ? `Auto-mixing in ${formatCountdownHuman(secondsUntilMix)}`
                        : 'Ready next in queue'}
                  </span>
                  <button
                    type="button"
                    className="hw-btn automix-next-cta"
                    disabled={queueTracks.length < 2}
                    onClick={() => store.mixNextNow()}
                  >
                    <NextMixGlyph size={13} />
                    <span>Mix Next Now</span>
                  </button>
                </div>
              </>
            ) : (
              <div className="empty-state-box">
                <span>Add one more song to unlock seamless transitions.</span>
              </div>
            )}
          </aside>
        </section>

        {/* Zone 2: Mix Vibe Selector & Inline AI Prompt Bar */}
        <section className="automix-controls-band" aria-label="Mix Style and AI Controls">
          <div className="automix-vibes-grid" role="radiogroup" aria-label="Mix Vibe">
            {VIBE_OPTIONS.map((v) => {
              const active = am.vibe === v.id;
              return (
                <button
                  key={v.id}
                  type="button"
                  role="radio"
                  aria-checked={active}
                  className={`automix-vibe-card ${active ? 'is-active' : ''}`}
                  onClick={() => store.setMixVibe(v.id)}
                >
                  <div className="automix-vibe-top">
                    <span className="automix-vibe-title">{v.label}</span>
                    <span className="automix-vibe-glyph">
                      <VibeCurveGlyph vibe={v.id} />
                    </span>
                  </div>
                  <span className="automix-vibe-desc">{v.desc}</span>
                </button>
              );
            })}
          </div>

          <form className="automix-ai-row" onSubmit={(e) => void handleAiPromptSubmit(e)}>
            <CommandGlyph size={14} />
            <input
              type="text"
              data-focus-trap="true"
              className="spotlight-input"
              aria-label="AI Mix Prompt"
              placeholder='Tell AI how to mix your playlist (e.g. "Build energy", "Vocal mashup now", "Smart order")'
              value={aiPrompt}
              onChange={(e) => setAiPrompt(e.target.value)}
            />
            <button type="submit" className="hw-btn" disabled={busyAi}>
              {busyAi ? 'Applying...' : 'Apply AI'}
            </button>
            <button
              type="button"
              className={`hw-btn ${am.smartOrdered ? 'is-play-active' : ''}`}
              disabled={busyAi || queueTracks.length < 2}
              onClick={() => void handleSmartOrder()}
            >
              Smart Harmonic Order
            </button>
          </form>

          {am.aiPromptNotice && (
            <div className="automix-prompt-notice" role="status">
              <span>{am.aiPromptNotice}</span>
              <button
                type="button"
                className="hw-btn"
                onClick={() => store.setAutoMixPromptNotice(null)}
              >
                Dismiss
              </button>
            </div>
          )}
        </section>

        {/* Zone 3: Interactive AutoMix Queue (Internal Scrollable List + Quiet Connectors) */}
        <section className="automix-queue-section" aria-label="AutoMix Queue">
          <div className="automix-queue-header">
            <div className="hud-left">
              <h2 className="pane-heading">AutoMix Queue</h2>
              <span className="hw-pill telemetry-num">
                {queueTracks.length} songs · {formatClock(totalPlaylistSec)}
              </span>
            </div>

            <div className="hud-right">
              <button
                type="button"
                className="hw-btn"
                onClick={async () => {
                  const next = await engineBridge.openFilesDialog();
                  if (next.length > 0) onTracksImported?.(next);
                }}
              >
                <PlusGlyph size={12} />
                <span>Add Songs</span>
              </button>
              <button
                type="button"
                className="hw-btn"
                onClick={async () => {
                  const next = await engineBridge.openFolderDialog();
                  if (next.length > 0) onTracksImported?.(next);
                }}
              >
                <span>+ Add Folder</span>
              </button>
              <button
                type="button"
                className="hw-btn"
                onClick={async () => {
                  const next = await engineBridge.scanMusicFolder();
                  if (next.length > 0) {
                    onTracksImported?.(next);
                    store.setAutoMixPromptNotice(`Scanned ~/Music (${next.length} songs ready).`);
                  }
                }}
              >
                <span>Scan ~/Music</span>
              </button>
              <button
                type="button"
                className="hw-btn"
                disabled={exporting || queueTracks.length === 0}
                title={exportStatus ?? 'Export continuous playlist mix to stereo WAV'}
                onClick={() => void handleExportFullMix()}
              >
                {exporting ? 'Exporting...' : exportStatus ?? 'Export Mix (.wav)'}
              </button>
            </div>
          </div>

          <div className="automix-queue-list">
            {queueTracks.map((track, idx) => {
              const isCurrent = currentTrack?.id === track.id;
              const isNextTarget = isTransitioning && nextTrack?.id === track.id;
              const followingTrack =
                idx + 1 < queueTracks.length ? queueTracks[idx + 1] : null;
              const connWin = getVibeTransitionWindowSec(am.vibe, track.durationSeconds || 40);
              const isActiveBoundary = idx === am.queueIndex;
              return (
                <React.Fragment key={track.id}>
                  <div
                    className={`automix-queue-row ${
                      isCurrent ? 'is-current' : isNextTarget ? 'is-mixing-in' : ''
                    }`}
                  >
                    <span className="automix-row-index telemetry-num">
                      {isCurrent ? '▶' : String(idx + 1)}
                    </span>
                    <span
                      className={`automix-mood-tile mood-tile-${getMoodVariant(track.id)}`}
                      aria-hidden="true"
                    >
                      {getTrackMonogram(track.title)}
                    </span>
                    <div className="automix-row-info">
                      <div className="automix-row-title-line">
                        <span className="automix-row-title">{track.title}</span>
                        {isCurrent && (
                          <span className="hw-pill automix-status-pill is-play-soft">
                            {isPlaying ? 'Playing' : 'Loaded'}
                          </span>
                        )}
                        {isNextTarget && (
                          <span className="hw-pill automix-status-pill is-ghost-soft">
                            Mixing In
                          </span>
                        )}
                      </div>
                      <span className="automix-row-artist">{track.artist}</span>
                    </div>
                    <span
                      className="automix-row-meta telemetry-num"
                      title={`Key ${track.camelotKey}`}
                    >
                      {Math.round(track.bpm)} BPM
                    </span>
                    <span className="automix-row-dur telemetry-num">
                      {formatClock(track.durationSeconds)}
                    </span>
                    <div className="automix-row-actions">
                      <button
                        type="button"
                        className="hw-btn automix-mix-row-btn"
                        onClick={() => store.mixNextNow(track.id)}
                      >
                        {isCurrent ? 'Restart' : 'Mix Now'}
                      </button>
                      <button
                        type="button"
                        className="hw-btn automix-order-btn"
                        aria-label={`Move ${track.title} up`}
                        disabled={idx === 0}
                        onClick={() => store.moveAutoMixTrack(idx, -1)}
                      >
                        <ChevronGlyph direction="up" size={11} />
                      </button>
                      <button
                        type="button"
                        className="hw-btn automix-order-btn"
                        aria-label={`Move ${track.title} down`}
                        disabled={idx === queueTracks.length - 1}
                        onClick={() => store.moveAutoMixTrack(idx, 1)}
                      >
                        <ChevronGlyph direction="down" size={11} />
                      </button>
                    </div>
                  </div>

                  {followingTrack && (
                    <div className="automix-connector-row">
                      <button
                        type="button"
                        className={
                          isActiveBoundary
                            ? 'automix-connector-pill'
                            : 'automix-connector-quiet'
                        }
                        title={`Customize transition (${track.camelotKey} -> ${followingTrack.camelotKey}) in Studio`}
                        onClick={() => {
                          store.loadTrackToDeck('A', track, true);
                          store.loadTrackToDeck('B', followingTrack, true);
                          store.setView('F3');
                        }}
                      >
                        <span>
                          {connWin}s {VIBE_OPTIONS.find((v) => v.id === am.vibe)?.label} ·{' '}
                          {getConsumerKeyRelation(track.camelotKey, followingTrack.camelotKey)}
                        </span>
                      </button>
                    </div>
                  )}
                </React.Fragment>
              );
            })}
          </div>
        </section>
      </div>

      {/* Zone 4: Persistent 72px Spotify-Hierarchy Bottom Player Dock */}
      <footer className="automix-player-dock" aria-label="Player Controls">
        <div className="automix-dock-left">
          <div className="automix-dock-track">
            <span className="automix-dock-title">
              {currentTrack?.title ?? 'No Song Selected'}
            </span>
            <span className="automix-dock-sub">
              {isTransitioning && nextTrack
                ? `Mixing into ${nextTrack.title}`
                : `${currentTrack?.artist ?? 'CueDeck'} · Vocal Guard ON`}
            </span>
          </div>
        </div>

        <div className="automix-dock-center">
          <div className="automix-dock-buttons">
            <button
              type="button"
              className="hw-btn automix-play-primary"
              onClick={() => store.toggleAutoMixPlay()}
            >
              {isPlaying ? <PauseGlyph size={14} /> : <PlayGlyph size={14} />}
              <span>{isPlaying ? 'Pause' : 'Play'}</span>
            </button>
            <button
              type="button"
              className="hw-btn automix-dock-next-btn"
              disabled={queueTracks.length < 2}
              onClick={() => store.mixNextNow()}
            >
              <NextMixGlyph size={13} />
              <span>Mix Next Now</span>
            </button>
          </div>

          <div className="automix-dock-seek-row">
            <span className="telemetry-num automix-dock-time">{formatClock(posSec)}</span>
            <input
              type="range"
              aria-label="Seek Track Position"
              className="automix-seek-slider"
              min={0}
              max={1000}
              value={Math.round(progressRatio * 1000)}
              onChange={(e) => store.seekAutoMixActiveTrack(Number(e.target.value) / 1000)}
            />
            <span className="telemetry-num automix-dock-time">{formatClock(durSec)}</span>
          </div>
        </div>

        <div className="automix-dock-right">
          <div className="automix-vol-wrap">
            <VolumeGlyph size={14} />
            <input
              type="range"
              aria-label="Master Volume"
              className="automix-vol-slider"
              min={-24}
              max={6}
              step={0.5}
              value={state.masterLevelDb}
              onChange={(e) => store.setMasterLevelDb(Number(e.target.value))}
            />
          </div>
        </div>
      </footer>
    </main>
  );
};

import { areViewPropsEqualWhenActiveViewChanges } from '../App';

export const AutoMixView = React.memo(AutoMixViewInner, (prev, next) =>
  areViewPropsEqualWhenActiveViewChanges(
    prev,
    next,
    (a, b) => a.tracks === b.tracks && a.pyramids === b.pyramids,
  ),
);
