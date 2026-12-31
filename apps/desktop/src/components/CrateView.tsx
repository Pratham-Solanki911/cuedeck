import React, { useEffect, useMemo, useRef, useState } from 'react';
import { BoothEngineState, BoothStore, getDeckDisplayCamelot } from '../engine/boothStore';
import { engineBridge } from '../bridge/engineClient';
import { DeckId, TrackMetadata } from '../bridge/types';
import { LockGlyph, PauseGlyph, PlayGlyph } from './Icons';

interface CrateViewProps {
  isActive?: boolean;
  state: BoothEngineState;
  store: BoothStore;
  tracks: TrackMetadata[];
  onTracksImported?: (nextTracks: TrackMetadata[]) => void;
}

type SortKey = 'title' | 'artist' | 'bpm' | 'key' | 'lufs' | 'length';

function formatDuration(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

function parseCamelot(key: string): { num: number; mode: 'A' | 'B' } {
  const m = /^(\d{1,2})([AB])$/i.exec(key.trim());
  if (!m) return { num: 8, mode: 'A' };
  return {
    num: Math.max(1, Math.min(12, parseInt(m[1], 10))),
    mode: m[2].toUpperCase() === 'B' ? 'B' : 'A',
  };
}

function getHarmonicNeighbors(refKey: string): Set<string> {
  const { num, mode } = parseCamelot(refKey);
  const prev = num === 1 ? 12 : num - 1;
  const next = num === 12 ? 1 : num + 1;
  const altMode = mode === 'A' ? 'B' : 'A';
  return new Set([`${num}${mode}`, `${prev}${mode}`, `${next}${mode}`, `${num}${altMode}`]);
}

function polarPt(cx: number, cy: number, r: number, deg: number) {
  const rad = ((deg - 90) * Math.PI) / 180;
  return { x: cx + Math.cos(rad) * r, y: cy + Math.sin(rad) * r };
}

function describeSectorPath(
  cx: number,
  cy: number,
  rInner: number,
  rOuter: number,
  a0: number,
  a1: number,
): string {
  const o0 = polarPt(cx, cy, rOuter, a0);
  const o1 = polarPt(cx, cy, rOuter, a1);
  const i1 = polarPt(cx, cy, rInner, a1);
  const i0 = polarPt(cx, cy, rInner, a0);
  return `M ${o0.x.toFixed(1)} ${o0.y.toFixed(1)} A ${rOuter} ${rOuter} 0 0 1 ${o1.x.toFixed(1)} ${o1.y.toFixed(1)} L ${i1.x.toFixed(1)} ${i1.y.toFixed(1)} A ${rInner} ${rInner} 0 0 0 ${i0.x.toFixed(1)} ${i0.y.toFixed(1)} Z`;
}

const CrateViewInner: React.FC<CrateViewProps> = ({
  isActive = true,
  state,
  store,
  tracks,
  onTracksImported,
}) => {
  const [inspectorTab, setInspectorTab] = useState<'harmonic' | 'digger'>('harmonic');
  const [wheelFilterKey, setWheelFilterKey] = useState<string | null>(null);
  const [diggerQuery, setDiggerQuery] = useState('');
  const [sortKey, setSortKey] = useState<SortKey>('title');
  const [sortAsc, setSortAsc] = useState<boolean>(true);
  const [previewTrackId, setPreviewTrackId] = useState<string | null>(null);
  const [previewProgress, setPreviewProgress] = useState<number>(0);
  const previewAudioRef = useRef<HTMLAudioElement | null>(null);

  const masterKey = getDeckDisplayCamelot(state.decks.A);
  const neighbors = useMemo(() => getHarmonicNeighbors(masterKey), [masterKey]);

  const q = state.crateSearchQuery.trim().toLowerCase();
  const filtered = useMemo(() => {
    const base = tracks.filter((t) => {
      if (wheelFilterKey && t.camelotKey.toUpperCase() !== wheelFilterKey.toUpperCase()) {
        return false;
      }
      if (!q) return true;
      return (
        t.title.toLowerCase().includes(q) ||
        t.artist.toLowerCase().includes(q) ||
        t.fileName.toLowerCase().includes(q) ||
        t.camelotKey.toLowerCase().includes(q)
      );
    });

    const dir = sortAsc ? 1 : -1;
    return [...base].sort((a, b) => {
      switch (sortKey) {
        case 'bpm':
          return (a.bpm - b.bpm) * dir;
        case 'key':
          return a.camelotKey.localeCompare(b.camelotKey) * dir;
        case 'lufs':
          return (a.integratedLufs - b.integratedLufs) * dir;
        case 'length':
          return (a.durationSeconds - b.durationSeconds) * dir;
        case 'artist':
          return a.artist.localeCompare(b.artist) * dir;
        default:
          return a.title.localeCompare(b.title) * dir;
      }
    });
  }, [q, sortAsc, sortKey, tracks, wheelFilterKey]);

  const diggerMatches = useMemo(() => {
    const terms = diggerQuery
      .toLowerCase()
      .split(/\s+/)
      .filter((w) => w.length > 1);
    return [...tracks]
      .map((t) => {
        let score = neighbors.has(t.camelotKey) ? 45 : 15;
        if (Math.abs(t.bpm - state.masterBpm) <= 4) score += 30;
        const hay = `${t.title} ${t.artist} ${t.fileName} ${t.camelotKey} ${t.bpm}`.toLowerCase();
        for (const term of terms) {
          if (hay.includes(term)) score += 15;
        }
        return { track: t, score: Math.min(99, score) };
      })
      .sort((a, b) => b.score - a.score);
  }, [diggerQuery, neighbors, state.masterBpm, tracks]);

  const selectedTrack =
    tracks.find((t) => t.id === state.selectedCrateTrackId) ?? filtered[0] ?? tracks[0] ?? null;

  const stopPreview = () => {
    const audio = previewAudioRef.current;
    if (audio) {
      audio.pause();
      audio.removeAttribute('src');
      audio.load();
    }
    setPreviewTrackId(null);
    setPreviewProgress(0);
  };

  useEffect(() => {
    if (!isActive && previewTrackId) {
      stopPreview();
    }
  }, [isActive, previewTrackId]);

  useEffect(() => {
    if (!previewTrackId) return;
    const trk = tracks.find((t) => t.id === previewTrackId);
    const dur = Math.max(10, trk?.durationSeconds ?? 180);
    const timer = window.setInterval(() => {
      const audio = previewAudioRef.current;
      if (audio && Number.isFinite(audio.duration) && audio.duration > 0) {
        setPreviewProgress(Math.min(1, audio.currentTime / audio.duration));
      } else {
        setPreviewProgress((p) => (p >= 1 ? 0 : Math.min(1, p + 0.1 / dur)));
      }
    }, 100);
    return () => window.clearInterval(timer);
  }, [previewTrackId, tracks]);

  useEffect(() => {
    return () => {
      const audio = previewAudioRef.current;
      if (audio) {
        audio.pause();
      }
    };
  }, []);

  const togglePreviewTrack = (track: TrackMetadata) => {
    if (previewTrackId === track.id) {
      stopPreview();
      return;
    }
    if (!previewAudioRef.current && typeof Audio !== 'undefined') {
      previewAudioRef.current = new Audio();
      previewAudioRef.current.crossOrigin = 'anonymous';
    }
    const audio = previewAudioRef.current;
    if (audio) {
      audio.src = `http://127.0.0.1:49200/preview/${encodeURIComponent(track.id)}`;
      audio.currentTime = Math.min(30, track.durationSeconds * 0.18);
      audio.onended = () => stopPreview();
      void audio.play().catch(() => {
        // Fallback silently in headless environments without audio autoplay
      });
    }
    setPreviewTrackId(track.id);
    setPreviewProgress(0.18);
  };

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortAsc((a) => !a);
    } else {
      setSortKey(key);
      setSortAsc(true);
    }
  };

  return (
    <main className="view-container-1600" aria-label="Library Crate and Harmonic Prep">
      <div className="crate-layout">
        {/* Left Source Tree */}
        <aside className="crate-sidebar" aria-label="Library Sources">
          <h2 className="pane-heading">Library Sources</h2>

          <div className="well-block">
            <input
              type="search"
              data-focus-trap="true"
              className="studio-input"
              aria-label="Search Library"
              placeholder="Search title, artist, key..."
              value={state.crateSearchQuery}
              onChange={(e) => store.setCrateSearchQuery(e.target.value)}
            />

            <div className="popover-btn-row">
              <button
                type="button"
                className="hw-btn"
                onClick={async () => {
                  const next = await engineBridge.openFilesDialog();
                  if (next.length > 0) onTracksImported?.(next);
                }}
              >
                + Import Files
              </button>
              <button
                type="button"
                className="hw-btn"
                onClick={async () => {
                  const next = await engineBridge.openFolderDialog();
                  if (next.length > 0) onTracksImported?.(next);
                }}
              >
                + Folder
              </button>
              <button
                type="button"
                className="hw-btn"
                onClick={async () => {
                  const next = await engineBridge.scanMusicFolder();
                  if (next.length > 0) onTracksImported?.(next);
                }}
              >
                Scan ~/Music
              </button>
            </div>
          </div>

          <div className="well-block">
            <div className="knob-row-compact">
              <span className="rotary-label">Local Crates</span>
              <span className="telemetry-num hw-pill">{tracks.length} tracks</span>
            </div>
            <span className="rotary-val">Auto-scanned from library &amp; demo crates</span>
            {wheelFilterKey && (
              <button
                type="button"
                className="hw-btn is-cue-active"
                onClick={() => setWheelFilterKey(null)}
              >
                Key Filter: {wheelFilterKey} (Clear)
              </button>
            )}
          </div>

          <div className="well-block">
            <div className="knob-row-compact">
              <span className="rotary-label">External Databases</span>
              <span className="readonly-status-chip">
                <LockGlyph size={11} />
                <span>Read-Only Safe</span>
              </span>
            </div>
            <dl className="dl-rail dl-rail-nowrap">
              <dt>Rekordbox USB / XML</dt>
              <dd>Standby</dd>
              <dt>Serato _Serato_</dt>
              <dd>Standby</dd>
              <dt>Traktor NML</dt>
              <dd>Standby</dd>
            </dl>
          </div>
        </aside>

        {/* Center Sortable Track Table */}
        <section className="crate-table-wrap" aria-label="Discovered Tracks">
          {filtered.length === 0 ? (
            <div className="quick-crate-empty">
              <span>No tracks match your search or Camelot filter.</span>
              <button
                type="button"
                className="hw-btn"
                onClick={() => {
                  store.setCrateSearchQuery('');
                  setWheelFilterKey(null);
                }}
              >
                Clear Filter
              </button>
            </div>
          ) : (
            <table className="crate-table">
              <colgroup>
                <col style={{ width: '26%' }} />
                <col style={{ width: '17%' }} />
                <col style={{ width: '88px' }} />
                <col style={{ width: '62px' }} />
                <col style={{ width: '50px' }} />
                <col style={{ width: '54px' }} />
                <col style={{ width: '58px' }} />
                <col style={{ width: '112px' }} />
              </colgroup>
              <thead>
                <tr>
                  <th>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('title')}>
                      Title {sortKey === 'title' ? (sortAsc ? '▲' : '▼') : ''}
                    </button>
                  </th>
                  <th>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('artist')}>
                      Artist {sortKey === 'artist' ? (sortAsc ? '▲' : '▼') : ''}
                    </button>
                  </th>
                  <th>Preview</th>
                  <th className="num-col">
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('bpm')}>
                      BPM {sortKey === 'bpm' ? (sortAsc ? '▲' : '▼') : ''}
                    </button>
                  </th>
                  <th>
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('key')}>
                      Key {sortKey === 'key' ? (sortAsc ? '▲' : '▼') : ''}
                    </button>
                  </th>
                  <th className="num-col">
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('lufs')}>
                      LUFS {sortKey === 'lufs' ? (sortAsc ? '▲' : '▼') : ''}
                    </button>
                  </th>
                  <th className="num-col">
                    <button type="button" className="th-sort-btn" onClick={() => toggleSort('length')}>
                      Length {sortKey === 'length' ? (sortAsc ? '▲' : '▼') : ''}
                    </button>
                  </th>
                  <th>Load</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((track) => {
                  const selected = selectedTrack?.id === track.id;
                  const compat = neighbors.has(track.camelotKey.toUpperCase());
                  return (
                    <tr
                      key={track.id}
                      draggable
                      onDragStart={(e) => {
                        e.dataTransfer.setData('application/x-opendj-track-id', track.id);
                        e.dataTransfer.effectAllowed = 'copy';
                      }}
                      className={selected ? 'is-selected' : ''}
                      onClick={() => store.setSelectedCrateTrack(track.id)}
                    >
                      <td title={track.title}>{track.title}</td>
                      <td title={track.artist}>{track.artist}</td>
                      <td>
                        <svg
                          width="80"
                          height="16"
                          viewBox="0 0 80 16"
                          aria-label={`${track.title} 3-band waveform preview`}
                        >
                          {Array.from({ length: 40 }, (_, idx) => {
                            const low = track.microWaveform[idx * 3] ?? 0.4;
                            const mid = track.microWaveform[idx * 3 + 1] ?? 0.3;
                            const high = track.microWaveform[idx * 3 + 2] ?? 0.2;
                            const hTotal = Math.max(2, Math.round(Math.max(low, mid, high) * 14));
                            const hLow = Math.max(1, Math.round(low * 9));
                            return (
                              <g key={idx}>
                                <rect
                                  x={idx * 2}
                                  y={8 - hTotal / 2}
                                  width="1.5"
                                  height={hTotal}
                                  fill="var(--wave-mid)"
                                />
                                <rect
                                  x={idx * 2}
                                  y={8 - hLow / 2}
                                  width="1.5"
                                  height={hLow}
                                  fill="var(--wave-low)"
                                />
                              </g>
                            );
                          })}
                        </svg>
                      </td>
                      <td className="num-col telemetry-num">{track.bpm.toFixed(2)}</td>
                      <td>
                        <span
                          className={`camelot-pill telemetry-num ${
                            compat ? 'is-harmonic-match' : ''
                          }`}
                        >
                          {track.camelotKey}
                        </span>
                      </td>
                      <td className="num-col telemetry-num">{track.integratedLufs.toFixed(1)}</td>
                      <td className="num-col telemetry-num">
                        {formatDuration(track.durationSeconds)}
                      </td>
                      <td>
                        <div className="crate-load-group">
                          <button
                            type="button"
                            className="hw-btn is-ghost-active crate-load-btn"
                            title={`Smoothly mix into ${track.title} now`}
                            onClick={(e) => {
                              e.stopPropagation();
                              store.mixNextNow(track.id);
                              store.setView('automix');
                            }}
                          >
                            Mix
                          </button>
                          {(['A', 'B'] as DeckId[]).map((deckId) => (
                            <button
                              key={deckId}
                              type="button"
                              className={`hw-btn crate-load-btn ${
                                state.decks[deckId].track?.id === track.id ? 'is-play-active' : ''
                              }`}
                              title={`Load ${track.fileName} to Deck ${deckId} (Pro Decks)`}
                              onClick={(e) => {
                                e.stopPropagation();
                                store.loadTrackToDeck(deckId, track, e.shiftKey);
                              }}
                            >
                              {deckId}
                            </button>
                          ))}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </section>

        {/* Right 12-Sector Concentric Radial Camelot Wheel & Matcher */}
        <aside className="crate-inspector" aria-label="Harmonic Graph and Crate Matcher">
          <div className="inspector-mode-tabs" role="tablist" aria-label="Crate Inspector Mode">
            <button
              type="button"
              role="tab"
              aria-selected={inspectorTab === 'harmonic'}
              className={`hw-btn ${inspectorTab === 'harmonic' ? 'is-play-active' : ''}`}
              onClick={() => setInspectorTab('harmonic')}
            >
              Harmonic Wheel
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={inspectorTab === 'digger'}
              className={`hw-btn ${inspectorTab === 'digger' ? 'is-ghost-active' : ''}`}
              onClick={() => setInspectorTab('digger')}
            >
              Match Finder
            </button>
          </div>

          {inspectorTab === 'harmonic' ? (
            <div className="well-block">
              <div className="knob-row-compact">
                <span className="rotary-label">Camelot Ring ({masterKey})</span>
                {wheelFilterKey && (
                  <button
                    type="button"
                    className="hw-btn"
                    onClick={() => setWheelFilterKey(null)}
                  >
                    All Keys
                  </button>
                )}
              </div>

              {/* 12-Sector Concentric Radial Camelot Wheel SVG (Outer B / Inner A) */}
              <svg
                width="248"
                height="248"
                viewBox="0 0 248 248"
                style={{ margin: '0 auto', display: 'block' }}
                aria-label="Interactive 12-Sector Concentric Camelot Wheel"
              >
                {Array.from({ length: 12 }, (_, i) => {
                  const num = i + 1;
                  const a0 = i * 30 - 15;
                  const a1 = i * 30 + 15;
                  const outerKey = `${num}B`;
                  const innerKey = `${num}A`;

                  const renderSector = (k: string, rIn: number, rOut: number, labelR: number) => {
                    const isMaster = k === masterKey;
                    const isCompat = neighbors.has(k);
                    const isFiltered = wheelFilterKey === k;
                    const midPt = polarPt(124, 124, labelR, i * 30);
                    return (
                      <g
                        key={k}
                        style={{ cursor: 'pointer' }}
                        onClick={() => setWheelFilterKey((prev) => (prev === k ? null : k))}
                      >
                        <path
                          d={describeSectorPath(124, 124, rIn, rOut, a0, a1)}
                          fill={
                            isMaster
                              ? 'var(--accent-play-soft)'
                              : isFiltered
                                ? 'var(--accent-cue-soft)'
                                : isCompat
                                  ? 'var(--accent-sync-soft)'
                                  : 'var(--surface-panel)'
                          }
                          stroke={
                            isMaster
                              ? 'var(--accent-play)'
                              : isFiltered
                                ? 'var(--accent-cue)'
                                : isCompat
                                  ? 'var(--accent-sync)'
                                  : 'var(--border-hairline)'
                          }
                          strokeWidth={isMaster || isFiltered ? '1.8' : '1'}
                        />
                        <text
                          x={midPt.x}
                          y={midPt.y + 3.5}
                          textAnchor="middle"
                          fontSize="11"
                          fontWeight="700"
                          fontFamily="var(--font-mono)"
                          fill={
                            isMaster
                              ? 'var(--accent-play-ink)'
                              : isCompat
                                ? 'var(--accent-sync-ink)'
                                : 'var(--ink-secondary)'
                          }
                        >
                          {k}
                        </text>
                      </g>
                    );
                  };

                  return (
                    <React.Fragment key={num}>
                      {renderSector(outerKey, 80, 118, 99)}
                      {renderSector(innerKey, 42, 79, 60)}
                    </React.Fragment>
                  );
                })}

                <circle
                  cx="124"
                  cy="124"
                  r="38"
                  fill="var(--surface-void)"
                  stroke="var(--border-control)"
                />
                <text
                  x="124"
                  y="121"
                  textAnchor="middle"
                  fontSize="14"
                  fontWeight="700"
                  fontFamily="var(--font-mono)"
                  fill="var(--accent-play-ink)"
                >
                  {masterKey}
                </text>
                <text
                  x="124"
                  y="136"
                  textAnchor="middle"
                  fontSize="11"
                  fontFamily="var(--font-ui)"
                  fill="var(--ink-muted)"
                >
                  DECK A
                </text>
              </svg>

              <dl className="dl-rail">
                <dt>Compatible Keys</dt>
                <dd className="telemetry-num">{Array.from(neighbors).join(' / ')}</dd>
                <dt>Tempo Window (±6%)</dt>
                <dd className="telemetry-num">
                  {(state.masterBpm * 0.94).toFixed(1)}–{(state.masterBpm * 1.06).toFixed(1)} BPM
                </dd>
              </dl>
            </div>
          ) : (
            <div className="well-block">
              <label className="rotary-label" htmlFor="crate-matcher-input">
                Filter by Title, Key, or BPM
              </label>
              <input
                id="crate-matcher-input"
                type="text"
                data-focus-trap="true"
                className="studio-input"
                value={diggerQuery}
                onChange={(e) => setDiggerQuery(e.target.value)}
                placeholder="Type keyword, BPM, or key..."
              />

              {diggerMatches.slice(0, 5).map(({ track, score }) => (
                <div
                  key={track.id}
                  className="well-block"
                  style={{ padding: 'var(--space-xs)' }}
                >
                  <div className="knob-row-compact">
                    <span
                      style={{
                        fontWeight: 'var(--weight-bold)',
                        fontSize: '12px',
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      {track.title}
                    </span>
                    <span className="camelot-pill telemetry-num">{score}%</span>
                  </div>
                  <div className="knob-row-compact">
                    <span className="telemetry-num rotary-val">
                      {track.camelotKey} · {track.bpm.toFixed(1)} BPM
                    </span>
                    <div className="crate-load-group">
                      <button
                        type="button"
                        className="hw-btn"
                        onClick={() => store.loadTrackToDeck('A', track, false)}
                      >
                        Load A
                      </button>
                      <button
                        type="button"
                        className="hw-btn"
                        onClick={() => store.loadTrackToDeck('B', track, false)}
                      >
                        Load B
                      </button>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </aside>
      </div>

      {/* Bottom Track Inspector & Waveform Preview Strip */}
      <footer className="library-footer-inspector" aria-label="Selected Track Inspector">
        {selectedTrack ? (
          <>
            <div className="library-footer-meta">
              <span className="camelot-pill telemetry-num">{selectedTrack.camelotKey}</span>
              <span className="library-footer-title">{selectedTrack.title}</span>
              <span className="rotary-val">{selectedTrack.artist}</span>
              <span className="telemetry-num hw-pill">{selectedTrack.bpm.toFixed(2)} BPM</span>
              <span className="telemetry-num hw-pill">
                {selectedTrack.integratedLufs.toFixed(1)} LUFS
              </span>
              <span className="telemetry-num hw-pill">
                {formatDuration(selectedTrack.durationSeconds)}
              </span>
            </div>

            <div
              className="library-footer-wave"
              onClick={(e) => {
                if (!selectedTrack) return;
                const rect = e.currentTarget.getBoundingClientRect();
                const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
                setPreviewProgress(ratio);
                const audio = previewAudioRef.current;
                if (audio && Number.isFinite(audio.duration) && audio.duration > 0) {
                  audio.currentTime = ratio * audio.duration;
                }
              }}
              title="Click waveform to scrub preview"
            >
              <svg width="100%" height="28" viewBox="0 0 120 28" preserveAspectRatio="none">
                {Array.from({ length: 40 }, (_, idx) => {
                  const low = selectedTrack.microWaveform[idx * 3] ?? 0.35;
                  const mid = selectedTrack.microWaveform[idx * 3 + 1] ?? 0.3;
                  const high = selectedTrack.microWaveform[idx * 3 + 2] ?? 0.2;
                  const hTotal = Math.max(3, Math.round(Math.max(low, mid, high) * 24));
                  const hLow = Math.max(2, Math.round(low * 14));
                  return (
                    <g key={idx}>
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
                {previewTrackId === selectedTrack.id && (
                  <line
                    x1={previewProgress * 120}
                    y1="0"
                    x2={previewProgress * 120}
                    y2="28"
                    stroke="var(--accent-cue)"
                    strokeWidth="1.5"
                  />
                )}
              </svg>
            </div>
          </>
        ) : (
          <span className="rotary-val">Select a track to inspect waveform &amp; load decks.</span>
        )}

        <div className="hud-right">
          {selectedTrack && (
            <>
              <button
                type="button"
                className={`hw-btn ${
                  previewTrackId === selectedTrack.id ? 'is-cue-active' : ''
                }`}
                aria-pressed={previewTrackId === selectedTrack.id}
                onClick={() => togglePreviewTrack(selectedTrack)}
              >
                {previewTrackId === selectedTrack.id ? (
                  <PauseGlyph size={11} />
                ) : (
                  <PlayGlyph size={11} />
                )}
                <span>{previewTrackId === selectedTrack.id ? 'Stop' : 'Audition'}</span>
              </button>
              <button
                type="button"
                className="hw-btn"
                onClick={() => store.loadTrackToDeck('A', selectedTrack, false)}
              >
                Load A
              </button>
              <button
                type="button"
                className="hw-btn"
                onClick={() => store.loadTrackToDeck('B', selectedTrack, false)}
              >
                Load B
              </button>
            </>
          )}
          <button
            type="button"
            className="hw-btn is-play-active"
            onClick={() => store.setView('automix')}
          >
            Back to AutoMix
          </button>
        </div>
      </footer>
    </main>
  );
};

import { areViewPropsEqualWhenActiveViewChanges } from '../App';

export const CrateView = React.memo(CrateViewInner, (prev, next) =>
  areViewPropsEqualWhenActiveViewChanges(prev, next, (a, b) => a.tracks === b.tracks),
);
