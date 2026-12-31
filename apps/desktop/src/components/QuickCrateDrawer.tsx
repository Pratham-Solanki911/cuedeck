import React, { useMemo, useState } from 'react';
import {
  BoothEngineState,
  BoothStore,
  getDeckDisplayCamelot,
} from '../engine/boothStore';
import { engineBridge } from '../bridge/engineClient';
import { DeckId, TrackMetadata } from '../bridge/types';
import { ChevronGlyph } from './Icons';

interface QuickCrateDrawerProps {
  state: BoothEngineState;
  store: BoothStore;
  tracks: TrackMetadata[];
  searchInputRef: React.RefObject<HTMLInputElement | null>;
  onTracksImported: (nextTracks: TrackMetadata[]) => void;
}

function getHarmonicSet(refKey: string): Set<string> {
  const m = /^(\d{1,2})([AB])$/i.exec(refKey.trim());
  if (!m) return new Set();
  const num = parseInt(m[1], 10);
  const mode = m[2].toUpperCase();
  const prev = num === 1 ? 12 : num - 1;
  const next = num === 12 ? 1 : num + 1;
  const alt = mode === 'A' ? 'B' : 'A';
  return new Set([`${num}${mode}`, `${prev}${mode}`, `${next}${mode}`, `${num}${alt}`]);
}

function formatDur(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

export const QuickCrateDrawer: React.FC<QuickCrateDrawerProps> = ({
  state,
  store,
  tracks,
  searchInputRef,
  onTracksImported,
}) => {
  const [harmonicOnly, setHarmonicOnly] = useState(false);

  const refDeck =
    state.decks.A.transportState === 'PLAYING_LATCHED' ? state.decks.A : state.decks.B.transportState === 'PLAYING_LATCHED' ? state.decks.B : state.decks.A;
  const refKey = getDeckDisplayCamelot(refDeck);
  const compatSet = useMemo(() => getHarmonicSet(refKey), [refKey]);

  const q = state.crateSearchQuery.trim().toLowerCase();
  const filtered = tracks.filter((t) => {
    if (harmonicOnly && !compatSet.has(t.camelotKey.toUpperCase())) {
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

  const targetDecks: DeckId[] = state.fourDeckMode ? ['A', 'B', 'C', 'D'] : ['A', 'B'];

  const handleImportFiles = async () => {
    const next = await engineBridge.openFilesDialog();
    if (next.length > 0) {
      onTracksImported(next);
    }
  };

  return (
    <div className={`quick-crate-shell ${state.quickCrateOpen ? 'is-open' : ''}`}>
      {/* Slim 24px Handle */}
      <div className="quick-crate-handle-bar">
        <button
          type="button"
          className="quick-crate-toggle"
          aria-expanded={state.quickCrateOpen}
          onClick={() => store.toggleQuickCrate()}
        >
          <ChevronGlyph direction={state.quickCrateOpen ? 'down' : 'up'} size={11} />
          <span>Quick Crate</span>
          <span className="telemetry-num quick-crate-count">({tracks.length})</span>
          <span className="quick-crate-hint">Tab</span>
        </button>

        {state.quickCrateOpen && (
          <div className="quick-crate-tools">
            <input
              ref={searchInputRef}
              type="search"
              data-focus-trap="true"
              className="studio-input quick-crate-search"
              aria-label="Quick Crate Search (Ctrl+F)"
              placeholder="Search title, artist, key..."
              value={state.crateSearchQuery}
              onChange={(e) => store.setCrateSearchQuery(e.target.value)}
            />

            <button
              type="button"
              className={`hw-btn ${harmonicOnly ? 'is-play-active' : ''}`}
              aria-pressed={harmonicOnly}
              onClick={() => setHarmonicOnly((v) => !v)}
              title={`Filter tracks harmonically compatible with ${refKey}`}
            >
              Harmonic ({refKey})
            </button>

            <button
              type="button"
              className="hw-btn"
              onClick={() => void handleImportFiles()}
            >
              + Import Audio Files
            </button>
          </div>
        )}
      </div>

      {state.quickCrateOpen && (
        <div className="quick-crate-body">
          {filtered.length === 0 ? (
            <div className="quick-crate-empty">
              <span>No tracks match current filter.</span>
              <button
                type="button"
                className="hw-btn"
                onClick={() => {
                  store.setCrateSearchQuery('');
                  setHarmonicOnly(false);
                }}
              >
                Clear Filter
              </button>
            </div>
          ) : (
            <table className="crate-table quick-crate-table">
              <colgroup>
                <col style={{ width: '36%' }} />
                <col style={{ width: '24%' }} />
                <col style={{ width: '64px' }} />
                <col style={{ width: '54px' }} />
                <col style={{ width: '60px' }} />
                <col style={{ width: state.fourDeckMode ? '132px' : '118px' }} />
              </colgroup>
              <tbody>
                {filtered.map((t) => {
                  const compat = compatSet.has(t.camelotKey.toUpperCase());
                  return (
                    <tr
                      key={t.id}
                      draggable
                      onDragStart={(e) => {
                        e.dataTransfer.setData('application/x-opendj-track-id', t.id);
                        e.dataTransfer.effectAllowed = 'copy';
                      }}
                      className={state.selectedCrateTrackId === t.id ? 'is-selected' : ''}
                      onClick={() => store.setSelectedCrateTrack(t.id)}
                    >
                      <td title={t.title}>{t.title}</td>
                      <td title={t.artist} className="muted-cell">
                        {t.artist}
                      </td>
                      <td className="num-col telemetry-num">{t.bpm.toFixed(2)}</td>
                      <td>
                        <span
                          className={`camelot-pill telemetry-num ${
                            compat ? 'is-harmonic-match' : ''
                          }`}
                        >
                          {t.camelotKey}
                        </span>
                      </td>
                      <td className="num-col telemetry-num">{formatDur(t.durationSeconds)}</td>
                      <td>
                        <div className="crate-load-group">
                          {targetDecks.map((deckId) => (
                            <button
                              key={deckId}
                              type="button"
                              className={`hw-btn ${
                                state.decks[deckId].track?.id === t.id ? 'is-play-active' : ''
                              }`}
                              onClick={(e) => {
                                e.stopPropagation();
                                store.loadTrackToDeck(deckId, t, e.shiftKey);
                              }}
                            >
                              {targetDecks.length === 2 ? `Load ${deckId}` : deckId}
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
        </div>
      )}
    </div>
  );
};
