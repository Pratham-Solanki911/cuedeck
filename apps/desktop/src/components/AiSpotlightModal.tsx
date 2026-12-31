import React, { useEffect, useState } from 'react';
import { BoothEngineState, BoothStore, getDeckDisplayCamelot } from '../engine/boothStore';
import { engineBridge } from '../bridge/engineClient';
import { DeckId, TrackMetadata } from '../bridge/types';
import { CloseGlyph, CommandGlyph } from './Icons';

interface AiSpotlightModalProps {
  state: BoothEngineState;
  store: BoothStore;
  tracks: TrackMetadata[];
  aiInputRef: React.RefObject<HTMLInputElement | null>;
}

const PRESET_COMMANDS = [
  '16 bar bass swap A to B',
  '8 bar smooth blend B to A',
  'load harmonic match to B',
  'dub echo wash out A',
  'mute vocals on A',
];

function findHarmonicMatch(refKey: string, tracks: TrackMetadata[], excludeId?: string): TrackMetadata | null {
  const m = /^(\d{1,2})([AB])$/i.exec(refKey.trim());
  if (!m) return tracks.find((t) => t.id !== excludeId) ?? null;
  const num = parseInt(m[1], 10);
  const mode = m[2].toUpperCase();
  const prev = num === 1 ? 12 : num - 1;
  const next = num === 12 ? 1 : num + 1;
  const alt = mode === 'A' ? 'B' : 'A';
  const compat = new Set([`${num}${mode}`, `${prev}${mode}`, `${next}${mode}`, `${num}${alt}`]);
  return (
    tracks.find((t) => t.id !== excludeId && compat.has(t.camelotKey.toUpperCase())) ??
    tracks.find((t) => t.id !== excludeId) ??
    null
  );
}

export const AiSpotlightModal: React.FC<AiSpotlightModalProps> = ({
  state,
  store,
  tracks,
  aiInputRef,
}) => {
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (state.aiSpotlightOpen) {
      setStatusMsg(null);
      window.setTimeout(() => aiInputRef.current?.focus(), 10);
    }
  }, [aiInputRef, state.aiSpotlightOpen]);

  if (!state.aiSpotlightOpen) {
    return null;
  }

  const executeCommand = async (rawCmd: string) => {
    const q = rawCmd.trim();
    if (!q) return;
    const lower = q.toLowerCase();

    if (lower.includes('approve')) {
      store.approveGhostTransition();
      store.toggleAiSpotlight(false);
      return;
    }
    if (lower.includes('abort') || lower.includes('cancel')) {
      store.abortGhostTransition();
      store.toggleAiSpotlight(false);
      return;
    }
    if (lower.includes('harmonic match')) {
      const targetDeck: DeckId = lower.includes('to a') || lower.includes('on a') ? 'A' : 'B';
      const sourceDeck: DeckId = targetDeck === 'B' ? 'A' : 'B';
      const refKey = getDeckDisplayCamelot(state.decks[sourceDeck]);
      const match = findHarmonicMatch(refKey, tracks, state.decks[sourceDeck].track?.id);
      if (match) {
        const ok = store.loadTrackToDeck(targetDeck, match, false);
        setStatusMsg(
          ok
            ? `Loaded harmonic match "${match.title}" (${match.camelotKey}) to Deck ${targetDeck}.`
            : `On-Air Lock active on Deck ${targetDeck} — hold Shift to replace.`,
        );
      } else {
        setStatusMsg('No compatible harmonic track found in library.');
      }
      return;
    }
    if (lower.includes('echo') || lower.includes('wash')) {
      const targetDeck: DeckId = lower.includes(' b') ? 'B' : 'A';
      store.setDeckMixerParam(targetDeck, 'dubEchoSend', 0.65);
      setStatusMsg(`Set Dub Echo send to 65% on Deck ${targetDeck}.`);
      return;
    }
    if (lower.includes('mute') || lower.includes('solo') || lower.includes('unmute')) {
      const targetDeck: DeckId = lower.includes(' b') ? 'B' : 'A';
      const stem = lower.includes('drum')
        ? 'drums'
        : lower.includes('bass')
          ? 'bass'
          : lower.includes('other')
            ? 'other'
            : 'vocals';
      if (lower.includes('unmute')) {
        if (state.decks[targetDeck].stems[stem].muted) {
          store.toggleStemMute(targetDeck, stem, false);
        }
        setStatusMsg(`Unmuted ${stem} on Deck ${targetDeck}.`);
      } else if (lower.includes('solo')) {
        store.toggleStemMute(targetDeck, stem, true);
        setStatusMsg(`Soloed ${stem} on Deck ${targetDeck}.`);
      } else {
        if (!state.decks[targetDeck].stems[stem].muted) {
          store.toggleStemMute(targetDeck, stem, false);
        }
        setStatusMsg(`Muted ${stem} on Deck ${targetDeck}.`);
      }
      return;
    }
    if (
      lower.includes('swap') ||
      lower.includes('blend') ||
      lower.includes('transition') ||
      lower.includes('bar') ||
      lower.includes('stage')
    ) {
      const barMatch = /(\d+)\s*bar/.exec(lower);
      const bars = barMatch ? Math.max(1, Math.min(32, parseInt(barMatch[1], 10))) : 16;
      const bToA = lower.includes('b to a');
      store.stageGhostTransition({
        sourceDeck: bToA ? 'B' : 'A',
        targetDeck: bToA ? 'A' : 'B',
        durationBeats: bars * 4,
        headline: `${bars}-bar Ghost Mix (${bToA ? 'B -> A' : 'A -> B'})`,
      });
      store.toggleAiSpotlight(false);
      return;
    }

    setBusy(true);
    try {
      const prefs = await engineBridge.getPreferences();
      const endpoint = prefs?.aiEndpointUrl?.trim();
      if (!endpoint) {
        setStatusMsg('Staged default 16-bar Bass Swap preview (no external LLM endpoint configured).');
        store.stageGhostTransition();
        return;
      }

      const headers: Record<string, string> = { 'Content-Type': 'application/json' };
      if (prefs?.aiApiKey) {
        headers.Authorization = `Bearer ${prefs.aiApiKey}`;
      }
      const resp = await fetch(`${endpoint.replace(/\/$/, '')}/chat/completions`, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          model: prefs?.aiModelName || 'qwen2.5:7b',
          temperature: 0.1,
          messages: [
            {
              role: 'system',
              content:
                'Reply strictly with JSON: {"action":"stage_ghost","bars":16,"sourceDeck":"A","targetDeck":"B"} or {"action":"echo","deck":"A","send":0.5}.',
            },
            { role: 'user', content: q },
          ],
        }),
      });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const data = (await resp.json()) as {
        choices?: Array<{ message?: { content?: string } }>;
      };
      const text = data.choices?.[0]?.message?.content ?? '';
      const jsonMatch = /\{[\s\S]*\}/.exec(text);
      if (jsonMatch) {
        const parsed = JSON.parse(jsonMatch[0]) as Record<string, unknown>;
        if (parsed.action === 'echo') {
          const dk = parsed.deck === 'B' ? 'B' : 'A';
          store.setDeckMixerParam(dk, 'dubEchoSend', Number(parsed.send ?? 0.5));
          setStatusMsg(`Model applied Dub Echo on Deck ${dk}.`);
        } else {
          const bars = Math.max(4, Math.min(32, Number(parsed.bars ?? 16)));
          const src = parsed.sourceDeck === 'B' ? 'B' : 'A';
          const tgt = src === 'A' ? 'B' : 'A';
          store.stageGhostTransition({
            sourceDeck: src,
            targetDeck: tgt,
            durationBeats: bars * 4,
            headline: `${bars}-bar AI Ghost Mix (${src} -> ${tgt})`,
          });
          store.toggleAiSpotlight(false);
        }
      } else {
        store.stageGhostTransition();
        store.toggleAiSpotlight(false);
      }
    } catch {
      store.stageGhostTransition();
      setStatusMsg('Local LLM unreachable — staged 16-bar Bass Swap Ghost preview.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      className="modal-backdrop spotlight-backdrop"
      role="presentation"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) {
          store.toggleAiSpotlight(false);
        }
      }}
    >
      <div
        className="ai-spotlight-dialog"
        role="dialog"
        aria-modal="true"
        aria-label="AI Command Spotlight"
      >
        <form
          className="spotlight-input-row"
          onSubmit={(e) => {
            e.preventDefault();
            void executeCommand(state.aiCommandQuery);
          }}
        >
          <CommandGlyph size={15} />
          <input
            ref={aiInputRef}
            type="text"
            data-focus-trap="true"
            className="spotlight-input"
            aria-label="AI Command Input"
            placeholder='Type a mix command, e.g. "16 bar bass swap"'
            value={state.aiCommandQuery}
            onChange={(e) => store.setAiCommandQuery(e.target.value)}
          />
          <button type="submit" className="hw-btn is-ghost-active" disabled={busy}>
            {busy ? 'Running...' : 'Run'}
          </button>
          <button
            type="button"
            className="hw-btn"
            aria-label="Close AI Spotlight"
            onClick={() => store.toggleAiSpotlight(false)}
          >
            <CloseGlyph size={12} />
          </button>
        </form>

        <div className="spotlight-presets">
          {PRESET_COMMANDS.map((cmd, idx) => (
            <button
              key={cmd}
              type="button"
              className="hw-btn spotlight-preset-chip"
              onClick={() => {
                store.setAiCommandQuery(cmd);
                void executeCommand(cmd);
              }}
            >
              <span className="preset-num telemetry-num">{idx + 1}</span>
              <span>{cmd}</span>
            </button>
          ))}
        </div>

        {statusMsg && (
          <div className="spotlight-status" role="status">
            {statusMsg}
          </div>
        )}
      </div>
    </div>
  );
};
