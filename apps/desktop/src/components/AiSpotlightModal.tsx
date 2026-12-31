import React, { useEffect, useState } from 'react';
import { BoothEngineState, BoothStore } from '../engine/boothStore';
import { engineBridge } from '../bridge/engineClient';
import {
  AiAgentStep,
  AiProviderId,
  TrackMetadata,
  TransitionAnalysisResult,
} from '../bridge/types';
import { CloseGlyph, CommandGlyph } from './Icons';

interface AiSpotlightModalProps {
  state: BoothEngineState;
  store: BoothStore;
  tracks: TrackMetadata[];
  aiInputRef: React.RefObject<HTMLInputElement | null>;
}

const MISSION_COMMANDS = [
  'Auto-Choreograph Stem & Echo Mix (A -> B)',
  'Find & Load Best Non-Clashing Next Track',
  'Fix Vocal & Bass Clash (Enable Auto-Carve + Align Bars)',
  'Architect Full Crate Mix into Arrange Timeline',
];

const PROVIDER_LABELS: Record<AiProviderId, string> = {
  acoustic_solver: 'Acoustic Solver',
  anthropic: 'Claude',
  openai: 'OpenAI',
  gemini: 'Gemini',
  openrouter: 'OpenRouter',
  ollama: 'Ollama',
};

const TOOL_DISPLAY_NAMES: Record<string, string> = {
  get_live_state: 'Inspected Booth State',
  list_library_tracks: 'Scanned Track Library',
  get_track_acoustic_dna: 'Analyzed Bar Acoustic DNA',
  analyze_transition_compatibility: 'Analyzed Compatibility',
  stage_custom_ghost_choreography: 'Staged AI Stem Choreography',
  set_ai_auto_carve: 'Armed Cross-Deck Auto-Carve',
  architect_full_set_mix: 'Architected Full Set Mix',
  load_track_to_deck: 'Loaded Deck Track',
  seek_deck_to_bar: 'Aligned Deck Cue Bar',
  set_deck_key_shift: 'Adjusted Harmonic Key-Shift',
  set_mixer_params: 'Updated Mixer Parameters',
  stage_ghost_transition: 'Staged Ghost Transition',
  approve_staged_transition: 'Approved Staged Mix',
  abort_transition: 'Aborted Transition',
};

interface NormalizedTraceCard {
  key: string;
  toolName: string;
  title: string;
  headline: string;
  pending: boolean;
  rawPayload?: string;
}

function extractJsonObject(raw: string): { parsed: Record<string, unknown> | null; prettyJson?: string } {
  const trimmed = raw.trim();
  const braceIdx = trimmed.indexOf('{');
  if (braceIdx < 0) return { parsed: null };
  const candidate = trimmed.slice(braceIdx).replace(/…$/, '');
  try {
    const parsed = JSON.parse(candidate) as Record<string, unknown>;
    return { parsed, prettyJson: JSON.stringify(parsed, null, 2) };
  } catch {
    return { parsed: null, prettyJson: candidate };
  }
}

function formatFriendlyResult(toolName: string, rawSummary: string): { headline: string; rawPayload?: string } {
  const { parsed, prettyJson } = extractJsonObject(rawSummary);
  if (!parsed) {
    const prefix = `${toolName}:`;
    const cleaned = rawSummary.startsWith(prefix)
      ? rawSummary.slice(prefix.length).trim()
      : rawSummary.trim();
    return { headline: cleaned || 'Completed', rawPayload: prettyJson };
  }

  switch (toolName) {
    case 'get_live_state': {
      const bpm = typeof parsed.masterBpm === 'number' ? parsed.masterBpm.toFixed(1) : '--';
      const decks = parsed.decks as Record<string, { track?: { title?: string } }> | undefined;
      const aTitle = decks?.A?.track?.title ?? 'Empty';
      const bTitle = decks?.B?.track?.title ?? 'Empty';
      return { headline: `${bpm} BPM · A: ${aTitle} · B: ${bTitle}`, rawPayload: prettyJson };
    }
    case 'list_library_tracks': {
      const tracksArr = Array.isArray(parsed.tracks) ? parsed.tracks : [];
      return { headline: `${tracksArr.length} tracks indexed with Camelot & BPM`, rawPayload: prettyJson };
    }
    case 'get_track_acoustic_dna': {
      const bars = Array.isArray(parsed.acousticBars) ? parsed.acousticBars.length : 0;
      const inBar = parsed.optimalMixInBar ?? '--';
      const outBar = parsed.optimalMixOutBar ?? '--';
      return { headline: `${bars} bars profiled · Mix-In Bar ${inBar} · Mix-Out Bar ${outBar}`, rawPayload: prettyJson };
    }
    case 'analyze_transition_compatibility': {
      const rel = String(parsed.harmonicRelation ?? 'Harmonic check');
      const outBar = parsed.recommendedOutBar ?? '--';
      const inBar = parsed.recommendedInBar ?? '--';
      const clashBars = Array.isArray(parsed.vocalClashBars) ? parsed.vocalClashBars.length : 0;
      return {
        headline: `${rel} · Bar ${outBar} -> ${inBar} · ${clashBars} vocal clash bars`,
        rawPayload: prettyJson,
      };
    }
    case 'set_ai_auto_carve': {
      const enabled = parsed.enabled === false ? 'OFF' : 'ON';
      const vDuck = Math.abs(Number(parsed.vocalDuckDb ?? 3.5)).toFixed(1);
      const bDuck = Math.abs(Number(parsed.bassDuckDb ?? 4.0)).toFixed(1);
      return {
        headline: `Auto-Carve ${enabled} · Vocal -${vDuck} dB · Bass -${bDuck} dB`,
        rawPayload: prettyJson,
      };
    }
    case 'stage_custom_ghost_choreography': {
      const txId = String(parsed.txId ?? 'staged');
      return { headline: `Staged Ghost choreography (${txId})`, rawPayload: prettyJson };
    }
    case 'architect_full_set_mix': {
      const count = Array.isArray(parsed.transitions) ? parsed.transitions.length : 0;
      const avg = parsed.averageHarmonicScore ?? '--';
      return { headline: `${count} transitions sequenced · Avg match ${avg}%`, rawPayload: prettyJson };
    }
    case 'load_track_to_deck':
    case 'seek_deck_to_bar':
    case 'set_deck_key_shift': {
      const msg = typeof parsed.message === 'string'
        ? parsed.message
        : parsed.ok
          ? 'Applied safely'
          : String(parsed.error ?? 'Completed');
      return { headline: msg, rawPayload: prettyJson };
    }
    default:
      return { headline: typeof parsed.message === 'string' ? parsed.message : 'Completed', rawPayload: prettyJson };
  }
}

function mergeUniqueAgentSteps(prev: AiAgentStep[], incoming: AiAgentStep[]): AiAgentStep[] {
  const map = new Map<string, AiAgentStep>();
  for (const s of prev) {
    map.set(s.id, s);
  }
  for (const s of incoming) {
    map.set(s.id, s);
  }
  return Array.from(map.values()).slice(-24);
}

function buildCompactTraceCards(steps: AiAgentStep[]): NormalizedTraceCard[] {
  const cards: NormalizedTraceCard[] = [];
  for (const step of steps) {
    if (step.stepType === 'assistant_text') continue;
    const toolName = step.toolName ?? 'agent_step';
    const title = TOOL_DISPLAY_NAMES[toolName] ?? toolName;

    if (step.stepType === 'tool_call') {
      cards.push({
        key: step.id,
        toolName,
        title,
        headline: step.summary,
        pending: true,
      });
    } else if (step.stepType === 'tool_result') {
      const { headline, rawPayload } = formatFriendlyResult(toolName, step.summary);
      // Update the latest matching pending card for this toolName so each tool turn renders once
      let matched = false;
      for (let i = cards.length - 1; i >= 0; i--) {
        if (cards[i].toolName === toolName && cards[i].pending) {
          cards[i] = {
            ...cards[i],
            headline,
            pending: false,
            rawPayload,
          };
          matched = true;
          break;
        }
      }
      if (!matched) {
        cards.push({
          key: step.id,
          toolName,
          title,
          headline,
          pending: false,
          rawPayload,
        });
      }
    }
  }
  return cards;
}

export const AiSpotlightModal: React.FC<AiSpotlightModalProps> = ({
  state,
  store,
  tracks,
  aiInputRef,
}) => {
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [agentSteps, setAgentSteps] = useState<AiAgentStep[]>([]);
  const [analysis, setAnalysis] = useState<TransitionAnalysisResult | null>(null);
  const [provider, setProvider] = useState<AiProviderId>('acoustic_solver');

  useEffect(() => {
    if (!state.aiSpotlightOpen) return;
    setStatusMsg(null);
    setAgentSteps([]);
    window.setTimeout(() => aiInputRef.current?.focus(), 10);

    void engineBridge.getPreferences().then((p) => {
      if (p?.aiProvider) setProvider(p.aiProvider);
    });

    void engineBridge
      .analyzeTransition('A', 'B', state.decks.A.track, state.decks.B.track, 16)
      .then((res) => setAnalysis(res));
  }, [aiInputRef, state.aiSpotlightOpen, state.decks.A.track, state.decks.B.track]);

  useEffect(() => {
    return engineBridge.onAiStep((step) => {
      setAgentSteps((prev) => mergeUniqueAgentSteps(prev, [step]));
    });
  }, []);

  if (!state.aiSpotlightOpen) {
    return null;
  }

  const applyOptimalChoreography = () => {
    if (!analysis) {
      store.stageGhostTransition();
      store.toggleAiSpotlight(false);
      return;
    }
    if (analysis.recommendAutoCarve && !state.autoCarve.enabled) {
      store.setAutoCarve(true, 3.5, 4.0);
    }
    if (analysis.recommendedKeyShiftSemitones !== 0) {
      const targetShift = analysis.recommendedKeyShiftSemitones;
      const curShift = state.decks.B.keyShiftSemitones;
      store.stepKeyShift('B', targetShift - curShift);
    }
    store.stageCustomChoreography({
      sourceDeck: 'A',
      targetDeck: 'B',
      durationBeats: analysis.overlapBars * 4,
      headline: `${analysis.overlapBars}-Bar AI Stem Choreography (Bar ${analysis.recommendedOutBar} -> ${analysis.recommendedInBar})`,
      points: analysis.points,
      choreographyLanes: analysis.choreographyLanes,
      vocalClashScore: analysis.resolvedVocalClashScore,
      autoCarveRecommended: analysis.recommendAutoCarve,
    });
    store.toggleAiSpotlight(false);
  };

  const executeCommand = async (rawCmd: string) => {
    const q = rawCmd.trim();
    if (!q) return;

    setBusy(true);
    setAgentSteps([]);
    setStatusMsg(null);
    try {
      const prefs = await engineBridge.getPreferences();
      const activeProv: AiProviderId = prefs?.aiProvider ?? provider ?? 'acoustic_solver';
      setProvider(activeProv);

      const res = await engineBridge.runAiAgent({
        prompt: q,
        provider: activeProv,
        endpointUrl: prefs?.aiEndpointUrl,
        modelName: prefs?.aiModelName,
      });
      if (res.steps.length > 0) {
        setAgentSteps((prev) => mergeUniqueAgentSteps(prev, res.steps));
      }

      // Refresh live acoustic compatibility card after agent mutations
      const updatedAnalysis = await engineBridge.analyzeTransition(
        'A',
        'B',
        state.decks.A.track,
        state.decks.B.track,
        16,
      );
      setAnalysis(updatedAnalysis);

      const rationaleNorm = (updatedAnalysis?.rationale ?? '').trim();
      const assistantNorm = res.assistantText.trim();
      const distinctActionMsg =
        rationaleNorm && assistantNorm === rationaleNorm
          ? updatedAnalysis
            ? `Action complete via ${PROVIDER_LABELS[activeProv]}: Staged AI Ghost choreography (Bar ${updatedAnalysis.recommendedOutBar} -> ${updatedAnalysis.recommendedInBar}). Press Enter to arm or Esc to abort.`
            : `Action complete via ${PROVIDER_LABELS[activeProv]}: Staged AI Ghost choreography. Press Enter to arm or Esc to abort.`
          : assistantNorm;
      setStatusMsg(distinctActionMsg);

      if (q.toLowerCase().includes('arrange timeline') || q.toLowerCase().includes('full crate')) {
        await engineBridge.architectSet(tracks, 16);
        store.toggleAiSpotlight(false);
        store.setView('F3');
      }
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'AI Co-Pilot execution failed');
    } finally {
      setBusy(false);
    }
  };

  const clashBarsCount = analysis?.vocalClashBars.length ?? 0;
  const traceCards = buildCompactTraceCards(agentSteps);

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
        aria-label="CueDeck AI DJ Co-Pilot"
      >
        {/* Live Deck A -> Deck B Acoustic Compatibility & Vocal-Clash Guard Card */}
        <section className="copilot-compat-card" aria-label="Deck A to Deck B Acoustic Compatibility">
          <div className="knob-row-compact">
            <span className="rotary-label">
              Deck A -&gt; Deck B Acoustic Compatibility
            </span>
            <div className="hud-right">
              <span className="hw-pill telemetry-num">
                Brain: {PROVIDER_LABELS[provider]}
              </span>
              <button
                type="button"
                className="hw-btn"
                onClick={() => {
                  store.toggleAiSpotlight(false);
                  store.openPreferences('ai');
                }}
              >
                Configure AI Brain...
              </button>
            </div>
          </div>

          {analysis ? (
            <>
              <div className="copilot-badges-row">
                <span className="hw-pill is-play-active telemetry-num">
                  {analysis.harmonicRelation} ({analysis.harmonicScore}%)
                </span>
                <span
                  className={`hw-pill telemetry-num ${
                    clashBarsCount === 0 ? 'is-play-active' : 'is-cue-active'
                  }`}
                >
                  {clashBarsCount === 0
                    ? `0 Vocal Clashes at Bar ${analysis.recommendedOutBar} -> Bar ${analysis.recommendedInBar}`
                    : `Vocal Collision on ${clashBarsCount} Bars — Auto-Carve Recommended`}
                </span>
                <span className="hw-pill telemetry-num">
                  Optimal Out Bar {analysis.recommendedOutBar} · In Bar {analysis.recommendedInBar}
                </span>
              </div>
              <div className="knob-row-compact">
                <span className="rotary-val">{analysis.rationale}</span>
                <button
                  type="button"
                  className="hw-btn is-ghost-active"
                  onClick={applyOptimalChoreography}
                >
                  Auto-Choreograph Optimal Stem Mix
                </button>
              </div>
            </>
          ) : (
            <span className="rotary-val">
              Load two tracks onto Decks A &amp; B to inspect vocal clash and harmonic alignment.
            </span>
          )}
        </section>

        {/* Multi-Turn AI DJ Agent Prompt */}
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
            placeholder='Ask CueDeck AI Co-Pilot (e.g. "16 bar stem swap avoiding vocal clash")'
            value={state.aiCommandQuery}
            onChange={(e) => store.setAiCommandQuery(e.target.value)}
          />
          <button type="submit" className="hw-btn is-ghost-active" disabled={busy}>
            {busy ? 'Thinking...' : 'Run Agent'}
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

        {/* High-Value AI DJ Mission Buttons */}
        <div className="spotlight-presets">
          {MISSION_COMMANDS.map((cmd, idx) => (
            <button
              key={cmd}
              type="button"
              className="hw-btn spotlight-preset-chip"
              disabled={busy}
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

        {/* Clean Deduplicated Linear-Style Agent Step Trace */}
        {traceCards.length > 0 && (
          <div className="agent-trace-list" aria-label="AI Agent Tool Trace">
            {traceCards.map((card) => (
              <div
                key={card.key}
                className={`agent-step-card ${card.pending ? 'is-pending' : 'is-done'}`}
              >
                <div className="agent-step-header">
                  <span className="agent-step-check telemetry-num">
                    {card.pending ? '…' : '✓'}
                  </span>
                  <span className="agent-step-title">{card.title}</span>
                  <span className="agent-step-summary telemetry-num">{card.headline}</span>
                </div>
                {card.rawPayload && (
                  <details className="agent-payload-details">
                    <summary className="agent-payload-toggle telemetry-num">Payload</summary>
                    <pre className="agent-payload-pre telemetry-num">{card.rawPayload}</pre>
                  </details>
                )}
              </div>
            ))}
          </div>
        )}

        {statusMsg && (
          <div className="spotlight-status" role="status">
            {statusMsg}
          </div>
        )}
      </div>
    </div>
  );
};
