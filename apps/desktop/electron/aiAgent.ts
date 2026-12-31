import { app, safeStorage } from 'electron';
import * as fs from 'node:fs';
import * as path from 'node:path';
import {
  AiAgentRunRequest,
  AiAgentRunResponse,
  AiAgentStep,
  AiProviderId,
} from '../src/bridge/types';
import { MCP_TOOLS_LIST, McpJsonRpcRouter } from './mcpServer';

const DEFAULT_PROVIDER_ENDPOINTS: Record<AiProviderId, string> = {
  acoustic_solver: '',
  anthropic: 'https://api.anthropic.com/v1/messages',
  openai: 'https://api.openai.com/v1/chat/completions',
  gemini: 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions',
  openrouter: 'https://openrouter.ai/api/v1/chat/completions',
  ollama: 'http://127.0.0.1:11434/v1/chat/completions',
};

const DEFAULT_PROVIDER_MODELS: Record<AiProviderId, string> = {
  acoustic_solver: 'cuedeck-acoustic-v2',
  anthropic: 'claude-sonnet-4-20250514',
  openai: 'gpt-4.1-mini',
  gemini: 'gemini-2.5-flash',
  openrouter: 'anthropic/claude-sonnet-4',
  ollama: 'qwen2.5:7b',
};

function getSecretsFilePath(): string {
  try {
    return path.join(app.getPath('userData'), 'cuedeck-secrets.bin');
  } catch {
    return path.join(process.cwd(), 'cuedeck-secrets.bin');
  }
}

function readSecretsMap(): Record<string, string> {
  const file = getSecretsFilePath();
  if (!fs.existsSync(file)) return {};
  try {
    const buf = fs.readFileSync(file);
    let jsonStr: string;
    if (safeStorage && typeof safeStorage.isEncryptionAvailable === 'function' && safeStorage.isEncryptionAvailable()) {
      jsonStr = safeStorage.decryptString(buf);
    } else {
      jsonStr = Buffer.from(buf.toString('utf8'), 'base64').toString('utf8');
    }
    const parsed = JSON.parse(jsonStr);
    return parsed && typeof parsed === 'object' ? (parsed as Record<string, string>) : {};
  } catch {
    return {};
  }
}

function writeSecretsMap(map: Record<string, string>): void {
  const file = getSecretsFilePath();
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const jsonStr = JSON.stringify(map);
  if (safeStorage && typeof safeStorage.isEncryptionAvailable === 'function' && safeStorage.isEncryptionAvailable()) {
    fs.writeFileSync(file, safeStorage.encryptString(jsonStr));
  } else {
    fs.writeFileSync(file, Buffer.from(jsonStr, 'utf8').toString('base64'), 'utf8');
  }
}

export function saveEncryptedApiKey(
  provider: AiProviderId,
  apiKey: string,
): { ok: boolean; keyStored: boolean; masked?: string; error?: string } {
  const trimmed = apiKey.trim();
  if (!trimmed) {
    return { ok: false, keyStored: false, error: 'API key cannot be empty.' };
  }
  const map = readSecretsMap();
  map[provider] = trimmed;
  writeSecretsMap(map);
  const masked = trimmed.length > 6 ? `••••${trimmed.slice(-4)}` : '••••';
  return { ok: true, keyStored: true, masked };
}

export function clearEncryptedApiKey(provider: AiProviderId): { ok: boolean } {
  const map = readSecretsMap();
  delete map[provider];
  writeSecretsMap(map);
  return { ok: true };
}

export function getApiKeyStatus(provider: AiProviderId): { keyStored: boolean; masked?: string } {
  const map = readSecretsMap();
  const key = map[provider];
  if (!key) return { keyStored: false };
  return { keyStored: true, masked: key.length > 6 ? `••••${key.slice(-4)}` : '••••' };
}

export function getDecryptedApiKey(provider: AiProviderId): string | null {
  const map = readSecretsMap();
  return map[provider] ?? null;
}

export async function testAiProviderConnection(
  provider: AiProviderId,
  endpointUrl?: string,
  modelName?: string,
): Promise<{ ok: boolean; message: string }> {
  if (provider === 'acoustic_solver') {
    return { ok: true, message: 'Built-in Acoustic Solver ready (0 ms offline).' };
  }
  const key = getDecryptedApiKey(provider);
  if (provider !== 'ollama' && !key) {
    return { ok: false, message: `No encrypted API key stored for ${provider}.` };
  }

  const targetModel = modelName?.trim() || DEFAULT_PROVIDER_MODELS[provider];
  try {
    if (provider === 'ollama') {
      const base = (endpointUrl?.trim() || 'http://127.0.0.1:11434').replace(/\/v1.*$/, '');
      const resp = await fetch(`${base}/api/tags`);
      if (!resp.ok) {
        return { ok: false, message: `Ollama HTTP ${resp.status}` };
      }
      return { ok: true, message: `Connected to local Ollama (${targetModel}).` };
    }

    if (provider === 'anthropic') {
      const url = endpointUrl?.trim() || DEFAULT_PROVIDER_ENDPOINTS.anthropic;
      const resp = await fetch(url, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'x-api-key': key!,
          'anthropic-version': '2023-06-01',
        },
        body: JSON.stringify({
          model: targetModel,
          max_tokens: 16,
          messages: [{ role: 'user', content: 'Reply OK' }],
        }),
      });
      if (!resp.ok) {
        return { ok: false, message: `Anthropic HTTP ${resp.status}` };
      }
      return { ok: true, message: `Anthropic verified (${targetModel}).` };
    }

    const base = (endpointUrl?.trim() || DEFAULT_PROVIDER_ENDPOINTS[provider]).replace(/\/$/, '');
    const url = base.endsWith('/chat/completions') ? base : `${base}/chat/completions`;
    const resp = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${key}`,
      },
      body: JSON.stringify({
        model: targetModel,
        max_tokens: 16,
        messages: [{ role: 'user', content: 'Reply OK' }],
      }),
    });
    if (!resp.ok) {
      return { ok: false, message: `${provider} HTTP ${resp.status}` };
    }
    return { ok: true, message: `${provider} verified (${targetModel}).` };
  } catch (err) {
    return {
      ok: false,
      message: err instanceof Error ? err.message : 'Connection failed',
    };
  }
}

async function callMcpTool(
  router: McpJsonRpcRouter,
  name: string,
  args: Record<string, unknown>,
): Promise<{ isError: boolean; text: string; data?: Record<string, unknown> }> {
  const resp = await router.handleRpc({
    jsonrpc: '2.0',
    id: `agent-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    method: 'tools/call',
    params: { name, arguments: args },
  });
  const res = (resp?.result ?? {}) as {
    isError?: boolean;
    content?: Array<{ type: string; text: string }>;
  };
  const text = (res.content ?? []).map((c) => c.text).join('\n') || '';
  let parsed: Record<string, unknown> | undefined;
  try {
    parsed = JSON.parse(text) as Record<string, unknown>;
  } catch {
    parsed = undefined;
  }
  return { isError: Boolean(res.isError), text, data: parsed };
}

function summarizeToolResult(toolName: string, text: string): string {
  const compact = text.replace(/\s+/g, ' ').trim();
  return `${toolName}: ${compact.slice(0, 140)}${compact.length > 140 ? '…' : ''}`;
}

async function runBuiltInAcousticSolverAgent(
  prompt: string,
  router: McpJsonRpcRouter,
  emitStep: (step: AiAgentStep) => void,
): Promise<AiAgentRunResponse> {
  const steps: AiAgentStep[] = [];
  const pushStep = (step: Omit<AiAgentStep, 'id' | 'timestampMs'>) => {
    const full: AiAgentStep = {
      ...step,
      id: `step-${Date.now()}-${steps.length + 1}`,
      timestampMs: Date.now(),
    };
    steps.push(full);
    emitStep(full);
  };

  const lower = prompt.toLowerCase();

  // Step 1: Always inspect live booth state first
  pushStep({ stepType: 'tool_call', toolName: 'get_live_state', summary: 'Inspecting 4-deck booth state' });
  const live = await callMcpTool(router, 'get_live_state', {});
  pushStep({
    stepType: 'tool_result',
    toolName: 'get_live_state',
    summary: summarizeToolResult('get_live_state', live.text),
  });

  if (lower.includes('approve')) {
    pushStep({ stepType: 'tool_call', toolName: 'approve_staged_transition', summary: 'Approving staged Ghost choreography' });
    const appRes = await callMcpTool(router, 'approve_staged_transition', {});
    pushStep({ stepType: 'tool_result', toolName: 'approve_staged_transition', summary: appRes.text });
    pushStep({ stepType: 'assistant_text', summary: appRes.text });
    return { ok: true, providerUsed: 'acoustic_solver', assistantText: appRes.text, steps };
  }

  if (lower.includes('abort') || lower.includes('cancel')) {
    pushStep({ stepType: 'tool_call', toolName: 'abort_transition', summary: 'Aborting staged Ghost choreography' });
    const abRes = await callMcpTool(router, 'abort_transition', {});
    pushStep({ stepType: 'tool_result', toolName: 'abort_transition', summary: abRes.text });
    pushStep({ stepType: 'assistant_text', summary: abRes.text });
    return { ok: true, providerUsed: 'acoustic_solver', assistantText: abRes.text, steps };
  }

  if (
    lower.includes('extract') ||
    lower.includes('from another song') ||
    lower.includes('violin') ||
    lower.includes('melody stem') ||
    lower.includes('donor') ||
    lower.includes('inject stem')
  ) {
    const deckId = lower.includes('deck b') ? 'B' : 'A';
    const stemType = lower.includes('vocal')
      ? 'vocals'
      : lower.includes('drum')
        ? 'drums'
        : lower.includes('bass')
          ? 'bass'
          : 'other';

    pushStep({
      stepType: 'tool_call',
      toolName: 'list_library_tracks',
      summary: 'Finding donor track in library',
    });
    const lib = await callMcpTool(router, 'list_library_tracks', {});
    pushStep({
      stepType: 'tool_result',
      toolName: 'list_library_tracks',
      summary: summarizeToolResult('list_library_tracks', lib.text),
    });

    const tracksList = Array.isArray(lib.data?.tracks)
      ? (lib.data!.tracks as Array<{ id: string; title: string; fileName?: string; durationSeconds?: number }>)
      : [];
    const decksObj = (live.data?.decks ?? {}) as Record<string, { track?: { id?: string } }>;
    const activeId = decksObj[deckId]?.track?.id;
    const matched =
      tracksList.find((t) => t.id !== activeId && lower.includes(t.title.toLowerCase())) ??
      tracksList.find((t) => t.id !== activeId) ??
      tracksList[0];

    if (!matched) {
      const noDonor = 'No donor track available in library to extract from.';
      pushStep({ stepType: 'assistant_text', summary: noDonor });
      return { ok: false, providerUsed: 'acoustic_solver', assistantText: noDonor, steps };
    }

    const donorDur = Math.max(12, matched.durationSeconds ?? 40);
    const srcStart = Math.max(0, Math.round(donorDur * 0.72));
    const srcEnd = Math.min(donorDur, Math.max(srcStart + 6, Math.round(donorDur * 0.92)));

    pushStep({
      stepType: 'tool_call',
      toolName: 'extract_song_stem_overdub',
      summary: `Extracting ${stemType} stem from "${matched.title}" (${srcStart}..${srcEnd}s) onto Deck ${deckId}`,
    });
    const extRes = await callMcpTool(router, 'extract_song_stem_overdub', {
      deck_id: deckId,
      start_sec: 8,
      end_sec: 20,
      source_file_path: matched.fileName ?? matched.id,
      source_start_sec: srcStart,
      source_end_sec: srcEnd,
      stem_type: stemType,
      vram_mode: 'auto',
      gain: 0.9,
    });
    pushStep({
      stepType: 'tool_result',
      toolName: 'extract_song_stem_overdub',
      summary: summarizeToolResult('extract_song_stem_overdub', extRes.text),
    });
    const msg = extRes.isError
      ? `Stem extraction failed: ${extRes.text}`
      : `Extracted ${stemType} stem from "${matched.title}" and layered onto Deck ${deckId} (8s–20s).`;
    pushStep({ stepType: 'assistant_text', summary: msg });
    return { ok: !extRes.isError, providerUsed: 'acoustic_solver', assistantText: msg, steps };
  }

  if (lower.includes('guitar') || lower.includes('drum') || lower.includes('overdub') || lower.includes('bandmate')) {
    const deckId = lower.includes('deck b') ? 'B' : 'A';
    const instrument =
      lower.includes('guitar') && lower.includes('drum')
        ? 'guitar_and_drums'
        : lower.includes('drum') || lower.includes('beat')
          ? 'drums'
          : 'electric_guitar';
    const style = lower.includes('clean')
      ? 'clean_ambient'
      : lower.includes('blues')
        ? 'blues_crunch'
        : lower.includes('rock')
          ? 'rock_lead'
          : 'match_singer';
    const secMatch = /(\d+)\s*(?:s|sec)/i.exec(lower);
    const startSec = lower.includes('chorus') || lower.includes('peak') ? 16 : 8;
    const lenSec = secMatch ? Math.max(4, Math.min(32, parseInt(secMatch[1], 10))) : 16;

    pushStep({
      stepType: 'tool_call',
      toolName: 'generate_ai_instrument_overdub',
      summary: `Generating ${instrument.replace(/_/g, ' ')} overdub on Deck ${deckId} (${startSec}..${startSec + lenSec}s)`,
    });
    const odRes = await callMcpTool(router, 'generate_ai_instrument_overdub', {
      deck_id: deckId,
      start_sec: startSec,
      end_sec: startSec + lenSec,
      instrument,
      style,
      vram_mode: 'auto',
      gain: 0.9,
    });
    pushStep({
      stepType: 'tool_result',
      toolName: 'generate_ai_instrument_overdub',
      summary: summarizeToolResult('generate_ai_instrument_overdub', odRes.text),
    });
    const msg = odRes.isError
      ? `Overdub failed: ${odRes.text}`
      : `Layered ${instrument.replace(/_/g, ' ')} (${style.replace(/_/g, ' ')}) onto Deck ${deckId} from ${startSec}s to ${startSec + lenSec}s.`;
    pushStep({ stepType: 'assistant_text', summary: msg });
    return { ok: !odRes.isError, providerUsed: 'acoustic_solver', assistantText: msg, steps };
  }

  if (lower.includes('architect') || lower.includes('full set') || lower.includes('crate mix')) {
    pushStep({ stepType: 'tool_call', toolName: 'list_library_tracks', summary: 'Reading full library catalog' });
    const lib = await callMcpTool(router, 'list_library_tracks', {});
    pushStep({
      stepType: 'tool_result',
      toolName: 'list_library_tracks',
      summary: summarizeToolResult('list_library_tracks', lib.text),
    });

    pushStep({ stepType: 'tool_call', toolName: 'architect_full_set_mix', summary: 'Solving harmonic & minimum-vocal-clash set sequence' });
    const arch = await callMcpTool(router, 'architect_full_set_mix', { overlapBars: 16 });
    pushStep({
      stepType: 'tool_result',
      toolName: 'architect_full_set_mix',
      summary: summarizeToolResult('architect_full_set_mix', arch.text),
    });
    const summaryText =
      (arch.data?.summary as string) || 'Architected harmonic set plan across library tracks.';
    pushStep({ stepType: 'assistant_text', summary: summaryText });
    return { ok: true, providerUsed: 'acoustic_solver', assistantText: summaryText, steps };
  }

  if (lower.includes('harmonic') || lower.includes('next track') || lower.includes('non-clashing')) {
    const targetDeck = lower.includes('to a') || lower.includes('on a') ? 'A' : 'B';
    const sourceDeck = targetDeck === 'B' ? 'A' : 'B';

    pushStep({ stepType: 'tool_call', toolName: 'list_library_tracks', summary: 'Scanning library for candidate tracks' });
    const lib = await callMcpTool(router, 'list_library_tracks', {});
    pushStep({
      stepType: 'tool_result',
      toolName: 'list_library_tracks',
      summary: summarizeToolResult('list_library_tracks', lib.text),
    });

    let candidates: Array<{ id: string; title: string; camelotKey?: string }> = [];
    try {
      const parsed = JSON.parse(lib.text) as { tracks?: Array<{ id: string; title: string; camelotKey?: string }> };
      candidates = parsed.tracks ?? [];
    } catch {
      candidates = [];
    }

    const decksObj = (live.data?.decks ?? {}) as Record<string, { track?: { id?: string } }>;
    const srcTrackId = decksObj[sourceDeck]?.track?.id;
    const altTrack = candidates.find((c) => c.id !== srcTrackId) ?? candidates[0];

    if (altTrack) {
      pushStep({
        stepType: 'tool_call',
        toolName: 'load_track_to_deck',
        summary: `Loading "${altTrack.title}" onto Deck ${targetDeck} (On-Air safe)`,
      });
      const loaded = await callMcpTool(router, 'load_track_to_deck', {
        deck: targetDeck,
        trackId: altTrack.id,
      });
      pushStep({
        stepType: 'tool_result',
        toolName: 'load_track_to_deck',
        summary: loaded.text,
      });
      if (loaded.isError) {
        pushStep({ stepType: 'assistant_text', summary: loaded.text });
        return { ok: false, providerUsed: 'acoustic_solver', assistantText: loaded.text, steps };
      }
    }
  }

  // Acoustic DNA + Transition Analysis + Custom Stem Choreography
  const barMatch = /(\d+)\s*bar/.exec(lower);
  const overlapBars = barMatch ? Math.max(4, Math.min(32, parseInt(barMatch[1], 10))) : 16;
  const bToA = lower.includes('b to a');
  const fromDeck = bToA ? 'B' : 'A';
  const toDeck = bToA ? 'A' : 'B';

  pushStep({
    stepType: 'tool_call',
    toolName: 'get_track_acoustic_dna',
    summary: `Inspecting bar-by-bar vocal & sub-bass DNA on Deck ${fromDeck} & Deck ${toDeck}`,
  });
  const dna = await callMcpTool(router, 'get_track_acoustic_dna', { deck: fromDeck });
  pushStep({
    stepType: 'tool_result',
    toolName: 'get_track_acoustic_dna',
    summary: summarizeToolResult('get_track_acoustic_dna', dna.text),
  });

  pushStep({
    stepType: 'tool_call',
    toolName: 'analyze_transition_compatibility',
    summary: `Scoring vocal clash, bass collision & key-shift (${fromDeck} -> ${toDeck}, ${overlapBars} bars)`,
  });
  const analysisRes = await callMcpTool(router, 'analyze_transition_compatibility', {
    fromDeck,
    toDeck,
    overlapBars,
  });
  pushStep({
    stepType: 'tool_result',
    toolName: 'analyze_transition_compatibility',
    summary: summarizeToolResult('analyze_transition_compatibility', analysisRes.text),
  });

  const analysis = analysisRes.data ?? {};
  const shouldAutoCarve =
    Boolean(analysis.recommendAutoCarve) ||
    lower.includes('clash') ||
    lower.includes('auto-carve') ||
    lower.includes('carve');

  if (shouldAutoCarve) {
    pushStep({
      stepType: 'tool_call',
      toolName: 'set_ai_auto_carve',
      summary: 'Arming dynamic Vocal Pocket (-3.5 dB) & Sub-Bass Auto-Carve (-4.0 dB)',
    });
    const carveRes = await callMcpTool(router, 'set_ai_auto_carve', {
      enabled: true,
      vocalDuckDb: 3.5,
      bassDuckDb: 4.0,
    });
    pushStep({
      stepType: 'tool_result',
      toolName: 'set_ai_auto_carve',
      summary: carveRes.text,
    });
  }

  const keyShift = Number(analysis.recommendedKeyShiftSemitones ?? 0);
  if (keyShift !== 0 && !lower.includes('no key')) {
    pushStep({
      stepType: 'tool_call',
      toolName: 'set_deck_key_shift',
      summary: `Applying harmonic ${keyShift > 0 ? '+' : ''}${keyShift}st key-shift on Deck ${toDeck}`,
    });
    const ksRes = await callMcpTool(router, 'set_deck_key_shift', {
      deck: toDeck,
      semitones: keyShift,
    });
    pushStep({ stepType: 'tool_result', toolName: 'set_deck_key_shift', summary: ksRes.text });
  }

  if (lower.includes('fix') || lower.includes('align')) {
    const recInBar = Number(analysis.recommendedInBar ?? 1);
    pushStep({
      stepType: 'tool_call',
      toolName: 'seek_deck_to_bar',
      summary: `Aligning Deck ${toDeck} cue to optimal clash-free Bar ${recInBar}`,
    });
    const seekRes = await callMcpTool(router, 'seek_deck_to_bar', {
      deck: toDeck,
      bar: recInBar,
    });
    pushStep({ stepType: 'tool_result', toolName: 'seek_deck_to_bar', summary: seekRes.text });
  }

  const lanes = Array.isArray(analysis.choreographyLanes) ? analysis.choreographyLanes : [];
  const summaryHeadline = `${overlapBars}-Bar AI Stem Choreography (${fromDeck} -> ${toDeck})`;
  pushStep({
    stepType: 'tool_call',
    toolName: 'stage_custom_ghost_choreography',
    summary: `Staging multi-lane Fader, Low EQ, Vocal Stem & Dub Echo choreography`,
  });
  const stageRes = await callMcpTool(router, 'stage_custom_ghost_choreography', {
    anchorDeck: fromDeck,
    anchorBar: Number(analysis.recommendedOutBar ?? 17),
    durationBars: overlapBars,
    headline: summaryHeadline,
    lanes,
    points: analysis.points,
    vocalClashScore: analysis.resolvedVocalClashScore ?? analysis.vocalClashScore ?? 0,
    recommendAutoCarve: shouldAutoCarve,
  });
  pushStep({
    stepType: 'tool_result',
    toolName: 'stage_custom_ghost_choreography',
    summary: summarizeToolResult('stage_custom_ghost_choreography', stageRes.text),
  });

  const finalMsg =
    (typeof analysis.rationale === 'string' && analysis.rationale) ||
    `Staged ${summaryHeadline}. Press Enter to arm or Esc to abort.`;
  pushStep({ stepType: 'assistant_text', summary: finalMsg });

  return {
    ok: true,
    providerUsed: 'acoustic_solver',
    assistantText: finalMsg,
    steps,
  };
}

const SYSTEM_PROMPT = `You are CueDeck's real-time AI DJ Co-Pilot.
Always inspect live deck state & track acoustic DNA before acting.
Never override On-Air safety unless explicit. Prefer staging Ghost choreography previews over abrupt cuts.
Keep explanations concise, musical, and grounded in actual bar indices, Camelot keys, and vocal-clash scores returned by tools.`;

export async function runMultiTurnAiAgent(
  req: AiAgentRunRequest,
  router: McpJsonRpcRouter,
  emitStep: (step: AiAgentStep) => void,
): Promise<AiAgentRunResponse> {
  const provider: AiProviderId = req.provider ?? 'acoustic_solver';
  if (provider === 'acoustic_solver') {
    return runBuiltInAcousticSolverAgent(req.prompt, router, emitStep);
  }

  const key = getDecryptedApiKey(provider);
  if (provider !== 'ollama' && !key) {
    return runBuiltInAcousticSolverAgent(req.prompt, router, emitStep);
  }

  const steps: AiAgentStep[] = [];
  const pushStep = (step: Omit<AiAgentStep, 'id' | 'timestampMs'>) => {
    const full: AiAgentStep = {
      ...step,
      id: `step-${Date.now()}-${steps.length + 1}`,
      timestampMs: Date.now(),
    };
    steps.push(full);
    emitStep(full);
  };

  const model = req.modelName?.trim() || DEFAULT_PROVIDER_MODELS[provider];

  try {
    if (provider === 'anthropic') {
      const url = req.endpointUrl?.trim() || DEFAULT_PROVIDER_ENDPOINTS.anthropic;
      const anthropicTools = MCP_TOOLS_LIST.map((t) => ({
        name: t.name,
        description: t.description,
        input_schema: t.inputSchema,
      }));
      const messages: Array<Record<string, unknown>> = [
        ...(req.history ?? []).map((h) => ({ role: h.role, content: h.content })),
        { role: 'user', content: req.prompt },
      ];

      for (let turn = 0; turn < 6; turn++) {
        const resp = await fetch(url, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'x-api-key': key!,
            'anthropic-version': '2023-06-01',
          },
          body: JSON.stringify({
            model,
            max_tokens: 1024,
            system: SYSTEM_PROMPT,
            tools: anthropicTools,
            messages,
          }),
        });
        if (!resp.ok) throw new Error(`Anthropic HTTP ${resp.status}`);
        const data = (await resp.json()) as {
          content?: Array<{
            type: string;
            id?: string;
            name?: string;
            input?: Record<string, unknown>;
            text?: string;
          }>;
        };
        const blocks = data.content ?? [];
        const toolUses = blocks.filter((b) => b.type === 'tool_use' && b.name);
        if (toolUses.length === 0) {
          const text = blocks
            .filter((b) => b.type === 'text' && b.text)
            .map((b) => b.text)
            .join('\n')
            .trim();
          pushStep({ stepType: 'assistant_text', summary: text || 'Completed.' });
          return { ok: true, providerUsed: provider, assistantText: text || 'Completed.', steps };
        }

        messages.push({ role: 'assistant', content: blocks });
        const toolResults: Array<Record<string, unknown>> = [];
        for (const tu of toolUses) {
          const toolName = tu.name!;
          const args = tu.input ?? {};
          pushStep({
            stepType: 'tool_call',
            toolName,
            summary: `${toolName}(${JSON.stringify(args)})`,
          });
          const res = await callMcpTool(router, toolName, args);
          pushStep({
            stepType: 'tool_result',
            toolName,
            summary: summarizeToolResult(toolName, res.text),
          });
          toolResults.push({
            type: 'tool_result',
            tool_use_id: tu.id,
            content: res.text,
            is_error: res.isError,
          });
        }
        messages.push({ role: 'user', content: toolResults });
      }
      return {
        ok: true,
        providerUsed: provider,
        assistantText: 'Reached max tool steps; review staged transition in booth.',
        steps,
      };
    }

    // OpenAI / Gemini / OpenRouter / Ollama Chat Completions with tools
    const base = (req.endpointUrl?.trim() || DEFAULT_PROVIDER_ENDPOINTS[provider]).replace(/\/$/, '');
    const url = base.endsWith('/chat/completions') ? base : `${base}/chat/completions`;
    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    if (key) headers.Authorization = `Bearer ${key}`;

    const openAiTools = MCP_TOOLS_LIST.map((t) => ({
      type: 'function',
      function: {
        name: t.name,
        description: t.description,
        parameters: t.inputSchema,
      },
    }));

    const messages: Array<Record<string, unknown>> = [
      { role: 'system', content: SYSTEM_PROMPT },
      ...(req.history ?? []).map((h) => ({ role: h.role, content: h.content })),
      { role: 'user', content: req.prompt },
    ];

    for (let turn = 0; turn < 6; turn++) {
      const resp = await fetch(url, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          model,
          temperature: 0.2,
          tools: openAiTools,
          messages,
        }),
      });
      if (!resp.ok) throw new Error(`${provider} HTTP ${resp.status}`);
      const data = (await resp.json()) as {
        choices?: Array<{
          message?: {
            content?: string | null;
            tool_calls?: Array<{
              id: string;
              function: { name: string; arguments: string };
            }>;
          };
        }>;
      };
      const msg = data.choices?.[0]?.message;
      const toolCalls = msg?.tool_calls ?? [];
      if (toolCalls.length === 0) {
        const text = (msg?.content ?? '').trim() || 'Completed.';
        pushStep({ stepType: 'assistant_text', summary: text });
        return { ok: true, providerUsed: provider, assistantText: text, steps };
      }

      messages.push({
        role: 'assistant',
        content: msg?.content ?? null,
        tool_calls: toolCalls,
      });

      for (const tc of toolCalls) {
        const toolName = tc.function.name;
        let args: Record<string, unknown> = {};
        try {
          args = JSON.parse(tc.function.arguments || '{}') as Record<string, unknown>;
        } catch {
          args = {};
        }
        pushStep({
          stepType: 'tool_call',
          toolName,
          summary: `${toolName}(${JSON.stringify(args)})`,
        });
        const res = await callMcpTool(router, toolName, args);
        pushStep({
          stepType: 'tool_result',
          toolName,
          summary: summarizeToolResult(toolName, res.text),
        });
        messages.push({
          role: 'tool',
          tool_call_id: tc.id,
          content: res.text,
        });
      }
    }

    return {
      ok: true,
      providerUsed: provider,
      assistantText: 'Completed multi-step DJ choreography.',
      steps,
    };
  } catch (err) {
    const fallback = await runBuiltInAcousticSolverAgent(req.prompt, router, emitStep);
    const errText = err instanceof Error ? err.message : 'External LLM unavailable';
    return {
      ...fallback,
      assistantText: `${fallback.assistantText} (Fallback from ${provider}: ${errText})`,
    };
  }
}
