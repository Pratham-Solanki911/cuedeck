import * as fs from 'node:fs';
import * as http from 'node:http';
import * as path from 'node:path';
import {
  ChoreographyLane,
  DeckId,
  GhostCurvePoint,
  GhostStageRequest,
  McpAuditEntry,
  McpCapabilityConfig,
  OverdubGenerateRequest,
  OverdubGenerateResult,
  OverdubInstrument,
  OverdubStemType,
  OverdubStyle,
  OverdubVramMode,
  PlanVerifiedTransitionRequest,
  PlanVerifiedTransitionResult,
  SetArchitectPlan,
  SurTaalAnalyzeRequest,
  SurTaalAuditRequest,
  SurTaalBuildRequest,
  SurTaalToolResult,
  TrackMetadata,
  TransitionAnalysisResult,
} from '../src/bridge/types';
import {
  analyzeTransitionCompatibility,
  architectFullSetMix,
  extractAcousticBars,
  inferOptimalMixAnchors,
} from '../src/engine/acousticSolver';

export interface McpRuntimeContext {
  getLiveState: () => Record<string, unknown>;
  listLibraryTracks: () => TrackMetadata[];
  getDeckTrack?: (deckId: DeckId) => TrackMetadata | null;
  getCapabilities: () => McpCapabilityConfig;
  isDeckOnAirLocked: (deckId: DeckId) => boolean;
  loadTrackToDeck: (deckId: DeckId, trackId: string) => Promise<{ ok: boolean; error?: string }>;
  seekDeckToBar?: (deckId: DeckId, bar: number) => Promise<{ ok: boolean; error?: string }>;
  setDeckKeyShift?: (deckId: DeckId, semitones: number) => { ok: boolean; error?: string };
  setAutoCarve?: (enabled: boolean, vocalDuckDb: number, bassDuckDb: number) => { ok: boolean };
  analyzeTransition?: (
    fromDeck: DeckId,
    toDeck: DeckId,
    overlapBars: number,
  ) => TransitionAnalysisResult | null;
  stageCustomChoreography?: (req: {
    anchorDeck: DeckId;
    anchorBar: number;
    durationBars: number;
    headline: string;
    lanes: ChoreographyLane[];
    points?: GhostCurvePoint[];
    vocalClashScore?: number;
    recommendAutoCarve?: boolean;
  }) => Promise<{ txId: string; status: string; anchorBar: number }>;
  architectSet?: (trackIds?: string[], overlapBars?: number) => SetArchitectPlan;
  setMixerParams: (params: Record<string, unknown>) => {
    ok: boolean;
    clamped?: boolean;
    applied: Record<string, unknown>;
    error?: string;
  };
  stageGhostTransition: (req: GhostStageRequest) => Promise<{ txId: string; status: string; anchorBar: number }>;
  approveStagedTransition: (txId?: string) => Promise<{ ok: boolean; error?: string }>;
  abortTransition: (txId?: string) => Promise<{ ok: boolean }>;
  generateOverdub?: (req: OverdubGenerateRequest) => Promise<OverdubGenerateResult>;
  clearOverdub?: (deckId: DeckId, slot?: number) => { ok: boolean };
  planVerifiedTransition?: (req: PlanVerifiedTransitionRequest) => Promise<PlanVerifiedTransitionResult>;
  analyzeTrackSurTaal?: (req: SurTaalAnalyzeRequest) => Promise<SurTaalToolResult>;
  auditMashupSurTaal?: (req: SurTaalAuditRequest) => Promise<SurTaalToolResult>;
  buildVerifiedMashup?: (req: SurTaalBuildRequest) => Promise<SurTaalToolResult>;
  onAuditEntry?: (entry: McpAuditEntry) => void;
}

export interface JsonRpcRequest {
  jsonrpc?: string;
  id?: string | number | null;
  method: string;
  params?: Record<string, unknown>;
}

export interface JsonRpcResponse {
  jsonrpc: '2.0';
  id: string | number | null;
  result?: unknown;
  error?: { code: number; message: string; data?: unknown };
}

const VALID_DECKS = new Set<DeckId>(['A', 'B', 'C', 'D']);

function normalizeDeckArg(raw: unknown): DeckId | null {
  const s = String(raw ?? '').trim().toUpperCase().replace(/^DECK_?/, '');
  if (VALID_DECKS.has(s as DeckId)) {
    return s as DeckId;
  }
  return null;
}

function clampRange(val: number, lo: number, hi: number): { value: number; clamped: boolean } {
  if (!Number.isFinite(val)) return { value: 0, clamped: true };
  if (val < lo) return { value: lo, clamped: true };
  if (val > hi) return { value: hi, clamped: true };
  return { value: val, clamped: false };
}

function sanitizeMcpPathArg(raw: unknown): string | undefined {
  if (raw === undefined || raw === null) return undefined;
  if (typeof raw !== 'string') return undefined;
  const trimmed = raw.trim();
  if (!trimmed || trimmed.includes('\0')) return undefined;
  return trimmed;
}

function hasNullBytePath(raw: unknown): boolean {
  return typeof raw === 'string' && raw.includes('\0');
}

export const MCP_TOOLS_LIST = [
  {
    name: 'get_live_state',
    description: 'Read live CueDeck 4-deck telemetry, BPM, playheads, mixer faders, LUFS/dBTP, and Ghost status.',
    inputSchema: { type: 'object', properties: {} },
  },
  {
    name: 'list_library_tracks',
    description: 'List discovered tracks in the CueDeck library with BPM, Camelot key, LUFS, and duration.',
    inputSchema: { type: 'object', properties: {} },
  },
  {
    name: 'load_track_to_deck',
    description: 'Load a library track ID or an arbitrary local audio file path onto Deck A/B/C/D. Enforces On-Air Lock (rejects playing audible decks).',
    inputSchema: {
      type: 'object',
      properties: {
        deck: { type: 'string', enum: ['A', 'B', 'C', 'D'] },
        trackId: { type: 'string' },
        filePath: { type: 'string' },
      },
    },
  },
  {
    name: 'set_mixer_params',
    description: 'Adjust clamped mixer EQ, filter, channel fader, dub echo send, stem gains, or crossfader (requires control_live_transport_and_mixer capability).',
    inputSchema: {
      type: 'object',
      properties: {
        deck: { type: 'string', enum: ['A', 'B', 'C', 'D'] },
        channelFader: { type: 'number', minimum: 0, maximum: 1 },
        eqHighDb: { type: 'number', minimum: -26, maximum: 6 },
        eqMidDb: { type: 'number', minimum: -26, maximum: 6 },
        eqLowDb: { type: 'number', minimum: -26, maximum: 6 },
        filterBipolar: { type: 'number', minimum: -1, maximum: 1 },
        dubEchoSend: { type: 'number', minimum: 0, maximum: 1 },
        crossfader: { type: 'number', minimum: -1, maximum: 1 },
      },
    },
  },
  {
    name: 'stage_ghost_transition',
    description: 'Stage a beat-quantized Ghost-Fader transition preview between two decks.',
    inputSchema: {
      type: 'object',
      properties: {
        sourceDeck: { type: 'string', enum: ['A', 'B', 'C', 'D'] },
        targetDeck: { type: 'string', enum: ['A', 'B', 'C', 'D'] },
        durationBeats: { type: 'number', minimum: 4, maximum: 128 },
        headline: { type: 'string' },
      },
    },
  },
  {
    name: 'approve_staged_transition',
    description: 'Approve and arm the currently staged Ghost-Fader transition.',
    inputSchema: {
      type: 'object',
      properties: { txId: { type: 'string' } },
    },
  },
  {
    name: 'abort_transition',
    description: 'Abort the currently staged or armed Ghost-Fader transition.',
    inputSchema: {
      type: 'object',
      properties: { txId: { type: 'string' } },
    },
  },
  {
    name: 'get_track_acoustic_dna',
    description: 'Inspect bar-by-bar vocalPresence, subBassEnergy, percussiveEnergy, rmsDb, and phrase map for a deck or trackId.',
    inputSchema: {
      type: 'object',
      properties: {
        deck: { type: 'string', enum: ['A', 'B', 'C', 'D'] },
        trackId: { type: 'string' },
      },
    },
  },
  {
    name: 'analyze_transition_compatibility',
    description: 'Analyze vocal-clash bars, sub-bass overlap, Camelot key-shift recommendation, and optimal mix-out/mix-in bars between two decks.',
    inputSchema: {
      type: 'object',
      properties: {
        fromDeck: { type: 'string', enum: ['A', 'B', 'C', 'D'] },
        toDeck: { type: 'string', enum: ['A', 'B', 'C', 'D'] },
        overlapBars: { type: 'number', minimum: 4, maximum: 32 },
      },
    },
  },
  {
    name: 'stage_custom_ghost_choreography',
    description: 'Stage multi-lane Ghost choreography keyframes across fader, eq_low_db, eq_mid_db, eq_high_db, filter, stem_drums, stem_bass, stem_vocals, stem_other, and dub_echo_send.',
    inputSchema: {
      type: 'object',
      properties: {
        anchorDeck: { type: 'string', enum: ['A', 'B', 'C', 'D'] },
        anchorBar: { type: 'number', minimum: 1 },
        durationBars: { type: 'number', minimum: 4, maximum: 32 },
        headline: { type: 'string' },
        lanes: { type: 'array', items: { type: 'object' } },
      },
    },
  },
  {
    name: 'set_ai_auto_carve',
    description: 'Toggle real-time Cross-Deck Dynamic Vocal Pocket & Sub-Bass Auto-Carve DSP.',
    inputSchema: {
      type: 'object',
      required: ['enabled'],
      properties: {
        enabled: { type: 'boolean' },
        vocalDuckDb: { type: 'number', minimum: 0, maximum: 12 },
        bassDuckDb: { type: 'number', minimum: 0, maximum: 12 },
      },
    },
  },
  {
    name: 'architect_full_set_mix',
    description: 'Solve an optimal harmonic + minimum-vocal-clash multi-track set order across 2..12 library tracks with per-transition bar anchors and curves.',
    inputSchema: {
      type: 'object',
      properties: {
        trackIds: { type: 'array', items: { type: 'string' } },
        overlapBars: { type: 'number', minimum: 4, maximum: 32 },
      },
    },
  },
  {
    name: 'seek_deck_to_bar',
    description: 'Seek a deck to a specific 1-indexed musical bar (Enforces On-Air Lock on live audible decks).',
    inputSchema: {
      type: 'object',
      required: ['deck', 'bar'],
      properties: {
        deck: { type: 'string', enum: ['A', 'B', 'C', 'D'] },
        bar: { type: 'number', minimum: 1 },
      },
    },
  },
  {
    name: 'set_deck_key_shift',
    description: 'Harmonically transpose a deck (-12..+12 semitones) while keeping tempo locked.',
    inputSchema: {
      type: 'object',
      required: ['deck', 'semitones'],
      properties: {
        deck: { type: 'string', enum: ['A', 'B', 'C', 'D'] },
        semitones: { type: 'number', minimum: -12, maximum: 12 },
      },
    },
  },
  {
    name: 'generate_ai_instrument_overdub',
    description: 'Generate and layer a vocal-tone-matched electric guitar or drum stem overdub onto a region [start_sec..end_sec] of a deck.',
    inputSchema: {
      type: 'object',
      required: ['deck_id', 'start_sec', 'end_sec', 'instrument'],
      properties: {
        deck_id: { type: 'string', enum: ['A', 'B', 'C', 'D'] },
        start_sec: { type: 'number', minimum: 0 },
        end_sec: { type: 'number', minimum: 1 },
        instrument: { type: 'string', enum: ['electric_guitar', 'drums', 'guitar_and_drums'] },
        style: {
          type: 'string',
          enum: ['match_singer', 'clean_ambient', 'blues_crunch', 'rock_lead', 'tight_groove'],
        },
        vram_mode: { type: 'string', enum: ['auto', 'fast_6gb', 'stream_4gb', 'instant_dsp'] },
        gain: { type: 'number', minimum: 0, maximum: 1.5 },
      },
    },
  },
  {
    name: 'clear_deck_overdub',
    description: 'Remove a specific overdub slot (0..3) or all overdubs from a deck.',
    inputSchema: {
      type: 'object',
      required: ['deck_id'],
      properties: {
        deck_id: { type: 'string', enum: ['A', 'B', 'C', 'D'] },
        slot: { type: 'number', minimum: 0, maximum: 3 },
      },
    },
  },
  {
    name: 'extract_song_stem_overdub',
    description: 'Extract an isolated stem (melody/other, vocals, drums, bass) from a second song slice [source_start_sec..source_end_sec], auto-match its key & BPM, and layer it onto [start_sec..end_sec] of a deck.',
    inputSchema: {
      type: 'object',
      required: ['deck_id', 'start_sec', 'end_sec', 'source_file_path', 'source_start_sec', 'source_end_sec'],
      properties: {
        deck_id: { type: 'string', enum: ['A', 'B', 'C', 'D'] },
        start_sec: { type: 'number', minimum: 0 },
        end_sec: { type: 'number', minimum: 1 },
        source_file_path: { type: 'string' },
        source_start_sec: { type: 'number', minimum: 0 },
        source_end_sec: { type: 'number', minimum: 1 },
        stem_type: { type: 'string', enum: ['other', 'vocals', 'drums', 'bass'] },
        vram_mode: { type: 'string', enum: ['auto', 'fast_6gb', 'stream_4gb', 'instant_dsp'] },
        gain: { type: 'number', minimum: 0, maximum: 1.5 },
      },
    },
  },
  {
    name: 'plan_verified_og_transition',
    description: 'Plan, psychoacoustically verify (R1-R4 + 15-metric BadMixReport), and optionally submit a verified OG DJ transition plan to the Rust engine.',
    inputSchema: {
      type: 'object',
      properties: {
        track_a_path: { type: 'string' },
        track_b_path: { type: 'string' },
        track_a_id: { type: 'string' },
        track_b_id: { type: 'string' },
        anchor_bar: { type: 'number', minimum: 1 },
        anchor_deck: { type: 'string', enum: ['A', 'B'] },
        apply_to_engine: { type: 'boolean' },
        force_apply: { type: 'boolean' },
      },
    },
  },
  {
    name: 'analyze_track_sur_taal',
    description: 'Run Law T1 Sur-Taal pure-math bar, Sam downbeat, ThekaLock/Alap, Adhara-Swara, and breath-bounded vocal phrase analysis on an audio track or vocal stem.',
    inputSchema: {
      type: 'object',
      required: ['track_path'],
      properties: {
        track_path: { type: 'string' },
        vocals_path: { type: 'string' },
        bpm_hint: { type: 'number', minimum: 40, maximum: 260 },
        is_vocal_stem: { type: 'boolean' },
      },
    },
  },
  {
    name: 'audit_mashup_sur_taal',
    description: 'Audit a rendered mashup WAV and plan JSON against the 5 hard Sur-Taal mathematical vetoes (ALAP_VIOLATION, SAM_TAAL_DRIFT, VIVADI_SWARA_CLASH, NYASA_SUR_DRIFT/VADI_SAMVADI, SYLLABLE_CHOP/DUAL_GAYAK_BLEED).',
    inputSchema: {
      type: 'object',
      properties: {
        mashup_wav_path: { type: 'string' },
        plan_json_path: { type: 'string' },
        host_master_path: { type: 'string' },
        host_vocals_path: { type: 'string' },
      },
    },
  },
  {
    name: 'build_verified_mashup',
    description: 'Solve an optimal Sur-Taal-verified continuous mashup plan via Bellman DP (accepting either explicit host_master_path + donor_specs or auto-selected track_pool), render through oneshot_mashup_engine.py, and return the audited WAV and Sur-Taal mathematical report.',
    inputSchema: {
      type: 'object',
      properties: {
        host_master_path: { type: 'string' },
        host_vocals_path: { type: 'string' },
        host_bpm: { type: 'number', minimum: 40, maximum: 260 },
        target_key: { type: 'object' },
        target_scale_pcs: { type: 'array', items: { type: 'number' } },
        donor_specs: { type: 'array', items: { type: 'object' } },
        track_pool: { type: 'array', items: { type: 'object' } },
        auto_select_host: { type: 'boolean' },
        audit_slices: { type: 'array', items: { type: 'object' } },
        output_wav_path: { type: 'string' },
        output_mp3_path: { type: 'string' },
        plan_output_path: { type: 'string' },
        report_json_path: { type: 'string' },
        target_lufs: { type: 'number' },
        ceiling_dbtp: { type: 'number' },
        unmask_depth_db: { type: 'number' },
        min_gap_bars: { type: 'number' },
        render: { type: 'boolean' },
      },
    },
  },
];

export class McpJsonRpcRouter {
  private readonly ctx: McpRuntimeContext;
  private auditSeq = 0;

  constructor(ctx: McpRuntimeContext) {
    this.ctx = ctx;
  }

  private emitAudit(
    tool: string,
    paramsSummary: string,
    status: McpAuditEntry['status'],
    startMs: number,
    client = 'mcp-http',
  ): void {
    const now = new Date();
    const ts = now.toISOString().slice(11, 22);
    this.ctx.onAuditEntry?.({
      id: `mcp-${++this.auditSeq}-${Date.now()}`,
      timestampIso: ts,
      client,
      tool,
      paramsSummary,
      status,
      durationMs: Number(Math.max(0.1, performance.now() - startMs).toFixed(1)),
    });
  }

  public async handleRpc(req: JsonRpcRequest): Promise<JsonRpcResponse | null> {
    const id = req.id ?? null;
    const method = String(req.method ?? '');

    if (method === 'notifications/initialized') {
      return null;
    }

    if (method === 'ping') {
      return { jsonrpc: '2.0', id, result: {} };
    }

    if (method === 'initialize') {
      return {
        jsonrpc: '2.0',
        id,
        result: {
          protocolVersion: '2024-11-05',
          serverInfo: { name: 'cuedeck-mcp', version: '0.5.0' },
          capabilities: {
            tools: {},
            resources: {},
          },
        },
      };
    }

    if (method === 'resources/list') {
      return {
        jsonrpc: '2.0',
        id,
        result: {
          resources: [
            {
              uri: 'cuedeck://engine/state/live',
              name: 'CueDeck Live Engine State',
              description: 'Real-time 4-deck transport, mixer, LUFS/dBTP, and Ghost-Fader state',
              mimeType: 'application/json',
            },
          ],
        },
      };
    }

    if (method === 'resources/read') {
      const uri = String(req.params?.uri ?? '');
      if (uri !== 'cuedeck://engine/state/live' && uri !== 'opendj://engine/state/live') {
        return {
          jsonrpc: '2.0',
          id,
          error: { code: -32602, message: `Unknown resource URI: ${uri}` },
        };
      }
      return {
        jsonrpc: '2.0',
        id,
        result: {
          contents: [
            {
              uri,
              mimeType: 'application/json',
              text: JSON.stringify(this.ctx.getLiveState(), null, 2),
            },
          ],
        },
      };
    }

    if (method === 'tools/list') {
      return {
        jsonrpc: '2.0',
        id,
        result: { tools: MCP_TOOLS_LIST },
      };
    }

    if (method === 'tools/call') {
      const toolName = String(req.params?.name ?? '');
      const args = (req.params?.arguments ?? {}) as Record<string, unknown>;
      const t0 = performance.now();
      const caps = this.ctx.getCapabilities();

      try {
        return await this.dispatchToolCall(id, toolName, args, caps, t0);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        this.emitAudit(toolName, `error=${msg.slice(0, 80)}`, 'DENIED_CAPABILITY', t0);
        return {
          jsonrpc: '2.0',
          id,
          result: {
            isError: true,
            content: [{ type: 'text', text: JSON.stringify({ ok: false, error: msg }) }],
          },
        };
      }
    }

    return {
      jsonrpc: '2.0',
      id,
      error: { code: -32601, message: `Method not found: ${method}` },
    };
  }

  private async dispatchToolCall(
    id: string | number | null,
    toolName: string,
    args: Record<string, unknown>,
    caps: McpCapabilityConfig,
    t0: number,
  ): Promise<JsonRpcResponse> {
    switch (toolName) {
        case 'get_live_state': {
          if (!caps.read_live_telemetry) {
            this.emitAudit(toolName, 'denied by scope', 'DENIED_CAPABILITY', t0);
            return {
              jsonrpc: '2.0',
              id,
              result: {
                isError: true,
                content: [{ type: 'text', text: 'Capability read_live_telemetry is disabled.' }],
              },
            };
          }
          const state = this.ctx.getLiveState();
          this.emitAudit(toolName, 'snapshot', 'OK', t0);
          return {
            jsonrpc: '2.0',
            id,
            result: {
              content: [{ type: 'text', text: JSON.stringify(state, null, 2) }],
            },
          };
        }

        case 'list_library_tracks': {
          if (!caps.read_library_and_analysis) {
            this.emitAudit(toolName, 'denied by scope', 'DENIED_CAPABILITY', t0);
            return {
              jsonrpc: '2.0',
              id,
              result: {
                isError: true,
                content: [{ type: 'text', text: 'Capability read_library_and_analysis is disabled.' }],
              },
            };
          }
          const tracks = this.ctx.listLibraryTracks().map((t) => {
            const anchors = inferOptimalMixAnchors(t);
            return {
              id: t.id,
              title: t.title,
              artist: t.artist,
              fileName: t.fileName,
              filePath: t.filePath,
              bpm: t.bpm,
              camelotKey: t.camelotKey,
              durationSeconds: t.durationSeconds,
              integratedLufs: t.integratedLufs,
              optimalMixInBar: anchors.optimalMixInBar,
              optimalMixOutBar: anchors.optimalMixOutBar,
            };
          });
          this.emitAudit(toolName, `count=${tracks.length}`, 'OK', t0);
          return {
            jsonrpc: '2.0',
            id,
            result: {
              content: [{ type: 'text', text: JSON.stringify({ tracks }, null, 2) }],
            },
          };
        }

        case 'load_track_to_deck': {
          const deck = normalizeDeckArg(args.deck);
          if (hasNullBytePath(args.trackId) || hasNullBytePath(args.filePath)) {
            return {
              jsonrpc: '2.0',
              id,
              error: { code: -32602, message: 'Invalid trackId or filePath parameter' },
            };
          }
          const trackId = sanitizeMcpPathArg(args.filePath) ?? sanitizeMcpPathArg(args.trackId) ?? '';
          if (!deck || !trackId) {
            return {
              jsonrpc: '2.0',
              id,
              error: { code: -32602, message: 'Invalid deck or trackId/filePath parameter' },
            };
          }
          if (this.ctx.isDeckOnAirLocked(deck)) {
            this.emitAudit(toolName, `deck=${deck} track=${trackId}`, 'REJECTED_ON_AIR', t0);
            return {
              jsonrpc: '2.0',
              id,
              result: {
                isError: true,
                content: [
                  {
                    type: 'text',
                    text: `REJECTED_ON_AIR: Deck ${deck} is currently live on-air (>5% audible). MCP cannot force_on_air.`,
                  },
                ],
              },
            };
          }
          if (!caps.control_live_transport_and_mixer) {
            this.emitAudit(toolName, `deck=${deck} blocked (live control OFF)`, 'DENIED_CAPABILITY', t0);
            return {
              jsonrpc: '2.0',
              id,
              result: {
                isError: true,
                content: [
                  {
                    type: 'text',
                    text: 'control_live_transport_and_mixer is OFF in Preferences -> AI & MCP Bridge.',
                  },
                ],
              },
            };
          }
          const loaded = await this.ctx.loadTrackToDeck(deck, trackId);
          this.emitAudit(toolName, `deck=${deck} track=${trackId}`, loaded.ok ? 'OK' : 'REJECTED_ON_AIR', t0);
          return {
            jsonrpc: '2.0',
            id,
            result: {
              isError: !loaded.ok,
              content: [
                {
                  type: 'text',
                  text: loaded.ok
                    ? `Loaded ${trackId} onto Deck ${deck}.`
                    : loaded.error ?? 'Failed to load track.',
                },
              ],
            },
          };
        }

        case 'set_mixer_params': {
          if (!caps.control_live_transport_and_mixer) {
            this.emitAudit(toolName, 'denied (live control OFF)', 'DENIED_CAPABILITY', t0);
            return {
              jsonrpc: '2.0',
              id,
              result: {
                isError: true,
                content: [
                  {
                    type: 'text',
                    text: 'control_live_transport_and_mixer is OFF in Preferences -> AI & MCP Bridge. Use stage_ghost_transition for preview.',
                  },
                ],
              },
            };
          }
          const sanitized: Record<string, unknown> = {};
          let clampedAny = false;
          if (args.deck !== undefined) {
            const dk = normalizeDeckArg(args.deck);
            if (!dk) {
              return { jsonrpc: '2.0', id, error: { code: -32602, message: 'Invalid deck' } };
            }
            sanitized.deck = dk;
          }
          const clampField = (key: string, lo: number, hi: number) => {
            if (args[key] !== undefined) {
              const res = clampRange(Number(args[key]), lo, hi);
              sanitized[key] = res.value;
              if (res.clamped) clampedAny = true;
            }
          };
          clampField('channelFader', 0, 1);
          clampField('eqHighDb', -26, 6);
          clampField('eqMidDb', -26, 6);
          clampField('eqLowDb', -26, 6);
          clampField('filterBipolar', -1, 1);
          clampField('dubEchoSend', 0, 1);
          clampField('crossfader', -1, 1);

          const applied = this.ctx.setMixerParams(sanitized);
          this.emitAudit(
            toolName,
            JSON.stringify(sanitized),
            clampedAny || applied.clamped ? 'CLAMPED_GAIN' : 'OK',
            t0,
          );
          return {
            jsonrpc: '2.0',
            id,
            result: {
              isError: !applied.ok,
              content: [{ type: 'text', text: JSON.stringify(applied) }],
            },
          };
        }

        case 'stage_ghost_transition': {
          if (!caps.stage_ghost_curves_and_crates) {
            this.emitAudit(toolName, 'denied by scope', 'DENIED_CAPABILITY', t0);
            return {
              jsonrpc: '2.0',
              id,
              result: {
                isError: true,
                content: [{ type: 'text', text: 'Capability stage_ghost_curves_and_crates is disabled.' }],
              },
            };
          }
          const sourceDeck = normalizeDeckArg(args.sourceDeck ?? 'A') ?? 'A';
          const targetDeck = normalizeDeckArg(args.targetDeck ?? 'B') ?? 'B';
          const durationBeats = clampRange(Number(args.durationBeats ?? 64), 4, 128).value;
          const headline =
            typeof args.headline === 'string' && args.headline.trim()
              ? args.headline.trim()
              : `${Math.round(durationBeats / 4)}-bar Bass Swap (${sourceDeck} -> ${targetDeck})`;

          const staged = await this.ctx.stageGhostTransition({
            sourceDeck,
            targetDeck,
            durationBeats,
            headline,
            points: [
              { t: 0.0, deckAFader: 1.0, deckBFader: 0.0, deckALowDb: 0.0, deckBLowDb: -26.0 },
              { t: 0.25, deckAFader: 1.0, deckBFader: 0.68, deckALowDb: -2.0, deckBLowDb: -18.0 },
              { t: 0.5, deckAFader: 0.92, deckBFader: 0.92, deckALowDb: -14.0, deckBLowDb: -3.0 },
              { t: 0.75, deckAFader: 0.54, deckBFader: 1.0, deckALowDb: -24.0, deckBLowDb: 0.0 },
              { t: 1.0, deckAFader: 0.0, deckBFader: 1.0, deckALowDb: -26.0, deckBLowDb: 0.0 },
            ],
          });
          this.emitAudit(toolName, `${sourceDeck}->${targetDeck} ${durationBeats}bt`, 'STAGE_ONLY', t0);
          return {
            jsonrpc: '2.0',
            id,
            result: {
              content: [{ type: 'text', text: JSON.stringify(staged) }],
            },
          };
        }

        case 'approve_staged_transition': {
          if (!caps.control_live_transport_and_mixer) {
            this.emitAudit(toolName, 'denied (require explicit human approval)', 'DENIED_CAPABILITY', t0);
            return {
              jsonrpc: '2.0',
              id,
              result: {
                isError: true,
                content: [
                  {
                    type: 'text',
                    text: 'Staged transition requires explicit operator approval (Enter) while control_live_transport_and_mixer is OFF.',
                  },
                ],
              },
            };
          }
          const res = await this.ctx.approveStagedTransition(
            typeof args.txId === 'string' ? args.txId : undefined,
          );
          this.emitAudit(toolName, String(args.txId ?? 'active'), 'OK', t0);
          return {
            jsonrpc: '2.0',
            id,
            result: {
              isError: !res.ok,
              content: [{ type: 'text', text: res.ok ? 'Approved staged transition.' : res.error ?? 'Failed' }],
            },
          };
        }

        case 'abort_transition': {
          await this.ctx.abortTransition(typeof args.txId === 'string' ? args.txId : undefined);
          this.emitAudit(toolName, String(args.txId ?? 'active'), 'OK', t0);
          return {
            jsonrpc: '2.0',
            id,
            result: {
              content: [{ type: 'text', text: 'Aborted transition.' }],
            },
          };
        }

        case 'get_track_acoustic_dna': {
          if (!caps.read_library_and_analysis) {
            this.emitAudit(toolName, 'denied by scope', 'DENIED_CAPABILITY', t0);
            return {
              jsonrpc: '2.0',
              id,
              result: { isError: true, content: [{ type: 'text', text: 'Capability read_library_and_analysis is disabled.' }] },
            };
          }
          const allTracks = this.ctx.listLibraryTracks();
          const dk = args.deck ? normalizeDeckArg(args.deck) : null;
          const track =
            (typeof args.trackId === 'string' && allTracks.find((t) => t.id === args.trackId)) ||
            (dk && this.ctx.getDeckTrack?.(dk)) ||
            allTracks[dk === 'B' ? 1 : 0] ||
            allTracks[0];
          if (!track) {
            return {
              jsonrpc: '2.0',
              id,
              result: { isError: true, content: [{ type: 'text', text: 'No track available for acoustic DNA.' }] },
            };
          }
          const bars = extractAcousticBars(track);
          const anchors = inferOptimalMixAnchors(track);
          this.emitAudit(toolName, `track=${track.id} bars=${bars.length}`, 'OK', t0);
          return {
            jsonrpc: '2.0',
            id,
            result: {
              content: [
                {
                  type: 'text',
                  text: JSON.stringify({
                    trackId: track.id,
                    title: track.title,
                    bpm: track.bpm,
                    camelotKey: track.camelotKey,
                    optimalMixInBar: anchors.optimalMixInBar,
                    optimalMixOutBar: anchors.optimalMixOutBar,
                    phrases: track.phrases,
                    acousticBars: bars.slice(0, 48),
                  }),
                },
              ],
            },
          };
        }

        case 'analyze_transition_compatibility': {
          if (!caps.read_library_and_analysis) {
            this.emitAudit(toolName, 'denied by scope', 'DENIED_CAPABILITY', t0);
            return {
              jsonrpc: '2.0',
              id,
              result: { isError: true, content: [{ type: 'text', text: 'Capability read_library_and_analysis is disabled.' }] },
            };
          }
          const fromDeck = normalizeDeckArg(args.fromDeck ?? 'A') ?? 'A';
          const toDeck = normalizeDeckArg(args.toDeck ?? 'B') ?? 'B';
          const overlapBars = clampRange(Number(args.overlapBars ?? 16), 4, 32).value;
          let analysis = this.ctx.analyzeTransition?.(fromDeck, toDeck, overlapBars) ?? null;
          if (!analysis) {
            const all = this.ctx.listLibraryTracks();
            const tA = this.ctx.getDeckTrack?.(fromDeck) ?? all[0];
            const tB = this.ctx.getDeckTrack?.(toDeck) ?? all[1] ?? all[0];
            if (!tA || !tB) {
              return {
                jsonrpc: '2.0',
                id,
                result: { isError: true, content: [{ type: 'text', text: 'Need loaded tracks on both decks.' }] },
              };
            }
            analysis = analyzeTransitionCompatibility(tA, tB, null, null, overlapBars, fromDeck, toDeck);
          }
          this.emitAudit(
            toolName,
            `${fromDeck}->${toDeck} clash=${Math.round(analysis.vocalClashScore * 100)}%`,
            'OK',
            t0,
          );
          return {
            jsonrpc: '2.0',
            id,
            result: {
              content: [{ type: 'text', text: JSON.stringify(analysis) }],
            },
          };
        }

        case 'stage_custom_ghost_choreography': {
          if (!caps.stage_ghost_curves_and_crates) {
            this.emitAudit(toolName, 'denied by scope', 'DENIED_CAPABILITY', t0);
            return {
              jsonrpc: '2.0',
              id,
              result: { isError: true, content: [{ type: 'text', text: 'Capability stage_ghost_curves_and_crates is disabled.' }] },
            };
          }
          const anchorDeck = normalizeDeckArg(args.anchorDeck ?? 'A') ?? 'A';
          const anchorBar = Math.max(1, Math.round(Number(args.anchorBar ?? 17)));
          const durationBars = clampRange(Number(args.durationBars ?? 16), 4, 32).value;
          const headline =
            typeof args.headline === 'string' && args.headline.trim()
              ? args.headline.trim()
              : `${durationBars}-bar Custom Stem Choreography`;
          const lanes = Array.isArray(args.lanes) ? (args.lanes as ChoreographyLane[]) : [];
          const points = Array.isArray(args.points) ? (args.points as GhostCurvePoint[]) : undefined;
          const staged = this.ctx.stageCustomChoreography
            ? await this.ctx.stageCustomChoreography({
                anchorDeck,
                anchorBar,
                durationBars,
                headline,
                lanes,
                points,
                vocalClashScore: Number(args.vocalClashScore ?? 0),
                recommendAutoCarve: Boolean(args.recommendAutoCarve ?? false),
              })
            : await this.ctx.stageGhostTransition({
                sourceDeck: anchorDeck,
                targetDeck: anchorDeck === 'A' ? 'B' : 'A',
                durationBeats: durationBars * 4,
                headline,
                points: points ?? [
                  { t: 0.0, deckAFader: 1.0, deckBFader: 0.0, deckALowDb: 0.0, deckBLowDb: -26.0 },
                  { t: 0.5, deckAFader: 0.85, deckBFader: 0.85, deckALowDb: -16.0, deckBLowDb: -1.5 },
                  { t: 1.0, deckAFader: 0.0, deckBFader: 1.0, deckALowDb: -26.0, deckBLowDb: 0.0 },
                ],
              });
          this.emitAudit(toolName, `${anchorDeck}@bar${anchorBar} ${lanes.length}lanes`, 'STAGE_ONLY', t0);
          return {
            jsonrpc: '2.0',
            id,
            result: { content: [{ type: 'text', text: JSON.stringify(staged) }] },
          };
        }

        case 'set_ai_auto_carve': {
          const enabled = Boolean(args.enabled);
          const vocalDuckDb = clampRange(Number(args.vocalDuckDb ?? 3.5), 0, 12).value;
          const bassDuckDb = clampRange(Number(args.bassDuckDb ?? 4.0), 0, 12).value;
          this.ctx.setAutoCarve?.(enabled, vocalDuckDb, bassDuckDb);
          this.emitAudit(toolName, `enabled=${enabled} v=${vocalDuckDb}dB b=${bassDuckDb}dB`, 'OK', t0);
          return {
            jsonrpc: '2.0',
            id,
            result: {
              content: [{ type: 'text', text: JSON.stringify({ ok: true, enabled, vocalDuckDb, bassDuckDb }) }],
            },
          };
        }

        case 'architect_full_set_mix': {
          if (!caps.stage_ghost_curves_and_crates && !caps.read_library_and_analysis) {
            this.emitAudit(toolName, 'denied by scope', 'DENIED_CAPABILITY', t0);
            return {
              jsonrpc: '2.0',
              id,
              result: { isError: true, content: [{ type: 'text', text: 'Library & Ghost staging capability required.' }] },
            };
          }
          const trackIds = Array.isArray(args.trackIds) ? args.trackIds.map(String) : undefined;
          const overlapBars = clampRange(Number(args.overlapBars ?? 16), 4, 32).value;
          let plan = this.ctx.architectSet?.(trackIds, overlapBars);
          if (!plan) {
            const all = this.ctx.listLibraryTracks();
            const filtered = trackIds?.length
              ? all.filter((t) => trackIds.includes(t.id))
              : all;
            plan = architectFullSetMix(filtered.length > 0 ? filtered : all, {}, overlapBars);
          }
          this.emitAudit(
            toolName,
            `tracks=${plan.orderedTrackIds.length} avg=${plan.averageHarmonicScore}%`,
            'STAGE_ONLY',
            t0,
          );
          return {
            jsonrpc: '2.0',
            id,
            result: { content: [{ type: 'text', text: JSON.stringify(plan) }] },
          };
        }

        case 'seek_deck_to_bar': {
          const deck = normalizeDeckArg(args.deck);
          const bar = Math.max(1, Math.round(Number(args.bar ?? 1)));
          if (!deck) {
            return { jsonrpc: '2.0', id, error: { code: -32602, message: 'Invalid deck' } };
          }
          if (this.ctx.isDeckOnAirLocked(deck)) {
            this.emitAudit(toolName, `deck=${deck} bar=${bar}`, 'REJECTED_ON_AIR', t0);
            return {
              jsonrpc: '2.0',
              id,
              result: {
                isError: true,
                content: [{ type: 'text', text: `REJECTED_ON_AIR: Deck ${deck} is live on-air.` }],
              },
            };
          }
          const seekRes = (await this.ctx.seekDeckToBar?.(deck, bar)) ?? { ok: true };
          this.emitAudit(toolName, `deck=${deck} bar=${bar}`, seekRes.ok ? 'OK' : 'REJECTED_ON_AIR', t0);
          return {
            jsonrpc: '2.0',
            id,
            result: {
              isError: !seekRes.ok,
              content: [{ type: 'text', text: seekRes.ok ? `Aligned Deck ${deck} to Bar ${bar}.` : seekRes.error ?? 'Seek failed' }],
            },
          };
        }

        case 'set_deck_key_shift': {
          const deck = normalizeDeckArg(args.deck);
          if (!deck) {
            return { jsonrpc: '2.0', id, error: { code: -32602, message: 'Invalid deck' } };
          }
          const semitonesRes = clampRange(Math.round(Number(args.semitones ?? 0)), -12, 12);
          const ksRes = this.ctx.setDeckKeyShift?.(deck, semitonesRes.value) ?? { ok: true };
          this.emitAudit(
            toolName,
            `deck=${deck} shift=${semitonesRes.value}st`,
            semitonesRes.clamped ? 'CLAMPED_GAIN' : 'OK',
            t0,
          );
          return {
            jsonrpc: '2.0',
            id,
            result: {
              isError: !ksRes.ok,
              content: [{ type: 'text', text: ksRes.ok ? `Set Deck ${deck} key-shift to ${semitonesRes.value} semitones.` : ksRes.error ?? 'Failed' }],
            },
          };
        }

        case 'generate_ai_instrument_overdub': {
          const deckId = normalizeDeckArg(args.deck_id ?? args.deck);
          if (!deckId) {
            return { jsonrpc: '2.0', id, error: { code: -32602, message: 'Invalid deck_id' } };
          }
          const startSec = Math.max(0, Number(args.start_sec ?? 0));
          const endSec = Math.max(startSec + 4, Number(args.end_sec ?? startSec + 16));
          const instrument = (['electric_guitar', 'drums', 'guitar_and_drums'].includes(
            String(args.instrument ?? ''),
          )
            ? String(args.instrument)
            : 'electric_guitar') as OverdubInstrument;
          const style = (['match_singer', 'clean_ambient', 'blues_crunch', 'rock_lead', 'tight_groove'].includes(
            String(args.style ?? ''),
          )
            ? String(args.style)
            : 'match_singer') as OverdubStyle;
          const vramMode = (['auto', 'fast_6gb', 'stream_4gb', 'instant_dsp'].includes(
            String(args.vram_mode ?? ''),
          )
            ? String(args.vram_mode)
            : 'auto') as OverdubVramMode;
          const gain = clampRange(Number(args.gain ?? 0.9), 0, 1.5).value;

          const res = (await this.ctx.generateOverdub?.({
            deckId,
            startSec,
            endSec,
            instrument,
            style,
            vramMode,
            gain,
          })) ?? { ok: false, error: 'Overdub runtime unavailable in standalone mode' };

          this.emitAudit(
            toolName,
            `deck=${deckId} ${instrument} ${startSec.toFixed(1)}..${endSec.toFixed(1)}s`,
            res.ok ? 'OK' : 'DENIED_CAPABILITY',
            t0,
          );
          return {
            jsonrpc: '2.0',
            id,
            result: {
              isError: !res.ok,
              content: [{ type: 'text', text: JSON.stringify(res) }],
            },
          };
        }

        case 'extract_song_stem_overdub': {
          const deckId = normalizeDeckArg(args.deck_id ?? args.deck);
          if (!deckId) {
            return { jsonrpc: '2.0', id, error: { code: -32602, message: 'Invalid deck_id' } };
          }
          if (hasNullBytePath(args.source_file_path)) {
            return { jsonrpc: '2.0', id, error: { code: -32602, message: 'Invalid source_file_path' } };
          }
          const sourceAudioPath = sanitizeMcpPathArg(args.source_file_path) ?? '';
          if (!sourceAudioPath) {
            return {
              jsonrpc: '2.0',
              id,
              error: { code: -32602, message: 'source_file_path is required' },
            };
          }
          const startSec = Math.max(0, Number(args.start_sec ?? 0));
          const endSec = Math.max(startSec + 2, Number(args.end_sec ?? startSec + 12));
          const sourceStartSec = Math.max(0, Number(args.source_start_sec ?? 0));
          const sourceEndSec = Math.max(
            sourceStartSec + 1,
            Number(args.source_end_sec ?? sourceStartSec + 9),
          );
          const stemType = (['other', 'vocals', 'drums', 'bass'].includes(String(args.stem_type ?? ''))
            ? String(args.stem_type)
            : 'other') as OverdubStemType;
          const vramMode = (['auto', 'fast_6gb', 'stream_4gb', 'instant_dsp'].includes(
            String(args.vram_mode ?? ''),
          )
            ? String(args.vram_mode)
            : 'auto') as OverdubVramMode;
          const gain = clampRange(Number(args.gain ?? 0.9), 0, 1.5).value;

          const res = (await this.ctx.generateOverdub?.({
            deckId,
            startSec,
            endSec,
            instrument: `stem_${stemType}` as OverdubInstrument,
            style: 'match_singer',
            vramMode,
            gain,
            sourceMode: 'extract_stem',
            sourceAudioPath,
            sourceStartSec,
            sourceEndSec,
            stemType,
            autoMatchKey: true,
            autoMatchBpm: true,
          })) ?? { ok: false, error: 'Cross-song stem extractor unavailable in standalone mode' };

          this.emitAudit(
            toolName,
            `deck=${deckId} stem=${stemType} ${sourceStartSec.toFixed(1)}..${sourceEndSec.toFixed(1)}s`,
            res.ok ? 'OK' : 'DENIED_CAPABILITY',
            t0,
          );
          return {
            jsonrpc: '2.0',
            id,
            result: {
              isError: !res.ok,
              content: [{ type: 'text', text: JSON.stringify(res) }],
            },
          };
        }

        case 'clear_deck_overdub': {
          const deckId = normalizeDeckArg(args.deck_id ?? args.deck);
          if (!deckId) {
            return { jsonrpc: '2.0', id, error: { code: -32602, message: 'Invalid deck_id' } };
          }
          const slot = args.slot !== undefined ? Math.max(0, Math.min(3, Math.trunc(Number(args.slot)))) : undefined;
          const res = this.ctx.clearOverdub?.(deckId, slot) ?? { ok: true };
          this.emitAudit(
            toolName,
            `deck=${deckId} slot=${slot !== undefined ? slot : 'all'}`,
            res.ok ? 'OK' : 'DENIED_CAPABILITY',
            t0,
          );
          return {
            jsonrpc: '2.0',
            id,
            result: {
              isError: !res.ok,
              content: [{ type: 'text', text: `Cleared overdub ${slot !== undefined ? `slot ${slot}` : 'slots'} on Deck ${deckId}.` }],
            },
          };
        }

        case 'plan_verified_og_transition': {
          if (!caps.stage_ghost_curves_and_crates) {
            this.emitAudit(toolName, 'denied by scope', 'DENIED_CAPABILITY', t0);
            return {
              jsonrpc: '2.0',
              id,
              result: {
                isError: true,
                content: [{ type: 'text', text: 'Capability stage_ghost_curves_and_crates is disabled.' }],
              },
            };
          }
          if (hasNullBytePath(args.track_a_path) || hasNullBytePath(args.track_b_path)) {
            return { jsonrpc: '2.0', id, error: { code: -32602, message: 'Invalid track path argument' } };
          }
          const anchorDeck = normalizeDeckArg(args.anchor_deck ?? 'A') ?? 'A';
          const anchorBar =
            args.anchor_bar !== undefined ? Math.max(1, Math.round(Number(args.anchor_bar))) : 17;
          const applyToEngine = args.apply_to_engine !== false;
          const forceApply = Boolean(args.force_apply ?? false);

          const res = (await this.ctx.planVerifiedTransition?.({
            trackAPath: sanitizeMcpPathArg(args.track_a_path),
            trackBPath: sanitizeMcpPathArg(args.track_b_path),
            trackAId: typeof args.track_a_id === 'string' ? args.track_a_id : undefined,
            trackBId: typeof args.track_b_id === 'string' ? args.track_b_id : undefined,
            anchorBar,
            anchorDeck,
            applyToEngine,
            forceApply,
          })) ?? {
            ok: false,
            error: 'Verified transition planner unavailable in standalone mode.',
          };

          const tech = res.transition_plan?.technique ?? 'unknown';
          const passed = res.bad_mix_report?.passed;
          this.emitAudit(
            toolName,
            `bar=${anchorBar} tech=${tech} gate=${passed === false ? 'BLOCKED' : 'PASS'}`,
            res.ok ? (res.appliedToEngine ? 'OK' : 'STAGE_ONLY') : 'DENIED_CAPABILITY',
            t0,
          );
          return {
            jsonrpc: '2.0',
            id,
            result: {
              isError: !res.ok,
              content: [{ type: 'text', text: JSON.stringify(res) }],
            },
          };
        }

        case 'analyze_track_sur_taal': {
          if (!caps.read_library_and_analysis) {
            this.emitAudit(toolName, 'denied by scope', 'DENIED_CAPABILITY', t0);
            return {
              jsonrpc: '2.0',
              id,
              result: {
                isError: true,
                content: [{ type: 'text', text: 'Capability read_library_and_analysis is disabled.' }],
              },
            };
          }
          if (hasNullBytePath(args.track_path) || hasNullBytePath(args.vocals_path)) {
            return { jsonrpc: '2.0', id, error: { code: -32602, message: 'Invalid path argument' } };
          }
          const trackPath = sanitizeMcpPathArg(args.track_path) ?? '';
          if (!trackPath) {
            return { jsonrpc: '2.0', id, error: { code: -32602, message: 'track_path is required' } };
          }
          const res = (await this.ctx.analyzeTrackSurTaal?.({
            track_path: trackPath,
            vocals_path: sanitizeMcpPathArg(args.vocals_path),
            bpm_hint: args.bpm_hint !== undefined ? Number(args.bpm_hint) : undefined,
            is_vocal_stem: args.is_vocal_stem !== undefined ? Boolean(args.is_vocal_stem) : undefined,
          })) ?? { ok: false, error: 'Sur-Taal analyzer unavailable in standalone mode.' };
          const hasErr = res.ok === false || Boolean(res.error);
          this.emitAudit(toolName, `track=${path.basename(trackPath)}`, hasErr ? 'DENIED_CAPABILITY' : 'OK', t0);
          return {
            jsonrpc: '2.0',
            id,
            result: {
              isError: hasErr,
              content: [{ type: 'text', text: JSON.stringify(res) }],
            },
          };
        }

        case 'audit_mashup_sur_taal': {
          if (!caps.read_library_and_analysis) {
            this.emitAudit(toolName, 'denied by scope', 'DENIED_CAPABILITY', t0);
            return {
              jsonrpc: '2.0',
              id,
              result: {
                isError: true,
                content: [{ type: 'text', text: 'Capability read_library_and_analysis is disabled.' }],
              },
            };
          }
          for (const k of ['mashup_wav_path', 'plan_json_path', 'host_master_path', 'host_vocals_path']) {
            if (hasNullBytePath(args[k])) {
              return { jsonrpc: '2.0', id, error: { code: -32602, message: `Invalid ${k}` } };
            }
          }
          const res = (await this.ctx.auditMashupSurTaal?.({
            mashup_wav_path: sanitizeMcpPathArg(args.mashup_wav_path),
            plan_json_path: sanitizeMcpPathArg(args.plan_json_path),
            host_master_path: sanitizeMcpPathArg(args.host_master_path),
            host_vocals_path: sanitizeMcpPathArg(args.host_vocals_path),
          })) ?? { ok: false, error: 'Sur-Taal auditor unavailable in standalone mode.' };
          const hasErr = res.ok === false || Boolean(res.error);
          this.emitAudit(
            toolName,
            `passed=${String(res.passed ?? false)}`,
            hasErr ? 'DENIED_CAPABILITY' : 'OK',
            t0,
          );
          return {
            jsonrpc: '2.0',
            id,
            result: {
              isError: hasErr,
              content: [{ type: 'text', text: JSON.stringify(res) }],
            },
          };
        }

        case 'build_verified_mashup': {
          if (!caps.stage_ghost_curves_and_crates) {
            this.emitAudit(toolName, 'denied by scope', 'DENIED_CAPABILITY', t0);
            return {
              jsonrpc: '2.0',
              id,
              result: {
                isError: true,
                content: [{ type: 'text', text: 'Capability stage_ghost_curves_and_crates is disabled.' }],
              },
            };
          }
          for (const k of ['host_master_path', 'host_vocals_path', 'output_wav_path', 'output_mp3_path', 'plan_output_path', 'report_json_path']) {
            if (hasNullBytePath(args[k])) {
              return { jsonrpc: '2.0', id, error: { code: -32602, message: `Invalid ${k}` } };
            }
          }
          const hostMasterPath = sanitizeMcpPathArg(args.host_master_path) ?? '';
          const donorSpecs = Array.isArray(args.donor_specs) ? (args.donor_specs as Array<Record<string, unknown>>) : [];
          const trackPool = Array.isArray(args.track_pool) ? (args.track_pool as Array<Record<string, unknown>>) : [];
          const hasExplicitHost = Boolean(hostMasterPath && donorSpecs.length > 0);
          const hasTrackPool = trackPool.length >= 2;
          if (!hasExplicitHost && !hasTrackPool) {
            return {
              jsonrpc: '2.0',
              id,
              error: { code: -32602, message: 'Provide either (host_master_path and non-empty donor_specs) or track_pool (length >= 2)' },
            };
          }
          for (const ds of donorSpecs) {
            if (hasNullBytePath(ds.stem_path) || hasNullBytePath(ds.track_path)) {
              return { jsonrpc: '2.0', id, error: { code: -32602, message: 'Invalid donor_specs path' } };
            }
          }
          for (const tr of trackPool) {
            if (hasNullBytePath(tr.master_path) || hasNullBytePath(tr.vocals_path)) {
              return { jsonrpc: '2.0', id, error: { code: -32602, message: 'Invalid track_pool path' } };
            }
          }
          const reqPayload: SurTaalBuildRequest = {
            ...(args as Record<string, unknown>),
            ...(hostMasterPath ? { host_master_path: hostMasterPath } : {}),
            ...(donorSpecs.length > 0 ? { donor_specs: donorSpecs } : {}),
            ...(hasTrackPool ? { track_pool: trackPool } : {}),
          };
          const res = (await this.ctx.buildVerifiedMashup?.(reqPayload)) ?? {
            ok: false,
            error: 'Sur-Taal mashup builder unavailable in standalone mode.',
          };
          const hasErr = res.ok === false || res.refused === true || Boolean(res.error);
          this.emitAudit(
            toolName,
            hasTrackPool ? `track_pool=${trackPool.length}` : `host=${path.basename(hostMasterPath)} donors=${donorSpecs.length}`,
            hasErr ? 'DENIED_CAPABILITY' : 'STAGE_ONLY',
            t0,
          );
          return {
            jsonrpc: '2.0',
            id,
            result: {
              isError: hasErr,
              content: [{ type: 'text', text: JSON.stringify(res) }],
            },
          };
        }

        default:
          return {
            jsonrpc: '2.0',
            id,
            error: { code: -32601, message: `Unknown tool: ${toolName}` },
          };
    }
  }
}

export function startMcpHttpServer(
  ctx: McpRuntimeContext,
  port = 49200,
): { close: () => void; port: number } {
  const router = new McpJsonRpcRouter(ctx);

  const server = http.createServer((req, res) => {
    const urlPath = (req.url ?? '/').split('?')[0];
    res.setHeader('Access-Control-Allow-Origin', 'http://127.0.0.1');
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Accept');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');

    if (req.method === 'OPTIONS') {
      res.writeHead(204);
      res.end();
      return;
    }

    if (req.method === 'GET' && (urlPath === '/mcp' || urlPath === '/health')) {
      const accept = String(req.headers.accept ?? '');
      if (accept.includes('text/event-stream')) {
        res.writeHead(200, {
          'Content-Type': 'text/event-stream',
          'Cache-Control': 'no-cache',
          Connection: 'keep-alive',
        });
        res.write(`event: endpoint\ndata: http://127.0.0.1:${port}/mcp\n\n`);
        const keepalive = setInterval(() => {
          if (!res.writableEnded) {
            res.write(': ping\n\n');
          }
        }, 15000);
        req.on('close', () => clearInterval(keepalive));
        return;
      }
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          status: 'ok',
          server: 'cuedeck-mcp',
          protocolVersion: '2024-11-05',
          endpoint: `http://127.0.0.1:${port}/mcp`,
        }),
      );
      return;
    }

    if (req.method === 'GET' && urlPath.startsWith('/preview/')) {
      const trackId = decodeURIComponent(urlPath.slice('/preview/'.length));
      const track = ctx.listLibraryTracks().find((t) => t.id === trackId);
      if (!track || !track.filePath || !fs.existsSync(track.filePath)) {
        res.writeHead(404, {
          'Content-Type': 'application/json',
          'Cross-Origin-Resource-Policy': 'cross-origin',
        });
        res.end(JSON.stringify({ error: 'Track audio not found' }));
        return;
      }
      const ext = path.extname(track.filePath).toLowerCase();
      const mimeMap: Record<string, string> = {
        '.wav': 'audio/wav',
        '.mp3': 'audio/mpeg',
        '.flac': 'audio/flac',
        '.ogg': 'audio/ogg',
        '.m4a': 'audio/mp4',
      };
      const mime = mimeMap[ext] ?? 'application/octet-stream';
      const stat = fs.statSync(track.filePath);
      const rangeHeader = req.headers.range;
      if (rangeHeader && rangeHeader.startsWith('bytes=')) {
        const [startRaw, endRaw] = rangeHeader.replace('bytes=', '').split('-');
        const start = Math.max(0, parseInt(startRaw, 10) || 0);
        const end = endRaw ? Math.min(stat.size - 1, parseInt(endRaw, 10)) : stat.size - 1;
        res.writeHead(206, {
          'Content-Type': mime,
          'Content-Range': `bytes ${start}-${end}/${stat.size}`,
          'Accept-Ranges': 'bytes',
          'Content-Length': String(Math.max(0, end - start + 1)),
          'Cross-Origin-Resource-Policy': 'cross-origin',
        });
        fs.createReadStream(track.filePath, { start, end }).pipe(res);
      } else {
        res.writeHead(200, {
          'Content-Type': mime,
          'Accept-Ranges': 'bytes',
          'Content-Length': String(stat.size),
          'Cross-Origin-Resource-Policy': 'cross-origin',
        });
        fs.createReadStream(track.filePath).pipe(res);
      }
      return;
    }

    if (req.method === 'POST' && urlPath === '/mcp') {
      let body = '';
      req.on('data', (chunk) => {
        body += chunk.toString('utf8');
        if (body.length > 1024 * 1024) {
          if (!res.headersSent) {
            res.writeHead(413, { 'Content-Type': 'application/json' });
            res.end(
              JSON.stringify({
                jsonrpc: '2.0',
                id: null,
                error: { code: -32600, message: 'Request body exceeds 1 MB limit' },
              }),
            );
          }
          req.destroy();
        }
      });
      req.on('end', () => {
        void (async () => {
          try {
            const parsed = JSON.parse(body) as JsonRpcRequest | JsonRpcRequest[];
            if (Array.isArray(parsed)) {
              const responses: JsonRpcResponse[] = [];
              for (const item of parsed) {
                const r = await router.handleRpc(item);
                if (r) responses.push(r);
              }
              res.writeHead(200, { 'Content-Type': 'application/json' });
              res.end(JSON.stringify(responses));
            } else {
              const r = await router.handleRpc(parsed);
              if (!r) {
                res.writeHead(202);
                res.end();
              } else {
                res.writeHead(200, { 'Content-Type': 'application/json' });
                res.end(JSON.stringify(r));
              }
            }
          } catch (err) {
            res.writeHead(400, { 'Content-Type': 'application/json' });
            res.end(
              JSON.stringify({
                jsonrpc: '2.0',
                id: null,
                error: { code: -32700, message: err instanceof Error ? err.message : 'Parse error' },
              }),
            );
          }
        })();
      });
      return;
    }

    res.writeHead(404, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ error: 'Not found' }));
  });

  server.on('error', () => {
    // Graceful fallback if port 49200 is already occupied by another OpenDJ window
  });

  server.listen(port, '127.0.0.1');

  return {
    port,
    close: () => {
      try {
        server.close();
      } catch {
        // Ignore close errors
      }
    },
  };
}
