import * as fs from 'node:fs';
import * as http from 'node:http';
import * as path from 'node:path';
import {
  DeckId,
  GhostStageRequest,
  McpAuditEntry,
  McpCapabilityConfig,
  TrackMetadata,
} from '../src/bridge/types';

export interface McpRuntimeContext {
  getLiveState: () => Record<string, unknown>;
  listLibraryTracks: () => TrackMetadata[];
  getCapabilities: () => McpCapabilityConfig;
  isDeckOnAirLocked: (deckId: DeckId) => boolean;
  loadTrackToDeck: (deckId: DeckId, trackId: string) => Promise<{ ok: boolean; error?: string }>;
  setMixerParams: (params: Record<string, unknown>) => {
    ok: boolean;
    clamped?: boolean;
    applied: Record<string, unknown>;
    error?: string;
  };
  stageGhostTransition: (req: GhostStageRequest) => Promise<{ txId: string; status: string; anchorBar: number }>;
  approveStagedTransition: (txId?: string) => Promise<{ ok: boolean; error?: string }>;
  abortTransition: (txId?: string) => Promise<{ ok: boolean }>;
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
  const s = String(raw ?? '').trim().toUpperCase().replace(/^DECK_/, '');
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
    description: 'Load a library track onto Deck A/B/C/D. Enforces On-Air Lock (rejects playing audible decks).',
    inputSchema: {
      type: 'object',
      required: ['deck', 'trackId'],
      properties: {
        deck: { type: 'string', enum: ['A', 'B', 'C', 'D'] },
        trackId: { type: 'string' },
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
          serverInfo: { name: 'cuedeck-mcp', version: '0.1.0' },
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
          const tracks = this.ctx.listLibraryTracks().map((t) => ({
            id: t.id,
            title: t.title,
            artist: t.artist,
            fileName: t.fileName,
            bpm: t.bpm,
            camelotKey: t.camelotKey,
            durationSeconds: t.durationSeconds,
            integratedLufs: t.integratedLufs,
          }));
          this.emitAudit(toolName, `count=${tracks.length}`, 'OK', t0);
          return {
            jsonrpc: '2.0',
            id,
            result: {
              content: [{ type: 'text', text: JSON.stringify(tracks, null, 2) }],
            },
          };
        }

        case 'load_track_to_deck': {
          const deck = normalizeDeckArg(args.deck);
          const trackId = String(args.trackId ?? '').trim();
          if (!deck || !trackId) {
            return {
              jsonrpc: '2.0',
              id,
              error: { code: -32602, message: 'Invalid deck or trackId parameter' },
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

        default:
          return {
            jsonrpc: '2.0',
            id,
            error: { code: -32601, message: `Unknown tool: ${toolName}` },
          };
      }
    }

    return {
      jsonrpc: '2.0',
      id,
      error: { code: -32601, message: `Method not found: ${method}` },
    };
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
