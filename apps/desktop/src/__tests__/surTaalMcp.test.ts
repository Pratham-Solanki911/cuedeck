import { describe, expect, it } from 'vitest';
import { STANDALONE_FIXTURE_TRACKS } from '../bridge/engineClient';
import {
  SurTaalAnalyzeRequest,
  SurTaalAuditRequest,
  SurTaalBuildRequest,
} from '../bridge/types';
import { MCP_TOOLS_LIST, McpJsonRpcRouter } from '../../electron/mcpServer';

describe('CueDeck E12 Sur-Taal MCP Tools (#19, #20, #21)', () => {
  it('exposes all 21 MCP tools with valid JSON schemas and routes Sur-Taal tools cleanly', async () => {
    expect(MCP_TOOLS_LIST.length).toBe(21);
    const names = MCP_TOOLS_LIST.map((t) => t.name);
    expect(names).toContain('analyze_track_sur_taal');
    expect(names).toContain('audit_mashup_sur_taal');
    expect(names).toContain('build_verified_mashup');

    for (const toolName of [
      'analyze_track_sur_taal',
      'audit_mashup_sur_taal',
      'build_verified_mashup',
    ]) {
      const spec = MCP_TOOLS_LIST.find((t) => t.name === toolName);
      expect(spec).toBeDefined();
      expect(spec?.inputSchema.type).toBe('object');
      expect(spec?.inputSchema.properties).toBeTypeOf('object');
    }

    let seenAnalyze: SurTaalAnalyzeRequest | undefined;
    let seenAudit: SurTaalAuditRequest | undefined;
    let seenBuild: SurTaalBuildRequest | undefined;

    const router = new McpJsonRpcRouter({
      getLiveState: () => ({}),
      listLibraryTracks: () => STANDALONE_FIXTURE_TRACKS,
      getCapabilities: () => ({
        read_library_and_analysis: true,
        read_live_telemetry: true,
        stage_ghost_curves_and_crates: true,
        control_live_transport_and_mixer: false,
      }),
      isDeckOnAirLocked: () => false,
      loadTrackToDeck: async () => ({ ok: true }),
      setMixerParams: () => ({ ok: true, applied: {} }),
      stageGhostTransition: async () => ({ txId: 'tx', status: 'staged', anchorBar: 17 }),
      approveStagedTransition: async () => ({ ok: true }),
      abortTransition: async () => ({ ok: true }),
      analyzeTrackSurTaal: async (req) => {
        seenAnalyze = req;
        return { ok: true, bpm: 129.0, alap_bar_count: 10, theka_locked_bar_count: 70 };
      },
      auditMashupSurTaal: async (req) => {
        seenAudit = req;
        return { passed: true, score_100: 98.4, violations: [] };
      },
      buildVerifiedMashup: async (req) => {
        seenBuild = req;
        return { ok: true, chosen_events_count: 3, sur_taal_audit: { passed: true } };
      },
    });

    const listResp = await router.handleRpc({
      jsonrpc: '2.0',
      id: 101,
      method: 'tools/list',
    });
    const listedTools = (listResp?.result as { tools: Array<{ name: string }> }).tools;
    expect(listedTools.length).toBe(21);

    const analyzeResp = await router.handleRpc({
      jsonrpc: '2.0',
      id: 102,
      method: 'tools/call',
      params: {
        name: 'analyze_track_sur_taal',
        arguments: { track_path: '/music/saopaulo_48k.wav', bpm_hint: 129 },
      },
    });
    expect((analyzeResp?.result as { isError?: boolean }).isError).toBe(false);
    expect(seenAnalyze?.track_path).toBe('/music/saopaulo_48k.wav');
    expect(seenAnalyze?.bpm_hint).toBe(129);

    const auditResp = await router.handleRpc({
      jsonrpc: '2.0',
      id: 103,
      method: 'tools/call',
      params: {
        name: 'audit_mashup_sur_taal',
        arguments: {
          mashup_wav_path: '/music/mashup.wav',
          plan_json_path: '/music/plan.json',
        },
      },
    });
    expect((auditResp?.result as { isError?: boolean }).isError).toBe(false);
    expect(seenAudit?.mashup_wav_path).toBe('/music/mashup.wav');

    const buildResp = await router.handleRpc({
      jsonrpc: '2.0',
      id: 104,
      method: 'tools/call',
      params: {
        name: 'build_verified_mashup',
        arguments: {
          host_master_path: '/music/saopaulo_48k.wav',
          donor_specs: [{ name: 'bloody_mary', stem_path: '/music/bm_vocals.wav', bpm: 100 }],
        },
      },
    });
    expect((buildResp?.result as { isError?: boolean }).isError).toBe(false);
    expect(seenBuild?.host_master_path).toBe('/music/saopaulo_48k.wav');

    const poolBuildResp = await router.handleRpc({
      jsonrpc: '2.0',
      id: 106,
      method: 'tools/call',
      params: {
        name: 'build_verified_mashup',
        arguments: {
          track_pool: [
            { name: 't1', master_path: '/music/t1.wav', vocals_path: '/music/t1_v.wav' },
            { name: 't2', master_path: '/music/t2.wav', vocals_path: '/music/t2_v.wav' },
          ],
          auto_select_host: true,
        },
      },
    });
    expect((poolBuildResp?.result as { isError?: boolean }).isError).toBe(false);
    expect(seenBuild?.track_pool?.length).toBe(2);

    // Capability denial gate: read_library_and_analysis=false blocks analyze_track_sur_taal
    const lockedRouter = new McpJsonRpcRouter({
      getLiveState: () => ({}),
      listLibraryTracks: () => STANDALONE_FIXTURE_TRACKS,
      getCapabilities: () => ({
        read_library_and_analysis: false,
        read_live_telemetry: true,
        stage_ghost_curves_and_crates: false,
        control_live_transport_and_mixer: false,
      }),
      isDeckOnAirLocked: () => false,
      loadTrackToDeck: async () => ({ ok: true }),
      setMixerParams: () => ({ ok: true, applied: {} }),
      stageGhostTransition: async () => ({ txId: 'tx', status: 'staged', anchorBar: 17 }),
      approveStagedTransition: async () => ({ ok: true }),
      abortTransition: async () => ({ ok: true }),
    });
    const deniedResp = await lockedRouter.handleRpc({
      jsonrpc: '2.0',
      id: 105,
      method: 'tools/call',
      params: {
        name: 'analyze_track_sur_taal',
        arguments: { track_path: '/music/saopaulo_48k.wav' },
      },
    });
    expect((deniedResp?.result as { isError?: boolean }).isError).toBe(true);
  });

  it('returns structured SUR_TAAL_APPLES_AND_ORANGES_REFUSAL with compatible_subsets and validates paths', async () => {
    const refusalPayload = {
      ok: false,
      refused: true,
      error_code: 'SUR_TAAL_APPLES_AND_ORANGES_REFUSAL',
      message: 'Sur-Taal refused track_pool mashup: incompatible tempo/key pairs.',
      missing_donors: ['rap_140', 'choir_6_8'],
      pair_refusals: [
        {
          pair: ['host_111', 'rap_140'],
          directions: [{ host: 'host_111', donor: 'rap_140', reasons: [{ code: 'RAP_STRETCH_EXCEEDED' }] }],
        },
      ],
      compatible_subsets: [
        { tracks: ['rap_140', 'rap_141'], host: 'rap_140', donor: 'rap_141', tempo_ratio: 0.9929, shift_semitones: 0 },
      ],
    };

    const router = new McpJsonRpcRouter({
      getLiveState: () => ({}),
      listLibraryTracks: () => STANDALONE_FIXTURE_TRACKS,
      getCapabilities: () => ({
        read_library_and_analysis: true,
        read_live_telemetry: true,
        stage_ghost_curves_and_crates: true,
        control_live_transport_and_mixer: false,
      }),
      isDeckOnAirLocked: () => false,
      loadTrackToDeck: async () => ({ ok: true }),
      setMixerParams: () => ({ ok: true, applied: {} }),
      stageGhostTransition: async () => ({ txId: 'tx', status: 'staged', anchorBar: 17 }),
      approveStagedTransition: async () => ({ ok: true }),
      abortTransition: async () => ({ ok: true }),
      buildVerifiedMashup: async () => refusalPayload,
    });

    const refuseResp = await router.handleRpc({
      jsonrpc: '2.0',
      id: 201,
      method: 'tools/call',
      params: {
        name: 'build_verified_mashup',
        arguments: {
          track_pool: [
            { name: 'host_111', master_path: '/music/host_111.wav' },
            { name: 'rap_140', master_path: '/music/rap_140.wav' },
            { name: 'rap_141', master_path: '/music/rap_141.wav' },
          ],
          auto_select_host: true,
        },
      },
    });
    const resultObj = refuseResp?.result as { isError?: boolean; content: Array<{ text: string }> };
    expect(resultObj.isError).toBe(true);
    const parsed = JSON.parse(resultObj.content[0].text) as typeof refusalPayload;
    expect(parsed.ok).toBe(false);
    expect(parsed.refused).toBe(true);
    expect(parsed.error_code).toBe('SUR_TAAL_APPLES_AND_ORANGES_REFUSAL');
    expect(parsed.compatible_subsets.length).toBe(1);
    expect(parsed.pair_refusals.length).toBe(1);

    // Null-byte path injection rejected cleanly with -32602
    const badPathResp = await router.handleRpc({
      jsonrpc: '2.0',
      id: 202,
      method: 'tools/call',
      params: {
        name: 'analyze_track_sur_taal',
        arguments: { track_path: '/music/bad\0path.wav' },
      },
    });
    expect(badPathResp?.error?.code).toBe(-32602);
  });
});
