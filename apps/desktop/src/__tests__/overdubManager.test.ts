import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import React from 'react';
import { flushSync } from 'react-dom';
import { createRoot } from 'react-dom/client';
import { describe, expect, it } from 'vitest';
import { STANDALONE_FIXTURE_TRACKS } from '../bridge/engineClient';
import { BoothStore } from '../engine/boothStore';
import { OverdubBandmateTray } from '../components/OverdubBandmateTray';
import { generateInstantSynthOverdubWav, OverdubRegistry } from '../../electron/overdubManager';
import { decodeStereoWavSegment, renderPlaylistAutoMixWav, writeStereoWavFile } from '../../electron/mixdownWav';
import { McpJsonRpcRouter } from '../../electron/mcpServer';

describe('CueDeck v0.4.0 AI Bandmate Overdub Suite', () => {
  it('(a) Instant Synth generates valid 48 kHz stereo WAV for electric_guitar and drums with non-zero RMS and 40ms edge fades', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'cuedeck-overdub-'));
    try {
      const gtrPath = path.join(tmpDir, 'guitar_overdub.wav');
      const drmPath = path.join(tmpDir, 'drums_overdub.wav');

      const gtrRes = await generateInstantSynthOverdubWav({
        track: STANDALONE_FIXTURE_TRACKS[0],
        startSec: 8,
        endSec: 16,
        instrument: 'electric_guitar',
        style: 'match_singer',
        outFilePath: gtrPath,
      });

      expect(fs.existsSync(gtrPath)).toBe(true);
      expect(gtrRes.durationSec).toBeCloseTo(8, 1);
      expect(gtrRes.rmsDb).toBeGreaterThan(-45);
      expect(gtrRes.detectedKey).toBe('A minor');

      const gtrPcm = decodeStereoWavSegment(gtrPath, 0, 48000 * 8);
      expect(gtrPcm.sampleRate).toBe(48000);
      expect(gtrPcm.left.length).toBe(48000 * 8);
      // 40 ms cosine fade-in / fade-out keeps sample 0 and final sample silent
      expect(Math.abs(gtrPcm.left[0])).toBeLessThan(0.001);
      expect(Math.abs(gtrPcm.left[gtrPcm.left.length - 1])).toBeLessThan(0.001);

      const drmRes = await generateInstantSynthOverdubWav({
        track: STANDALONE_FIXTURE_TRACKS[1],
        startSec: 4,
        endSec: 12,
        instrument: 'drums',
        style: 'tight_groove',
        outFilePath: drmPath,
      });

      expect(fs.existsSync(drmPath)).toBe(true);
      expect(drmRes.rmsDb).toBeGreaterThan(-45);
      const drmPcm = decodeStereoWavSegment(drmPath, 0, 48000 * 8);
      expect(Math.abs(drmPcm.left[0])).toBeLessThan(0.001);
      expect(Math.abs(drmPcm.left[drmPcm.left.length - 1])).toBeLessThan(0.001);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('(b) Playlist WAV export mixes active non-muted overdubs at startSec and ignores muted overdubs', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'cuedeck-od-mix-'));
    try {
      const sr = 48000;
      const frames = sr * 4;
      const silentL = new Float32Array(frames);
      const silentR = new Float32Array(frames);
      const baseWav = path.join(tmpDir, 'base_silence.wav');
      writeStereoWavFile(baseWav, sr, silentL, silentR);

      const odWav = path.join(tmpDir, 'od_tone.wav');
      const toneL = new Float32Array(sr * 1).fill(0.4);
      const toneR = new Float32Array(sr * 1).fill(0.4);
      writeStereoWavFile(odWav, sr, toneL, toneR);

      const outActive = path.join(tmpDir, 'mix_with_od.wav');
      renderPlaylistAutoMixWav({
        tracks: [
          {
            id: 't1',
            filePath: baseWav,
            bpm: 124,
            overdubs: [{ filePath: odWav, startSec: 1.5, gain: 0.75, muted: false }],
          },
        ],
        vibe: 'smooth_blend',
        outFilePath: outActive,
      });

      const pcmActive = decodeStereoWavSegment(outActive, 0, frames);
      expect(Math.abs(pcmActive.left[sr * 0.5])).toBeLessThan(0.001); // Before startSec=1.5s
      expect(Math.abs(pcmActive.left[sr * 2.0])).toBeGreaterThan(0.25); // Active at 2.0s

      const outMuted = path.join(tmpDir, 'mix_muted_od.wav');
      renderPlaylistAutoMixWav({
        tracks: [
          {
            id: 't1',
            filePath: baseWav,
            bpm: 124,
            overdubs: [{ filePath: odWav, startSec: 1.5, gain: 0.75, muted: true }],
          },
        ],
        vibe: 'smooth_blend',
        outFilePath: outMuted,
      });
      const pcmMuted = decodeStereoWavSegment(outMuted, 0, frames);
      expect(Math.abs(pcmMuted.left[sr * 2.0])).toBeLessThan(0.001);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('(c) OverdubRegistry, MCP generate/clear overdub tools, and OverdubBandmateTray render with 0 <select> elements', async () => {
    const reg = new OverdubRegistry();
    expect(reg.pickFreeSlot('A')).toBe(0);
    reg.setSlot('A', {
      slot: 0,
      loaded: true,
      label: 'Electric Guitar',
      instrument: 'electric_guitar',
      startSec: 8,
      durationSec: 16,
      gain: 0.9,
      muted: false,
      activeNow: false,
    });
    expect(reg.pickFreeSlot('A')).toBe(1);
    expect(reg.listDeck('A', 12)[0].activeNow).toBe(true);
    expect(reg.listDeck('A', 2)[0].activeNow).toBe(false);

    let clearedDeck = '';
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
      stageGhostTransition: async () => ({ txId: 'tx', status: 'staged', anchorBar: 1 }),
      approveStagedTransition: async () => ({ ok: true }),
      abortTransition: async () => ({ ok: true }),
      generateOverdub: async (req) => ({
        ok: true,
        slot: 0,
        label: `Electric Guitar · warm melodic`,
        instrument: req.instrument,
        startSec: req.startSec,
        durationSec: req.endSec - req.startSec,
        engineUsed: 'instant_dsp',
      }),
      clearOverdub: (dk) => {
        clearedDeck = dk;
        return { ok: true };
      },
    });

    const genResp = await router.handleRpc({
      jsonrpc: '2.0',
      id: 1,
      method: 'tools/call',
      params: {
        name: 'generate_ai_instrument_overdub',
        arguments: {
          deck_id: 'A',
          start_sec: 8,
          end_sec: 24,
          instrument: 'electric_guitar',
          style: 'match_singer',
          vram_mode: 'instant_dsp',
        },
      },
    });
    expect((genResp?.result as { isError?: boolean }).isError).toBe(false);

    await router.handleRpc({
      jsonrpc: '2.0',
      id: 2,
      method: 'tools/call',
      params: { name: 'clear_deck_overdub', arguments: { deck_id: 'A', slot: 0 } },
    });
    expect(clearedDeck).toBe('A');

    // Render tray UI and check zero native <select> + accessible controls
    const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);
    const host = document.createElement('div');
    document.body.appendChild(host);
    const root = createRoot(host);
    try {
      flushSync(() => {
        root.render(
          React.createElement(OverdubBandmateTray, {
            open: true,
            deckId: 'A',
            state: store.getState(),
            store,
            region: { startSec: 8, endSec: 24 },
            onRegionChange: () => {},
            onClose: () => {},
          }),
        );
      });
      expect(host.querySelectorAll('select').length).toBe(0);
      expect(host.querySelector('button[aria-label="Add Guitar to Song"]')).not.toBeNull();
      expect(host.querySelector('button[aria-label="Electric Guitar"]')).not.toBeNull();
      expect(host.querySelector('button[aria-label="Instant"]')).not.toBeNull();
      expect(host.querySelector('button[aria-label="Studio AI"]')).not.toBeNull();
    } finally {
      flushSync(() => {
        root.unmount();
      });
      document.body.removeChild(host);
    }
  });

  it('(d) P1 transport race fix: auditionOverdub starts playback instead of pausing AutoMix, and cold toggleAutoMixPlay avoids redundant reload', () => {
    const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);
    let reloadCount = 0;
    store.onTrackLoadRequested(() => {
      reloadCount += 1;
    });

    // Deck A is already preloaded with track1; starting AutoMix from idle must NOT reload Deck A
    expect(store.getState().decks.A.track?.id).toBe(STANDALONE_FIXTURE_TRACKS[0].id);
    expect(store.toggleAutoMixPlay()).toBe(true);
    expect(reloadCount).toBe(0);
    expect(store.getState().autoMix.runState).toBe('playing');
    expect(store.getState().decks.A.transportState).toBe('PLAYING_LATCHED');

    // Simulate the race condition: autoMix.runState stays 'playing' while Deck A stops at cue
    store.pressCueDown('A', { shift: true });
    store.releaseCueUp('A');
    expect(store.getState().autoMix.runState).toBe('playing');
    expect(store.getState().decks.A.transportState).toBe('STOPPED_AT_CUE');

    // auditionOverdub MUST latch Deck A back to PLAYING_LATCHED and keep autoMix.runState === 'playing'
    expect(store.auditionOverdub('A', 8)).toBe(true);
    expect(store.getState().autoMix.runState).toBe('playing');
    expect(store.getState().decks.A.transportState).toBe('PLAYING_LATCHED');

    // setPreferredOverdubMode updates preference cleanly
    store.setPreferredOverdubMode('stream_4gb');
    expect(store.getState().preferredOverdubMode).toBe('stream_4gb');
  });
});
