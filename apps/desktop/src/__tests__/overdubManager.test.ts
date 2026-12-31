import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import React from 'react';
import { flushSync } from 'react-dom';
import { createRoot } from 'react-dom/client';
import { describe, expect, it } from 'vitest';
import { STANDALONE_FIXTURE_TRACKS } from '../bridge/engineClient';
import { BoothStore } from '../engine/boothStore';
import {
  ActiveOverdubRibbons,
  OverdubBandmateTray,
} from '../components/OverdubBandmateTray';
import {
  generateInstantExtractedStemWav,
  generateInstantSynthOverdubWav,
  OverdubRegistry,
  probeDonorAudioFileAsync,
} from '../../electron/overdubManager';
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

  it('(e) v0.4.1 Cross-Song Stem Extraction: Instant WAV extraction (other & drums), MCP extract_song_stem_overdub tool, and STM UI tab/ribbon', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'cuedeck-stem-ext-'));
    try {
      const sr = 48000;
      const donorFrames = sr * 6;
      const donorL = new Float32Array(donorFrames);
      const donorR = new Float32Array(donorFrames);
      for (let i = 0; i < donorFrames; i++) {
        const t = i / sr;
        // Stereo melodic violin-like tone (wide side component) + kick pulse
        const melL = Math.sin(2 * Math.PI * 659.25 * t) * 0.35;
        const melR = Math.sin(2 * Math.PI * 659.25 * t + 1.1) * 0.35;
        const kick = Math.sin(2 * Math.PI * 95 * t) * Math.exp(-((i % (sr / 2)) / (sr / 2)) * 8) * 0.4;
        donorL[i] = melL + kick;
        donorR[i] = melR + kick;
      }
      const donorPath = path.join(tmpDir, 'donor_song.wav');
      writeStereoWavFile(donorPath, sr, donorL, donorR);

      const outOther = path.join(tmpDir, 'stem_other.wav');
      const resOther = await generateInstantExtractedStemWav({
        track: STANDALONE_FIXTURE_TRACKS[0],
        startSec: 4,
        endSec: 10,
        sourceAudioPath: donorPath,
        sourceTitle: 'Donor Song',
        sourceStartSec: 1,
        sourceEndSec: 5,
        stemType: 'other',
        outFilePath: outOther,
      });
      expect(fs.existsSync(outOther)).toBe(true);
      expect(resOther.durationSec).toBeCloseTo(6, 1);
      expect(resOther.rmsDb).toBeGreaterThan(-45);
      const pcmOther = decodeStereoWavSegment(outOther, 0, sr * 6);
      expect(Math.abs(pcmOther.left[0])).toBeLessThan(0.001);
      expect(Math.abs(pcmOther.left[pcmOther.left.length - 1])).toBeLessThan(0.001);

      const outDrums = path.join(tmpDir, 'stem_drums.wav');
      const resDrums = await generateInstantExtractedStemWav({
        track: STANDALONE_FIXTURE_TRACKS[0],
        startSec: 4,
        endSec: 10,
        sourceAudioPath: donorPath,
        sourceTitle: 'Donor Song',
        sourceStartSec: 1,
        sourceEndSec: 5,
        stemType: 'drums',
        outFilePath: outDrums,
      });
      expect(fs.existsSync(outDrums)).toBe(true);
      expect(resDrums.rmsDb).toBeGreaterThan(-45);

      // MCP Tool #17 extract_song_stem_overdub routing
      let capturedInstrument = '';
      let capturedSourceMode = '';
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
        generateOverdub: async (req) => {
          capturedInstrument = req.instrument;
          capturedSourceMode = req.sourceMode ?? '';
          return {
            ok: true,
            slot: 0,
            label: 'Melody Stem · Donor Song (+1 st · A minor)',
            instrument: req.instrument,
            sourceMode: req.sourceMode,
            startSec: req.startSec,
            durationSec: req.endSec - req.startSec,
            engineUsed: 'instant_dsp',
          };
        },
      });
      const mcpRes = await router.handleRpc({
        jsonrpc: '2.0',
        id: 17,
        method: 'tools/call',
        params: {
          name: 'extract_song_stem_overdub',
          arguments: {
            deck_id: 'A',
            start_sec: 8,
            end_sec: 16,
            source_file_path: donorPath,
            source_start_sec: 1,
            source_end_sec: 5,
            stem_type: 'other',
            vram_mode: 'instant_dsp',
          },
        },
      });
      expect((mcpRes?.result as { isError?: boolean }).isError).toBe(false);
      expect(capturedSourceMode).toBe('extract_stem');
      expect(capturedInstrument).toBe('stem_other');

      // UI tab switch + STM ribbon check (zero <select> elements)
      const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);
      store.upsertDeckOverdub('A', {
        slot: 0,
        loaded: true,
        label: 'Melody Stem · Donor Song (+1 st · A minor)',
        instrument: 'stem_other',
        startSec: 8,
        durationSec: 8,
        gain: 0.9,
        muted: false,
        activeNow: true,
      });
      const host = document.createElement('div');
      document.body.appendChild(host);
      const root = createRoot(host);
      try {
        flushSync(() => {
          root.render(
            React.createElement(
              React.Fragment,
              null,
              React.createElement(OverdubBandmateTray, {
                open: true,
                deckId: 'A',
                state: store.getState(),
                store,
                region: { startSec: 8, endSec: 16 },
                onRegionChange: () => {},
                onClose: () => {},
              }),
              React.createElement(ActiveOverdubRibbons, {
                deckId: 'A',
                overdubs: store.getState().decks.A.overdubs,
                store,
              }),
            ),
          );
        });
        const fromSongTab = host.querySelector(
          'button[aria-label="From Another Song"]',
        ) as HTMLButtonElement | null;
        expect(fromSongTab).not.toBeNull();
        flushSync(() => {
          fromSongTab!.click();
        });
        expect(host.querySelectorAll('select').length).toBe(0);
        expect(host.querySelector('button[aria-label="Browse Source Song File"]')).not.toBeNull();
        expect(host.querySelector('button[aria-label="Melody / Violin"]')).not.toBeNull();
        expect(host.querySelector('button[aria-label="Select Donor Ending Climax"]')).not.toBeNull();
        expect(host.querySelector('button[aria-label="Extract and Add Stem to Song"]')).not.toBeNull();
        expect(host.querySelector('.overdub-instr-tag.is-stem')?.textContent).toBe('STM');
        // Verify m:ss inputs (no raw seconds number input) & zero "Auto-fallback" jargon
        const startInput = host.querySelector(
          'input[aria-label="Source Slice Start Time"]',
        ) as HTMLInputElement | null;
        expect(startInput?.type).toBe('text');
        expect(startInput?.value).toMatch(/^\d+:\d{2}$/);
        expect(host.textContent).not.toContain('Auto-fallback');

        const probed = await probeDonorAudioFileAsync(donorPath);
        expect(probed.durationSec).toBeCloseTo(6, 1);
        expect(probed.title).toBe('Donor Song');
      } finally {
        flushSync(() => {
          root.unmount();
        });
        document.body.removeChild(host);
      }
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
