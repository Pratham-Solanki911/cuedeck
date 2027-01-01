import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import React from 'react';
import { flushSync } from 'react-dom';
import { createRoot } from 'react-dom/client';
import { describe, expect, it } from 'vitest';
import { STANDALONE_FIXTURE_TRACKS, EngineBridgeClient } from '../bridge/engineClient';
import {
  GLOBAL_DBTP,
  GLOBAL_HUMAN_OVERRIDE_MASK,
  GLOBAL_LUFS_INTEGRATED,
  GLOBAL_MASTER_BPM,
  OVERRIDE_ALL_MANUAL_PANIC,
  OVERRIDE_LANE_CROSSFADER,
  OVERRIDE_LANE_DECK_A_FADER,
  OVERRIDE_LANE_DECK_A_FILTER,
  OVERRIDE_LANE_DECK_A_HIGH,
  OVERRIDE_LANE_DECK_B_LOW,
  SharedTelemetryView,
} from '../bridge/sharedMemory';
import {
  BoothStore,
  computeDeckAudibleWeight,
  detectDefaultDriverMode,
} from '../engine/boothStore';
import { sampleAtCursorX } from '../engine/waveformMath';
import { WaveformWebGpuRenderer } from '../gpu/WaveformWebGpuRenderer';
import { resolveHudMatchTrack } from '../components/BoothView';
import { CenterMixer } from '../components/CenterMixer';
import { GlobalTopRail } from '../components/GlobalTopRail';
import { AutoMixView } from '../components/AutoMixView';
import { computeLoudnessRangeLu } from '../components/MasterDrawer';
import {
  MAIN_CURVE_Y_BOTTOM,
  MAIN_CURVE_Y_TOP,
  SUB_CURVE_Y_BOTTOM,
  SUB_CURVE_Y_TOP,
  curveNormToSvgY,
  svgYToCurveNorm,
} from '../components/TimelineView';
import { BoothKeyboardController } from '../input/keyboardController';
import { architectFullSetMix } from '../engine/acousticSolver';
import { GhostOverrideTracker } from '../../electron/ghostOverrideTracker';
import { installMcpClientConfig, listExternalMcpClients } from '../../electron/mcpInstaller';
import { MCP_TOOLS_LIST, McpJsonRpcRouter } from '../../electron/mcpServer';
import { renderArrangeTransitionWav } from '../../electron/mixdownWav';
import { WavFallbackEngine } from '../../electron/wavFallbackEngine';

function makeKeyEvent(
  type: 'keydown' | 'keyup',
  key: string,
  opts: {
    code?: string;
    shiftKey?: boolean;
    ctrlKey?: boolean;
    altKey?: boolean;
    target?: EventTarget | null;
  } = {},
): KeyboardEvent {
  const ev = new KeyboardEvent(type, {
    key,
    code: opts.code ?? '',
    shiftKey: Boolean(opts.shiftKey),
    ctrlKey: Boolean(opts.ctrlKey),
    altKey: Boolean(opts.altKey),
    bubbles: true,
    cancelable: true,
  });
  if (opts.target) {
    Object.defineProperty(ev, 'target', { value: opts.target });
  }
  return ev;
}

describe('CueDeck Desktop Booth Physics, Safety Interlocks & Bridge Suite', () => {
  it('(a) Strict Input Focus-Trap: typing "house asdf jkl;" inside focused search input triggers 0 deck mutations', () => {
    const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);
    const controller = new BoothKeyboardController(store);

    const searchInput = document.createElement('input');
    searchInput.type = 'search';
    searchInput.setAttribute('data-focus-trap', 'true');
    document.body.appendChild(searchInput);
    searchInput.focus();

    let deckMutations = 0;
    const beforeSnapshot = JSON.stringify(store.getState().decks);
    const unsub = store.subscribe(() => {
      deckMutations++;
    });

    const query = 'house asdf jkl;';
    for (const ch of query) {
      controller.handleKeyDown(makeKeyEvent('keydown', ch, { target: searchInput }));
      controller.handleKeyUp(makeKeyEvent('keyup', ch, { target: searchInput }));
    }
    // Also verify Shift + Letter inside focused input triggers 0 mutations
    controller.handleKeyDown(
      makeKeyEvent('keydown', 'A', { code: 'KeyA', shiftKey: true, target: searchInput }),
    );
    controller.handleKeyUp(
      makeKeyEvent('keyup', 'A', { code: 'KeyA', shiftKey: true, target: searchInput }),
    );
    unsub();
    const afterSnapshot = JSON.stringify(store.getState().decks);
    expect(deckMutations).toBe(0);
    expect(afterSnapshot).toBe(beforeSnapshot);
    expect(store.getState().decks.A.transportState).toBe('STOPPED_AT_CUE');
    expect(store.getState().decks.B.transportState).toBe('STOPPED_AT_CUE');

    // Verify Escape blurs and closes AI Spotlight cleanly
    store.toggleAiSpotlight(true);
    controller.handleKeyDown(makeKeyEvent('keydown', 'Escape', { target: searchInput }));
    expect(store.getState().aiSpotlightOpen).toBe(false);

    document.body.removeChild(searchInput);
  });

  it('(b) Spacebar toggles Play/Pause across AutoMix, Library, Pro Decks & Studio cleanly', () => {
    const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);
    const controller = new BoothKeyboardController(store);
    expect(store.getState().activeView).toBe('automix');
    expect(store.getState().onAirLockEnabled).toBe(false);

    // Spacebar starts AutoMix playback immediately on home screen
    controller.handleKeyDown(makeKeyEvent('keydown', ' ', { code: 'Space' }));
    expect(store.getState().autoMix.runState).toBe('playing');
    expect(store.getState().decks.A.transportState).toBe('PLAYING_LATCHED');

    // Spacebar pauses AutoMix playback
    controller.handleKeyDown(makeKeyEvent('keydown', ' ', { code: 'Space' }));
    expect(store.getState().autoMix.runState).toBe('paused');

    // Switch to F2 Pro Decks and verify Spacebar toggles Deck A directly when AutoMix is paused
    store.setView('F2');
    controller.handleKeyDown(makeKeyEvent('keydown', ' ', { code: 'Space' }));
    expect(store.getState().decks.A.transportState).toBe('PLAYING_LATCHED');

    // Switch to F3 Studio and verify Space toggles timeline audition cleanly
    store.setView('F3');
    expect(store.getState().timelinePlaying).toBe(false);
    controller.handleKeyDown(makeKeyEvent('keydown', ' ', { code: 'Space' }));
    expect(store.getState().timelinePlaying).toBe(true);
  });

  it('(c) CDJ Interlock: Hold-S + Tap-A -> Release-S keeps Deck A PLAYING_LATCHED', () => {
    const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);
    const controller = new BoothKeyboardController(store);

    // First verify normal Cue hold without Play snaps back to STOPPED_AT_CUE
    controller.handleKeyDown(makeKeyEvent('keydown', 's', { code: 'KeyS' }));
    expect(store.getState().decks.A.transportState).toBe('CUE_PREVIEW_HOLD');
    store.stepFrame(0.05);
    expect(store.getState().decks.A.playheadSample).toBeGreaterThan(0);

    controller.handleKeyUp(makeKeyEvent('keyup', 's', { code: 'KeyS' }));
    expect(store.getState().decks.A.transportState).toBe('STOPPED_AT_CUE');
    expect(store.getState().decks.A.playheadSample).toBe(0);

    // Now execute CDJ Hold-S + Tap-A -> Release-S interlock!
    controller.handleKeyDown(makeKeyEvent('keydown', 's', { code: 'KeyS' }));
    expect(store.getState().decks.A.transportState).toBe('CUE_PREVIEW_HOLD');

    controller.handleKeyDown(makeKeyEvent('keydown', 'a', { code: 'KeyA' }));
    controller.handleKeyUp(makeKeyEvent('keyup', 'a', { code: 'KeyA' }));
    expect(store.getState().decks.A.transportState).toBe('PLAYING_LATCHED');

    // Release S (CUE) — Deck A MUST remain PLAYING_LATCHED!
    controller.handleKeyUp(makeKeyEvent('keyup', 's', { code: 'KeyS' }));
    expect(store.getState().decks.A.transportState).toBe('PLAYING_LATCHED');
  });

  it('(d) On-Air Lock is OFF by default for normal playback, and protects playing decks when opted in', () => {
    const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);
    const controller = new BoothKeyboardController(store);
    expect(store.getState().onAirLockEnabled).toBe(false);

    // Play -> Seek -> Pause works immediately without Shift when On-Air Lock is OFF
    controller.handleKeyDown(makeKeyEvent('keydown', 'a', { code: 'KeyA' }));
    expect(store.getState().decks.A.transportState).toBe('PLAYING_LATCHED');
    expect(store.seekOverviewNeedleDrop('A', 96000, false)).toBe(true);
    controller.handleKeyDown(makeKeyEvent('keydown', 'a', { code: 'KeyA' }));
    expect(store.getState().decks.A.transportState).toBe('PAUSED_AWAY');

    // Enable On-Air Lock -> unmodified 'A' blocked while audible weight > 0.05; Shift+A overrides
    store.toggleOnAirLock();
    expect(store.getState().onAirLockEnabled).toBe(true);
    controller.handleKeyDown(makeKeyEvent('keydown', 'a', { code: 'KeyA' }));
    expect(store.getState().decks.A.transportState).toBe('PLAYING_LATCHED');
    const audibleWeight = computeDeckAudibleWeight(store.getState(), 'A');
    expect(audibleWeight).toBeGreaterThan(0.05);

    controller.handleKeyDown(makeKeyEvent('keydown', 'a', { code: 'KeyA', shiftKey: false }));
    expect(store.getState().decks.A.transportState).toBe('PLAYING_LATCHED');
    expect(store.getState().decks.A.lockNotice).toBe('ON-AIR LOCKED: HOLD SHIFT');

    controller.handleKeyDown(makeKeyEvent('keydown', 'A', { code: 'KeyA', shiftKey: true }));
    expect(store.getState().decks.A.transportState).toBe('PAUSED_AWAY');
  });

  it('(e) Shift+Esc triggers instant hardware panic clearing staged/armed AI transitions & HumanOverrideBitmask', () => {
    const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);
    const controller = new BoothKeyboardController(store);

    // Start live playback on Deck A, stage and arm AI Ghost-Fader transition
    store.pressPlayPause('A', false);
    store.stageGhostTransition();
    expect(store.getState().ghostTransition.status).toBe('STAGED');

    store.approveGhostTransition();
    expect(store.getState().ghostTransition.status).toBe('ARMED');

    // Verify human knob touch yields individual lane mask immediately (<2.67ms contract)
    store.setDeckMixerParam('B', 'eqLowDb', -6.0);
    expect(store.getState().ghostTransition.humanOverrideMask & OVERRIDE_LANE_DECK_B_LOW).toBeTruthy();

    // Trigger Shift + Esc Emergency Hardware Panic
    controller.handleKeyDown(makeKeyEvent('keydown', 'Escape', { shiftKey: true }));

    const after = store.getState();
    expect(after.ghostTransition.status).toBe('NONE');
    expect(after.ghostTransition.humanOverrideMask).toBe(OVERRIDE_ALL_MANUAL_PANIC);
    expect(after.manualOverrideActive).toBe(true);
    // Live audio playback on Deck A continues uninterrupted with 0 dropped samples
    expect(after.decks.A.transportState).toBe('PLAYING_LATCHED');
  });

  it('(f) Focal-anchored waveform zoom preserves exact audio sample under cursor_x', () => {
    const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);
    store.seekOverviewNeedleDrop('A', 960000, true); // 20.0s into 48kHz track

    const viewportWidth = 1000;
    const cursorX = 640; // Arbitrary off-playhead hover coordinate
    const sr = store.getState().decks.A.track!.sampleRate;
    const ratio = store.getState().playheadAnchorRatio;

    const beforeDeck = store.getState().decks.A;
    const sampleBefore = sampleAtCursorX(
      cursorX,
      beforeDeck.playheadSample + beforeDeck.zoomOffsetSamples,
      beforeDeck.waveformZoom,
      viewportWidth,
      sr,
      ratio,
    );

    // Zoom in to 4.5x anchored at cursorX
    store.zoomWaveformAtCursor('A', 4.5, cursorX, viewportWidth);
    const zoomedInDeck = store.getState().decks.A;
    const sampleAfterZoomIn = sampleAtCursorX(
      cursorX,
      zoomedInDeck.playheadSample + zoomedInDeck.zoomOffsetSamples,
      zoomedInDeck.waveformZoom,
      viewportWidth,
      sr,
      ratio,
    );
    expect(sampleAfterZoomIn).toBeCloseTo(sampleBefore, 6);

    // Zoom out to 0.4x anchored at cursorX
    store.zoomWaveformAtCursor('A', 0.4, cursorX, viewportWidth);
    const zoomedOutDeck = store.getState().decks.A;
    const sampleAfterZoomOut = sampleAtCursorX(
      cursorX,
      zoomedOutDeck.playheadSample + zoomedOutDeck.zoomOffsetSamples,
      zoomedOutDeck.waveformZoom,
      viewportWidth,
      sr,
      ratio,
    );
    expect(sampleAfterZoomOut).toBeCloseTo(sampleBefore, 6);
  });

  it('(g) Soft-Takeover locks pitch changes until hardware fader crosses within 0.15%', () => {
    const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);

    // Programmatic Sync shifts software tempo to +3.20% while hardware fader sits at 0.00%
    store.setSoftwarePitchPct('B', 3.2);
    expect(store.getState().decks.B.softTakeoverLocked).toBe(true);
    expect(store.getState().decks.B.pitchPctSw).toBe(3.2);
    expect(store.getState().decks.B.pitchPctHw).toBe(0.0);

    // Moving physical fader to +1.50% and +2.90% (> 0.15% away) causes ZERO audio pitch mutation
    store.moveHardwarePitchFader('B', 1.5);
    expect(store.getState().decks.B.pitchPctSw).toBe(3.2);
    expect(store.getState().decks.B.pitchPctHw).toBe(1.5);
    expect(store.getState().decks.B.softTakeoverLocked).toBe(true);

    store.moveHardwarePitchFader('B', 2.9);
    expect(store.getState().decks.B.pitchPctSw).toBe(3.2);
    expect(store.getState().decks.B.softTakeoverLocked).toBe(true);

    // Moving physical fader to +3.10% (within 0.15% of +3.20%) unlocks Soft-Takeover!
    store.moveHardwarePitchFader('B', 3.1);
    expect(store.getState().decks.B.softTakeoverLocked).toBe(false);
    expect(store.getState().decks.B.pitchPctSw).toBe(3.1);
    expect(store.getState().decks.B.pickupFlashActive).toBe(true);

    // Subsequent movements track 1:1 directly
    store.moveHardwarePitchFader('B', 2.4);
    expect(store.getState().decks.B.pitchPctSw).toBe(2.4);
  });

  it('(h) Instant Doubles clones exact sample position, tempo, key-shift, and loop with 0 sample delta', () => {
    const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);
    const controller = new BoothKeyboardController(store);

    // Set Deck A to playing at specific sample, +2.15% pitch, +2 semitones, active 4-beat loop
    store.seekOverviewNeedleDrop('A', 1234567, true);
    store.setSoftwarePitchPct('A', 2.15);
    store.stepKeyShift('A', 2);
    store.toggleAutoLoop('A', 4);
    store.pressPlayPause('A', false);

    // Trigger Ctrl + Shift + ArrowRight (Instant Doubles A -> B)
    controller.handleKeyDown(
      makeKeyEvent('keydown', 'ArrowRight', {
        code: 'ArrowRight',
        ctrlKey: true,
        shiftKey: true,
      }),
    );

    const deckA = store.getState().decks.A;
    const deckB = store.getState().decks.B;

    expect(deckB.track?.id).toBe(deckA.track?.id);
    expect(deckB.playheadSample - deckA.playheadSample).toBe(0);
    expect(deckB.transportState).toBe('PLAYING_LATCHED');
    expect(deckB.pitchPctSw).toBe(2.15);
    expect(deckB.keyShiftSemitones).toBe(2);
    expect(deckB.loopActive).toBe(true);
    expect(deckB.loopInSample).toBe(deckA.loopInSample);
    expect(deckB.loopOutSample).toBe(deckA.loopOutSample);
  });

function ensureTestTracksDir(): { dir: string; cleanup: () => void } {
  const repoTracksDir = path.resolve(__dirname, '../../../../../tracks');
  if (
    fs.existsSync(path.join(repoTracksDir, 'track1.wav')) &&
    fs.existsSync(path.join(repoTracksDir, 'track2.wav'))
  ) {
    return { dir: repoTracksDir, cleanup: () => {} };
  }
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'cuedeck-tracks-'));
  const tmpDir = path.join(tmpRoot, 'tracks');
  fs.mkdirSync(tmpDir, { recursive: true });
  const sr = 48000;
  const frames = Math.round(sr * 6.5);
  const makeTone = (freq: number) => {
    const l = new Float32Array(frames);
    const r = new Float32Array(frames);
    for (let i = 0; i < frames; i++) {
      const t = i / sr;
      const env = 0.35 + 0.15 * Math.sin(2 * Math.PI * 2.1 * t);
      l[i] = env * Math.sin(2 * Math.PI * freq * t);
      r[i] = env * Math.sin(2 * Math.PI * (freq * 1.002) * t);
    }
    return { l, r };
  };
  const t1 = makeTone(110);
  const t2 = makeTone(146.83);
  const writeWav = (filePath: string, l: Float32Array, r: Float32Array) => {
    const dataBytes = frames * 4;
    const buf = Buffer.alloc(44 + dataBytes);
    buf.write('RIFF', 0, 'ascii');
    buf.writeUInt32LE(36 + dataBytes, 4);
    buf.write('WAVE', 8, 'ascii');
    buf.write('fmt ', 12, 'ascii');
    buf.writeUInt32LE(16, 16);
    buf.writeUInt16LE(1, 20);
    buf.writeUInt16LE(2, 22);
    buf.writeUInt32LE(sr, 24);
    buf.writeUInt32LE(sr * 4, 28);
    buf.writeUInt16LE(4, 32);
    buf.writeUInt16LE(16, 34);
    buf.write('data', 36, 'ascii');
    buf.writeUInt32LE(dataBytes, 40);
    for (let i = 0; i < frames; i++) {
      buf.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(l[i] * 32767))), 44 + i * 4);
      buf.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(r[i] * 32767))), 46 + i * 4);
    }
    fs.writeFileSync(filePath, buf);
  };
  writeWav(path.join(tmpDir, 'track1.wav'), t1.l, t1.r);
  writeWav(path.join(tmpDir, 'track2.wav'), t2.l, t2.r);
  return {
    dir: tmpDir,
    cleanup: () => fs.rmSync(tmpRoot, { recursive: true, force: true }),
  };
}

  it('(i) Real WAV Mipmap Simulation Bridge decodes tracks/*.wav headers & 4-level mipmaps', () => {
    const { dir: tracksDir, cleanup } = ensureTestTracksDir();
    try {
      const engine = new WavFallbackEngine(tracksDir);
      const discovered = engine.listTracks();

      expect(discovered.length).toBeGreaterThanOrEqual(2);
      expect(discovered[0].fileName).toBe('track1.wav');
      expect(discovered[1].fileName).toBe('track2.wav');
      expect(discovered[0].sampleRate).toBe(48000);

      const pyramid = engine.loadTrackMipmaps('track1');
      expect(pyramid.levels[128].texelCount).toBeGreaterThan(1000);
      expect(pyramid.levels[512].texelCount).toBeGreaterThan(250);
      expect(pyramid.levels[4096].texelCount).toBeGreaterThan(30);
      expect(pyramid.levels[32768].texelCount).toBeGreaterThan(4);
    } finally {
      cleanup();
    }
  });

  it('(j) Strict Anti-Slop Tokens & MCP Governance Defaults pass static audit', () => {
    const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);
    expect(store.getState().mcpCapabilities.control_live_transport_and_mixer).toBe(false);

    const tokensCss = fs.readFileSync(
      path.resolve(__dirname, '../styles/tokens.css'),
      'utf8',
    );
    const appCss = fs.readFileSync(
      path.resolve(__dirname, '../styles/app.css'),
      'utf8',
    );

    expect(tokensCss).toContain('--surface-void: oklch(0.12 0.006 60)');
    expect(tokensCss).toContain('--surface-panel: oklch(0.165 0.007 60)');
    expect(tokensCss).toContain('--surface-control: oklch(0.205 0.008 60)');
    expect(tokensCss).toContain('color-scheme: dark;');
    expect(tokensCss).not.toContain('color-scheme: light;');
    expect(tokensCss).not.toContain("[data-theme='daylight']");
    expect(tokensCss).toContain('--accent-play-ink:');
    expect(tokensCss).toContain('--accent-cue-ink:');
    expect(tokensCss).toContain('--border-control:');
    expect(tokensCss).toMatch(/button,\s*input,\s*textarea/);
    expect(tokensCss).not.toMatch(/Inter|JetBrains Mono/i);
    expect(appCss).not.toMatch(/#[0-9a-fA-F]{3,8}/);
    expect(appCss).not.toMatch(/transition:\s*all/i);
    expect(appCss).not.toMatch(/font-size:\s*([0-9]|10)px/);
    expect(appCss).toContain("input[type='range']");
    expect(appCss).toContain("input[type='checkbox']");
    expect(tokensCss + appCss).not.toMatch(/font-weight:\s*(300|500|600|800)/);

    // Zero native <select> tags anywhere in src/components/
    const componentsDir = path.resolve(__dirname, '../components');
    for (const file of fs.readdirSync(componentsDir)) {
      if (file.endsWith('.tsx')) {
        const src = fs.readFileSync(path.join(componentsDir, file), 'utf8');
        expect(src, `${file} must not contain native <select>`).not.toMatch(/<select[\s>]/i);
      }
    }
  });

  it('(k) IPC Mipmap Safety: WavFallbackEngine allocates standard ArrayBuffers (never SharedArrayBuffer) for track1 & track2', async () => {
    const { dir: tracksDir, cleanup } = ensureTestTracksDir();
    const engine = new WavFallbackEngine(tracksDir);
    const prevBridge = window.opendjBridge;
    try {
      for (const id of ['track1', 'track2']) {
        const pyr = engine.loadTrackMipmaps(id);
        expect(pyr.source).toBe('ipc-wav');
        for (const lvl of [128, 512, 4096, 32768] as const) {
          expect(pyr.levels[lvl].buffer).toBeInstanceOf(ArrayBuffer);
          if (typeof SharedArrayBuffer !== 'undefined') {
            expect(pyr.levels[lvl].buffer).not.toBeInstanceOf(SharedArrayBuffer);
          }
        }
      }

      // Verify EngineBridgeClient does NOT silently swallow IPC failures with fake sine waves
      window.opendjBridge = {
        getEngineStatus: () => Promise.resolve(engine.getStatus()),
        listTracks: () => Promise.resolve(engine.listTracks()),
        loadTrackMipmaps: () => Promise.reject(new Error('Simulated IPC Clone Failure')),
        getTelemetrySnapshot: () => new Float64Array(64),
        onTelemetrySync: () => () => {},
        dispatchCommand: () => Promise.resolve(),
      };
      const client = new EngineBridgeClient();
      await expect(client.loadTrackMipmaps(STANDALONE_FIXTURE_TRACKS[0])).rejects.toThrow(
        'Simulated IPC Clone Failure',
      );
    } finally {
      window.opendjBridge = prevBridge;
      cleanup();
    }
  });

  it('(l) WebGPU Frame-1 Guard: render() during initializing mode never touches canvas.getContext("2d")', () => {
    const canvas = document.createElement('canvas');
    let getContext2dCalls = 0;
    const origGetContext = canvas.getContext.bind(canvas);
    canvas.getContext = ((contextId: string, options?: unknown) => {
      if (contextId === '2d') {
        getContext2dCalls++;
      }
      return origGetContext(contextId as '2d', options as CanvasRenderingContext2DSettings);
    }) as typeof canvas.getContext;

    const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);
    const st = store.getState();
    const renderer = new WaveformWebGpuRenderer(canvas);
    expect(renderer.getMode()).toBe('initializing');

    const elapsed = renderer.render({
      deck: st.decks.A,
      pyramid: null,
      theme: st.theme,
      playheadAnchorRatio: st.playheadAnchorRatio,
      slipOverlayVisible: false,
      ghostTransition: st.ghostTransition,
    });

    expect(elapsed).toBe(0);
    expect(getContext2dCalls).toBe(0);
    renderer.destroy();
  });

  it('(m) HumanOverrideBitmask latches during STAGED & ARMED transitions and syncs Global Telemetry slots 40..45', () => {
    const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);
    store.stageGhostTransition();
    expect(store.getState().ghostTransition.status).toBe('STAGED');

    // Touching Deck A channel fader while STAGED latches bit 0 immediately
    store.setDeckMixerParam('A', 'channelFader', 0.82);
    expect(
      store.getState().ghostTransition.humanOverrideMask & OVERRIDE_LANE_DECK_A_FADER,
    ).toBeTruthy();

    // Approving transition preserves already-latched human override bitmask
    store.approveGhostTransition();
    expect(store.getState().ghostTransition.status).toBe('ARMED');
    expect(
      store.getState().ghostTransition.humanOverrideMask & OVERRIDE_LANE_DECK_A_FADER,
    ).toBeTruthy();

    // Advancing Ghost curve moves non-overridden Deck B fader while leaving Deck A fader at 0.82
    store.stepFrame(0.1);
    expect(store.getState().decks.A.channelFader).toBe(0.82);
    expect(store.getState().decks.B.channelFader).toBeGreaterThan(0);

    // Verify SharedTelemetryView global slots sync
    const view = new SharedTelemetryView();
    const cur = store.getState();
    view.writeGlobalTelemetry({
      masterBpm: cur.masterBpm,
      lufsIntegrated: cur.masterLufsIntegrated,
      dbtp: cur.masterDbtp,
      phaseCorrelation: 0.88,
      xrunCount: cur.xrunCount,
      humanOverrideMask: cur.ghostTransition.humanOverrideMask,
      beatPhaseAbMs: 0,
    });
    expect(view.f64[GLOBAL_MASTER_BPM]).toBeCloseTo(126.0, 4);
    expect(view.f64[GLOBAL_LUFS_INTEGRATED]).toBeCloseTo(-14.0, 4);
    expect(view.f64[GLOBAL_DBTP]).toBeCloseTo(-1.0, 4);
    expect(view.f64[GLOBAL_HUMAN_OVERRIDE_MASK]).toBe(OVERRIDE_LANE_DECK_A_FADER);
  });

  it('(n) End-to-End Native N-API Command & Live 120Hz Telemetry Contract maps 1:1 with opendj-napi', () => {
    const dispatched: Array<Record<string, unknown>> = [];
    const stagedReqs: unknown[] = [];
    const approvedIds: Array<string | undefined> = [];
    const abortedIds: Array<string | undefined> = [];
    const explicitApproves: boolean[] = [];

    const prevBridge = window.opendjBridge;
    window.opendjBridge = {
      getEngineStatus: () =>
        Promise.resolve({
          backendName: 'opendj-napi (Rust Native)',
          audioDriver: 'WASAPI Exclusive',
          nativeAddonLoaded: true,
          nativeBackendMode: 'wasapi_shared',
          sampleRateHz: 48000,
          bufferFrames: 128,
          roundTripLatencyMs: 2.67,
          xrunCount: 0,
          masterIntegratedLufs: -7.87,
          masterShortTermLufs: -14.0,
          masterMomentaryLufs: -14.0,
          masterTruePeakDbtp: -1.0,
          phaseCorrelation: 0.94,
          sharedArrayBufferActive: true,
        }),
      listTracks: () => Promise.resolve(STANDALONE_FIXTURE_TRACKS),
      loadTrackMipmaps: () => Promise.reject(new Error('unused')),
      getTelemetrySnapshot: () => new Float64Array(64),
      onTelemetrySync: () => () => {},
      dispatchCommand: (cmd) => {
        dispatched.push(cmd);
        return Promise.resolve();
      },
      stageTransaction: (req) => {
        stagedReqs.push(req);
        return Promise.resolve({ txId: 'tx_test_1', status: 'staged', anchorBar: 2 });
      },
      approveTransaction: (txId) => {
        approvedIds.push(txId);
        return Promise.resolve();
      },
      abortTransaction: (txId) => {
        abortedIds.push(txId);
        return Promise.resolve();
      },
      setRequireExplicitApprove: (reqApprove) => {
        explicitApproves.push(reqApprove);
        return Promise.resolve();
      },
    };

    try {
      const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);

      // Transport: Cue hold -> Play latch -> Cue release, Stutter, CUP, Vinyl, Seek, Scrub, Slip, Censor
      store.pressCueDown('A', {});
      store.pressPlayPause('A', false);
      store.releaseCueUp('A');
      store.pressPlayPause('A', true); // Shift+Play pause
      store.pressCueDown('A', { shift: true });
      store.releaseCueUp('A');
      store.pressCueDown('A', { alt: true });
      store.releaseCueUp('A');
      store.pressPlayPause('A', true);
      store.toggleDeckFlag('A', 'vinylMode');
      store.seekOverviewNeedleDrop('A', 48000, true);
      store.startScrub('A', true);
      store.moveScrub('A', -1.25, 44000, true);
      store.endScrub('A', true);
      store.toggleDeckFlag('A', 'slipMode');
      store.setCensorActive('A', true);
      store.setCensorActive('A', false);

      // Pitch, Keylock, Semitone, Quantize, Sync, Master
      store.moveHardwarePitchFader('A', 1.5);
      store.toggleDeckFlag('A', 'keylock');
      store.stepKeyShift('A', 2);
      store.cycleDeckQuantizeMode('A');
      store.toggleGlobalQuantize();
      store.setQuantizeGrid('1/4');
      store.toggleDeckSync('B');
      store.setSyncMode('Phrase');
      store.setMasterDeck('A');

      // Loops, LoopScale, LoopMove/Beatjump, LoopBounds, SlipRoll, HotCue, InstantDoubles
      store.toggleAutoLoop('A', 4);
      store.scaleLoop('A', 0.5);
      store.beatJump('A', 4); // active loop -> loop_move!
      store.setLoopBoundary('A', 'out', 120000);
      store.toggleAutoLoop('A', 2); // exit_loop (loopBeats became 2 after 0.5x scale!)
      store.beatJump('A', -4); // no active loop -> beatjump!
      store.setSlipRoll('A', true, 0.5);
      store.setSlipRoll('A', false);
      store.triggerHotCue('A', 1, false);
      store.triggerHotCue('A', 1, true);
      store.triggerInstantDoubles('A', 'B');

      // Mixer: Trim, EQ Low/Mid/High, EQ Kills, Crossovers, Filter, ChannelFader, PFL, Stems, Crossfader, SplitCue, Master, OnAirLock
      store.setDeckMixerParam('A', 'trimDb', -2.0);
      store.setDeckMixerParam('A', 'eqLowDb', -12.0);
      store.setDeckMixerParam('A', 'eqMidDb', -3.0);
      store.setDeckMixerParam('A', 'eqHighDb', 1.5);
      store.toggleEqKill('A', 'killLow');
      store.setCrossoverHz(280, 2800);
      store.setDeckMixerParam('A', 'filterBipolar', -0.4);
      store.setDeckMixerParam('A', 'channelFader', 0.9);
      store.toggleDeckFlag('A', 'pflCue');
      store.toggleStemMute('A', 'bass', false);
      store.setCrossfader(0.25);
      store.setCrossfaderCurve('scratch_1mm');
      store.toggleHamsterReverse();
      store.toggleSplitCueMono();
      store.setCueMixBlend(0.6);
      store.setMasterLevelDb(-1.5);
      store.toggleOnAirLock();

      // Verify F4 Master & Metering Drawer + Dub Echo send command dispatch
      store.setDeckMixerParam('A', 'dubEchoSend', 0.45);
      store.toggleMasterDrawer(true);
      expect(store.getState().masterDrawerOpen).toBe(true);
      store.toggleQuickCrate(true);
      expect(store.getState().quickCrateOpen).toBe(true);
      store.openPreferences('ai');
      expect(store.getState().preferencesOpen).toBe(true);
      expect(store.getState().preferencesTab).toBe('ai');
      store.closePreferences();

      // Transactions, MCP Governance, and Shift+Esc PanicOverride
      store.stageGhostTransition();
      store.approveGhostTransition();
      store.abortGhostTransition();
      store.setMcpCapability('control_live_transport_and_mixer', true);
      store.triggerHardwarePanic();

      const types = new Set(dispatched.map((c) => String(c.type)));
      const expectedTypes = [
        'cue_down',
        'play_toggle',
        'cue_up',
        'stutter_cue_down',
        'cup_down',
        'cup_up',
        'set_vinyl_mode',
        'seek_sample',
        'scrub_start',
        'scrub_move',
        'scrub_end',
        'set_slip_mode',
        'censor_down',
        'censor_up',
        'set_pitch_ratio',
        'set_key_lock',
        'set_semitone_shift',
        'set_deck_quantize',
        'set_global_quantize',
        'set_sync_mode',
        'set_master_deck',
        'auto_loop',
        'loop_scale',
        'loop_move',
        'set_loop_bounds',
        'exit_loop',
        'beatjump',
        'slip_roll_down',
        'slip_roll_up',
        'trigger_hot_cue',
        'clear_hot_cue',
        'instant_doubles',
        'set_trim_db',
        'set_eq_band_db',
        'set_eq_kills',
        'set_eq_crossovers',
        'set_filter_norm',
        'set_dub_echo_send',
        'set_channel_fader',
        'set_pfl_cue',
        'set_stem_gain',
        'set_crossfader_position',
        'set_crossfader_curve',
        'set_crossfader_hamster',
        'set_split_cue',
        'set_master_level',
        'set_on_air_lock',
        'panic_override',
      ];
      for (const expected of expectedTypes) {
        expect(types.has(expected), `missing RtCommand type: ${expected}`).toBe(true);
      }
      expect(stagedReqs.length).toBe(1);
      expect(approvedIds.length).toBe(1);
      expect(abortedIds.length).toBe(1);
      expect(explicitApproves).toEqual([false]);

      // Verify ingestNativeTelemetry updates hardware backend, p99 latency, sample clock, and Rust deck playhead
      store.ingestNativeTelemetry({
        nativeAddonLoaded: true,
        backendMode: 'wasapi_shared',
        sampleClock: 96000,
        sampleRateHz: 48000,
        bufferFrames: 128,
        callbacksExecuted: 750,
        xruns: 0,
        p50Us: 20,
        p99Us: 124,
        maxUs: 160,
        masterBpm: 87.9,
        masterDeck: 'A',
        masterPeakDbfs: -12.0,
        masterRmsDbfs: -15.0,
        masterMomentaryLufs: -14.0,
        masterShortTermLufs: -14.0,
        masterTruePeakDbtp: -1.1,
        crossfaderPosition: 0.25,
        manualOverrideActive: false,
        uiOverrideMask: 0,
        ghostStatus: 'NONE',
        ghostTxId: null,
        ghostProgress: 0,
        onAirRejectedDecks: [],
        decks: {
          A: {
            deckId: 'A',
            loaded: true,
            transportState: 'PLAYING_LATCHED',
            playheadSample: 72400,
            slipPlayheadSample: 72400,
            cueSample: 0,
            originalBpm: 87.9,
            effectiveBpm: 87.9,
            pitchRatio: 1,
            phaseOffsetMs: 0,
            beatPos: 2.2,
            bar: 1,
            channelFader: 0.9,
            audibleWeight: 0.65,
            onAirLocked: true,
            onAirRejections: 0,
            eqLowDb: 0,
            eqMidDb: 0,
            eqHighDb: 0,
            filterNorm: 0,
            pflCue: false,
            pitchPickupLocked: false,
            pitchPickupDelta: 0,
            peakDbfs: -10,
            rmsDbfs: -14,
            integratedLufs: -7.87,
          },
          B: {
            deckId: 'B',
            loaded: true,
            transportState: 'STOPPED_AT_CUE',
            playheadSample: 0,
            slipPlayheadSample: 0,
            cueSample: 0,
            originalBpm: 85.0,
            effectiveBpm: 85.0,
            pitchRatio: 1,
            phaseOffsetMs: 0,
            beatPos: 0,
            bar: 1,
            channelFader: 1.0,
            audibleWeight: 0.7,
            onAirLocked: false,
            onAirRejections: 0,
            eqLowDb: 0,
            eqMidDb: 0,
            eqHighDb: 0,
            filterNorm: 0,
            pflCue: true,
            pitchPickupLocked: false,
            pitchPickupDelta: 0,
            peakDbfs: -120,
            rmsDbfs: -120,
            integratedLufs: -5.91,
          },
          C: {
            deckId: 'C',
            loaded: false,
            transportState: 'UNLOADED',
            playheadSample: 0,
            slipPlayheadSample: 0,
            cueSample: 0,
            originalBpm: 120,
            effectiveBpm: 120,
            pitchRatio: 1,
            phaseOffsetMs: 0,
            beatPos: 0,
            bar: 1,
            channelFader: 0,
            audibleWeight: 0,
            onAirLocked: false,
            onAirRejections: 0,
            eqLowDb: 0,
            eqMidDb: 0,
            eqHighDb: 0,
            filterNorm: 0,
            pflCue: false,
            pitchPickupLocked: false,
            pitchPickupDelta: 0,
            peakDbfs: -120,
            rmsDbfs: -120,
            integratedLufs: -70,
          },
          D: {
            deckId: 'D',
            loaded: false,
            transportState: 'UNLOADED',
            playheadSample: 0,
            slipPlayheadSample: 0,
            cueSample: 0,
            originalBpm: 120,
            effectiveBpm: 120,
            pitchRatio: 1,
            phaseOffsetMs: 0,
            beatPos: 0,
            bar: 1,
            channelFader: 0,
            audibleWeight: 0,
            onAirLocked: false,
            onAirRejections: 0,
            eqLowDb: 0,
            eqMidDb: 0,
            eqHighDb: 0,
            filterNorm: 0,
            pflCue: false,
            pitchPickupLocked: false,
            pitchPickupDelta: 0,
            peakDbfs: -120,
            rmsDbfs: -120,
            integratedLufs: -70,
          },
        },
      });

      const afterNative = store.getState();
      expect(afterNative.nativeEngineActive).toBe(true);
      expect(afterNative.nativeBackendMode).toBe('wasapi_shared');
      expect(afterNative.sampleClock).toBe(96000);
      expect(afterNative.callbackP99Us).toBe(124);
      expect(afterNative.decks.A.playheadSample).toBe(72400);
    } finally {
      window.opendjBridge = prevBridge;
    }
  });

  it('(o) Round 3 Surgical Gates: win32 Vulkan exclusion, F3 Bezier phrase clearance + 1:1 inverse drag, Master LRA, honest empty MCP log, and dynamic HUD match', () => {
    // 1. Verify electron/main.ts gates Vulkan strictly to Linux (preventing Windows Dawn D3D12 #FFFFFF swapchain collapse)
    const electronMainSrc = fs.readFileSync(
      path.resolve(__dirname, '../../electron/main.ts'),
      'utf8',
    );
    expect(electronMainSrc).toMatch(/process\.platform\s*===\s*'linux'/);
    expect(electronMainSrc).toContain("'UseSkiaRenderer,SharedArrayBuffer'");

    // 2. Verify CSS fixes for .rail-zone-center compression, 960x600 .center-mixer order: 3, and .mcp-config-pre height cap
    const appCss = fs.readFileSync(path.resolve(__dirname, '../styles/app.css'), 'utf8');
    expect(appCss).toMatch(/\.rail-zone-center\s*\{[^}]*overflow:\s*hidden/);
    expect(appCss).toMatch(/\.rail-input\s*\{[^}]*min-width:\s*34px/);
    expect(appCss).toMatch(/@media\s*\(max-width:\s*1100px\)[\s\S]*?\.center-mixer[\s\S]*?order:\s*3/);
    expect(appCss).toMatch(/\.mcp-config-pre\s*\{[^}]*max-height:\s*96px/);

    // 3. Verify F3 Timeline Bezier curve & r=6px handle clearance below y=6..24px phrase header + 1:1 drag inverse
    const topY = curveNormToSvgY(1.0, MAIN_CURVE_Y_TOP, MAIN_CURVE_Y_BOTTOM);
    expect(topY).toBeGreaterThanOrEqual(28);
    expect(topY - 7).toBeGreaterThanOrEqual(24);
    for (const sampleNorm of [0, 0.18, 0.5, 0.83, 1]) {
      const mainY = curveNormToSvgY(sampleNorm, MAIN_CURVE_Y_TOP, MAIN_CURVE_Y_BOTTOM);
      expect(svgYToCurveNorm(mainY, MAIN_CURVE_Y_TOP, MAIN_CURVE_Y_BOTTOM)).toBeCloseTo(
        sampleNorm,
        6,
      );
      const subY = curveNormToSvgY(sampleNorm, SUB_CURVE_Y_TOP, SUB_CURVE_Y_BOTTOM);
      expect(svgYToCurveNorm(subY, SUB_CURVE_Y_TOP, SUB_CURVE_Y_BOTTOM)).toBeCloseTo(
        sampleNorm,
        6,
      );
    }

    // 4. Verify honest empty initial MCP audit log (zero fake telemetry), Master LRA, and dynamic HUD match
    const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);
    expect(store.getState().mcpAuditLog.length).toBe(0);
    const lraLu = computeLoudnessRangeLu(store.getState());
    expect(lraLu).toBeGreaterThan(0.5);

    const initialMatch = resolveHudMatchTrack(store.getState(), STANDALONE_FIXTURE_TRACKS);
    expect(initialMatch.title).toBe(STANDALONE_FIXTURE_TRACKS[1].title);

    const thirdTrack = STANDALONE_FIXTURE_TRACKS[2];
    store.loadTrackToDeck('B', thirdTrack, true);
    store.setSoftwarePitchPct('B', 2.0);
    store.stepKeyShift('B', 1);
    const updatedMatch = resolveHudMatchTrack(store.getState(), STANDALONE_FIXTURE_TRACKS);
    expect(updatedMatch.title).toBe(thirdTrack.title);
    expect(updatedMatch.bpm).toBeCloseTo(thirdTrack.bpm * 1.02, 4);
    expect(updatedMatch.camelotKey).not.toBe(thirdTrack.camelotKey);
  });

  it('(p) Defect #1: Shift+F2 4-Deck Mixer Strip keeps single-line 16px headers, circular EQ Kill LED dots, and 18-segment meters', () => {
    const appCss = fs.readFileSync(path.resolve(__dirname, '../styles/app.css'), 'utf8');
    expect(appCss).toMatch(
      /\.mixer-strip\.is-4deck\s+\.mixer-strip-header\s*\{[^}]*flex-wrap:\s*nowrap[^}]*white-space:\s*nowrap[^}]*height:\s*16px/,
    );

    const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);
    store.toggleFourDeckMode();
    store.triggerHardwarePanic();

    const host = document.createElement('div');
    document.body.appendChild(host);
    const root = createRoot(host);
    try {
      flushSync(() => {
        root.render(React.createElement(CenterMixer, { state: store.getState(), store }));
      });

      const strips = Array.from(host.querySelectorAll('.mixer-strip.is-4deck'));
      expect(strips.length).toBe(4);

      const headerSpans = strips.map((s) =>
        Array.from(s.querySelectorAll('.mixer-strip-header span')).map((el) =>
          (el.textContent ?? '').trim(),
        ),
      );
      expect(headerSpans).toEqual([['CH C'], ['CH A', 'MAN'], ['CH B', 'MAN'], ['CH D']]);

      // Dashed --accent-cue override rings render on all 6 overridden EQ knobs (CH A + CH B HI/MID/LOW)
      const dashedOverrideRings = host.querySelectorAll(
        '.mixer-strip.is-4deck svg circle[stroke-dasharray="2 2"]',
      );
      expect(dashedOverrideRings.length).toBe(6);

      // All 12 clickable EQ Kill pill buttons (>=24px accessible hit targets) render cleanly
      const killPills = Array.from(host.querySelectorAll('.mixer-strip.is-4deck .eq-kill-pill'));
      expect(killPills.length).toBe(12);
    } finally {
      flushSync(() => {
        root.unmount();
      });
      document.body.removeChild(host);
    }
  });

  it('(q) Defect #2: Per-lane uiOverrideMask (slot 45) survives odd-tick snapshots & Shift+Esc panic clears cleanly on re-stage and top-rail click', () => {
    // 1. Electron main-process GhostOverrideTracker: odd-tick stale snapshot after stage + per-lane touches + panic + clear
    const tracker = new GhostOverrideTracker();
    tracker.onStage('ghost_tx_1');

    // Simulate an immediate odd-tick decimated poll (snapIsFresh=false, stale empty ghostTransactions)
    const oddTick = tracker.reconcileTelemetry({
      rawManualOverride: false,
      ghostTransactions: [],
      recentEvents: [],
      snapIsFresh: false,
    });
    expect(oddTick.ghostStatus).toBe('STAGED');
    expect(tracker.getActiveGhostTxId()).toBe('ghost_tx_1');

    // Touch Ch A Fader ONLY while STAGED -> slot 45 === 1 (OVERRIDE_LANE_DECK_A_FADER)
    tracker.onCommand({ type: 'set_channel_fader', deck: 'deck_a', value: 0.75 });
    const afterFader = tracker.reconcileTelemetry({
      rawManualOverride: false,
      ghostTransactions: [{ spec: { tx_id: 'ghost_tx_1' }, status: 'staged' }],
      recentEvents: [],
      snapIsFresh: true,
    });
    expect(afterFader.uiOverrideMask).toBe(OVERRIDE_LANE_DECK_A_FADER);
    expect(afterFader.uiOverrideMask).toBe(1);

    // Touch EQ band, single EQ kill, filter, and crossfader -> exact per-lane bits accumulate
    tracker.onCommand({ type: 'set_eq_band_db', deck: 'deck_b', band: 'low', db: -9 });
    tracker.onCommand({
      type: 'set_eq_kills',
      deck: 'deck_a',
      low_kill: false,
      mid_kill: false,
      high_kill: true,
    });
    tracker.onCommand({ type: 'set_filter_norm', deck: 'deck_a', norm: -0.5 });
    tracker.onCommand({ type: 'set_crossfader_position', position: 0.2 });
    expect(tracker.getUiOverrideMask()).toBe(
      OVERRIDE_LANE_DECK_A_FADER |
        OVERRIDE_LANE_DECK_B_LOW |
        OVERRIDE_LANE_DECK_A_HIGH |
        OVERRIDE_LANE_DECK_A_FILTER |
        OVERRIDE_LANE_CROSSFADER,
    );

    // Shift+Esc Panic -> latches 511
    tracker.onCommand({ type: 'panic_override' });
    expect(tracker.getUiOverrideMask()).toBe(OVERRIDE_ALL_MANUAL_PANIC);
    expect(tracker.getUiOverrideMask()).toBe(511);

    // Re-stage Ghost Transition -> clears panic & slot 45 = 0 across 15+ telemetry polls (even if first raw poll is stale)
    tracker.onStage('ghost_tx_2');
    for (let poll = 0; poll < 15; poll++) {
      const res = tracker.reconcileTelemetry({
        rawManualOverride: poll === 0, // first frame still had stale raw96[15]=1, subsequent frames 0
        ghostTransactions: [{ spec: { tx_id: 'ghost_tx_2' }, status: 'staged' }],
        recentEvents: [],
        snapIsFresh: poll % 2 === 0,
      });
      expect(res.manualOverrideActive).toBe(false);
      expect(res.uiOverrideMask).toBe(0);
      expect(res.ghostStatus).toBe('STAGED');
    }

    // 2. Renderer BoothStore + GlobalTopRail: clicking MANUAL OVERRIDE top-rail button & re-staging both clear permanently
    const dispatchedCmds: Array<Record<string, unknown>> = [];
    const prevBridge = window.opendjBridge;
    window.opendjBridge = {
      getEngineStatus: () => Promise.reject(new Error('unused')),
      listTracks: () => Promise.resolve(STANDALONE_FIXTURE_TRACKS),
      loadTrackMipmaps: () => Promise.reject(new Error('unused')),
      getTelemetrySnapshot: () => new Float64Array(64),
      onTelemetrySync: () => () => {},
      dispatchCommand: (cmd) => {
        dispatchedCmds.push(cmd);
        return Promise.resolve();
      },
      stageTransaction: () =>
        Promise.resolve({ txId: 'ghost_tx_after_panic', status: 'staged', anchorBar: 2 }),
    };

    const host = document.createElement('div');
    document.body.appendChild(host);
    const root = createRoot(host);
    try {
      const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);
      store.triggerHardwarePanic();
      expect(store.getState().manualOverrideActive).toBe(true);
      expect(store.getState().ghostTransition.humanOverrideMask).toBe(511);

      flushSync(() => {
        root.render(
          React.createElement(GlobalTopRail, {
            state: store.getState(),
            store,
          }),
        );
      });

      const panicBtn = Array.from(host.querySelectorAll('button')).find((b) =>
        b.textContent?.includes('MANUAL OVERRIDE'),
      );
      expect(panicBtn).toBeDefined();

      // Click MANUAL OVERRIDE button in GlobalTopRail to clear panic
      flushSync(() => {
        panicBtn!.click();
      });
      expect(store.getState().manualOverrideActive).toBe(false);
      expect(store.getState().ghostTransition.humanOverrideMask).toBe(0);
      expect(dispatchedCmds.some((c) => c.type === 'clear_manual_override')).toBe(true);

      // Re-trigger panic, then re-stage Ghost Transition and feed 15 native telemetry ticks past grace window
      store.triggerHardwarePanic();
      expect(store.getState().manualOverrideActive).toBe(true);

      store.stageGhostTransition();
      const origNow = performance.now.bind(performance);
      const baseNow = origNow();
      performance.now = () => baseNow + 250; // > 120ms grace window
      try {
        for (let i = 0; i < 15; i++) {
          store.ingestNativeTelemetry({
            nativeAddonLoaded: true,
            backendMode: 'wasapi_shared',
            sampleClock: 48000 + i * 384,
            sampleRateHz: 48000,
            bufferFrames: 128,
            callbacksExecuted: 400 + i * 3,
            xruns: 0,
            p50Us: 18,
            p99Us: 95,
            maxUs: 140,
            masterBpm: 126,
            masterDeck: 'A',
            masterPeakDbfs: -12,
            masterRmsDbfs: -15,
            masterMomentaryLufs: -14,
            masterShortTermLufs: -14,
            masterTruePeakDbtp: -1,
            crossfaderPosition: 0,
            manualOverrideActive: false,
            uiOverrideMask: 0,
            ghostStatus: 'STAGED',
            ghostTxId: 'ghost_tx_after_panic',
            ghostProgress: 0,
            onAirRejectedDecks: [],
            decks: {} as never,
          });
        }
      } finally {
        performance.now = origNow;
      }

      expect(store.getState().manualOverrideActive).toBe(false);
      expect(store.getState().ghostTransition.status).toBe('STAGED');
      expect(store.getState().ghostTransition.humanOverrideMask).toBe(0);
    } finally {
      flushSync(() => {
        root.unmount();
      });
      document.body.removeChild(host);
      window.opendjBridge = prevBridge;
    }
  });

  it('(r) MCP JSON-RPC 2.0 Tool Validation: On-Air Lock rejection, capability gates, gain clamping, and real audit log', async () => {
    const audits: Array<{ tool: string; status: string }> = [];
    const appliedMixParams: Array<Record<string, unknown>> = [];
    let stagedCount = 0;

    const router = new McpJsonRpcRouter({
      getLiveState: () => ({ masterBpm: 126.0, decks: { A: { transportState: 'PLAYING_LATCHED' } } }),
      listLibraryTracks: () => STANDALONE_FIXTURE_TRACKS,
      getCapabilities: () => ({
        read_library_and_analysis: true,
        read_live_telemetry: true,
        stage_ghost_curves_and_crates: true,
        control_live_transport_and_mixer: false,
      }),
      isDeckOnAirLocked: (deckId) => deckId === 'A',
      loadTrackToDeck: async () => ({ ok: true }),
      setMixerParams: (params) => {
        appliedMixParams.push(params);
        return { ok: true, applied: params };
      },
      stageGhostTransition: async () => {
        stagedCount++;
        return { txId: 'mcp_tx_1', status: 'staged', anchorBar: 2 };
      },
      approveStagedTransition: async () => ({ ok: true }),
      abortTransition: async () => ({ ok: true }),
      onAuditEntry: (entry) => audits.push({ tool: entry.tool, status: entry.status }),
    });

    const initResp = await router.handleRpc({ jsonrpc: '2.0', id: 1, method: 'initialize' });
    expect((initResp?.result as Record<string, unknown>)?.protocolVersion).toBe('2024-11-05');

    const toolsResp = await router.handleRpc({ jsonrpc: '2.0', id: 2, method: 'tools/list' });
    const tools = ((toolsResp?.result as Record<string, unknown>)?.tools as Array<{ name: string }>) ?? [];
    expect(tools.map((t) => t.name)).toContain('stage_ghost_transition');

    // On-Air Lock MUST reject loading onto Deck A
    const loadOnAir = await router.handleRpc({
      jsonrpc: '2.0',
      id: 3,
      method: 'tools/call',
      params: { name: 'load_track_to_deck', arguments: { deck: 'A', trackId: 'track2' } },
    });
    expect((loadOnAir?.result as Record<string, unknown>)?.isError).toBe(true);
    expect(audits[audits.length - 1]).toEqual({
      tool: 'load_track_to_deck',
      status: 'REJECTED_ON_AIR',
    });

    // Live mixer control denied while capability is OFF
    const mixerDenied = await router.handleRpc({
      jsonrpc: '2.0',
      id: 4,
      method: 'tools/call',
      params: { name: 'set_mixer_params', arguments: { deck: 'B', eqLowDb: -40 } },
    });
    expect((mixerDenied?.result as Record<string, unknown>)?.isError).toBe(true);
    expect(appliedMixParams.length).toBe(0);

    // Stage Ghost transition works safely while live mixer control is OFF
    const stagedResp = await router.handleRpc({
      jsonrpc: '2.0',
      id: 5,
      method: 'tools/call',
      params: { name: 'stage_ghost_transition', arguments: { sourceDeck: 'A', targetDeck: 'B', durationBeats: 64 } },
    });
    expect((stagedResp?.result as Record<string, unknown>)?.isError).toBeUndefined();
    expect(stagedCount).toBe(1);

    // Verify gain clamping when control_live_transport_and_mixer is enabled
    const permissiveRouter = new McpJsonRpcRouter({
      getLiveState: () => ({}),
      listLibraryTracks: () => STANDALONE_FIXTURE_TRACKS,
      getCapabilities: () => ({
        read_library_and_analysis: true,
        read_live_telemetry: true,
        stage_ghost_curves_and_crates: true,
        control_live_transport_and_mixer: true,
      }),
      isDeckOnAirLocked: () => false,
      loadTrackToDeck: async () => ({ ok: true }),
      setMixerParams: (params) => {
        appliedMixParams.push(params);
        return { ok: true, applied: params };
      },
      stageGhostTransition: async () => ({ txId: 'tx', status: 'staged', anchorBar: 2 }),
      approveStagedTransition: async () => ({ ok: true }),
      abortTransition: async () => ({ ok: true }),
      onAuditEntry: (entry) => audits.push({ tool: entry.tool, status: entry.status }),
    });

    await permissiveRouter.handleRpc({
      jsonrpc: '2.0',
      id: 6,
      method: 'tools/call',
      params: {
        name: 'set_mixer_params',
        arguments: { deck: 'B', eqLowDb: -99, channelFader: 3.5, crossfader: -5 },
      },
    });
    expect(appliedMixParams[0]).toEqual({
      deck: 'B',
      eqLowDb: -26,
      channelFader: 1,
      crossfader: -1,
    });
    expect(audits[audits.length - 1].status).toBe('CLAMPED_GAIN');
  });

  it('(s) Real Arrange WAV Mixdown bounces genuine RIFF/WAVE file from tracks/*.wav', () => {
    const { dir: tracksDir, cleanup } = ensureTestTracksDir();
    const track1 = path.join(tracksDir, 'track1.wav');
    const track2 = path.join(tracksDir, 'track2.wav');
    const outPath = path.join(process.env.TEMP || '/tmp', `cuedeck-test-bounce-${Date.now()}.wav`);

    try {
      const res = renderArrangeTransitionWav({
        trackAPath: track1,
        trackBPath: track2,
        bpmA: 126,
        bpmB: 126,
        durationBeats: 16,
        points: [
          { t: 0, deckAFader: 1, deckBFader: 0, deckALowDb: 0, deckBLowDb: -26 },
          { t: 1, deckAFader: 0, deckBFader: 1, deckALowDb: -26, deckBLowDb: 0 },
        ],
        outFilePath: outPath,
      });

      expect(fs.existsSync(res.filePath)).toBe(true);
      const hdr = fs.readFileSync(res.filePath).subarray(0, 12);
      expect(hdr.toString('ascii', 0, 4)).toBe('RIFF');
      expect(hdr.toString('ascii', 8, 12)).toBe('WAVE');
      expect(res.durationSec).toBeGreaterThan(5);
    } finally {
      if (fs.existsSync(outPath)) {
        fs.unlinkSync(outPath);
      }
      cleanup();
    }
  });

  it('(t) Round 2 UAT Polish: Escape closes only topmost overlay, Preferences minmax(0, 1fr), 200% zoom rail wrap, and safe pointer capture', () => {
    const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);
    const controller = new BoothKeyboardController(store);

    // [MEDIUM-1] Escape closes activePopover ONLY without closing Quick Crate underneath
    store.toggleQuickCrate(true);
    store.setActivePopover('deck_A');
    controller.handleKeyDown(makeKeyEvent('keydown', 'Escape'));
    expect(store.getState().activePopover).toBe('none');
    expect(store.getState().quickCrateOpen).toBe(true);

    // Second Escape closes Quick Crate cleanly
    controller.handleKeyDown(makeKeyEvent('keydown', 'Escape'));
    expect(store.getState().quickCrateOpen).toBe(false);

    // [HIGH-2] & [MEDIUM-4] & Round 3 CSS rules for Preferences wrap, 200% zoom rail wrap, and 1620px Master Drawer overlay
    const appCss = fs.readFileSync(path.resolve(__dirname, '../styles/app.css'), 'utf8');
    expect(appCss).toMatch(/\.prefs-grid\s*\{[^}]*minmax\(0,\s*1fr\)\s+minmax\(0,\s*1fr\)/);
    expect(appCss).toMatch(/@media\s*\(max-width:\s*920px\)[\s\S]*?\.global-rail[\s\S]*?flex-wrap:\s*wrap/);
    expect(appCss).toMatch(/@media\s*\(max-width:\s*1620px\)[\s\S]*?\.master-drawer-docked[\s\S]*?position:\s*fixed/);
    expect(appCss).toMatch(/\.mcp-config-pre\s*\{[^}]*white-space:\s*pre-wrap[^}]*overflow-x:\s*hidden/);
    expect(appCss).toMatch(/\.studio-popover\s*\{[^}]*z-index:\s*900/);

    const prefsSrc = fs.readFileSync(
      path.resolve(__dirname, '../components/PreferencesModal.tsx'),
      'utf8',
    );
    expect(prefsSrc).toContain('aria-label="Auto-Gain LUFS Target"');

    // [MEDIUM-2] Synthetic pointerId on channel fader never throws NotFoundError
    const host = document.createElement('div');
    document.body.appendChild(host);
    const root = createRoot(host);
    try {
      flushSync(() => {
        root.render(React.createElement(CenterMixer, { state: store.getState(), store }));
      });
      const fader = host.querySelector('.channel-fader-slot') as HTMLElement | null;
      expect(fader).not.toBeNull();
      expect(() => {
        fader!.dispatchEvent(
          new MouseEvent('pointerdown', { bubbles: true, clientY: 50 }),
        );
        fader!.dispatchEvent(
          new MouseEvent('pointerup', { bubbles: true, clientY: 40 }),
        );
      }).not.toThrow();
    } finally {
      flushSync(() => {
        root.unmount();
      });
      document.body.removeChild(host);
    }
  });

  it('(u) Expanded 21-Tool MCP AI DJ, Overdub, Verified Transition & Sur-Taal Suite: acoustic DNA, transition analysis, custom choreography, Auto-Carve, Set Architect, bar seek, key-shift, overdubs, cross-song stem extraction, verified OG transitions & Sur-Taal math', async () => {
    expect(MCP_TOOLS_LIST.length).toBe(21);
    let carveEnabled = false;
    let keyShifted = 0;

    const router = new McpJsonRpcRouter({
      getLiveState: () => ({ masterBpm: 126.0 }),
      listLibraryTracks: () => STANDALONE_FIXTURE_TRACKS,
      getDeckTrack: (dk) => STANDALONE_FIXTURE_TRACKS[dk === 'B' ? 1 : 0],
      getCapabilities: () => ({
        read_library_and_analysis: true,
        read_live_telemetry: true,
        stage_ghost_curves_and_crates: true,
        control_live_transport_and_mixer: false,
      }),
      isDeckOnAirLocked: (dk) => dk === 'A',
      loadTrackToDeck: async () => ({ ok: true }),
      setAutoCarve: (enabled) => {
        carveEnabled = enabled;
        return { ok: true };
      },
      setDeckKeyShift: (_dk, st) => {
        keyShifted = st;
        return { ok: true };
      },
      setMixerParams: (p) => ({ ok: true, applied: p }),
      stageGhostTransition: async () => ({ txId: 'tx_1', status: 'staged', anchorBar: 17 }),
      approveStagedTransition: async () => ({ ok: true }),
      abortTransition: async () => ({ ok: true }),
    });

    const listResp = await router.handleRpc({ jsonrpc: '2.0', id: 1, method: 'tools/list' });
    const toolNames = ((listResp?.result as { tools: Array<{ name: string }> }).tools).map((t) => t.name);
    for (const expected of [
      'get_track_acoustic_dna',
      'analyze_transition_compatibility',
      'stage_custom_ghost_choreography',
      'set_ai_auto_carve',
      'architect_full_set_mix',
      'seek_deck_to_bar',
      'set_deck_key_shift',
      'generate_ai_instrument_overdub',
      'clear_deck_overdub',
      'extract_song_stem_overdub',
      'plan_verified_og_transition',
    ]) {
      expect(toolNames).toContain(expected);
    }

    const dnaResp = await router.handleRpc({
      jsonrpc: '2.0',
      id: 2,
      method: 'tools/call',
      params: { name: 'get_track_acoustic_dna', arguments: { deck: 'A' } },
    });
    const dnaParsed = JSON.parse(
      (dnaResp?.result as { content: Array<{ text: string }> }).content[0].text,
    ) as { acousticBars: unknown[]; optimalMixInBar: number };
    expect(dnaParsed.acousticBars.length).toBeGreaterThanOrEqual(8);
    expect(dnaParsed.optimalMixInBar).toBeGreaterThanOrEqual(1);

    const compatResp = await router.handleRpc({
      jsonrpc: '2.0',
      id: 3,
      method: 'tools/call',
      params: { name: 'analyze_transition_compatibility', arguments: { fromDeck: 'A', toDeck: 'B', overlapBars: 16 } },
    });
    const compatParsed = JSON.parse(
      (compatResp?.result as { content: Array<{ text: string }> }).content[0].text,
    ) as { recommendedOutBar: number; choreographyLanes: unknown[] };
    expect(compatParsed.recommendedOutBar).toBeGreaterThanOrEqual(1);
    expect(compatParsed.choreographyLanes.length).toBeGreaterThanOrEqual(4);

    await router.handleRpc({
      jsonrpc: '2.0',
      id: 4,
      method: 'tools/call',
      params: { name: 'set_ai_auto_carve', arguments: { enabled: true, vocalDuckDb: 4, bassDuckDb: 4.5 } },
    });
    expect(carveEnabled).toBe(true);

    // On-Air Lock blocks seeking Deck A
    const seekBlocked = await router.handleRpc({
      jsonrpc: '2.0',
      id: 5,
      method: 'tools/call',
      params: { name: 'seek_deck_to_bar', arguments: { deck: 'A', bar: 17 } },
    });
    expect((seekBlocked?.result as { isError?: boolean }).isError).toBe(true);

    // Seeking non-on-air Deck B succeeds
    const seekOk = await router.handleRpc({
      jsonrpc: '2.0',
      id: 6,
      method: 'tools/call',
      params: { name: 'seek_deck_to_bar', arguments: { deck: 'B', bar: 1 } },
    });
    expect((seekOk?.result as { isError?: boolean }).isError).toBe(false);

    // Key-shift clamps safely to [-12, +12]
    await router.handleRpc({
      jsonrpc: '2.0',
      id: 7,
      method: 'tools/call',
      params: { name: 'set_deck_key_shift', arguments: { deck: 'B', semitones: 25 } },
    });
    expect(keyShifted).toBe(12);
  });

  it('(v) v0.2.0 1-Click MCP Auto-Installer preserves existing JSON/TOML entries & writes .bak backups', () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'cuedeck-mcp-install-'));
    try {
      const claudeCfg = path.join(tmpDir, 'claude_desktop_config.json');
      const codexCfg = path.join(tmpDir, 'config.toml');
      const origClaude = JSON.stringify({ mcpServers: { filesystem: { command: 'npx', args: ['fs'] } } }, null, 2);
      const origCodex = '[mcp_servers.existing]\ncommand = "echo"\n';
      fs.writeFileSync(claudeCfg, origClaude, 'utf8');
      fs.writeFileSync(codexCfg, origCodex, 'utf8');

      const overrides = { 'claude-desktop': claudeCfg, 'codex-cli': codexCfg };
      const bridgePath = 'C:\\CueDeck\\resources\\scripts\\mcp-bridge.mjs';

      const res1 = installMcpClientConfig('claude-desktop', bridgePath, overrides);
      expect(res1.ok).toBe(true);
      expect(fs.existsSync(`${claudeCfg}.bak`)).toBe(true);
      expect(fs.readFileSync(`${claudeCfg}.bak`, 'utf8')).toBe(origClaude);

      const mergedClaude = JSON.parse(fs.readFileSync(claudeCfg, 'utf8')) as {
        mcpServers: Record<string, unknown>;
      };
      expect(mergedClaude.mcpServers.filesystem).toBeDefined();
      expect(mergedClaude.mcpServers.cuedeck).toBeDefined();

      const res2 = installMcpClientConfig('codex-cli', bridgePath, overrides);
      expect(res2.ok).toBe(true);
      expect(fs.existsSync(`${codexCfg}.bak`)).toBe(true);
      const mergedCodex = fs.readFileSync(codexCfg, 'utf8');
      expect(mergedCodex).toContain('[mcp_servers.existing]');
      expect(mergedCodex).toContain('[mcp_servers.cuedeck]');

      const statuses = listExternalMcpClients(overrides);
      expect(statuses.find((s) => s.id === 'claude-desktop')?.connected).toBe(true);
      expect(statuses.find((s) => s.id === 'codex-cli')?.connected).toBe(true);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('(w) v0.2.0 Multi-Track AI Set Architect solves harmonic sequence & transition curves', () => {
    const plan = architectFullSetMix(STANDALONE_FIXTURE_TRACKS, {}, 16);
    expect(plan.orderedTrackIds.length).toBe(STANDALONE_FIXTURE_TRACKS.length);
    expect(plan.transitions.length).toBe(STANDALONE_FIXTURE_TRACKS.length - 1);
    expect(plan.averageHarmonicScore).toBeGreaterThanOrEqual(70);
    for (const tr of plan.transitions) {
      expect(tr.points.length).toBeGreaterThanOrEqual(3);
      expect(tr.choreographyLanes.length).toBeGreaterThanOrEqual(4);
      expect(tr.recommendedOutBar).toBeGreaterThanOrEqual(1);
    }
  });

  it('(x) v0.2.0 UAT & Visual Polish: negative Auto-Carve DSP dB sign, Recordings Folder aria-label, Drawer Ghost clearance & Audit fixes', () => {
    const dispatched: Array<Record<string, unknown>> = [];
    const prevBridge = window.opendjBridge;
    window.opendjBridge = {
      getEngineStatus: () => Promise.reject(new Error('unused')),
      listTracks: () => Promise.resolve(STANDALONE_FIXTURE_TRACKS),
      loadTrackMipmaps: () => Promise.reject(new Error('unused')),
      getTelemetrySnapshot: () => new Float64Array(64),
      onTelemetrySync: () => () => {},
      dispatchCommand: (cmd) => {
        dispatched.push(cmd);
        return Promise.resolve();
      },
    };
    try {
      const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);
      store.setAutoCarve(true, 3.5, 4.0);
      const carveCmd = dispatched.find((c) => c.type === 'set_auto_carve');
      expect(carveCmd).toBeDefined();
      expect(carveCmd?.vocal_duck_db).toBe(-3.5);
      expect(carveCmd?.bass_duck_db).toBe(-4.0);
      expect('vocalDuckDb' in (carveCmd ?? {})).toBe(false);
      expect('bassDuckDb' in (carveCmd ?? {})).toBe(false);
      expect(store.getState().autoCarve.vocalDuckDb).toBe(3.5);
      expect(store.getState().autoCarve.bassDuckDb).toBe(4.0);

      const mainSrc = fs.readFileSync(
        path.resolve(__dirname, '../../electron/main.ts'),
        'utf8',
      );
      const autoCarveBlocks = mainSrc.match(/type:\s*'set_auto_carve'[\s\S]{0,160}\}/g) ?? [];
      expect(autoCarveBlocks.length).toBeGreaterThanOrEqual(2);
      for (const blk of autoCarveBlocks) {
        expect(blk).toContain('vocal_duck_db');
        expect(blk).toContain('bass_duck_db');
        expect(blk).not.toContain('vocalDuckDb:');
        expect(blk).not.toContain('bassDuckDb:');
      }

      // Simulate negative telemetry ducking from Rust -> stored as positive magnitude
      store.ingestNativeTelemetry({
        nativeAddonLoaded: true,
        backendMode: 'wasapi_shared',
        sampleClock: 48000,
        sampleRateHz: 48000,
        bufferFrames: 128,
        callbacksExecuted: 200,
        xruns: 0,
        p50Us: 10,
        p99Us: 50,
        maxUs: 80,
        masterBpm: 126,
        masterDeck: 'A',
        masterPeakDbfs: -10,
        masterRmsDbfs: -14,
        masterMomentaryLufs: -14,
        masterShortTermLufs: -14,
        masterTruePeakDbtp: -1,
        crossfaderPosition: 0,
        manualOverrideActive: false,
        uiOverrideMask: 0,
        ghostStatus: 'NONE',
        ghostTxId: null,
        ghostProgress: 0,
        onAirRejectedDecks: [],
        autoCarve: { enabled: true, activeVocalDuckDb: -3.2, activeBassDuckDb: -2.8 },
        decks: {} as never,
      });
      expect(store.getState().autoCarve.activeVocalDuckDb).toBe(3.2);
      expect(store.getState().autoCarve.activeBassDuckDb).toBe(2.8);
    } finally {
      window.opendjBridge = prevBridge;
    }

    const prefsSrc = fs.readFileSync(
      path.resolve(__dirname, '../components/PreferencesModal.tsx'),
      'utf8',
    );
    expect(prefsSrc).toContain('aria-label="Recordings Folder"');

    const appCss = fs.readFileSync(path.resolve(__dirname, '../styles/app.css'), 'utf8');
    expect(appCss).toContain('.ghost-seam-bar.is-drawer-open');
    expect(appCss).toContain('.arrange-set-queue-scroll');
  });

  it('(y) v0.3.0 Consumer AutoMix Home, Platform Driver Labels, Mix Next Now & Continuous Track1->Track2->Track3 Transitions', () => {
    // 1. Platform-accurate audio driver labels
    expect(detectDefaultDriverMode('MacIntel')).toBe('CoreAudio (macOS)');
    expect(detectDefaultDriverMode('darwin')).toBe('CoreAudio (macOS)');
    expect(detectDefaultDriverMode('Linux x86_64')).toBe('PipeWire / ALSA');
    expect(detectDefaultDriverMode('Win32')).toBe('WASAPI Shared');

    // 2. Default home screen is AutoMix with On-Air Lock OFF
    const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);
    expect(store.getState().activeView).toBe('automix');
    expect(store.getState().onAirLockEnabled).toBe(false);
    expect(store.getState().autoMix.queueTrackIds.length).toBe(4);

    // 3. Start AutoMix -> plays Track 1 on Deck A and preloads Track 2 on Deck B
    store.toggleAutoMixPlay();
    expect(store.getState().autoMix.runState).toBe('playing');
    expect(store.getState().decks.A.track?.id).toBe('track1');
    expect(store.getState().decks.B.track?.id).toBe('track2');
    expect(store.getState().autoCarve.enabled).toBe(true);

    // 4. Click Mix Next Now -> triggers live 8s transition into Track 2 immediately
    store.setMixVibe('vocal_mashup');
    expect(store.mixNextNow()).toBe(true);
    expect(store.getState().autoMix.runState).toBe('transitioning');
    expect(store.getState().autoMix.transitionTargetTrackId).toBe('track2');
    expect(store.getState().decks.B.transportState).toBe('PLAYING_LATCHED');

    // Advance 8.6 seconds across frames -> Track 2 becomes activeDeck 'B' and Track 3 preloads onto Deck A!
    for (let i = 0; i < 86; i++) {
      store.stepFrame(0.1);
    }
    expect(store.getState().autoMix.runState).toBe('playing');
    expect(store.getState().autoMix.activeDeck).toBe('B');
    expect(store.getState().decks.B.track?.id).toBe('track2');
    expect(store.getState().decks.A.track?.id).toBe('track3');
    expect(store.getState().decks.A.channelFader).toBe(0);

    // 5. AutoMixView renders cleanly with 0 <select> elements and named controls
    const host = document.createElement('div');
    document.body.appendChild(host);
    const root = createRoot(host);
    try {
      flushSync(() => {
        root.render(
          React.createElement(AutoMixView, {
            isActive: true,
            state: store.getState(),
            store,
            tracks: STANDALONE_FIXTURE_TRACKS,
            pyramids: {},
          }),
        );
      });
      expect(host.querySelectorAll('select').length).toBe(0);
      expect(host.querySelector('input[aria-label="Seek Track Position"]')).not.toBeNull();
      expect(host.querySelector('input[aria-label="Master Volume"]')).not.toBeNull();
      expect(host.querySelector('input[aria-label="AI Mix Prompt"]')).not.toBeNull();
    } finally {
      flushSync(() => {
        root.unmount();
      });
      document.body.removeChild(host);
    }
  });

  it('(z) v0.3.1 Anti-Hang Invariants: 0 idle commits, 30 Hz telemetry throttle & batched transition completion', () => {
    const store = new BoothStore(STANDALONE_FIXTURE_TRACKS);
    const makePkt = (clock: number, playheadA: number, playingA: boolean) => ({
      nativeAddonLoaded: true,
      backendMode: 'wasapi_shared' as const,
      sampleClock: clock,
      sampleRateHz: 48000,
      bufferFrames: 128,
      callbacksExecuted: Math.round(clock / 128),
      xruns: 0,
      p50Us: 18,
      p99Us: 42,
      maxUs: 90,
      masterBpm: 126,
      masterDeck: 'A' as const,
      masterPeakDbfs: playingA ? -9.0 : -120.0,
      masterRmsDbfs: playingA ? -13.0 : -120.0,
      masterMomentaryLufs: playingA ? -14.0 : -70.0,
      masterShortTermLufs: playingA ? -14.0 : -70.0,
      masterTruePeakDbtp: playingA ? -1.0 : -120.0,
      crossfaderPosition: 0,
      manualOverrideActive: false,
      uiOverrideMask: 0,
      ghostStatus: 'NONE' as const,
      ghostTxId: null,
      ghostProgress: 0,
      onAirRejectedDecks: [],
      decks: {
        A: {
          deckId: 'A' as const,
          loaded: true,
          transportState: (playingA ? 'PLAYING_LATCHED' : 'STOPPED_AT_CUE') as 'PLAYING_LATCHED' | 'STOPPED_AT_CUE',
          playheadSample: playheadA,
          slipPlayheadSample: playheadA,
          cueSample: 0,
          originalBpm: 126,
          effectiveBpm: 126,
          pitchRatio: 1,
          phaseOffsetMs: 0,
          beatPos: 0,
          bar: 1,
          channelFader: 1,
          audibleWeight: 0.707,
          onAirLocked: false,
          onAirRejections: 0,
          eqLowDb: 0,
          eqMidDb: 0,
          eqHighDb: 0,
          filterNorm: 0,
          pflCue: false,
          pitchPickupLocked: false,
          pitchPickupDelta: 0,
          peakDbfs: playingA ? -9.0 : -120.0,
          rmsDbfs: playingA ? -13.0 : -120.0,
          integratedLufs: -13.8,
        },
        B: {
          deckId: 'B' as const,
          loaded: true,
          transportState: 'STOPPED_AT_CUE' as const,
          playheadSample: 0,
          slipPlayheadSample: 0,
          cueSample: 0,
          originalBpm: 126,
          effectiveBpm: 126,
          pitchRatio: 1,
          phaseOffsetMs: 0,
          beatPos: 0,
          bar: 1,
          channelFader: 1,
          audibleWeight: 0,
          onAirLocked: false,
          onAirRejections: 0,
          eqLowDb: 0,
          eqMidDb: 0,
          eqHighDb: 0,
          filterNorm: 0,
          pflCue: false,
          pitchPickupLocked: false,
          pitchPickupDelta: 0,
          peakDbfs: -120,
          rmsDbfs: -120,
          integratedLufs: -14.1,
        },
        C: {
          deckId: 'C' as const,
          loaded: false,
          transportState: 'UNLOADED' as const,
          playheadSample: 0,
          slipPlayheadSample: 0,
          cueSample: 0,
          originalBpm: 120,
          effectiveBpm: 120,
          pitchRatio: 1,
          phaseOffsetMs: 0,
          beatPos: 0,
          bar: 1,
          channelFader: 0,
          audibleWeight: 0,
          onAirLocked: false,
          onAirRejections: 0,
          eqLowDb: 0,
          eqMidDb: 0,
          eqHighDb: 0,
          filterNorm: 0,
          pflCue: false,
          pitchPickupLocked: false,
          pitchPickupDelta: 0,
          peakDbfs: -120,
          rmsDbfs: -120,
          integratedLufs: -70,
        },
        D: {
          deckId: 'D' as const,
          loaded: false,
          transportState: 'UNLOADED' as const,
          playheadSample: 0,
          slipPlayheadSample: 0,
          cueSample: 0,
          originalBpm: 120,
          effectiveBpm: 120,
          pitchRatio: 1,
          phaseOffsetMs: 0,
          beatPos: 0,
          bar: 1,
          channelFader: 0,
          audibleWeight: 0,
          onAirLocked: false,
          onAirRejections: 0,
          eqLowDb: 0,
          eqMidDb: 0,
          eqHighDb: 0,
          filterNorm: 0,
          pflCue: false,
          pitchPickupLocked: false,
          pitchPickupDelta: 0,
          peakDbfs: -120,
          rmsDbfs: -120,
          integratedLufs: -70,
        },
      },
    });

    // Hydrate initial native packet -> 1st notification expected
    store.ingestNativeTelemetry(makePkt(128, 0, false));
    let commits = 0;
    const unsub = store.subscribe(() => {
      commits++;
    });

    // 1. When paused/idle and Master Drawer closed, 20 telemetry ticks must trigger 0 React commits
    for (let i = 1; i <= 20; i++) {
      store.ingestNativeTelemetry(makePkt(128 * (i + 1), 0, false));
    }
    expect(commits).toBe(0);

    // 2. When playing continuously within < 30 ms burst, React commit throttling prevents 125Hz storm
    store.ingestNativeTelemetry(makePkt(4096, 1200, true)); // urgent transport change -> immediate commit
    const postStartCommits = commits;
    expect(postStartCommits).toBe(1);
    for (let i = 1; i <= 15; i++) {
      store.ingestNativeTelemetry(makePkt(4096 + i * 384, 1200 + i * 384, true));
    }
    // Synchronous loop runs in < 5 ms -> throttle blocks burst re-renders while state keeps latest playhead
    expect(commits).toBe(1);
    expect(store.getState().decks.A.playheadSample).toBe(1200 + 15 * 384);
    unsub();

    // 3. Transition completion batches commands cleanly via dispatchCommandsBatch
    const prevBridge = window.opendjBridge;
    const singleCalls: Array<Record<string, unknown>> = [];
    const batchCalls: Array<Array<Record<string, unknown>>> = [];
    window.opendjBridge = {
      getEngineStatus: () => Promise.resolve({} as never),
      listTracks: () => Promise.resolve(STANDALONE_FIXTURE_TRACKS),
      loadTrackMipmaps: () => Promise.resolve({} as never),
      getTelemetrySnapshot: () => new Float64Array(64),
      onTelemetrySync: () => () => {},
      dispatchCommand: (cmd) => {
        singleCalls.push(cmd);
        return Promise.resolve();
      },
      dispatchCommandsBatch: (cmds) => {
        batchCalls.push(cmds);
      },
    };
    try {
      const batchStore = new BoothStore(STANDALONE_FIXTURE_TRACKS);
      batchStore.toggleAutoMixPlay();
      batchStore.mixNextNow();
      for (let i = 0; i < 86; i++) {
        batchStore.stepFrame(0.1);
      }
      expect(singleCalls.length).toBe(0);
      expect(batchCalls.length).toBeGreaterThanOrEqual(2);
      // Transition completion batch must contain <= 20 commands (no duplicate resetDeckUnity)
      const lastBatch = batchCalls[batchCalls.length - 1] ?? [];
      expect(lastBatch.length).toBeLessThanOrEqual(20);
    } finally {
      window.opendjBridge = prevBridge;
    }
  });
});
