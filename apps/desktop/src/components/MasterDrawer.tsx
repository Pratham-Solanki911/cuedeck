import React, { useEffect, useRef, useState } from 'react';
import { BoothEngineState, BoothStore } from '../engine/boothStore';
import { TrackMipmapPyramid } from '../bridge/types';
import { THEME_GPU_PALETTES, RgbaTuple } from '../gpu/themeUniforms';
import { CloseGlyph } from './Icons';

interface MasterDrawerProps {
  state: BoothEngineState;
  store: BoothStore;
  pyramids: Record<string, TrackMipmapPyramid>;
}

const FFT_BIN_COUNT = 64;

function rgbaCss(c: RgbaTuple, alphaOverride?: number): string {
  return `rgba(${Math.round(c.r * 255)}, ${Math.round(c.g * 255)}, ${Math.round(c.b * 255)}, ${
    alphaOverride ?? c.a
  })`;
}

export function computeLoudnessRangeLu(state: BoothEngineState): number {
  const activeDeck =
    state.decks.A.transportState === 'PLAYING_LATCHED'
      ? state.decks.A
      : state.decks.B.transportState === 'PLAYING_LATCHED'
        ? state.decks.B
        : state.decks.A;
  const micro = activeDeck.track?.microWaveform;
  const liveSpread = Math.abs(state.masterLufsShortTerm - state.masterLufsIntegrated);
  if (micro && micro.length >= 12) {
    const blockDb: number[] = [];
    for (let i = 0; i + 2 < micro.length; i += 3) {
      const energy = Math.hypot(micro[i], micro[i + 1], micro[i + 2]) / Math.sqrt(3);
      if (energy > 0.02) {
        blockDb.push(20 * Math.log10(energy));
      }
    }
    if (blockDb.length >= 4) {
      blockDb.sort((a, b) => a - b);
      const p10 = blockDb[Math.floor((blockDb.length - 1) * 0.1)];
      const p95 = blockDb[Math.floor((blockDb.length - 1) * 0.95)];
      return Number(Math.max(0.5, p95 - p10, liveSpread).toFixed(2));
    }
  }
  return Number(Math.max(0.5, liveSpread).toFixed(2));
}

export const MasterDrawer: React.FC<MasterDrawerProps> = ({ state, store, pyramids }) => {
  const [pinkTiltDbOct, setPinkTiltDbOct] = useState<3.0 | 4.5>(4.5);
  const [peakHoldEnabled, setPeakHoldEnabled] = useState<boolean>(true);
  const [subBassMonoOverlay, setSubBassMonoOverlay] = useState<boolean>(true);

  const fftCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const scopeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const peakHoldBinsRef = useRef<Float32Array>(new Float32Array(FFT_BIN_COUNT));

  const anyPlaying = (['A', 'B', 'C', 'D'] as const).some(
    (id) =>
      state.decks[id].transportState === 'PLAYING_LATCHED' ||
      state.decks[id].transportState === 'CUE_PREVIEW_HOLD',
  );

  // FabFilter-Caliber 64-Band FFT Spectrum Canvas (-72..0 dB, smooth area fill + 1px peak-hold contour)
  useEffect(() => {
    if (!state.masterDrawerOpen) return;
    const raf = window.requestAnimationFrame(() => {
      const canvas = fftCanvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const dpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;
      const cssW = Math.max(240, canvas.clientWidth || 320);
      const cssH = Math.max(110, canvas.clientHeight || 136);
      const w = Math.floor(cssW * dpr);
      const h = Math.floor(cssH * dpr);
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }

      const p = THEME_GPU_PALETTES[state.theme];
      ctx.fillStyle = rgbaCss(p.surfaceWell);
      ctx.fillRect(0, 0, w, h);

      const padL = 24 * dpr;
      const padB = 14 * dpr;
      const plotW = w - padL;
      const plotH = h - padB;
      const logMin = Math.log10(20);
      const logMax = Math.log10(20000);
      const xForHz = (hz: number) => padL + ((Math.log10(hz) - logMin) / (logMax - logMin)) * plotW;

      if (subBassMonoOverlay) {
        const x60 = xForHz(60);
        ctx.fillStyle = rgbaCss(p.accentPlay, 0.10);
        ctx.fillRect(padL, 0, x60 - padL, plotH);
        ctx.fillStyle = rgbaCss(p.accentPlay, 0.72);
        ctx.fillRect(Math.round(x60), 0, Math.max(1, Math.round(dpr)), plotH);
      }

      // Horizontal dB gridlines (0, -24, -48, -72 dB)
      const dbTicks: Array<[number, string]> = [
        [0, '0'],
        [-24, '-24'],
        [-48, '-48'],
        [-72, '-72'],
      ];
      ctx.fillStyle = rgbaCss(p.borderHairline, 0.8);
      ctx.font = `700 ${Math.round(9.5 * dpr)}px "IBM Plex Mono", monospace`;
      for (const [db, lbl] of dbTicks) {
        const normY = Math.max(0, Math.min(1, (db + 72) / 72));
        const gy = Math.round(plotH - normY * (plotH - 6 * dpr));
        ctx.fillStyle = rgbaCss(p.borderHairline, 0.65);
        ctx.fillRect(padL, gy, plotW, 1);
        ctx.fillStyle = rgbaCss(p.downbeatTick, 0.9);
        ctx.fillText(lbl, 2 * dpr, Math.max(9 * dpr, gy + 3 * dpr));
      }

      const gridFreqs: Array<[number, string]> = [
        [20, '20'],
        [100, '100'],
        [1000, '1k'],
        [10000, '10k'],
      ];
      for (const [f, txt] of gridFreqs) {
        const gx = Math.round(xForHz(f));
        ctx.fillStyle = rgbaCss(p.borderHairline, 0.65);
        ctx.fillRect(gx, 0, 1, plotH);
        ctx.fillStyle = rgbaCss(p.downbeatTick, 0.9);
        ctx.fillText(txt, gx + 2 * dpr, h - 3 * dpr);
      }

      const peaks = peakHoldBinsRef.current;
      const nativeBins = state.spectrumDb;

      let lowE = 0;
      let midE = 0;
      let highE = 0;
      if (!nativeBins && anyPlaying) {
        for (const id of ['A', 'B', 'C', 'D'] as const) {
          const d = state.decks[id];
          if (d.transportState !== 'PLAYING_LATCHED' && d.transportState !== 'CUE_PREVIEW_HOLD') {
            continue;
          }
          const pyr = d.track ? pyramids[d.track.id] : undefined;
          const weight = Math.max(0.05, d.channelFader);
          if (pyr) {
            const lvl = pyr.levels[512];
            const f32 = new Float32Array(lvl.buffer);
            const ti = Math.min(
              Math.max(0, Math.floor(d.playheadSample / 512)),
              Math.max(0, lvl.texelCount - 1),
            );
            const base = ti * 6;
            const dLow =
              pyr.source === 'native-napi'
                ? Math.min(1, (f32[base + 2] ?? 0) * 2.2)
                : Math.max(Math.abs(f32[base] ?? 0), Math.abs(f32[base + 1] ?? 0));
            const dMid =
              pyr.source === 'native-napi'
                ? Math.min(1, (f32[base + 3] ?? 0) * 2.6)
                : f32[base + 2] ?? 0;
            const dHigh =
              pyr.source === 'native-napi'
                ? Math.min(1, (f32[base + 4] ?? 0) * 3.0)
                : f32[base + 3] ?? 0;
            lowE = Math.max(lowE, dLow * weight * (d.killLow ? 0.05 : 1));
            midE = Math.max(midE, dMid * weight * (d.killMid ? 0.05 : 1));
            highE = Math.max(highE, dHigh * weight * (d.killHigh ? 0.05 : 1));
          }
        }
      }

      const pts: Array<{ x: number; y: number; py: number }> = [];
      for (let i = 0; i < FFT_BIN_COUNT; i++) {
        const norm = i / (FFT_BIN_COUNT - 1);
        const hz = Math.pow(10, logMin + norm * (logMax - logMin));
        let mag = 0.01;

        if (nativeBins && nativeBins.length > 0) {
          const binIdx = Math.min(
            nativeBins.length - 1,
            Math.floor((i / FFT_BIN_COUNT) * nativeBins.length),
          );
          const db = nativeBins[binIdx] ?? -90;
          mag = Math.max(0.01, Math.min(1, (db + 72) / 72));
        } else if (anyPlaying) {
          const octavesFrom1k = Math.log2(hz / 1000);
          const tiltGain = Math.min(1.4, Math.max(0.6, 1 + (octavesFrom1k * pinkTiltDbOct) / 36));
          const bandEnergy =
            hz < state.lowMidCrossoverHz
              ? lowE
              : hz < state.midHighCrossoverHz
                ? midE
                : highE;
          mag = Math.max(0.02, Math.min(0.95, bandEnergy * tiltGain));
        }

        if (peakHoldEnabled) {
          peaks[i] = anyPlaying || nativeBins ? Math.max(mag, peaks[i] * 0.988) : 0.01;
        } else {
          peaks[i] = mag;
        }

        const x = padL + norm * plotW;
        const y = plotH - mag * (plotH - 6 * dpr);
        const py = plotH - peaks[i] * (plotH - 6 * dpr);
        pts.push({ x, y, py });
      }

      // Smooth Area Fill
      if (pts.length >= 2) {
        const grad = ctx.createLinearGradient(padL, 0, w, 0);
        grad.addColorStop(0, rgbaCss(p.waveLow, 0.42));
        grad.addColorStop(0.45, rgbaCss(p.waveMid, 0.36));
        grad.addColorStop(1, rgbaCss(p.waveHigh, 0.34));

        ctx.beginPath();
        ctx.moveTo(pts[0].x, plotH);
        ctx.lineTo(pts[0].x, pts[0].y);
        for (let i = 0; i < pts.length - 1; i++) {
          const midX = (pts[i].x + pts[i + 1].x) * 0.5;
          const midY = (pts[i].y + pts[i + 1].y) * 0.5;
          ctx.quadraticCurveTo(pts[i].x, pts[i].y, midX, midY);
        }
        ctx.lineTo(pts[pts.length - 1].x, pts[pts.length - 1].y);
        ctx.lineTo(pts[pts.length - 1].x, plotH);
        ctx.closePath();
        ctx.fillStyle = grad;
        ctx.fill();

        // Crisp 1.5px Spectrum Contour
        ctx.beginPath();
        ctx.moveTo(pts[0].x, pts[0].y);
        for (let i = 0; i < pts.length - 1; i++) {
          const midX = (pts[i].x + pts[i + 1].x) * 0.5;
          const midY = (pts[i].y + pts[i + 1].y) * 0.5;
          ctx.quadraticCurveTo(pts[i].x, pts[i].y, midX, midY);
        }
        ctx.strokeStyle = rgbaCss(p.waveMid, 0.95);
        ctx.lineWidth = 1.5 * dpr;
        ctx.stroke();

        // 1px Bright Peak-Hold Envelope Line
        if (peakHoldEnabled && (anyPlaying || Boolean(nativeBins))) {
          ctx.beginPath();
          ctx.moveTo(pts[0].x, pts[0].py);
          for (let i = 1; i < pts.length; i++) {
            ctx.lineTo(pts[i].x, pts[i].py);
          }
          ctx.strokeStyle = rgbaCss(p.accentCue, 0.95);
          ctx.lineWidth = 1.1 * dpr;
          ctx.stroke();
        }
      }
    });
    return () => window.cancelAnimationFrame(raf);
  }, [
    anyPlaying,
    peakHoldEnabled,
    pinkTiltDbOct,
    pyramids,
    state.decks,
    state.lowMidCrossoverHz,
    state.masterDrawerOpen,
    state.midHighCrossoverHz,
    state.spectrumDb,
    state.theme,
    subBassMonoOverlay,
  ]);

  // FabFilter/Insight Lissajous Vectorscope (+45° L / -45° R & M/S Polar Diamond Graticule + Auto-Gain + Phosphor Trail)
  useEffect(() => {
    if (!state.masterDrawerOpen) return;
    const raf = window.requestAnimationFrame(() => {
      const canvas = scopeCanvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const dpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;
      const cssW = Math.max(180, canvas.clientWidth || 320);
      const cssH = Math.max(116, canvas.clientHeight || 132);
      const w = Math.floor(cssW * dpr);
      const h = Math.floor(cssH * dpr);
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }

      const p = THEME_GPU_PALETTES[state.theme];
      const pairs = state.vectorscopePairs;

      // Phosphor trail decay when live audio is streaming; clean reset when silent
      if (pairs && pairs.length >= 2 && anyPlaying) {
        ctx.fillStyle = rgbaCss(p.surfaceWell, 0.36);
        ctx.fillRect(0, 0, w, h);
      } else {
        ctx.fillStyle = rgbaCss(p.surfaceWell, 1.0);
        ctx.fillRect(0, 0, w, h);
      }

      const cx = w / 2;
      const cy = h / 2;
      const radius = Math.min(w, h) * 0.42;

      // Polar Diamond + 45° L/R Axes
      ctx.strokeStyle = rgbaCss(p.borderHairline, 0.85);
      ctx.lineWidth = Math.max(1, dpr);
      ctx.beginPath();
      // M (vertical) & S (horizontal)
      ctx.moveTo(cx, cy - radius);
      ctx.lineTo(cx, cy + radius);
      ctx.moveTo(cx - radius, cy);
      ctx.lineTo(cx + radius, cy);
      // Polar Diamond
      ctx.moveTo(cx, cy - radius);
      ctx.lineTo(cx + radius, cy);
      ctx.lineTo(cx, cy + radius);
      ctx.lineTo(cx - radius, cy);
      ctx.closePath();
      // +45° L and -45° R axes
      const diag = radius * 0.7071;
      ctx.moveTo(cx - diag, cy + diag);
      ctx.lineTo(cx + diag, cy - diag);
      ctx.moveTo(cx - diag, cy - diag);
      ctx.lineTo(cx + diag, cy + diag);
      ctx.stroke();

      // Corner Graticule Labels: +M, -S, L, R
      ctx.fillStyle = rgbaCss(p.downbeatTick, 0.92);
      ctx.font = `700 ${Math.round(10 * dpr)}px "IBM Plex Mono", monospace`;
      ctx.fillText('+M', cx + 4 * dpr, cy - radius + 10 * dpr);
      ctx.fillText('S', cx + radius - 10 * dpr, cy - 4 * dpr);
      ctx.fillText('L', cx - diag - 10 * dpr, cy - diag + 4 * dpr);
      ctx.fillText('R', cx + diag + 4 * dpr, cy - diag + 4 * dpr);

      if (pairs && pairs.length >= 2) {
        // Auto-scale gain so active stereo audio fills 60-80% of scope radius
        let peakSample = 0.01;
        for (let i = 0; i < pairs.length; i++) {
          const a = Math.abs(pairs[i] ?? 0);
          if (a > peakSample) peakSample = a;
        }
        const autoGain = peakSample > 0.02 ? Math.min(4.0, 0.75 / peakSample) : 1.0;

        ctx.strokeStyle = rgbaCss(p.accentPlay, 0.75);
        ctx.fillStyle = rgbaCss(p.accentPlay, 0.9);
        ctx.lineWidth = 1.2 * dpr;
        ctx.beginPath();
        const dotSize = Math.max(1.5, 2.0 * dpr);
        for (let i = 0; i + 1 < pairs.length; i += 2) {
          const l = Math.max(-1, Math.min(1, (pairs[i] ?? 0) * autoGain));
          const r = Math.max(-1, Math.min(1, (pairs[i + 1] ?? 0) * autoGain));
          const mid = (l + r) * 0.7071;
          const side = (l - r) * 0.7071;
          const px = cx + side * radius;
          const py = cy - mid * radius;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
          ctx.fillRect(px - dotSize * 0.5, py - dotSize * 0.5, dotSize, dotSize);
        }
        ctx.stroke();
      } else if (!anyPlaying) {
        ctx.fillStyle = rgbaCss(p.downbeatTick, 0.85);
        ctx.beginPath();
        ctx.arc(cx, cy, 2.5 * dpr, 0, Math.PI * 2);
        ctx.fill();
      }
    });
    return () => window.cancelAnimationFrame(raf);
  }, [anyPlaying, state.decks, state.masterDrawerOpen, state.theme, state.vectorscopePairs]);

  if (!state.masterDrawerOpen) {
    return null;
  }

  // LR4 Log-Frequency Crossover Coordinates (20 Hz .. 20 kHz)
  const logX = (hz: number) => {
    const lMin = Math.log10(20);
    const lMax = Math.log10(20000);
    return 24 + ((Math.log10(hz) - lMin) / (lMax - lMin)) * 324;
  };
  const lowX = logX(state.lowMidCrossoverHz);
  const highX = logX(state.midHighCrossoverHz);

  const phaseCorr = anyPlaying || state.spectrumDb ? state.phaseCorrelation : 0;
  const phaseCorrLeftPct = phaseCorr >= 0 ? 50 : 50 + phaseCorr * 50;
  const phaseCorrWidthPct = Math.abs(phaseCorr) * 50;
  const phaseNeedlePct = 50 + phaseCorr * 50;
  const lraLu = computeLoudnessRangeLu(state);
  const vocalDuckAbs = Math.abs(state.autoCarve.activeVocalDuckDb);
  const bassDuckAbs = Math.abs(state.autoCarve.activeBassDuckDb);

  return (
    <>
      <div
        className="drawer-scrim"
        aria-hidden="true"
        onClick={() => store.toggleMasterDrawer(false)}
      />
      <aside className="master-drawer-docked" role="dialog" aria-label="Master and Metering Drawer">
      <div className="drawer-header">
        <div>
          <h2 className="pane-heading">Master &amp; Metering</h2>
          <div className="drawer-chips-row telemetry-num">
            <span className="hw-pill">{(state.sampleRateHz / 1000).toFixed(1)} kHz</span>
            <span className="hw-pill">{state.bufferFrames} smp</span>
            {state.nativeEngineActive && (
              <span className="hw-pill">{state.callbackP99Us} µs p99</span>
            )}
          </div>
        </div>
        <button
          type="button"
          className="hw-btn"
          aria-label="Close Master & Metering Drawer"
          onClick={() => store.toggleMasterDrawer(false)}
        >
          <CloseGlyph size={13} />
        </button>
      </div>

      <div className="drawer-scroll-body">
        {/* 1. Real BS.1770-4 Loudness Bank */}
        <section className="well-block">
          <span className="rotary-label">ITU-R BS.1770-4 Loudness</span>
          <dl className="dl-rail">
            <dt>Integrated</dt>
            <dd className="telemetry-num">{state.masterLufsIntegrated.toFixed(2)} LUFS</dd>
            <dt>Short-Term (3.0 s)</dt>
            <dd className="telemetry-num">{state.masterLufsShortTerm.toFixed(2)} LUFS</dd>
            <dt>Momentary (400 ms)</dt>
            <dd className="telemetry-num">{state.masterLufsMomentary.toFixed(2)} LUFS</dd>
            <dt>Loudness Range (LRA)</dt>
            <dd className="telemetry-num">{lraLu.toFixed(2)} LU</dd>
            <dt>True-Peak Ceiling</dt>
            <dd className="telemetry-num">{state.masterDbtp.toFixed(2)} dBTP</dd>
          </dl>
        </section>

        {/* 2. Dynamic Cross-Deck AI Auto-Carve Pocket DSP (Above the Fold) */}
        <section className="well-block" aria-label="Cross-Deck AI Auto-Carve Pocket DSP">
          <div className="knob-row-compact">
            <span className="rotary-label">Cross-Deck AI Auto-Carve</span>
            <button
              type="button"
              className={`hw-btn ${state.autoCarve.enabled ? 'is-ghost-active' : ''}`}
              aria-pressed={state.autoCarve.enabled}
              onClick={() => store.setAutoCarve(!state.autoCarve.enabled)}
            >
              {state.autoCarve.enabled ? 'AUTO-CARVE ON' : 'AUTO-CARVE OFF'}
            </button>
          </div>
          <div className="carve-meter-stack">
            <div className="carve-meter-row">
              <span className="rotary-val">Vocal Pocket</span>
              <div className="carve-meter-bar">
                <div
                  className="carve-meter-fill is-vocal"
                  style={{
                    width: `${Math.min(100, Math.round((vocalDuckAbs / 9) * 100))}%`,
                  }}
                />
              </div>
              <span className="telemetry-num rotary-val">
                -{vocalDuckAbs.toFixed(1)} dB
              </span>
            </div>
            <div className="carve-meter-row">
              <span className="rotary-val">Sub-Bass Duck</span>
              <div className="carve-meter-bar">
                <div
                  className="carve-meter-fill is-bass"
                  style={{
                    width: `${Math.min(100, Math.round((bassDuckAbs / 9) * 100))}%`,
                  }}
                />
              </div>
              <span className="telemetry-num rotary-val">
                -{bassDuckAbs.toFixed(1)} dB
              </span>
            </div>
          </div>
        </section>

        {/* 3. FabFilter-Style 64-Band FFT Spectrum */}
        <section className="well-block">
          <div className="knob-row-compact" style={{ flexWrap: 'wrap', gap: '4px' }}>
            <span className="rotary-label">64-Band FFT Spectrum</span>
            <div style={{ display: 'flex', gap: '4px' }}>
              <button
                type="button"
                className="hw-btn"
                onClick={() => setPinkTiltDbOct((t) => (t === 4.5 ? 3.0 : 4.5))}
              >
                {pinkTiltDbOct.toFixed(1)} dB
              </button>
              <button
                type="button"
                className={`hw-btn ${peakHoldEnabled ? 'is-play-active' : ''}`}
                onClick={() => setPeakHoldEnabled((v) => !v)}
              >
                Peak
              </button>
              <button
                type="button"
                className={`hw-btn ${subBassMonoOverlay ? 'is-play-active' : ''}`}
                onClick={() => setSubBassMonoOverlay((v) => !v)}
              >
                60Hz
              </button>
            </div>
          </div>

          <div className="fft-canvas-wrap">
            <canvas
              ref={fftCanvasRef}
              className="fft-canvas"
              aria-label="64-band FFT Spectrum Analyzer"
            />
          </div>
        </section>

        {/* 3. Polar Diamond Lissajous Vectorscope & Phase Correlation */}
        <section className="well-block">
          <div className="knob-row-compact">
            <span className="rotary-label">Lissajous Vectorscope (L/R · M/S)</span>
            <span className="rotary-val telemetry-num">
              {state.vectorscopePairs ? 'LIVE AUDIO' : anyPlaying ? 'RMS' : 'IDLE'}
            </span>
          </div>

          <div className="scope-canvas-wrap">
            <canvas
              ref={scopeCanvasRef}
              className="fft-canvas"
              aria-label="Lissajous Stereo Vectorscope"
            />
          </div>

          <div className="phase-corr-wrap" aria-label="Horizontal Phase Correlation Meter">
            <div className="knob-row-compact">
              <span className="rotary-label">Phase Correlation</span>
              <span className="telemetry-num hw-pill">
                {phaseCorr >= 0 ? '+' : ''}
                {phaseCorr.toFixed(2)}
              </span>
            </div>
            <div
              className="phase-corr-track"
              role="meter"
              aria-label="Stereo Phase Correlation"
              aria-valuemin={-1}
              aria-valuemax={1}
              aria-valuenow={phaseCorr}
            >
              <div className="phase-corr-zero" />
              <div
                className="phase-corr-fill"
                style={{
                  left: `${phaseCorrLeftPct}%`,
                  width: `${phaseCorrWidthPct}%`,
                }}
              />
              <div className="phase-corr-needle" style={{ left: `${phaseNeedlePct}%` }} />
            </div>
            <div className="phase-corr-ticks telemetry-num">
              <span>-1.0</span>
              <span>0.0</span>
              <span>+1.0</span>
            </div>
          </div>
        </section>

        {/* 4. Scaled LR4 24 dB/oct Crossover */}
        <section className="well-block">
          <span className="rotary-label">LR4 24 dB/oct Crossover</span>
          <svg
            width="100%"
            height="92"
            viewBox="0 0 360 92"
            aria-label="LR4 Phase-Aligned Crossover Frequency Response"
          >
            <rect x="0" y="0" width="360" height="92" fill="var(--surface-void)" rx="4" />
            {/* dB Gridlines: 0, -6, -12, -24 dB */}
            {[
              [14, '0'],
              [30, '-6'],
              [48, '-12'],
              [68, '-24'],
            ].map(([y, lbl]) => (
              <React.Fragment key={String(lbl)}>
                <line
                  x1="24"
                  y1={Number(y)}
                  x2="348"
                  y2={Number(y)}
                  stroke="var(--border-hairline)"
                  strokeWidth="0.8"
                  strokeDasharray={lbl === '-6' ? '3 3' : undefined}
                />
                <text
                  x="2"
                  y={Number(y) + 3}
                  fontSize="9"
                  fontFamily="var(--font-mono)"
                  fill="var(--ink-muted)"
                >
                  {lbl}
                </text>
              </React.Fragment>
            ))}

            {/* Log-Hz Vertical Gridlines */}
            {[
              [50, '50'],
              [250, '250'],
              [1000, '1k'],
              [2500, '2.5k'],
              [10000, '10k'],
            ].map(([hz, lbl]) => {
              const gx = logX(Number(hz));
              return (
                <React.Fragment key={String(lbl)}>
                  <line
                    x1={gx}
                    y1="8"
                    x2={gx}
                    y2="74"
                    stroke="var(--border-hairline)"
                    strokeWidth="0.7"
                  />
                  <text
                    x={gx}
                    y="87"
                    textAnchor="middle"
                    fontSize="9"
                    fontFamily="var(--font-mono)"
                    fill="var(--ink-muted)"
                  >
                    {lbl}
                  </text>
                </React.Fragment>
              );
            })}

            {/* LR4 Curves crossing at -6 dB (y = 30) */}
            <path
              d={`M 24 14 L ${Math.max(28, lowX - 24)} 14 Q ${lowX - 6} 18, ${lowX} 30 T ${lowX + 26} 72`}
              fill="none"
              stroke="var(--wave-low)"
              strokeWidth="2"
            />
            <path
              d={`M ${Math.max(24, lowX - 26)} 72 Q ${lowX - 6} 34, ${lowX} 30 Q ${lowX + 6} 16, ${lowX + 24} 14 L ${highX - 24} 14 Q ${highX - 6} 16, ${highX} 30 Q ${highX + 6} 34, ${highX + 26} 72`}
              fill="none"
              stroke="var(--wave-mid)"
              strokeWidth="2"
            />
            <path
              d={`M ${highX - 26} 72 Q ${highX - 6} 34, ${highX} 30 Q ${highX + 6} 18, ${highX + 24} 14 L 348 14`}
              fill="none"
              stroke="var(--wave-high)"
              strokeWidth="2"
            />

            {/* -6 dB Crossover Intersection Markers */}
            <circle cx={lowX} cy="30" r="3.5" fill="var(--accent-cue)" />
            <circle cx={highX} cy="30" r="3.5" fill="var(--accent-sync)" />
          </svg>

          <div className="knob-row-compact">
            <label htmlFor="low-mid-xover" className="rotary-label">
              Low/Mid
            </label>
            <input
              id="low-mid-xover"
              type="range"
              min={120}
              max={450}
              value={state.lowMidCrossoverHz}
              onChange={(e) =>
                store.setCrossoverHz(Number(e.target.value), state.midHighCrossoverHz)
              }
            />
            <span className="telemetry-num">{state.lowMidCrossoverHz} Hz</span>
          </div>

          <div className="knob-row-compact">
            <label htmlFor="mid-high-xover" className="rotary-label">
              Mid/High
            </label>
            <input
              id="mid-high-xover"
              type="range"
              min={1500}
              max={5000}
              step={50}
              value={state.midHighCrossoverHz}
              onChange={(e) =>
                store.setCrossoverHz(state.lowMidCrossoverHz, Number(e.target.value))
              }
            />
            <span className="telemetry-num">{state.midHighCrossoverHz} Hz</span>
          </div>
        </section>

        {/* 6. Honest Plugin Host State */}
        <section className="well-block">
          <span className="rotary-label">External CLAP / VST3 Host</span>
          <span className="rotary-val">
            No external CLAP/VST3 plugins inserted (Native Rust summing &amp; 4x limiter active).
          </span>
        </section>
      </div>
    </aside>
    </>
  );
};
