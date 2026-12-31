import React, { useId, useRef, useState } from 'react';
import {
  BoothStore,
  DeckState,
  getDeckDisplayCamelot,
  getDeckEffectiveBpm,
} from '../engine/boothStore';
import { safeReleasePointerCapture, safeSetPointerCapture } from '../utils/pointerCapture';

interface JogPlatterProps {
  deck: DeckState;
  store: BoothStore;
  size?: number;
}

function polarPt(cx: number, cy: number, r: number, deg: number) {
  const rad = ((deg - 90) * Math.PI) / 180;
  return { x: cx + Math.cos(rad) * r, y: cy + Math.sin(rad) * r };
}

function describePhaseArc(cx: number, cy: number, r: number, endDeg: number): string {
  const clamped = Math.max(2, Math.min(358, endDeg));
  const start = polarPt(cx, cy, r, 0);
  const end = polarPt(cx, cy, r, clamped);
  const large = clamped > 180 ? 1 : 0;
  return `M ${start.x.toFixed(2)} ${start.y.toFixed(2)} A ${r.toFixed(2)} ${r.toFixed(2)} 0 ${large} 1 ${end.x.toFixed(2)} ${end.y.toFixed(2)}`;
}

export const JogPlatter: React.FC<JogPlatterProps> = ({ deck, store, size = 166 }) => {
  const rawDishId = useId();
  const dishGradId = `platter-dish-${rawDishId.replace(/[^a-zA-Z0-9_-]/g, '')}`;

  const dragRef = useRef<{
    mode: 'scratch' | 'bend';
    lastAngle: number;
    startX: number;
    lastTimeMs: number;
  } | null>(null);
  const [activeMode, setActiveMode] = useState<'none' | 'scratch' | 'bend'>('none');

  const sr = deck.track?.sampleRate ?? 48000;
  const bpm = Math.max(30, getDeckEffectiveBpm(deck));
  const playSec = deck.playheadSample / sr;
  const platterDeg = ((playSec / 1.8) * 360) % 360;
  const slipSec = deck.slipPlayheadSample / sr;
  const slipDeg = ((slipSec / 1.8) * 360) % 360;

  // Bar.Beat live readout + beat phase rim arc (0..360 deg per beat)
  const spb = (sr * 60) / (deck.track?.bpm ?? 126);
  const totalBeats = deck.track ? Math.max(0, deck.playheadSample / spb) : 0;
  const barNum = Math.floor(totalBeats / 4) + 1;
  const beatInBar = (Math.floor(totalBeats) % 4) + 1;
  const beatFracDeg = ((totalBeats % 1) * 360);

  const isPlaying =
    deck.transportState === 'PLAYING_LATCHED' ||
    deck.transportState === 'CUE_PREVIEW_HOLD' ||
    deck.transportState === 'STUTTER_HOLD';

  const cx = size / 2;
  const cy = size / 2;
  const outerR = size / 2 - 3;
  const phaseRimR = size / 2 - 9;
  const platterR = size / 2 - 15;
  const centerR = Math.max(26, size * 0.23);

  const markerAngleRad = ((platterDeg - 90) * Math.PI) / 180;
  const mx1 = cx + Math.cos(markerAngleRad) * (centerR + 4);
  const my1 = cy + Math.sin(markerAngleRad) * (centerR + 4);
  const mx2 = cx + Math.cos(markerAngleRad) * (platterR - 3);
  const my2 = cy + Math.sin(markerAngleRad) * (platterR - 3);

  const slipRad = ((slipDeg - 90) * Math.PI) / 180;
  const sx2 = cx + Math.cos(slipRad) * (platterR - 3);
  const sy2 = cy + Math.sin(slipRad) * (platterR - 3);

  const computePointerAngle = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - rect.left - rect.width / 2;
    const py = e.clientY - rect.top - rect.height / 2;
    const distRatio = Math.hypot(px, py) / Math.max(1, rect.width / 2);
    return { angle: Math.atan2(py, px), distRatio };
  };

  const handlePointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!deck.track || e.button !== 0) return;
    safeSetPointerCapture(e.currentTarget, e.pointerId);
    const { angle, distRatio } = computePointerAngle(e);
    const mode: 'scratch' | 'bend' = distRatio >= 0.72 ? 'bend' : 'scratch';
    dragRef.current = {
      mode,
      lastAngle: angle,
      startX: e.clientX,
      lastTimeMs: performance.now(),
    };
    setActiveMode(mode);
    if (mode === 'scratch') {
      store.startScrub(deck.id, deck.slipMode);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const session = dragRef.current;
    if (!session || !deck.track) return;
    const { angle } = computePointerAngle(e);
    let dAngle = angle - session.lastAngle;
    if (dAngle > Math.PI) dAngle -= Math.PI * 2;
    if (dAngle < -Math.PI) dAngle += Math.PI * 2;

    const now = performance.now();
    const dtSec = Math.max(0.004, (now - session.lastTimeMs) / 1000);

    if (session.mode === 'scratch') {
      const deltaSamples = (dAngle / (Math.PI * 2)) * 1.8 * sr;
      const vel = deltaSamples / sr / dtSec;
      store.moveScrub(
        deck.id,
        Math.max(-8, Math.min(8, vel)),
        deck.playheadSample + deltaSamples,
        deck.slipMode,
      );
    } else {
      const dx = e.clientX - session.startX;
      const bendPct = Math.max(-4.5, Math.min(4.5, (dx / 80) * 3.0));
      store.nudgeJogPitchBend(deck.id, Number(bendPct.toFixed(2)));
    }

    session.lastAngle = angle;
    session.lastTimeMs = now;
  };

  const handlePointerUp = (e: React.PointerEvent<SVGSVGElement>) => {
    const session = dragRef.current;
    dragRef.current = null;
    setActiveMode('none');
    safeReleasePointerCapture(e.currentTarget, e.pointerId);
    if (!session) return;
    if (session.mode === 'scratch') {
      store.endScrub(deck.id, deck.slipMode);
    } else {
      store.nudgeJogPitchBend(deck.id, 0);
    }
  };

  const camelot = getDeckDisplayCamelot(deck);
  const totalPitchPct = deck.pitchPctSw + deck.pitchBendDeltaPct;

  return (
    <div className="jog-platter-wrap">
      <svg
        width={size}
        height={size}
        viewBox={`0 0 ${size} ${size}`}
        className={`jog-platter-svg ${isPlaying ? 'is-playing' : ''}`}
        role="slider"
        aria-label={`Deck ${deck.id} Jog Platter (Center: Vinyl Scratch, Outer Rim: Pitch Nudge)`}
        aria-valuenow={Math.round(platterDeg)}
        aria-valuemin={0}
        aria-valuemax={360}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
      >
        <defs>
          <radialGradient id={dishGradId} cx="50%" cy="42%" r="60%">
            <stop offset="0%" stopColor="var(--surface-control)" />
            <stop offset="68%" stopColor="var(--surface-panel)" />
            <stop offset="100%" stopColor="var(--surface-void)" />
          </radialGradient>
        </defs>

        {/* Outer Jog Pitch-Nudge Bezel */}
        <circle
          cx={cx}
          cy={cy}
          r={outerR}
          fill="var(--surface-void)"
          stroke={
            activeMode === 'bend'
              ? 'var(--accent-sync)'
              : isPlaying
                ? 'var(--border-strong)'
                : 'var(--border-hairline)'
          }
          strokeWidth="2"
        />

        {/* 24 Outer Strobe Ticks (360-degree pitch rim) */}
        {Array.from({ length: 24 }, (_, i) => {
          const a = ((i * 15 - 90) * Math.PI) / 180;
          const r0 = outerR - 2.5;
          const r1 = i % 6 === 0 ? outerR - 7.5 : outerR - 5.2;
          return (
            <line
              key={i}
              x1={cx + Math.cos(a) * r0}
              y1={cy + Math.sin(a) * r0}
              x2={cx + Math.cos(a) * r1}
              y2={cy + Math.sin(a) * r1}
              stroke={i % 6 === 0 ? 'var(--ink-secondary)' : 'var(--ink-muted)'}
              strokeWidth={i % 6 === 0 ? '1.4' : '0.8'}
            />
          );
        })}

        {/* Glowing Beat-Phase Rim Arc */}
        <circle
          cx={cx}
          cy={cy}
          r={phaseRimR}
          fill="none"
          stroke="var(--surface-panel)"
          strokeWidth="2.5"
        />
        {deck.track && (
          <path
            d={describePhaseArc(cx, cy, phaseRimR, isPlaying ? beatFracDeg : 18)}
            fill="none"
            stroke={
              activeMode === 'bend'
                ? 'var(--accent-sync)'
                : isPlaying
                  ? 'var(--accent-play)'
                  : 'var(--accent-cue)'
            }
            strokeWidth="2.5"
            strokeLinecap="round"
          />
        )}

        {/* Recessed Anodized Vinyl Platter Dish */}
        <circle
          cx={cx}
          cy={cy}
          r={platterR}
          fill={`url(#${dishGradId})`}
          stroke={
            activeMode === 'scratch'
              ? 'var(--accent-cue)'
              : isPlaying
                ? 'var(--accent-play)'
                : 'var(--border-control)'
          }
          strokeWidth="1.4"
        />

        {/* Concentric Vinyl Grooves */}
        {[8, 16, 24].map((inset) =>
          platterR - inset > centerR + 4 ? (
            <circle
              key={inset}
              cx={cx}
              cy={cy}
              r={platterR - inset}
              fill="none"
              stroke="oklch(1 0 0 / 0.04)"
              strokeWidth="0.9"
            />
          ) : null,
        )}

        {/* Slip Ghost Needle */}
        {(deck.slipMode || deck.censorActive || deck.slipRollActive) && (
          <line
            x1={cx}
            y1={cy}
            x2={sx2}
            y2={sy2}
            stroke="var(--accent-slip)"
            strokeWidth="1.5"
            strokeDasharray="2 2"
          />
        )}

        {/* Rotating Position Needle */}
        <line
          x1={mx1}
          y1={my1}
          x2={mx2}
          y2={my2}
          stroke={isPlaying ? 'var(--accent-cue)' : 'var(--ink-primary)'}
          strokeWidth="2.8"
          strokeLinecap="round"
        />

        {/* Center OLED Telemetry Hub */}
        <circle
          cx={cx}
          cy={cy}
          r={centerR}
          fill="var(--surface-void)"
          stroke="var(--border-strong)"
          strokeWidth="1.2"
        />
        <text
          x={cx}
          y={cy - 8}
          textAnchor="middle"
          fontSize="12"
          fontWeight="700"
          fontFamily="var(--font-mono)"
          fill={isPlaying ? 'var(--accent-play-ink)' : 'var(--ink-primary)'}
        >
          {deck.track ? camelot : '--'}
        </text>
        <text
          x={cx}
          y={cy + 5}
          textAnchor="middle"
          fontSize="11"
          fontWeight="700"
          fontFamily="var(--font-mono)"
          fill={
            activeMode === 'bend'
              ? 'var(--accent-sync-ink)'
              : 'var(--ink-secondary)'
          }
        >
          {`${totalPitchPct >= 0 ? '+' : ''}${totalPitchPct.toFixed(1)}%`}
        </text>
        <text
          x={cx}
          y={cy + 18}
          textAnchor="middle"
          fontSize="11"
          fontWeight="400"
          fontFamily="var(--font-mono)"
          fill="var(--ink-muted)"
        >
          {deck.track ? `${String(barNum).padStart(2, '0')}.${beatInBar}` : `${bpm.toFixed(0)}`}
        </text>
      </svg>
    </div>
  );
};
