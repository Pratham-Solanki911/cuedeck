import React, { useEffect, useId, useRef, useState } from 'react';
import { safeReleasePointerCapture, safeSetPointerCapture } from '../utils/pointerCapture';

interface RotaryKnobProps {
  label: string;
  value: number;
  min: number;
  max: number;
  defaultValue?: number;
  unit?: string;
  bipolar?: boolean;
  size?: number;
  formatValue?: (val: number) => string;
  onChange: (nextVal: number) => void;
  killActive?: boolean;
  onToggleKill?: () => void;
  manualOverride?: boolean;
  compact?: boolean;
  accentColor?: string;
}

function polarToCartesian(cx: number, cy: number, radius: number, angleDeg: number) {
  const rad = ((angleDeg - 90) * Math.PI) / 180;
  return {
    x: cx + radius * Math.cos(rad),
    y: cy + radius * Math.sin(rad),
  };
}

function describeArc(cx: number, cy: number, radius: number, startDeg: number, endDeg: number): string {
  const a0 = Math.min(startDeg, endDeg);
  const a1 = Math.max(startDeg, endDeg);
  if (a1 - a0 < 0.5) return '';
  const start = polarToCartesian(cx, cy, radius, a0);
  const end = polarToCartesian(cx, cy, radius, a1);
  const largeArc = a1 - a0 > 180 ? 1 : 0;
  return `M ${start.x.toFixed(2)} ${start.y.toFixed(2)} A ${radius.toFixed(2)} ${radius.toFixed(2)} 0 ${largeArc} 1 ${end.x.toFixed(2)} ${end.y.toFixed(2)}`;
}

const DIAL_TICKS = [-135, -108, -81, -54, -27, 0, 27, 54, 81, 108, 135];

export const RotaryKnob: React.FC<RotaryKnobProps> = ({
  label,
  value,
  min,
  max,
  defaultValue = 0,
  unit = 'dB',
  bipolar = true,
  size = 40,
  formatValue,
  onChange,
  killActive,
  onToggleKill,
  manualOverride = false,
  compact = false,
  accentColor = 'var(--accent-cue)',
}) => {
  const rawGradId = useId();
  const gradId = `knob-cap-${rawGradId.replace(/[^a-zA-Z0-9_-]/g, '')}`;
  const knobRef = useRef<HTMLDivElement | null>(null);
  const dragStartRef = useRef<{ y: number; startVal: number } | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const clamped = Math.max(min, Math.min(max, value));
  const latestRef = useRef({ clamped, min, max, onChange });
  latestRef.current = { clamped, min, max, onChange };

  useEffect(() => {
    const el = knobRef.current;
    if (!el) return;
    const onNativeWheel = (e: WheelEvent) => {
      e.preventDefault();
      const { clamped: cur, min: lo, max: hi, onChange: cb } = latestRef.current;
      const step = ((hi - lo) / 90) * (e.deltaY < 0 ? 1 : -1);
      const next = Math.max(lo, Math.min(hi, cur + step));
      cb(Number(next.toFixed(2)));
    };
    el.addEventListener('wheel', onNativeWheel, { passive: false });
    return () => {
      el.removeEventListener('wheel', onNativeWheel);
    };
  }, []);

  const norm = (clamped - min) / Math.max(0.0001, max - min);
  const defaultNorm = (defaultValue - min) / Math.max(0.0001, max - min);
  const angleDeg = -135 + norm * 270;
  const zeroAngleDeg = -135 + defaultNorm * 270;

  const cx = size / 2;
  const cy = size / 2;
  const tickOuterR = size / 2 - 0.5;
  const tickInnerR = size / 2 - 3.2;
  const arcR = size / 2 - 5.2;
  const capR = Math.max(6, size / 2 - 8.2);
  const pointerEnd = polarToCartesian(cx, cy, Math.max(3, capR - 1.5), angleDeg);
  const pointerStart = polarToCartesian(cx, cy, Math.max(1.5, capR * 0.22), angleDeg);

  const trackArc = describeArc(cx, cy, arcR, -135, 135);
  const activeArc = bipolar
    ? describeArc(cx, cy, arcR, zeroAngleDeg, angleDeg)
    : describeArc(cx, cy, arcR, -135, angleDeg);

  const displayStr = formatValue
    ? formatValue(clamped)
    : `${clamped >= 0 && bipolar ? '+' : ''}${clamped.toFixed(1)} ${unit}`.trim();

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.altKey) {
      e.preventDefault();
      onChange(defaultValue);
      return;
    }
    safeSetPointerCapture(e.currentTarget, e.pointerId);
    dragStartRef.current = { y: e.clientY, startVal: clamped };
    setIsDragging(true);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragStartRef.current) return;
    const dy = dragStartRef.current.y - e.clientY;
    const span = max - min;
    const sensitivity = e.shiftKey ? 320 : 120;
    const next = Math.max(
      min,
      Math.min(max, dragStartRef.current.startVal + (dy / sensitivity) * span),
    );
    onChange(Number(next.toFixed(2)));
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (dragStartRef.current) {
      dragStartRef.current = null;
      setIsDragging(false);
      safeReleasePointerCapture(e.currentTarget, e.pointerId);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const step = (max - min) / 40;
    if (e.key === 'ArrowUp' || e.key === 'ArrowRight') {
      e.preventDefault();
      onChange(Math.min(max, Number((clamped + step).toFixed(2))));
    } else if (e.key === 'ArrowDown' || e.key === 'ArrowLeft') {
      e.preventDefault();
      onChange(Math.max(min, Number((clamped - step).toFixed(2))));
    } else if (e.key === 'Home') {
      e.preventDefault();
      onChange(defaultValue);
    }
  };

  const strokeCol = killActive
    ? 'var(--alert-clip)'
    : manualOverride
      ? 'var(--accent-cue)'
      : accentColor;

  return (
    <div className={`knob-unit ${compact ? 'is-compact' : ''}`}>
      <div
        ref={knobRef}
        className="rotary-knob-wrap"
        role="slider"
        tabIndex={0}
        aria-label={label}
        aria-valuemin={min}
        aria-valuemax={max}
        aria-valuenow={clamped}
        aria-valuetext={`${displayStr}${manualOverride ? ' (Manual Override)' : ''}`}
        title={`${label}: ${displayStr}${manualOverride ? ' — Manual Override Latched' : ''} (Double-Click or Alt+Click to reset)`}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onDoubleClick={() => onChange(defaultValue)}
        onKeyDown={handleKeyDown}
      >
        <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} aria-hidden="true">
          <defs>
            <radialGradient id={gradId} cx="35%" cy="30%" r="70%">
              <stop offset="0%" stopColor="var(--surface-elevated)" />
              <stop offset="100%" stopColor="var(--surface-void)" />
            </radialGradient>
          </defs>

          {/* 11-Tick Radial Dial Ring + 12-o'clock Center Detent */}
          {DIAL_TICKS.map((deg) => {
            const p0 = polarToCartesian(cx, cy, tickInnerR, deg);
            const p1 = polarToCartesian(cx, cy, tickOuterR, deg);
            const isCenter = deg === 0;
            return (
              <line
                key={deg}
                x1={p0.x}
                y1={p0.y}
                x2={p1.x}
                y2={p1.y}
                stroke={isCenter ? 'var(--ink-secondary)' : 'var(--ink-muted)'}
                strokeWidth={isCenter ? '1.4' : '0.9'}
                strokeLinecap="round"
              />
            );
          })}

          {manualOverride && (
            <circle
              cx={cx}
              cy={cy}
              r={arcR + 1.5}
              fill="none"
              stroke="var(--accent-cue)"
              strokeWidth="1.2"
              strokeDasharray="2 2"
            />
          )}

          {/* Recessed Arc Track */}
          <path
            d={trackArc}
            fill="none"
            stroke="var(--surface-void)"
            strokeWidth="2.4"
            strokeLinecap="round"
          />

          {/* Active Value Arc */}
          {activeArc && (
            <path
              d={activeArc}
              fill="none"
              stroke={strokeCol}
              strokeWidth="2.4"
              strokeLinecap="round"
            />
          )}

          {/* Brushed Metallic Machined Cap */}
          <circle
            cx={cx}
            cy={cy}
            r={capR}
            fill={`url(#${gradId})`}
            stroke={killActive ? 'var(--alert-clip)' : 'var(--border-strong)'}
            strokeWidth="1.1"
          />
          <circle
            cx={cx}
            cy={cy}
            r={Math.max(2, capR - 1.5)}
            fill="none"
            stroke="oklch(1 0 0 / 0.08)"
            strokeWidth="0.7"
          />

          {/* Luminous Pointer Indicator */}
          <line
            x1={pointerStart.x}
            y1={pointerStart.y}
            x2={pointerEnd.x}
            y2={pointerEnd.y}
            stroke={killActive ? 'var(--alert-clip)' : 'var(--ink-primary)'}
            strokeWidth="2"
            strokeLinecap="round"
          />
        </svg>

        {isDragging && (
          <span className="knob-drag-tooltip telemetry-num">{displayStr}</span>
        )}
      </div>

      {onToggleKill ? (
        <button
          type="button"
          className={`eq-kill-pill ${killActive ? 'is-killed' : ''}`}
          aria-pressed={killActive}
          aria-label={`${label} Kill`}
          title={`Toggle ${label} EQ Kill`}
          onClick={onToggleKill}
        >
          {label}
        </button>
      ) : (
        <span className="rotary-label">{label}</span>
      )}
    </div>
  );
};
