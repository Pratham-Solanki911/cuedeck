import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  BoothEngineState,
  BoothStore,
  buildDefaultGhostCurvePoints,
} from '../engine/boothStore';
import { engineBridge } from '../bridge/engineClient';
import { GhostCurvePoint, SetArchitectPlan, TrackMetadata, TrackMipmapPyramid } from '../bridge/types';
import { safeReleasePointerCapture, safeSetPointerCapture } from '../utils/pointerCapture';
import { PauseGlyph, PlayGlyph } from './Icons';
import { StudioSelect } from './StudioSelect';
import {
  ActiveOverdubRibbons,
  OverdubBandmateTray,
  OverdubRegionRange,
} from './OverdubBandmateTray';

interface TimelineViewProps {
  isActive?: boolean;
  state: BoothEngineState;
  store: BoothStore;
  tracks?: TrackMetadata[];
  pyramids?: Record<string, TrackMipmapPyramid>;
}

interface LaneControlFlags {
  solo: boolean;
  mute: boolean;
  aiLock: boolean;
  expanded: boolean;
}

type TransitionPresetId = 'bass_swap' | 'equal_power' | 'dub_wash' | 'smooth_blend';

export const MAIN_LANE_HEIGHT = 92;
export const MAIN_CURVE_Y_TOP = 32;
export const MAIN_CURVE_Y_BOTTOM = 79;
export const SUB_LANE_HEIGHT = 52;
export const SUB_CURVE_Y_TOP = 8;
export const SUB_CURVE_Y_BOTTOM = 44;

export function curveNormToSvgY(norm: number, yTop: number, yBottom: number): number {
  const clamped = Math.max(0, Math.min(1, norm));
  return yBottom - clamped * (yBottom - yTop);
}

export function svgYToCurveNorm(svgY: number, yTop: number, yBottom: number): number {
  const span = Math.max(1, yBottom - yTop);
  return Math.max(0, Math.min(1, (yBottom - svgY) / span));
}

function computeDryRunPeakDbtp(points: GhostCurvePoint[]): number {
  let maxSumAmp = 0.891;
  for (const pt of points) {
    const lowGainA = Math.pow(10, pt.deckALowDb / 20);
    const lowGainB = Math.pow(10, pt.deckBLowDb / 20);
    const bassSum = pt.deckAFader * lowGainA * 0.48 + pt.deckBFader * lowGainB * 0.48;
    const midHighRms = Math.hypot(pt.deckAFader * 0.44, pt.deckBFader * 0.44);
    const totalLinear = (bassSum + midHighRms) * 0.94;
    if (totalLinear > maxSumAmp) {
      maxSumAmp = totalLinear;
    }
  }
  return Number((20 * Math.log10(Math.max(0.01, maxSumAmp))).toFixed(2));
}

function buildPresetCurvePoints(preset: TransitionPresetId): GhostCurvePoint[] {
  switch (preset) {
    case 'equal_power':
      return [
        { t: 0.0, deckAFader: 1.0, deckBFader: 0.0, deckALowDb: 0.0, deckBLowDb: 0.0 },
        { t: 0.25, deckAFader: 0.92, deckBFader: 0.38, deckALowDb: -1.5, deckBLowDb: -3.0 },
        { t: 0.5, deckAFader: 0.71, deckBFader: 0.71, deckALowDb: -3.0, deckBLowDb: -3.0 },
        { t: 0.75, deckAFader: 0.38, deckBFader: 0.92, deckALowDb: -6.0, deckBLowDb: -1.0 },
        { t: 1.0, deckAFader: 0.0, deckBFader: 1.0, deckALowDb: -12.0, deckBLowDb: 0.0 },
      ];
    case 'dub_wash':
      return [
        { t: 0.0, deckAFader: 1.0, deckBFader: 0.0, deckALowDb: 0.0, deckBLowDb: -20.0 },
        { t: 0.3, deckAFader: 0.85, deckBFader: 0.55, deckALowDb: -8.0, deckBLowDb: -10.0 },
        { t: 0.6, deckAFader: 0.42, deckBFader: 0.9, deckALowDb: -24.0, deckBLowDb: 0.0 },
        { t: 0.85, deckAFader: 0.15, deckBFader: 1.0, deckALowDb: -26.0, deckBLowDb: 0.0 },
        { t: 1.0, deckAFader: 0.0, deckBFader: 1.0, deckALowDb: -26.0, deckBLowDb: 0.0 },
      ];
    case 'smooth_blend':
      return [
        { t: 0.0, deckAFader: 1.0, deckBFader: 0.0, deckALowDb: 0.0, deckBLowDb: -14.0 },
        { t: 0.25, deckAFader: 0.95, deckBFader: 0.5, deckALowDb: -2.0, deckBLowDb: -10.0 },
        { t: 0.5, deckAFader: 0.84, deckBFader: 0.84, deckALowDb: -8.0, deckBLowDb: -4.0 },
        { t: 0.75, deckAFader: 0.48, deckBFader: 0.96, deckALowDb: -16.0, deckBLowDb: 0.0 },
        { t: 1.0, deckAFader: 0.0, deckBFader: 1.0, deckALowDb: -26.0, deckBLowDb: 0.0 },
      ];
    default:
      return buildDefaultGhostCurvePoints();
  }
}

function sampleTrackAmpAt(
  track: TrackMetadata | null | undefined,
  pyramid: TrackMipmapPyramid | undefined,
  u: number,
): number {
  const clampedU = Math.max(0, Math.min(1, u));
  const lvl = pyramid?.levels[32768] ?? pyramid?.levels[4096];
  const f32 = lvl ? new Float32Array(lvl.buffer) : null;
  const isNative = pyramid?.source === 'native-napi';
  const micro = track?.microWaveform ?? [];

  if (f32 && lvl && lvl.texelCount > 0) {
    const ti = Math.min(lvl.texelCount - 1, Math.floor(clampedU * lvl.texelCount));
    const base = ti * 6;
    if (isNative) {
      return Math.max(0.1, Math.min(1, (f32[base + 5] ?? 0.35) * 1.3));
    }
    return Math.max(
      0.1,
      Math.min(1, Math.max(Math.abs(f32[base] ?? 0), Math.abs(f32[base + 1] ?? 0))),
    );
  }
  if (micro.length >= 3) {
    const col = Math.min(39, Math.floor(clampedU * 40));
    return Math.max(0.1, Math.max(micro[col * 3] ?? 0.3, micro[col * 3 + 1] ?? 0.3));
  }
  return 0.35;
}

function buildMirroredWavePolygon(
  track: TrackMetadata | null | undefined,
  pyramid: TrackMipmapPyramid | undefined,
  x0: number,
  width: number,
  centerY: number,
  maxAmpPx: number,
  slices = 120,
): string {
  const tops: string[] = [];
  const bottoms: string[] = [];

  for (let i = 0; i <= slices; i++) {
    const u = i / slices;
    const x = x0 + u * width;
    const amp = sampleTrackAmpAt(track, pyramid, u);
    const h = amp * maxAmpPx;
    tops.push(`${x.toFixed(1)},${(centerY - h).toFixed(1)}`);
    bottoms.unshift(`${x.toFixed(1)},${(centerY + h).toFixed(1)}`);
  }

  return [...tops, ...bottoms].join(' ');
}

function buildSummedMixdownPolygon(
  trackA: TrackMetadata | null | undefined,
  pyrA: TrackMipmapPyramid | undefined,
  trackB: TrackMetadata | null | undefined,
  pyrB: TrackMipmapPyramid | undefined,
  points: GhostCurvePoint[],
  timelineW: number,
  overlapX0: number,
  overlapX1: number,
  centerY: number,
  maxAmpPx: number,
  slices = 140,
): string {
  const tops: string[] = [];
  const bottoms: string[] = [];

  for (let i = 0; i <= slices; i++) {
    const u = i / slices;
    const x = u * timelineW;
    let gainA = x <= overlapX1 ? 1 : 0;
    let gainB = x >= overlapX0 ? 1 : 0;
    if (x >= overlapX0 && x <= overlapX1) {
      const t = (x - overlapX0) / Math.max(1, overlapX1 - overlapX0);
      const segIdx = points.findIndex(
        (p, idx) => idx < points.length - 1 && t >= p.t && t <= points[idx + 1].t,
      );
      if (segIdx >= 0) {
        const p0 = points[segIdx];
        const p1 = points[segIdx + 1];
        const frac = (t - p0.t) / Math.max(0.001, p1.t - p0.t);
        gainA = p0.deckAFader + (p1.deckAFader - p0.deckAFader) * frac;
        gainB = p0.deckBFader + (p1.deckBFader - p0.deckBFader) * frac;
      }
    }
    const ampA = x <= overlapX1 ? sampleTrackAmpAt(trackA, pyrA, x / Math.max(1, overlapX1)) : 0;
    const ampB =
      x >= overlapX0
        ? sampleTrackAmpAt(trackB, pyrB, (x - overlapX0) / Math.max(1, timelineW - overlapX0))
        : 0;
    const summed = Math.min(1, Math.hypot(ampA * gainA, ampB * gainB));
    const h = Math.max(2, summed * maxAmpPx);
    tops.push(`${x.toFixed(1)},${(centerY - h).toFixed(1)}`);
    bottoms.unshift(`${x.toFixed(1)},${(centerY + h).toFixed(1)}`);
  }

  return [...tops, ...bottoms].join(' ');
}

const TimelineViewInner: React.FC<TimelineViewProps> = ({
  state,
  store,
  tracks = [],
  pyramids = {},
}) => {
  const [snapBars, setSnapBars] = useState<'1 Beat' | '1 Bar' | '4 Bars'>('1 Bar');
  const [auditionBar, setAuditionBar] = useState<number>(9);
  const [auditionBalance, setAuditionBalance] = useState<number>(0);
  const [activePreset, setActivePreset] = useState<TransitionPresetId>('bass_swap');
  const [overlapBars, setOverlapBars] = useState<8 | 16 | 32>(16);
  const [curveTensionPct, setCurveTensionPct] = useState<number>(52);
  const [bassSwapBar, setBassSwapBar] = useState<13 | 17 | 21>(17);
  const [setPlan, setSetPlan] = useState<SetArchitectPlan | null>(null);
  const [activeTransitionIdx, setActiveTransitionIdx] = useState<number>(0);
  const [trackAId, setTrackAId] = useState<string>(
    state.decks.A.track?.id ?? tracks[0]?.id ?? 'track1',
  );
  const [trackBId, setTrackBId] = useState<string>(
    state.decks.B.track?.id ?? tracks[1]?.id ?? 'track2',
  );
  const [exportStatus, setExportStatus] = useState<string | null>(null);
  const [exportStatusTitle, setExportStatusTitle] = useState<string | null>(null);
  const [exporting, setExporting] = useState(false);
  const [overdubOpen, setOverdubOpen] = useState(false);
  const [overdubDeck, setOverdubDeck] = useState<'A' | 'B'>('A');
  const [overdubRegion, setOverdubRegion] = useState<OverdubRegionRange>({
    startSec: 8,
    endSec: 24,
  });
  const [undoStack, setUndoStack] = useState<GhostCurvePoint[][]>([]);
  const [redoStack, setRedoStack] = useState<GhostCurvePoint[][]>([]);
  const queueScrollRef = useRef<HTMLDivElement | null>(null);

  const [laneA, setLaneA] = useState<LaneControlFlags>({
    solo: false,
    mute: false,
    aiLock: false,
    expanded: true,
  });
  const [laneB, setLaneB] = useState<LaneControlFlags>({
    solo: false,
    mute: false,
    aiLock: false,
    expanded: true,
  });

  const dragNodeRef = useRef<{
    deck: 'A' | 'B';
    target: 'fader' | 'lowEq';
    idx: number;
  } | null>(null);

  useEffect(() => {
    if (state.decks.A.track?.id) setTrackAId(state.decks.A.track.id);
    if (state.decks.B.track?.id) setTrackBId(state.decks.B.track.id);
  }, [state.decks.A.track?.id, state.decks.B.track?.id]);

  useEffect(() => {
    if (!state.timelinePlaying) return;
    const timer = window.setInterval(() => {
      setAuditionBar((b) => (b >= 32 ? 1 : Number((b + 0.25).toFixed(2))));
    }, 120);
    return () => window.clearInterval(timer);
  }, [state.timelinePlaying]);

  const points = state.ghostTransition.points;
  const dryRunPeakDbtp = useMemo(() => computeDryRunPeakDbtp(points), [points]);
  const clipSafe = dryRunPeakDbtp <= -0.3;

  const commitCurveEdit = (nextPoints: GhostCurvePoint[]) => {
    setUndoStack((prev) => [...prev.slice(-15), points]);
    setRedoStack([]);
    store.setGhostCurvePoints(nextPoints);
  };

  const applyPreset = (preset: TransitionPresetId) => {
    setActivePreset(preset);
    commitCurveEdit(buildPresetCurvePoints(preset));
    if (preset === 'dub_wash') {
      store.setDeckMixerParam('A', 'dubEchoSend', 0.45);
    }
  };

  const handleUndo = () => {
    if (undoStack.length === 0) return;
    const prev = undoStack[undoStack.length - 1];
    setUndoStack((s) => s.slice(0, -1));
    setRedoStack((r) => [...r, points]);
    store.setGhostCurvePoints(prev);
  };

  const handleRedo = () => {
    if (redoStack.length === 0) return;
    const next = redoStack[redoStack.length - 1];
    setRedoStack((r) => r.slice(0, -1));
    setUndoStack((s) => [...s, points]);
    store.setGhostCurvePoints(next);
  };

  const handleAuditionToggle = () => {
    const willPlay = !state.timelinePlaying;
    store.toggleTimelinePlay();

    const tA = tracks.find((t) => t.id === trackAId) ?? state.decks.A.track;
    const tB = tracks.find((t) => t.id === trackBId) ?? state.decks.B.track;

    if (willPlay) {
      if (tA && state.decks.A.track?.id !== tA.id) {
        store.loadTrackToDeck('A', tA, true);
      }
      if (tB && state.decks.B.track?.id !== tB.id) {
        store.loadTrackToDeck('B', tB, true);
      }
      if (tA) {
        const startA = Math.max(0, Math.round(tA.totalSamples * 0.72));
        store.seekOverviewNeedleDrop('A', startA, true);
      }
      store.seekOverviewNeedleDrop('B', 0, true);
      if (state.decks.A.transportState !== 'PLAYING_LATCHED') {
        store.pressPlayPause('A', true);
      }
      if (state.decks.B.transportState !== 'PLAYING_LATCHED') {
        store.pressPlayPause('B', true);
      }
      store.stageGhostTransition({
        sourceDeck: 'A',
        targetDeck: 'B',
        durationBeats: state.ghostTransition.durationBeats,
        headline: 'Arrange Transition Audition',
      });
      store.approveGhostTransition();
    } else {
      if (state.decks.A.transportState === 'PLAYING_LATCHED') {
        store.pressPlayPause('A', true);
      }
      if (state.decks.B.transportState === 'PLAYING_LATCHED') {
        store.pressPlayPause('B', true);
      }
      store.abortGhostTransition();
    }
  };

  const handleExportWav = async () => {
    setExporting(true);
    setExportStatus('Rendering stereo WAV mixdown...');
    try {
      const res = await engineBridge.exportArrangeMix({
        trackAId,
        trackBId,
        durationBeats: state.ghostTransition.durationBeats,
        points,
      });
      if (res.ok && res.filePath) {
        setExportStatus(`Exported ${res.durationSec ?? 0}s WAV -> ${res.filePath}`);
      } else {
        setExportStatus(res.error ?? 'Export cancelled');
      }
    } catch (err) {
      setExportStatus(err instanceof Error ? err.message : 'Export failed');
    } finally {
      setExporting(false);
    }
  };

  const TIMELINE_W = 960;
  const OVERLAP_X0 = 240; // Bar 9
  const OVERLAP_X1 = 720; // Bar 25
  const playheadX = ((auditionBar - 1) / 31) * TIMELINE_W;

  const handleLanePointerMove = (
    e: React.PointerEvent<SVGSVGElement>,
    laneHeight: number,
    yTop: number,
    yBottom: number,
  ) => {
    const activeDrag = dragNodeRef.current;
    if (!activeDrag) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const normX = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const svgY = ((e.clientY - rect.top) / Math.max(1, rect.height)) * laneHeight;
    const normY = svgYToCurveNorm(svgY, yTop, yBottom);
    const svgX = normX * TIMELINE_W;

    const rawT = Math.max(0, Math.min(1, (svgX - OVERLAP_X0) / (OVERLAP_X1 - OVERLAP_X0)));
    const idx = activeDrag.idx;
    const minT = idx === 0 ? 0 : points[idx - 1].t + 0.04;
    const maxT = idx === points.length - 1 ? 1 : points[idx + 1].t - 0.04;
    const clampedT =
      idx === 0 ? 0 : idx === points.length - 1 ? 1 : Math.max(minT, Math.min(maxT, rawT));

    const nextPts = points.map((p, i) => {
      if (i !== idx) return p;
      if (activeDrag.deck === 'A' && !laneA.aiLock) {
        return activeDrag.target === 'fader'
          ? { ...p, t: Number(clampedT.toFixed(2)), deckAFader: Number(normY.toFixed(2)) }
          : { ...p, t: Number(clampedT.toFixed(2)), deckALowDb: Number((-26 + normY * 26).toFixed(1)) };
      }
      if (activeDrag.deck === 'B' && !laneB.aiLock) {
        return activeDrag.target === 'fader'
          ? { ...p, t: Number(clampedT.toFixed(2)), deckBFader: Number(normY.toFixed(2)) }
          : { ...p, t: Number(clampedT.toFixed(2)), deckBLowDb: Number((-26 + normY * 26).toFixed(1)) };
      }
      return p;
    });
    store.setGhostCurvePoints(nextPts);
  };

  const buildCurvePath = (
    extractor: (p: GhostCurvePoint) => number,
    yTop: number,
    yBottom: number,
    leadVal: number,
    trailVal: number,
  ): string => {
    const yFor = (norm: number) => curveNormToSvgY(norm, yTop, yBottom);
    const coords = points.map((p) => ({
      x: OVERLAP_X0 + p.t * (OVERLAP_X1 - OVERLAP_X0),
      y: yFor(extractor(p)),
    }));
    if (coords.length === 0) return '';
    let d = `M 0 ${yFor(leadVal)} L ${coords[0].x.toFixed(1)} ${coords[0].y.toFixed(1)}`;
    for (let i = 0; i < coords.length - 1; i++) {
      const c0 = coords[i];
      const c1 = coords[i + 1];
      const midX = ((c0.x + c1.x) * 0.5).toFixed(1);
      d += ` C ${midX} ${c0.y.toFixed(1)}, ${midX} ${c1.y.toFixed(1)}, ${c1.x.toFixed(1)} ${c1.y.toFixed(1)}`;
    }
    d += ` L ${TIMELINE_W} ${yFor(trailVal)}`;
    return d;
  };

  const trackA = tracks.find((t) => t.id === trackAId) ?? state.decks.A.track;
  const trackB = tracks.find((t) => t.id === trackBId) ?? state.decks.B.track;
  const trackOptions = tracks.map((t) => ({
    value: t.id,
    label: t.title,
    hint: `${t.bpm.toFixed(0)} · ${t.camelotKey}`,
  }));

  const wavePolyA = useMemo(
    () => buildMirroredWavePolygon(trackA, trackA ? pyramids[trackA.id] : undefined, 0, OVERLAP_X1, 55, 25),
    [OVERLAP_X1, pyramids, trackA],
  );
  const wavePolyB = useMemo(
    () =>
      buildMirroredWavePolygon(
        trackB,
        trackB ? pyramids[trackB.id] : undefined,
        OVERLAP_X0,
        TIMELINE_W - OVERLAP_X0,
        55,
        25,
      ),
    [OVERLAP_X0, TIMELINE_W, pyramids, trackB],
  );

  const applyTensionCurve = (tensionPct: number, swapBar: 13 | 17 | 21) => {
    setCurveTensionPct(tensionPct);
    setBassSwapBar(swapBar);
    const swapT = Number(Math.max(0.2, Math.min(0.8, (swapBar - 9) / 16)).toFixed(2));
    const midLift = Number((0.45 + (tensionPct / 100) * 0.45).toFixed(2));
    commitCurveEdit([
      { t: 0.0, deckAFader: 1.0, deckBFader: 0.0, deckALowDb: 0.0, deckBLowDb: -26.0 },
      { t: Number((swapT * 0.5).toFixed(2)), deckAFader: 0.94, deckBFader: midLift * 0.65, deckALowDb: 0.0, deckBLowDb: -16.0 },
      { t: swapT, deckAFader: midLift, deckBFader: midLift, deckALowDb: -14.0, deckBLowDb: -2.0 },
      { t: Number(Math.min(0.95, swapT + 0.22).toFixed(2)), deckAFader: 0.35, deckBFader: 0.96, deckALowDb: -26.0, deckBLowDb: 0.0 },
      { t: 1.0, deckAFader: 0.0, deckBFader: 1.0, deckALowDb: -26.0, deckBLowDb: 0.0 },
    ]);
  };

  // Summed Master Mixdown Energy Curve + Dual-Deck Mirrored Silhouette across Bars 1..32
  const summedWavePoly = useMemo(
    () =>
      buildSummedMixdownPolygon(
        trackA,
        trackA ? pyramids[trackA.id] : undefined,
        trackB,
        trackB ? pyramids[trackB.id] : undefined,
        points,
        TIMELINE_W,
        OVERLAP_X0,
        OVERLAP_X1,
        36,
        24,
      ),
    [OVERLAP_X0, OVERLAP_X1, TIMELINE_W, points, pyramids, trackA, trackB],
  );

  const summedMixdownPoly = useMemo(() => {
    const pts: string[] = [`0,58`];
    const steps = 64;
    for (let i = 0; i <= steps; i++) {
      const u = i / steps;
      const x = u * TIMELINE_W;
      let gainA = x <= OVERLAP_X1 ? 1 : 0;
      let gainB = x >= OVERLAP_X0 ? 1 : 0;
      if (x >= OVERLAP_X0 && x <= OVERLAP_X1) {
        const t = (x - OVERLAP_X0) / (OVERLAP_X1 - OVERLAP_X0);
        const seg = points.find((_, idx) => idx < points.length - 1 && t >= points[idx].t && t <= points[idx + 1].t);
        if (seg) {
          gainA = seg.deckAFader;
          gainB = seg.deckBFader;
        }
      }
      const rms = Math.min(1, Math.hypot(gainA * 0.72, gainB * 0.72));
      const y = 56 - rms * 42;
      pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
    }
    pts.push(`${TIMELINE_W},58`);
    return pts.join(' ');
  }, [OVERLAP_X0, OVERLAP_X1, TIMELINE_W, points]);

  const applyArchitectTransition = (plan: SetArchitectPlan, idx: number) => {
    const tr = plan.transitions[idx];
    if (!tr) return;
    setActiveTransitionIdx(idx);
    setTrackAId(tr.fromTrackId);
    setTrackBId(tr.toTrackId);
    setOverlapBars((tr.overlapBars >= 24 ? 32 : tr.overlapBars <= 10 ? 8 : 16) as 8 | 16 | 32);
    commitCurveEdit(tr.points);
    const tA = tracks.find((t) => t.id === tr.fromTrackId);
    const tB = tracks.find((t) => t.id === tr.toTrackId);
    if (tA) store.loadTrackToDeck('A', tA, true);
    if (tB) store.loadTrackToDeck('B', tB, true);
    if (tr.recommendAutoCarve) {
      store.setAutoCarve(true, 3.5, 4.0);
    }
    setExportStatus(
      `Bar ${tr.recommendedOutBar} -> ${tr.recommendedInBar} · ${tr.harmonicScore}% · ${
        tr.recommendAutoCarve ? 'Auto-Carve' : 'Clash-Free'
      }`,
    );
    setExportStatusTitle(tr.rationale);
  };

  const handleAiArchitectSet = async () => {
    const plan = await engineBridge.architectSet(tracks, overlapBars);
    setSetPlan(plan);
    setExportStatus(`${plan.transitions.length} transitions · Avg ${plan.averageHarmonicScore}%`);
    setExportStatusTitle(plan.summary);
    if (plan.transitions.length > 0) {
      applyArchitectTransition(plan, 0);
    }
  };

  return (
    <main className="view-container-1600" aria-label="Arrange Transition Studio">
      {/* Clean DAW Toolbar */}
      <div className="arrange-toolbar">
        <div className="hud-left">
          <button
            type="button"
            className="hw-btn is-ghost-active"
            onClick={() => void handleAiArchitectSet()}
            title="Solve optimal harmonic & minimum-vocal-clash multi-track set mix across library"
          >
            ✦ AI Architect Crate Mix
          </button>

          <button
            type="button"
            className={`hw-btn ${state.timelinePlaying ? 'is-play-active' : ''}`}
            onClick={handleAuditionToggle}
            title="Audition transition live through Deck A & Deck B (Space)"
          >
            {state.timelinePlaying ? <PauseGlyph size={12} /> : <PlayGlyph size={12} />}
            <span>{state.timelinePlaying ? 'Stop Audition' : 'Audition Live (Space)'}</span>
          </button>

          <StudioSelect
            ariaLabel="Timeline Grid Snap"
            value={snapBars}
            options={[
              { value: '1 Beat', label: 'Snap: 1 Beat' },
              { value: '1 Bar', label: 'Snap: 1 Bar' },
              { value: '4 Bars', label: 'Snap: 4 Bars' },
            ]}
            onChange={(val) => setSnapBars(val)}
          />

          <span
            className={`hw-pill telemetry-num ${
              clipSafe ? 'is-play-active' : 'is-clip-active'
            }`}
          >
            {clipSafe
              ? `Peak ${dryRunPeakDbtp.toFixed(1)} dBTP`
              : `CLIP ${dryRunPeakDbtp.toFixed(1)} dBTP (> -0.3)`}
          </span>
        </div>

        <div className="hud-right">
          {exportStatus && (
            <span
              className="hw-pill telemetry-num arrange-status-pill"
              title={exportStatusTitle ?? exportStatus}
            >
              {exportStatus}
            </span>
          )}

          {setPlan && (
            <button
              type="button"
              className="hw-btn"
              onClick={async () => {
                const res = await engineBridge.exportCueSheet(setPlan);
                setExportStatus(res.ok ? `Exported CUE -> ${res.filePath}` : res.error ?? 'CUE cancelled');
              }}
            >
              Export .CUE
            </button>
          )}

          <button
            type="button"
            className={`hw-btn ${overdubOpen ? 'is-ghost-active' : ''}`}
            aria-expanded={overdubOpen}
            aria-label="Open Studio AI Overdub Tray"
            onClick={() => setOverdubOpen((v) => !v)}
          >
            + Overdub
          </button>

          <button
            type="button"
            className="hw-btn is-cue-active"
            disabled={exporting}
            onClick={() => void handleExportWav()}
          >
            {exporting ? 'Exporting...' : 'Export Mix (.wav)'}
          </button>

          <button
            type="button"
            className="hw-btn"
            onClick={() => applyPreset('bass_swap')}
          >
            Reset Curve
          </button>
        </div>
      </div>

      {/* Multi-Track AI Set Architect Queue Strip */}
      {setPlan && setPlan.transitions.length > 0 && (
        <div className="arrange-set-queue-bar" aria-label="AI Architected Set Sequence">
          <div className="arrange-queue-meta">
            <span className="rotary-label">AI Set Queue</span>
            <span className="hw-pill telemetry-num">{setPlan.transitions.length} Mixes</span>
          </div>
          <div ref={queueScrollRef} className="arrange-set-queue-scroll">
            {setPlan.transitions.map((tr, idx) => (
              <button
                key={`${tr.fromTrackId}-${tr.toTrackId}`}
                type="button"
                className={`hw-btn telemetry-num arrange-queue-chip ${
                  activeTransitionIdx === idx ? 'is-ghost-active' : ''
                }`}
                title={`${tr.fromTitle} -> ${tr.toTitle}\n${tr.rationale}`}
                onClick={() => applyArchitectTransition(setPlan, idx)}
              >
                <span>
                  T{tr.index}: {tr.fromTitle.slice(0, 14)} -&gt; {tr.toTitle.slice(0, 14)}
                </span>
                <span className="queue-score-tag">
                  {tr.harmonicScore}% · {tr.recommendAutoCarve ? 'Auto-Carve' : 'Clash-Free'}
                </span>
              </button>
            ))}
          </div>
          <div className="arrange-queue-steppers">
            <button
              type="button"
              className="hw-btn"
              aria-label="Scroll AI Set Queue Left"
              onClick={() => queueScrollRef.current?.scrollBy({ left: -240, behavior: 'smooth' })}
            >
              ‹
            </button>
            <button
              type="button"
              className="hw-btn"
              aria-label="Scroll AI Set Queue Right"
              onClick={() => queueScrollRef.current?.scrollBy({ left: 240, behavior: 'smooth' })}
            >
              ›
            </button>
          </div>
        </div>
      )}

      {/* Multi-Track DAW Arrangement Workbench */}
      <div className="timeline-workbench">
        {/* Studio AI Overdub Tray & Active Overdub Stems */}
        {(overdubOpen ||
          state.decks.A.overdubs.length > 0 ||
          state.decks.B.overdubs.length > 0) && (
          <div className="studio-overdub-dock">
            <OverdubBandmateTray
              open={overdubOpen}
              deckId={overdubDeck}
              state={state}
              store={store}
              region={overdubRegion}
              onRegionChange={setOverdubRegion}
              onClose={() => setOverdubOpen(false)}
              allowDeckSwitch
              onSwitchDeck={(dk) => setOverdubDeck(dk === 'B' ? 'B' : 'A')}
            />
            <ActiveOverdubRibbons deckId="A" overdubs={state.decks.A.overdubs} store={store} />
            <ActiveOverdubRibbons deckId="B" overdubs={state.decks.B.overdubs} store={store} />
          </div>
        )}

        {/* Row 0: Beat/Bar Ruler */}
        <div className="timeline-grid-row">
          <div className="timeline-lane-header">
            <span className="rotary-label">Bar Ruler</span>
            <span className="telemetry-num rotary-val">
              {state.masterBpm.toFixed(2)} BPM · 16-Bar Overlap
            </span>
          </div>
          <div className="timeline-canvas-area">
            <div className="timeline-bar-labels">
              {Array.from({ length: 8 }, (_, idx) => (
                <span key={idx} className="telemetry-num">
                  Bar {idx * 4 + 1}
                </span>
              ))}
            </div>
            <svg
              width="100%"
              height="44"
              viewBox={`0 0 ${TIMELINE_W} 44`}
              preserveAspectRatio="none"
              aria-label="Beat and Bar Ruler"
              style={{ display: 'block', cursor: 'pointer' }}
              onClick={(e) => {
                const rect = e.currentTarget.getBoundingClientRect();
                const ratio = Math.max(
                  0,
                  Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)),
                );
                setAuditionBar(Number((1 + ratio * 31).toFixed(2)));
              }}
            >
              <rect x="0" y="0" width={TIMELINE_W} height="44" fill="var(--surface-void)" />
              <rect
                x={OVERLAP_X0}
                y="0"
                width={OVERLAP_X1 - OVERLAP_X0}
                height="44"
                fill="var(--accent-ghost-soft)"
              />
              {Array.from({ length: 8 }, (_, idx) => {
                const x = (idx / 8) * TIMELINE_W;
                return (
                  <line
                    key={idx}
                    x1={x}
                    y1="0"
                    x2={x}
                    y2="44"
                    stroke="var(--border-hairline)"
                    strokeWidth="1"
                  />
                );
              })}
              <line
                x1={playheadX}
                y1="0"
                x2={playheadX}
                y2="44"
                stroke="var(--accent-cue)"
                strokeWidth="2"
              />
            </svg>
          </div>
        </div>

        {/* Deck A Main Track Block */}
        <div className="timeline-grid-row">
          <div className="timeline-lane-header">
            <div className="knob-row-compact">
              <span className="deck-letter-tag">OUT A</span>
              <span className="camelot-pill telemetry-num">{trackA?.camelotKey ?? '8A'}</span>
              <button
                type="button"
                className="hw-btn"
                onClick={() => setLaneA((s) => ({ ...s, expanded: !s.expanded }))}
              >
                {laneA.expanded ? 'EQ Lanes ▾' : 'EQ Lanes ▸'}
              </button>
            </div>
            {trackOptions.length > 0 && (
              <StudioSelect
                className="timeline-track-select"
                ariaLabel="Arrange Outgoing Track A"
                value={trackAId}
                options={trackOptions}
                onChange={(id) => {
                  setTrackAId(id);
                  const found = tracks.find((t) => t.id === id);
                  if (found) store.loadTrackToDeck('A', found, true);
                }}
              />
            )}
            <div className="knob-row-compact">
              <button
                type="button"
                className={`hw-btn ${laneA.solo ? 'is-cue-active' : ''}`}
                onClick={() => setLaneA((s) => ({ ...s, solo: !s.solo }))}
              >
                Solo
              </button>
              <button
                type="button"
                className={`hw-btn ${laneA.mute ? 'is-clip-active' : ''}`}
                onClick={() => setLaneA((s) => ({ ...s, mute: !s.mute }))}
              >
                Mute
              </button>
              <button
                type="button"
                className={`hw-btn ${laneA.aiLock ? 'is-ghost-active' : ''}`}
                onClick={() => setLaneA((s) => ({ ...s, aiLock: !s.aiLock }))}
              >
                Lock
              </button>
            </div>
          </div>

          <div className="timeline-canvas-area">
            <svg
              width="100%"
              height={MAIN_LANE_HEIGHT}
              viewBox={`0 0 ${TIMELINE_W} ${MAIN_LANE_HEIGHT}`}
              preserveAspectRatio="none"
              aria-label="Deck A Waveform Block and Draggable Fader Bezier Curve"
              style={{ display: 'block' }}
              onPointerMove={(e) =>
                handleLanePointerMove(e, MAIN_LANE_HEIGHT, MAIN_CURVE_Y_TOP, MAIN_CURVE_Y_BOTTOM)
              }
              onPointerUp={(e) => {
                dragNodeRef.current = null;
                safeReleasePointerCapture(e.currentTarget, e.pointerId);
              }}
            >
              <rect
                x="0"
                y="6"
                width={OVERLAP_X1}
                height="80"
                fill="var(--surface-panel)"
                stroke="var(--border-control)"
              />
              <rect x="0" y="6" width="240" height="18" fill="var(--phrase-drop)" />
              <rect
                x={OVERLAP_X0}
                y="6"
                width={OVERLAP_X1 - OVERLAP_X0}
                height="18"
                fill="var(--phrase-outro)"
              />

              {/* Continuous High-Res Mirrored Waveform Silhouette */}
              <polygon
                points={wavePolyA}
                fill="var(--wave-low)"
                opacity={laneA.mute ? '0.2' : '0.45'}
              />

              <path
                d={buildCurvePath(
                  (p) => p.deckAFader,
                  MAIN_CURVE_Y_TOP,
                  MAIN_CURVE_Y_BOTTOM,
                  1.0,
                  0.0,
                )}
                fill="none"
                stroke="var(--accent-ai-ghost)"
                strokeWidth="2.5"
                strokeDasharray={state.ghostTransition.status === 'ARMED' ? undefined : '7 4'}
              />
              {points.map((pt, idx) => {
                const cx = OVERLAP_X0 + pt.t * (OVERLAP_X1 - OVERLAP_X0);
                const cy = curveNormToSvgY(pt.deckAFader, MAIN_CURVE_Y_TOP, MAIN_CURVE_Y_BOTTOM);
                return (
                  <circle
                    key={idx}
                    className="timeline-node-handle"
                    cx={cx}
                    cy={cy}
                    r="6"
                    fill="var(--surface-control)"
                    stroke="var(--accent-ai-ghost)"
                    strokeWidth="2"
                    onPointerDown={(e) => {
                      safeSetPointerCapture(e.currentTarget.ownerSVGElement, e.pointerId);
                      setUndoStack((s) => [...s.slice(-15), points]);
                      setRedoStack([]);
                      dragNodeRef.current = { deck: 'A', target: 'fader', idx };
                    }}
                  />
                );
              })}

              <line
                x1={playheadX}
                y1="0"
                x2={playheadX}
                y2="92"
                stroke="var(--accent-cue)"
                strokeWidth="2"
              />
            </svg>
          </div>
        </div>

        {laneA.expanded && (
          <div className="timeline-grid-row">
            <div className="timeline-sublane-header">
              <span className="rotary-label">Deck A Low EQ</span>
              <span className="telemetry-num rotary-val">0 / -12 / -26 dB</span>
            </div>
            <div className="timeline-canvas-area">
              <svg
                width="100%"
                height={SUB_LANE_HEIGHT}
                viewBox={`0 0 ${TIMELINE_W} ${SUB_LANE_HEIGHT}`}
                preserveAspectRatio="none"
                style={{ display: 'block' }}
                onPointerMove={(e) =>
                  handleLanePointerMove(e, SUB_LANE_HEIGHT, SUB_CURVE_Y_TOP, SUB_CURVE_Y_BOTTOM)
                }
                onPointerUp={(e) => {
                  dragNodeRef.current = null;
                  safeReleasePointerCapture(e.currentTarget, e.pointerId);
                }}
              >
                {/* 0, -12, -26 dB Gridlines */}
                <line x1="0" y1={SUB_CURVE_Y_TOP} x2={TIMELINE_W} y2={SUB_CURVE_Y_TOP} stroke="var(--border-hairline)" strokeWidth="0.8" />
                <line x1="0" y1="26" x2={TIMELINE_W} y2="26" stroke="var(--border-hairline)" strokeDasharray="3 3" strokeWidth="0.8" />
                <line x1="0" y1={SUB_CURVE_Y_BOTTOM} x2={TIMELINE_W} y2={SUB_CURVE_Y_BOTTOM} stroke="var(--border-hairline)" strokeWidth="0.8" />

                <path
                  d={buildCurvePath(
                    (p) => (p.deckALowDb + 26) / 26,
                    SUB_CURVE_Y_TOP,
                    SUB_CURVE_Y_BOTTOM,
                    1.0,
                    0.0,
                  )}
                  fill="none"
                  stroke="var(--wave-low)"
                  strokeWidth="2"
                />
                {points.map((pt, idx) => {
                  const cx = OVERLAP_X0 + pt.t * (OVERLAP_X1 - OVERLAP_X0);
                  const norm = (pt.deckALowDb + 26) / 26;
                  const cy = curveNormToSvgY(norm, SUB_CURVE_Y_TOP, SUB_CURVE_Y_BOTTOM);
                  return (
                    <circle
                      key={idx}
                      className="timeline-node-handle"
                      cx={cx}
                      cy={cy}
                      r="5"
                      fill="var(--surface-control)"
                      stroke="var(--wave-low)"
                      strokeWidth="2"
                      onPointerDown={(e) => {
                        safeSetPointerCapture(e.currentTarget.ownerSVGElement, e.pointerId);
                        setUndoStack((s) => [...s.slice(-15), points]);
                        setRedoStack([]);
                        dragNodeRef.current = { deck: 'A', target: 'lowEq', idx };
                      }}
                    />
                  );
                })}
              </svg>
            </div>
          </div>
        )}

        {/* Deck B Main Track Block */}
        <div className="timeline-grid-row">
          <div className="timeline-lane-header">
            <div className="knob-row-compact">
              <span className="deck-letter-tag">IN B</span>
              <span className="camelot-pill telemetry-num">{trackB?.camelotKey ?? '9A'}</span>
              <button
                type="button"
                className="hw-btn"
                onClick={() => setLaneB((s) => ({ ...s, expanded: !s.expanded }))}
              >
                {laneB.expanded ? 'EQ Lanes ▾' : 'EQ Lanes ▸'}
              </button>
            </div>
            {trackOptions.length > 0 && (
              <StudioSelect
                className="timeline-track-select"
                ariaLabel="Arrange Incoming Track B"
                value={trackBId}
                options={trackOptions}
                onChange={(id) => {
                  setTrackBId(id);
                  const found = tracks.find((t) => t.id === id);
                  if (found) store.loadTrackToDeck('B', found, true);
                }}
              />
            )}
            <div className="knob-row-compact">
              <button
                type="button"
                className={`hw-btn ${laneB.solo ? 'is-cue-active' : ''}`}
                onClick={() => setLaneB((s) => ({ ...s, solo: !s.solo }))}
              >
                Solo
              </button>
              <button
                type="button"
                className={`hw-btn ${laneB.mute ? 'is-clip-active' : ''}`}
                onClick={() => setLaneB((s) => ({ ...s, mute: !s.mute }))}
              >
                Mute
              </button>
              <button
                type="button"
                className={`hw-btn ${laneB.aiLock ? 'is-ghost-active' : ''}`}
                onClick={() => setLaneB((s) => ({ ...s, aiLock: !s.aiLock }))}
              >
                Lock
              </button>
            </div>
          </div>

          <div className="timeline-canvas-area">
            <svg
              width="100%"
              height={MAIN_LANE_HEIGHT}
              viewBox={`0 0 ${TIMELINE_W} ${MAIN_LANE_HEIGHT}`}
              preserveAspectRatio="none"
              aria-label="Deck B Waveform Block and Draggable Fader Bezier Curve"
              style={{ display: 'block' }}
              onPointerMove={(e) =>
                handleLanePointerMove(e, MAIN_LANE_HEIGHT, MAIN_CURVE_Y_TOP, MAIN_CURVE_Y_BOTTOM)
              }
              onPointerUp={(e) => {
                dragNodeRef.current = null;
                safeReleasePointerCapture(e.currentTarget, e.pointerId);
              }}
            >
              <rect
                x={OVERLAP_X0}
                y="6"
                width={TIMELINE_W - OVERLAP_X0}
                height="80"
                fill="var(--surface-panel)"
                stroke="var(--border-control)"
              />
              <rect
                x={OVERLAP_X0}
                y="6"
                width={OVERLAP_X1 - OVERLAP_X0}
                height="18"
                fill="var(--phrase-intro)"
              />
              <rect
                x={OVERLAP_X1}
                y="6"
                width={TIMELINE_W - OVERLAP_X1}
                height="18"
                fill="var(--phrase-drop)"
              />

              <polygon
                points={wavePolyB}
                fill="var(--wave-mid)"
                opacity={laneB.mute ? '0.2' : '0.48'}
              />

              <path
                d={buildCurvePath(
                  (p) => p.deckBFader,
                  MAIN_CURVE_Y_TOP,
                  MAIN_CURVE_Y_BOTTOM,
                  0.0,
                  1.0,
                )}
                fill="none"
                stroke="var(--accent-ai-ghost)"
                strokeWidth="2.5"
                strokeDasharray={state.ghostTransition.status === 'ARMED' ? undefined : '7 4'}
              />
              {points.map((pt, idx) => {
                const cx = OVERLAP_X0 + pt.t * (OVERLAP_X1 - OVERLAP_X0);
                const cy = curveNormToSvgY(pt.deckBFader, MAIN_CURVE_Y_TOP, MAIN_CURVE_Y_BOTTOM);
                return (
                  <circle
                    key={idx}
                    className="timeline-node-handle"
                    cx={cx}
                    cy={cy}
                    r="6"
                    fill="var(--surface-control)"
                    stroke="var(--accent-ai-ghost)"
                    strokeWidth="2"
                    onPointerDown={(e) => {
                      safeSetPointerCapture(e.currentTarget.ownerSVGElement, e.pointerId);
                      setUndoStack((s) => [...s.slice(-15), points]);
                      setRedoStack([]);
                      dragNodeRef.current = { deck: 'B', target: 'fader', idx };
                    }}
                  />
                );
              })}

              <line
                x1={playheadX}
                y1="0"
                x2={playheadX}
                y2="92"
                stroke="var(--accent-cue)"
                strokeWidth="2"
              />
            </svg>
          </div>
        </div>

        {laneB.expanded && (
          <div className="timeline-grid-row">
            <div className="timeline-sublane-header">
              <span className="rotary-label">Deck B Low EQ</span>
              <span className="telemetry-num rotary-val">0 / -12 / -26 dB</span>
            </div>
            <div className="timeline-canvas-area">
              <svg
                width="100%"
                height={SUB_LANE_HEIGHT}
                viewBox={`0 0 ${TIMELINE_W} ${SUB_LANE_HEIGHT}`}
                preserveAspectRatio="none"
                style={{ display: 'block' }}
                onPointerMove={(e) =>
                  handleLanePointerMove(e, SUB_LANE_HEIGHT, SUB_CURVE_Y_TOP, SUB_CURVE_Y_BOTTOM)
                }
                onPointerUp={(e) => {
                  dragNodeRef.current = null;
                  safeReleasePointerCapture(e.currentTarget, e.pointerId);
                }}
              >
                <line x1="0" y1={SUB_CURVE_Y_TOP} x2={TIMELINE_W} y2={SUB_CURVE_Y_TOP} stroke="var(--border-hairline)" strokeWidth="0.8" />
                <line x1="0" y1="26" x2={TIMELINE_W} y2="26" stroke="var(--border-hairline)" strokeDasharray="3 3" strokeWidth="0.8" />
                <line x1="0" y1={SUB_CURVE_Y_BOTTOM} x2={TIMELINE_W} y2={SUB_CURVE_Y_BOTTOM} stroke="var(--border-hairline)" strokeWidth="0.8" />

                <path
                  d={buildCurvePath(
                    (p) => (p.deckBLowDb + 26) / 26,
                    SUB_CURVE_Y_TOP,
                    SUB_CURVE_Y_BOTTOM,
                    0.0,
                    1.0,
                  )}
                  fill="none"
                  stroke="var(--accent-play)"
                  strokeWidth="2"
                />
                {points.map((pt, idx) => {
                  const cx = OVERLAP_X0 + pt.t * (OVERLAP_X1 - OVERLAP_X0);
                  const norm = (pt.deckBLowDb + 26) / 26;
                  const cy = curveNormToSvgY(norm, SUB_CURVE_Y_TOP, SUB_CURVE_Y_BOTTOM);
                  return (
                    <circle
                      key={idx}
                      className="timeline-node-handle"
                      cx={cx}
                      cy={cy}
                      r="5"
                      fill="var(--surface-control)"
                      stroke="var(--accent-play)"
                      strokeWidth="2"
                      onPointerDown={(e) => {
                        safeSetPointerCapture(e.currentTarget.ownerSVGElement, e.pointerId);
                        setUndoStack((s) => [...s.slice(-15), points]);
                        setRedoStack([]);
                        dragNodeRef.current = { deck: 'B', target: 'lowEq', idx };
                      }}
                    />
                  );
                })}
              </svg>
            </div>
          </div>
        )}

        {/* Master Summed Mixdown Preview & Transition Curve Preset Row */}
        <div className="timeline-grid-row">
          <div className="timeline-lane-header">
            <span className="rotary-label">Master Mixdown Sum</span>
            <div className="preset-pill-grid">
              {(
                [
                  { id: 'bass_swap', label: 'Bass Swap' },
                  { id: 'equal_power', label: 'Equal Power' },
                  { id: 'dub_wash', label: 'Dub Wash Out' },
                  { id: 'smooth_blend', label: 'Smooth Blend' },
                ] as Array<{ id: TransitionPresetId; label: string }>
              ).map((p) => (
                <button
                  key={p.id}
                  type="button"
                  className={`hw-btn ${activePreset === p.id ? 'is-ghost-active' : ''}`}
                  onClick={() => applyPreset(p.id)}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          <div className="timeline-canvas-area">
            <svg
              width="100%"
              height="72"
              viewBox={`0 0 ${TIMELINE_W} 72`}
              preserveAspectRatio="none"
              aria-label="Master Summed Mixdown Envelope Preview"
              style={{ display: 'block' }}
            >
              <rect x="0" y="0" width={TIMELINE_W} height="72" fill="var(--surface-void)" />
              <rect
                x={OVERLAP_X0}
                y="0"
                width={OVERLAP_X1 - OVERLAP_X0}
                height="72"
                fill="var(--accent-ghost-soft)"
              />
              <polygon
                points={summedWavePoly}
                fill="var(--wave-mid)"
                fillOpacity="0.34"
                stroke="var(--wave-high)"
                strokeOpacity="0.65"
                strokeWidth="0.9"
              />
              <polygon
                points={summedMixdownPoly}
                fill="var(--accent-play-soft)"
                fillOpacity="0.45"
                stroke="var(--accent-play)"
                strokeWidth="1.5"
              />
              <line
                x1={playheadX}
                y1="0"
                x2={playheadX}
                y2="72"
                stroke="var(--accent-cue)"
                strokeWidth="2"
              />
            </svg>
          </div>
        </div>

        {/* Lower Transition Parameter & Automation Inspector Panel */}
        <section className="arrange-inspector-panel" aria-label="Transition Automation Inspector">
          <div className="well-block">
            <span className="rotary-label">Transition Timing &amp; Shape</span>
            <div className="prefs-row">
              <span className="prefs-field-label">Overlap Length</span>
              <div className="popover-btn-row">
                {([8, 16, 32] as const).map((bars) => (
                  <button
                    key={bars}
                    type="button"
                    className={`hw-btn telemetry-num ${overlapBars === bars ? 'is-ghost-active' : ''}`}
                    onClick={() => setOverlapBars(bars)}
                  >
                    {bars} Bars
                  </button>
                ))}
              </div>
            </div>

            <div className="prefs-row">
              <label htmlFor="arrange-tension-range" className="prefs-field-label">
                Crossfade Curve Tension
              </label>
              <div className="knob-row-compact">
                <input
                  id="arrange-tension-range"
                  aria-label="Crossfade Curve Tension"
                  type="range"
                  min={10}
                  max={95}
                  value={curveTensionPct}
                  onChange={(e) => applyTensionCurve(Number(e.target.value), bassSwapBar)}
                />
                <span className="telemetry-num">{curveTensionPct}%</span>
              </div>
            </div>

            <div className="prefs-row">
              <span className="prefs-field-label">Bass Swap Anchor</span>
              <div className="popover-btn-row">
                {([13, 17, 21] as const).map((bar) => (
                  <button
                    key={bar}
                    type="button"
                    className={`hw-btn telemetry-num ${bassSwapBar === bar ? 'is-cue-active' : ''}`}
                    onClick={() => applyTensionCurve(curveTensionPct, bar)}
                  >
                    Bar {bar}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="well-block">
            <span className="rotary-label">Stem &amp; FX Tail Automation</span>
            <div className="prefs-row">
              <label htmlFor="arrange-echo-range" className="prefs-field-label">
                Deck A Dub Echo Wash-Out Send
              </label>
              <div className="knob-row-compact">
                <input
                  id="arrange-echo-range"
                  aria-label="Deck A Dub Echo Wash-Out Send"
                  type="range"
                  min={0}
                  max={100}
                  value={Math.round(state.decks.A.dubEchoSend * 100)}
                  onChange={(e) =>
                    store.setDeckMixerParam('A', 'dubEchoSend', Number(e.target.value) / 100)
                  }
                />
                <span className="telemetry-num">{Math.round(state.decks.A.dubEchoSend * 100)}%</span>
              </div>
            </div>

            <dl className="dl-rail">
              <dt>Dry-Run Summed Peak</dt>
              <dd className={`telemetry-num ${clipSafe ? '' : 'is-clip-active'}`}>
                {dryRunPeakDbtp.toFixed(2)} dBTP ({clipSafe ? 'Clip-Safe' : 'Hot'})
              </dd>
              <dt>Audition Position</dt>
              <dd className="telemetry-num">Bar {auditionBar.toFixed(1)} / 32.0</dd>
              <dt>Active Curve Preset</dt>
              <dd>{activePreset.replace('_', ' ').toUpperCase()}</dd>
            </dl>
          </div>

          <div className="well-block">
            <span className="rotary-label">Outgoing -&gt; Incoming Compatibility</span>
            <dl className="dl-rail dl-rail-nowrap">
              <dt>OUT A</dt>
              <dd className="telemetry-num">
                {trackA?.bpm.toFixed(1) ?? '126.0'} BPM · {trackA?.camelotKey ?? '8A'}
              </dd>
              <dt>IN B</dt>
              <dd className="telemetry-num">
                {trackB?.bpm.toFixed(1) ?? '126.0'} BPM · {trackB?.camelotKey ?? '9A'}
              </dd>
              <dt>Tempo Delta</dt>
              <dd className="telemetry-num">
                {trackA && trackB
                  ? `${trackB.bpm - trackA.bpm >= 0 ? '+' : ''}${(trackB.bpm - trackA.bpm).toFixed(2)} BPM`
                  : '0.00 BPM'}
              </dd>
            </dl>
            <div className="popover-btn-row">
              <button
                type="button"
                className="hw-btn is-ghost-active"
                onClick={() => {
                  store.stageGhostTransition({
                    sourceDeck: 'A',
                    targetDeck: 'B',
                    durationBeats: overlapBars * 4,
                    headline: `${overlapBars}-Bar ${activePreset.replace('_', ' ')}`,
                  });
                  store.setView('F2');
                }}
              >
                Stage to Pro Decks
              </button>
            </div>
          </div>
        </section>
      </div>

      {/* Bottom Mini-Mixer & Audition Bar */}
      <footer className="timeline-mini-mixer" aria-label="Timeline Mini-Mixer and Audition Bar">
        <div className="hud-left">
          <button type="button" className="hw-btn" onClick={() => setAuditionBar(1)}>
            Bar 1
          </button>
          <button
            type="button"
            className="hw-btn is-ghost-active"
            onClick={() => setAuditionBar(9)}
          >
            Bar 9 Overlap
          </button>
          <button type="button" className="hw-btn" onClick={() => setAuditionBar(25)}>
            Bar 25 Drop
          </button>
        </div>

        <div className="hud-right">
          <span className="rotary-label">Audition A/B</span>
          <input
            type="range"
            aria-label="Timeline Mini-Mixer A/B Audition Balance"
            min={-100}
            max={100}
            value={auditionBalance}
            onChange={(e) => {
              const val = Number(e.target.value);
              setAuditionBalance(val);
              store.setCrossfader(val / 100);
            }}
            style={{ width: '96px', minWidth: '80px' }}
          />
          <button
            type="button"
            className="hw-btn"
            disabled={undoStack.length === 0}
            onClick={handleUndo}
          >
            Undo
          </button>
          <button
            type="button"
            className="hw-btn"
            disabled={redoStack.length === 0}
            onClick={handleRedo}
          >
            Redo
          </button>
          <button
            type="button"
            className="hw-btn is-play-active"
            onClick={() => store.setView('automix')}
          >
            Back to AutoMix
          </button>
        </div>
      </footer>
    </main>
  );
};

import { areViewPropsEqualWhenActiveViewChanges } from '../App';

export const TimelineView = React.memo(TimelineViewInner, (prev, next) =>
  areViewPropsEqualWhenActiveViewChanges(
    prev,
    next,
    (a, b) => a.tracks === b.tracks && a.pyramids === b.pyramids,
  ),
);
