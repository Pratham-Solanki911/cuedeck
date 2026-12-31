import {
  AcousticBarFeature,
  ChoreographyLane,
  DeckId,
  GhostCurvePoint,
  SetArchitectPlan,
  SetTransitionPlan,
  TrackMetadata,
  TrackMipmapPyramid,
  TransitionAnalysisResult,
} from '../bridge/types';

export function parseCamelotKey(key: string): { num: number; mode: 'A' | 'B' } {
  const m = /^(\d{1,2})([AB])$/i.exec((key || '8A').trim());
  if (!m) return { num: 8, mode: 'A' };
  return {
    num: Math.max(1, Math.min(12, parseInt(m[1], 10))),
    mode: m[2].toUpperCase() === 'B' ? 'B' : 'A',
  };
}

export function analyzeCamelotCompatibility(
  fromKey: string,
  toKey: string,
): {
  harmonicRelation: string;
  harmonicScore: number;
  recommendedKeyShiftSemitones: number;
} {
  const a = parseCamelotKey(fromKey);
  const b = parseCamelotKey(toKey);
  const wheelDist = Math.min(Math.abs(a.num - b.num), 12 - Math.abs(a.num - b.num));

  if (a.num === b.num && a.mode === b.mode) {
    return {
      harmonicRelation: `${fromKey} -> ${toKey} Exact Match`,
      harmonicScore: 100,
      recommendedKeyShiftSemitones: 0,
    };
  }
  if (a.num === b.num && a.mode !== b.mode) {
    return {
      harmonicRelation: `${fromKey} -> ${toKey} Relative Major/Minor`,
      harmonicScore: 92,
      recommendedKeyShiftSemitones: 0,
    };
  }
  if (a.mode === b.mode && wheelDist === 1) {
    const dir = (b.num - a.num + 12) % 12 === 1 ? '+1' : '-1';
    return {
      harmonicRelation: `${fromKey} -> ${toKey} Adjacent ${dir}`,
      harmonicScore: 94,
      recommendedKeyShiftSemitones: 0,
    };
  }
  if (a.mode === b.mode && wheelDist === 2) {
    return {
      harmonicRelation: `${fromKey} -> ${toKey} Energy Boost (+2)`,
      harmonicScore: 80,
      recommendedKeyShiftSemitones: 0,
    };
  }

  // Semitone transposition: +7 semitones = +1 Camelot step; -7/+5 semitones = -1 step
  let bestShift = 0;
  let bestScore = 45;
  for (let st = -4; st <= 4; st++) {
    if (st === 0) continue;
    const shiftedNum = (((b.num - 1 + st * 7) % 12) + 12) % 12 + 1;
    const sDist = Math.min(Math.abs(a.num - shiftedNum), 12 - Math.abs(a.num - shiftedNum));
    if (a.mode === b.mode && sDist <= 1) {
      const score = sDist === 0 ? 88 - Math.abs(st) * 2 : 84 - Math.abs(st) * 2;
      if (score > bestScore) {
        bestScore = score;
        bestShift = st;
      }
    }
  }

  return {
    harmonicRelation:
      bestShift !== 0
        ? `${fromKey} -> ${toKey} (Key-Shift ${bestShift > 0 ? '+' : ''}${bestShift}st Recommended)`
        : `${fromKey} -> ${toKey} Contrast Jump`,
    harmonicScore: bestScore,
    recommendedKeyShiftSemitones: bestShift,
  };
}

export function extractAcousticBars(
  track: TrackMetadata,
  pyramid?: TrackMipmapPyramid | null,
): AcousticBarFeature[] {
  if (track.acousticBars && track.acousticBars.length > 0) {
    return track.acousticBars;
  }

  const sr = Math.max(8000, track.sampleRate || 48000);
  const bpm = Math.max(60, Math.min(200, track.bpm || 126));
  const samplesPerBar = Math.max(sr, Math.round((sr * 60 * 4) / bpm));
  const barCount = Math.max(8, Math.min(128, Math.floor(track.totalSamples / samplesPerBar)));
  const bars: AcousticBarFeature[] = [];

  const lvl = pyramid?.levels[32768] ?? pyramid?.levels[4096];
  const f32 = lvl ? new Float32Array(lvl.buffer) : null;
  const isNative = pyramid?.source === 'native-napi';
  const micro = track.microWaveform ?? [];

  for (let b = 0; b < barCount; b++) {
    const startSample = b * samplesPerBar;
    const endSample = Math.min(track.totalSamples, (b + 1) * samplesPerBar);
    const u = (b + 0.5) / barCount;

    let subBassEnergy = 0.4;
    let vocalPresence = 0.35;
    let percussiveEnergy = 0.45;
    let rmsNorm = 0.45;

    if (f32 && lvl && lvl.texelCount > 0) {
      const t0 = Math.floor((startSample / Math.max(1, track.totalSamples)) * lvl.texelCount);
      const t1 = Math.max(
        t0 + 1,
        Math.floor((endSample / Math.max(1, track.totalSamples)) * lvl.texelCount),
      );
      let lowSum = 0;
      let midSum = 0;
      let highSum = 0;
      let vocSum = 0;
      let n = 0;
      for (let t = t0; t < Math.min(lvl.texelCount, t1); t++) {
        const o = t * 6;
        if (isNative) {
          lowSum += f32[o + 2] ?? 0;
          midSum += f32[o + 3] ?? 0;
          highSum += f32[o + 4] ?? 0;
          vocSum += (f32[o + 3] ?? 0) * 0.85 + (f32[o + 4] ?? 0) * 0.15;
        } else {
          lowSum += f32[o + 5] ?? 0;
          midSum += f32[o + 2] ?? 0;
          highSum += f32[o + 3] ?? 0;
          vocSum += f32[o + 4] ?? 0;
        }
        n++;
      }
      const inv = 1 / Math.max(1, n);
      subBassEnergy = Math.min(1, lowSum * inv * 1.6);
      const midAvg = Math.min(1, midSum * inv * 1.8);
      vocalPresence = Math.min(1, vocSum * inv * 1.7);
      percussiveEnergy = Math.min(1, highSum * inv * 2.1);
      rmsNorm = Math.min(1, (subBassEnergy * 0.4 + midAvg * 0.4 + percussiveEnergy * 0.2));
    } else if (micro.length >= 3) {
      const col = Math.min(39, Math.floor(u * 40));
      const low = micro[col * 3] ?? 0.35;
      const mid = micro[col * 3 + 1] ?? 0.35;
      const high = micro[col * 3 + 2] ?? 0.25;
      subBassEnergy = Math.min(1, low);
      vocalPresence = Math.min(1, mid * 0.92);
      percussiveEnergy = Math.min(1, high);
      rmsNorm = Math.min(1, (low + mid + high) / 3);
    }

    const rmsDb = Number((-38 + rmsNorm * 32).toFixed(1));
    bars.push({
      barIndex: b + 1,
      startSample,
      endSample,
      rmsDb,
      subBassEnergy: Number(subBassEnergy.toFixed(3)),
      vocalPresence: Number(vocalPresence.toFixed(3)),
      percussiveEnergy: Number(percussiveEnergy.toFixed(3)),
    });
  }

  return bars;
}

export function inferOptimalMixAnchors(
  track: TrackMetadata,
  pyramid?: TrackMipmapPyramid | null,
): { optimalMixInBar: number; optimalMixOutBar: number } {
  if (track.optimalMixInBar && track.optimalMixOutBar) {
    return {
      optimalMixInBar: track.optimalMixInBar,
      optimalMixOutBar: track.optimalMixOutBar,
    };
  }
  const bars = extractAcousticBars(track, pyramid);
  const n = bars.length;
  const searchInEnd = Math.max(4, Math.floor(n * 0.35));
  let bestIn = 1;
  let bestInScore = Number.POSITIVE_INFINITY;
  for (let i = 0; i < searchInEnd; i++) {
    const score = bars[i].vocalPresence * 1.6 + bars[i].subBassEnergy * 0.6;
    if (score < bestInScore) {
      bestInScore = score;
      bestIn = bars[i].barIndex;
    }
  }

  const searchOutStart = Math.max(searchInEnd, Math.floor(n * 0.6));
  let bestOut = Math.max(1, n - 16);
  let bestOutScore = Number.POSITIVE_INFINITY;
  for (let i = searchOutStart; i < Math.max(searchOutStart + 1, n - 4); i++) {
    const score = bars[i].vocalPresence * 1.8 + bars[i].subBassEnergy * 0.5;
    if (score < bestOutScore) {
      bestOutScore = score;
      bestOut = bars[i].barIndex;
    }
  }

  return { optimalMixInBar: bestIn, optimalMixOutBar: bestOut };
}

export function buildMultiLaneChoreography(
  fromDeck: DeckId,
  toDeck: DeckId,
  recommendAutoCarve: boolean,
  hasVocalClash: boolean,
): {
  points: GhostCurvePoint[];
  choreographyLanes: ChoreographyLane[];
} {
  const outVocalEnd = hasVocalClash ? 0.32 : 0.72;
  const inVocalStart = hasVocalClash ? 0.72 : 0.35;

  const points: GhostCurvePoint[] = [
    { t: 0.0, deckAFader: 1.0, deckBFader: 0.0, deckALowDb: 0.0, deckBLowDb: -26.0 },
    { t: 0.25, deckAFader: 0.96, deckBFader: 0.54, deckALowDb: 0.0, deckBLowDb: -20.0 },
    { t: 0.5, deckAFader: 0.85, deckBFader: 0.86, deckALowDb: -16.0, deckBLowDb: -1.5 },
    { t: 0.75, deckAFader: 0.42, deckBFader: 0.98, deckALowDb: -26.0, deckBLowDb: 0.0 },
    { t: 1.0, deckAFader: 0.0, deckBFader: 1.0, deckALowDb: -26.0, deckBLowDb: 0.0 },
  ];

  const choreographyLanes: ChoreographyLane[] = [
    {
      deck: fromDeck,
      parameter: 'fader',
      keyframes: points.map((p) => ({ t: p.t, value: p.deckAFader })),
    },
    {
      deck: toDeck,
      parameter: 'fader',
      keyframes: points.map((p) => ({ t: p.t, value: p.deckBFader })),
    },
    {
      deck: fromDeck,
      parameter: 'eq_low_db',
      keyframes: points.map((p) => ({ t: p.t, value: p.deckALowDb })),
    },
    {
      deck: toDeck,
      parameter: 'eq_low_db',
      keyframes: points.map((p) => ({ t: p.t, value: p.deckBLowDb })),
    },
    {
      deck: fromDeck,
      parameter: 'stem_vocals',
      keyframes: [
        { t: 0, value: 1.0 },
        { t: outVocalEnd, value: hasVocalClash ? 0.15 : 0.75 },
        { t: 0.65, value: 0.0 },
        { t: 1.0, value: 0.0 },
      ],
    },
    {
      deck: toDeck,
      parameter: 'stem_vocals',
      keyframes: [
        { t: 0, value: hasVocalClash ? 0.0 : 0.25 },
        { t: inVocalStart, value: 1.0 },
        { t: 1.0, value: 1.0 },
      ],
    },
    {
      deck: fromDeck,
      parameter: 'dub_echo_send',
      keyframes: [
        { t: 0, value: 0.0 },
        { t: 0.55, value: 0.28 },
        { t: 0.88, value: recommendAutoCarve ? 0.52 : 0.36 },
        { t: 1.0, value: 0.0 },
      ],
    },
  ];

  return { points, choreographyLanes };
}

export function analyzeTransitionCompatibility(
  trackA: TrackMetadata,
  trackB: TrackMetadata,
  pyrA?: TrackMipmapPyramid | null,
  pyrB?: TrackMipmapPyramid | null,
  overlapBars = 16,
  fromDeck: DeckId = 'A',
  toDeck: DeckId = 'B',
): TransitionAnalysisResult {
  const barsA = extractAcousticBars(trackA, pyrA);
  const barsB = extractAcousticBars(trackB, pyrB);
  const span = Math.max(4, Math.min(32, overlapBars));

  const harmonic = analyzeCamelotCompatibility(trackA.camelotKey, trackB.camelotKey);
  const tempoDeltaBpm = Number((trackB.bpm - trackA.bpm).toFixed(2));

  // Scan candidate (outBar, inBar) pairs to minimize vocal & sub-bass clash
  const outStartMin = Math.max(1, Math.floor(barsA.length * 0.5));
  const outStartMax = Math.max(outStartMin + 1, barsA.length - span);
  const inStartMax = Math.max(1, Math.floor(barsB.length * 0.3));

  let bestOutIdx = outStartMin;
  let bestInIdx = 0;
  let minClash = Number.POSITIVE_INFINITY;
  let bestVocalBars: number[] = [];
  let bestBassClash = 0;

  for (let o = outStartMin; o <= outStartMax; o += 2) {
    for (let i = 0; i <= inStartMax; i += 2) {
      let vocalSum = 0;
      let bassSum = 0;
      const clashBars: number[] = [];
      for (let k = 0; k < span; k++) {
        const bA = barsA[Math.min(barsA.length - 1, o + k)];
        const bB = barsB[Math.min(barsB.length - 1, i + k)];
        const vOverlap = bA.vocalPresence * bB.vocalPresence;
        const bOverlap = bA.subBassEnergy * bB.subBassEnergy;
        vocalSum += vOverlap;
        bassSum += bOverlap;
        if (vOverlap > 0.24) {
          clashBars.push(bA.barIndex);
        }
      }
      const total = vocalSum * 1.4 + bassSum * 0.8;
      if (total < minClash) {
        minClash = total;
        bestOutIdx = o;
        bestInIdx = i;
        bestVocalBars = clashBars;
        bestBassClash = bassSum / span;
      }
    }
  }

  const rawVocalScore = Math.min(1, Number(((minClash / span) * 1.1).toFixed(2)));
  const recommendAutoCarve = rawVocalScore >= 0.22 || bestVocalBars.length >= 2 || bestBassClash >= 0.26;
  const resolvedVocalClashScore = recommendAutoCarve
    ? Number((rawVocalScore * 0.22).toFixed(2))
    : rawVocalScore;

  const { points, choreographyLanes } = buildMultiLaneChoreography(
    fromDeck,
    toDeck,
    recommendAutoCarve,
    bestVocalBars.length > 0,
  );

  const recommendedOutBar = barsA[bestOutIdx]?.barIndex ?? Math.max(1, barsA.length - span);
  const recommendedInBar = barsB[bestInIdx]?.barIndex ?? 1;

  const rationale =
    bestVocalBars.length > 0
      ? `Aligned Bar ${recommendedOutBar} -> Bar ${recommendedInBar} (${harmonic.harmonicRelation}). Detected ${bestVocalBars.length} vocal overlap bars; Auto-Carve & staggered vocal stem mute clear headroom.`
      : `Clean phrase window found at Bar ${recommendedOutBar} -> Bar ${recommendedInBar} (${harmonic.harmonicRelation}) with minimal vocal collision and smooth bass handoff.`;

  return {
    fromDeck,
    toDeck,
    overlapBars: span,
    recommendedOutBar,
    recommendedInBar,
    recommendedKeyShiftSemitones: harmonic.recommendedKeyShiftSemitones,
    harmonicRelation: harmonic.harmonicRelation,
    harmonicScore: harmonic.harmonicScore,
    vocalClashScore: rawVocalScore,
    resolvedVocalClashScore,
    vocalClashBars: bestVocalBars,
    bassClashScore: Number(Math.min(1, bestBassClash * 1.4).toFixed(2)),
    tempoDeltaBpm,
    recommendAutoCarve,
    rationale,
    choreographyLanes,
    points,
  };
}

export function architectFullSetMix(
  tracks: TrackMetadata[],
  pyramids: Record<string, TrackMipmapPyramid | undefined> = {},
  overlapBars = 16,
): SetArchitectPlan {
  if (tracks.length === 0) {
    return {
      orderedTrackIds: [],
      transitions: [],
      averageHarmonicScore: 0,
      maxVocalClashScore: 0,
      summary: 'No tracks in library to architect.',
    };
  }

  const pool = tracks.slice(0, 12);
  if (pool.length === 1) {
    return {
      orderedTrackIds: [pool[0].id],
      transitions: [],
      averageHarmonicScore: 100,
      maxVocalClashScore: 0,
      summary: `Single track "${pool[0].title}" — add at least 2 tracks for multi-track transition architecture.`,
    };
  }

  // Greedy nearest-neighbor minimizing BPM jumps + vocal clash while maximizing Camelot harmony
  const remaining = new Set(pool.map((t) => t.id));
  const byId = new Map(pool.map((t) => [t.id, t]));
  const ordered: TrackMetadata[] = [];

  // Start with lowest-BPM warm opener
  const opener = [...pool].sort((a, b) => a.bpm - b.bpm)[0];
  ordered.push(opener);
  remaining.delete(opener.id);

  const pairAnalysisCache = new Map<string, TransitionAnalysisResult>();
  const getPair = (a: TrackMetadata, b: TrackMetadata): TransitionAnalysisResult => {
    const k = `${a.id}->${b.id}`;
    const cached = pairAnalysisCache.get(k);
    if (cached) return cached;
    const res = analyzeTransitionCompatibility(
      a,
      b,
      pyramids[a.id],
      pyramids[b.id],
      overlapBars,
      'A',
      'B',
    );
    pairAnalysisCache.set(k, res);
    return res;
  };

  while (remaining.size > 0) {
    const cur = ordered[ordered.length - 1];
    let bestNext: TrackMetadata | null = null;
    let bestScore = Number.NEGATIVE_INFINITY;

    for (const candidateId of remaining) {
      const cand = byId.get(candidateId)!;
      const analysis = getPair(cur, cand);
      const bpmPenalty = Math.abs(cand.bpm - cur.bpm) * 2.2;
      const clashPenalty = analysis.vocalClashScore * 42;
      const score = analysis.harmonicScore - bpmPenalty - clashPenalty;
      if (score > bestScore) {
        bestScore = score;
        bestNext = cand;
      }
    }

    if (!bestNext) break;
    ordered.push(bestNext);
    remaining.delete(bestNext.id);
  }

  const transitions: SetTransitionPlan[] = [];
  let harmonicSum = 0;
  let maxClash = 0;

  for (let i = 0; i < ordered.length - 1; i++) {
    const fromT = ordered[i];
    const toT = ordered[i + 1];
    const analysis = getPair(fromT, toT);
    harmonicSum += analysis.harmonicScore;
    maxClash = Math.max(maxClash, analysis.resolvedVocalClashScore);

    transitions.push({
      index: i + 1,
      fromTrackId: fromT.id,
      toTrackId: toT.id,
      fromTitle: fromT.title,
      toTitle: toT.title,
      harmonicRelation: analysis.harmonicRelation,
      harmonicScore: analysis.harmonicScore,
      vocalClashScore: analysis.resolvedVocalClashScore,
      recommendedOutBar: analysis.recommendedOutBar,
      recommendedInBar: analysis.recommendedInBar,
      recommendedKeyShift: analysis.recommendedKeyShiftSemitones,
      recommendAutoCarve: analysis.recommendAutoCarve,
      overlapBars: analysis.overlapBars,
      rationale: analysis.rationale,
      points: analysis.points,
      choreographyLanes: analysis.choreographyLanes,
    });
  }

  const avgHarmonic = Math.round(harmonicSum / Math.max(1, transitions.length));
  return {
    orderedTrackIds: ordered.map((t) => t.id),
    transitions,
    averageHarmonicScore: avgHarmonic,
    maxVocalClashScore: Number(maxClash.toFixed(2)),
    summary: `Architected ${ordered.length}-track set (${transitions.length} transitions · ${avgHarmonic}% avg harmonic match · max clash ${Math.round(maxClash * 100)}%).`,
  };
}
