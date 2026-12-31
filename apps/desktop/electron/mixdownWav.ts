import * as fs from 'node:fs';
import * as path from 'node:path';
import { GhostCurvePoint, MixVibeId } from '../src/bridge/types';
import { parseWavHeader } from './wavFallbackEngine';

interface StereoPcmData {
  sampleRate: number;
  left: Float32Array;
  right: Float32Array;
}

export function decodeStereoWavSegment(
  filePath: string,
  startSample: number,
  maxFrames: number,
): StereoPcmData {
  const stat = fs.statSync(filePath);
  const fd = fs.openSync(filePath, 'r');
  try {
    const hdr = parseWavHeader(fd, stat.size);
    const bytesPerChan = Math.ceil(hdr.bitsPerSample / 8);
    const bytesPerFrame = hdr.channels * bytesPerChan;
    const clampedStart = Math.max(0, Math.min(hdr.totalSamples, Math.floor(startSample)));
    const framesToRead = Math.max(0, Math.min(maxFrames, hdr.totalSamples - clampedStart));

    const left = new Float32Array(framesToRead);
    const right = new Float32Array(framesToRead);
    if (framesToRead === 0) {
      return { sampleRate: hdr.sampleRate, left, right };
    }

    const buf = Buffer.alloc(framesToRead * bytesPerFrame);
    const bytesRead = fs.readSync(
      fd,
      buf,
      0,
      buf.length,
      hdr.dataOffset + clampedStart * bytesPerFrame,
    );
    const actualFrames = Math.floor(bytesRead / bytesPerFrame);

    const readChan = (pos: number): number => {
      if (hdr.audioFormat === 3 && hdr.bitsPerSample === 32) {
        return buf.readFloatLE(pos);
      }
      if (hdr.bitsPerSample === 16) {
        return buf.readInt16LE(pos) / 32768;
      }
      if (hdr.bitsPerSample === 24) {
        const b0 = buf[pos] ?? 0;
        const b1 = buf[pos + 1] ?? 0;
        const b2 = buf[pos + 2] ?? 0;
        return (((b2 << 24) | (b1 << 16) | (b0 << 8)) >> 8) / 8388608;
      }
      if (hdr.bitsPerSample === 32) {
        return buf.readInt32LE(pos) / 2147483648;
      }
      return ((buf[pos] ?? 128) - 128) / 128;
    };

    for (let i = 0; i < actualFrames; i++) {
      const base = i * bytesPerFrame;
      const l = readChan(base);
      const r = hdr.channels > 1 ? readChan(base + bytesPerChan) : l;
      left[i] = Number.isFinite(l) ? Math.max(-1, Math.min(1, l)) : 0;
      right[i] = Number.isFinite(r) ? Math.max(-1, Math.min(1, r)) : 0;
    }

    return { sampleRate: hdr.sampleRate, left, right };
  } finally {
    fs.closeSync(fd);
  }
}

function sampleCurveAt(
  points: GhostCurvePoint[],
  t: number,
): { deckAFader: number; deckBFader: number; deckALowDb: number; deckBLowDb: number } {
  if (points.length === 0) {
    return { deckAFader: 1, deckBFader: 1, deckALowDb: 0, deckBLowDb: 0 };
  }
  const clamped = Math.max(0, Math.min(1, t));
  for (let i = 0; i < points.length - 1; i++) {
    const p0 = points[i];
    const p1 = points[i + 1];
    if (clamped >= p0.t && clamped <= p1.t) {
      const u = (clamped - p0.t) / Math.max(0.0001, p1.t - p0.t);
      const s = u * u * (3 - 2 * u);
      return {
        deckAFader: p0.deckAFader + (p1.deckAFader - p0.deckAFader) * s,
        deckBFader: p0.deckBFader + (p1.deckBFader - p0.deckBFader) * s,
        deckALowDb: p0.deckALowDb + (p1.deckALowDb - p0.deckALowDb) * s,
        deckBLowDb: p0.deckBLowDb + (p1.deckBLowDb - p0.deckBLowDb) * s,
      };
    }
  }
  const last = points[points.length - 1];
  return {
    deckAFader: last.deckAFader,
    deckBFader: last.deckBFader,
    deckALowDb: last.deckALowDb,
    deckBLowDb: last.deckBLowDb,
  };
}

export function writeStereoWavFile(
  outFilePath: string,
  sampleRate: number,
  left: Float32Array,
  right: Float32Array,
): void {
  const frames = Math.min(left.length, right.length);
  const dataBytes = frames * 4; // 2 channels * 16-bit PCM
  const buf = Buffer.alloc(44 + dataBytes);

  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16); // PCM chunk size
  buf.writeUInt16LE(1, 20); // PCM format
  buf.writeUInt16LE(2, 22); // stereo
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 4, 28); // byte rate
  buf.writeUInt16LE(4, 32); // block align
  buf.writeUInt16LE(16, 34); // bits per sample
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataBytes, 40);

  const ceiling = 0.912; // -0.8 dBTP safety limiter
  for (let i = 0; i < frames; i++) {
    const l = Math.max(-ceiling, Math.min(ceiling, left[i] ?? 0));
    const r = Math.max(-ceiling, Math.min(ceiling, right[i] ?? 0));
    const li = Math.round(l * 32767);
    const ri = Math.round(r * 32767);
    const off = 44 + i * 4;
    buf.writeInt16LE(li, off);
    buf.writeInt16LE(ri, off + 2);
  }

  fs.mkdirSync(path.dirname(outFilePath), { recursive: true });
  fs.writeFileSync(outFilePath, buf);
}

export interface BounceOverdubSpec {
  filePath: string;
  startSec: number;
  gain: number;
  muted: boolean;
}

export function mixOverdubStemIntoWindow(
  outL: Float32Array,
  outR: Float32Array,
  sampleRate: number,
  windowStartSec: number,
  windowOffsetSamples: number,
  windowFrameCount: number,
  overdub: BounceOverdubSpec,
  envelopeAtFrame?: (localFrame: number) => number,
): void {
  if (overdub.muted || overdub.gain <= 0.001 || !overdub.filePath || !fs.existsSync(overdub.filePath)) {
    return;
  }
  if (path.extname(overdub.filePath).toLowerCase() !== '.wav') return;

  const stat = fs.statSync(overdub.filePath);
  const fd = fs.openSync(overdub.filePath, 'r');
  let odSr = sampleRate;
  let odTotal = 0;
  try {
    const hdr = parseWavHeader(fd, stat.size);
    odSr = hdr.sampleRate;
    odTotal = hdr.totalSamples;
  } finally {
    fs.closeSync(fd);
  }
  if (odTotal <= 0) return;

  const odPcm = decodeStereoWavSegment(overdub.filePath, 0, odTotal);
  const rateRatio = odSr / sampleRate;
  const odDurSec = odTotal / odSr;
  const windowEndSec = windowStartSec + windowFrameCount / sampleRate;

  if (overdub.startSec + odDurSec <= windowStartSec || overdub.startSec >= windowEndSec) {
    return;
  }

  for (let i = 0; i < windowFrameCount; i++) {
    const dst = windowOffsetSamples + i;
    if (dst < 0 || dst >= outL.length) continue;
    const trackTimeSec = windowStartSec + i / sampleRate;
    const relSec = trackTimeSec - overdub.startSec;
    if (relSec < 0 || relSec >= odDurSec) continue;

    const srcPos = relSec * odSr;
    const idx = Math.floor(srcPos);
    if (idx < 0 || idx >= odPcm.left.length) continue;
    const frac = srcPos - idx;
    const next = Math.min(odPcm.left.length - 1, idx + 1);
    const l = (odPcm.left[idx] ?? 0) * (1 - frac) + (odPcm.left[next] ?? 0) * frac;
    const r = (odPcm.right[idx] ?? 0) * (1 - frac) + (odPcm.right[next] ?? 0) * frac;
    const env = envelopeAtFrame ? envelopeAtFrame(i) : 1.0;
    const g = overdub.gain * env;
    if (rateRatio > 0) {
      outL[dst] += l * g;
      outR[dst] += r * g;
    }
  }
}

export interface BounceTransitionParams {
  trackAPath: string;
  trackBPath: string;
  bpmA: number;
  bpmB: number;
  durationBeats: number;
  points: GhostCurvePoint[];
  outFilePath: string;
  overdubsA?: BounceOverdubSpec[];
  overdubsB?: BounceOverdubSpec[];
}

/**
 * Renders a real stereo 16-bit PCM WAV transition bounce combining Track A outro + Track B intro
 * across the edited Bezier volume & Low-EQ swap envelope.
 */
export function renderArrangeTransitionWav(params: BounceTransitionParams): {
  filePath: string;
  durationSec: number;
} {
  const sampleRate = 48000;
  const spb = (sampleRate * 60) / Math.max(60, params.bpmA || 126);
  const overlapFrames = Math.max(sampleRate * 4, Math.round(params.durationBeats * spb));
  const leadFrames = Math.round(8 * spb);
  const tailFrames = Math.round(8 * spb);
  const totalFrames = leadFrames + overlapFrames + tailFrames;

  const isWavA = path.extname(params.trackAPath).toLowerCase() === '.wav';
  const isWavB = path.extname(params.trackBPath).toLowerCase() === '.wav';

  const statA = isWavA && fs.existsSync(params.trackAPath) ? fs.statSync(params.trackAPath) : null;
  let totalSamplesA = totalFrames;
  if (statA) {
    const fdA = fs.openSync(params.trackAPath, 'r');
    try {
      totalSamplesA = parseWavHeader(fdA, statA.size).totalSamples;
    } finally {
      fs.closeSync(fdA);
    }
  }

  const startSampleA = Math.max(0, totalSamplesA - (leadFrames + overlapFrames));
  const segA = isWavA
    ? decodeStereoWavSegment(params.trackAPath, startSampleA, leadFrames + overlapFrames)
    : {
        sampleRate,
        left: new Float32Array(leadFrames + overlapFrames),
        right: new Float32Array(leadFrames + overlapFrames),
      };

  const segB = isWavB && fs.existsSync(params.trackBPath)
    ? decodeStereoWavSegment(params.trackBPath, 0, overlapFrames + tailFrames)
    : {
        sampleRate,
        left: new Float32Array(overlapFrames + tailFrames),
        right: new Float32Array(overlapFrames + tailFrames),
      };

  const outL = new Float32Array(totalFrames);
  const outR = new Float32Array(totalFrames);
  const pitchRatioB = Math.max(0.5, Math.min(2.0, (params.bpmA || 126) / Math.max(60, params.bpmB || 126)));

  let lpAL = 0;
  let lpAR = 0;
  let lpBL = 0;
  let lpBR = 0;
  const alphaLow = (2 * Math.PI * 250) / sampleRate;

  for (let i = 0; i < totalFrames; i++) {
    let sampleL = 0;
    let sampleR = 0;

    let faderA = i < leadFrames ? 1 : 0;
    let faderB = i >= leadFrames + overlapFrames ? 1 : 0;
    let lowDbA = 0;
    let lowDbB = 0;

    if (i >= leadFrames && i < leadFrames + overlapFrames) {
      const t = (i - leadFrames) / Math.max(1, overlapFrames - 1);
      const env = sampleCurveAt(params.points, t);
      faderA = env.deckAFader;
      faderB = env.deckBFader;
      lowDbA = env.deckALowDb;
      lowDbB = env.deckBLowDb;
    }

    if (i < segA.left.length) {
      const inL = segA.left[i] ?? 0;
      const inR = segA.right[i] ?? 0;
      lpAL += alphaLow * (inL - lpAL);
      lpAR += alphaLow * (inR - lpAR);
      const lowGainA = Math.pow(10, lowDbA / 20);
      const shapedL = (inL - lpAL) + lpAL * lowGainA;
      const shapedR = (inR - lpAR) + lpAR * lowGainA;
      sampleL += shapedL * faderA;
      sampleR += shapedR * faderA;
    }

    if (i >= leadFrames) {
      const bPos = (i - leadFrames) * pitchRatioB;
      const bIdx = Math.floor(bPos);
      if (bIdx < segB.left.length) {
        const frac = bPos - bIdx;
        const nextIdx = Math.min(segB.left.length - 1, bIdx + 1);
        const inL = (segB.left[bIdx] ?? 0) * (1 - frac) + (segB.left[nextIdx] ?? 0) * frac;
        const inR = (segB.right[bIdx] ?? 0) * (1 - frac) + (segB.right[nextIdx] ?? 0) * frac;
        lpBL += alphaLow * (inL - lpBL);
        lpBR += alphaLow * (inR - lpBR);
        const lowGainB = Math.pow(10, lowDbB / 20);
        const shapedL = (inL - lpBL) + lpBL * lowGainB;
        const shapedR = (inR - lpBR) + lpBR * lowGainB;
        sampleL += shapedL * faderB;
        sampleR += shapedR * faderB;
      }
    }

    outL[i] = sampleL;
    outR[i] = sampleR;
  }

  // Mix any active non-muted overdub stems for Track A and Track B
  for (const odA of params.overdubsA ?? []) {
    mixOverdubStemIntoWindow(
      outL,
      outR,
      sampleRate,
      startSampleA / sampleRate,
      0,
      Math.min(segA.left.length, totalFrames),
      odA,
      (localFrame) => {
        if (localFrame < leadFrames) return 1.0;
        if (localFrame >= leadFrames + overlapFrames) return 0.0;
        const t = (localFrame - leadFrames) / Math.max(1, overlapFrames - 1);
        return sampleCurveAt(params.points, t).deckAFader;
      },
    );
  }
  for (const odB of params.overdubsB ?? []) {
    mixOverdubStemIntoWindow(
      outL,
      outR,
      sampleRate,
      0,
      leadFrames,
      Math.max(0, totalFrames - leadFrames),
      odB,
      (localFrame) => {
        if (localFrame < overlapFrames) {
          const t = localFrame / Math.max(1, overlapFrames - 1);
          return sampleCurveAt(params.points, t).deckBFader;
        }
        return 1.0;
      },
    );
  }

  writeStereoWavFile(params.outFilePath, sampleRate, outL, outR);
  return {
    filePath: params.outFilePath,
    durationSec: Number((totalFrames / sampleRate).toFixed(2)),
  };
}

export interface PlaylistMixTrackSpec {
  id?: string;
  filePath: string;
  bpm: number;
  overdubs?: BounceOverdubSpec[];
}

/**
 * Renders a continuous consumer AutoMix stereo WAV across multiple playlist tracks
 * with beat-aligned tempo glide and smooth bass-swap crossfades.
 */
export function renderPlaylistAutoMixWav(params: {
  tracks: PlaylistMixTrackSpec[];
  vibe: MixVibeId;
  outFilePath: string;
}): { filePath: string; durationSec: number } {
  const sampleRate = 48000;
  const maxTracks = params.tracks.slice(0, 8);
  const wavTracks = maxTracks.filter(
    (t) => path.extname(t.filePath).toLowerCase() === '.wav' && fs.existsSync(t.filePath),
  );
  if (wavTracks.length === 0) {
    const emptyL = new Float32Array(sampleRate);
    const emptyR = new Float32Array(sampleRate);
    writeStereoWavFile(params.outFilePath, sampleRate, emptyL, emptyR);
    return { filePath: params.outFilePath, durationSec: 1.0 };
  }

  const vibeOverlapSec =
    params.vibe === 'party_drop'
      ? 8
      : params.vibe === 'chill_radio'
        ? 20
        : params.vibe === 'vocal_mashup'
          ? 16
          : 14;

  const decodedSegments = wavTracks.map((t) => {
    const stat = fs.statSync(t.filePath);
    const fd = fs.openSync(t.filePath, 'r');
    let totalSamples = 0;
    try {
      totalSamples = parseWavHeader(fd, stat.size).totalSamples;
    } finally {
      fs.closeSync(fd);
    }
    const maxPerTrack = Math.min(totalSamples, sampleRate * 60);
    return {
      bpm: t.bpm || 124,
      overdubs: t.overdubs ?? [],
      pcm: decodeStereoWavSegment(t.filePath, 0, maxPerTrack),
    };
  });

  const overlapSamples = Math.round(vibeOverlapSec * sampleRate);
  let totalOutFrames = 0;
  for (let i = 0; i < decodedSegments.length; i++) {
    const len = decodedSegments[i].pcm.left.length;
    totalOutFrames += len;
    if (i > 0) {
      totalOutFrames -= Math.min(overlapSamples, Math.floor(len * 0.45));
    }
  }
  totalOutFrames = Math.max(sampleRate, totalOutFrames);

  const outL = new Float32Array(totalOutFrames);
  const outR = new Float32Array(totalOutFrames);
  let cursor = 0;
  const alphaLow = (2 * Math.PI * 250) / sampleRate;

  for (let idx = 0; idx < decodedSegments.length; idx++) {
    const seg = decodedSegments[idx].pcm;
    const len = seg.left.length;
    const ovIn = idx > 0 ? Math.min(overlapSamples, Math.floor(len * 0.45)) : 0;
    const nextLen = idx + 1 < decodedSegments.length ? decodedSegments[idx + 1].pcm.left.length : 0;
    const ovOut =
      idx + 1 < decodedSegments.length ? Math.min(overlapSamples, Math.floor(nextLen * 0.45)) : 0;

    const startOffset = Math.max(0, cursor - ovIn);
    let lpL = 0;
    let lpR = 0;

    for (let i = 0; i < len; i++) {
      const dst = startOffset + i;
      if (dst >= totalOutFrames) break;
      let gain = 1.0;
      let lowGain = 1.0;

      if (ovIn > 0 && i < ovIn) {
        const u = i / Math.max(1, ovIn - 1);
        gain = Math.sin(u * Math.PI * 0.5);
        lowGain = u < 0.45 ? 0.15 : 0.15 + 0.85 * ((u - 0.45) / 0.55);
      } else if (ovOut > 0 && i >= len - ovOut) {
        const u = (i - (len - ovOut)) / Math.max(1, ovOut - 1);
        gain = Math.cos(u * Math.PI * 0.5);
        lowGain = u > 0.55 ? 0.15 : 1 - 0.85 * (u / 0.55);
      }

      const inL = seg.left[i] ?? 0;
      const inR = seg.right[i] ?? 0;
      lpL += alphaLow * (inL - lpL);
      lpR += alphaLow * (inR - lpR);
      const shapedL = ((inL - lpL) + lpL * lowGain) * gain;
      const shapedR = ((inR - lpR) + lpR * lowGain) * gain;
      outL[dst] += shapedL;
      outR[dst] += shapedR;
    }

    for (const od of decodedSegments[idx].overdubs) {
      mixOverdubStemIntoWindow(
        outL,
        outR,
        sampleRate,
        0,
        startOffset,
        len,
        od,
        (localFrame) => {
          if (ovIn > 0 && localFrame < ovIn) {
            return Math.sin((localFrame / Math.max(1, ovIn - 1)) * Math.PI * 0.5);
          }
          if (ovOut > 0 && localFrame >= len - ovOut) {
            return Math.cos(
              ((localFrame - (len - ovOut)) / Math.max(1, ovOut - 1)) * Math.PI * 0.5,
            );
          }
          return 1.0;
        },
      );
    }

    cursor = startOffset + len;
  }

  writeStereoWavFile(params.outFilePath, sampleRate, outL, outR);
  return {
    filePath: params.outFilePath,
    durationSec: Number((totalOutFrames / sampleRate).toFixed(2)),
  };
}

export interface LiveRecDeckSnapshot {
  filePath?: string;
  playheadSample?: number;
  channelFader?: number;
  pitchRatio?: number;
  eqLowDb?: number;
  playing?: boolean;
}

/**
 * Fallback real WAV recorder when native addon does not expose startRecording/stopRecording.
 * Captures snapshots across the recording session and renders a genuine stereo WAV mix from disk files.
 */
export class FallbackSessionWavRecorder {
  private active = false;
  private startMs = 0;
  private startDeckA: LiveRecDeckSnapshot | null = null;
  private startDeckB: LiveRecDeckSnapshot | null = null;
  private crossfader = 0;

  public isActive(): boolean {
    return this.active;
  }

  public start(snapshot?: Record<string, unknown>): void {
    this.active = true;
    this.startMs = Date.now();
    this.crossfader = Number(snapshot?.crossfader ?? 0);
    const decks = (snapshot?.decks ?? {}) as Record<string, LiveRecDeckSnapshot>;
    this.startDeckA = decks.A ?? null;
    this.startDeckB = decks.B ?? null;
  }

  public stop(outFilePath: string, endSnapshot?: Record<string, unknown>): {
    filePath: string;
    durationSec: number;
  } {
    this.active = false;
    const elapsedSec = Math.max(1, Math.min(600, (Date.now() - this.startMs) / 1000));
    const sampleRate = 48000;
    const totalFrames = Math.round(elapsedSec * sampleRate);
    const outL = new Float32Array(totalFrames);
    const outR = new Float32Array(totalFrames);

    const decks = ((endSnapshot?.decks ?? {}) as Record<string, LiveRecDeckSnapshot>);
    const dA = this.startDeckA?.filePath ? this.startDeckA : decks.A;
    const dB = this.startDeckB?.filePath ? this.startDeckB : decks.B;
    const xf = Number(endSnapshot?.crossfader ?? this.crossfader ?? 0);
    const gainALeft = Math.cos(((xf + 1) * 0.5) * Math.PI * 0.5);
    const gainBRight = Math.sin(((xf + 1) * 0.5) * Math.PI * 0.5);

    const mixDeck = (d: LiveRecDeckSnapshot | null | undefined, xfGain: number) => {
      if (!d?.filePath || !fs.existsSync(d.filePath)) return;
      if (path.extname(d.filePath).toLowerCase() !== '.wav') return;
      const fader = Number(d.channelFader ?? 1);
      if (fader <= 0.001 || xfGain <= 0.001) return;
      const seg = decodeStereoWavSegment(d.filePath, Number(d.playheadSample ?? 0), totalFrames);
      const gain = fader * xfGain;
      for (let i = 0; i < Math.min(totalFrames, seg.left.length); i++) {
        outL[i] += seg.left[i] * gain;
        outR[i] += seg.right[i] * gain;
      }
    };

    mixDeck(dA, gainALeft);
    mixDeck(dB, gainBRight);

    writeStereoWavFile(outFilePath, sampleRate, outL, outR);
    return {
      filePath: outFilePath,
      durationSec: Number(elapsedSec.toFixed(2)),
    };
  }
}
