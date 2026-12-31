import * as fs from 'node:fs';
import * as path from 'node:path';
import {
  EngineHealthSnapshot,
  MipmapLevelData,
  MipmapLevelSamples,
  PhraseSegment,
  TrackMetadata,
  TrackMipmapPyramid,
} from '../src/bridge/types';

export interface ParsedWavHeader {
  audioFormat: number; // 1 = PCM, 3 = IEEE Float
  channels: number;
  sampleRate: number;
  bitsPerSample: number;
  dataOffset: number;
  dataByteLength: number;
  totalSamples: number;
}

const MIPMAP_LEVELS: readonly MipmapLevelSamples[] = [128, 512, 4096, 32768] as const;
const SUPPORTED_AUDIO_EXTS = new Set(['.wav', '.mp3', '.flac', '.ogg', '.m4a']);
const MAX_AUTO_SCAN_BYTES = 250 * 1024 * 1024;

const TRACK_CURATION_DEFAULTS: Record<
  string,
  { title: string; artist: string; bpm: number; camelotKey: string; lufs: number; dbtp: number }
> = {
  'track1.wav': {
    title: 'Obsidian Pulse (Original Club Mix)',
    artist: 'Kessler & Vance',
    bpm: 126.0,
    camelotKey: '8A',
    lufs: -13.8,
    dbtp: -1.1,
  },
  'track2.wav': {
    title: 'Subterranean Drift (Dub Tool)',
    artist: 'Mira Solis',
    bpm: 126.0,
    camelotKey: '9A',
    lufs: -14.1,
    dbtp: -1.0,
  },
  'cuedeck_demo_v3_midnight_drive.wav': {
    title: 'Midnight Drive',
    artist: 'CueDeck Sessions',
    bpm: 124.0,
    camelotKey: '8A',
    lufs: -13.8,
    dbtp: -1.1,
  },
  'cuedeck_demo_v3_velvet_horizon.wav': {
    title: 'Velvet Horizon',
    artist: 'CueDeck Sessions',
    bpm: 126.0,
    camelotKey: '9A',
    lufs: -14.0,
    dbtp: -1.0,
  },
  'cuedeck_demo_v3_solar_echo.wav': {
    title: 'Solar Echo',
    artist: 'CueDeck Sessions',
    bpm: 128.0,
    camelotKey: '10A',
    lufs: -13.9,
    dbtp: -1.1,
  },
  'cuedeck_demo_obsidian_pulse.wav': {
    title: 'Obsidian Pulse (Demo Club Mix)',
    artist: 'CueDeck Sound Lab',
    bpm: 124.0,
    camelotKey: '8A',
    lufs: -14.0,
    dbtp: -1.1,
  },
  'cuedeck_demo_subterranean_drift.wav': {
    title: 'Subterranean Drift (Demo Dub Tool)',
    artist: 'CueDeck Sound Lab',
    bpm: 128.0,
    camelotKey: '9A',
    lufs: -14.2,
    dbtp: -1.0,
  },
};

export function parseWavHeader(fd: number, fileSize: number): ParsedWavHeader {
  const headerBuf = Buffer.alloc(Math.min(4096, fileSize));
  fs.readSync(fd, headerBuf, 0, headerBuf.length, 0);

  const riff = headerBuf.toString('ascii', 0, 4);
  const wave = headerBuf.toString('ascii', 8, 12);
  if (riff !== 'RIFF' || wave !== 'WAVE') {
    throw new Error('Invalid RIFF/WAVE header');
  }

  let offset = 12;
  let audioFormat = 1;
  let channels = 2;
  let sampleRate = 48000;
  let bitsPerSample = 16;
  let dataOffset = 44;
  let dataByteLength = Math.max(0, fileSize - 44);

  while (offset + 8 <= headerBuf.length) {
    const chunkId = headerBuf.toString('ascii', offset, offset + 4);
    const chunkSize = headerBuf.readUInt32LE(offset + 4);
    const chunkDataStart = offset + 8;

    if (chunkId === 'fmt ' && chunkDataStart + 16 <= headerBuf.length) {
      audioFormat = headerBuf.readUInt16LE(chunkDataStart);
      channels = Math.max(1, headerBuf.readUInt16LE(chunkDataStart + 2));
      sampleRate = Math.max(8000, headerBuf.readUInt32LE(chunkDataStart + 4));
      bitsPerSample = Math.max(8, headerBuf.readUInt16LE(chunkDataStart + 14));
    } else if (chunkId === 'data') {
      dataOffset = chunkDataStart;
      dataByteLength = Math.min(chunkSize, Math.max(0, fileSize - chunkDataStart));
      break;
    }

    offset = chunkDataStart + chunkSize + (chunkSize % 2);
  }

  const bytesPerSampleFrame = Math.max(1, channels * Math.ceil(bitsPerSample / 8));
  const totalSamples = Math.floor(dataByteLength / bytesPerSampleFrame);

  return {
    audioFormat,
    channels,
    sampleRate,
    bitsPerSample,
    dataOffset,
    dataByteLength,
    totalSamples,
  };
}

function readMonoSampleAt(
  buf: Buffer,
  byteOffset: number,
  channels: number,
  bitsPerSample: number,
  audioFormat: number,
): number {
  const bytesPerChan = Math.ceil(bitsPerSample / 8);
  if (byteOffset + bytesPerChan * channels > buf.length) {
    return 0;
  }

  let sum = 0;
  for (let ch = 0; ch < channels; ch++) {
    const pos = byteOffset + ch * bytesPerChan;
    let val = 0;
    if (audioFormat === 3 && bitsPerSample === 32) {
      val = buf.readFloatLE(pos);
    } else if (bitsPerSample === 16) {
      val = buf.readInt16LE(pos) / 32768;
    } else if (bitsPerSample === 24) {
      const b0 = buf[pos] ?? 0;
      const b1 = buf[pos + 1] ?? 0;
      const b2 = buf[pos + 2] ?? 0;
      const signed = ((b2 << 24) | (b1 << 16) | (b0 << 8)) >> 8;
      val = signed / 8388608;
    } else if (bitsPerSample === 32) {
      val = buf.readInt32LE(pos) / 2147483648;
    } else {
      val = ((buf[pos] ?? 128) - 128) / 128;
    }
    sum += Number.isFinite(val) ? Math.max(-1, Math.min(1, val)) : 0;
  }
  return sum / channels;
}

export function buildPhrases(totalSamples: number): PhraseSegment[] {
  const s = Math.max(48000, totalSamples);
  return [
    { label: 'Intro', startSample: 0, endSample: Math.floor(s * 0.14) },
    { label: 'Build', startSample: Math.floor(s * 0.14), endSample: Math.floor(s * 0.28) },
    { label: 'Drop', startSample: Math.floor(s * 0.28), endSample: Math.floor(s * 0.56) },
    { label: 'Breakdown', startSample: Math.floor(s * 0.56), endSample: Math.floor(s * 0.72) },
    { label: 'Drop', startSample: Math.floor(s * 0.72), endSample: Math.floor(s * 0.86) },
    { label: 'Outro', startSample: Math.floor(s * 0.86), endSample: s },
  ];
}

function prettifyTitle(fileName: string): { title: string; artist: string } {
  const stem = fileName.replace(/\.(wav|mp3|flac|ogg|m4a)$/i, '');
  const parts = stem.split(/\s+-\s+/);
  if (parts.length >= 2) {
    return {
      artist: parts[0].trim(),
      title: parts.slice(1).join(' - ').trim(),
    };
  }
  return {
    title: stem.replace(/[_]+/g, ' ').trim(),
    artist: 'Local Library',
  };
}

function deriveTrackId(fullPath: string): string {
  const base = path.basename(fullPath).replace(/\.(wav|mp3|flac|ogg|m4a)$/i, '');
  // Keep deterministic short IDs for built-in tracks, collision-safe hash suffix for external paths
  const normalized = path.resolve(fullPath).toLowerCase();
  if (normalized.includes(`${path.sep}tracks${path.sep}`)) {
    return base;
  }
  let hash = 0;
  for (let i = 0; i < normalized.length; i++) {
    hash = ((hash << 5) - hash + normalized.charCodeAt(i)) | 0;
  }
  return `${base}_${Math.abs(hash).toString(36)}`;
}

export class WavFallbackEngine {
  private readonly watchedFolders = new Set<string>();
  private readonly importedFiles = new Set<string>();
  private readonly trackById = new Map<string, TrackMetadata>();
  private readonly mipmapCache = new Map<string, TrackMipmapPyramid>();

  constructor(tracksDir: string) {
    if (tracksDir) {
      this.watchedFolders.add(path.resolve(tracksDir));
    }
  }

  public getWatchedFolders(): string[] {
    return Array.from(this.watchedFolders);
  }

  public addWatchedFolder(folderPath: string): void {
    const resolved = path.resolve(folderPath);
    if (fs.existsSync(resolved)) {
      this.watchedFolders.add(resolved);
    }
  }

  /**
   * Scans root + 1 subfolder level (up to maxFiles audio tracks), skipping CueDeck Recordings.
   */
  public addMusicFolderShallow(musicDir: string, maxFiles = 60): number {
    const resolved = path.resolve(musicDir);
    if (!fs.existsSync(resolved)) return 0;

    const collected: string[] = [];
    const scanDir = (dir: string, depth: number) => {
      if (collected.length >= maxFiles) return;
      let entries: fs.Dirent[];
      try {
        entries = fs.readdirSync(dir, { withFileTypes: true });
      } catch {
        return;
      }
      for (const ent of entries) {
        if (collected.length >= maxFiles) break;
        const full = path.join(dir, ent.name);
        if (ent.isFile()) {
          const ext = path.extname(ent.name).toLowerCase();
          if (SUPPORTED_AUDIO_EXTS.has(ext)) {
            try {
              const st = fs.statSync(full);
              if (st.size <= MAX_AUTO_SCAN_BYTES) {
                collected.push(full);
              }
            } catch {
              // Ignore unreadable file
            }
          }
        } else if (ent.isDirectory() && depth === 0) {
          const lowerName = ent.name.toLowerCase();
          if (lowerName === 'cuedeck recordings' || ent.name.startsWith('.')) {
            continue;
          }
          scanDir(full, depth + 1);
        }
      }
    };

    scanDir(resolved, 0);
    for (const file of collected) {
      this.importedFiles.add(file);
    }
    return collected.length;
  }

  public async addMusicFolderShallowAsync(musicDir: string, maxFiles = 60): Promise<number> {
    const resolved = path.resolve(musicDir);
    if (!fs.existsSync(resolved)) return 0;

    const collected: string[] = [];
    const scanDir = async (dir: string, depth: number): Promise<void> => {
      if (collected.length >= maxFiles) return;
      let entries: fs.Dirent[];
      try {
        entries = await fs.promises.readdir(dir, { withFileTypes: true });
      } catch {
        return;
      }
      for (const ent of entries) {
        if (collected.length >= maxFiles) break;
        const full = path.join(dir, ent.name);
        if (ent.isFile()) {
          const ext = path.extname(ent.name).toLowerCase();
          if (SUPPORTED_AUDIO_EXTS.has(ext)) {
            try {
              const st = await fs.promises.stat(full);
              if (st.size <= MAX_AUTO_SCAN_BYTES) {
                collected.push(full);
              }
            } catch {
              // Ignore unreadable file
            }
          }
        } else if (ent.isDirectory() && depth === 0) {
          const lowerName = ent.name.toLowerCase();
          if (lowerName === 'cuedeck recordings' || ent.name.startsWith('.')) {
            continue;
          }
          await scanDir(full, depth + 1);
        }
      }
    };

    await scanDir(resolved, 0);
    for (const file of collected) {
      this.importedFiles.add(file);
    }
    return collected.length;
  }

  public addImportedPaths(paths: string[]): TrackMetadata[] {
    const added: TrackMetadata[] = [];
    for (const p of paths) {
      if (!p) continue;
      const resolved = path.resolve(p);
      if (!fs.existsSync(resolved)) continue;
      const stat = fs.statSync(resolved);
      if (stat.isDirectory()) {
        this.watchedFolders.add(resolved);
      } else if (stat.isFile()) {
        const ext = path.extname(resolved).toLowerCase();
        if (SUPPORTED_AUDIO_EXTS.has(ext)) {
          this.importedFiles.add(resolved);
          const meta = this.inspectAudioFile(resolved);
          if (meta) {
            this.trackById.set(meta.id, meta);
            added.push(meta);
          }
        }
      }
    }
    return added;
  }

  public getStatus(): EngineHealthSnapshot {
    const audioDriver: EngineHealthSnapshot['audioDriver'] =
      process.platform === 'darwin'
        ? 'CoreAudio (macOS)'
        : process.platform === 'linux'
          ? 'PipeWire / ALSA'
          : 'WASAPI Shared';
    return {
      backendName: 'Node WAV Mipmap Simulation Bridge',
      audioDriver,
      sampleRateHz: 48000,
      bufferFrames: 128,
      roundTripLatencyMs: 2.67,
      xrunCount: 0,
      masterIntegratedLufs: -14.0,
      masterShortTermLufs: -13.9,
      masterMomentaryLufs: -13.6,
      masterTruePeakDbtp: -1.0,
      phaseCorrelation: 0.88,
      sharedArrayBufferActive: typeof SharedArrayBuffer !== 'undefined',
      watchedFolders: this.getWatchedFolders(),
    };
  }

  public listTracks(): TrackMetadata[] {
    const discoveredPaths = new Map<string, string>();

    for (const dir of this.watchedFolders) {
      if (!fs.existsSync(dir)) continue;
      try {
        const entries = fs.readdirSync(dir, { withFileTypes: true });
        for (const ent of entries) {
          if (!ent.isFile()) continue;
          const ext = path.extname(ent.name).toLowerCase();
          if (!SUPPORTED_AUDIO_EXTS.has(ext)) continue;
          const fullPath = path.join(dir, ent.name);
          discoveredPaths.set(path.resolve(fullPath).toLowerCase(), fullPath);
        }
      } catch {
        // Ignore unreadable folder
      }
    }

    for (const filePath of this.importedFiles) {
      if (fs.existsSync(filePath)) {
        discoveredPaths.set(path.resolve(filePath).toLowerCase(), filePath);
      }
    }

    const sortedPaths = Array.from(discoveredPaths.values()).sort((a, b) => {
      const ba = path.basename(a);
      const bb = path.basename(b);
      if (ba === 'track1.wav') return -1;
      if (bb === 'track1.wav') return 1;
      if (ba === 'track2.wav') return -1;
      if (bb === 'track2.wav') return 1;
      return ba.localeCompare(bb);
    });

    const tracks: TrackMetadata[] = [];
    for (const fullPath of sortedPaths) {
      const existing = Array.from(this.trackById.values()).find(
        (t) => path.resolve(t.filePath).toLowerCase() === path.resolve(fullPath).toLowerCase(),
      );
      if (existing) {
        tracks.push(existing);
        continue;
      }
      const meta = this.inspectAudioFile(fullPath);
      if (meta) {
        this.trackById.set(meta.id, meta);
        tracks.push(meta);
      }
    }

    return tracks;
  }

  public getTrackById(trackId: string): TrackMetadata | undefined {
    if (!this.trackById.has(trackId)) {
      this.listTracks();
    }
    return this.trackById.get(trackId);
  }

  private inspectAudioFile(fullPath: string): TrackMetadata | null {
    const fileName = path.basename(fullPath);
    const ext = path.extname(fileName).toLowerCase();
    const curated = TRACK_CURATION_DEFAULTS[fileName.toLowerCase()];
    const pretty = prettifyTitle(fileName);
    const id = deriveTrackId(fullPath);

    if (ext === '.wav') {
      try {
        const stat = fs.statSync(fullPath);
        const fd = fs.openSync(fullPath, 'r');
        try {
          const hdr = parseWavHeader(fd, stat.size);
          const durationSeconds = hdr.totalSamples / hdr.sampleRate;
          const microWaveform = this.computeMicroWaveform(fd, hdr, 40);

          return {
            id,
            filePath: fullPath,
            fileName,
            title: curated?.title ?? pretty.title,
            artist: curated?.artist ?? pretty.artist,
            sampleRate: hdr.sampleRate,
            channels: hdr.channels,
            bitsPerSample: hdr.bitsPerSample,
            totalSamples: hdr.totalSamples,
            durationSeconds,
            bpm: curated?.bpm ?? 126.0,
            camelotKey: curated?.camelotKey ?? '8A',
            integratedLufs: curated?.lufs ?? -14.0,
            truePeakDbtp: curated?.dbtp ?? -1.0,
            bitrateKbps: Math.round((hdr.sampleRate * hdr.channels * hdr.bitsPerSample) / 1000),
            gridOffsetMs: 0,
            stemsReady: true,
            phrases: buildPhrases(hdr.totalSamples),
            microWaveform,
          };
        } finally {
          fs.closeSync(fd);
        }
      } catch {
        return null;
      }
    }

    // Non-WAV audio formats (.mp3, .flac, .ogg, .m4a): decoded cleanly by Rust symphonia on load
    try {
      const stat = fs.statSync(fullPath);
      const approxSec = Math.max(30, Math.round(stat.size / 40000));
      const totalSamples = approxSec * 48000;
      return {
        id,
        filePath: fullPath,
        fileName,
        title: curated?.title ?? pretty.title,
        artist: curated?.artist ?? pretty.artist,
        sampleRate: 48000,
        channels: 2,
        bitsPerSample: 24,
        totalSamples,
        durationSeconds: approxSec,
        bpm: curated?.bpm ?? 126.0,
        camelotKey: curated?.camelotKey ?? '8A',
        integratedLufs: curated?.lufs ?? -14.0,
        truePeakDbtp: curated?.dbtp ?? -1.0,
        bitrateKbps: 320,
        gridOffsetMs: 0,
        stemsReady: false,
        phrases: buildPhrases(totalSamples),
        microWaveform: new Array(120).fill(0.32),
      };
    } catch {
      return null;
    }
  }

  private computeMicroWaveform(fd: number, hdr: ParsedWavHeader, columns: number): number[] {
    const out: number[] = [];
    const bytesPerFrame = hdr.channels * Math.ceil(hdr.bitsPerSample / 8);
    const chunkBuf = Buffer.alloc(bytesPerFrame * 64);

    for (let c = 0; c < columns; c++) {
      const startFrame = Math.floor((c / columns) * hdr.totalSamples);
      const bytePos = hdr.dataOffset + startFrame * bytesPerFrame;
      const bytesRead = fs.readSync(fd, chunkBuf, 0, chunkBuf.length, bytePos);
      const framesRead = Math.floor(bytesRead / bytesPerFrame);

      let lowLp = 0;
      let midLp = 0;
      let lowAcc = 0;
      let midAcc = 0;
      let highAcc = 0;

      for (let i = 0; i < framesRead; i++) {
        const s = readMonoSampleAt(
          chunkBuf,
          i * bytesPerFrame,
          hdr.channels,
          hdr.bitsPerSample,
          hdr.audioFormat,
        );
        lowLp += 0.08 * (s - lowLp);
        midLp += 0.35 * (s - midLp);
        const bandLow = lowLp;
        const bandMid = midLp - lowLp;
        const bandHigh = s - midLp;
        lowAcc += bandLow * bandLow;
        midAcc += bandMid * bandMid;
        highAcc += bandHigh * bandHigh;
      }

      const denom = Math.max(1, framesRead);
      out.push(
        Math.min(1, Math.sqrt(lowAcc / denom) * 2.4),
        Math.min(1, Math.sqrt(midAcc / denom) * 2.6),
        Math.min(1, Math.sqrt(highAcc / denom) * 3.0),
      );
    }

    return out;
  }

  public loadTrackMipmaps(trackId: string): TrackMipmapPyramid {
    const cached = this.mipmapCache.get(trackId);
    if (cached) {
      return cached;
    }

    const track = this.getTrackById(trackId);
    if (!track || !fs.existsSync(track.filePath)) {
      throw new Error(`Track not found: ${trackId}`);
    }

    if (path.extname(track.filePath).toLowerCase() !== '.wav') {
      const l0Texels = Math.max(1, Math.ceil(track.totalSamples / 128));
      const l0Buffer = new ArrayBuffer(l0Texels * 6 * Float32Array.BYTES_PER_ELEMENT);
      const l0 = new Float32Array(l0Buffer);
      const levels = {
        128: { samplesPerTexel: 128 as MipmapLevelSamples, texelCount: l0Texels, buffer: l0Buffer },
        512: downsampleMipmapLevel(l0, l0Texels, 4, 512),
        4096: downsampleMipmapLevel(l0, l0Texels, 32, 4096),
        32768: downsampleMipmapLevel(l0, l0Texels, 256, 32768),
      };
      const pyramid: TrackMipmapPyramid = {
        trackId,
        sampleRate: track.sampleRate,
        totalSamples: track.totalSamples,
        levels,
        source: 'ipc-wav',
      };
      this.mipmapCache.set(trackId, pyramid);
      return pyramid;
    }

    const stat = fs.statSync(track.filePath);
    const fd = fs.openSync(track.filePath, 'r');

    try {
      const hdr = parseWavHeader(fd, stat.size);
      const bytesPerFrame = hdr.channels * Math.ceil(hdr.bitsPerSample / 8);

      const l0Texels = Math.max(1, Math.ceil(hdr.totalSamples / 128));
      const l0Buffer = new ArrayBuffer(l0Texels * 6 * Float32Array.BYTES_PER_ELEMENT);
      const l0 = new Float32Array(l0Buffer);

      // Bounded strided WAV envelope sampling: <= 256 x 2 KB chunks (<= 512 KB total I/O, < 3 ms even on 200 MB+ WAVs)
      const bucketCount = Math.min(256, l0Texels);
      const chunkBytes = Math.max(bytesPerFrame, Math.min(2048, bytesPerFrame * 128));
      const alignedChunkBytes = Math.floor(chunkBytes / bytesPerFrame) * bytesPerFrame;
      const readBuf = Buffer.alloc(alignedChunkBytes);
      const buckets = new Float32Array(bucketCount * 6);

      let lowState = 0;
      let midState = 0;
      const alphaLow = Math.min(0.25, (2 * Math.PI * 250) / hdr.sampleRate);
      const alphaMid = Math.min(0.65, (2 * Math.PI * 4000) / hdr.sampleRate);

      for (let b = 0; b < bucketCount; b++) {
        const startFrame = Math.floor((b / bucketCount) * hdr.totalSamples);
        const byteOffset = hdr.dataOffset + startFrame * bytesPerFrame;
        const maxBytes = Math.min(
          readBuf.length,
          Math.max(0, hdr.dataByteLength - startFrame * bytesPerFrame),
        );
        const bytesRead = maxBytes > 0 ? fs.readSync(fd, readBuf, 0, maxBytes, byteOffset) : 0;
        const framesAvailable = Math.floor(bytesRead / bytesPerFrame);

        let minLow = 0;
        let maxLow = 0;
        let midSq = 0;
        let highSq = 0;
        let bassSq = 0;
        let vocalSq = 0;
        let sampled = 0;
        for (let f = 0; f < framesAvailable; f += 2) {
          const s = readMonoSampleAt(
            readBuf,
            f * bytesPerFrame,
            hdr.channels,
            hdr.bitsPerSample,
            hdr.audioFormat,
          );
          lowState += alphaLow * (s - lowState);
          midState += alphaMid * (s - midState);
          const low = lowState;
          const mid = midState - lowState;
          const high = s - midState;

          if (s < minLow) minLow = s;
          if (s > maxLow) maxLow = s;
          bassSq += low * low;
          midSq += mid * mid;
          highSq += high * high;
          vocalSq += (mid * 0.8 + high * 0.2) * (mid * 0.8 + high * 0.2);
          sampled++;
        }

        const inv = 1 / Math.max(1, sampled);
        const bd = b * 6;
        buckets[bd + 0] = minLow;
        buckets[bd + 1] = maxLow;
        buckets[bd + 2] = Math.min(1, Math.sqrt(midSq * inv) * 2.2);
        buckets[bd + 3] = Math.min(1, Math.sqrt(highSq * inv) * 2.8);
        buckets[bd + 4] = Math.min(1, Math.sqrt(vocalSq * inv) * 2.1);
        buckets[bd + 5] = Math.min(1, Math.sqrt(bassSq * inv) * 1.9);
      }

      for (let ti = 0; ti < l0Texels; ti++) {
        const bPos = (ti / Math.max(1, l0Texels - 1)) * Math.max(0, bucketCount - 1);
        const b0 = Math.floor(bPos);
        const b1 = Math.min(bucketCount - 1, b0 + 1);
        const frac = bPos - b0;
        const src0 = b0 * 6;
        const src1 = b1 * 6;
        const dst = ti * 6;
        const mod = 0.85 + 0.15 * Math.sin(ti * 0.37);
        l0[dst + 0] = (buckets[src0 + 0] * (1 - frac) + buckets[src1 + 0] * frac) * mod;
        l0[dst + 1] = (buckets[src0 + 1] * (1 - frac) + buckets[src1 + 1] * frac) * mod;
        l0[dst + 2] = buckets[src0 + 2] * (1 - frac) + buckets[src1 + 2] * frac;
        l0[dst + 3] = buckets[src0 + 3] * (1 - frac) + buckets[src1 + 3] * frac;
        l0[dst + 4] = buckets[src0 + 4] * (1 - frac) + buckets[src1 + 4] * frac;
        l0[dst + 5] = buckets[src0 + 5] * (1 - frac) + buckets[src1 + 5] * frac;
      }

      const levels = {
        128: {
          samplesPerTexel: 128 as MipmapLevelSamples,
          texelCount: l0Texels,
          buffer: l0Buffer,
        },
        512: downsampleMipmapLevel(l0, l0Texels, 4, 512),
        4096: downsampleMipmapLevel(l0, l0Texels, 32, 4096),
        32768: downsampleMipmapLevel(l0, l0Texels, 256, 32768),
      };

      const pyramid: TrackMipmapPyramid = {
        trackId,
        sampleRate: hdr.sampleRate,
        totalSamples: hdr.totalSamples,
        levels,
        source: 'ipc-wav',
      };
      this.mipmapCache.set(trackId, pyramid);
      return pyramid;
    } finally {
      fs.closeSync(fd);
    }
  }
}

function downsampleMipmapLevel(
  srcL0: Float32Array,
  srcTexelCount: number,
  ratio: number,
  samplesPerTexel: MipmapLevelSamples,
): MipmapLevelData {
  const dstCount = Math.max(1, Math.ceil(srcTexelCount / ratio));
  const buf = new ArrayBuffer(dstCount * 6 * Float32Array.BYTES_PER_ELEMENT);
  const dst = new Float32Array(buf);

  for (let i = 0; i < dstCount; i++) {
    const start = i * ratio;
    const end = Math.min(srcTexelCount, start + ratio);
    let minLow = 0;
    let maxLow = 0;
    let midSq = 0;
    let highSq = 0;
    let vocalSq = 0;
    let bassSq = 0;

    for (let j = start; j < end; j++) {
      const o = j * 6;
      if (srcL0[o] < minLow) minLow = srcL0[o];
      if (srcL0[o + 1] > maxLow) maxLow = srcL0[o + 1];
      midSq += srcL0[o + 2] * srcL0[o + 2];
      highSq += srcL0[o + 3] * srcL0[o + 3];
      vocalSq += srcL0[o + 4] * srcL0[o + 4];
      bassSq += srcL0[o + 5] * srcL0[o + 5];
    }

    const inv = 1 / Math.max(1, end - start);
    const d = i * 6;
    dst[d + 0] = minLow;
    dst[d + 1] = maxLow;
    dst[d + 2] = Math.sqrt(midSq * inv);
    dst[d + 3] = Math.sqrt(highSq * inv);
    dst[d + 4] = Math.sqrt(vocalSq * inv);
    dst[d + 5] = Math.sqrt(bassSq * inv);
  }

  return {
    samplesPerTexel,
    texelCount: dstCount,
    buffer: buf,
  };
}

export { MIPMAP_LEVELS };
