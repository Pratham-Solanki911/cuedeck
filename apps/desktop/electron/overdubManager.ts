import { app } from 'electron';
import { ChildProcess, execFile, spawn } from 'node:child_process';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import {
  AcousticBarFeature,
  DeckId,
  OverdubGenerateRequest,
  OverdubGenerateResult,
  OverdubInstrument,
  OverdubProgressEvent,
  OverdubRuntimeStatus,
  OverdubSlotTelemetry,
  OverdubStyle,
  OverdubVramMode,
  TrackMetadata,
} from '../src/bridge/types';
import { decodeStereoWavSegment, writeStereoWavFile } from './mixdownWav';
import { parseWavHeader } from './wavFallbackEngine';

const CAMELOT_TO_KEY_FREQ: Record<string, { label: string; rootHz: number; minor: boolean }> = {
  '1A': { label: 'G# minor', rootHz: 207.65, minor: true },
  '2A': { label: 'D# minor', rootHz: 155.56, minor: true },
  '3A': { label: 'A# minor', rootHz: 233.08, minor: true },
  '4A': { label: 'F minor', rootHz: 174.61, minor: true },
  '5A': { label: 'C minor', rootHz: 130.81, minor: true },
  '6A': { label: 'G minor', rootHz: 196.0, minor: true },
  '7A': { label: 'D minor', rootHz: 146.83, minor: true },
  '8A': { label: 'A minor', rootHz: 220.0, minor: true },
  '9A': { label: 'E minor', rootHz: 164.81, minor: true },
  '10A': { label: 'B minor', rootHz: 246.94, minor: true },
  '11A': { label: 'F# minor', rootHz: 185.0, minor: true },
  '12A': { label: 'C# minor', rootHz: 138.59, minor: true },
  '1B': { label: 'B major', rootHz: 246.94, minor: false },
  '2B': { label: 'F# major', rootHz: 185.0, minor: false },
  '3B': { label: 'C# major', rootHz: 138.59, minor: false },
  '4B': { label: 'G# major', rootHz: 207.65, minor: false },
  '5B': { label: 'D# major', rootHz: 155.56, minor: false },
  '6B': { label: 'A# major', rootHz: 233.08, minor: false },
  '7B': { label: 'F major', rootHz: 174.61, minor: false },
  '8B': { label: 'C major', rootHz: 130.81, minor: false },
  '9B': { label: 'G major', rootHz: 196.0, minor: false },
  '10B': { label: 'D major', rootHz: 146.83, minor: false },
  '11B': { label: 'A major', rootHz: 220.0, minor: false },
  '12B': { label: 'E major', rootHz: 164.81, minor: false },
};

const STYLE_PROMPT_MAP: Record<Exclude<OverdubStyle, 'match_singer'>, string> = {
  clean_ambient:
    'warm clean ambient chorus electric guitar arpeggios and sustained fills, studio tube amp, no vocals, no drums',
  blues_crunch:
    'expressive blues-rock overdriven tube-amp electric guitar riff and melodic fills, punchy studio tone, no vocals',
  rock_lead:
    'saturated high-gain rock lead electric guitar riff and double-tracked power fills, studio recording, no vocals',
  tight_groove:
    'tight punchy acoustic drum kit beat with crisp kick, cracking snare, hi-hats and phrase-end fills, studio recording, no vocals',
};

function getSafeUserDataDir(): string {
  try {
    return app.getPath('userData');
  } catch {
    return path.join(os.tmpdir(), 'CueDeck');
  }
}

export function resolvePlatformOverdubBaseDirs(): string[] {
  const userData = getSafeUserDataDir();
  const candidates: string[] = [];

  if (process.platform === 'win32') {
    const localApp = process.env.LOCALAPPDATA || path.join(os.homedir(), 'AppData', 'Local');
    candidates.push(path.join(localApp, 'CueDeck', 'neural-overdub'));
  } else if (process.platform === 'darwin') {
    candidates.push(
      path.join(os.homedir(), 'Library', 'Application Support', 'CueDeck', 'neural-overdub'),
    );
  } else {
    const xdg = process.env.XDG_DATA_HOME || path.join(os.homedir(), '.local', 'share');
    candidates.push(path.join(xdg, 'CueDeck', 'neural-overdub'));
  }

  candidates.push(path.join(userData, 'neural-overdub'));
  return Array.from(new Set(candidates.map((p) => path.resolve(p))));
}

function getVenvPythonPath(baseDir: string): string {
  return process.platform === 'win32'
    ? path.join(baseDir, '.venv', 'Scripts', 'python.exe')
    : path.join(baseDir, '.venv', 'bin', 'python');
}

function resolveWorkerAndSetupPaths(baseDirs: string[]): {
  workerPath: string | null;
  setupScriptPath: string | null;
} {
  const resBase =
    typeof process.resourcesPath === 'string' && process.resourcesPath
      ? path.join(process.resourcesPath, 'neural-overdub')
      : null;

  const workerCandidates = [
    ...baseDirs.map((d) => path.join(d, 'overdub_worker.py')),
    resBase ? path.join(resBase, 'overdub_worker.py') : '',
    path.resolve(__dirname, '../scripts/neural-overdub/overdub_worker.py'),
    path.resolve(process.cwd(), 'scripts/neural-overdub/overdub_worker.py'),
  ].filter(Boolean);

  const setupCandidates = [
    resBase ? path.join(resBase, 'setup_neural_overdub.mjs') : '',
    path.resolve(__dirname, '../scripts/neural-overdub/setup_neural_overdub.mjs'),
    path.resolve(process.cwd(), 'scripts/neural-overdub/setup_neural_overdub.mjs'),
    ...baseDirs.map((d) => path.join(d, 'setup_neural_overdub.mjs')),
  ].filter(Boolean);

  return {
    workerPath: workerCandidates.find((p) => fs.existsSync(p)) ?? null,
    setupScriptPath: setupCandidates.find((p) => fs.existsSync(p)) ?? null,
  };
}

function checkModelsCached(installDir: string): boolean {
  const hfHub = path.join(installDir, 'models', 'hf', 'hub');
  const torchCkpt = path.join(installDir, 'models', 'torch', 'hub', 'checkpoints');
  const hasHf =
    fs.existsSync(hfHub) &&
    fs.readdirSync(hfHub).some((n) => n.toLowerCase().includes('musicgen-melody'));
  const hasTorch =
    fs.existsSync(torchCkpt) && fs.readdirSync(torchCkpt).length > 0;
  return hasHf && hasTorch;
}

export class OverdubRegistry {
  private readonly slots = new Map<string, OverdubSlotTelemetry>();

  private key(deckId: DeckId, slot: number): string {
    return `${deckId}:${slot}`;
  }

  public pickFreeSlot(deckId: DeckId, requestedSlot?: number): number {
    if (
      typeof requestedSlot === 'number' &&
      requestedSlot >= 0 &&
      requestedSlot <= 3
    ) {
      return Math.trunc(requestedSlot);
    }
    for (let s = 0; s < 4; s++) {
      if (!this.slots.has(this.key(deckId, s))) return s;
    }
    return 0;
  }

  public setSlot(deckId: DeckId, entry: OverdubSlotTelemetry): void {
    this.slots.set(this.key(deckId, entry.slot), { ...entry });
  }

  public updateParams(deckId: DeckId, slot: number, gain: number, muted: boolean): void {
    const k = this.key(deckId, slot);
    const cur = this.slots.get(k);
    if (!cur) return;
    this.slots.set(k, {
      ...cur,
      gain: Math.max(0, Math.min(1.5, gain)),
      muted,
    });
  }

  public clearSlot(deckId: DeckId, slot: number): void {
    this.slots.delete(this.key(deckId, slot));
  }

  public clearDeck(deckId: DeckId): void {
    for (let s = 0; s < 4; s++) {
      this.slots.delete(this.key(deckId, s));
    }
  }

  public listDeck(deckId: DeckId, playheadSec?: number): OverdubSlotTelemetry[] {
    const out: OverdubSlotTelemetry[] = [];
    for (let s = 0; s < 4; s++) {
      const item = this.slots.get(this.key(deckId, s));
      if (!item || !item.loaded) continue;
      const activeNow =
        typeof playheadSec === 'number'
          ? !item.muted &&
            playheadSec >= item.startSec &&
            playheadSec <= item.startSec + item.durationSec
          : item.activeNow;
      out.push({ ...item, activeNow });
    }
    return out;
  }

  public listForTrack(trackId: string): OverdubSlotTelemetry[] {
    const out: OverdubSlotTelemetry[] = [];
    for (const item of this.slots.values()) {
      if (item.loaded && item.trackId === trackId) {
        out.push({ ...item });
      }
    }
    return out;
  }
}

export const overdubRegistry = new OverdubRegistry();

let cachedStatus: OverdubRuntimeStatus | null = null;
let activeChildProc: ChildProcess | null = null;
let activeJobCancelled = false;

export async function getOverdubRuntimeStatus(
  forceRefresh = false,
): Promise<OverdubRuntimeStatus> {
  if (cachedStatus && !forceRefresh) {
    return cachedStatus;
  }

  const dirs = resolvePlatformOverdubBaseDirs();
  const { workerPath, setupScriptPath } = resolveWorkerAndSetupPaths(dirs);

  let chosenDir = dirs[0];
  let venvPython: string | null = null;
  for (const dir of dirs) {
    const py = getVenvPythonPath(dir);
    if (fs.existsSync(py)) {
      chosenDir = dir;
      venvPython = py;
      break;
    }
  }

  const modelsCached = checkModelsCached(chosenDir);

  if (!venvPython || !workerPath) {
    cachedStatus = {
      neuralReady: false,
      deviceName: 'Instant DSP Ready (Neural GPU Pack Not Installed)',
      totalVramMb: 0,
      recommendedVramMode: 'instant_dsp',
      modelsCached: false,
      installDir: chosenDir,
      workerPath,
      setupScriptPath,
    };
    return cachedStatus;
  }

  // Probe PyTorch + CUDA asynchronously without loading MusicGen model weights
  const probePy = [
    'import json',
    'try:',
    '  import torch, torchaudio, transformers, demucs',
    '  cuda = torch.cuda.is_available()',
    '  vram = round(torch.cuda.get_device_properties(0).total_memory / 1048576.0, 1) if cuda else 0.0',
    '  name = torch.cuda.get_device_name(0) if cuda else ("Apple MPS" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "CPU")',
    '  rec = "fast_6gb" if vram >= 5324.8 else ("stream_4gb" if cuda else "instant_dsp")',
    '  print(json.dumps({"neuralReady": True, "deviceName": name, "totalVramMb": vram, "recommendedVramMode": rec}))',
    'except Exception as e:',
    '  print(json.dumps({"neuralReady": False, "deviceName": str(e), "totalVramMb": 0, "recommendedVramMode": "instant_dsp"}))',
  ].join('\n');

  const probed = await new Promise<{
    neuralReady: boolean;
    deviceName: string;
    totalVramMb: number;
    recommendedVramMode: OverdubVramMode;
  }>((resolve) => {
    execFile(
      venvPython!,
      ['-c', probePy],
      { timeout: 6000, windowsHide: true },
      (err, stdout) => {
        if (err || !stdout) {
          resolve({
            neuralReady: false,
            deviceName: err ? err.message : 'Python probe unavailable',
            totalVramMb: 0,
            recommendedVramMode: 'instant_dsp',
          });
          return;
        }
        try {
          const lines = stdout.trim().split(/\r?\n/);
          const last = JSON.parse(lines[lines.length - 1]) as {
            neuralReady?: boolean;
            deviceName?: string;
            totalVramMb?: number;
            recommendedVramMode?: OverdubVramMode;
          };
          resolve({
            neuralReady: Boolean(last.neuralReady),
            deviceName: String(last.deviceName ?? 'CUDA GPU'),
            totalVramMb: Number(last.totalVramMb ?? 0),
            recommendedVramMode: last.recommendedVramMode ?? 'instant_dsp',
          });
        } catch {
          resolve({
            neuralReady: false,
            deviceName: 'Invalid probe JSON',
            totalVramMb: 0,
            recommendedVramMode: 'instant_dsp',
          });
        }
      },
    );
  });

  cachedStatus = {
    ...probed,
    modelsCached,
    installDir: chosenDir,
    workerPath,
    setupScriptPath,
  };
  return cachedStatus;
}

export async function installNeuralOverdubRuntime(
  onProgress: (ev: OverdubProgressEvent) => void,
): Promise<{ ok: boolean; message: string; status?: OverdubRuntimeStatus }> {
  const cur = await getOverdubRuntimeStatus(true);
  if (!cur.setupScriptPath) {
    return {
      ok: false,
      message: 'setup_neural_overdub.mjs not found in scripts/neural-overdub.',
      status: cur,
    };
  }

  const jobId = `install-${Date.now()}`;
  onProgress({
    jobId,
    stage: 'installing',
    pct: 5,
    message: `Installing Neural GPU runtime into ${cur.installDir}...`,
  });

  return new Promise((resolve) => {
    const child = spawn(
      process.execPath,
      [cur.setupScriptPath!, '--target-dir', cur.installDir],
      {
        windowsHide: true,
        env: { ...process.env, ELECTRON_RUN_AS_NODE: '1' },
      },
    );
    activeChildProc = child;

    let lastLine = '';
    const onData = (chunk: Buffer) => {
      const text = chunk.toString('utf8');
      for (const rawLine of text.split(/\r?\n/)) {
        const line = rawLine.trim();
        if (!line) continue;
        lastLine = line;
        try {
          const parsed = JSON.parse(line) as { stage?: string; pct?: number; message?: string };
          onProgress({
            jobId,
            stage: parsed.stage ?? 'installing',
            pct: typeof parsed.pct === 'number' ? parsed.pct : 45,
            message: parsed.message ?? line,
          });
        } catch {
          onProgress({
            jobId,
            stage: 'installing',
            pct: 50,
            message: line.slice(0, 120),
          });
        }
      }
    };

    child.stdout?.on('data', onData);
    child.stderr?.on('data', onData);
    child.on('error', (err) => {
      activeChildProc = null;
      resolve({ ok: false, message: err.message });
    });
    child.on('close', (code) => {
      activeChildProc = null;
      void getOverdubRuntimeStatus(true).then((updated) => {
        if (code === 0) {
          onProgress({
            jobId,
            stage: 'complete',
            pct: 100,
            message: `Neural GPU runtime ready (${updated.deviceName}).`,
            done: true,
          });
          resolve({
            ok: true,
            message: `Neural GPU runtime installed (${updated.deviceName}).`,
            status: updated,
          });
        } else {
          resolve({
            ok: false,
            message: lastLine || `Installer exited with code ${code}`,
            status: updated,
          });
        }
      });
    });
  });
}

function resolveMusicalKeyInfo(
  track: Pick<TrackMetadata, 'camelotKey'>,
): { label: string; rootHz: number; minor: boolean } {
  const key = (track.camelotKey || '8A').trim().toUpperCase();
  return CAMELOT_TO_KEY_FREQ[key] ?? { label: 'A minor', rootHz: 220.0, minor: true };
}

function inferSingerToneAndEnvelope(
  filePath: string | undefined,
  startSec: number,
  endSec: number,
  acousticBars: AcousticBarFeature[] | undefined,
  durationSec: number,
  totalFrames: number,
): { singerTone: 'soft_intimate' | 'warm_melodic' | 'intense_raspy'; vocalEnvelope: Float32Array } {
  const envelope = new Float32Array(Math.max(1, Math.ceil(totalFrames / 512)));
  let vocalSum = 0;
  let highMidSum = 0;
  let sampleCount = 0;

  if (filePath && path.extname(filePath).toLowerCase() === '.wav' && fs.existsSync(filePath)) {
    try {
      const stat = fs.statSync(filePath);
      const fd = fs.openSync(filePath, 'r');
      let wavSr = 48000;
      try {
        wavSr = parseWavHeader(fd, stat.size).sampleRate;
      } finally {
        fs.closeSync(fd);
      }
      const pcm = decodeStereoWavSegment(
        filePath,
        Math.round(startSec * wavSr),
        Math.max(1, Math.round((endSec - startSec) * wavSr)),
      );
      let lp = 0;
      const alpha = (2 * Math.PI * 1600) / Math.max(8000, wavSr);
      const step = Math.max(1, Math.floor(pcm.left.length / envelope.length));
      for (let e = 0; e < envelope.length; e++) {
        const s0 = e * step;
        const s1 = Math.min(pcm.left.length, s0 + step);
        let sq = 0;
        let hiSq = 0;
        for (let i = s0; i < s1; i++) {
          const mono = 0.5 * ((pcm.left[i] ?? 0) + (pcm.right[i] ?? 0));
          lp += alpha * (mono - lp);
          const hi = mono - lp;
          sq += mono * mono;
          hiSq += hi * hi;
        }
        const n = Math.max(1, s1 - s0);
        const rms = Math.sqrt(sq / n);
        const hiRms = Math.sqrt(hiSq / n);
        const activity = Math.min(1, rms * 3.2);
        envelope[e] = activity;
        vocalSum += activity;
        highMidSum += hiRms / Math.max(1e-4, rms);
        sampleCount++;
      }
    } catch {
      // Fallback cleanly to acousticBars below
    }
  }

  if (sampleCount === 0 && Array.isArray(acousticBars) && acousticBars.length > 0) {
    const startFrac = startSec / Math.max(1, durationSec);
    const endFrac = endSec / Math.max(1, durationSec);
    for (let e = 0; e < envelope.length; e++) {
      const frac = startFrac + (e / Math.max(1, envelope.length - 1)) * (endFrac - startFrac);
      const barIdx = Math.min(
        acousticBars.length - 1,
        Math.max(0, Math.floor(frac * acousticBars.length)),
      );
      const vp = Math.max(0, Math.min(1, acousticBars[barIdx]?.vocalPresence ?? 0.45));
      envelope[e] = vp;
      vocalSum += vp;
      highMidSum += acousticBars[barIdx]?.percussiveEnergy ?? 0.45;
      sampleCount++;
    }
  }

  if (sampleCount === 0) {
    envelope.fill(0.42);
    return { singerTone: 'warm_melodic', vocalEnvelope: envelope };
  }

  const avgVocal = vocalSum / sampleCount;
  const avgBright = highMidSum / sampleCount;
  const singerTone =
    avgVocal < 0.28 && avgBright < 0.35
      ? 'soft_intimate'
      : avgVocal > 0.58 || avgBright > 0.55
        ? 'intense_raspy'
        : 'warm_melodic';
  return { singerTone, vocalEnvelope: envelope };
}

function pluckKarplusStrong(
  freqHz: number,
  sampleRate: number,
  lengthSamples: number,
  damping: number,
  brightness: number,
  seed: number,
): Float32Array {
  const out = new Float32Array(lengthSamples);
  const period = Math.max(16, Math.round(sampleRate / Math.max(55, freqHz)));
  const ring = new Float32Array(period);
  let rng = (seed * 1664525 + 1013904223) >>> 0;
  for (let i = 0; i < period; i++) {
    rng = (rng * 1664525 + 1013904223) >>> 0;
    const white = (rng & 0xffff) / 32768 - 1;
    // Blend smoothed pick attack with plucked brightness
    ring[i] = white * brightness + Math.sin((2 * Math.PI * i) / period) * (1 - brightness * 0.4);
  }
  let ptr = 0;
  let prev = 0;
  for (let i = 0; i < lengthSamples; i++) {
    const cur = ring[ptr];
    const nextPtr = (ptr + 1) % period;
    const averaged = damping * 0.5 * (cur + ring[nextPtr]);
    const filtered = prev + (0.45 + 0.45 * brightness) * (averaged - prev);
    prev = filtered;
    ring[ptr] = filtered;
    ptr = nextPtr;
    out[i] = cur;
  }
  return out;
}

export async function generateInstantSynthOverdubWav(params: {
  track: Pick<
    TrackMetadata,
    'id' | 'filePath' | 'title' | 'bpm' | 'camelotKey' | 'durationSeconds' | 'acousticBars'
  >;
  startSec: number;
  endSec: number;
  instrument: OverdubInstrument;
  style: OverdubStyle;
  outFilePath: string;
  onProgress?: (pct: number, stage: string, message: string) => void;
}): Promise<{
  filePath: string;
  durationSec: number;
  rmsDb: number;
  singerTone: 'soft_intimate' | 'warm_melodic' | 'intense_raspy';
  detectedKey: string;
  detectedBpm: number;
}> {
  const sampleRate = 48000;
  const durSec = Math.max(2, Math.min(45, params.endSec - params.startSec));
  const totalFrames = Math.round(durSec * sampleRate);
  const bpm = Math.max(60, Math.min(180, params.track.bpm || 124));
  const spb = (sampleRate * 60) / bpm;
  const keyInfo = resolveMusicalKeyInfo(params.track);

  params.onProgress?.(20, 'instant_analyze', 'Analyzing vocal pocket & harmonic key...');
  await new Promise((r) => setImmediate(r));

  const { singerTone, vocalEnvelope } = inferSingerToneAndEnvelope(
    params.track.filePath,
    params.startSec,
    params.endSec,
    params.track.acousticBars,
    params.track.durationSeconds || 40,
    totalFrames,
  );

  const toneProfile =
    params.style === 'clean_ambient'
      ? 'soft_intimate'
      : params.style === 'rock_lead'
        ? 'intense_raspy'
        : params.style === 'blues_crunch'
          ? 'warm_melodic'
          : singerTone;

  const guitarL = new Float32Array(totalFrames);
  const guitarR = new Float32Array(totalFrames);
  const drumsL = new Float32Array(totalFrames);
  const drumsR = new Float32Array(totalFrames);

  params.onProgress?.(55, 'instant_synthesize', `Synthesizing ${params.instrument.replace(/_/g, ' ')} in ${keyInfo.label}...`);
  await new Promise((r) => setImmediate(r));

  // 1. Electric Guitar (Karplus-Strong polyphonic chords & melodic fills + tube amp + 4.2 kHz cabinet filter)
  if (params.instrument === 'electric_guitar' || params.instrument === 'guitar_and_drums') {
    const chordSemitones = keyInfo.minor ? [0, -4, 3, -2] : [0, 7, 9, 5];
    const scaleIntervals = keyInfo.minor ? [0, 3, 5, 7, 10, 12] : [0, 2, 4, 7, 9, 12];
    const stepSamples = Math.max(4000, Math.round(spb * 0.5)); // 8th-note grid
    const brightness = toneProfile === 'soft_intimate' ? 0.55 : toneProfile === 'intense_raspy' ? 0.92 : 0.76;
    const damping = toneProfile === 'soft_intimate' ? 0.996 : 0.994;
    const drive = toneProfile === 'soft_intimate' ? 1.15 : toneProfile === 'intense_raspy' ? 3.2 : 2.1;

    let stepIdx = 0;
    for (let pos = 0; pos < totalFrames; pos += stepSamples) {
      const beatIndex = Math.floor(pos / spb);
      const barIndex = Math.floor(beatIndex / 4);
      const rootRatio = Math.pow(2, chordSemitones[barIndex % chordSemitones.length] / 12);
      const baseFreq = keyInfo.rootHz * rootRatio;

      const isChordHit = stepIdx % 4 === 0;
      const noteFreqs = isChordHit
        ? [baseFreq, baseFreq * 1.4983, baseFreq * 2.0]
        : [baseFreq * Math.pow(2, scaleIntervals[(stepIdx + barIndex) % scaleIntervals.length] / 12)];

      const noteLen = Math.min(totalFrames - pos, Math.round(spb * (isChordHit ? 1.85 : 0.85)));
      for (let nIdx = 0; nIdx < noteFreqs.length; nIdx++) {
        const plucked = pluckKarplusStrong(
          noteFreqs[nIdx],
          sampleRate,
          noteLen,
          damping,
          brightness,
          stepIdx * 19 + nIdx * 7,
        );
        const amp = isChordHit ? 0.24 : 0.3;
        const pan = nIdx % 2 === 0 ? 0.72 : 1.0;
        for (let k = 0; k < noteLen; k++) {
          const s = plucked[k] * amp;
          guitarL[pos + k] += s * (0.85 + 0.15 * pan);
          guitarR[pos + k] += s * (1.0 - 0.15 * pan);
        }
      }
      stepIdx++;
    }

    // Amp saturation + 110 Hz HPF + 4.2 kHz cabinet filter + subtle stereo delay
    let hpL = 0;
    let hpR = 0;
    let lpL = 0;
    let lpR = 0;
    const alphaHp = (2 * Math.PI * 110) / sampleRate;
    const alphaCab = Math.min(0.65, (2 * Math.PI * 4200) / sampleRate);
    const delaySamples = Math.round(0.012 * sampleRate);

    for (let i = 0; i < totalFrames; i++) {
      const drvL = Math.tanh((guitarL[i] + 0.04 * drive) * drive) - Math.tanh(0.04 * drive * drive);
      const drvR = Math.tanh((guitarR[i] + 0.04 * drive) * drive) - Math.tanh(0.04 * drive * drive);
      hpL += alphaHp * (drvL - hpL);
      hpR += alphaHp * (drvR - hpR);
      const cleanL = drvL - hpL;
      const cleanR = drvR - hpR;
      lpL += alphaCab * (cleanL - lpL);
      lpR += alphaCab * (cleanR - lpR);
      const echoL = i >= delaySamples ? guitarR[i - delaySamples] * 0.22 : 0;
      const echoR = i >= delaySamples ? guitarL[i - delaySamples] * 0.22 : 0;
      guitarL[i] = lpL * 0.58 + echoL;
      guitarR[i] = lpR * 0.58 + echoR;
    }
  }

  // 2. Drum Beat (Beat-grid-locked kick, snare, hi-hat + bar-end fill)
  if (params.instrument === 'drums' || params.instrument === 'guitar_and_drums') {
    const sixteenth = Math.max(1200, Math.round(spb * 0.25));
    let noiseSeed = 1337;
    const intensity = toneProfile === 'soft_intimate' ? 0.65 : toneProfile === 'intense_raspy' ? 1.0 : 0.85;

    for (let i = 0; i < totalFrames; i++) {
      const beatExact = i / spb;
      const beatPos = beatExact - Math.floor(beatExact);
      const beatIdx = Math.floor(beatExact);
      const barPos = beatIdx % 4;
      const sixteenthPos = (i % sixteenth) / sixteenth;
      const sixteenthIdx = Math.floor(i / sixteenth) % 16;

      // Kick on 1 & 3 (plus groove pickup on beat 2.5)
      let kick = 0;
      if (barPos === 0 || barPos === 2) {
        const kEnv = Math.exp(-beatPos * 12.0);
        const kFreq = 46 + 110 * Math.exp(-beatPos * 32);
        kick = (Math.sin(2 * Math.PI * kFreq * (i / sampleRate)) * 0.72 + Math.exp(-beatPos * 85) * 0.18) * kEnv;
      }

      // Snare on 2 & 4 + 16th fill at end of every 4th bar
      noiseSeed = (noiseSeed * 1664525 + 1013904223) >>> 0;
      const white = (noiseSeed & 0xffff) / 32768 - 1;
      const isBackbeat = barPos === 1 || barPos === 3;
      const isBar4Fill = Math.floor(beatIdx / 4) % 4 === 3 && sixteenthIdx >= 12;
      let snare = 0;
      if (isBackbeat && beatPos < 0.45) {
        const sEnv = Math.exp(-beatPos * 18.0);
        snare = (Math.sin(2 * Math.PI * 190 * (i / sampleRate)) * 0.35 + white * 0.42) * sEnv;
      } else if (isBar4Fill) {
        snare = white * Math.exp(-sixteenthPos * 14.0) * 0.34;
      }

      // Crisp metallic 8th/16th hi-hats
      const hatWeight = sixteenthIdx % 2 === 0 ? 0.24 : 0.11;
      const hat = white * Math.exp(-sixteenthPos * 24.0) * hatWeight;

      const sumL = (kick + snare * 0.94 + hat * 0.85) * intensity;
      const sumR = (kick + snare * 1.04 + hat * 1.15) * intensity;
      drumsL[i] = sumL;
      drumsR[i] = sumR;
    }
  }

  // Combine instruments + apply dynamic Vocal-Pocket envelope (-3 dB during vocals, +2 dB in gaps) + 40ms cosine fades
  const outL = new Float32Array(totalFrames);
  const outR = new Float32Array(totalFrames);
  const fadeSamples = Math.min(Math.round(0.04 * sampleRate), Math.floor(totalFrames / 4));
  let sumSq = 0;

  for (let i = 0; i < totalFrames; i++) {
    const envIdx = Math.min(
      vocalEnvelope.length - 1,
      Math.floor((i / Math.max(1, totalFrames)) * vocalEnvelope.length),
    );
    const vocalActive = vocalEnvelope[envIdx] ?? 0.4;
    const gapAmt = 1 - vocalActive;
    const pocketDb =
      params.instrument === 'drums' ? -1.5 + 2.5 * gapAmt : -3.0 + 5.0 * gapAmt;
    const pocketGain = Math.pow(10, pocketDb / 20);

    let edgeFade = 1.0;
    if (fadeSamples > 1) {
      if (i < fadeSamples) {
        edgeFade = 0.5 * (1 - Math.cos((Math.PI * i) / fadeSamples));
      } else if (i >= totalFrames - fadeSamples) {
        const rem = totalFrames - 1 - i;
        edgeFade = 0.5 * (1 - Math.cos((Math.PI * rem) / fadeSamples));
      }
    }

    const mixL = (guitarL[i] * 0.88 + drumsL[i] * 0.82) * pocketGain * edgeFade;
    const mixR = (guitarR[i] * 0.88 + drumsR[i] * 0.82) * pocketGain * edgeFade;
    const limL = Math.max(-0.89, Math.min(0.89, mixL));
    const limR = Math.max(-0.89, Math.min(0.89, mixR));
    outL[i] = limL;
    outR[i] = limR;
    sumSq += 0.5 * (limL * limL + limR * limR);
  }

  writeStereoWavFile(params.outFilePath, sampleRate, outL, outR);
  const rms = Math.sqrt(sumSq / Math.max(1, totalFrames));
  const rmsDb = Number((20 * Math.log10(Math.max(1e-6, rms))).toFixed(2));
  params.onProgress?.(100, 'complete', 'Instant overdub stem ready.');

  return {
    filePath: params.outFilePath,
    durationSec: Number(durSec.toFixed(2)),
    rmsDb,
    singerTone: toneProfile,
    detectedKey: keyInfo.label,
    detectedBpm: bpm,
  };
}

export function cancelActiveOverdub(): boolean {
  activeJobCancelled = true;
  if (activeChildProc) {
    try {
      activeChildProc.kill();
    } catch {
      // Ignore already exited child
    }
    activeChildProc = null;
    return true;
  }
  return false;
}

export async function generateOverdubStem(params: {
  req: OverdubGenerateRequest;
  track: Pick<
    TrackMetadata,
    'id' | 'filePath' | 'title' | 'bpm' | 'camelotKey' | 'durationSeconds' | 'acousticBars'
  >;
  onProgress: (ev: OverdubProgressEvent) => void;
}): Promise<OverdubGenerateResult> {
  activeJobCancelled = false;
  const { req, track, onProgress } = params;
  const jobId = `od-${Date.now()}`;
  const startSec = Math.max(0, Number(req.startSec) || 0);
  const trackDur = Math.max(8, track.durationSeconds || 40);
  const endSec = Math.min(trackDur, Math.max(startSec + 4, Number(req.endSec) || startSec + 16));

  const status = await getOverdubRuntimeStatus(false);
  const useInstantSynth =
    req.vramMode === 'instant_dsp' ||
    (req.vramMode === 'auto' && !status.neuralReady);

  const jobDir = path.join(getSafeUserDataDir(), 'overdub-cache', `${track.id}_${jobId}`);
  fs.mkdirSync(jobDir, { recursive: true });

  const instrTitle =
    req.instrument === 'electric_guitar'
      ? 'Electric Guitar'
      : req.instrument === 'drums'
        ? 'Drum Beat'
        : 'Guitar + Drums';

  if (useInstantSynth) {
    const outPath = path.join(jobDir, 'overdub_instant.wav');
    const synthRes = await generateInstantSynthOverdubWav({
      track,
      startSec,
      endSec,
      instrument: req.instrument,
      style: req.style,
      outFilePath: outPath,
      onProgress: (pct, stage, message) =>
        onProgress({ jobId, stage, pct, message }),
    });
    const toneReadable = synthRes.singerTone.replace(/_/g, ' ');
    const label = `${instrTitle} · ${toneReadable} · ${synthRes.detectedKey}`;
    onProgress({
      jobId,
      stage: 'complete',
      pct: 100,
      message: `Ready (${label})`,
      singerToneClass: synthRes.singerTone,
      detectedKey: synthRes.detectedKey,
      detectedBpm: synthRes.detectedBpm,
      done: true,
    });
    return {
      ok: true,
      filePath: synthRes.filePath,
      label,
      instrument: req.instrument,
      startSec,
      durationSec: synthRes.durationSec,
      engineUsed: 'instant_dsp',
      singerTone: synthRes.singerTone,
      detectedKey: synthRes.detectedKey,
      detectedBpm: synthRes.detectedBpm,
      peakVramMb: 0,
    };
  }

  if (!status.neuralReady || !status.workerPath) {
    return {
      ok: false,
      error: 'Neural GPU runtime is not installed. Click Install Neural GPU Pack or select Instant Synth.',
    };
  }

  const dirs = resolvePlatformOverdubBaseDirs();
  let venvPython = getVenvPythonPath(status.installDir);
  if (!fs.existsSync(venvPython)) {
    for (const d of dirs) {
      const py = getVenvPythonPath(d);
      if (fs.existsSync(py)) {
        venvPython = py;
        break;
      }
    }
  }

  const workerMode: 'auto' | 'fast_6gb' | 'stream_4gb' =
    req.vramMode === 'fast_6gb' || req.vramMode === 'stream_4gb' ? req.vramMode : 'auto';

  const args = [
    status.workerPath,
    '--input',
    track.filePath,
    '--output-dir',
    jobDir,
    '--start-sec',
    startSec.toFixed(3),
    '--end-sec',
    endSec.toFixed(3),
    '--instrument',
    req.instrument,
    '--vram-mode',
    workerMode,
  ];
  if (req.style !== 'match_singer') {
    args.push('--style-prompt', STYLE_PROMPT_MAP[req.style]);
  }
  if (track.bpm > 30) {
    args.push('--bpm', track.bpm.toFixed(1));
  }

  onProgress({
    jobId,
    stage: 'launching_worker',
    pct: 3,
    message: `Starting Neural GPU worker (${status.deviceName})...`,
  });

  return new Promise((resolve) => {
    const child = spawn(venvPython, args, {
      windowsHide: true,
      env: { ...process.env, CUEDECK_OVERDUB_HOME: status.installDir },
    });
    activeChildProc = child;

    let lastEmitMs = 0;
    let finalResult: Record<string, unknown> | null = null;
    let workerError: string | null = null;
    let lineBuf = '';

    const handleLine = (line: string) => {
      if (!line) return;
      try {
        const msg = JSON.parse(line) as Record<string, unknown>;
        const evType = String(msg.event ?? '');
        if (evType === 'progress') {
          const now = Date.now();
          const pct = Number(msg.pct ?? 0);
          if (now - lastEmitMs >= 90 || pct >= 100 || msg.singer_tone_class) {
            lastEmitMs = now;
            onProgress({
              jobId,
              stage: String(msg.stage ?? 'generating'),
              pct,
              message: `${String(msg.stage ?? 'generating').replace(/_/g, ' ')} (${pct}%)`,
              vramMb: typeof msg.vram_mb === 'number' ? msg.vram_mb : undefined,
              peakVramMb: typeof msg.peak_vram_mb === 'number' ? msg.peak_vram_mb : undefined,
              singerToneClass:
                typeof msg.singer_tone_class === 'string' ? msg.singer_tone_class : undefined,
              detectedKey: typeof msg.detected_key === 'string' ? msg.detected_key : undefined,
              detectedBpm: typeof msg.detected_bpm === 'number' ? msg.detected_bpm : undefined,
            });
          }
        } else if (evType === 'result') {
          finalResult = msg;
        } else if (evType === 'error') {
          workerError = String(msg.message ?? 'Neural worker failed');
        }
      } catch {
        // Ignore non-JSON stderr chatter cleanly
      }
    };

    child.stdout?.on('data', (chunk: Buffer) => {
      lineBuf += chunk.toString('utf8');
      const lines = lineBuf.split(/\r?\n/);
      lineBuf = lines.pop() ?? '';
      for (const l of lines) handleLine(l.trim());
    });

    child.stderr?.on('data', (chunk: Buffer) => {
      const txt = chunk.toString('utf8').trim();
      if (txt && !workerError && txt.toLowerCase().includes('error')) {
        workerError = txt.slice(-220);
      }
    });

    child.on('error', (err) => {
      activeChildProc = null;
      resolve({ ok: false, error: err.message });
    });

    child.on('close', (code) => {
      activeChildProc = null;
      if (lineBuf.trim()) handleLine(lineBuf.trim());

      if (activeJobCancelled) {
        onProgress({
          jobId,
          stage: 'cancelled',
          pct: 0,
          message: 'Overdub generation cancelled.',
          cancelled: true,
        });
        resolve({ ok: false, error: 'Cancelled by user' });
        return;
      }

      if (code === 0 && finalResult && typeof finalResult.overdub_stem_path === 'string') {
        const stemPath = String(finalResult.overdub_stem_path);
        const singerTone = String(finalResult.singer_tone_class ?? 'warm_melodic');
        const detectedKey = String(finalResult.detected_key ?? resolveMusicalKeyInfo(track).label);
        const detectedBpm = Number(finalResult.detected_bpm ?? track.bpm);
        const peakVramMb = Number(finalResult.peak_vram_mb ?? 0);
        const durationSec = Number(finalResult.duration_sec ?? endSec - startSec);
        const label = `${instrTitle} · ${singerTone.replace(/_/g, ' ')} · ${detectedKey}`;

        onProgress({
          jobId,
          stage: 'complete',
          pct: 100,
          message: `Ready (${label})`,
          peakVramMb,
          singerToneClass: singerTone,
          detectedKey,
          detectedBpm,
          done: true,
        });
        resolve({
          ok: true,
          filePath: stemPath,
          label,
          instrument: req.instrument,
          startSec,
          durationSec,
          engineUsed: 'neural_gpu',
          singerTone,
          detectedKey,
          detectedBpm,
          peakVramMb,
          slot: req.slot,
        });
      } else {
        const errMsg = workerError || `Neural GPU worker exited with code ${code}`;
        onProgress({
          jobId,
          stage: 'error',
          pct: 0,
          message: errMsg,
          error: errMsg,
        });
        resolve({ ok: false, error: errMsg });
      }
    });
  });
}
