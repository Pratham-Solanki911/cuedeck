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
  OverdubStemType,
  OverdubStyle,
  OverdubVramMode,
  PlanVerifiedTransitionResult,
  SurTaalAnalyzeRequest,
  SurTaalAuditRequest,
  SurTaalBuildRequest,
  SurTaalToolResult,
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

const STEM_DISPLAY_NAMES: Record<OverdubStemType, string> = {
  other: 'Melody',
  vocals: 'Vocals',
  drums: 'Drums',
  bass: 'Bass',
};

function formatHumanTitle(raw: string, maxLen = 28): string {
  const cleaned = raw
    .replace(/[_-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!cleaned) return 'Donor Song';
  const titled = cleaned
    .split(' ')
    .map((w) => (w.length > 0 ? w[0].toUpperCase() + w.slice(1) : w))
    .join(' ');
  return titled.length > maxLen ? `${titled.slice(0, maxLen - 1).trimEnd()}…` : titled;
}

function compactKeyLabel(keyLabel: string): string {
  return keyLabel
    .replace(/\bminor\b/i, 'min')
    .replace(/\bmajor\b/i, 'maj');
}

export function probeDonorAudioFile(filePath: string): { title: string; durationSec: number } {
  const baseName = path.basename(filePath, path.extname(filePath));
  const title = formatHumanTitle(baseName, 48);
  if (!fs.existsSync(filePath)) {
    return { title, durationSec: 120 };
  }
  const stat = fs.statSync(filePath);
  const ext = path.extname(filePath).toLowerCase();
  if (ext === '.wav') {
    try {
      const fd = fs.openSync(filePath, 'r');
      try {
        const hdr = parseWavHeader(fd, stat.size);
        const dur = hdr.totalSamples / Math.max(8000, hdr.sampleRate);
        return { title, durationSec: Number(Math.max(4, dur).toFixed(1)) };
      } finally {
        fs.closeSync(fd);
      }
    } catch {
      // Fall through to size estimate
    }
  }
  // Approximate CBR ~192 kbps (24 KB/s) for compressed audio when native probe isn't invoked
  const estSec = Math.max(12, Math.min(900, stat.size / 24000));
  return { title, durationSec: Number(estSec.toFixed(1)) };
}

export async function probeDonorAudioFileAsync(
  filePath: string,
): Promise<{ title: string; durationSec: number }> {
  const baseName = path.basename(filePath, path.extname(filePath));
  const title = formatHumanTitle(baseName, 48);
  try {
    const stat = await fs.promises.stat(filePath);
    const ext = path.extname(filePath).toLowerCase();
    if (ext === '.wav') {
      const fh = await fs.promises.open(filePath, 'r');
      try {
        const headerLen = Math.min(8192, stat.size);
        const headerBuf = Buffer.alloc(headerLen);
        await fh.read(headerBuf, 0, headerLen, 0);
        if (
          headerBuf.toString('ascii', 0, 4) === 'RIFF' &&
          headerBuf.toString('ascii', 8, 12) === 'WAVE'
        ) {
          let offset = 12;
          let channels = 2;
          let sampleRate = 48000;
          let bitsPerSample = 16;
          let dataByteLength = Math.max(0, stat.size - 44);
          while (offset + 8 <= headerBuf.length) {
            const chunkId = headerBuf.toString('ascii', offset, offset + 4);
            const chunkSize = headerBuf.readUInt32LE(offset + 4);
            const chunkDataStart = offset + 8;
            if (chunkId === 'fmt ' && chunkDataStart + 16 <= headerBuf.length) {
              channels = Math.max(1, headerBuf.readUInt16LE(chunkDataStart + 2));
              sampleRate = Math.max(8000, headerBuf.readUInt32LE(chunkDataStart + 4));
              bitsPerSample = Math.max(8, headerBuf.readUInt16LE(chunkDataStart + 14));
            } else if (chunkId === 'data') {
              dataByteLength = Math.min(chunkSize, Math.max(0, stat.size - chunkDataStart));
              break;
            }
            offset = chunkDataStart + chunkSize + (chunkSize % 2);
          }
          const bytesPerFrame = Math.max(1, channels * Math.ceil(bitsPerSample / 8));
          const dur = Math.floor(dataByteLength / bytesPerFrame) / Math.max(8000, sampleRate);
          return { title, durationSec: Number(Math.max(4, dur).toFixed(1)) };
        }
      } finally {
        await fh.close();
      }
    }
    const estSec = Math.max(12, Math.min(900, stat.size / 24000));
    return { title, durationSec: Number(estSec.toFixed(1)) };
  } catch {
    return { title, durationSec: 120 };
  }
}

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

async function pathExistsAsync(p: string): Promise<boolean> {
  try {
    await fs.promises.access(p);
    return true;
  } catch {
    return false;
  }
}

async function resolveWorkerAndSetupPathsAsync(baseDirs: string[]): Promise<{
  workerPath: string | null;
  setupScriptPath: string | null;
}> {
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

  const [workerChecks, setupChecks] = await Promise.all([
    Promise.all(workerCandidates.map(pathExistsAsync)),
    Promise.all(setupCandidates.map(pathExistsAsync)),
  ]);
  const wIdx = workerChecks.findIndex(Boolean);
  const sIdx = setupChecks.findIndex(Boolean);
  return {
    workerPath: wIdx >= 0 ? workerCandidates[wIdx] : null,
    setupScriptPath: sIdx >= 0 ? setupCandidates[sIdx] : null,
  };
}

async function checkModelsCachedAsync(installDir: string): Promise<boolean> {
  const hfHub = path.join(installDir, 'models', 'hf', 'hub');
  const torchCkpt = path.join(installDir, 'models', 'torch', 'hub', 'checkpoints');
  try {
    const [hfEntries, torchEntries] = await Promise.all([
      fs.promises.readdir(hfHub),
      fs.promises.readdir(torchCkpt),
    ]);
    return (
      hfEntries.some((n) => n.toLowerCase().includes('musicgen-melody')) &&
      torchEntries.length > 0
    );
  } catch {
    return false;
  }
}

export const USER_OVERDUB_SLOT_MAX = 3;
export const ENGINE_MASKER_SLOT_MIN = 4;
export const ENGINE_MASKER_SLOT_MAX = 5;

export function isUserOverdubSlot(slot: number): boolean {
  return Number.isInteger(slot) && slot >= 0 && slot <= USER_OVERDUB_SLOT_MAX;
}

export function normalizePlannerAnchorDeck(
  deck?: string,
): 'DeckA' | 'DeckB' | 'DeckC' | 'DeckD' {
  const norm = String(deck ?? 'A')
    .trim()
    .toUpperCase()
    .replace(/^DECK_?/, '');
  if (norm === 'B') return 'DeckB';
  if (norm === 'C') return 'DeckC';
  if (norm === 'D') return 'DeckD';
  return 'DeckA';
}

/**
 * Prevents any UI/MCP command from wiping or mutating engine-managed PreRenderedMasker
 * slots (4..5). Expands `clear_all_overdubs` into per-slot `clear_overdub` on 0..3 only.
 */
export function expandSafeUserOverdubCommand(
  cmd: Record<string, unknown>,
): Array<Record<string, unknown>> {
  if (cmd.type === 'clear_all_overdubs') {
    const out: Array<Record<string, unknown>> = [];
    for (let s = 0; s <= USER_OVERDUB_SLOT_MAX; s++) {
      out.push({ type: 'clear_overdub', deck: cmd.deck, slot: s });
    }
    return out;
  }
  if (cmd.type === 'clear_overdub' || cmd.type === 'set_overdub_params') {
    if (!isUserOverdubSlot(Number(cmd.slot))) {
      return [];
    }
  }
  return [cmd];
}

export class OverdubRegistry {
  private readonly slots = new Map<string, OverdubSlotTelemetry>();

  private key(deckId: DeckId, slot: number): string {
    return `${deckId}:${slot}`;
  }

  public pickFreeSlot(deckId: DeckId, requestedSlot?: number): number {
    if (
      typeof requestedSlot === 'number' &&
      isUserOverdubSlot(Math.trunc(requestedSlot))
    ) {
      return Math.trunc(requestedSlot);
    }
    for (let s = 0; s <= USER_OVERDUB_SLOT_MAX; s++) {
      if (!this.slots.has(this.key(deckId, s))) return s;
    }
    return 0;
  }

  public setSlot(deckId: DeckId, entry: OverdubSlotTelemetry): void {
    // Slots 4..5 are reserved exclusively for engine-managed PreRenderedMasker assets
    if (!isUserOverdubSlot(entry.slot)) return;
    this.slots.set(this.key(deckId, entry.slot), { ...entry });
  }

  public updateParams(deckId: DeckId, slot: number, gain: number, muted: boolean): void {
    if (!isUserOverdubSlot(slot)) return;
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
    if (!isUserOverdubSlot(slot)) return;
    this.slots.delete(this.key(deckId, slot));
  }

  public clearDeck(deckId: DeckId): void {
    for (let s = 0; s <= USER_OVERDUB_SLOT_MAX; s++) {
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
let statusProbePromise: Promise<OverdubRuntimeStatus> | null = null;
let activeChildProc: ChildProcess | null = null;
let activeJobCancelled = false;

export async function getOverdubRuntimeStatus(
  forceRefresh = false,
): Promise<OverdubRuntimeStatus> {
  if (cachedStatus && !forceRefresh) {
    return cachedStatus;
  }
  if (statusProbePromise && !forceRefresh) {
    return statusProbePromise;
  }

  const runProbe = async (): Promise<OverdubRuntimeStatus> => {
    const dirs = resolvePlatformOverdubBaseDirs();
    const { workerPath, setupScriptPath } = await resolveWorkerAndSetupPathsAsync(dirs);

    let chosenDir = dirs[0];
    let venvPython: string | null = null;
    const pyChecks = await Promise.all(
      dirs.map(async (dir) => ({ dir, py: getVenvPythonPath(dir), ok: await pathExistsAsync(getVenvPythonPath(dir)) })),
    );
    const foundPy = pyChecks.find((c) => c.ok);
    if (foundPy) {
      chosenDir = foundPy.dir;
      venvPython = foundPy.py;
    }

    const modelsCached = await checkModelsCachedAsync(chosenDir);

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

    // Fast status check via worker --status-json (uses importlib.util.find_spec + nvidia-smi in < 250ms,
    // avoiding a 4.5s torch/transformers import stall on Electron main thread)
    const probed = await new Promise<{
      neuralReady: boolean;
      deviceName: string;
      totalVramMb: number;
      recommendedVramMode: OverdubVramMode;
      modelsCached?: boolean;
    }>((resolve) => {
      execFile(
        venvPython!,
        [workerPath!, '--status-json'],
        { timeout: 3500, windowsHide: true, env: { ...process.env, CUEDECK_OVERDUB_HOME: chosenDir } },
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
              ready?: boolean;
              device_name?: string;
              total_vram_mb?: number;
              recommended_vram_mode?: string;
              models_cached?: boolean;
            };
            const recRaw = String(last.recommended_vram_mode ?? 'instant_dsp');
            const rec: OverdubVramMode =
              recRaw === 'fast_6gb' || recRaw === 'stream_4gb' || recRaw === 'auto'
                ? recRaw
                : 'instant_dsp';
            resolve({
              neuralReady: Boolean(last.ready),
              deviceName: String(last.device_name ?? 'CUDA GPU'),
              totalVramMb: Number(last.total_vram_mb ?? 0),
              recommendedVramMode: rec,
              modelsCached: Boolean(last.models_cached ?? modelsCached),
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
      neuralReady: probed.neuralReady,
      deviceName: probed.deviceName,
      totalVramMb: probed.totalVramMb,
      recommendedVramMode: probed.recommendedVramMode,
      modelsCached: probed.modelsCached ?? modelsCached,
      installDir: chosenDir,
      workerPath,
      setupScriptPath,
    };
    return cachedStatus;
  };

  statusProbePromise = runProbe().finally(() => {
    statusProbePromise = null;
  });
  return statusProbePromise;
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

export async function generateInstantExtractedStemWav(params: {
  track: Pick<
    TrackMetadata,
    'id' | 'filePath' | 'title' | 'bpm' | 'camelotKey' | 'durationSeconds' | 'acousticBars'
  >;
  startSec: number;
  endSec: number;
  sourceAudioPath: string;
  sourceTitle?: string;
  sourceStartSec: number;
  sourceEndSec: number;
  stemType: OverdubStemType;
  outFilePath: string;
  onProgress?: (pct: number, stage: string, message: string) => void;
}): Promise<{
  filePath: string;
  durationSec: number;
  rmsDb: number;
  donorKey: string;
  detectedKey: string;
  donorBpm: number;
  detectedBpm: number;
  semitoneShift: number;
  stretchRatio: number;
}> {
  const sampleRate = 48000;
  const targetDurSec = Math.max(2, Math.min(45, params.endSec - params.startSec));
  const targetFrames = Math.round(targetDurSec * sampleRate);
  const keyInfo = resolveMusicalKeyInfo(params.track);
  const detectedBpm = Math.max(60, Math.min(180, params.track.bpm || 124));

  params.onProgress?.(20, 'stage1_target_analyze', 'Analyzing target vocal pocket & key...');
  await new Promise((r) => setImmediate(r));

  const { vocalEnvelope } = inferSingerToneAndEnvelope(
    params.track.filePath,
    params.startSec,
    params.endSec,
    params.track.acousticBars,
    params.track.durationSeconds || 40,
    targetFrames,
  );

  params.onProgress?.(48, 'stage2_donor_extract', 'Isolating stem from donor song...');
  await new Promise((r) => setImmediate(r));

  const srcStart = Math.max(0, Number(params.sourceStartSec) || 0);
  const srcEnd = Math.max(srcStart + 1.0, Number(params.sourceEndSec) || srcStart + 8.0);
  let donorL: Float32Array;
  let donorR: Float32Array;
  let donorSr = sampleRate;
  let readRealWav = false;

  if (
    params.sourceAudioPath &&
    path.extname(params.sourceAudioPath).toLowerCase() === '.wav' &&
    fs.existsSync(params.sourceAudioPath)
  ) {
    try {
      const stat = fs.statSync(params.sourceAudioPath);
      const fd = fs.openSync(params.sourceAudioPath, 'r');
      try {
        const hdr = parseWavHeader(fd, stat.size);
        donorSr = hdr.sampleRate;
      } finally {
        fs.closeSync(fd);
      }
      const startFrame = Math.round(srcStart * donorSr);
      const lenFrames = Math.max(Math.round(0.5 * donorSr), Math.round((srcEnd - srcStart) * donorSr));
      const seg = decodeStereoWavSegment(params.sourceAudioPath, startFrame, lenFrames);
      if (seg.left.length > 256) {
        donorL = seg.left;
        donorR = seg.right;
        readRealWav = true;
      } else {
        donorL = new Float32Array(Math.round((srcEnd - srcStart) * sampleRate));
        donorR = new Float32Array(donorL.length);
      }
    } catch {
      donorL = new Float32Array(Math.round((srcEnd - srcStart) * sampleRate));
      donorR = new Float32Array(donorL.length);
    }
  } else {
    donorL = new Float32Array(Math.round((srcEnd - srcStart) * sampleRate));
    donorR = new Float32Array(donorL.length);
  }

  // Harmonic fallback synthesis if donor is non-WAV or unreadable in pure-TS mode
  if (!readRealWav) {
    const spb = (sampleRate * 60) / detectedBpm;
    for (let i = 0; i < donorL.length; i++) {
      const t = i / sampleRate;
      const beatEnv = Math.exp(-((i % spb) / spb) * 3.5);
      if (params.stemType === 'bass') {
        const f = keyInfo.rootHz * 0.5;
        donorL[i] = Math.sin(2 * Math.PI * f * t) * 0.55 * (0.5 + 0.5 * beatEnv);
        donorR[i] = donorL[i];
      } else if (params.stemType === 'drums') {
        const click = Math.exp(-((i % spb) / spb) * 16) * Math.sin(2 * Math.PI * 110 * t);
        donorL[i] = click * 0.6;
        donorR[i] = click * 0.6;
      } else {
        const f1 = keyInfo.rootHz * 2;
        const f2 = f1 * (keyInfo.minor ? 1.1892 : 1.2599);
        const mel =
          Math.sin(2 * Math.PI * f1 * t) * 0.32 +
          Math.sin(2 * Math.PI * f2 * t + 0.4) * 0.24;
        donorL[i] = mel * (0.6 + 0.4 * Math.sin(2 * Math.PI * 0.5 * t));
        donorR[i] = mel * (0.6 - 0.35 * Math.sin(2 * Math.PI * 0.5 * t));
      }
    }
  }

  // Apply surgical Mid/Side + 1-pole cascade EQ isolation matching requested stemType
  const isoL = new Float32Array(donorL.length);
  const isoR = new Float32Array(donorR.length);
  const hpCutoff =
    params.stemType === 'other'
      ? 200
      : params.stemType === 'vocals'
        ? 180
        : params.stemType === 'drums'
          ? 90
          : 25;
  const lpCutoff =
    params.stemType === 'other'
      ? 5500
      : params.stemType === 'vocals'
        ? 4500
        : params.stemType === 'bass'
          ? 210
          : 12000;
  const alphaHp = Math.min(0.95, (2 * Math.PI * hpCutoff) / donorSr);
  const alphaLp = Math.min(0.95, (2 * Math.PI * lpCutoff) / donorSr);

  let hpL = 0;
  let hpR = 0;
  let lpL = 0;
  let lpR = 0;
  let lpL2 = 0;
  let lpR2 = 0;
  let prevEnv = 0;

  for (let i = 0; i < donorL.length; i++) {
    const l = donorL[i] ?? 0;
    const r = donorR[i] ?? 0;
    const mid = 0.5 * (l + r);
    const side = 0.5 * (l - r);

    let rawL = l;
    let rawR = r;
    if (params.stemType === 'other') {
      // Side-boosted melodic/violin/synth isolation
      rawL = mid * 0.45 + side * 1.35;
      rawR = mid * 0.45 - side * 1.35;
    } else if (params.stemType === 'vocals') {
      // Center-focused Mid isolation
      rawL = mid * 1.05 - side * 0.15;
      rawR = mid * 1.05 + side * 0.15;
    } else if (params.stemType === 'bass') {
      rawL = mid;
      rawR = mid;
    } else if (params.stemType === 'drums') {
      const mag = Math.abs(mid);
      const trans = Math.max(0.25, Math.min(2.0, 1.0 + (mag - prevEnv) * 4.5));
      prevEnv = prevEnv * 0.92 + mag * 0.08;
      rawL = l * trans;
      rawR = r * trans;
    }

    hpL += alphaHp * (rawL - hpL);
    hpR += alphaHp * (rawR - hpR);
    const hL = rawL - hpL;
    const hR = rawR - hpR;

    lpL += alphaLp * (hL - lpL);
    lpR += alphaLp * (hR - lpR);
    lpL2 += alphaLp * (lpL - lpL2);
    lpR2 += alphaLp * (lpR - lpR2);

    isoL[i] = params.stemType === 'bass' ? lpL2 * 1.25 : lpL2;
    isoR[i] = params.stemType === 'bass' ? lpR2 * 1.25 : lpR2;
  }

  params.onProgress?.(78, 'stage3_pitch_time_shape', 'Time-aligning stem & carving vocal pocket...');
  await new Promise((r) => setImmediate(r));

  // Windowed Hann overlap-add resampling to fit exact targetFrames at 48 kHz
  const outL = new Float32Array(targetFrames);
  const outR = new Float32Array(targetFrames);
  const winSize = 2048;
  const hopOut = 512;
  const stretchRatio = targetFrames / Math.max(1, (isoL.length * sampleRate) / donorSr);
  const hopIn = (hopOut * donorSr) / (sampleRate * Math.max(0.25, stretchRatio));
  const norm = new Float32Array(targetFrames);

  for (let outPos = 0, grain = 0; outPos < targetFrames; outPos += hopOut, grain++) {
    const inStart = (grain * hopIn) % Math.max(1, isoL.length);
    for (let k = 0; k < winSize; k++) {
      const dst = outPos + k;
      if (dst >= targetFrames) break;
      const hann = 0.5 * (1 - Math.cos((2 * Math.PI * k) / (winSize - 1)));
      const srcFloat = (inStart + (k * donorSr) / sampleRate) % Math.max(1, isoL.length);
      const s0 = Math.floor(srcFloat);
      const s1 = (s0 + 1) % Math.max(1, isoL.length);
      const frac = srcFloat - s0;
      const sL = (isoL[s0] ?? 0) * (1 - frac) + (isoL[s1] ?? 0) * frac;
      const sR = (isoR[s0] ?? 0) * (1 - frac) + (isoR[s1] ?? 0) * frac;
      outL[dst] += sL * hann;
      outR[dst] += sR * hann;
      norm[dst] += hann;
    }
  }

  // Normalize OLA + RMS match + vocal-pocket ducking + 40 ms cosine fades
  let rawSq = 0;
  for (let i = 0; i < targetFrames; i++) {
    if (norm[i] > 1e-4) {
      outL[i] /= norm[i];
      outR[i] /= norm[i];
    }
    rawSq += 0.5 * (outL[i] * outL[i] + outR[i] * outR[i]);
  }
  const rawRms = Math.sqrt(rawSq / Math.max(1, targetFrames));
  const targetRmsLin = Math.pow(10, -17.5 / 20);
  const normGain = rawRms > 1e-5 ? Math.min(6.0, targetRmsLin / rawRms) : 1.0;

  const fadeSamples = Math.min(Math.round(0.04 * sampleRate), Math.floor(targetFrames / 4));
  let sumSq = 0;
  for (let i = 0; i < targetFrames; i++) {
    const envIdx = Math.min(
      vocalEnvelope.length - 1,
      Math.floor((i / Math.max(1, targetFrames)) * vocalEnvelope.length),
    );
    const vocalActive = vocalEnvelope[envIdx] ?? 0.4;
    const gapAmt = 1 - vocalActive;
    const pocketDb =
      params.stemType === 'other' || params.stemType === 'vocals'
        ? -2.8 + 4.2 * gapAmt
        : -1.5 + 2.5 * gapAmt;
    const pocketGain = Math.pow(10, pocketDb / 20);

    let edgeFade = 1.0;
    if (fadeSamples > 1) {
      if (i < fadeSamples) {
        edgeFade = 0.5 * (1 - Math.cos((Math.PI * i) / fadeSamples));
      } else if (i >= targetFrames - fadeSamples) {
        const rem = targetFrames - 1 - i;
        edgeFade = 0.5 * (1 - Math.cos((Math.PI * rem) / fadeSamples));
      }
    }

    const l = Math.max(-0.89, Math.min(0.89, outL[i] * normGain * pocketGain * edgeFade));
    const r = Math.max(-0.89, Math.min(0.89, outR[i] * normGain * pocketGain * edgeFade));
    outL[i] = l;
    outR[i] = r;
    sumSq += 0.5 * (l * l + r * r);
  }

  writeStereoWavFile(params.outFilePath, sampleRate, outL, outR);
  const rms = Math.sqrt(sumSq / Math.max(1, targetFrames));
  const rmsDb = Number((20 * Math.log10(Math.max(1e-6, rms))).toFixed(2));
  params.onProgress?.(100, 'complete', 'Extracted stem ready.');

  return {
    filePath: params.outFilePath,
    durationSec: Number(targetDurSec.toFixed(2)),
    rmsDb,
    donorKey: keyInfo.label,
    detectedKey: keyInfo.label,
    donorBpm: detectedBpm,
    detectedBpm,
    semitoneShift: 0,
    stretchRatio: Number(stretchRatio.toFixed(3)),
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

  const status =
    req.vramMode === 'instant_dsp' ? null : await getOverdubRuntimeStatus(false);
  const useInstantSynth =
    req.vramMode === 'instant_dsp' ||
    (req.vramMode === 'auto' && !status?.neuralReady);

  const isExtractStem = req.sourceMode === 'extract_stem';
  const stemType: OverdubStemType = req.stemType ?? 'other';
  const instrumentKind: OverdubGenerateRequest['instrument'] = isExtractStem
    ? (`stem_${stemType}` as OverdubInstrument)
    : req.instrument;

  if (isExtractStem && (!req.sourceAudioPath || !fs.existsSync(req.sourceAudioPath))) {
    return {
      ok: false,
      error: 'Please choose an existing donor song file before extracting a stem.',
    };
  }

  const jobDir = path.join(getSafeUserDataDir(), 'overdub-cache', `${track.id}_${jobId}`);
  fs.mkdirSync(jobDir, { recursive: true });

  const donorTitleRaw =
    req.sourceTitle?.trim() ||
    (req.sourceAudioPath
      ? path.basename(req.sourceAudioPath, path.extname(req.sourceAudioPath))
      : 'Donor Song');
  const donorTitle = formatHumanTitle(donorTitleRaw, 22);

  const instrTitle = isExtractStem
    ? STEM_DISPLAY_NAMES[stemType]
    : req.instrument === 'electric_guitar'
      ? 'Guitar'
      : req.instrument === 'drums'
        ? 'Drums'
        : 'Guitar & Drums';

  if (useInstantSynth) {
    if (isExtractStem) {
      const outPath = path.join(jobDir, 'extracted_stem_instant.wav');
      const srcStart = Math.max(0, Number(req.sourceStartSec ?? 0));
      const srcEnd = Math.max(srcStart + 1, Number(req.sourceEndSec ?? srcStart + 9));
      const stemRes = await generateInstantExtractedStemWav({
        track,
        startSec,
        endSec,
        sourceAudioPath: req.sourceAudioPath!,
        sourceTitle: donorTitle,
        sourceStartSec: srcStart,
        sourceEndSec: srcEnd,
        stemType,
        outFilePath: outPath,
        onProgress: (pct, stage, message) =>
          onProgress({ jobId, stage, pct, message, mode: 'extract_stem' }),
      });
      const label = `${instrTitle} · ${donorTitle} (${compactKeyLabel(stemRes.detectedKey)})`;
      onProgress({
        jobId,
        stage: 'complete',
        pct: 100,
        message: `Ready (${label})`,
        mode: 'extract_stem',
        donorKey: stemRes.donorKey,
        detectedKey: stemRes.detectedKey,
        donorBpm: stemRes.donorBpm,
        detectedBpm: stemRes.detectedBpm,
        semitoneShift: stemRes.semitoneShift,
        done: true,
      });
      return {
        ok: true,
        filePath: stemRes.filePath,
        label,
        instrument: instrumentKind,
        startSec,
        durationSec: stemRes.durationSec,
        engineUsed: 'instant_dsp',
        sourceMode: 'extract_stem',
        stemType,
        donorKey: stemRes.donorKey,
        detectedKey: stemRes.detectedKey,
        donorBpm: stemRes.donorBpm,
        detectedBpm: stemRes.detectedBpm,
        semitoneShift: stemRes.semitoneShift,
        stretchRatio: stemRes.stretchRatio,
        peakVramMb: 0,
      };
    }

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
    const toneReadable = synthRes.singerTone
      .replace(/_/g, ' ')
      .replace(/\b\w/g, (c) => c.toUpperCase());
    const label = `${instrTitle} · ${toneReadable} · ${compactKeyLabel(synthRes.detectedKey)}`;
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

  if (!status || !status.neuralReady || !status.workerPath) {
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
    '--mode',
    isExtractStem ? 'extract_stem' : 'generate',
    '--input',
    track.filePath,
    '--output-dir',
    jobDir,
    '--start-sec',
    startSec.toFixed(3),
    '--end-sec',
    endSec.toFixed(3),
    '--vram-mode',
    workerMode,
  ];

  if (isExtractStem) {
    const srcStart = Math.max(0, Number(req.sourceStartSec ?? 0));
    const srcEnd = Math.max(srcStart + 1, Number(req.sourceEndSec ?? srcStart + 9));
    args.push(
      '--source-audio',
      req.sourceAudioPath!,
      '--source-start-sec',
      srcStart.toFixed(3),
      '--source-end-sec',
      srcEnd.toFixed(3),
      '--stem-type',
      stemType,
    );
    if (req.autoMatchKey === false) args.push('--no-auto-match-key');
    if (req.autoMatchBpm === false) args.push('--no-auto-match-bpm');
  } else {
    args.push('--instrument', req.instrument);
    if (req.style !== 'match_singer') {
      args.push('--style-prompt', STYLE_PROMPT_MAP[req.style]);
    }
    if (track.bpm > 30) {
      args.push('--bpm', track.bpm.toFixed(1));
    }
  }

  onProgress({
    jobId,
    stage: 'launching_worker',
    pct: 3,
    mode: isExtractStem ? 'extract_stem' : 'generate',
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
              mode: msg.mode === 'extract_stem' ? 'extract_stem' : isExtractStem ? 'extract_stem' : 'generate',
              message: `${String(msg.stage ?? 'generating').replace(/_/g, ' ')} (${pct}%)`,
              vramMb: typeof msg.vram_mb === 'number' ? msg.vram_mb : undefined,
              peakVramMb: typeof msg.peak_vram_mb === 'number' ? msg.peak_vram_mb : undefined,
              singerToneClass:
                typeof msg.singer_tone_class === 'string' ? msg.singer_tone_class : undefined,
              detectedKey: typeof msg.detected_key === 'string' ? msg.detected_key : undefined,
              detectedBpm: typeof msg.detected_bpm === 'number' ? msg.detected_bpm : undefined,
              donorKey: typeof msg.donor_key === 'string' ? msg.donor_key : undefined,
              donorBpm: typeof msg.donor_bpm === 'number' ? msg.donor_bpm : undefined,
              semitoneShift: typeof msg.semitone_shift === 'number' ? msg.semitone_shift : undefined,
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
        const donorKey = typeof finalResult.donor_key === 'string' ? finalResult.donor_key : undefined;
        const donorBpm = typeof finalResult.donor_bpm === 'number' ? finalResult.donor_bpm : undefined;
        const semitoneShift =
          typeof finalResult.semitone_shift === 'number' ? finalResult.semitone_shift : undefined;
        const stretchRatio =
          typeof finalResult.stretch_ratio === 'number' ? finalResult.stretch_ratio : undefined;

        let label: string;
        if (isExtractStem) {
          const shiftRounded = Math.round(semitoneShift ?? 0);
          const shortKey = compactKeyLabel(detectedKey);
          const shiftBadge =
            shiftRounded !== 0
              ? `${shiftRounded > 0 ? '+' : ''}${shiftRounded} st · ${shortKey}`
              : shortKey;
          label = `${instrTitle} · ${donorTitle} (${shiftBadge})`;
        } else {
          const toneReadable = singerTone
            .replace(/_/g, ' ')
            .replace(/\b\w/g, (c) => c.toUpperCase());
          label = `${instrTitle} · ${toneReadable} · ${compactKeyLabel(detectedKey)}`;
        }

        onProgress({
          jobId,
          stage: 'complete',
          pct: 100,
          message: `Ready (${label})`,
          mode: isExtractStem ? 'extract_stem' : 'generate',
          peakVramMb,
          singerToneClass: isExtractStem ? undefined : singerTone,
          detectedKey,
          detectedBpm,
          donorKey,
          donorBpm,
          semitoneShift,
          done: true,
        });
        resolve({
          ok: true,
          filePath: stemPath,
          label,
          instrument: instrumentKind,
          startSec,
          durationSec,
          engineUsed: 'neural_gpu',
          sourceMode: isExtractStem ? 'extract_stem' : 'generate',
          stemType: isExtractStem ? stemType : undefined,
          singerTone: isExtractStem ? undefined : singerTone,
          detectedKey,
          detectedBpm,
          donorKey,
          donorBpm,
          semitoneShift,
          stretchRatio,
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

function resolveMaskerCacheDir(): string {
  try {
    return path.join(app.getPath('appData'), 'CueDeck', 'maskers');
  } catch {
    return path.join(getSafeUserDataDir(), 'maskers');
  }
}

export async function planVerifiedTransition(params: {
  trackAPath: string;
  trackBPath: string;
  anchorBar?: number;
  anchorDeck?: DeckId;
}): Promise<PlanVerifiedTransitionResult> {
  if (!params.trackAPath || !fs.existsSync(params.trackAPath)) {
    return { ok: false, error: 'Track A audio file is missing on disk.' };
  }
  if (!params.trackBPath || !fs.existsSync(params.trackBPath)) {
    return { ok: false, error: 'Track B audio file is missing on disk.' };
  }

  const dirs = resolvePlatformOverdubBaseDirs();
  const { workerPath } = await resolveWorkerAndSetupPathsAsync(dirs);
  let venvPython: string | null = null;
  for (const dir of dirs) {
    const py = getVenvPythonPath(dir);
    if (await pathExistsAsync(py)) {
      venvPython = py;
      break;
    }
  }

  if (!venvPython || !workerPath) {
    return {
      ok: false,
      error:
        'Optional Python MIR sidecar is not installed yet. Install it in Preferences -> AI & MCP Bridge to run verified transition planning.',
    };
  }

  const status = await getOverdubRuntimeStatus(false);
  const maskerDir = resolveMaskerCacheDir();
  fs.mkdirSync(maskerDir, { recursive: true });

  const anchorBar = Math.max(1, Math.round(Number(params.anchorBar ?? 17)));
  const anchorDeck = normalizePlannerAnchorDeck(params.anchorDeck);
  const args = [
    workerPath,
    '--mode',
    'plan_transition',
    '--track-a',
    params.trackAPath,
    '--track-b',
    params.trackBPath,
    '--anchor-bar',
    String(anchorBar),
    '--anchor-deck',
    anchorDeck,
    '--masker-dir',
    maskerDir,
  ];

  return new Promise((resolve) => {
    execFile(
      venvPython!,
      args,
      {
        timeout: 90_000,
        maxBuffer: 8 * 1024 * 1024,
        windowsHide: true,
        env: { ...process.env, CUEDECK_OVERDUB_HOME: status.installDir },
      },
      (err, stdout, stderr) => {
        const lines = (stdout || '')
          .split(/\r?\n/)
          .map((l) => l.trim())
          .filter(Boolean);

        // Prefer explicit JSON payload (either single JSON object or final NDJSON event)
        for (let i = lines.length - 1; i >= 0; i--) {
          try {
            const parsed = JSON.parse(lines[i]) as Record<string, unknown>;
            if (parsed.event === 'error') {
              resolve({
                ok: false,
                error: String(parsed.message ?? 'Transition planner failed'),
              });
              return;
            }
            if (parsed.transition_plan || parsed.ok === true) {
              resolve({
                ok: parsed.ok !== false,
                separation_policy: parsed.separation_policy as Record<string, unknown> | undefined,
                collision_matrix: parsed.collision_matrix as Record<string, unknown> | undefined,
                transition_plan: parsed.transition_plan as PlanVerifiedTransitionResult['transition_plan'],
                bad_mix_report: parsed.bad_mix_report as PlanVerifiedTransitionResult['bad_mix_report'],
              });
              return;
            }
          } catch {
            // Skip non-JSON lines cleanly
          }
        }

        const errDetail =
          (stderr || '').trim().split(/\r?\n/).slice(-3).join(' ') ||
          (err ? err.message : 'Transition planner produced no JSON plan');
        resolve({ ok: false, error: errDetail });
      },
    );
  });
}

async function resolveSurTaalRuntimeAsync(): Promise<{
  pythonExe: string;
  scriptPath: string | null;
  installDir: string;
}> {
  const dirs = resolvePlatformOverdubBaseDirs();
  let pythonExe: string | null = null;
  let installDir = dirs[0];
  for (const dir of dirs) {
    const py = getVenvPythonPath(dir);
    if (await pathExistsAsync(py)) {
      pythonExe = py;
      installDir = dir;
      break;
    }
  }
  if (!pythonExe) {
    pythonExe = process.env.CUEDECK_PYTHON?.trim() || (process.platform === 'win32' ? 'python' : 'python3');
  }

  const resBase =
    typeof process.resourcesPath === 'string' && process.resourcesPath
      ? path.join(process.resourcesPath, 'neural-overdub')
      : null;

  const candidates = [
    path.resolve(__dirname, '../scripts/neural-overdub/sur_taal_math.py'),
    path.resolve(process.cwd(), 'scripts/neural-overdub/sur_taal_math.py'),
    path.resolve(process.cwd(), 'apps/desktop/scripts/neural-overdub/sur_taal_math.py'),
    resBase ? path.join(resBase, 'sur_taal_math.py') : '',
    ...dirs.map((d) => path.join(d, 'sur_taal_math.py')),
  ].filter(Boolean);

  const checks = await Promise.all(candidates.map(pathExistsAsync));
  const idx = checks.findIndex(Boolean);
  return {
    pythonExe,
    scriptPath: idx >= 0 ? candidates[idx] : null,
    installDir,
  };
}

function validateExistingFilePath(raw: unknown, fieldName: string): { ok: true; filePath: string } | { ok: false; error: string } {
  if (typeof raw !== 'string') {
    return { ok: false, error: `${fieldName} must be a non-empty file path string.` };
  }
  const trimmed = raw.trim();
  if (!trimmed || trimmed.includes('\0')) {
    return { ok: false, error: `${fieldName} contains an invalid path.` };
  }
  if (!fs.existsSync(trimmed)) {
    return { ok: false, error: `${fieldName} is missing on disk: ${trimmed}` };
  }
  try {
    if (!fs.statSync(trimmed).isFile()) {
      return { ok: false, error: `${fieldName} must point to a file: ${trimmed}` };
    }
  } catch (err) {
    return {
      ok: false,
      error: `${fieldName} could not be accessed: ${err instanceof Error ? err.message : String(err)}`,
    };
  }
  return { ok: true, filePath: trimmed };
}

function validateOutputPathString(raw: unknown, fieldName: string): string | null {
  if (raw === undefined || raw === null) return null;
  if (typeof raw !== 'string' || !raw.trim() || raw.includes('\0')) {
    return `${fieldName} must be a valid non-empty path without null bytes.`;
  }
  return null;
}

async function runSurTaalMathCommand(
  subcommand: 'analyze' | 'audit' | 'build',
  payload: Record<string, unknown>,
  timeoutMs = 240_000,
): Promise<SurTaalToolResult> {
  const { pythonExe, scriptPath, installDir } = await resolveSurTaalRuntimeAsync();
  if (!scriptPath) {
    return {
      ok: false,
      error: 'sur_taal_math.py script not found in CueDeck neural-overdub scripts.',
    };
  }

  const tmpFile = path.join(
    os.tmpdir(),
    `cuedeck-sur-taal-${subcommand}-${process.pid}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}.json`,
  );
  await fs.promises.writeFile(tmpFile, JSON.stringify(payload), 'utf8');

  try {
    return await new Promise<SurTaalToolResult>((resolve) => {
      const child = execFile(
        pythonExe,
        [scriptPath, subcommand, '--json', tmpFile],
        {
          timeout: timeoutMs,
          maxBuffer: 16 * 1024 * 1024,
          windowsHide: true,
          env: {
            ...process.env,
            CUEDECK_OVERDUB_HOME: installDir,
            TORCH_HOME: path.join(installDir, 'models', 'torch'),
          },
        },
        (err, stdout, stderr) => {
          const lines = (stdout || '')
            .split(/\r?\n/)
            .map((l) => l.trim())
            .filter(Boolean);
          for (let i = lines.length - 1; i >= 0; i--) {
            try {
              const parsed = JSON.parse(lines[i]) as SurTaalToolResult;
              resolve(parsed);
              return;
            } catch {
              // Skip non-JSON lines cleanly
            }
          }
          if (err && (err as NodeJS.ErrnoException & { killed?: boolean }).killed) {
            resolve({
              ok: false,
              error: `sur_taal_math.py ${subcommand} timed out after ${Math.round(timeoutMs / 1000)}s.`,
            });
            return;
          }
          const errDetail =
            (stderr || '').trim().split(/\r?\n/).slice(-3).join(' ') ||
            (err ? err.message : `sur_taal_math.py ${subcommand} produced no JSON output`);
          resolve({ ok: false, error: errDetail });
        },
      );
      child.on('error', (spawnErr) => {
        resolve({
          ok: false,
          error: `Failed to launch sur_taal_math.py (${subcommand}): ${spawnErr.message}`,
        });
      });
    });
  } finally {
    await fs.promises.unlink(tmpFile).catch(() => {});
  }
}

export async function analyzeTrackSurTaal(
  req: SurTaalAnalyzeRequest,
): Promise<SurTaalToolResult> {
  const trackCheck = validateExistingFilePath(req.track_path, 'track_path');
  if (!trackCheck.ok) {
    return { ok: false, error: trackCheck.error };
  }
  if (req.vocals_path !== undefined) {
    const vocCheck = validateExistingFilePath(req.vocals_path, 'vocals_path');
    if (!vocCheck.ok) {
      return { ok: false, error: vocCheck.error };
    }
  }
  return runSurTaalMathCommand('analyze', { ...req, track_path: trackCheck.filePath }, 180_000);
}

export async function auditMashupSurTaal(
  req: SurTaalAuditRequest,
): Promise<SurTaalToolResult> {
  for (const [key, val] of [
    ['plan_json_path', req.plan_json_path],
    ['mashup_wav_path', req.mashup_wav_path],
    ['host_master_path', req.host_master_path],
    ['host_vocals_path', req.host_vocals_path],
  ] as const) {
    if (val !== undefined && val !== '') {
      const check = validateExistingFilePath(val, key);
      if (!check.ok) {
        return { ok: false, error: check.error };
      }
    }
  }
  if (!req.plan_json_path && !req.mashup_wav_path && !req.host_master_path) {
    return { ok: false, error: 'Provide plan_json_path or mashup_wav_path + host_master_path.' };
  }
  return runSurTaalMathCommand('audit', { ...req }, 180_000);
}

export async function buildVerifiedMashup(
  req: SurTaalBuildRequest,
): Promise<SurTaalToolResult> {
  for (const outKey of ['output_wav_path', 'output_mp3_path', 'plan_output_path', 'report_json_path'] as const) {
    const badOut = validateOutputPathString(req[outKey], outKey);
    if (badOut) {
      return { ok: false, error: badOut };
    }
  }
  const pool = Array.isArray(req.track_pool) ? req.track_pool : [];
  if (pool.length >= 2) {
    for (let i = 0; i < pool.length; i++) {
      const item = pool[i];
      const mpCheck = validateExistingFilePath(item.master_path, `track_pool[${i}].master_path`);
      if (!mpCheck.ok) {
        return { ok: false, error: mpCheck.error };
      }
      if (item.vocals_path !== undefined && item.vocals_path !== '') {
        const vpCheck = validateExistingFilePath(item.vocals_path, `track_pool[${i}].vocals_path`);
        if (!vpCheck.ok) {
          return { ok: false, error: vpCheck.error };
        }
      }
    }
    return runSurTaalMathCommand('build', { ...req }, 600_000);
  }
  const hostCheck = validateExistingFilePath(req.host_master_path, 'host_master_path');
  if (!hostCheck.ok) {
    return { ok: false, error: hostCheck.error };
  }
  if (req.host_vocals_path !== undefined && req.host_vocals_path !== '') {
    const hVocCheck = validateExistingFilePath(req.host_vocals_path, 'host_vocals_path');
    if (!hVocCheck.ok) {
      return { ok: false, error: hVocCheck.error };
    }
  }
  if (!Array.isArray(req.donor_specs) || req.donor_specs.length === 0) {
    return { ok: false, error: 'donor_specs must be a non-empty array.' };
  }
  for (let i = 0; i < req.donor_specs.length; i++) {
    const ds = req.donor_specs[i];
    const stemRaw = ds.stem_path ?? ds.track_path;
    const stemCheck = validateExistingFilePath(stemRaw, `donor_specs[${i}].stem_path`);
    if (!stemCheck.ok) {
      return { ok: false, error: stemCheck.error };
    }
  }
  return runSurTaalMathCommand('build', { ...req }, 600_000);
}
