#!/usr/bin/env node
/**
 * 1-click cross-platform runtime provisioner for CueDeck Neural Overdub.
 * Supports Windows (CUDA/CPU), macOS (Apple Silicon MPS/CPU), and Linux (CUDA/CPU).
 */

import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CUDA_INDEX_URL = "https://download.pytorch.org/whl/cu124";
const RUNTIME_DEPS = [
  "transformers",
  "accelerate",
  "demucs",
  "scipy",
  "soundfile",
  "numpy",
  "pedalboard",
  "librosa",
  "pyloudnorm",
  "all-in-one-infer",
  "beat-this",
];

function defaultTargetDir() {
  if (process.platform === "win32") {
    const localAppData = process.env.LOCALAPPDATA || path.join(os.homedir(), "AppData", "Local");
    return path.join(localAppData, "CueDeck", "neural-overdub");
  }
  if (process.platform === "darwin") {
    return path.join(os.homedir(), "Library", "Application Support", "CueDeck", "neural-overdub");
  }
  const xdgData = process.env.XDG_DATA_HOME || path.join(os.homedir(), ".local", "share");
  return path.join(xdgData, "CueDeck", "neural-overdub");
}

function parseArgs(argv) {
  let targetDir = defaultTargetDir();
  let checkOnly = false;
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--check-only") {
      checkOnly = true;
    } else if (arg === "--target-dir" && i + 1 < argv.length) {
      targetDir = path.resolve(argv[i + 1]);
      i += 1;
    } else if (arg.startsWith("--target-dir=")) {
      targetDir = path.resolve(arg.slice("--target-dir=".length));
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }
  return { targetDir, checkOnly };
}

function emit(payload) {
  process.stdout.write(`${JSON.stringify(payload)}\n`);
}

function progress(stage, pct, message) {
  emit({ type: "setup_progress", stage, pct, message });
}

function venvPythonPath(targetDir) {
  const venvDir = path.join(targetDir, ".venv");
  return process.platform === "win32"
    ? path.join(venvDir, "Scripts", "python.exe")
    : path.join(venvDir, "bin", "python");
}

function commandWorks(cmd, args) {
  const res = spawnSync(cmd, args, { encoding: "utf8", windowsHide: true });
  return res.status === 0 && !res.error;
}

function detectNvidiaGpu() {
  if (process.platform === "darwin") return false;
  const res = spawnSync("nvidia-smi", ["--query-gpu=name", "--format=csv,noheader"], {
    encoding: "utf8",
    windowsHide: true,
  });
  return res.status === 0 && !res.error && Boolean((res.stdout || "").trim());
}

function findSystemPython() {
  const candidates =
    process.platform === "win32"
      ? [
          { cmd: "py", prefix: ["-3"] },
          { cmd: "python", prefix: [] },
          { cmd: "python3", prefix: [] },
        ]
      : [
          { cmd: "python3", prefix: [] },
          { cmd: "python", prefix: [] },
        ];

  for (const candidate of candidates) {
    if (commandWorks(candidate.cmd, [...candidate.prefix, "--version"])) {
      return candidate;
    }
  }
  throw new Error("Python 3 interpreter not found on PATH (install Python 3.12 or uv)");
}

function runAsync(cmd, args, label) {
  return new Promise((resolve, reject) => {
    const child = spawn(cmd, args, {
      stdio: ["ignore", "pipe", "pipe"],
      windowsHide: true,
    });
    let tail = "";
    const capture = (chunk) => {
      const text = chunk.toString("utf8");
      tail = (tail + text).slice(-4000);
    };
    child.stdout.on("data", capture);
    child.stderr.on("data", capture);
    child.on("error", (err) => reject(new Error(`${label} failed to start: ${err.message}`)));
    child.on("close", (code) => {
      if (code === 0) {
        resolve();
      } else {
        reject(new Error(`${label} exited with code ${code}: ${tail.trim()}`));
      }
    });
  });
}

function probeWorkerStatus(venvPython, workerPath, cacheDir) {
  if (!fs.existsSync(venvPython) || !fs.existsSync(workerPath)) {
    return { ready: false, reason: "missing_runtime_or_worker" };
  }
  const res = spawnSync(venvPython, [workerPath, "--status-json", "--cache-dir", cacheDir], {
    encoding: "utf8",
    windowsHide: true,
  });
  if (res.status !== 0 || res.error) {
    return {
      ready: false,
      reason: res.error ? res.error.message : (res.stderr || res.stdout || "probe failed").trim(),
    };
  }
  const lines = (res.stdout || "")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  for (let i = lines.length - 1; i >= 0; i -= 1) {
    try {
      const parsed = JSON.parse(lines[i]);
      if (parsed.type === "status") {
        return parsed;
      }
    } catch {
      // ignore non-JSON lines if any
    }
  }
  return { ready: false, reason: "invalid_status_output" };
}

async function main() {
  const { targetDir, checkOnly } = parseArgs(process.argv.slice(2));
  const venvDir = path.join(targetDir, ".venv");
  const venvPython = venvPythonPath(targetDir);
  const workerPath = path.join(targetDir, "overdub_worker.py");
  const cacheDir = path.join(targetDir, "models");

  if (checkOnly) {
    progress("probe", 50, "Checking Neural Overdub runtime status");
    const status = probeWorkerStatus(venvPython, workerPath, cacheDir);
    emit({
      type: "setup_complete",
      ready: Boolean(status.ready),
      venv_python: venvPython,
      worker_path: workerPath,
      status,
    });
    return;
  }

  progress("prepare", 5, `Preparing runtime directory at ${targetDir}`);
  fs.mkdirSync(targetDir, { recursive: true });
  fs.mkdirSync(cacheDir, { recursive: true });

  const bundledWorker = path.join(__dirname, "overdub_worker.py");
  if (!fs.existsSync(bundledWorker)) {
    throw new Error(`Bundled worker script not found at ${bundledWorker}`);
  }
  fs.copyFileSync(bundledWorker, workerPath);
  progress("copy_worker", 15, "Copied overdub_worker.py into runtime directory");

  const hasUv = commandWorks("uv", ["--version"]);
  if (!fs.existsSync(venvPython)) {
    progress("create_venv", 25, hasUv ? "Creating Python 3.12 venv via uv" : "Creating Python venv");
    if (hasUv) {
      try {
        await runAsync("uv", ["venv", venvDir, "--python", "3.12"], "uv venv");
      } catch {
        await runAsync("uv", ["venv", venvDir], "uv venv (default python)");
      }
    } else {
      const py = findSystemPython();
      await runAsync(py.cmd, [...py.prefix, "-m", "venv", venvDir], "python -m venv");
    }
  } else {
    progress("create_venv", 25, "Reusing existing virtual environment");
  }

  const useCuda = detectNvidiaGpu();
  progress(
    "install_torch",
    45,
    useCuda ? "Installing PyTorch + TorchAudio (CUDA cu124)" : "Installing PyTorch + TorchAudio"
  );

  if (hasUv) {
    const torchArgs = ["pip", "install", "--python", venvPython];
    if (useCuda) {
      torchArgs.push("--index-url", CUDA_INDEX_URL);
    }
    torchArgs.push("torch", "torchaudio");
    await runAsync("uv", torchArgs, "uv pip install torch");

    progress("install_deps", 72, "Installing transformers, accelerate, demucs, and audio DSP packages");
    const depArgs = ["pip", "install", "--python", venvPython];
    if (useCuda) {
      depArgs.push("--extra-index-url", CUDA_INDEX_URL);
    }
    depArgs.push(...RUNTIME_DEPS);
    await runAsync("uv", depArgs, "uv pip install dependencies");
  } else {
    const torchArgs = ["-m", "pip", "install", "--upgrade"];
    if (useCuda) {
      torchArgs.push("--index-url", CUDA_INDEX_URL);
    }
    torchArgs.push("torch", "torchaudio");
    await runAsync(venvPython, torchArgs, "pip install torch");

    progress("install_deps", 72, "Installing transformers, accelerate, demucs, and audio DSP packages");
    const depArgs = ["-m", "pip", "install", "--upgrade"];
    if (useCuda) {
      depArgs.push("--extra-index-url", CUDA_INDEX_URL);
    }
    depArgs.push(...RUNTIME_DEPS);
    await runAsync(venvPython, depArgs, "pip install dependencies");
  }

  progress("verify", 92, "Verifying Neural Overdub worker status");
  await runAsync(
    venvPython,
    ["-c", "import torch, torchaudio, transformers, accelerate, demucs, scipy, soundfile, numpy, pedalboard, librosa, pyloudnorm"],
    "verify runtime imports"
  );
  const status = probeWorkerStatus(venvPython, workerPath, cacheDir);
  if (!status.ready) {
    throw new Error(`Verification probe failed: ${JSON.stringify(status)}`);
  }

  emit({
    type: "setup_complete",
    ready: true,
    venv_python: venvPython,
    worker_path: workerPath,
    status,
  });
}

main().catch((err) => {
  emit({
    type: "setup_error",
    stage: "setup",
    message: err instanceof Error ? err.message : String(err),
  });
  process.exit(1);
});
