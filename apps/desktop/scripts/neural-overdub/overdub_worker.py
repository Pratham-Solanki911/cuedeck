#!/usr/bin/env python3
"""CueDeck Neural Overdub GPU Worker.

Vocal-tone-conditioned electric guitar and drum stem overdub generator using
HTDemucs (MIT) + facebook/musicgen-melody. Supports:
  - CUDA fast_6gb (>= 5.2 GiB VRAM): stage-swapped FP16 execution
  - CUDA stream_4gb (< 5.2 GiB VRAM): double-buffered per-layer CPU->GPU streaming
  - Apple Silicon MPS and CPU fallback
  - Fast --status-json environment probe, CLI mode, and JSON-RPC --daemon mode
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import torch


def default_overdub_home() -> Path:
    override = os.environ.get("CUEDECK_OVERDUB_HOME")
    if override:
        return Path(override)
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        xdg_data = os.environ.get("XDG_DATA_HOME")
        base = Path(xdg_data) if xdg_data else (Path.home() / ".local" / "share")
    return base / "CueDeck" / "neural-overdub"


def _preparse_cache_dir(argv: list[str]) -> Path:
    for idx, arg in enumerate(argv):
        if arg == "--cache-dir" and idx + 1 < len(argv):
            return Path(argv[idx + 1]).expanduser()
        if arg.startswith("--cache-dir="):
            return Path(arg.split("=", 1)[1]).expanduser()
    return default_overdub_home() / "models"


def _configure_cache_env(cache_dir: Path | None = None) -> Path:
    models_dir = (cache_dir or _preparse_cache_dir(sys.argv[1:])).resolve()
    hf_dir = models_dir / "hf"
    torch_dir = models_dir / "torch"
    hf_dir.mkdir(parents=True, exist_ok=True)
    torch_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_dir)
    os.environ["TORCH_HOME"] = str(torch_dir)
    return models_dir


MODELS_DIR = _configure_cache_env()

REQUIRED_PACKAGES = (
    "torch",
    "torchaudio",
    "transformers",
    "accelerate",
    "demucs",
    "scipy",
    "soundfile",
    "numpy",
)
VALID_INSTRUMENTS = ("electric_guitar", "drums", "guitar_and_drums")
VALID_MODES = ("generate", "extract_stem", "plan_transition")
VALID_STEM_TYPES = ("other", "vocals", "drums", "bass")
VALID_VRAM_MODES = ("auto", "fast_6gb", "stream_4gb")
VRAM_FAST_THRESHOLD_MB = 5324.8  # 5.2 GiB
MUSICGEN_SR = 32000
MUSICGEN_FRAME_HZ = 50.0


def _models_cached(cache_dir: Path) -> bool:
    candidates = (
        cache_dir / "hf" / "hub" / "models--facebook--musicgen-melody",
        cache_dir / "hub" / "models--facebook--musicgen-melody",
        cache_dir / "models--facebook--musicgen-melody",
    )
    for path in candidates:
        if path.is_dir():
            snapshots = path / "snapshots"
            if snapshots.is_dir() and any(snapshots.iterdir()):
                return True
            if any(path.iterdir()):
                return True
    return False


def run_status_json(cache_dir: Path) -> int:
    missing = [pkg for pkg in REQUIRED_PACKAGES if importlib.util.find_spec(pkg) is None]
    cuda_available = False
    mps_available = False
    torch_version = ""
    device_name = platform.processor() or platform.machine() or "CPU"
    total_vram_mb = 0.0
    recommended_mode = "cpu_fp32"

    if "torch" not in missing:
        try:
            torch_version = importlib.metadata.version("torch")
        except importlib.metadata.PackageNotFoundError:
            torch_version = ""

        # Fast CUDA probe via nvidia-smi avoids loading ~2.4 GB of CUDA DLLs on --status-json (< 0.3s)
        used_fast_probe = False
        if sys.platform != "darwin" and "+cu" in torch_version:
            try:
                smi = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    check=False,
                )
                first_line = (smi.stdout or "").strip().splitlines()[0] if smi.returncode == 0 and smi.stdout.strip() else ""
                if first_line and "," in first_line:
                    gpu_name, mem_mib = [part.strip() for part in first_line.rsplit(",", 1)]
                    total_vram_mb = round(float(mem_mib), 1)
                    device_name = gpu_name
                    cuda_available = True
                    recommended_mode = "fast_6gb" if total_vram_mb >= VRAM_FAST_THRESHOLD_MB else "stream_4gb"
                    used_fast_probe = True
            except Exception:
                used_fast_probe = False

        if not used_fast_probe:
            import torch as _torch

            torch_version = str(_torch.__version__)
            cuda_available = bool(_torch.cuda.is_available())
            mps_available = bool(hasattr(_torch.backends, "mps") and _torch.backends.mps.is_available())
            if cuda_available:
                device_name = str(_torch.cuda.get_device_name(0))
                total_vram_mb = round(_torch.cuda.get_device_properties(0).total_memory / 1048576.0, 1)
                recommended_mode = "fast_6gb" if total_vram_mb >= VRAM_FAST_THRESHOLD_MB else "stream_4gb"
            elif mps_available:
                device_name = "Apple Silicon (MPS)"
                recommended_mode = "mps_fp16"

    payload = {
        "type": "status",
        "ready": len(missing) == 0,
        "python_version": platform.python_version(),
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "mps_available": mps_available,
        "device_name": device_name,
        "total_vram_mb": total_vram_mb,
        "recommended_vram_mode": recommended_mode,
        "models_cached": _models_cached(cache_dir),
        "cache_dir": str(cache_dir),
    }
    if missing:
        payload["missing_packages"] = missing
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0


# Fast exit for --status-json before importing heavy libraries (transformers/scipy/soundfile/torchaudio)
if __name__ == "__main__" and "--status-json" in sys.argv[1:]:
    sys.exit(run_status_json(MODELS_DIR))


import numpy as np
import soundfile as sf
import torch
import torchaudio
from scipy import signal
from transformers import AutoProcessor, MusicgenMelodyForConditionalGeneration
from transformers.generation.streamers import BaseStreamer


PITCH_CLASSES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
# Krumhansl-Schmuckler tonal hierarchy profiles
KRUMHANSL_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
KRUMHANSL_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)


def emit(event: str, **payload: Any) -> None:
    msg = {"event": event, **payload}
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def get_cuda_vram_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return round(torch.cuda.memory_allocated(device) / 1048576.0, 1)


def get_cuda_peak_vram_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return round(torch.cuda.max_memory_allocated(device) / 1048576.0, 1)


def release_gpu_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def resolve_execution_mode(requested_mode: str) -> tuple[torch.device, str]:
    if requested_mode not in VALID_VRAM_MODES:
        raise ValueError(f"Unsupported vram_mode={requested_mode!r}; expected one of {VALID_VRAM_MODES}")

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        total_mb = torch.cuda.get_device_properties(device).total_memory / 1048576.0
        if requested_mode == "auto":
            return device, ("fast_6gb" if total_mb >= VRAM_FAST_THRESHOLD_MB else "stream_4gb")
        return device, requested_mode

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), "mps_fp16"

    return torch.device("cpu"), "cpu_fp32"


def read_audio_slice(
    path: Path, start_sec: float, end_sec: float, lead_in_sec: float
) -> tuple[np.ndarray, int, int, int]:
    """Read [max(0, start_sec - lead_in_sec) .. end_sec] as float32 (2, N) stereo."""
    if not path.exists():
        raise FileNotFoundError(f"Input audio file not found: {path}")
    if end_sec <= start_sec:
        raise ValueError(f"Invalid range: end_sec ({end_sec}) must be > start_sec ({start_sec})")

    info = sf.info(str(path))
    sr = int(info.samplerate)
    total_frames = int(info.frames)

    slice_start_sample = max(0, int(round((start_sec - max(0.0, lead_in_sec)) * sr)))
    region_start_sample = max(0, int(round(start_sec * sr)))
    region_end_sample = min(total_frames, int(round(end_sec * sr)))
    if region_end_sample <= region_start_sample:
        raise ValueError(
            f"Requested window [{start_sec}, {end_sec}]s is outside file duration ({total_frames / sr:.2f}s)"
        )

    frames_to_read = region_end_sample - slice_start_sample
    with sf.SoundFile(str(path), mode="r") as f:
        f.seek(slice_start_sample)
        audio = f.read(frames_to_read, dtype="float32", always_2d=True)

    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]

    lead_in_samples = region_start_sample - slice_start_sample
    target_samples = region_end_sample - region_start_sample
    return np.ascontiguousarray(audio.T), sr, lead_in_samples, target_samples


def resample_tensor(wav: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
    if orig_sr == target_sr:
        return wav
    return torchaudio.functional.resample(
        wav, orig_freq=orig_sr, new_freq=target_sr, rolloff=0.945, lowpass_filter_width=24
    )


def estimate_bass_root_distribution(bass_mono: np.ndarray, sr: int) -> np.ndarray:
    """Return normalized 12-bin pitch-class distribution from 25-180 Hz bass fundamental."""
    dist = np.zeros(12, dtype=np.float64)
    if bass_mono.size < 2048 or float(np.sqrt(np.mean(bass_mono * bass_mono) + 1e-12)) < 1e-4:
        return dist

    try:
        import librosa

        f0 = librosa.yin(bass_mono.astype(np.float32), fmin=25.0, fmax=180.0, sr=sr, frame_length=8192, hop_length=1024)
        rms = librosa.feature.rms(y=bass_mono.astype(np.float32), frame_length=8192, hop_length=1024)[0]
        valid = (rms > max(1e-4, 0.22 * float(np.percentile(rms, 90)))) & (f0 > 26.0) & (f0 < 172.0)
        if np.any(valid):
            midis = np.mod(np.round(69.0 + 12.0 * np.log2(f0[valid] / 440.0)).astype(np.int64), 12)
            dist = np.bincount(midis, weights=rms[valid], minlength=12).astype(np.float64)
    except Exception:
        n_fft = 16384
        hop = 4096
        pad = np.pad(bass_mono, (0, max(0, n_fft - bass_mono.size)))
        _, _, zxx = signal.stft(pad, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
        mag = np.abs(zxx)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        mask = (freqs >= 25.0) & (freqs <= 172.0)
        sub_m = mag[mask]
        sub_f = freqs[mask]
        if sub_m.size:
            peak_idx = np.argmax(sub_m, axis=0)
            peak_f = sub_f[peak_idx]
            peak_e = sub_m[peak_idx, np.arange(sub_m.shape[1])]
            midis = np.mod(np.round(69.0 + 12.0 * np.log2(np.maximum(peak_f, 20.0) / 440.0)).astype(np.int64), 12)
            dist = np.bincount(midis, weights=peak_e, minlength=12).astype(np.float64)

    total = float(dist.sum())
    if total > 1e-12:
        dist /= total
    return dist


def estimate_key_with_bass(melody_mono: np.ndarray, bass_mono: np.ndarray, sr: int) -> str:
    """Combine 12-bin melodic chroma with isolated bass f0 tonic + dominant-pedal resolution."""
    n_fft = 8192
    hop = 2048
    m_pad = np.pad(melody_mono, (0, max(0, n_fft - melody_mono.size)))
    _, _, zxx = signal.stft(m_pad, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    mag = np.abs(zxx)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    valid = (freqs >= 65.0) & (freqs <= 4500.0)
    power_v = (mag[valid] ** 2).sum(axis=1)
    if float(power_v.sum()) <= 1e-12:
        return "C major"

    midi = 69.0 + 12.0 * np.log2(freqs[valid] / 440.0)
    pitch_class = np.mod(np.round(midi).astype(np.int64), 12)
    chroma = np.bincount(pitch_class, weights=power_v, minlength=12).astype(np.float64)
    chroma_n = chroma - chroma.mean()
    chroma_std = float(np.linalg.norm(chroma_n))
    if chroma_std <= 1e-12:
        return "C major"

    bass_dist = estimate_bass_root_distribution(bass_mono, sr)
    has_bass = float(bass_dist.sum()) > 0.5
    maj_n = KRUMHANSL_MAJOR - KRUMHANSL_MAJOR.mean()
    min_n = KRUMHANSL_MINOR - KRUMHANSL_MINOR.mean()
    maj_den = float(np.linalg.norm(maj_n)) * chroma_std
    min_den = float(np.linalg.norm(min_n)) * chroma_std

    best_score = -1e9
    best_key = "C major"
    for root in range(12):
        rot = np.roll(chroma_n, -root)
        maj_c = float(np.dot(rot, maj_n) / maj_den)
        min_c = float(np.dot(rot, min_n) / min_den)
        if has_bass:
            v_pc = (root + 7) % 12
            b6_of_v = (v_pc + 8) % 12  # b3 of parent minor
            b2_of_v = (v_pc + 1) % 12  # b6 of parent minor
            nat2_of_v = (v_pc + 2) % 12
            is_phrygian_pedal_of_root = (
                bass_dist[v_pc] >= 0.25
                and bass_dist[b6_of_v] >= 0.12
                and bass_dist[b2_of_v] > bass_dist[nat2_of_v] * 2.0
            )
            # If current `root` itself is acting as a Phrygian V-pedal of `(root + 5) % 12`, withhold tonic credit
            self_is_phrygian_v = (
                bass_dist[root] >= 0.25
                and bass_dist[(root + 8) % 12] >= 0.12
                and bass_dist[(root + 1) % 12] > bass_dist[(root + 2) % 12] * 2.0
            )
            direct_bass = -0.45 if self_is_phrygian_v else float(bass_dist[root])
            pedal_bass = (float(bass_dist[v_pc]) + 0.5 * float(bass_dist[b6_of_v])) if is_phrygian_pedal_of_root else 0.0
            maj_score = 0.55 * maj_c + 0.35 * direct_bass
            min_score = 0.55 * min_c + 0.35 * direct_bass + 0.60 * pedal_bass
        else:
            maj_score = maj_c
            min_score = min_c

        if maj_score > best_score:
            best_score = maj_score
            best_key = f"{PITCH_CLASSES[root]} major"
        if min_score > best_score:
            best_score = min_score
            best_key = f"{PITCH_CLASSES[root]} minor"

    return best_key


def estimate_key_and_scale(mono: np.ndarray, sr: int) -> str:
    n_fft = 8192
    hop = 2048
    if mono.size < n_fft:
        mono = np.pad(mono, (0, n_fft - mono.size))
    _, _, zxx = signal.stft(mono, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    mag = np.abs(zxx)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    valid = (freqs >= 80.0) & (freqs <= 4000.0)
    freqs_v = freqs[valid]
    power_v = (mag[valid] ** 2).sum(axis=1)
    if float(power_v.sum()) <= 1e-12:
        return "C major"

    midi = 69.0 + 12.0 * np.log2(freqs_v / 440.0)
    pitch_class = np.mod(np.round(midi).astype(np.int64), 12)
    chroma = np.bincount(pitch_class, weights=power_v, minlength=12).astype(np.float64)
    chroma_norm = chroma - chroma.mean()
    chroma_std = float(np.linalg.norm(chroma_norm))
    if chroma_std <= 1e-12:
        return "C major"

    maj_norm = KRUMHANSL_MAJOR - KRUMHANSL_MAJOR.mean()
    min_norm = KRUMHANSL_MINOR - KRUMHANSL_MINOR.mean()
    maj_denom = float(np.linalg.norm(maj_norm)) * chroma_std
    min_denom = float(np.linalg.norm(min_norm)) * chroma_std

    best_score = -2.0
    best_key = "C major"
    for root in range(12):
        rot_chroma = np.roll(chroma_norm, -root)
        maj_corr = float(np.dot(rot_chroma, maj_norm) / maj_denom)
        if maj_corr > best_score:
            best_score = maj_corr
            best_key = f"{PITCH_CLASSES[root]} major"
        min_corr = float(np.dot(rot_chroma, min_norm) / min_denom)
        if min_corr > best_score:
            best_score = min_corr
            best_key = f"{PITCH_CLASSES[root]} minor"
    return best_key


def estimate_bpm(mono: np.ndarray, sr: int) -> float:
    n_fft = 2048
    hop = 512
    if mono.size < n_fft * 4:
        return 120.0
    _, _, zxx = signal.stft(mono, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    mag = np.abs(zxx)
    flux = np.maximum(0.0, np.diff(mag, axis=1)).sum(axis=0)
    if flux.size < 32 or float(flux.std()) <= 1e-9:
        return 120.0
    flux = flux - flux.mean()
    acf = np.correlate(flux, flux, mode="full")[flux.size - 1 :]
    fps = sr / float(hop)
    min_lag = max(1, int(round(fps * 60.0 / 175.0)))
    max_lag = min(acf.size - 1, int(round(fps * 60.0 / 65.0)))
    if max_lag <= min_lag:
        return 120.0
    best_lag = min_lag + int(np.argmax(acf[min_lag : max_lag + 1]))
    bpm = 60.0 * fps / float(best_lag)
    return round(bpm, 1)


@dataclass
class SingerAnalysis:
    detected_key: str
    detected_bpm: float
    singer_tone_class: str
    spectral_centroid_hz: float
    spectral_flatness: float
    vocal_active_ratio: float
    gap_mask: np.ndarray  # float32 (target_samples,) in [0, 1], 1 = vocal breathing gap


def analyze_vocals_and_gaps(
    vocals_region: np.ndarray,
    other_region: np.ndarray,
    mix_region: np.ndarray,
    sr: int,
    target_samples: int,
    bpm_override: float | None,
) -> SingerAnalysis:
    vocal_mono = vocals_region.mean(axis=0)
    other_mono = other_region.mean(axis=0)
    mix_mono = mix_region.mean(axis=0)

    hop_ms = 20
    win_ms = 50
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    win = max(hop + 1, int(round(sr * win_ms / 1000.0)))

    pad_tail = (win - (vocal_mono.size % hop)) % hop + win
    padded = np.pad(vocal_mono, (0, pad_tail))
    n_frames = 1 + (vocal_mono.size) // hop
    frames = np.lib.stride_tricks.sliding_window_view(padded, win)[::hop][:n_frames]
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)

    peak_rms = float(np.percentile(frame_rms, 95)) if frame_rms.size else 0.0
    silence_floor = 10.0 ** (-45.0 / 20.0)
    vad_thresh = max(silence_floor, 0.18 * peak_rms)
    active_frames = frame_rms > vad_thresh
    vocal_active_ratio = float(np.mean(active_frames)) if active_frames.size else 0.0

    if vocal_active_ratio < 0.05:
        gap_mask = np.ones(target_samples, dtype=np.float32)
    else:
        speech_env = active_frames.astype(np.float32)
        smooth_frames = max(3, int(round(50.0 / hop_ms)) | 1)
        kernel = np.hanning(smooth_frames + 2)[1:-1]
        kernel = (kernel / kernel.sum()).astype(np.float32)
        speech_smooth = np.convolve(speech_env, kernel, mode="same")
        speech_smooth = np.clip(speech_smooth, 0.0, 1.0)
        x_frames = np.linspace(0.0, 1.0, num=speech_smooth.size, dtype=np.float64)
        x_samples = np.linspace(0.0, 1.0, num=target_samples, dtype=np.float64)
        speech_samples = np.interp(x_samples, x_frames, speech_smooth).astype(np.float32)
        gap_mask = np.clip(1.0 - speech_samples, 0.0, 1.0)

    tone_source = vocal_mono if vocal_active_ratio >= 0.05 else other_mono
    n_fft = 2048
    stft_hop = 512
    _, _, zxx = signal.stft(tone_source, fs=sr, nperseg=n_fft, noverlap=n_fft - stft_hop, window="hann")
    mag_full = np.abs(zxx)
    freqs_full = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    vocal_band = (freqs_full >= 80.0) & (freqs_full <= 8000.0)
    mag = mag_full[vocal_band]
    power = mag * mag + 1e-12
    freqs = freqs_full[vocal_band][:, None]

    stft_rms = np.sqrt(np.mean(power, axis=0))
    stft_thresh = max(1e-5, 0.18 * float(np.percentile(stft_rms, 95)))
    active_stft = stft_rms > stft_thresh
    if not np.any(active_stft):
        active_stft = np.ones(mag.shape[1], dtype=bool)

    mag_act = mag[:, active_stft]
    pow_act = power[:, active_stft]
    mag_sum = np.maximum(mag_act.sum(axis=0), 1e-9)
    centroid_per_frame = (freqs * mag_act).sum(axis=0) / mag_sum
    flatness_per_frame = np.exp(np.mean(np.log(pow_act), axis=0)) / np.mean(pow_act, axis=0)
    high_mask = freqs[:, 0] >= 2500.0
    high_ratio_per_frame = pow_act[high_mask].sum(axis=0) / np.maximum(pow_act.sum(axis=0), 1e-12)

    centroid_hz = float(np.median(centroid_per_frame))
    flatness = float(np.median(flatness_per_frame))
    high_ratio = float(np.median(high_ratio_per_frame))
    active_rms_db = 20.0 * math.log10(
        max(float(np.median(frame_rms[active_frames])) if np.any(active_frames) else 1e-4, 1e-9)
    )

    if centroid_hz < 1450.0 and flatness < 0.045 and high_ratio < 0.16:
        tone_class = "soft_intimate"
    elif centroid_hz >= 2050.0 or flatness >= 0.085 or (high_ratio >= 0.26 and active_rms_db > -24.0):
        tone_class = "intense_raspy"
    else:
        tone_class = "warm_melodic"

    key_source = vocal_mono if vocal_active_ratio >= 0.12 else (0.5 * vocal_mono + 0.5 * other_mono)
    detected_key = estimate_key_and_scale(key_source, sr)
    detected_bpm = float(bpm_override) if bpm_override is not None else estimate_bpm(mix_mono, sr)

    return SingerAnalysis(
        detected_key=detected_key,
        detected_bpm=detected_bpm,
        singer_tone_class=tone_class,
        spectral_centroid_hz=round(centroid_hz, 1),
        spectral_flatness=round(flatness, 5),
        vocal_active_ratio=round(vocal_active_ratio, 3),
        gap_mask=gap_mask,
    )


def build_prompt(instrument: str, analysis: SingerAnalysis, style_prompt: str | None) -> str:
    if style_prompt and style_prompt.strip():
        return style_prompt.strip()

    key = analysis.detected_key
    bpm = int(round(analysis.detected_bpm))
    tone = analysis.singer_tone_class

    if instrument == "electric_guitar":
        if tone == "soft_intimate":
            return (
                f"warm clean ambient chorus electric guitar arpeggios and expressive sustained fills "
                f"in {key}, {bpm} BPM, intimate studio tube amp, no vocals, no drums"
            )
        if tone == "intense_raspy":
            return (
                f"saturated high-gain tube-amp rock lead electric guitar riff and expressive bends "
                f"in {key}, {bpm} BPM, punchy studio recording, no vocals, no drums"
            )
        return (
            f"solo blues rock overdriven electric guitar riff and melodic licks "
            f"in {key}, {bpm} BPM, crisp studio tube amplifier recording, no vocals, no drums"
        )

    if instrument == "drums":
        if tone == "soft_intimate":
            return (
                f"tight intimate brushed snare and warm rimshot acoustic drum groove, {bpm} BPM, "
                f"crisp ghost notes, studio recording, no vocals, no melody"
            )
        if tone == "intense_raspy":
            return (
                f"powerful driving stadium rock acoustic drum kit beat, heavy punchy kick and cracking snare fills, "
                f"{bpm} BPM, crisp studio drums, no vocals, no melody"
            )
        return (
            f"tight punchy studio acoustic drum kit beat and snare fills, {bpm} BPM, "
            f"crisp kick snare hi-hat groove, no vocals, no melody"
        )

    if tone == "soft_intimate":
        return (
            f"warm clean chorus electric guitar accompaniment with tight soft brushed acoustic drum groove "
            f"in {key}, {bpm} BPM, studio recording, no vocals"
        )
    if tone == "intense_raspy":
        return (
            f"high-gain rock lead electric guitar and punchy driving stadium acoustic drum kit "
            f"in {key}, {bpm} BPM, studio recording, no vocals"
        )
    return (
        f"blues-rock overdriven electric guitar and tight punchy studio acoustic drum kit groove "
        f"in {key}, {bpm} BPM, studio recording, no vocals"
    )


class _ProgressTokenStreamer(BaseStreamer):
    def __init__(self, total_steps: int, device: torch.device, stage: str, pct_start: int, pct_end: int) -> None:
        self.total_steps = max(1, total_steps)
        self.device = device
        self.stage = stage
        self.pct_start = pct_start
        self.pct_end = pct_end
        self.step = 0

    def put(self, value: torch.Tensor) -> None:
        self.step += 1
        if self.step == 1 or self.step % 25 == 0 or self.step >= self.total_steps:
            frac = min(1.0, self.step / float(self.total_steps))
            pct = int(round(self.pct_start + frac * (self.pct_end - self.pct_start)))
            emit(
                "progress",
                stage=self.stage,
                pct=pct,
                vram_mb=get_cuda_vram_mb(self.device),
                peak_vram_mb=get_cuda_peak_vram_mb(self.device),
                token_step=self.step,
                total_steps=self.total_steps,
            )

    def end(self) -> None:
        pass


class DoubleBufferedLayerStreamer:
    """True per-layer CPU<->GPU streamer using 2 pre-allocated GPU slots and an async copy stream."""

    def __init__(self, layers: torch.nn.ModuleList, device: torch.device, dtype: torch.dtype) -> None:
        self.layers = layers
        self.num_layers = len(layers)
        self.device = device
        self.dtype = dtype
        self.hooks: list[Any] = []
        self.cpu_states: list[dict[str, torch.Tensor]] = []
        self.slots: list[dict[str, torch.Tensor]] = []
        self.copy_stream: torch.cuda.Stream | None = None
        self.slot_free_events: list[torch.cuda.Event] = []
        self.prefetched_layer = [-1, -1]

    def __enter__(self) -> "DoubleBufferedLayerStreamer":
        for layer in self.layers:
            state: dict[str, torch.Tensor] = {}
            for name, param in layer.named_parameters():
                t = param.detach().to(device="cpu", dtype=self.dtype).contiguous()
                if self.device.type == "cuda":
                    t = t.pin_memory()
                param.data = t
                state[f"p:{name}"] = t
            for name, buf in layer.named_buffers():
                t = buf.detach().to(device="cpu").contiguous()
                if self.device.type == "cuda":
                    t = t.pin_memory()
                buf.data = t
                state[f"b:{name}"] = t
            self.cpu_states.append(state)

        # mytail: assumes homogeneous decoder layer shapes across MusicgenMelodyDecoder.layers;
        # heterogeneous blocks would require per-layer max-shape staging buffers.
        template = self.cpu_states[0]
        for _ in range(2):
            self.slots.append({k: torch.empty_like(v, device=self.device) for k, v in template.items()})

        if self.device.type == "cuda":
            self.copy_stream = torch.cuda.Stream(device=self.device)
            default_stream = torch.cuda.current_stream(self.device)
            for _ in range(2):
                ev = torch.cuda.Event()
                ev.record(default_stream)
                self.slot_free_events.append(ev)

        self._launch_prefetch(0)

        for idx, layer in enumerate(self.layers):
            self.hooks.append(layer.register_forward_pre_hook(self._make_pre_hook(idx)))
            self.hooks.append(layer.register_forward_hook(self._make_post_hook(idx)))
        return self

    def _launch_prefetch(self, layer_idx: int) -> None:
        slot_idx = layer_idx & 1
        cpu_state = self.cpu_states[layer_idx]
        slot = self.slots[slot_idx]
        if self.copy_stream is not None:
            self.copy_stream.wait_event(self.slot_free_events[slot_idx])
            with torch.cuda.stream(self.copy_stream):
                for key, cpu_t in cpu_state.items():
                    slot[key].copy_(cpu_t, non_blocking=True)
        else:
            for key, cpu_t in cpu_state.items():
                slot[key].copy_(cpu_t)
        self.prefetched_layer[slot_idx] = layer_idx

    def _bind_layer(self, layer_idx: int, tensors: dict[str, torch.Tensor]) -> None:
        layer = self.layers[layer_idx]
        for name, param in layer.named_parameters():
            param.data = tensors[f"p:{name}"]
        for name, buf in layer.named_buffers():
            buf.data = tensors[f"b:{name}"]

    def _make_pre_hook(self, layer_idx: int):
        def _pre_hook(_mod: torch.nn.Module, _inputs: Any) -> None:
            slot_idx = layer_idx & 1
            if self.prefetched_layer[slot_idx] != layer_idx:
                self._launch_prefetch(layer_idx)
            if self.copy_stream is not None:
                torch.cuda.current_stream(self.device).wait_stream(self.copy_stream)
            self._bind_layer(layer_idx, self.slots[slot_idx])
            self._launch_prefetch((layer_idx + 1) % self.num_layers)

        return _pre_hook

    def _make_post_hook(self, layer_idx: int):
        def _post_hook(_mod: torch.nn.Module, _inputs: Any, _output: Any) -> None:
            slot_idx = layer_idx & 1
            if self.device.type == "cuda":
                self.slot_free_events[slot_idx].record(torch.cuda.current_stream(self.device))
            self._bind_layer(layer_idx, self.cpu_states[layer_idx])

        return _post_hook

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
        if self.copy_stream is not None:
            self.copy_stream.synchronize()
        for idx in range(self.num_layers):
            if idx < len(self.cpu_states):
                self._bind_layer(idx, self.cpu_states[idx])
        self.slots.clear()
        self.cpu_states.clear()
        self.slot_free_events.clear()
        release_gpu_memory(self.device)


def _move_text_conditioning_modules(model: MusicgenMelodyForConditionalGeneration, target: torch.device | str) -> None:
    model.text_encoder.to(target)
    if hasattr(model, "enc_to_dec_proj"):
        model.enc_to_dec_proj.to(target)
    if hasattr(model, "audio_enc_to_dec_proj"):
        model.audio_enc_to_dec_proj.to(target)


def _move_decoder_non_layer_modules(
    model: MusicgenMelodyForConditionalGeneration, target: torch.device | str, dtype: torch.dtype
) -> None:
    dec = model.decoder.model.decoder
    dec.embed_tokens.to(device=target, dtype=dtype)
    dec.embed_positions.to(device=target, dtype=dtype)
    dec.layer_norm.to(device=target, dtype=dtype)
    model.decoder.lm_heads.to(device=target, dtype=dtype)


def apply_vocal_pocket_and_edges(
    stem: np.ndarray,
    sr: int,
    instrument: str,
    gap_mask: np.ndarray,
) -> np.ndarray:
    """Apply HPF (for guitar), dynamic 1.85 kHz vocal-pocket carve, gap swell, and 40ms edges."""
    out = stem.astype(np.float32, copy=True)

    if instrument == "electric_guitar":
        sos_hp = signal.butter(4, 110.0 / (0.5 * sr), btype="highpass", output="sos")
        out = signal.sosfiltfilt(sos_hp, out, axis=1).astype(np.float32)

    rms = float(np.sqrt(np.mean(out * out) + 1e-12))
    if rms > 1e-6:
        target_rms = 10.0 ** (-18.0 / 20.0)
        gain = min(target_rms / rms, 0.85 / max(float(np.max(np.abs(out))), 1e-6))
        out *= gain

    f0 = 1850.0
    if f0 < 0.45 * sr:
        q = 1.1
        gain_db = -3.5
        a_lin = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * math.pi * f0 / float(sr)
        alpha = math.sin(w0) / (2.0 * q)
        b0 = 1.0 + alpha * a_lin
        b1 = -2.0 * math.cos(w0)
        b2 = 1.0 - alpha * a_lin
        a0 = 1.0 + alpha / a_lin
        a1 = -2.0 * math.cos(w0)
        a2 = 1.0 - alpha / a_lin
        b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
        a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
        carved = signal.filtfilt(b, a, out, axis=1).astype(np.float32)
        speech_active = (1.0 - gap_mask)[None, :]
        out = gap_mask[None, :] * out + speech_active * carved

    if instrument in ("electric_guitar", "guitar_and_drums"):
        env_db = -3.0 + 5.0 * gap_mask
    else:
        env_db = -1.5 + 2.5 * gap_mask
    out *= (10.0 ** (env_db / 20.0))[None, :]

    peak = float(np.max(np.abs(out)))
    if peak > 0.89:
        out *= 0.89 / peak

    fade_len = min(int(round(0.040 * sr)), out.shape[1] // 4)
    if fade_len > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_len, dtype=np.float32)))
        out[:, :fade_len] *= ramp[None, :]
        out[:, -fade_len:] *= ramp[::-1][None, :]

    return np.ascontiguousarray(out, dtype=np.float32)


def compute_musical_semitone_shift(donor_key: str, target_key: str) -> float:
    """Smallest transposition in [-5, +6] semitones aligning tonic pitch class."""

    def _root_pc(label: str) -> int:
        parts = label.strip().split()
        if not parts:
            return 0
        pc_name = parts[0]
        return PITCH_CLASSES.index(pc_name) if pc_name in PITCH_CLASSES else 0

    diff = (_root_pc(target_key) - _root_pc(donor_key)) % 12
    if diff > 6:
        diff -= 12
    return float(diff)


def compute_folded_bpm_ratio(donor_bpm: float, target_bpm: float) -> float:
    """Duration multiplier to match donor BPM to target BPM, folding 0.5x/2x half/double-time."""
    if donor_bpm <= 0.0 or target_bpm <= 0.0:
        return 1.0
    best_mult = min((0.5, 1.0, 2.0), key=lambda m: abs(math.log2((donor_bpm * m) / target_bpm)))
    ratio = (donor_bpm * best_mult) / target_bpm
    return float(min(1.45, max(0.68, ratio)))


def phase_locked_time_stretch(
    audio_2ch: np.ndarray,
    stretch_ratio: float,
    n_fft: int = 4096,
    hop: int = 512,
) -> np.ndarray:
    """Laroche-Dolson peak phase-locked STFT phase vocoder preserving bowed transients and stereo coherence."""
    n_samples = audio_2ch.shape[1]
    if n_samples == 0 or abs(stretch_ratio - 1.0) < 1e-4:
        return np.ascontiguousarray(audio_2ch, dtype=np.float32)

    target_len = max(1, int(round(n_samples * stretch_ratio)))
    win = signal.windows.hann(n_fft, sym=False).astype(np.float64)
    pad = n_fft
    padded = np.pad(audio_2ch.astype(np.float64), ((0, 0), (pad, pad + n_fft)))
    total_pad_len = padded.shape[1]
    t_in = 1 + (total_pad_len - n_fft) // hop

    # Vectorized analysis STFT: shape (2, F, T_in)
    frames_l = np.lib.stride_tricks.sliding_window_view(padded[0], n_fft)[::hop][:t_in]
    frames_r = np.lib.stride_tricks.sliding_window_view(padded[1], n_fft)[::hop][:t_in]
    spec = np.stack(
        [np.fft.rfft(frames_l * win[None, :], axis=1).T, np.fft.rfft(frames_r * win[None, :], axis=1).T],
        axis=0,
    )
    n_bins = spec.shape[1]
    omega = (2.0 * np.pi * np.arange(n_bins, dtype=np.float64) * hop) / float(n_fft)

    mag_spec = np.abs(spec)
    angle_spec = np.angle(spec)
    mag_shared = np.sqrt(0.5 * (mag_spec[0] ** 2 + mag_spec[1] ** 2))
    bin_indices = np.arange(n_bins)

    t_out = max(2, int(round((t_in - 1) * stretch_ratio)) + 1)
    out_len = (t_out - 1) * hop + n_fft
    out_buf = np.zeros((2, out_len), dtype=np.float64)
    norm_buf = np.zeros(out_len, dtype=np.float64)
    win_sq = win * win

    prev_theta = angle_spec[:, :, 0].copy()
    for m in range(t_out):
        pos = m / stretch_ratio
        i = min(int(math.floor(pos)), t_in - 2)
        frac = pos - i
        i_near = i if frac < 0.5 else i + 1

        mag = (1.0 - frac) * mag_spec[:, :, i] + frac * mag_spec[:, :, i + 1]
        if m == 0:
            synth_phase = angle_spec[:, :, 0].copy()
        else:
            dphi = angle_spec[:, :, i + 1] - angle_spec[:, :, i] - omega[None, :]
            dphi = (dphi + np.pi) % (2.0 * np.pi) - np.pi
            true_adv = omega[None, :] + dphi

            shared_m = (1.0 - frac) * mag_shared[:, i] + frac * mag_shared[:, i + 1]
            inner_peaks = np.where((shared_m[1:-1] >= shared_m[:-2]) & (shared_m[1:-1] >= shared_m[2:]))[0] + 1
            peaks = inner_peaks if inner_peaks.size > 0 else np.array([0, n_bins - 1], dtype=np.int64)

            right = np.searchsorted(peaks, bin_indices)
            left = np.clip(right - 1, 0, peaks.size - 1)
            right_c = np.clip(right, 0, peaks.size - 1)
            choose_right = np.abs(peaks[right_c] - bin_indices) < np.abs(bin_indices - peaks[left])
            nearest_peak = peaks[np.where(choose_right, right_c, left)]

            theta_peaks = prev_theta[:, peaks] + true_adv[:, peaks]
            nearest_idx = np.where(choose_right, right_c, left)
            ana_near = angle_spec[:, :, i_near]
            synth_phase = theta_peaks[:, nearest_idx] + (ana_near - ana_near[:, peaks][:, nearest_idx])

        prev_theta = synth_phase
        y_frame = np.fft.irfft(mag * np.exp(1j * synth_phase), n=n_fft, axis=1)
        start = m * hop
        out_buf[:, start : start + n_fft] += y_frame * win[None, :]
        norm_buf[start : start + n_fft] += win_sq

    valid = norm_buf > 1e-8
    out_buf[:, valid] /= norm_buf[valid][None, :]

    pad_out = int(round(pad * stretch_ratio))
    sliced = out_buf[:, pad_out : pad_out + target_len]
    if sliced.shape[1] < target_len:
        sliced = np.pad(sliced, ((0, 0), (0, target_len - sliced.shape[1])))
    return np.ascontiguousarray(sliced, dtype=np.float32)


def kaiser_sinc_resample(audio_2ch: np.ndarray, ratio: float) -> np.ndarray:
    """Anti-aliased Kaiser-windowed polyphase sinc resampling by exact sample ratio."""
    if abs(ratio - 1.0) < 1e-5 or audio_2ch.shape[1] == 0:
        return np.ascontiguousarray(audio_2ch, dtype=np.float32)
    target_len = max(1, int(round(audio_2ch.shape[1] * ratio)))
    frac = Fraction(ratio).limit_denominator(512)
    resampled = signal.resample_poly(
        audio_2ch.astype(np.float64), frac.numerator, frac.denominator, axis=1, window=("kaiser", 12.0)
    )
    if resampled.shape[1] < target_len:
        resampled = np.pad(resampled, ((0, 0), (0, target_len - resampled.shape[1])))
    else:
        resampled = resampled[:, :target_len]
    return np.ascontiguousarray(resampled, dtype=np.float32)


def pitch_shift_and_time_stretch(
    audio_2ch: np.ndarray,
    semitones: float,
    stretch_ratio: float,
    sr: int = 48000,
    n_fft: int = 4096,
    hop: int = 512,
) -> np.ndarray:
    """Independent pitch shift (semitones) and tempo time-stretch (duration multiplier)."""
    n_samples = audio_2ch.shape[1]
    if n_samples == 0 or (abs(semitones) < 1e-4 and abs(stretch_ratio - 1.0) < 1e-4):
        return np.ascontiguousarray(audio_2ch, dtype=np.float32)

    expected_len = max(1, int(round(n_samples * stretch_ratio)))
    try:
        import pedalboard

        if hasattr(pedalboard, "time_stretch"):
            pad_s = 0.40
            pad_n = int(round(pad_s * sr))
            padded = np.pad(audio_2ch.astype(np.float32), ((0, 0), (pad_n, pad_n)))
            stretched = pedalboard.time_stretch(
                padded,
                sr,
                stretch_factor=1.0 / max(stretch_ratio, 1e-4),
                pitch_shift_in_semitones=float(semitones),
                high_quality=True,
                transient_mode="smooth",
                transient_detector="soft",
                preserve_formants=True,
            )
            trim_n = int(round(pad_n * stretch_ratio))
            out = stretched[:, trim_n : trim_n + expected_len]
            if out.shape[1] < expected_len:
                out = np.pad(out, ((0, 0), (0, expected_len - out.shape[1])))
            return np.ascontiguousarray(out[:, :expected_len], dtype=np.float32)
    except Exception:
        pass

    pitch_factor = 2.0 ** (semitones / 12.0)
    pv_stretch = stretch_ratio * pitch_factor
    stretched = phase_locked_time_stretch(audio_2ch, pv_stretch, n_fft=n_fft, hop=hop)
    out = kaiser_sinc_resample(stretched, 1.0 / pitch_factor)
    if out.shape[1] < expected_len:
        out = np.pad(out, ((0, 0), (0, expected_len - out.shape[1])))
    else:
        out = out[:, :expected_len]
    return np.ascontiguousarray(out, dtype=np.float32)


def apply_peaking_eq(audio_2ch: np.ndarray, sr: int, freq_hz: float, gain_db: float, q: float) -> np.ndarray:
    if abs(gain_db) < 1e-3 or freq_hz >= 0.45 * sr:
        return audio_2ch
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / float(sr)
    alpha = math.sin(w0) / (2.0 * q)
    b0 = 1.0 + alpha * a_lin
    b1 = -2.0 * math.cos(w0)
    b2 = 1.0 - alpha * a_lin
    a0 = 1.0 + alpha / a_lin
    a1 = -2.0 * math.cos(w0)
    a2 = 1.0 - alpha / a_lin
    b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return signal.filtfilt(b, a, audio_2ch, axis=1).astype(np.float32)


def apply_stereo_hall_reverb_tail(
    audio_2ch: np.ndarray,
    sr: int,
    decay_sec: float = 0.9,
    wet_db: float = -14.0,
    tail_pad_sec: float = 0.95,
    seed: int = 101,
) -> np.ndarray:
    """Apply subtle studio hall/plate stereo reverb (400 Hz HPF / 6 kHz LPF) with natural tail."""
    ir_len = max(int(round(decay_sec * 2.2 * sr)), 1024)
    rng = np.random.default_rng(seed)
    t = np.arange(ir_len, dtype=np.float64) / float(sr)
    tau = max(0.05, decay_sec / 4.6)
    env = np.exp(-t / tau)
    ir = rng.standard_normal((2, ir_len)) * env[None, :]

    # Distinct stereo pre-delay and early reflections
    pre_l = int(round(0.018 * sr))
    pre_r = int(round(0.024 * sr))
    ir[0, :pre_l] = 0.0
    ir[1, :pre_r] = 0.0
    for tap_ms, gain in ((22, 0.35), (37, 0.28), (53, 0.20), (71, 0.14)):
        idx_l = min(ir_len - 1, int(round(tap_ms * 0.001 * sr)))
        idx_r = min(ir_len - 1, int(round((tap_ms + 5) * 0.001 * sr)))
        ir[0, idx_l] += gain
        ir[1, idx_r] -= gain * 0.9

    sos_bp = signal.butter(2, [400.0 / (0.5 * sr), min(0.95, 6000.0 / (0.5 * sr))], btype="bandpass", output="sos")
    ir = signal.sosfilt(sos_bp, ir, axis=1)
    for ch in range(2):
        norm = float(np.sqrt(np.sum(ir[ch] ** 2) + 1e-12))
        ir[ch] /= norm

    pad_samples = int(round(tail_pad_sec * sr))
    dry_pad = np.pad(audio_2ch.astype(np.float64), ((0, 0), (0, pad_samples)))
    wet_lin = 10.0 ** (wet_db / 20.0)
    out = dry_pad.copy()
    for ch in range(2):
        wet_ch = signal.fftconvolve(audio_2ch[ch].astype(np.float64), ir[ch], mode="full")[: dry_pad.shape[1]]
        out[ch] += wet_lin * wet_ch

    # Smooth tail fade-out over last 220 ms so tail decays cleanly to zero
    fade_len = min(int(round(0.220 * sr)), out.shape[1] // 4)
    if fade_len > 1:
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_len, dtype=np.float64)))
        out[:, -fade_len:] *= ramp[None, :]

    return np.ascontiguousarray(out, dtype=np.float32)


def lookahead_true_peak_limit(audio_2ch: np.ndarray, sr: int, ceiling_dbtp: float = -1.0) -> tuple[np.ndarray, float]:
    """Smooth lookahead peak limiter guaranteeing 4x oversampled true peak <= ceiling_dbtp."""
    from scipy.ndimage import maximum_filter1d

    out = audio_2ch.astype(np.float64, copy=True)
    # 4x oversampled true peak probe + safety target (-0.05 dB margin)
    target_lin = 10.0 ** ((ceiling_dbtp - 0.06) / 20.0)
    os_4x = signal.resample_poly(out, 4, 1, axis=1)
    true_peak_before = float(np.max(np.abs(os_4x))) if os_4x.size else 0.0

    # Compute local peak envelope across 4x oversampled mapped back to 1x
    abs_env = np.max(np.abs(os_4x), axis=0)
    # Downsample 4x envelope by taking max of each 4-sample block
    pad_4 = (-abs_env.size) % 4
    if pad_4:
        abs_env = np.pad(abs_env, (0, pad_4))
    env_1x = abs_env.reshape(-1, 4).max(axis=1)[: out.shape[1]]

    lookahead = max(3, int(round(0.004 * sr)))
    held = maximum_filter1d(env_1x, size=lookahead * 2 + 1)
    desired_gain = np.where(held > target_lin, target_lin / np.maximum(held, 1e-12), 1.0)
    smooth_win = max(5, int(round(0.012 * sr)) | 1)
    kernel = np.hanning(smooth_win + 2)[1:-1]
    kernel /= kernel.sum()
    gain_smooth = np.minimum(desired_gain, np.convolve(desired_gain, kernel, mode="same"))

    out *= gain_smooth[None, :]
    os_after = signal.resample_poly(out, 4, 1, axis=1)
    true_peak_after = float(np.max(np.abs(os_after))) if os_after.size else 0.0
    ceiling_lin = 10.0 ** (ceiling_dbtp / 20.0)
    if true_peak_after > ceiling_lin:
        scale = (ceiling_lin * 0.995) / true_peak_after
        out *= scale
        true_peak_after *= scale

    tp_db = round(20.0 * math.log10(max(true_peak_after, 1e-12)), 3)
    return np.ascontiguousarray(out, dtype=np.float32), tp_db


class OverdubEngine:
    def __init__(self) -> None:
        self.htdemucs: Any = None
        self.processor: Any = None
        self.musicgen: MusicgenMelodyForConditionalGeneration | None = None
        self.musicgen_dtype: torch.dtype | None = None

    def _get_htdemucs(self) -> Any:
        if self.htdemucs is None:
            from demucs.pretrained import get_model

            model = get_model("htdemucs")
            model.eval()
            self.htdemucs = model
        return self.htdemucs

    def _get_musicgen(self, dtype: torch.dtype) -> tuple[Any, MusicgenMelodyForConditionalGeneration]:
        if self.processor is None:
            self.processor = AutoProcessor.from_pretrained("facebook/musicgen-melody")
        if self.musicgen is None or self.musicgen_dtype != dtype:
            self.musicgen = MusicgenMelodyForConditionalGeneration.from_pretrained(
                "facebook/musicgen-melody",
                dtype=dtype,
                low_cpu_mem_usage=True,
            )
            self.musicgen.eval()
            self.musicgen_dtype = dtype
        return self.processor, self.musicgen

    def _run_htdemucs(self, audio_2ch: np.ndarray, src_sr: int, device: torch.device) -> tuple[dict[str, np.ndarray], int]:
        from demucs.apply import apply_model

        htdemucs = self._get_htdemucs()
        demucs_sr = int(htdemucs.samplerate)
        mix_t = torch.from_numpy(audio_2ch).unsqueeze(0)
        mix_t = resample_tensor(mix_t, src_sr, demucs_sr)

        htdemucs.to(device)
        try:
            with torch.no_grad():
                stems_t = apply_model(
                    htdemucs,
                    mix_t,
                    shifts=1,
                    split=True,
                    overlap=0.25,
                    progress=False,
                    device=device,
                )
        finally:
            htdemucs.to("cpu")
            release_gpu_memory(device)

        stems_np = stems_t.squeeze(0).cpu().numpy()
        out = {name: stems_np[idx] for idx, name in enumerate(htdemucs.sources)}
        return out, demucs_sr

    def generate(
        self,
        input_path: Path,
        start_sec: float,
        end_sec: float,
        instrument: str,
        output_dir: Path,
        vram_mode: str = "auto",
        style_prompt: str | None = None,
        bpm_override: float | None = None,
        lead_in_sec: float = 2.0,
        seed: int = 42,
        guidance_scale: float = 3.0,
    ) -> dict[str, Any]:
        if instrument not in VALID_INSTRUMENTS:
            raise ValueError(f"Unsupported instrument={instrument!r}; expected one of {VALID_INSTRUMENTS}")

        t0 = time.perf_counter()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        device, mode_used = resolve_execution_mode(vram_mode)
        model_dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        output_dir.mkdir(parents=True, exist_ok=True)
        emit("progress", stage="init", pct=5, vram_mb=get_cuda_vram_mb(device), vram_mode=mode_used)

        slice_audio, src_sr, lead_in_samples, target_samples = read_audio_slice(
            input_path, start_sec, end_sec, lead_in_sec
        )
        duration_sec = target_samples / float(src_sr)
        song_region = slice_audio[:, lead_in_samples : lead_in_samples + target_samples]

        emit("progress", stage="stage1_htdemucs_separate", pct=12, vram_mb=get_cuda_vram_mb(device))
        stems_demucs, demucs_sr = self._run_htdemucs(slice_audio, src_sr, device)
        lead_in_demucs = int(round(lead_in_samples * (demucs_sr / float(src_sr))))
        target_demucs = int(round(target_samples * (demucs_sr / float(src_sr))))

        vocals_region = stems_demucs["vocals"][:, lead_in_demucs : lead_in_demucs + target_demucs]
        other_region = stems_demucs["other"][:, lead_in_demucs : lead_in_demucs + target_demucs]
        mix_demucs_t = resample_tensor(torch.from_numpy(song_region), src_sr, demucs_sr).numpy()

        analysis = analyze_vocals_and_gaps(
            vocals_region=vocals_region,
            other_region=other_region,
            mix_region=mix_demucs_t,
            sr=demucs_sr,
            target_samples=target_samples,
            bpm_override=bpm_override,
        )
        prompt = build_prompt(instrument, analysis, style_prompt)

        emit(
            "progress",
            stage="stage1_analysis_complete",
            pct=24,
            vram_mb=get_cuda_vram_mb(device),
            peak_vram_mb=get_cuda_peak_vram_mb(device),
            detected_key=analysis.detected_key,
            detected_bpm=analysis.detected_bpm,
            singer_tone_class=analysis.singer_tone_class,
        )

        melody_src = vocals_region if analysis.vocal_active_ratio >= 0.05 else other_region
        melody_mono_32k = (
            resample_tensor(torch.from_numpy(melody_src.mean(axis=0, keepdims=True)), demucs_sr, MUSICGEN_SR)
            .squeeze(0)
            .numpy()
        )

        emit("progress", stage="stage2_load_musicgen", pct=28, vram_mb=get_cuda_vram_mb(device))
        processor, model = self._get_musicgen(model_dtype)

        inputs = processor(
            audio=melody_mono_32k,
            sampling_rate=MUSICGEN_SR,
            text=[prompt],
            padding=True,
            return_tensors="pt",
        )
        inputs["input_ids"] = inputs["input_ids"].to(device)
        inputs["attention_mask"] = inputs["attention_mask"].to(device)
        if "input_features" in inputs and inputs["input_features"] is not None:
            inputs["input_features"] = inputs["input_features"].to(device=device, dtype=model_dtype)

        target_frames = int(math.ceil(duration_sec * MUSICGEN_FRAME_HZ))
        max_new_tokens = min(1499, max(16, target_frames + model.decoder.num_codebooks))

        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        orig_prepare_enc = model._prepare_encoder_hidden_states_kwargs_for_generation
        orig_audio_decode = model.audio_encoder.decode

        def _stage2_prepare_enc(inputs_tensor, model_kwargs, model_input_name, generation_config):
            emit("progress", stage="stage2_text_melody_encode", pct=34, vram_mb=get_cuda_vram_mb(device))
            _move_text_conditioning_modules(model, device)
            try:
                out_kwargs = orig_prepare_enc(inputs_tensor, model_kwargs, model_input_name, generation_config)
            finally:
                _move_text_conditioning_modules(model, "cpu")
                release_gpu_memory(device)
            return out_kwargs

        streamer = _ProgressTokenStreamer(
            total_steps=max_new_tokens,
            device=device,
            stage="stage3_decoder_generate",
            pct_start=38,
            pct_end=80,
        )

        model._prepare_encoder_hidden_states_kwargs_for_generation = _stage2_prepare_enc

        audio_values: torch.Tensor
        try:
            if mode_used == "stream_4gb":
                _move_decoder_non_layer_modules(model, device, model_dtype)
                with DoubleBufferedLayerStreamer(model.decoder.model.decoder.layers, device, model_dtype) as layer_ctx:
                    def _stage3_decode_stream(output_ids, audio_scales=None):
                        layer_ctx.__exit__(None, None, None)
                        _move_decoder_non_layer_modules(model, "cpu", model_dtype)
                        release_gpu_memory(device)
                        emit("progress", stage="stage3_encodec_decode", pct=83, vram_mb=get_cuda_vram_mb(device))
                        model.audio_encoder.to(device=device, dtype=torch.float32)
                        try:
                            return orig_audio_decode(output_ids, audio_scales=audio_scales)
                        finally:
                            model.audio_encoder.to("cpu")
                            release_gpu_memory(device)

                    model.audio_encoder.decode = _stage3_decode_stream
                    with torch.no_grad():
                        audio_values = model.generate(
                            **inputs,
                            max_new_tokens=max_new_tokens,
                            do_sample=True,
                            guidance_scale=guidance_scale,
                            streamer=streamer,
                        )
            else:
                def _stage2b_prepare_enc_and_load_decoder(inputs_tensor, model_kwargs, model_input_name, generation_config):
                    out_kwargs = _stage2_prepare_enc(inputs_tensor, model_kwargs, model_input_name, generation_config)
                    model.decoder.to(device=device, dtype=model_dtype)
                    return out_kwargs

                def _stage3_decode_fast(output_ids, audio_scales=None):
                    model.decoder.to("cpu")
                    release_gpu_memory(device)
                    emit("progress", stage="stage3_encodec_decode", pct=83, vram_mb=get_cuda_vram_mb(device))
                    model.audio_encoder.to(device=device, dtype=torch.float32)
                    try:
                        return orig_audio_decode(output_ids, audio_scales=audio_scales)
                    finally:
                        model.audio_encoder.to("cpu")
                        release_gpu_memory(device)

                model._prepare_encoder_hidden_states_kwargs_for_generation = _stage2b_prepare_enc_and_load_decoder
                model.audio_encoder.decode = _stage3_decode_fast
                with torch.no_grad():
                    audio_values = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        guidance_scale=guidance_scale,
                        streamer=streamer,
                    )
        finally:
            model._prepare_encoder_hidden_states_kwargs_for_generation = orig_prepare_enc
            model.audio_encoder.decode = orig_audio_decode
            _move_text_conditioning_modules(model, "cpu")
            model.decoder.to("cpu")
            model.audio_encoder.to("cpu")
            release_gpu_memory(device)

        emit("progress", stage="stage4_htdemucs_strip", pct=88, vram_mb=get_cuda_vram_mb(device))
        gen_wav = audio_values[0].detach().cpu().to(torch.float32)
        if gen_wav.shape[0] == 1:
            gen_wav = gen_wav.repeat(2, 1)

        gen_at_src = resample_tensor(gen_wav, MUSICGEN_SR, src_sr).numpy()
        if gen_at_src.shape[1] < target_samples:
            gen_at_src = np.pad(gen_at_src, ((0, 0), (0, target_samples - gen_at_src.shape[1])))
        else:
            gen_at_src = gen_at_src[:, :target_samples]

        gen_stems, gen_demucs_sr = self._run_htdemucs(gen_at_src, src_sr, device)

        def _to_target_sr(stem_arr: np.ndarray) -> np.ndarray:
            t = resample_tensor(torch.from_numpy(stem_arr), gen_demucs_sr, src_sr).numpy()
            if t.shape[1] < target_samples:
                t = np.pad(t, ((0, 0), (0, target_samples - t.shape[1])))
            return np.ascontiguousarray(t[:, :target_samples], dtype=np.float32)

        if instrument == "electric_guitar":
            raw_stem = _to_target_sr(gen_stems["other"])
            shaped_stem = apply_vocal_pocket_and_edges(raw_stem, src_sr, instrument, analysis.gap_mask)
        elif instrument == "drums":
            raw_stem = _to_target_sr(gen_stems["drums"])
            shaped_stem = apply_vocal_pocket_and_edges(raw_stem, src_sr, instrument, analysis.gap_mask)
        else:
            other_sr = _to_target_sr(gen_stems["other"])
            sos_hp = signal.butter(4, 110.0 / (0.5 * src_sr), btype="highpass", output="sos")
            other_hpf = signal.sosfiltfilt(sos_hp, other_sr, axis=1).astype(np.float32)
            drums_sr = _to_target_sr(gen_stems["drums"])
            raw_stem = 0.85 * other_hpf + 0.90 * drums_sr
            shaped_stem = apply_vocal_pocket_and_edges(raw_stem, src_sr, instrument, analysis.gap_mask)

        if np.isnan(shaped_stem).any() or np.isinf(shaped_stem).any():
            raise RuntimeError("Generated stem contains NaN or Inf samples")

        stem_rms = float(np.sqrt(np.mean(shaped_stem * shaped_stem) + 1e-12))
        stem_rms_db = round(20.0 * math.log10(stem_rms), 2)

        mixed = song_region + shaped_stem
        mix_peak = float(np.max(np.abs(mixed)))
        if mix_peak > 0.98:
            mixed = np.tanh(mixed / max(mix_peak, 1.0) * 1.15).astype(np.float32) * 0.95

        stem_path = output_dir / "overdub_stem.wav"
        preview_path = output_dir / "preview_mixed.wav"
        sf.write(str(stem_path), shaped_stem.T, src_sr, subtype="PCM_24")
        sf.write(str(preview_path), mixed.T, src_sr, subtype="PCM_24")

        elapsed_sec = round(time.perf_counter() - t0, 2)
        peak_vram_mb = get_cuda_peak_vram_mb(device)

        emit("progress", stage="complete", pct=100, vram_mb=get_cuda_vram_mb(device), peak_vram_mb=peak_vram_mb)

        analysis_dict = asdict(analysis)
        analysis_dict.pop("gap_mask", None)
        return {
            **analysis_dict,
            "mode": "generate",
            "instrument": instrument,
            "vram_mode_used": mode_used,
            "peak_vram_mb": peak_vram_mb,
            "generation_time_sec": elapsed_sec,
            "stem_rms_db": stem_rms_db,
            "sample_rate": src_sr,
            "channels": int(shaped_stem.shape[0]),
            "duration_sec": round(duration_sec, 3),
            "prompt_used": prompt,
            "overdub_stem_path": str(stem_path),
            "preview_mixed_path": str(preview_path),
        }

    def extract_stem(
        self,
        input_path: Path,
        start_sec: float,
        end_sec: float,
        source_audio: Path,
        source_start_sec: float,
        source_end_sec: float,
        output_dir: Path,
        stem_type: str = "other",
        auto_match_key: bool = True,
        auto_match_bpm: bool = True,
        semitone_override: float | None = None,
        donor_instrumental: bool | None = None,
        lead_in_sec: float = 2.0,
        vram_mode: str = "auto",
    ) -> dict[str, Any]:
        if stem_type not in VALID_STEM_TYPES:
            raise ValueError(f"Unsupported stem_type={stem_type!r}; expected one of {VALID_STEM_TYPES}")

        t0 = time.perf_counter()
        device, mode_used = resolve_execution_mode(vram_mode)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        output_dir.mkdir(parents=True, exist_ok=True)
        emit("progress", stage="init", pct=5, vram_mb=get_cuda_vram_mb(device), mode="extract_stem")

        # Stage 1: Target track analysis (key, BPM, vocal pockets)
        target_slice, src_sr, tgt_lead_in, target_samples = read_audio_slice(
            input_path, start_sec, end_sec, lead_in_sec
        )
        duration_sec = target_samples / float(src_sr)
        song_region = target_slice[:, tgt_lead_in : tgt_lead_in + target_samples]

        emit("progress", stage="stage1_target_analyze", pct=18, vram_mb=get_cuda_vram_mb(device))
        tgt_stems, demucs_sr = self._run_htdemucs(target_slice, src_sr, device)
        tgt_lead_d = int(round(tgt_lead_in * (demucs_sr / float(src_sr))))
        tgt_len_d = int(round(target_samples * (demucs_sr / float(src_sr))))
        tgt_vocals = tgt_stems["vocals"][:, tgt_lead_d : tgt_lead_d + tgt_len_d]
        tgt_other = tgt_stems["other"][:, tgt_lead_d : tgt_lead_d + tgt_len_d]
        tgt_bass = tgt_stems["bass"][:, tgt_lead_d : tgt_lead_d + tgt_len_d]
        tgt_mix_d = resample_tensor(torch.from_numpy(song_region), src_sr, demucs_sr).numpy()

        tgt_analysis = analyze_vocals_and_gaps(
            vocals_region=tgt_vocals,
            other_region=tgt_other,
            mix_region=tgt_mix_d,
            sr=demucs_sr,
            target_samples=target_samples,
            bpm_override=None,
        )

        # Use wider context (+/- 16s) for reliable BPM/key estimation on short or drumless slices
        target_info = sf.info(str(input_path))
        ctx_t_start = max(0.0, start_sec - 16.0)
        ctx_t_end = min(float(target_info.duration), end_sec + 16.0)
        if (end_sec - start_sec) < 24.0 and (ctx_t_end - ctx_t_start) > (end_sec - start_sec) + 2.0:
            ctx_t_audio, ctx_t_sr, _, _ = read_audio_slice(input_path, ctx_t_start, ctx_t_end, lead_in_sec=0.0)
            ctx_t_stems, ctx_t_d_sr = self._run_htdemucs(ctx_t_audio, ctx_t_sr, device)
            target_bpm = estimate_bpm((ctx_t_stems["drums"] + ctx_t_stems["bass"]).mean(axis=0), ctx_t_d_sr)
            target_key = estimate_key_with_bass(
                (ctx_t_stems["other"] + ctx_t_stems["vocals"]).mean(axis=0),
                ctx_t_stems["bass"].mean(axis=0),
                ctx_t_d_sr,
            )
        else:
            target_bpm = tgt_analysis.detected_bpm
            target_key = estimate_key_with_bass(
                (tgt_other + tgt_vocals).mean(axis=0), tgt_bass.mean(axis=0), demucs_sr
            )

        # Stage 2: Padded donor extraction & analysis
        emit("progress", stage="stage2_donor_extract", pct=45, vram_mb=get_cuda_vram_mb(device))
        donor_info = sf.info(str(source_audio))
        donor_pad_end = min(float(donor_info.duration), source_end_sec + 2.0)
        donor_pad_slice, donor_sr, d_lead_in, d_target_samples = read_audio_slice(
            source_audio, source_start_sec, source_end_sec, lead_in_sec=2.0
        )
        post_extra = int(round(max(0.0, donor_pad_end - source_end_sec) * donor_sr))
        if post_extra > 0:
            slice_start = max(0, int(round((source_start_sec - 2.0) * donor_sr)))
            total_frames = min(int(donor_info.frames) - slice_start, d_lead_in + d_target_samples + post_extra)
            with sf.SoundFile(str(source_audio), mode="r") as f:
                f.seek(slice_start)
                d_raw = f.read(total_frames, dtype="float32", always_2d=True)
            if d_raw.shape[1] == 1:
                d_raw = np.repeat(d_raw, 2, axis=1)
            elif d_raw.shape[1] > 2:
                d_raw = d_raw[:, :2]
            donor_pad_slice = np.ascontiguousarray(d_raw.T)

        donor_stems_d, donor_demucs_sr = self._run_htdemucs(donor_pad_slice, donor_sr, device)
        d_lead_d = int(round(d_lead_in * (donor_demucs_sr / float(donor_sr))))
        d_len_d = int(round(d_target_samples * (donor_demucs_sr / float(donor_sr))))

        donor_other_d = donor_stems_d["other"][:, d_lead_d : d_lead_d + d_len_d]
        donor_vocals_d = donor_stems_d["vocals"][:, d_lead_d : d_lead_d + d_len_d]
        donor_bass_d = donor_stems_d["bass"][:, d_lead_d : d_lead_d + d_len_d]
        donor_drums_d = donor_stems_d["drums"][:, d_lead_d : d_lead_d + d_len_d]
        donor_rhythm_d = (donor_drums_d + donor_bass_d)

        # audio-dj-mixing safeguard: if donor slice lacks heavy drums (drums < full - 14 dB),
        # bypass HTDemucs on the exported `other` stem and preserve the raw 48 kHz studio master!
        donor_raw_region = donor_pad_slice[:, d_lead_in : d_lead_in + d_target_samples]
        raw_rms_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(donor_raw_region * donor_raw_region))), 1e-9))
        drums_rms_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(donor_drums_d * donor_drums_d))), 1e-9))
        bypass_demucs_for_raw = stem_type == "other" and drums_rms_db < (raw_rms_db - 14.0)

        # On vocal-free instrumental donor slices with drums, sum `other + vocals` so U-Net never strips bow harmonics.
        other_rms_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(donor_other_d * donor_other_d))), 1e-9))
        voc_rms_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(donor_vocals_d * donor_vocals_d))), 1e-9))
        use_other_plus_vocals = stem_type == "other" and (
            donor_instrumental is True or (donor_instrumental is None and voc_rms_db < other_rms_db - 9.0)
        )
        if not bypass_demucs_for_raw:
            if use_other_plus_vocals:
                donor_sel_d = donor_other_d + donor_vocals_d
            else:
                donor_sel_d = donor_stems_d[stem_type][:, d_lead_d : d_lead_d + d_len_d]

        donor_mel_d = donor_other_d + donor_vocals_d
        donor_bass_rms_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(donor_bass_d * donor_bass_d))), 1e-9))
        need_wide_donor_ctx = (source_end_sec - source_start_sec) < 24.0 or donor_bass_rms_db < -28.0
        ctx_d_start = max(0.0, source_start_sec - 45.0)
        ctx_d_end = min(float(donor_info.duration), source_end_sec + 45.0)
        if ctx_d_end - ctx_d_start > 65.0:
            # Prefer pre-context on outro/late slices, post-context on intro/early slices
            if source_end_sec + 15.0 >= float(donor_info.duration):
                ctx_d_start = max(0.0, ctx_d_end - 65.0)
            else:
                ctx_d_end = min(float(donor_info.duration), ctx_d_start + 65.0)
        if need_wide_donor_ctx and (ctx_d_end - ctx_d_start) > (source_end_sec - source_start_sec) + 2.0:
            ctx_d_audio, ctx_d_sr, _, _ = read_audio_slice(source_audio, ctx_d_start, ctx_d_end, lead_in_sec=0.0)
            ctx_d_stems, ctx_d_d_sr = self._run_htdemucs(ctx_d_audio, ctx_d_sr, device)
            donor_bpm = estimate_bpm((ctx_d_stems["drums"] + ctx_d_stems["bass"]).mean(axis=0), ctx_d_d_sr)
            donor_key = estimate_key_with_bass(
                (ctx_d_stems["other"] + ctx_d_stems["vocals"]).mean(axis=0),
                ctx_d_stems["bass"].mean(axis=0),
                ctx_d_d_sr,
            )
        else:
            donor_bpm = estimate_bpm(donor_rhythm_d.mean(axis=0), donor_demucs_sr)
            donor_key = estimate_key_with_bass(donor_mel_d.mean(axis=0), donor_bass_d.mean(axis=0), donor_demucs_sr)

        # Bring selected donor stem to target sample rate and apply warm EQ floor (no telephone bandpass)
        if bypass_demucs_for_raw:
            donor_stem_sr = resample_tensor(torch.from_numpy(donor_raw_region), donor_sr, src_sr).numpy()
        else:
            donor_stem_sr = resample_tensor(torch.from_numpy(donor_sel_d), donor_demucs_sr, src_sr).numpy()
        if stem_type == "other":
            sos = signal.butter(4, 90.0 / (0.5 * src_sr), btype="highpass", output="sos")
            donor_stem_sr = signal.sosfiltfilt(sos, donor_stem_sr, axis=1).astype(np.float32)
        elif stem_type == "vocals":
            sos = signal.butter(4, 110.0 / (0.5 * src_sr), btype="highpass", output="sos")
            donor_stem_sr = signal.sosfiltfilt(sos, donor_stem_sr, axis=1).astype(np.float32)
        elif stem_type == "bass":
            sos = signal.butter(4, min(0.95, 220.0 / (0.5 * src_sr)), btype="lowpass", output="sos")
            donor_stem_sr = signal.sosfiltfilt(sos, donor_stem_sr, axis=1).astype(np.float32)

        # Stage 3: Key + BPM matching via pedalboard.time_stretch (with phase-locked STFT fallback)
        emit("progress", stage="stage3_pitch_time_shape", pct=72, vram_mb=get_cuda_vram_mb(device))
        if semitone_override is not None:
            semitone_shift = float(semitone_override)
        elif auto_match_key and stem_type != "drums":
            semitone_shift = compute_musical_semitone_shift(donor_key, target_key)
        else:
            semitone_shift = 0.0

        stretch_ratio = (
            compute_folded_bpm_ratio(donor_bpm, target_bpm) if auto_match_bpm else 1.0
        )

        transformed = pitch_shift_and_time_stretch(
            donor_stem_sr, semitones=semitone_shift, stretch_ratio=stretch_ratio, sr=src_sr
        )

        # Fit cleanly to target_samples with subtle reverb decay tail if shorter
        if transformed.shape[1] < target_samples:
            tail_pad = min(0.6, (target_samples - transformed.shape[1]) / float(src_sr))
            if stem_type in ("other", "vocals") and tail_pad > 0.05:
                transformed = apply_stereo_hall_reverb_tail(
                    transformed, src_sr, decay_sec=0.6, wet_db=-16.0, tail_pad_sec=tail_pad
                )
            if transformed.shape[1] < target_samples:
                transformed = np.pad(transformed, ((0, 0), (0, target_samples - transformed.shape[1])))
        transformed = np.ascontiguousarray(transformed[:, :target_samples], dtype=np.float32)

        # Level-match & apply vocal-pocket ducking when target vocals are active
        rms = float(np.sqrt(np.mean(transformed * transformed) + 1e-12))
        if rms > 1e-6:
            target_rms = 10.0 ** (-17.5 / 20.0)
            gain = min(target_rms / rms, 0.85 / max(float(np.max(np.abs(transformed))), 1e-6))
            transformed *= gain

        if stem_type in ("other", "vocals"):
            transformed = apply_peaking_eq(
                transformed, src_sr, freq_hz=1850.0, gain_db=-3.0, q=1.1
            ) * (1.0 - tgt_analysis.gap_mask)[None, :] + transformed * tgt_analysis.gap_mask[None, :]
            env_db = -2.5 + 4.0 * tgt_analysis.gap_mask
            transformed *= (10.0 ** (env_db / 20.0))[None, :]

        # Smooth 80ms fade-in and 120ms fade-out
        fade_in = min(int(round(0.080 * src_sr)), target_samples // 4)
        fade_out = min(int(round(0.120 * src_sr)), target_samples // 4)
        if fade_in > 1:
            transformed[:, :fade_in] *= (0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_in, dtype=np.float32))))[None, :]
        if fade_out > 1:
            transformed[:, -fade_out:] *= (0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_out, dtype=np.float32))))[None, :]

        if np.isnan(transformed).any() or np.isinf(transformed).any():
            raise RuntimeError("Extracted stem contains NaN or Inf samples")

        stem_rms_db = round(20.0 * math.log10(float(np.sqrt(np.mean(transformed * transformed) + 1e-12))), 2)

        carved_song = apply_peaking_eq(song_region, src_sr, freq_hz=1450.0, gain_db=-2.0, q=0.85)
        mixed_raw = carved_song + transformed
        mixed, true_peak_db = lookahead_true_peak_limit(mixed_raw, src_sr, ceiling_dbtp=-1.0)

        stem_path = output_dir / "overdub_stem.wav"
        preview_path = output_dir / "preview_mixed.wav"
        sf.write(str(stem_path), transformed.T, src_sr, subtype="PCM_24")
        sf.write(str(preview_path), mixed.T, src_sr, subtype="PCM_24")

        elapsed_sec = round(time.perf_counter() - t0, 2)
        peak_vram_mb = get_cuda_peak_vram_mb(device)
        emit("progress", stage="complete", pct=100, vram_mb=get_cuda_vram_mb(device), peak_vram_mb=peak_vram_mb)

        return {
            "mode": "extract_stem",
            "stem_type": stem_type,
            "detected_key": target_key,
            "donor_key": donor_key,
            "semitone_shift": semitone_shift,
            "detected_bpm": target_bpm,
            "donor_bpm": donor_bpm,
            "stretch_ratio": round(stretch_ratio, 5),
            "vram_mode_used": mode_used,
            "peak_vram_mb": peak_vram_mb,
            "generation_time_sec": elapsed_sec,
            "stem_rms_db": stem_rms_db,
            "preview_true_peak_db": true_peak_db,
            "sample_rate": src_sr,
            "channels": int(transformed.shape[0]),
            "duration_sec": round(duration_sec, 3),
            "overdub_stem_path": str(stem_path),
            "preview_mixed_path": str(preview_path),
        }


def _normalize_anchor_deck(raw: str) -> str:
    """Normalize deck identifiers ('A', 'deck_a', 'DeckA', etc.) to 'DeckA'..'DeckD'."""
    token = str(raw or "").strip().lower().replace("_", "").replace("-", "")
    mapping = {
        "a": "DeckA",
        "decka": "DeckA",
        "b": "DeckB",
        "deckb": "DeckB",
        "c": "DeckC",
        "deckc": "DeckC",
        "d": "DeckD",
        "deckd": "DeckD",
    }
    if token not in mapping:
        raise ValueError(f"Invalid --anchor-deck {raw!r}; expected A..D or DeckA..DeckD")
    return mapping[token]


def run_plan_transition(args: argparse.Namespace) -> int:
    """Run E3 -> E2 -> E7 -> E6 end-to-end transition planning for Electron/MCP."""
    if args.track_a is None or args.track_b is None:
        sys.stdout.write(json.dumps({"ok": False, "error": "--track-a and --track-b are required for --mode plan_transition"}) + "\n")
        sys.stdout.flush()
        return 2

    worker_dir = str(Path(__file__).resolve().parent)
    if worker_dir not in sys.path:
        sys.path.insert(0, worker_dir)

    import bad_mix_detector as bmd
    import collision_matrix as cm
    import stem_restoration as sr_mod
    import transition_planner as tp

    info_a = sf.info(str(args.track_a))
    info_b = sf.info(str(args.track_b))
    dur_a = info_a.frames / float(info_a.samplerate)
    dur_b = info_b.frames / float(info_b.samplerate)

    win_dur = 16.0
    a_start = float(args.track_a_start_sec) if args.track_a_start_sec is not None else max(0.0, dur_a - 20.0)
    a_end = min(dur_a, a_start + win_dur)
    if a_end <= a_start:
        a_start, a_end = 0.0, min(dur_a, win_dur)

    b_start = float(args.track_b_start_sec) if args.track_b_start_sec is not None else 0.0
    b_end = min(dur_b, b_start + win_dur)
    if b_end <= b_start:
        b_start, b_end = 0.0, min(dur_b, win_dur)

    slice_a, sr_a, _, _ = read_audio_slice(args.track_a, a_start, a_end, lead_in_sec=0.0)
    slice_b, sr_b, _, _ = read_audio_slice(args.track_b, b_start, b_end, lead_in_sec=0.0)
    if sr_b != sr_a:
        g = math.gcd(sr_a, sr_b)
        slice_b = signal.resample_poly(slice_b.astype(np.float64), sr_a // g, sr_b // g, axis=1).astype(np.float32)

    sr = sr_a
    # E3 Separate-Less & Gate R4
    separation_policy = sr_mod.decide_separation_policy(slice_b, sr, intent="motif_overlay")

    # E2 Collision Matrix (R1-R4)
    cm_res = cm.compute_collision_matrix(
        slice_a.mean(axis=0), sr,
        slice_b.mean(axis=0), sr,
        overlap_bars=4,
        beats_per_bar=int(args.beats_per_bar),
        role="a_lead_b_bed",
        intent="motif_overlay",
    )

    def _pc_from_label(label: str) -> int:
        parts = label.strip().split()
        if parts and parts[0] in PITCH_CLASSES:
            return PITCH_CLASSES.index(parts[0])
        return 0

    out_pc = _pc_from_label(estimate_key_and_scale(slice_a.mean(axis=0), sr))
    dest_pc = _pc_from_label(estimate_key_and_scale(slice_b.mean(axis=0), sr))
    key_delta_st = float(((dest_pc - out_pc + 6) % 12) - 6)

    anchor_deck = _normalize_anchor_deck(args.anchor_deck)
    plan_id = args.plan_id or f"plan-{anchor_deck.lower()}-bar{int(args.anchor_bar)}"
    masker_dir = args.masker_dir.resolve() if args.masker_dir is not None else None
    transition_plan = tp.plan_transition(
        key_delta_st=key_delta_st,
        tempo_a_bpm=float(cm_res["metrics"]["tempo_a_bpm"]),
        tempo_b_bpm=float(cm_res["metrics"]["tempo_b_bpm"]),
        r4_exposed_solo=bool(separation_policy.get("r4_exposed_solo")) or (not bool(cm_res["r4_exposed_solo_gate"])),
        swing_delta=float(cm_res["metrics"]["swing_ratio_delta"]),
        collision_count=int(cm_res["metrics"]["collision_count"]),
        plan_id=plan_id,
        anchor_deck=anchor_deck,
        anchor_bar=int(args.anchor_bar),
        beats_per_bar=int(args.beats_per_bar),
        outgoing_root_pc=out_pc,
        dest_root_pc=dest_pc,
        masker_dir=masker_dir,
    )

    # E6 BadMixDetector preview handoff check (LUFS-matched, -1.0 dBTP limited)
    seg_n = min(int(6.0 * sr), slice_a.shape[1], slice_b.shape[1])
    if seg_n >= 2048:
        seg_a = slice_a[:, -seg_n:].copy()
        seg_b = slice_b[:, :seg_n].copy()
        rms_a = float(np.sqrt(np.mean(seg_a * seg_a) + 1e-12))
        rms_b = float(np.sqrt(np.mean(seg_b * seg_b) + 1e-12))
        target_rms = 0.22
        seg_a *= target_rms / rms_a
        seg_b *= target_rms / rms_b
        xf = min(int(round(0.35 * sr)), seg_n // 3)
        w = np.linspace(0.0, 1.0, xf, dtype=np.float32)[None, :]
        preview_mix = np.concatenate(
            [seg_a[:, :-xf], seg_a[:, -xf:] * (1.0 - w) + seg_b[:, :xf] * w, seg_b[:, xf:]],
            axis=1,
        )
        preview_mix, _ = lookahead_true_peak_limit(preview_mix, sr, ceiling_dbtp=-1.0)
        ref_a = np.concatenate([seg_a, np.zeros_like(seg_b[:, xf:])], axis=1)
        ref_b = np.concatenate([np.zeros_like(seg_a[:, :-xf]), seg_b], axis=1)
        sequential_handoff = transition_plan["technique"] in ("riser_freeze_colddrop", "drum_reset_bar")
        bad_mix_report = bmd.BadMixDetector().evaluate(
            preview_mix,
            ref_a,
            ref_b,
            sr,
            raw_donor_ref=seg_b,
            sequential_handoff=sequential_handoff,
        )
    else:
        bad_mix_report = {"passed": True, "penalty": 0.0, "hard_trips": [], "metrics": {}}

    transition_plan["bad_mix_report"] = bad_mix_report
    payload = {
        "ok": True,
        "separation_policy": separation_policy,
        "collision_matrix": cm_res,
        "transition_plan": transition_plan,
        "bad_mix_report": bad_mix_report,
    }
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0


def run_daemon(engine: OverdubEngine) -> int:
    device, default_mode = resolve_execution_mode("auto")
    total_mb = (
        round(torch.cuda.get_device_properties(device).total_memory / 1048576.0, 1)
        if device.type == "cuda"
        else 0.0
    )
    emit("ready", device=str(device), default_vram_mode=default_mode, vram_total_mb=total_mb)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id: Any = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            cmd = req.get("cmd")
            if cmd == "ping":
                emit("pong", id=req_id, device=str(device), default_vram_mode=default_mode, vram_total_mb=total_mb)
            elif cmd == "shutdown":
                emit("shutdown_ack", id=req_id)
                return 0
            elif cmd == "extract_stem" or (cmd == "generate" and req.get("mode") == "extract_stem"):
                result = engine.extract_stem(
                    input_path=Path(req["input"]),
                    start_sec=float(req["start_sec"]),
                    end_sec=float(req["end_sec"]),
                    source_audio=Path(req["source_audio"]),
                    source_start_sec=float(req["source_start_sec"]),
                    source_end_sec=float(req["source_end_sec"]),
                    output_dir=Path(req["output_dir"]),
                    stem_type=str(req.get("stem_type", "other")),
                    auto_match_key=bool(req.get("auto_match_key", True)),
                    auto_match_bpm=bool(req.get("auto_match_bpm", True)),
                    semitone_override=float(req["semitone_override"]) if req.get("semitone_override") is not None else None,
                    donor_instrumental=req.get("donor_instrumental"),
                    lead_in_sec=float(req.get("lead_in_sec", 2.0)),
                    vram_mode=str(req.get("vram_mode", "auto")),
                )
                emit("result", id=req_id, **result)
            elif cmd == "generate":
                result = engine.generate(
                    input_path=Path(req["input"]),
                    start_sec=float(req["start_sec"]),
                    end_sec=float(req["end_sec"]),
                    instrument=str(req["instrument"]),
                    output_dir=Path(req["output_dir"]),
                    vram_mode=str(req.get("vram_mode", "auto")),
                    style_prompt=req.get("style_prompt"),
                    bpm_override=float(req["bpm"]) if req.get("bpm") is not None else None,
                    lead_in_sec=float(req.get("lead_in_sec", 2.0)),
                    seed=int(req.get("seed", 42)),
                    guidance_scale=float(req.get("guidance_scale", 3.0)),
                )
                emit("result", id=req_id, **result)
            else:
                emit("error", id=req_id, message=f"Unknown command: {cmd!r}")
        except Exception as exc:
            emit("error", id=req_id, message=str(exc), error_type=type(exc).__name__)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CueDeck Neural Overdub GPU Worker")
    parser.add_argument("--status-json", action="store_true", help="Print environment status JSON and exit")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Model cache directory (overrides platform default)")
    parser.add_argument("--daemon", action="store_true", help="Run in stdin/stdout JSON-RPC daemon mode")
    parser.add_argument("--mode", choices=VALID_MODES, default="generate", help="Worker mode: generate or extract_stem")
    parser.add_argument("--input", "--input-audio", dest="input", type=Path, help="Target input audio WAV/FLAC path")
    parser.add_argument("--start-sec", type=float, help="Target selection start in seconds")
    parser.add_argument("--end-sec", type=float, help="Target selection end in seconds")
    parser.add_argument("--instrument", choices=VALID_INSTRUMENTS, default="electric_guitar")
    parser.add_argument("--output-dir", type=Path, help="Directory for overdub_stem.wav and preview_mixed.wav")
    parser.add_argument("--vram-mode", choices=VALID_VRAM_MODES, default="auto")
    parser.add_argument("--style-prompt", type=str, default=None)
    parser.add_argument("--bpm", type=float, default=None)
    parser.add_argument("--lead-in-sec", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--guidance-scale", type=float, default=3.0)
    # extract_stem flags
    parser.add_argument("--source-audio", type=Path, default=None, help="Donor audio WAV/FLAC path for extract_stem")
    parser.add_argument("--source-start-sec", type=float, default=None, help="Donor slice start in seconds")
    parser.add_argument("--source-end-sec", type=float, default=None, help="Donor slice end in seconds")
    parser.add_argument("--stem-type", choices=VALID_STEM_TYPES, default="other")
    parser.add_argument("--auto-match-key", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--auto-match-bpm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--semitone-override", type=float, default=None)
    parser.add_argument("--donor-instrumental", action=argparse.BooleanOptionalAction, default=None)
    # plan_transition flags
    parser.add_argument("--track-a", type=Path, default=None, help="Outgoing Track A path for --mode plan_transition")
    parser.add_argument("--track-b", type=Path, default=None, help="Incoming Track B path for --mode plan_transition")
    parser.add_argument("--track-a-start-sec", type=float, default=None)
    parser.add_argument("--track-b-start-sec", type=float, default=None)
    parser.add_argument("--anchor-bar", type=int, default=16)
    parser.add_argument("--anchor-deck", type=str, default="DeckA")
    parser.add_argument("--masker-dir", type=Path, default=None)
    parser.add_argument("--beats-per-bar", type=int, default=4)
    parser.add_argument("--plan-id", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.status_json:
        return run_status_json(args.cache_dir.resolve() if args.cache_dir else MODELS_DIR)

    if args.mode == "plan_transition":
        try:
            return run_plan_transition(args)
        except Exception as exc:
            sys.stdout.write(json.dumps({"ok": False, "error": str(exc), "error_type": type(exc).__name__}) + "\n")
            sys.stdout.flush()
            return 1

    engine = OverdubEngine()

    if args.daemon:
        return run_daemon(engine)

    if args.input is None or args.start_sec is None or args.end_sec is None or args.output_dir is None:
        emit("error", message="--input, --start-sec, --end-sec, and --output-dir are required in CLI mode")
        return 2

    try:
        if args.mode == "extract_stem":
            if args.source_audio is None or args.source_start_sec is None or args.source_end_sec is None:
                emit(
                    "error",
                    message="--source-audio, --source-start-sec, and --source-end-sec are required for --mode extract_stem",
                )
                return 2
            result = engine.extract_stem(
                input_path=args.input,
                start_sec=args.start_sec,
                end_sec=args.end_sec,
                source_audio=args.source_audio,
                source_start_sec=args.source_start_sec,
                source_end_sec=args.source_end_sec,
                output_dir=args.output_dir,
                stem_type=args.stem_type,
                auto_match_key=args.auto_match_key,
                auto_match_bpm=args.auto_match_bpm,
                semitone_override=args.semitone_override,
                donor_instrumental=args.donor_instrumental,
                lead_in_sec=args.lead_in_sec,
                vram_mode=args.vram_mode,
            )
        else:
            result = engine.generate(
                input_path=args.input,
                start_sec=args.start_sec,
                end_sec=args.end_sec,
                instrument=args.instrument,
                output_dir=args.output_dir,
                vram_mode=args.vram_mode,
                style_prompt=args.style_prompt,
                bpm_override=args.bpm,
                lead_in_sec=args.lead_in_sec,
                seed=args.seed,
                guidance_scale=args.guidance_scale,
            )
        emit("result", **result)
        return 0
    except Exception as exc:
        emit("error", message=str(exc), error_type=type(exc).__name__)
        return 1


if __name__ == "__main__":
    sys.exit(main())
