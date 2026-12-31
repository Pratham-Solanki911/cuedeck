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
    parser.add_argument("--input", type=Path, help="Input audio WAV/FLAC path")
    parser.add_argument("--start-sec", type=float, help="Selection start in seconds")
    parser.add_argument("--end-sec", type=float, help="Selection end in seconds")
    parser.add_argument("--instrument", choices=VALID_INSTRUMENTS, default="electric_guitar")
    parser.add_argument("--output-dir", type=Path, help="Directory for overdub_stem.wav and preview_mixed.wav")
    parser.add_argument("--vram-mode", choices=VALID_VRAM_MODES, default="auto")
    parser.add_argument("--style-prompt", type=str, default=None)
    parser.add_argument("--bpm", type=float, default=None)
    parser.add_argument("--lead-in-sec", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--guidance-scale", type=float, default=3.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.status_json:
        return run_status_json(args.cache_dir.resolve() if args.cache_dir else MODELS_DIR)

    engine = OverdubEngine()

    if args.daemon:
        return run_daemon(engine)

    if args.input is None or args.start_sec is None or args.end_sec is None or args.output_dir is None:
        emit("error", message="--input, --start-sec, --end-sec, and --output-dir are required in CLI mode")
        return 2

    try:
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
