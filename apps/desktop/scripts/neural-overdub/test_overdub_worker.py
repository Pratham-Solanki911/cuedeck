#!/usr/bin/env python3
"""Focused verification checks for CueDeck neural-overdub worker."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

WORKER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKER_DIR))

import overdub_worker as ow  # noqa: E402


def test_status_json_fast_probe() -> None:
    proc = subprocess.run(
        [sys.executable, str(WORKER_DIR / "overdub_worker.py"), "--status-json"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"--status-json failed: {proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["type"] == "status"
    assert payload["ready"] is True
    assert payload["recommended_vram_mode"] in ("fast_6gb", "stream_4gb", "mps_fp16", "cpu_fp32")
    assert isinstance(payload["models_cached"], bool)


def test_acoustic_analysis_and_vocal_pocket_ducking() -> None:
    sr = 48000
    dur_sec = 4.0
    n = int(sr * dur_sec)
    t = np.arange(n, dtype=np.float32) / sr

    a_minor_chord = (
        0.35 * np.sin(2 * np.pi * 220.0 * t)
        + 0.25 * np.sin(2 * np.pi * 261.63 * t)
        + 0.20 * np.sin(2 * np.pi * 329.63 * t)
        + 0.15 * np.sin(2 * np.pi * 440.0 * t)
    ).astype(np.float32)
    env = np.where((t >= 0.5) & (t <= 2.0), 1.0, 0.0).astype(np.float32)
    vocals = np.stack([a_minor_chord * env, a_minor_chord * env], axis=0)
    other = np.zeros_like(vocals)
    mix = vocals.copy()

    analysis = ow.analyze_vocals_and_gaps(
        vocals_region=vocals,
        other_region=other,
        mix_region=mix,
        sr=sr,
        target_samples=n,
        bpm_override=120.0,
    )
    assert analysis.detected_key == "A minor", f"Expected A minor, got {analysis.detected_key}"
    assert analysis.singer_tone_class == "soft_intimate", f"Expected soft_intimate, got {analysis.singer_tone_class}"
    singing_mask = float(np.mean(analysis.gap_mask[int(0.7 * sr) : int(1.8 * sr)]))
    gap_mask_val = float(np.mean(analysis.gap_mask[int(2.3 * sr) : int(3.8 * sr)]))
    assert singing_mask < 0.15, f"Singing gap_mask too high: {singing_mask}"
    assert gap_mask_val > 0.90, f"Breathing gap_mask too low: {gap_mask_val}"

    raw_guitar = np.stack([0.2 * np.sin(2 * np.pi * 440.0 * t)] * 2, axis=0).astype(np.float32)
    shaped = ow.apply_vocal_pocket_and_edges(raw_guitar, sr, "electric_guitar", analysis.gap_mask)
    assert shaped.shape == (2, n)
    assert not np.isnan(shaped).any()
    rms_sing = float(np.sqrt(np.mean(shaped[:, int(0.7 * sr) : int(1.8 * sr)] ** 2)))
    rms_gap = float(np.sqrt(np.mean(shaped[:, int(2.3 * sr) : int(3.8 * sr)] ** 2)))
    assert rms_gap > rms_sing * 1.4, f"Expected gap swell over singing ducking: gap={rms_gap}, sing={rms_sing}"
    assert float(np.max(np.abs(shaped[:, :10]))) < 1e-3


def test_error_boundaries_and_daemon_protocol() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "short.wav"
        sf.write(str(wav_path), np.zeros((48000, 2), dtype=np.float32), 48000)

        try:
            ow.read_audio_slice(wav_path, start_sec=5.0, end_sec=8.0, lead_in_sec=1.0)
            raise AssertionError("Expected ValueError for out-of-bounds window")
        except ValueError:
            pass

    proc = subprocess.Popen(
        [sys.executable, str(WORKER_DIR / "overdub_worker.py"), "--daemon"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin and proc.stdout
    ready = json.loads(proc.stdout.readline())
    assert ready["event"] == "ready"
    assert ready["device"].startswith(("cuda", "mps", "cpu"))

    proc.stdin.write(json.dumps({"id": "1", "cmd": "ping"}) + "\n")
    proc.stdin.write(json.dumps({"id": "2", "cmd": "bogus_cmd"}) + "\n")
    proc.stdin.write(json.dumps({"id": "3", "cmd": "shutdown"}) + "\n")
    proc.stdin.flush()

    pong = json.loads(proc.stdout.readline())
    err = json.loads(proc.stdout.readline())
    ack = json.loads(proc.stdout.readline())
    rc = proc.wait(timeout=15)

    assert rc == 0
    assert pong["event"] == "pong" and pong["id"] == "1"
    assert err["event"] == "error" and err["id"] == "2"
    assert ack["event"] == "shutdown_ack" and ack["id"] == "3"


def test_extract_stem_pitch_bpm_and_vocoder() -> None:
    assert ow.compute_musical_semitone_shift("C minor", "C# minor") == 1.0
    assert ow.compute_musical_semitone_shift("C minor", "C# major") == 1.0
    assert ow.compute_musical_semitone_shift("B minor", "C minor") == 1.0

    folded = ow.compute_folded_bpm_ratio(175.18, 87.59)
    assert abs(folded - 1.0) < 1e-3, f"Expected ~1.0x folded ratio, got {folded}"
    lok_ratio = ow.compute_folded_bpm_ratio(97.51, 87.59)
    assert abs(lok_ratio - (97.51 / 87.59)) < 1e-4

    sr = 48000
    dur = 1.5
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / sr
    # C4 (261.63 Hz) stereo tone -> +1 st should land at C#4 (277.18 Hz)
    c4 = (0.4 * np.sin(2 * np.pi * 261.6256 * t)).astype(np.float32)
    stereo = np.stack([c4, 0.8 * c4], axis=0)
    shifted = ow.pitch_shift_and_time_stretch(stereo, semitones=1.0, stretch_ratio=lok_ratio)
    expected_n = int(round(n * lok_ratio))
    assert shifted.shape == (2, expected_n), f"Unexpected shape {shifted.shape} vs {(2, expected_n)}"
    assert not np.isnan(shifted).any()

    # Check FFT peak shifted to ~277.18 Hz (+/- 2 Hz)
    mid = shifted[0, int(0.2 * sr) : int(1.2 * sr)]
    spec = np.abs(np.fft.rfft(mid * np.hanning(mid.size)))
    freqs = np.fft.rfftfreq(mid.size, d=1.0 / sr)
    peak_hz = float(freqs[int(np.argmax(spec))])
    assert abs(peak_hz - 277.18) < 2.5, f"Expected ~277.18 Hz after +1 st shift, got {peak_hz}"

    # True-peak ceiling check on hot +3 dBFS signal
    hot = np.stack([1.4 * np.sin(2 * np.pi * 440.0 * t)] * 2, axis=0).astype(np.float32)
    limited, tp_db = ow.lookahead_true_peak_limit(hot, sr, ceiling_dbtp=-1.0)
    assert tp_db <= -1.0, f"Expected <= -1.0 dBTP, got {tp_db}"
    assert not np.isnan(limited).any()


if __name__ == "__main__":
    test_status_json_fast_probe()
    test_acoustic_analysis_and_vocal_pocket_ducking()
    test_extract_stem_pitch_bpm_and_vocoder()
    test_error_boundaries_and_daemon_protocol()
    print("ALL OVERDUB WORKER CHECKS PASSED")
