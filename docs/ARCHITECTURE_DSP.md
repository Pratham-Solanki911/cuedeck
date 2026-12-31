# CueDeck Systems and DSP Architecture

This document details the four-thread real-time architecture, lock-free telemetry layout, WebGPU waveform pipeline, bar-by-bar Acoustic DNA extraction, Cross-Deck Auto-Carve DSP, 10-lane piecewise choreography, AI Bandmate 4 GB / 6 GB GPU layer-streaming engine, `From Another Song` phase-locked cross-song stem extraction, and exact signal-processing equations implemented in CueDeck `v0.4.1` across `crates/opendj-dsp`, `crates/opendj-waveform`, `crates/opendj-engine`, `crates/opendj-napi`, and `apps/desktop`.

---

## 1. Four-Thread Real-Time Architecture

CueDeck isolates hard real-time audio synthesis from disk decoding, network I/O, and GPU rendering:

```text
+-------------------------------------------------------------------+
| Thread 4: Electron UI + Dawn WebGPU Renderer (120 FPS)            |
|  - WGSL_WAVEFORM_SHADER (4-level mipmap storage buffer)           |
|  - Reads 64-slot Float64Array telemetry + 64-band FFT + vectorscope|
+-------------------------------------------------------------------+
          ^                                     |
          | IPC telemetry + ArrayBuffer         | Commands / Staging
          v                                     v
+-------------------------------------------------------------------+
| Thread 3: Electron Main / N-API Control + TransactionManager      |
|  - Compiles ScheduledTransaction into Copy AutomationBlock        |
|  - Runs McpJsonRpcRouter (127.0.0.1:49200/mcp)                    |
|  - Computes MasterVisualAnalyzer (2048-point FFT + Pearson r)     |
+-------------------------------------------------------------------+
     | rtrb::Producer<RtCommand>        ^ rtrb::Consumer<TelemetryFrame>
     | rtrb::Producer<AutomationBlock>  | rtrb::Consumer<[f32; 2]> (visual)
     v                                  |
+-------------------------------------------------------------------+
| Thread 1: Hard-RT Audio Callback (RtEngineCore)                   |
|  - cpal / WASAPI Shared & Exclusive / CoreAudio / PipeWire / Null |
|  - Windows MMCSS "Pro Audio" priority (AVRT_PRIORITY_CRITICAL)    |
|  - 0 heap allocs, 0 deallocs, 0 mutexes, 0 syscalls               |
|  - 2.67 ms nominal budget (128 frames @ 48 kHz)                   |
+-------------------------------------------------------------------+
     ^ rtrb::Consumer<LoadedDeckAsset>  | rtrb::Producer<RetiredAsset>
     |                                  v rtrb::Producer<[f32; 2]> (rec)
+-------------------------------------------------------------------+
| Thread 2: DiskWorkerHandle + RecorderHandle                       |
|  - symphonia decode + rubato FFT resample to Arc<DecodedTrack>    |
|  - Generates 4-level WaveformPyramid, BPM, phrases, BS.1770-4 LUFS|
|  - Wait-free drop() of RetiredAsset off Thread 1                  |
|  - RecorderHandle streams 131,072-frame ring to 16-bit PCM WAV    |
+-------------------------------------------------------------------+
```

### Wait-Free Ring Allocation Policy

- `RtCommand` (`4096` slots), `AutomationBlock` (`64` slots), `LoadedDeckAsset` (`32` slots), `RetiredAsset` (`128` slots), `TelemetryFrame` (`256` slots), `RtEvent` (`512` slots), `visual_tap` (`65,536` frames), and `RecorderHandle` (`131,072` frames) all run over `rtrb` wait-free single-producer/single-consumer ring buffers.
- When `try_load_track` or `clone_instant_double_from` replaces a deck's `Arc<DecodedTrack>`, Thread 1 pushes the old `Arc` into `retire_tx` so Thread 2 executes `drop()` off the audio thread.
- `cargo test --package opendj-engine --test rt_zero_alloc` enforces `0` allocations and `0` deallocations across `100,000` consecutive 128-frame callbacks using a custom `#[global_allocator]`.

---

## 2. Telemetry Layouts (`opendj-napi` and `SharedTelemetryView`)

- **Native N-API Packed Buffer (`crates/opendj-napi/src/lib.rs`):** `pollTelemetryBuffer()` returns a flat `96`-element `Float64Array` (`16` global header slots `0..15` followed by `4` decks x `20` slots `16..95`) for zero-GC polling.
- **Renderer Shared Telemetry (`apps/desktop/src/bridge/sharedMemory.ts`):** `SharedTelemetryView` allocates `64` `Float64` slots (`512 bytes`, indices `0..39` for 4 decks x 10 fields and `40..59` for global sample clock, rate, buffer frames, `p50`/`p99`/`max` callback microseconds, LUFS Integrated/Momentary/Short-Term, `dBTP`, phase correlation, XRUNs, `HumanOverrideBitmask`, `OnAirLockMask`, and `GhostStatusCode`). Note that `preload.ts` copies snapshots into a standard `ArrayBuffer` across Electron's `contextBridge` so `SharedArrayBuffer` is never exposed directly across the bridge boundary.

---

## 3. WebGPU 4-Level Mipmap Pyramid (`opendj-waveform` + WGSL)

`crates/opendj-waveform/src/lib.rs` builds a 4-level mipmap pyramid during track decode at fixed block resolutions:

`MIPMAP_SAMPLES_PER_TEXEL = [128, 512, 4096, 32768]`

Each texel packs `6` `f32` scalars (`[min_amp, max_amp, low_rms, mid_rms, high_rms, peak_env]`) into `packed_f32` for the WGSL storage buffer `mipmapData`, plus a parallel `RGBA16F` half-float texture buffer (`rgba16f_spectral`) storing `[low_rms, mid_rms, high_rms, peak_env]`.

In `apps/desktop/src/gpu/WaveformWebGpuRenderer.ts`, `WGSL_WAVEFORM_SHADER`:
1. Selects the optimal mipmap level for the current horizontal zoom (`samplesPerPixel`).
2. Draws 16-bar, 4-bar, and 1-bar beatgrid lines aligned to `first_beat_sample`.
3. Renders tri-band spectral peaks (`lowCol`, `midCol`, `highCol`) modulated by dashed stem-mute masks when Drums, Bass, Vocals, or Other are muted.
4. Overlays active loop brackets, Ghost-Fader Bezier envelopes (dashed when `STAGED`, solid when `ARMED`), the Signal Vermilion Slip playhead, and the locked Tungsten Amber playhead needle.

---

## 4. Exact DSP Algorithms and Equations

### 4.1 Real-Time 4-Stem Isolator (`RtStemIsolator`)

Implemented in `crates/opendj-dsp/src/stems_rt.rs` using double-precision `BiquadStereoF64` filters:

1. **Phase-Aligned `200 Hz` LR4 Split:** Splits input `x = [L, R]` into `low` (`< 200 Hz`, cascaded 2nd-order Butterworth LP) and `high` (`> 200 Hz`, cascaded 2nd-order Butterworth HP), satisfying `low + high == AP2(200 Hz, x)`.
2. **Envelope-Ratio Transient Masks:** Tracks fast (`tau_fast = 1.5 ms`) and slow (`tau_slow = 35 ms`) rectified envelopes with `12 ms` mask release (`alpha_mask_rel`) on both bands:
   - `m_trans = clamp((fast_high / (slow_high + 1e-6) - 1.25) / 1.35, 0, 1)`
   - `m_kick = clamp((fast_low / (slow_low + 1e-6) - 1.35) / 1.35, 0, 0.85)`
3. **Complementary Stem Decomposition:**
   - `S_drums = m_kick * low + m_trans * high`
   - `S_bass = (1 - m_kick) * low`
   - `H_sust = (1 - m_trans) * high`
   - `S_vocals = BPF(250 Hz..4500 Hz, 0.5 * (H_sust_L + H_sust_R))` (applied identically to L and R)
   - `S_other = H_sust - S_vocals`
4. **Algebraic Identity & Unity Bypass:** By construction, `S_drums + S_bass + S_vocals + S_other == AP2(200 Hz, x)` to `< 1e-5`. When all four stem gains equal `1.0 +- 1e-4`, `process_frame` returns the untouched input `[L, R]` (`0.0 dB` null).

### 4.2 LR4 `24 dB/octave` Isolator EQ (`Lr4IsolatorEq`)

Implemented in `crates/opendj-dsp/src/eq_lr4.rs`:

- **Split 1 (`low_mid_hz`, default `250 Hz`):** Cascaded 2nd-order Butterworth LP (`Q = 1/sqrt(2)`) and HP produce `low_raw` and `upper_raw`.
- **Phase Alignment:** `low_raw` passes through a 2nd-order Butterworth All-Pass filter (`ap_low_high`) tuned to `mid_high_hz` (`2500 Hz` default), matching the exact phase shift of the second crossover so `low + mid + high` reconstructs with `<= +-0.005 dB` error across `0 Hz` to Nyquist.
- **Full-Kill Taper:** Gains above `-60 dB` use `10^(db / 20)`. Between `-60 dB` and `-90 dB`, `isolator_db_to_linear` tapers linearly to `0.0`, reaching absolute silence (`0.0`) at `<= -90 dB` or when `kill` is active, smoothed over `3.0 ms` (`LinearRamp`).

### 4.3 Time-Stretch and Cubic Hermite Scrub (`DeckTimePitchProcessor`)

- **Keylock / Pitch Shift:** Wraps MIT-licensed `SignalsmithStretch<float>` (`crates/opendj-dsp/cpp/stretch_bridge.cpp`) with pre-allocated STFT/phase-vocoder buffers and `split_computation = true` to spread FFT work smoothly across callbacks.
- **Varispeed / Scratch / Brake:** Outside Keylock, or during `[-8.0x, +8.0x]` scrubbing, `-1.0x` Censor reverse, `450 ms` Vinyl Brake, and `180 ms` Spinup, CueDeck switches to 4-point Catmull-Rom / Cubic Hermite stereo fractional sampling (`sample_cubic_hermite_stereo`).

### 4.4 `3/16` Dotted Dub Echo (`DubEchoDelay`)

Implemented in `crates/opendj-dsp/src/dub_echo.rs`:

- Pre-allocates `MAX_DUB_DELAY_FRAMES = 192,000` samples (`2.0 s` at `96 kHz`) per deck at startup.
- Computes dotted-eighth delay time `d_samples = 0.75 * (60 / BPM) * sample_rate`, smoothed with a `25 ms` 1-pole filter (`delay_smooth_alpha`).
- Mono send feeds Left, then ping-pongs Left to Right to Left through a `260 Hz` Butterworth HPF, a `4.2 kHz` Butterworth LPF, and `tanh(x) * 0.58` feedback limiting.

### 4.5 Sub-Harmonic-Immune 4/4 Comb BPM Detector and Phrase Analyzer

Implemented in `crates/opendj-waveform/src/lib.rs`:

1. Computes half-wave rectified 3-band onset flux (`2.2 * d_low + 1.1 * d_mid + 0.7 * d_high`) from Level-0 (`128` samples/texel, `375 Hz` envelope rate at `48 kHz`).
2. Detrends with a `+-0.35 s` moving average so macro intro/outro volume ramps do not bias autocorrelation toward half-tempo lags.
3. Evaluates lags across `75..=175 BPM` using a 4/4 comb score (`acf[L] + 0.70*acf[2L] + 0.35*acf[4L] + 0.25*acf[L/2]`) weighted by a dance-tempo prior centered at `128 BPM`.
4. **Octave and 3:2 Verification:** If the candidate BPM falls below `108 BPM`, explicitly tests `1.5x` and `2.0x` pulse-alignment energy against the base lag to resolve `85-88 BPM` vs `128-132 BPM` ambiguities, then applies parabolic interpolation around `best_lag` for sub-sample precision.
5. **Phrase Segmentation:** Aggregates `8-bar` (or `4-bar` on shorter tracks) full-band and low-band RMS statistics normalized to the `85th` percentile to label `Intro`, `Build`, `Drop`, `Breakdown`, and `Outro`.

### 4.6 64-Bit Summing, BS.1770-4 Loudness, 4x True-Peak Limiter, and FFT

- **ITU-R BS.1770-4 (`crates/opendj-dsp/src/lufs.rs`):** Two-stage K-weighting (`1681.97 Hz` `+4.0 dB` high shelf followed by `38.14 Hz` RLB high-pass) over `400 ms` gated blocks (`-70 LKFS` absolute gate, `-10 LU` relative gate). Offline auto-gain normalizes to `-14.0 LUFS` with a `+9.0 dB` maximum boost cap.
- **4x True-Peak Limiter (`crates/opendj-dsp/src/limiter.rs`):** Sums all active decks in `64-bit f64`, measures inter-sample peaks with a 3-phase `0.25 / 0.50 / 0.75` 8-tap Hann-Blackman windowed-sinc FIR interpolator, and applies lookahead gain reduction (`3.0 ms` lookahead, `-1.0 dBTP` default ceiling, `100 ms` exponential release) inside a pre-allocated `512`-frame ring.
- **Master Visual Analyzer (`crates/opendj-engine/src/analyzer.rs`):** Packs `L` into real and `R` into imaginary inputs of a single `2048-point` Hann-windowed radix-2 Cooley-Tukey FFT, separates `X_L` and `X_R` power spectra using conjugate symmetry (`X_L = 0.5*(Z[k] + conj(Z[N-k]))`), maps bins to `64` log-spaced bands (`20 Hz` to `20 kHz`), computes sliding Pearson stereo correlation `[-1.0, +1.0]`, and extracts `128` `[L, R]` pairs for the Lissajous scope.

### 4.7 Bar-by-Bar Acoustic DNA (`BarAcousticPoint`)

Implemented in `analyze_acoustic_bars` inside `crates/opendj-waveform/src/lib.rs`:

1. Segments the stereo buffer along beatgrid bar boundaries (`4 * 60 * sample_rate / BPM` frames per bar after the first downbeat anchor) while keeping biquad filter states warm from sample `0`.
2. Extracts four normalized acoustic features per bar (`BarAcousticPoint`):
   - `rms_db`: Full-band stereo RMS loudness clamped to `[-90.0, 0.0] dB`.
   - `sub_bass_energy`: `< 180 Hz` energy extracted via cascaded 2nd-order Butterworth low-pass filters on the Mid signal (`0.5 * (L + R)`).
   - `vocal_presence`: `280 Hz to 4.2 kHz` Mid-band RMS weighted by center-channel dominance (`mid_rms / (mid_rms + 1.4 * side_rms)`) and sustained-vs-transient envelope ratio (`2.0 ms` vs `45.0 ms` time constants) so sustained center vocals score high while isolated percussive hits score low.
   - `percussive_energy`: Full-band transient onset ratio (`1.5 ms` vs `35.0 ms` envelope followers).
3. Computes `optimal_mix_in_bar` (early groove entry minimizing `vocal_presence` while preserving beat pulse) and `optimal_mix_out_bar` (late phrase anchor where vocals clear or breakdown/outro energy drops).

### 4.8 Cross-Deck Dynamic Auto-Carver (`CrossDeckAutoCarver`)

Implemented in `crates/opendj-dsp/src/clash_carve.rs` for zero-allocation execution inside `RtEngineCore`:

- **Solo Bypass Guarantee:** When disabled or when fewer than `2` decks carry active audio (`> 1e-4`), `CrossDeckAutoCarver::process_block` passes buffers untouched (`0.0 dB` within `1e-4`).
- **Dual-Band Collision Detection:** Tracks per-deck `300 Hz to 3.8 kHz` Mid vocal and `< 150 Hz` sub-bass envelopes (`10 ms` attack, `150 ms` release) and selects the dominant deck per band with `1.08x` hysteresis plus a `1.06x` Master-deck priority bonus.
- **Dynamic Mid & Sub-Bass Carving:** Applies an RBJ peaking pocket at `1850 Hz` (`Q = 0.85`, default `-4.5 dB` max depth, clamped `[-9.0, 0.0] dB`) on the Mid channel (`0.5 * (L + R)`) and a `< 145 Hz` RBJ low-shelf (default `-4.0 dB` max depth, clamped `[-9.0, 0.0] dB`) on competing non-dominant decks, updating biquad coefficients smoothly every `16` frames.

### 4.9 10-Lane Piecewise `AutomationBlock` Choreography

`crates/opendj-dsp/src/automation.rs` (`MAX_COMPILED_SEGMENTS = 64`) compiles multi-lane `ScheduledTransaction` curves into fixed-size `Copy` `AutomationBlock` payloads across `10` per-deck choreography lanes (`fader`, `eq_low_db`, `eq_mid_db`, `eq_high_db`, `filter`, `stem_drums`, `stem_bass`, `stem_vocals`, `stem_other`, `dub_echo_send`) plus `crossfader`, evaluating intra-buffer sample offsets with `0-sample` jitter on Thread 1.

---

## 5. AI Bandmate Overdubs and GPU Layer-Streaming (`overdub_worker.py`)

CueDeck pairs a zero-download `< 300 ms` TypeScript Karplus-Strong tube-amp electric guitar and beat-locked drum synthesizer (`instant_dsp`, `0 MB` extra download, `MIT OR Apache-2.0`) with an optional 4-stage neural pipeline in `overdub_worker.py`:

1. **Stage 1 (`HTDemucs` Singer-Tone & Phrase Gap Extraction):** Isolates the singer's vocal stem, detects musical key and scale (12-bin Krumhansl-Schmuckler chroma), onset-flux BPM, and vocal-band (`80 Hz` to `8000 Hz`) spectral centroid and flatness to classify singer tone (`soft_intimate`, `warm_melodic`, `intense_raspy`), and builds a `50 ms` vocal phrase-gap envelope.
2. **Stage 2 & 3 (`MusicGen-Melody` Harmonic & Rhythmic Conditioning):**
   - **`6GB Fast FP16 Mode` (`fast_6gb`):** Stage-swaps `T5`, `48-layer Decoder`, and `EnCodec` so they never co-reside on GPU. Benchmarked on an `NVIDIA GeForce RTX 3050 6GB Laptop GPU` at `3,044.5 MB` (`3.04 GB`) peak VRAM (`39.2 s` for an `8.0 s` `48 kHz` stereo Electric Guitar stem).
   - **`4GB Double-Buffered Layer-Streaming Mode` (`stream_4gb`):** Pins all `48` decoder blocks in CPU RAM (`FP16`) and streams layers across two GPU staging slots with asynchronous CUDA Stream prefetching during layer `i` compute. Benchmarked on the same `RTX 3050 6GB` at `843.5 MB` (`0.84 GB`) total peak VRAM (`560.2 MB` decoder-loop peak, `109.4 s` for an `8.0 s` `48 kHz` stereo Drum stem), running on 4 GB and 2 GB VRAM budgets, with Apple Silicon `MPS` (`mps_fp16`) and CPU fallbacks.
3. **Stage 4 (Surgical Stem Strip & Vocal-Pocket Ducking):** Re-runs `HTDemucs` on the generated audio (`other` plus `110 Hz` 4th-order Butterworth HPF for Electric Guitar; `drums` for Drum Beat) to strip generative ghost vocals and sub-bass mud, then ducks `-3.0 dB` behind active singing and swells `+2.0 dB` in vocal breathing gaps.

### `From Another Song` Cross-Song Stem Extraction (`overdub_worker.py --mode extract_stem`)

- **Donor Separation & Key/BPM Detection:** Extracts **Melody / Violin / Synth** (`other`), **Vocals**, **Drum Groove**, or **Bassline** from `Ending Climax`, `Mid Hook`, `Intro Hook`, or a custom timestamp window via `HTDemucs` with padded context (`165 Hz` 4th-order zero-phase Butterworth HPF on melodic stems), detects donor and target 12-bin Krumhansl-Schmuckler keys (`+-16 s` context) and folded half/double-time BPMs, and offers a `< 400 ms` zero-download `Instant` Mid/Side fallback.
- **Laroche-Dolson Phase-Locked Vocoder & Limiter:** Transposes tonic pitch (`-5` to `+6` semitones) and time-stretches using a peak phase-locked STFT phase vocoder (`n_fft = 4096`, `hop = 512`) plus Kaiser-sinc resampler, adds a `0.9 s` stereo hall reverb decay tail, and enforces `-1.0 dBTP` via lookahead true-peak limiting. Benchmarked on an `NVIDIA GeForce RTX 3050 6GB Laptop GPU` in `4.33 s` peaking at `550.6 MB` (`0.55 GB`) VRAM (compatible with 2 GB, 4 GB, and 6 GB GPUs, Apple Silicon `MPS`, and CPU).

### Rust Sample-Locked Playback (`crates/opendj-engine`) and Licensing

- Supports up to `4` region overdub slots per deck (`MAX_OVERDUB_SLOTS = 4`), sub-sample 4-point Cubic Hermite interpolation locked to `playhead_sample`, a pre-allocated `-2.8 dB` at `1850 Hz` Mid-channel vocal-pocket biquad cut (`should_carve_overdub_vocal_pocket`) enabled automatically on guitar and melodic (`stem_other`) stems while extracted vocal stems (`stem_vocals`) play un-notched, `0` real-time heap allocations (verified across `100,000` RT callbacks), and full rendering into `.wav` mixdown exports.
- Optional neural weights download on demand into local user app data (`HTDemucs` is `MIT`; `facebook/musicgen-melody` weights are `CC-BY-NC 4.0` non-commercial research weights) and are never bundled inside CueDeck installers.
