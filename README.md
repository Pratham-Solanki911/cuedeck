<div align="center">
  <img src="./docs/assets/cuedeck-banner.svg" alt="CueDeck: Real-Time Rust Audio Engine, 4-Stem Isolation, and Beat-Quantized MCP Studio" width="100%" />
</div>

<p align="center">
  <a href="https://github.com/Pratham-Solanki911/cuedeck/releases/latest"><strong>Download Latest Release</strong></a>
  &nbsp;|&nbsp;
  <a href="https://pratham-solanki911.github.io/cuedeck/"><strong>Documentation Portal</strong></a>
  &nbsp;|&nbsp;
  <a href="./docs/USER_GUIDE.md">User Guide</a>
  &nbsp;|&nbsp;
  <a href="./docs/AI_MCP_REFERENCE.md">AI &amp; MCP Reference</a>
  &nbsp;|&nbsp;
  <a href="./docs/ARCHITECTURE_DSP.md">DSP Architecture</a>
  &nbsp;|&nbsp;
  <a href="./CONTRIBUTING.md">Contributing</a>
</p>

**CueDeck** (`v0.5.0`, licensed under `MIT OR Apache-2.0`) turns any folder of songs into a continuous, beatmatched DJ mix with a **Decision-Gated Musical Transition Planner (`R1` to `R4`)**, **10-Stage Zero-Allocation Same-Room Studio Master Chain**, **15-Metric Psychoacoustic Quality Gate**, **AI Bandmate Vocal-Tone Electric Guitar & Drum Overdubs**, and **`From Another Song` Cross-Song Stem Extraction** powered by a Rust audio engine on Windows, macOS, and Linux. Drop in MP3, WAV, FLAC, OGG, or M4A tracks (or auto-load `~/Music`), click **`Play AutoMix`**, add an **Electric Guitar**, **Drum Beat**, or **`From Another Song`** stem extraction (`+ Add Guitar / Drums`), pick a Vibe (**`Smooth Blend`**, **`Party Drop`**, **`Vocal Mashup`**, or **`Chill Radio`**), or steer with Claude, ChatGPT, Gemini, or local Ollama, and export full mixed `.wav` sets.

When you want direct control over individual transitions or live hardware, **`Library`**, **`Studio`** (multi-track transition timeline), and **`Pro Decks`** (full dual-platter DJ console and broadcast scopes) are one click away in the top rail.

---

## Quick Install (`v0.5.0`)

- **macOS (Apple Silicon and Intel, 1-line terminal install):**

```bash
curl -fsSL https://pratham-solanki911.github.io/cuedeck/install.sh | bash
```

- **Windows:** Download `CueDeck-Setup-0.5.0.exe` (NSIS installer) from [GitHub Releases](https://github.com/Pratham-Solanki911/cuedeck/releases/latest).
- **macOS Disk Image:** `CueDeck-0.5.0-arm64.dmg`. Open-source macOS builds are ad-hoc signed rather than Apple Developer ID notarized, so browser downloads from Brave, Safari, or Chrome carry quarantine metadata and Gatekeeper may report `"CueDeck.app" is damaged and can't be opened`. Use the 1-line terminal installer above, or drag `CueDeck.app` to `/Applications` and run `xattr -cr /Applications/CueDeck.app` once.
- **Linux:** `CueDeck-0.5.0.AppImage` or `cuedeck_0.5.0_amd64.deb`.

---

## Screenshots

### AutoMix Playlist Player (Default Home Screen)

![CueDeck AutoMix home screen showing Now Playing waveform, Up Next card, 4 Mix Vibes, AI prompt bar, and AutoMix Queue](./docs/assets/automix-home.png)

`AutoMix` mode: Drop in any folder or click `Scan ~/Music`, pick a Mix Vibe (`Smooth Blend`, `Party Drop`, `Vocal Mashup`, or `Chill Radio`), reorder harmonically with `Smart Harmonic Order`, trigger `Mix Next Now` on beat, or export an entire blended set to `.wav`.

### Pro Decks Console (2-Deck and 4-Deck Booth)

![CueDeck Pro Decks Console showing dual WebGPU spectral waveforms, jog platters, 4-stem pads, and channel strips](./docs/assets/perform-console.png)

`Pro Decks` mode: Dual 4-level WebGPU spectral waveforms (`128`, `512`, `4096`, and `32768` samples per texel), phrase bands (`INTRO`, `BUILD`, `DROP`, `BREAKDOWN`, `OUTRO`), jog platters with beat-phase arcs, 4-stem mute and solo pads, and channel strips with LR4 isolator EQ.

### Master Metering Drawer

![CueDeck Master and Metering Drawer with BS.1770-4 LUFS, 64-band FFT, Lissajous vectorscope, and LR4 crossover controls](./docs/assets/master-metering.png)

Live `ITU-R BS.1770-4` Integrated, Short-Term (`3.0 s`), and Momentary (`400 ms`) LUFS readouts, `4x` oversampled True-Peak ceiling (`dBTP`), `64-band` log-frequency FFT spectrum (`20 Hz` to `20 kHz`), polar `L/R` and `M/S` Lissajous vectorscope with Pearson phase correlation, and live `LR4 24 dB/octave` crossover tuning (`250 Hz` and `2500 Hz` defaults).

### Studio Transition Timeline

![CueDeck Studio view showing multi-lane transition curves, EQ automation, summed mixdown preview, and WAV export](./docs/assets/arrange-timeline.png)

`Studio` multi-track transition editor (`8`, `16`, or `32` bars overlap) with **`AI Architect Crate Mix`**, preset curves (`Bass Swap`, `Equal Power`, `Dub Wash Out`, `Smooth Blend`), dry-run True-Peak verification, and offline `16-bit PCM` stereo `.wav` and `.cue` tracklist export.

### Embedded MCP Bridge and AI Control

![CueDeck Preferences AI and MCP Bridge tab with 1-click client configs, capability scopes, and live JSON-RPC audit log](./docs/assets/mcp-bridge.png)

Loopback JSON-RPC 2.0 MCP server at `http://127.0.0.1:49200/mcp` and stdio bridge (`apps/desktop/scripts/mcp-bridge.mjs`) with 1-click `.bak`-backed installation for Claude Desktop, Cursor, Claude Code, and Codex CLI, per-scope capability toggles, and a live tool audit log.

---

## Verified Capabilities (`v0.5.0`)

| Subsystem | Implementation in Shipped Codebase | Key Parameters and Bounds |
|---|---|---|
| **Musical Placement & `R1` to `R4` Transition Router** | `collision_matrix.py` (`beat-this`, 12-semitone sweep, `25` to `180 Hz` bass pedal tracker) + `transition_planner.py` 7-technique gap-size router (`Silk Band Swap`, `Tempo Glide`, `Half-Time Pivot`, `Drum Breakdown`, `Harmonic Drone Bridge` on `C1 = 32.70 Hz`, `Riser & Cold Drop`, `Motif Overlay`) | `R1` Swing JND (`\|Delta swing\| <= 0.08`), `R2` Stretch `[0.80, 1.35]`, `R3` Downbeat Pitch-Class Collision (`>= 3` of `4` shared pitch classes), `R4` Exposed Sustained Solo protection (`separate=False`, `0.0 st` `48 kHz` master) |
| **15-Metric Psychoacoustic Quality Gate** | `bad_mix_detector.py`: Vassilakis/Sethares roughness, 36-bin HPCP, 6-D Tonnetz, SuperFlux `5` to `40 ms` flam, 13-dim MFCC Mahalanobis, spectral tilt, LUFS jumps, `4x` true peak, PSR drop, 24-band ERB IACC, mono-sum cancel, groove correlation, swing delta, `harsh_to_warm_db_delta` | Flags clashes before audio execution and surfaces calm `Verified Smooth` transition badges in `AutoMix` |
| **10-Stage Same-Room Studio Master Chain** | `dynamic_unmasker.rs` (32-band Mid-only RBJ peaking `40 Hz` to `16 kHz`, Side untouched), `shared_room_bus.rs` (100% MIT analytic `1.15 s RT60` velvet-noise + `4x4` Hadamard FDN convolution + `1 kHz` tilt & `IACC` matcher), `master_bus.rs` (`2:1` glue comp + BS.1770-4 LUFS/PSR + `< -20 LUFS` `+1.5 dB` at `3 kHz` shelf + `4x` Kaiser `-1.0 dBTP` limiter) | `0` real-time heap allocations, `98 us` median WASAPI callback, 128-bit `[AtomicU64; 2]` override mask, `128` compiled automation segments, `6` deck slots (`0..3` user overdubs, `4..5` `PreRenderedMasker` WAVs) |
| **"Separate Less" & Stem Restoration** | `stem_restoration.py` preserves lossless `48 kHz` masters on `LR24` swaps and `R4` solos, plus `1.5` to `3.8 kHz` de-ringing (`harsh_to_warm_db_delta <= +1.0 dB`) and optional user-local `Apollo` MSR | `Apollo` MSR weights are `CC-BY-SA 4.0` (downloaded on demand by user, never bundled in MIT/Apache installers) |
| **Cross-Song Stem Extraction (`From Another Song`)** | `overdub_worker.py --mode extract_stem` (`HTDemucs` + Laroche-Dolson peak phase-locked STFT phase vocoder `n_fft=4096, hop=512` + Kaiser-sinc resampler) and `< 400 ms` `Instant` Mid/Side fallback | Extracts **Melody / Violin / Synth** (`other`), **Vocals**, **Drum Groove**, or **Bassline** from `Ending Climax`, `Mid Hook`, `Intro Hook`, or custom timestamps; `-5` to `+6` semitone key lock, `0.9 s` reverb tail, `-1.0 dBTP` limiter; `4.33 s` and `550.6 MB` (`0.55 GB`) peak VRAM on RTX 3050 6GB |
| **AI Bandmate Overdubs (`+ Add Guitar / Drums`)** | Zero-download `< 300 ms` `Instant Local Synth` (`instant_dsp`, Karplus-Strong tube-amp guitar & drum synth) plus optional 4-stage neural `overdub_worker.py` (`HTDemucs` + `MusicGen-Melody`) | `6GB Fast FP16` (`3,044.5 MB` peak VRAM, `39.2 s` per `8.0 s` stereo guitar) and `4GB Double-Buffered Layer-Streaming` (`843.5 MB` peak VRAM, `560.2 MB` decoder peak, `109.4 s` per `8.0 s` drum stem on RTX 3050 6GB), Apple Silicon `MPS`, and CPU fallback |
| **Sample-Locked Overdub Engine** | Rust `crates/opendj-engine` region slots (`MAX_OVERDUB_SLOTS = 6` per deck: `0..3` user overdubs, `4..5` engine maskers) with 4-point Cubic Hermite interpolation locked to `playhead_sample` and included in `.wav` mixdowns | `-2.8 dB` at `1850 Hz` Mid-channel vocal-pocket cut on melodic/guitar stems (`should_carve_overdub_vocal_pocket`), un-notched vocal stems (`stem_vocals`), `-3.0 dB` vocal duck / `+2.0 dB` gap swell, `0` RT allocations across `100,000` callbacks |
| **AutoMix Home Player & Vibes** | Default listener-first workflow with `~/Music` auto-scan, **`Play AutoMix`**, **`Mix Next Now`**, **`Smart Harmonic Order`**, and 4 Mix Vibes (`Smooth Blend`, `Party Drop`, `Vocal Mashup`, `Chill Radio`) | 1-click waveform seek, `Spacebar` Play/Pause (`On-Air Lock` off by default in AutoMix), automatic BPM matching and vocal collision avoidance |
| **Hard Real-Time Audio Core** | Rust `RtEngineCore` over `cpal` / WASAPI Exclusive and Shared / CoreAudio / PipeWire-ALSA / `NullClock` at Windows MMCSS `Pro Audio` priority | `0` heap allocations and `0` deallocations verified across `100,000` callbacks (`cargo test --test rt_zero_alloc`), `2.67 ms` nominal buffer at `128 frames / 48 kHz` |
| **Real-Time 4-Stem Isolator & Discrete Cache** | `RtStemIsolator` (`crates/opendj-dsp/src/stems_rt.rs`) with `LR4 200 Hz` crossover, `1.5 ms` vs `35 ms` transient mask, and optional discrete `Demucs` `.wav` stem loading | `S_bass + S_drums + S_vocals + S_other = AP2(200 Hz, [L, R])` within `1e-5`; bit-exact `0.0 dB` bypass when all 4 stem gains equal `1.0` |
| **Cross-Deck Auto-Carve & Acoustic DNA** | `CrossDeckAutoCarver` (`crates/opendj-dsp/src/clash_carve.rs`) and `BarAcousticPoint` bar profiler (`crates/opendj-waveform/src/lib.rs`) | `1850 Hz` Mid peaking pocket (up to `-4.5 dB` default) and `< 145 Hz` sub-bass ducking (up to `-4.0 dB` default) with `10 ms` attack / `150 ms` release; `0.0 dB` solo bypass |
| **LR4 Isolator EQ** | `Lr4IsolatorEq` (`crates/opendj-dsp/src/eq_lr4.rs`) using double-precision Direct Form II Transposed Butterworth biquads + 2nd-order all-pass alignment | `24 dB/octave` slopes, default crossovers at `250 Hz` and `2500 Hz`, `+6.0 dB` boost to full kill (`-inf` at `<= -90 dB`), unity sum within `+-0.005 dB` |
| **Time-Stretch and Scrub** | C++17 FFI wrapper over MIT-licensed `Signalsmith Stretch` (`crates/opendj-dsp/cpp/stretch_bridge.cpp`) paired with 4-point cubic Hermite interpolation | Key-lock tempo scaling, `-12` to `+12` semitone shift with formant preservation, `[-8.0x, +8.0x]` vinyl scrub, `180 ms` platter inertia, `-1.0x` Censor reverse |
| **3/16 Dotted Dub Echo** | `DubEchoDelay` (`crates/opendj-dsp/src/dub_echo.rs`) pre-allocated stereo ping-pong delay (`192,000` frames max capacity, `2.0 s` at `96 kHz`) | Delay locked to `0.75 * 60 / BPM` seconds, feedback conditioned with `260 Hz` HPF, `4.2 kHz` LPF, and `tanh` soft saturation at `0.58` feedback |
| **Broadcast Metering and Limiter** | `RealtimeLoudnessMeter` + `MasterVisualAnalyzer` + `TruePeakLimiter` on a `64-bit f64` summing bus | `ITU-R BS.1770-4` loudness (`-14.0 LUFS` auto-gain target, `+9.0 dB` max boost), `2048-point` Hann radix-2 FFT, `4x` windowed-sinc True-Peak limiter (`-1.0 dBTP` default ceiling, `3.0 ms` lookahead) |
| **Sur-Taal Math Engine & Refusal Gates** | `sur_taal_math.py` + `raga_grammar_engine.py` (Bellman DP scheduler over `< 150 Hz` kicks, 4-beat `Sam`, `theka_lock`/`is_alap`, `adhara_swara`, breath-bounded `mukhra` phrases, and `4` hard apples-and-oranges invariants) | Spoken rap stretch `[0.92, 1.08]` (`±8%`) and `[-2.0, +2.0]` st; sung/choir stretch `[0.82, 1.28]` and `[-4.0, +4.0]` st; mandatory `Adhara-Sa` alignment (`nyasa_scale_hit_rate >= 0.72`, zero `VIV-001/002`); `850` to `3,800 Hz` Mid instrumental solo protection (`INSTRUMENTAL_LEAD_COLLISION`); HPSS percussion bleed gate (`> 0.38` with `G < 0.55` or swing delta `> 0.08`); structured `SUR_TAAL_APPLES_AND_ORANGES_REFUSAL` with `compatible_subsets` |
| **AI Co-Pilot, Studio Architect & 21-Tool MCP** | `electron/aiAgent.ts` (up to `6` tool turns, `safeStorage` keychain), `mcpInstaller.ts` (1-click `.bak` client setup), `McpJsonRpcRouter` (21 tools including `plan_verified_og_transition`, `analyze_track_sur_taal`, `audit_mashup_sur_taal`, `build_verified_mashup`), and `Studio` `.wav`/`.cue` export | Supports Acoustic Solver (0-key offline), Claude, OpenAI, Gemini, OpenRouter, and Ollama; `10-lane` piecewise choreography (`128` compiled segments, `[AtomicU64; 2]` override mask); `Shift + Esc` panic override |

---

## Build From Source

CueDeck (`v0.5.0`) builds natively on Windows, macOS, and Linux from a single Rust workspace and Electron desktop package.

### Prerequisites

- **Rust stable** (`rustup` with `cargo` and `rustc`, edition 2021)
- **C++17 compiler** (`MSVC` on Windows, `Xcode Command Line Tools` on macOS, `gcc`/`g++` on Linux) for compiling `vendor/signalsmith`
- **Node.js 22+** and `npm`
- **Linux only:** ALSA headers and `pkg-config`:

```bash
sudo apt-get update && sudo apt-get install -y libasound2-dev pkg-config
```

### Build and Run Commands

Run all commands from the repository root:

```bash
# 1. Run Rust unit, DSP, and zero-allocation real-time tests
cargo test --workspace

# 2. Build the native N-API addon (crates/opendj-napi/opendj-napi.node)
node crates/opendj-napi/build-addon.mjs

# 3. Verify the native addon end-to-end (decoding, mipmaps, recording, visual analysis)
node crates/opendj-napi/smoke_test.js

# 4. Install desktop dependencies, typecheck, test, and build the Electron + Vite bundle
npm --prefix apps/desktop ci
npm --prefix apps/desktop run typecheck
npm --prefix apps/desktop test
npm --prefix apps/desktop run build

# 5. Launch CueDeck
npm --prefix apps/desktop run electron
```

---

## Documentation

- **Web Portal:** [pratham-solanki911.github.io/cuedeck](https://pratham-solanki911.github.io/cuedeck/)
- **User Guide (AutoMix Home Player, Studio, Pro Decks, Mastering Scopes):** [docs/USER_GUIDE.md](./docs/USER_GUIDE.md)
- **AI and MCP Reference (Co-Pilot, Claude, Codex, Cursor, Ollama):** [docs/AI_MCP_REFERENCE.md](./docs/AI_MCP_REFERENCE.md)
- **Systems and DSP Architecture:** [docs/ARCHITECTURE_DSP.md](./docs/ARCHITECTURE_DSP.md)
- **Contributing and Real-Time Contract:** [CONTRIBUTING.md](./CONTRIBUTING.md)

## License

CueDeck core and `Instant Local Synth` (`instant_dsp`) are dual-licensed under `MIT OR Apache-2.0`. See [LICENSE-MIT](./LICENSE-MIT), [LICENSE-APACHE](./LICENSE-APACHE), and [deny.toml](./deny.toml) for dependency license boundaries.

Optional neural weights are downloaded on demand into local user app data and are never bundled inside CueDeck installers: `HTDemucs` is `MIT` licensed, `facebook/musicgen-melody` weights are `CC-BY-NC 4.0` (non-commercial research license), and optional `Apollo` MSR restoration weights are `CC-BY-SA 4.0`.
