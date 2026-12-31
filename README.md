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

**CueDeck** (`v0.2.1`, licensed under `MIT OR Apache-2.0`) is a cross-platform desktop DJ workstation pairing a zero-allocation Rust audio engine with an Electron and Dawn WebGPU interface for Windows, macOS, and Linux. It combines real-time 4-stem isolation, Cross-Deck Auto-Carve DSP, bar-by-bar Acoustic DNA analysis, a built-in multi-provider tool-calling DJ agent, a 14-tool Model Context Protocol (MCP) server, and an AI Set Architect timeline.

---

## Screenshots

### Perform Console (2-Deck and 4-Deck Booth)

![CueDeck Perform Console showing dual WebGPU spectral waveforms, jog platters, 4-stem pads, and channel strips](./docs/assets/perform-console.png)

Dual 4-level WebGPU spectral waveforms (`128`, `512`, `4096`, and `32768` samples per texel), phrase bands (`INTRO`, `BUILD`, `DROP`, `BREAKDOWN`, `OUTRO`), jog platters with beat-phase arcs, 4-stem mute and solo pads, and channel strips with LR4 isolator EQ.

### Master Metering Drawer

![CueDeck Master and Metering Drawer with BS.1770-4 LUFS, 64-band FFT, Lissajous vectorscope, and LR4 crossover controls](./docs/assets/master-metering.png)

Live `ITU-R BS.1770-4` Integrated, Short-Term (`3.0 s`), and Momentary (`400 ms`) LUFS readouts, `4x` oversampled True-Peak ceiling (`dBTP`), `64-band` log-frequency FFT spectrum (`20 Hz` to `20 kHz`), polar `L/R` and `M/S` Lissajous vectorscope with Pearson phase correlation, and live `LR4 24 dB/octave` crossover tuning (`250 Hz` and `2500 Hz` defaults).

### Arrange Transition Timeline

![CueDeck Arrange view showing multi-lane transition curves, EQ automation, summed mixdown preview, and WAV export](./docs/assets/arrange-timeline.png)

Bar-snapped transition editor (`8`, `16`, or `32` bars) with preset envelopes (`Bass Swap`, `Equal Power`, `Dub Wash Out`, `Smooth Blend`), dry-run True-Peak verification, direct `Stage to Perform Ghost (F2)` handoff, and offline `16-bit PCM` stereo WAV rendering.

### Embedded MCP Bridge and AI Control

![CueDeck Preferences AI and MCP Bridge tab with 1-click client configs, capability scopes, and live JSON-RPC audit log](./docs/assets/mcp-bridge.png)

Loopback JSON-RPC 2.0 MCP server at `http://127.0.0.1:49200/mcp` and stdio bridge (`apps/desktop/scripts/mcp-bridge.mjs`) with per-scope capability toggles, enforced On-Air Lock protection (`force_on_air` rejected at schema deserialization), and a live tool audit table.

---

## Verified Capabilities (`v0.2.1`)

| Subsystem | Implementation in Shipped Codebase | Key Parameters and Bounds |
|---|---|---|
| **Hard Real-Time Audio Core** | Rust `RtEngineCore` over `cpal` / WASAPI Exclusive and Shared / CoreAudio / PipeWire-ALSA / `NullClock`, elevated with Windows MMCSS `Pro Audio` | `0` heap allocations and `0` deallocations verified across `100,000` callbacks (`cargo test --test rt_zero_alloc`), `2.67 ms` nominal buffer at `128 frames / 48 kHz` |
| **Real-Time 4-Stem Isolator & Discrete Cache** | `RtStemIsolator` (`crates/opendj-dsp/src/stems_rt.rs`) with `LR4 200 Hz` crossover, `1.5 ms` vs `35 ms` transient mask, and optional discrete `Demucs` `.wav` stem loading | `S_bass + S_drums + S_vocals + S_other = AP2(200 Hz, [L, R])` within `1e-5`; bit-exact `0.0 dB` bypass when all 4 stem gains equal `1.0` |
| **Cross-Deck Auto-Carve & Acoustic DNA** | `CrossDeckAutoCarver` (`crates/opendj-dsp/src/clash_carve.rs`) and `BarAcousticPoint` bar profiler (`crates/opendj-waveform/src/lib.rs`) | `1850 Hz` Mid peaking pocket (up to `-4.5 dB` default) and `< 145 Hz` sub-bass ducking (up to `-4.0 dB` default) with `10 ms` attack / `150 ms` release; `0.0 dB` solo bypass |
| **LR4 Isolator EQ** | `Lr4IsolatorEq` (`crates/opendj-dsp/src/eq_lr4.rs`) using double-precision Direct Form II Transposed Butterworth biquads + 2nd-order all-pass alignment | `24 dB/octave` slopes, default crossovers at `250 Hz` and `2500 Hz`, `+6.0 dB` boost to full kill (`-inf` at `<= -90 dB`), unity sum within `+-0.005 dB` |
| **Time-Stretch and Scrub** | C++17 FFI wrapper over MIT-licensed `Signalsmith Stretch` (`crates/opendj-dsp/cpp/stretch_bridge.cpp`) paired with 4-point cubic Hermite interpolation | Key-lock tempo scaling, `-12` to `+12` semitone shift with formant preservation, `[-8.0x, +8.0x]` vinyl scrub, `180 ms` platter inertia, `-1.0x` Censor reverse |
| **3/16 Dotted Dub Echo** | `DubEchoDelay` (`crates/opendj-dsp/src/dub_echo.rs`) pre-allocated stereo ping-pong delay (`192,000` frames max capacity, `2.0 s` at `96 kHz`) | Delay locked to `0.75 * 60 / BPM` seconds, feedback conditioned with `260 Hz` HPF, `4.2 kHz` LPF, and `tanh` soft saturation at `0.58` feedback |
| **Broadcast Metering and Limiter** | `RealtimeLoudnessMeter` + `MasterVisualAnalyzer` + `TruePeakLimiter` on a `64-bit f64` summing bus | `ITU-R BS.1770-4` loudness (`-14.0 LUFS` auto-gain target, `+9.0 dB` max boost), `2048-point` Hann radix-2 FFT, `4x` windowed-sinc True-Peak limiter (`-1.0 dBTP` default ceiling, `3.0 ms` lookahead) |
| **AI Set Architect, Tool-Calling Co-Pilot & 14-Tool MCP** | `electron/aiAgent.ts` (up to `6` tool turns, `safeStorage` keychain), `mcpInstaller.ts` (1-click `.bak` client setup), `McpJsonRpcRouter` (14 tools), and `Arrange` `.wav`/`.cue` export | Supports Acoustic Solver (0-key offline), Claude, OpenAI, Gemini, OpenRouter, and Ollama; `10-lane` piecewise choreography (`64` compiled segments); `Shift + Esc` panic override |

---

## macOS Installation (Apple Silicon & Intel)

Open-source CueDeck macOS builds are ad-hoc code-signed rather than paid Apple Developer ID notarized, so browsers (`Brave`, `Safari`, `Chrome`) attach a `com.apple.quarantine` flag to downloaded `.dmg` files that triggers Gatekeeper's warning.

1. **1-Line Terminal Install (No Gatekeeper Quarantine):**

```bash
curl -fsSL https://pratham-solanki911.github.io/cuedeck/install.sh | bash
```

2. **If You Downloaded the `.dmg` via a Browser:** Move `CueDeck.app` to `/Applications`, then clear the browser quarantine attribute once:

```bash
xattr -cr /Applications/CueDeck.app
```

---

## Build From Source

CueDeck (`v0.2.1`) distributes Windows (`CueDeck-Setup-0.2.1-x64.exe` NSIS installer and `CueDeck-0.2.1-win-x64.zip` portable archive), macOS (`.dmg` and `.zip`), and Linux (`.AppImage` and `.deb`) packages via [GitHub Releases](https://github.com/Pratham-Solanki911/cuedeck/releases/latest), and builds natively from source across all three platforms.

### Prerequisites

- **Rust stable** (`rustup` with `cargo` and `rustc`, edition 2021)
- **C++17 compiler** (`MSVC` on Windows, `Xcode Command Line Tools` on macOS, `gcc`/`g++` on Linux) for compiling `vendor/signalsmith`
- **Node.js 22+** and `npm`
- **Linux only:** ALSA headers and `pkg-config`:

```bash
sudo apt-get update && sudo apt-get install -y libasound2-dev pkg-config
```

### Build and Run Commands

Run all commands from the repository root (`opendj/`):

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
- **User Guide (Beginners, Club DJs, Mastering Engineers):** [docs/USER_GUIDE.md](./docs/USER_GUIDE.md)
- **AI and MCP Reference (Claude, Codex, Cursor, Ollama):** [docs/AI_MCP_REFERENCE.md](./docs/AI_MCP_REFERENCE.md)
- **Systems and DSP Architecture:** [docs/ARCHITECTURE_DSP.md](./docs/ARCHITECTURE_DSP.md)
- **Contributing and Real-Time Contract:** [CONTRIBUTING.md](./CONTRIBUTING.md)

## License

CueDeck is dual-licensed under `MIT OR Apache-2.0`. See [LICENSE-MIT](./LICENSE-MIT), [LICENSE-APACHE](./LICENSE-APACHE), and [deny.toml](./deny.toml) for dependency license boundaries.
