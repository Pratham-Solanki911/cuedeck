# Contributing to CueDeck

CueDeck (`MIT OR Apache-2.0`) combines a hard real-time Rust audio engine with an Electron, React, TypeScript, and Dawn WebGPU desktop interface. Because a single heap allocation or mutex lock on the audio callback thread causes audible dropouts at `2.67 ms` buffer deadlines (`128 frames` at `48 kHz`), contributors must uphold strict thread boundaries and license hygiene.

---

## 1. Environment Prerequisites

- **Rust stable toolchain** (`rustup toolchain install stable`)
- **C++17 toolchain** for `crates/opendj-dsp/cpp/stretch_bridge.cpp` and `vendor/signalsmith`:
  - **Windows:** Visual Studio Build Tools (`MSVC` C++17, `/std:c++17`, `/EHsc`)
  - **macOS:** Xcode Command Line Tools (`clang++ -std=c++17`)
  - **Linux:** `g++` (`-std=c++17`) plus ALSA and `pkg-config`:

```bash
sudo apt-get update && sudo apt-get install -y libasound2-dev pkg-config
```

- **Node.js 22+** and `npm` (matching `.github/workflows/ci.yml`)

---

## 2. Workspace Architecture Map

```text
opendj/
  Cargo.toml                     Workspace manifest (4 Rust crates)
  deny.toml                      License policy (MIT / Apache-2.0 / BSD / ISC / Zlib / CC0 / MPL-2.0)
  crates/
    opendj-dsp/                  Zero-alloc DSP primitives + C++17 Signalsmith Stretch FFI
      src/stems_rt.rs            4-stem spectral/spatial/transient isolator
      src/eq_lr4.rs              24 dB/oct Linkwitz-Riley 3-band EQ + bipolar channel filter
      src/dub_echo.rs            3/16 dotted-eighth stereo ping-pong delay
      src/limiter.rs             64-bit summing bus + 4x True-Peak lookahead limiter
      src/lufs.rs                ITU-R BS.1770-4 K-weighting and gated LUFS analyzer
      src/crossfader.rs          Crossfader curves (ScratchFastCut, Linear, ConstantPower3dB, SmoothBlend4_5dB)
      src/routing.rs             Split-Cue Mono matrix (-3.01 dB pan law)
      src/automation.rs          TransactionManager, Beat-Quantized AutomationBlock, HumanOverrideBitmask
      src/stretch.rs             Safe Rust wrapper around vendor/signalsmith
      src/declick.rs             2 ms / 4 ms cosine/sine de-click ramps & linear parameter ramps
    opendj-waveform/             4-level GPU mipmaps, 4/4 comb BPM detector, RMS phrase segmentation
    opendj-engine/               4-thread real-time runtime (cpal/WASAPI, symphonia+rubato, rtrb, FFT)
      tests/rt_zero_alloc.rs     Counting GlobalAlloc test asserting 0 RT allocs/deallocs
    opendj-napi/                 napi-rs v2 Node addon exporting OpenDjEngine
  apps/desktop/
    electron/main.ts             Electron main process, IPC bridge, native engine host, preferences
    electron/mcpServer.ts        Embedded loopback HTTP + JSON-RPC 2.0 MCP server (127.0.0.1:49200)
    electron/ghostOverrideTracker.ts  Per-lane manual takeover mask & telemetry reconciliation
    scripts/mcp-bridge.mjs       Zero-dependency stdio-to-HTTP proxy for MCP clients
    src/                         React 19 UI, BoothStore, WebGPU WGSL renderer, keyboard controller
```

---

## 3. Hard Real-Time Thread Safety Contract

`RtEngineCore::process_interleaved_pure` in `crates/opendj-engine/src/rt_core.rs` runs on the OS high-priority audio callback thread (**Thread 1**). Within this execution scope, the following are strictly prohibited:

1. **Zero heap allocations or deallocations:** Never call `Vec::push`, `Box::new`, `String::from`, `format!`, or drop `Arc<DecodedTrack>` on Thread 1. Pre-allocate scratch buffers during construction (`MAX_RT_BLOCK_FRAMES`, `MAX_DUB_DELAY_FRAMES`, `MAX_LIMITER_LOOKAHEAD`). When a deck loads a new track or clones via Instant Doubles, push the displaced `Arc<DecodedTrack>` onto `retire_tx: rtrb::Producer<RetiredAsset>` so **Thread 2** drops it off the audio path.
2. **Zero locks or blocking primitives:** Never touch `std::sync::Mutex`, `RwLock`, channels with internal allocation, or file/network I/O on Thread 1. Communicate exclusively through fixed-size `Copy` structs over `rtrb` wait-free SPSC rings (`RtCommand`, `AutomationBlock`, `TelemetryFrame`, `RtEvent`) and lock-free `Atomic*` fields (`SharedAtomicTelemetry`, `HumanOverrideBitmask`).
3. **Zero panics or unguarded `NaN` propagation:** Clamp external floats (`ParamLane::clamp_safe`, `f32::is_nan` guards) before they enter filter difference equations, and flush denormals (`< 1e-20`) inside IIR biquads.

Every PR touching `opendj-dsp` or `opendj-engine` must pass the counting-allocator verification test:

```bash
cargo test --package opendj-engine --test rt_zero_alloc -- --nocapture
```

The test installs a custom `#[global_allocator]` (`CountingRtAllocator`), executes `100,000` consecutive 128-frame callbacks across track loads, stems, loops, vinyl scrubbing, censor reverse, Instant Doubles, and panic override, and asserts `RT_ALLOC_COUNT == 0` and `RT_DEALLOC_COUNT == 0`.

---

## 4. License Boundary Rules (`deny.toml`)

CueDeck core is strictly `MIT OR Apache-2.0`. Strong copyleft crates (`GPL-2.0`, `GPL-3.0`, `AGPL-3.0`, `LGPL-*`) and non-commercial (`CC-BY-NC-*`) dependencies are prohibited in `Cargo.toml` and enforced by `deny.toml`, which explicitly bans `rusty_link`, `abl_link`, `rubberband`, `ffmpeg-next`, and `ffmpeg-sys-next`.

If you have `cargo-deny` installed, verify dependency licenses before opening a PR:

```bash
cargo deny check licenses bans
```

---

## 5. Adding a DSP Command or MCP Tool

### Adding a Real-Time DSP Parameter (`RtCommand` to UI)

1. **DSP Primitive (`crates/opendj-dsp`):** Add a zero-allocation processor or method and verify it with unit tests in `crates/opendj-dsp/src/lib.rs` (including unity bypass / impulse / stability checks).
2. **Command Variant (`crates/opendj-engine/src/commands.rs`):** Add a `Copy` variant to `RtCommand` (no `String` or `Vec` fields) and wire its match arm inside `RtEngineCore::apply_command` in `crates/opendj-engine/src/rt_core.rs`.
3. **N-API & Bridge (`crates/opendj-napi/src/lib.rs` & `apps/desktop/electron/main.ts`):** Expose or forward the command payload through `dispatchCommand`, update `apps/desktop/electron/preload.ts` / `apps/desktop/src/bridge/types.ts` if a new IPC method is needed, and wire UI state in `apps/desktop/src/engine/boothStore.ts`.
4. **Telemetry Slot (Optional):** If the parameter needs `120 FPS` visual feedback, assign an unused slot in `TELEMETRY_BUFFER_LEN` (`96` `f64`s in `opendj-napi`) or `SharedTelemetryView` (`64` `f64`s in `apps/desktop/src/bridge/sharedMemory.ts`).

### Adding an MCP Tool

1. Add the JSON Schema descriptor to `MCP_TOOLS_LIST` in `apps/desktop/electron/mcpServer.ts`.
2. Implement the `switch (toolName)` handler inside `McpJsonRpcRouter::handleRpc`, checking the appropriate `McpCapabilityConfig` scope (`read_library_and_analysis`, `read_live_telemetry`, `stage_ghost_curves_and_crates`, or `control_live_transport_and_mixer`), clamping numeric ranges, enforcing `isDeckOnAirLocked` on destructive deck loads, and calling `this.emitAudit(...)`.
3. Never introduce fields like `force_on_air`; `ScheduledTransaction` uses `#[serde(deny_unknown_fields)]` (verified in `crates/opendj-dsp/src/lib.rs`) to reject bypass flags.

---

## 6. Verification Checklist Before Opening a PR

Run the full CI verification sequence locally:

```bash
# 1. Rust unit, DSP, and RT zero-alloc tests
cargo test --workspace

# 2. Rebuild native N-API addon and run Node smoke test
node crates/opendj-napi/build-addon.mjs
node crates/opendj-napi/smoke_test.js

# 3. Desktop TypeScript typecheck, Vitest suite, and production bundle
npm --prefix apps/desktop run typecheck
npm --prefix apps/desktop test
npm --prefix apps/desktop run build
```

All pull requests run `.github/workflows/ci.yml` across `ubuntu-latest`, `macos-latest`, and `windows-latest`.

### Pull Request Guidelines

- Branch from `main` using a descriptive branch name (for example, `feat/stem-filter-ramp` or `fix/wasapi-exclusive-fallback`).
- Keep commits focused and free of build artifacts (`target/`, `apps/desktop/dist/`, `apps/desktop/dist-electron/`, `apps/desktop/release/`), local logs, or secret tokens.
- Reference the exact test commands you executed after your final edit in the PR description.
