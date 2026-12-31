# CueDeck AI and Model Context Protocol (MCP) Reference

CueDeck embeds a loopback **Model Context Protocol (MCP)** JSON-RPC 2.0 server (`cuedeck-mcp`, protocol version `2024-11-05`) inside the Electron main process at `http://127.0.0.1:49200/mcp`, paired with a zero-dependency stdio forwarder at `apps/desktop/scripts/mcp-bridge.mjs` and an optional OpenAI-compatible local LLM endpoint for the **AI Command Spotlight** (<kbd>\\</kbd> or <kbd>Ctrl</kbd>/<kbd>Cmd</kbd>+<kbd>K</kbd>).

---

## 1. Beat-Quantized Ghost-Fader Staging and Human Override

An LLM network or inference round-trip takes roughly `300 ms` to `4000 ms`, whereas the Rust audio callback runs every `2.67 ms` (`128 frames` at `48 kHz`). Sending raw fader values over HTTP in real time produces stepped, off-beat automation.

CueDeck solves this latency mismatch with **Beat-Quantized Ghost-Fader Staging**:

1. **Stage (`STAGED`):** When an MCP client calls `stage_ghost_transition`, the Rust `TransactionManager` validates the JSON payload, clamps every parameter lane to safe bounds (`ParamLane::clamp_safe`), checks for overlapping lane collisions across up to `8` concurrent transactions, and compiles the curve into an `AutomationBlock`. While `require_explicit_approve` is `true` (default), the transition renders as a dashed Violet-Orchid preview curve on the WebGPU waveforms without altering live audio.
2. **Approve (`ARMED`):** Pressing <kbd>Enter</kbd> (or calling `approve_staged_transition` when live control is enabled) pushes the fixed-size `Copy` `AutomationBlock` across an `rtrb` ring to **Thread 1**, where `compute_intra_buffer_offset` resolves the exact sample index `k` inside the `128-frame` buffer for zero-sample-jitter bar/beat execution.
3. **Human Physical Override (`HumanOverrideBitmask`):** If you touch a channel fader, EQ band, filter, or crossfader while an `AutomationBlock` is executing, `HumanOverrideBitmask` sets that parameter's bit in an `AtomicU64` (`<= 2.67 ms` audio-thread visibility) and yields control with a `5 ms` click-free crossfade (`TxYieldedToHuman`), leaving un-touched lanes running.
4. **Emergency Hardware Panic (<kbd>Shift</kbd>+<kbd>Esc</kbd>):** Immediately aborts all active automation blocks, latches `manual_override_active`, and returns every lane to manual hardware control.

---

## 2. Capability Scopes and On-Air Protection

Open **Preferences** (<kbd>F5</kbd> or <kbd>Ctrl</kbd>/<kbd>Cmd</kbd>+<kbd>,</kbd>) and select **AI & MCP Bridge** to configure permissions and inspect the live JSON-RPC audit log:

| Scope Flag | Default | Governs |
|---|---|---|
| `read_library_and_analysis` | `ON` | `list_library_tracks` |
| `read_live_telemetry` | `ON` | `get_live_state` |
| `stage_ghost_curves_and_crates` | `ON` | `stage_ghost_transition` |
| `control_live_transport_and_mixer` | `OFF` | `load_track_to_deck`, `set_mixer_params`, `approve_staged_transition` |

- **On-Air Lock Enforcement:** `load_track_to_deck` always checks `isDeckOnAirLocked(deck)`. If a deck is live on-air (`> 5%` audible weight), CueDeck rejects the call (`REJECTED_ON_AIR`) and logs it in the audit table.
- **Schema Bypass Rejection:** `ScheduledTransaction` uses `#[serde(deny_unknown_fields)]`, so any payload containing `force_on_air` fails deserialization before entering the engine.

---

## 3. Connecting MCP Clients

CueDeck ships 1-click JSON snippets inside **Preferences / AI & MCP Bridge**. Replace `<path-to-cuedeck>` with your local checkout path (for example, `C:\path\to\cuedeck` on Windows or `/path/to/cuedeck` on macOS/Linux).

### Claude Desktop

Add to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "cuedeck": {
      "command": "node",
      "args": ["<path-to-cuedeck>/apps/desktop/scripts/mcp-bridge.mjs"],
      "env": {
        "CUEDECK_ENDPOINT": "http://127.0.0.1:49200/mcp"
      }
    }
  }
}
```

### Claude Code

Add to `.mcp.json` or `~/.claude.json`:

```json
{
  "mcpServers": {
    "cuedeck": {
      "type": "stdio",
      "command": "node",
      "args": ["<path-to-cuedeck>/apps/desktop/scripts/mcp-bridge.mjs"]
    }
  }
}
```

### OpenAI Codex CLI

Add to `~/.codex/config.toml` or JSON profile:

```json
{
  "mcp_servers": {
    "cuedeck": {
      "command": "node",
      "args": ["<path-to-cuedeck>/apps/desktop/scripts/mcp-bridge.mjs"],
      "env": {
        "CUEDECK_ENDPOINT": "http://127.0.0.1:49200/mcp"
      }
    }
  }
}
```

### Cursor

Add to `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "cuedeck": {
      "command": "node",
      "args": ["<path-to-cuedeck>/apps/desktop/scripts/mcp-bridge.mjs"]
    }
  }
}
```

---

## 4. Local Offline Ollama Setup (AI Command Spotlight)

Press <kbd>\\</kbd> or <kbd>Ctrl</kbd>/<kbd>Cmd</kbd>+<kbd>K</kbd> in CueDeck to open the **AI Command Spotlight**. Deterministic natural-language presets run offline with zero external LLM dependency (`"16 bar bass swap A to B"`, `"8 bar smooth blend B to A"`, `"load harmonic match to B"`, `"dub echo wash out A"`, `"mute vocals on A"`).

For free-form prompts routed to a local OpenAI-compatible model via Ollama:

1. Start Ollama locally (`ollama serve`) and pull a model such as `qwen2.5:7b` (`ollama pull qwen2.5:7b`).
2. In **Preferences / AI & MCP Bridge**, verify:
   - **Base URL:** `http://127.0.0.1:11434/v1`
   - **Model:** `qwen2.5:7b`
3. CueDeck sends a constrained `temperature: 0.1` request to `<Base URL>/chat/completions` and maps the returned JSON action (`stage_ghost` or `echo`) directly into a staged Ghost-Fader curve or Dub Echo send.

---

## 5. MCP Resources and Tools Specification

### Resources

- `cuedeck://engine/state/live` (`application/json`): Real-time 4-deck transport, mixer, LUFS/dBTP, and Ghost-Fader state (`resources/list` and `resources/read`). Legacy `opendj://engine/state/live` URIs also resolve in `resources/read` for backwards compatibility.

### Tools (`tools/list` and `tools/call`)

| Tool Name | Required Scope | Input Arguments | Behavior and Bounds |
|---|---|---|---|
| `get_live_state` | `read_live_telemetry` | `{}` | Returns JSON snapshot of all 4 decks, BPM, playheads, faders, LUFS/dBTP, and Ghost transition state. |
| `list_library_tracks` | `read_library_and_analysis` | `{}` | Returns array of `{ id, title, artist, fileName, bpm, camelotKey, durationSeconds, integratedLufs }`. |
| `load_track_to_deck` | `control_live_transport_and_mixer` | `deck` (`"A" \| "B" \| "C" \| "D"`), `trackId` (`string`) | Loads track onto target deck; rejects with `REJECTED_ON_AIR` if deck is playing and `> 5%` audible. |
| `set_mixer_params` | `control_live_transport_and_mixer` | Optional `deck`, `channelFader` (`0` to `1`), `eqHighDb` (`-26` to `+6 dB`), `eqMidDb` (`-26` to `+6 dB`), `eqLowDb` (`-26` to `+6 dB`), `filterBipolar` (`-1` to `1`), `dubEchoSend` (`0` to `1`), `crossfader` (`-1` to `1`) | Clamps out-of-range values to safe bounds and logs `CLAMPED_GAIN` if any field was clamped. |
| `stage_ghost_transition` | `stage_ghost_curves_and_crates` | Optional `sourceDeck`, `targetDeck`, `durationBeats` (`4..128`, default `64`), `headline` | Stages a 5-point beat-quantized Bass Swap preview (`STAGED`) without modifying live audio. |
| `approve_staged_transition` | `control_live_transport_and_mixer` | Optional `txId` | Arms the active staged Ghost-Fader transition. While scope is `OFF`, operator presses <kbd>Enter</kbd> locally. |
| `abort_transition` | Always permitted | Optional `txId` | Aborts the staged or armed Ghost-Fader transition immediately. |

### Example JSON-RPC `curl` Requests

Check server health:

```bash
curl -s http://127.0.0.1:49200/health
```

Read live engine state:

```bash
curl -s -X POST http://127.0.0.1:49200/mcp \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"get_live_state","arguments":{}}}'
```

Stage a 16-bar (`64` beats) Ghost-Fader transition from Deck A to Deck B:

```bash
curl -s -X POST http://127.0.0.1:49200/mcp \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"stage_ghost_transition","arguments":{"sourceDeck":"A","targetDeck":"B","durationBeats":64,"headline":"16-bar Bass Swap (A to B)"}}}'
```
