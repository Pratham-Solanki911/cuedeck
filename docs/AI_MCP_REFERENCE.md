# CueDeck AI and Model Context Protocol (MCP) Reference

CueDeck (`v0.5.0`) includes a built-in multi-provider tool-calling DJ Agent (`apps/desktop/electron/aiAgent.ts`), a 1-click `.bak`-backed external client installer (`apps/desktop/electron/mcpInstaller.ts`), and a 21-tool loopback **Model Context Protocol (MCP)** JSON-RPC 2.0 server (`cuedeck-mcp`, protocol version `2024-11-05`) at `http://127.0.0.1:49200/mcp` paired with a zero-dependency stdio bridge at `apps/desktop/scripts/mcp-bridge.mjs`.

---

## 1. Beat-Quantized Ghost-Fader Staging and Human Override

An LLM network or inference round-trip takes roughly `300 ms` to `4000 ms`, whereas the Rust audio callback runs every `2.67 ms` (`128 frames` at `48 kHz`). Sending raw fader values over HTTP in real time produces stepped, off-beat automation.

CueDeck solves this latency mismatch with **Beat-Quantized Ghost-Fader Staging**:

1. **Stage (`STAGED`):** When the built-in agent or an external MCP client calls `stage_ghost_transition`, `stage_custom_ghost_choreography`, or `plan_verified_og_transition` (with `apply_to_engine: true`), the Rust `TransactionManager` validates the JSON payload, clamps every parameter lane to safe bounds (`ParamLane::clamp_safe`), checks for overlapping lane collisions across up to `8` concurrent transactions, and compiles up to `128` piecewise segments (`MAX_COMPILED_SEGMENTS = 128`) across `10` primary transition lanes (`fader`, `eq_low_db`, `eq_mid_db`, `eq_high_db`, `filter`, `stem_drums`, `stem_bass`, `stem_vocals`, `stem_other`, `dub_echo_send`) plus engine unmasking, room send, tilt, and master lanes into an `AutomationBlock`. While `require_explicit_approve` is `true` (default), the transition renders as a dashed Violet-Orchid preview curve on the WebGPU waveforms without altering live audio.
2. **Approve (`ARMED`):** Pressing <kbd>Enter</kbd> (or calling `approve_staged_transition` when live control is enabled) pushes the fixed-size `Copy` `AutomationBlock` across an `rtrb` ring to **Thread 1**, where `compute_intra_buffer_offset` resolves the exact sample index `k` inside the `128-frame` buffer for zero-sample-jitter bar/beat execution.
3. **Human Physical Override (`HumanOverrideBitmask`):** If you touch a channel fader, EQ band, filter, or crossfader while an `AutomationBlock` is executing, `HumanOverrideBitmask` sets that parameter's bit in a 128-bit `[AtomicU64; 2]` word pair (`<= 2.67 ms` audio-thread visibility) and yields control with a `5 ms` click-free crossfade (`TxYieldedToHuman`), leaving untouched lanes running.
4. **Emergency Hardware Panic (<kbd>Shift</kbd>+<kbd>Esc</kbd>):** Immediately aborts all active automation blocks, latches `manual_override_active`, and returns every lane to manual hardware control.

---

## 2. Built-in Multi-Provider Tool-Calling DJ Agent (`\`)

Press <kbd>\\</kbd> or <kbd>Ctrl</kbd>/<kbd>Cmd</kbd>+<kbd>K</kbd> to open the **AI Co-Pilot Palette**. The agent in `apps/desktop/electron/aiAgent.ts` executes up to `6` autonomous tool-calling turns per request against the live `McpJsonRpcRouter`, inspecting deck telemetry, bar-by-bar Acoustic DNA, and vocal-clash scores before staging Ghost choreography.

### Supported Providers and Keychain Storage

Select your active provider in **Preferences / AI & MCP Bridge** (<kbd>F5</kbd>):

| Provider | Default Model / Endpoint | Key Storage |
|---|---|---|
| **Built-in Acoustic Solver (`acoustic_solver`)** | `cuedeck-acoustic-v2` (0-key offline) | None required |
| **Anthropic Claude (`anthropic`)** | `claude-sonnet-4-20250514` (`https://api.anthropic.com/v1/messages`) | Encrypted via OS Keychain (`electron.safeStorage`) |
| **OpenAI / ChatGPT (`openai`)** | `gpt-4.1-mini` (`https://api.openai.com/v1/chat/completions`) | Encrypted via OS Keychain (`electron.safeStorage`) |
| **Google Gemini (`gemini`)** | `gemini-2.5-flash` (`https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`) | Encrypted via OS Keychain (`electron.safeStorage`) |
| **OpenRouter (`openrouter`)** | `anthropic/claude-sonnet-4` (`https://openrouter.ai/api/v1/chat/completions`) | Encrypted via OS Keychain (`electron.safeStorage`) |
| **Local Ollama / LM Studio (`ollama`)** | `qwen2.5:7b` (`http://127.0.0.1:11434/v1/chat/completions`) | Optional / local |

API keys are encrypted at rest in `cuedeck-secrets.bin` inside Electron `userData` via `electron.safeStorage` and never written in plaintext to `preferences.json`. If an external provider is unreachable or lacks a stored key, the agent falls back cleanly to the offline **Built-in Acoustic Solver**.

---

## 3. Capability Scopes and On-Air Protection

Open **Preferences** (<kbd>F5</kbd> or <kbd>Ctrl</kbd>/<kbd>Cmd</kbd>+<kbd>,</kbd>) and select **AI & MCP Bridge** to configure permissions and inspect the live JSON-RPC audit log:

| Scope Flag | Default | Governs |
|---|---|---|
| `read_library_and_analysis` | `ON` | `list_library_tracks`, `get_track_acoustic_dna`, `analyze_transition_compatibility`, `architect_full_set_mix`, `analyze_track_sur_taal`, `audit_mashup_sur_taal` |
| `read_live_telemetry` | `ON` | `get_live_state` |
| `stage_ghost_curves_and_crates` | `ON` | `stage_ghost_transition`, `stage_custom_ghost_choreography`, `plan_verified_og_transition`, `build_verified_mashup`, `generate_ai_instrument_overdub`, `extract_song_stem_overdub`, `clear_deck_overdub` |
| `control_live_transport_and_mixer` | `OFF` | `load_track_to_deck`, `set_mixer_params`, `approve_staged_transition`, `set_ai_auto_carve`, `seek_deck_to_bar`, `set_deck_key_shift` |

- **On-Air Lock Enforcement:** `load_track_to_deck` and `seek_deck_to_bar` always check `isDeckOnAirLocked(deck)`. If a deck is live on-air (`> 5%` audible weight), CueDeck rejects the call (`REJECTED_ON_AIR`) and logs it in the audit table.
- **Schema Bypass Rejection:** `ScheduledTransaction` uses `#[serde(deny_unknown_fields)]`, so any payload containing `force_on_air` fails deserialization before entering the engine.

---

## 4. Connecting External MCP Clients (1-Click Auto-Installer or Manual JSON)

### 1-Click Client Auto-Installer (`Preferences / AI & MCP Bridge`)

In **Preferences / AI & MCP Bridge** (<kbd>F5</kbd>), CueDeck automatically detects config files for **Claude Desktop**, **Cursor**, **Claude Code**, and **Codex CLI**. Clicking install saves a non-destructive `.bak` backup alongside the existing config file (`claude_desktop_config.json.bak`, `mcp.json.bak`, `.claude.json.bak`, or `config.toml.bak`) and writes the `"cuedeck"` server entry (`[mcp_servers.cuedeck]` for Codex CLI TOML).

### Manual Configuration Snippets

Replace `<path-to-cuedeck>` with your local checkout path (for example, `C:\path\to\cuedeck` on Windows or `/path/to/cuedeck` on macOS/Linux).

#### Claude Desktop (`claude_desktop_config.json`)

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

#### Claude Code (`.mcp.json` or `~/.claude.json`)

```json
{
  "mcpServers": {
    "cuedeck": {
      "type": "stdio",
      "command": "node",
      "args": ["<path-to-cuedeck>/apps/desktop/scripts/mcp-bridge.mjs"],
      "env": {
        "CUEDECK_ENDPOINT": "http://127.0.0.1:49200/mcp"
      }
    }
  }
}
```

#### OpenAI Codex CLI (`~/.codex/config.toml`)

```toml
[mcp_servers.cuedeck]
command = "node"
args = ["<path-to-cuedeck>/apps/desktop/scripts/mcp-bridge.mjs"]
env = { CUEDECK_ENDPOINT = "http://127.0.0.1:49200/mcp" }
```

#### Cursor (`.cursor/mcp.json`)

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

---

## 5. MCP Resources and 21-Tool Specification

### Resources

- `cuedeck://engine/state/live` (`application/json`): Real-time 4-deck transport, mixer, LUFS/dBTP, and Ghost-Fader state (`resources/list` and `resources/read`). Legacy `opendj://engine/state/live` URIs also resolve in `resources/read` for backwards compatibility.

### 21 Tools (`tools/list` and `tools/call`)

| Tool Name | Input Arguments | Behavior and Bounds |
|---|---|---|
| `get_live_state` | `{}` | Returns JSON snapshot of all 4 decks, BPM, playheads, faders, LUFS/dBTP, and Ghost transition state. |
| `list_library_tracks` | `{}` | Returns array of `{ id, title, artist, fileName, bpm, camelotKey, durationSeconds, integratedLufs }`. |
| `load_track_to_deck` | `deck` (`"A" \| "B" \| "C" \| "D"`), `trackId` (`string`) | Loads track onto target deck; rejects with `REJECTED_ON_AIR` if deck is playing and `> 5%` audible. |
| `set_mixer_params` | Optional `deck`, `channelFader` (`0` to `1`), `eqHighDb`/`eqMidDb`/`eqLowDb` (`-26` to `+6 dB`), `filterBipolar` (`-1` to `1`), `dubEchoSend` (`0` to `1`), `crossfader` (`-1` to `1`) | Clamps out-of-range values to safe bounds and logs `CLAMPED_GAIN` if any field was clamped. |
| `stage_ghost_transition` | Optional `sourceDeck`, `targetDeck`, `durationBeats` (`4` to `128`, default `64`), `headline` | Stages a 5-point beat-quantized Bass Swap preview (`STAGED`) without modifying live audio. |
| `approve_staged_transition` | Optional `txId` | Arms the active staged Ghost-Fader transition. While live control scope is `OFF`, operator presses <kbd>Enter</kbd> locally. |
| `abort_transition` | Optional `txId` | Aborts the staged or armed Ghost-Fader transition immediately. |
| `get_track_acoustic_dna` | Optional `deck` (`"A" \| "B" \| "C" \| "D"`), `trackId` | Returns bar-by-bar `vocalPresence`, `subBassEnergy`, `percussiveEnergy`, `rmsDb`, and phrase segments. |
| `analyze_transition_compatibility` | Optional `fromDeck`, `toDeck`, `overlapBars` (`4` to `32`) | Scores vocal-clash bars, sub-bass overlap, Camelot key-shift recommendation, and optimal mix-out/mix-in bar anchors. |
| `stage_custom_ghost_choreography` | `anchorDeck`, `anchorBar` (`>= 1`), `durationBars` (`4` to `32`), `headline`, `lanes` | Stages multi-lane Ghost keyframes across `fader`, `eq_low_db`, `eq_mid_db`, `eq_high_db`, `filter`, `stem_drums`, `stem_bass`, `stem_vocals`, `stem_other`, and `dub_echo_send`. |
| `set_ai_auto_carve` | `enabled` (`boolean`), optional `vocalDuckDb` (`0` to `12 dB`), `bassDuckDb` (`0` to `12 dB`) | Toggles real-time Cross-Deck Dynamic Vocal Pocket (`1850 Hz`) and Sub-Bass (`< 145 Hz`) Auto-Carve DSP. |
| `architect_full_set_mix` | Optional `trackIds` (`2` to `12` tracks), `overlapBars` (`4` to `32`) | Solves an optimal harmonic and minimum-vocal-clash multi-track sequence with per-transition bar anchors and curves. |
| `seek_deck_to_bar` | `deck` (`"A" \| "B" \| "C" \| "D"`), `bar` (`>= 1`) | Seeks a deck to a 1-indexed musical bar; enforces On-Air Lock on live audible decks. |
| `set_deck_key_shift` | `deck` (`"A" \| "B" \| "C" \| "D"`), `semitones` (`-12` to `+12`) | Harmonically transposes a deck (`-12` to `+12` semitones) while keeping tempo locked. |
| `generate_ai_instrument_overdub` | `deck` (`"A" \| "B" \| "C" \| "D"`), `instrument` (`electric_guitar`, `drums`, `guitar_and_drums`), `startBar`, `durationBars` (`8` or `16`), `mode` (`instant_dsp`, `fast_6gb`, `stream_4gb`, `mps_fp16`, `cpu`) | Generates a vocal-tone and chord-conditioned Electric Guitar or Drum Beat overdub into one of `4` user deck slots (`0..3` inside `MAX_OVERDUB_SLOTS = 6`). |
| `extract_song_stem_overdub` | `deck` (`"A" \| "B" \| "C" \| "D"`), `donorTrackPath`, `stem` (`other`, `vocals`, `drums`, `bass`), `donorMoment` (`ending_climax`, `mid_hook`, `intro_hook`, or custom timestamps), `startBar`, `durationBars`, `mode` | Extracts an isolated stem from a second audio file via `HTDemucs` + phase-locked STFT vocoder (or `< 400 ms` `Instant` Mid/Side fallback), locks key (`-5` to `+6` semitones) and BPM, and mounts it into a deck overdub slot. |
| `clear_deck_overdub` | `deck` (`"A" \| "B" \| "C" \| "D"`), optional `slotIndex` (`0` to `3`) | Clears a specific region overdub slot or all overdub slots on the target deck. |
| `plan_verified_og_transition` | `track_a_path`, `track_b_path`, `track_a_id`, `track_b_id`, `anchor_bar` (`>= 1`), `anchor_deck` (`"A" \| "B"`), `apply_to_engine` (`boolean`), `force_apply` (`boolean`) | Runs `R1` to `R4` collision gates, routes one of `7` gap-appropriate OG DJ techniques, evaluates the `15`-metric psychoacoustic `BadMixReport` gate, and optionally submits the verified plan (`MAX_COMPILED_SEGMENTS = 128`) and masker slots (`4..5`) to Rust. |
| `analyze_track_sur_taal` | `track_path` (`string`, required), optional `vocals_path`, `bpm_hint` (`40` to `260`), `is_vocal_stem` (`boolean`) | Runs pure-math Law T1 analysis: physical `< 150 Hz` kick transients, 4-beat `Sam` downbeats, per-bar `theka_lock` and `is_alap` classification, `adhara_swara` (`bass_root_pc` and `mid_chroma_db`), detected `raga`, `tala` (`Kaherwa`, `Teental`, `Dadra`, `Jhaptal`), `vocal_type`, and breath-bounded vocal phrases with `mukhra_offset_sec` and `sam_anchor_sec`. |
| `audit_mashup_sur_taal` | Optional `mashup_wav_path`, `plan_json_path`, `host_master_path`, `host_vocals_path` | Evaluates rendered mashup audio and plan geometry against hard Sur-Taal mathematical vetoes (`ALAP_VIOLATION`, `SAM_TAAL_DRIFT`, `VIVADI_SWARA_CLASH`, `CHOIR_VIVADI_KEY_CLASH`, `NYASA_SUR_DRIFT` and `VADI_SAMVADI_DRIFT`, `RAP_STRETCH_EXCEEDED`, `MELODIC_STRETCH_EXCEEDED`, `INSTRUMENTAL_LEAD_COLLISION`, `STEM_PERCUSSION_BLEED`, `SYLLABLE_CHOP`, `MUKHRA_SYLLABLE_CHOP`, `ORPHAN_HOST_CHOP`, `DUAL_GAYAK_BLEED`, `DONOR_COVERAGE_MISSING`), returning `{ passed, score_100, violations, window_telemetry, event_audits }`. |
| `build_verified_mashup` | Either `host_master_path` + `donor_specs`, or `track_pool` (`>= 2` tracks for automatic host selection via `auto_select_host`), plus optional `host_vocals_path`, `host_bpm`, `target_key`, `target_scale_pcs`, `output_wav_path`, `output_mp3_path`, `plan_output_path`, `report_json_path`, `audit_slices`, `target_lufs`, `ceiling_dbtp`, `unmask_depth_db`, `min_gap_bars`, `render` (`boolean`) | Solves a non-overlapping phrase schedule via bitmask Bellman DP over feasible `(host_sam_bar, donor_phrase)` pairs passing all Sur-Taal laws, renders via `oneshot_mashup_engine.py`, and runs `audit_mashup_sur_taal` on the rendered WAV. CueDeck refuses apples-and-oranges mixes upfront rather than rendering slow-mo or clashing audio: when impossible, returns MCP `isError: true` with `{ ok: false, refused: true, error_code: "SUR_TAAL_APPLES_AND_ORANGES_REFUSAL", missing_donors, pair_refusals, compatible_subsets }` and writes zero audio files. |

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
