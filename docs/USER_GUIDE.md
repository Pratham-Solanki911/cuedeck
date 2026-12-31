# CueDeck User Guide

This manual covers setup, live mixing, stem isolation, Cross-Deck Auto-Carve, broadcast metering, AI Set Architect exports, and keyboard shortcuts for **CueDeck v0.2.0**.

---

## Part 1: First 5 Minutes (Bedroom and Single-Jack Laptop Setup)

### 1.1 Importing Tracks and Opening the Quick Crate

CueDeck decodes `.wav`, `.mp3`, `.flac`, `.ogg`, and `.m4a` files natively using `symphonia` and resamples them to the active engine rate (`48 kHz` default) via `rubato`.

1. Switch to **Library** (<kbd>F1</kbd>) or click **+ Import Audio Files** (<kbd>Ctrl</kbd>+<kbd>O</kbd> on Windows/Linux, <kbd>Cmd</kbd>+<kbd>O</kbd> on macOS) or **+ Add Music Folder** in **Preferences / Library & Recording**.
2. During import, CueDeck computes `ITU-R BS.1770-4` Integrated Loudness (`LUFS`) with clamped auto-gain trim (`-14.0 LUFS` default target, `+9.0 dB` maximum boost), detects BPM (`75` to `175 BPM`) and the first downbeat sample, segments structural phrases (`Intro`, `Build`, `Drop`, `Breakdown`, `Outro`), and generates a 4-level GPU waveform pyramid.
3. In **Perform** (<kbd>F2</kbd>), press <kbd>Tab</kbd> to slide open the **Quick Crate** drawer at the bottom of the booth, select a track, and press <kbd>Shift</kbd>+<kbd>Left Arrow</kbd> to load the left deck or <kbd>Shift</kbd>+<kbd>Right Arrow</kbd> to load the right deck (or drag a file directly onto a deck).

### 1.2 Single-Jack 3.5 mm Split-Cue Mono Setup

If your laptop only has a single stereo `3.5 mm` headphone output and you want to pre-listen (PFL) on headphones while sending a master feed to speakers:

1. Plug a passive `3.5 mm` stereo-to-dual-mono TRS DJ splitter cable into your laptop audio jack. Connect the **Left** channel to your speakers and the **Right** channel to your headphones.
2. Press <kbd>Ctrl</kbd>+<kbd>,</kbd> (or click the gear button in the top rail) to open **Preferences**, stay on **Audio & Routing**, and enable **Split-Cue Mono (Master Left -3 dB / PFL Right)**.
3. Inside the DSP engine (`SplitCueMatrix`), CueDeck sums Master Left and Right to mono using the `-3.01 dB` pan law (`(L + R) / sqrt(2)`) on Physical Left and sums PFL Cue channels to mono at `-3.01 dB` on Physical Right.
4. Press <kbd>F</kbd> (Deck A) or <kbd>;</kbd> (Deck B) or click a channel's headphone **CUE** button to send that deck to your right-ear cue bus.

### 1.3 Audio Driver Modes

In **Preferences / Audio & Routing**, select your output device and backend mode:

- **WASAPI Shared (OS Mixer):** Shares the Windows audio mixer with other applications while running the Rust engine callback at `48 kHz`.
- **WASAPI Exclusive (Low Latency):** Claims direct hardware buffer ownership on Windows to bypass OS resampling and minimize round-trip jitter.
- **CoreAudio (macOS)** and **PipeWire / ALSA (Linux):** Automatically selected on macOS and Linux builds when hardware audio is active.
- **Null Clock (Offline):** Runs the real-time loop on an internal timer without opening a hardware audio device, useful for headless automation or testing.

### 1.4 Harmonic Mixing with Camelot Badges

Each deck header displays a Camelot key badge (for example, `8A` or `9A`), and the **Library** view includes a clickable 24-segment Camelot wheel. When tracks are loaded on both active decks, compatible harmonic intervals light up when the two keys match any of the four standard Camelot transitions:

- Same key (example: `8A` to `8A`)
- Plus one step around the wheel (example: `8A` to `9A`, `+1` energy lift)
- Minus one step around the wheel (example: `8A` to `7A`, `-1` energy drop)
- Relative major/minor switch (example: `8A` to `8B`)

Enabling **KEY** (Keylock, <kbd>Shift</kbd>+<kbd>D</kbd> or <kbd>Shift</kbd>+<kbd>L</kbd>) preserves musical pitch via `Signalsmith Stretch` when you adjust the tempo slider. Turning **KEY-** / **KEY+** shifts pitch by semitones and updates the displayed Camelot key accordingly.

### 1.5 Beatmatching: Sync vs. Manual Jog Platter

- **Beat Sync (<kbd>D</kbd> / <kbd>L</kbd>):** Single tap engages `Sync` to align tempo and beat phase to the Master deck. Double-tapping <kbd>D</kbd> or <kbd>L</kbd> within `300 ms` promotes that deck to **MST** (Master Clock). If a software change (such as `Sync` or track load) moves the target pitch away from your physical hardware slider, **Soft Takeover** locks the slider until you move it within `0.15%` of the software value.
- **Manual Jog Platter:**
  - **Outer rim (`>= 72%` radius) or `- BEND` / `+ BEND` buttons:** Applies temporary pitch bend without changing the stored tempo slider.
  - **Center platter (`< 72%` radius):** Engages direct vinyl scratch (`[-8.0x, +8.0x]` cubic Hermite interpolation) with a `180 ms` exponential inertia release when flicked in standard playback, or snaps back silently to the background timeline when **SLIP** mode is active.

### 1.6 On-Air Deck Lock

**On-Air Lock** (top rail **LOCK** toggle, enabled by default) prevents accidental track loads, pauses, or CUE jumps on any deck that is currently playing (`PLAYING_LATCHED`) with an audible weight above `5%` (`channelFader * crossfaderWeight > 0.05`). To intentionally stop or replace a live deck, hold <kbd>Shift</kbd> while pressing Play, CUE, or loading a track. MCP clients cannot bypass On-Air Lock.

---

## Part 2: Live Performance and Stem Mixing

### 2.1 CDJ Cue and Play Interlock State Machine

CueDeck implements standard club CDJ transport logic (`RtDeck` in `crates/opendj-engine/src/deck.rs`):

| Current State | Action | Resulting State and Audio Behavior |
|---|---|---|
| `STOPPED_AT_CUE` | Hold **CUE** (<kbd>S</kbd> or <kbd>K</kbd>) | Enters `CUE_PREVIEW_HOLD` and plays from `cue_sample` while held. |
| `CUE_PREVIEW_HOLD` | Release **CUE** | Crossfades with a `2 ms` de-click ramp back to `cue_sample` and stops (`STOPPED_AT_CUE`). |
| `CUE_PREVIEW_HOLD` | Tap **PLAY** (<kbd>A</kbd> or <kbd>J</kbd>) while holding **CUE** | Latches into `PLAYING_LATCHED`. Releasing **CUE** afterward keeps the track playing. |
| `PAUSED_AWAY` | Tap **CUE** | Snaps to the nearest grid beat (within `+-50 ms` if Quantize is on) and stores the new `cue_sample`. |
| `PLAYING_LATCHED` | Hold <kbd>Shift</kbd> + **CUE** | **Stutter Cue:** Re-triggers immediately from `cue_sample` with a `2 ms` equal-power overlap and zero mute gap. |
| Any non-locked state | Hold <kbd>Alt</kbd> + **CUE** | **CUP (Cue + Play):** Jumps to `cue_sample` (`CUP_ARMED`) and launches into `PLAYING_LATCHED` on release. |
| `PLAYING_LATCHED` | Tap **PLAY** (Vinyl mode ON) | Decelerates smoothly over `450 ms` (`VINYL_BRAKING`) to pause; tapping **PLAY** mid-brake spins back up over `180 ms`. |

### 2.2 Auto-Loops, Loop Scaling, Slip Mode, and Censor

- **Auto-Loop (`4` button, or <kbd>T</kbd> / <kbd>Y</kbd>):** Engages a `4-beat` loop snapped to the beatgrid when Quantize (`Q`) is armed, or at the live playhead (`10 ms` minimum loop floor).
- **Loop Halve and Double (`1/2` and `2x`, or <kbd>Z</kbd>/<kbd>X</kbd> and <kbd>M</kbd>/<kbd>,</kbd>):** Divides or multiplies the active loop length by `2` down to `1/32` beat and up to `64` beats. Clicking **IN** or **OUT** lets you manually set or adjust boundaries.
- **Beatjump (`<` / `>`, or <kbd>C</kbd>/<kbd>V</kbd> and <kbd>.</kbd>/<kbd>/</kbd>):** Jumps `4` beats backward or forward using a `2 ms` de-click crossfade.
- **Slip Mode (`SLIP`, or <kbd>Shift</kbd>+<kbd>F</kbd> / <kbd>Shift</kbd>+<kbd>;</kbd>):** Keeps a secondary Signal Vermilion virtual playhead advancing at `1.0x` tempo during scratches, loop rolls, or reverse cues, then jumps back to the slipped position with a `4 ms` de-click ramp on release.
- **Censor / Slip-Reverse (`CENSOR` button, or hold <kbd>Alt</kbd>+<kbd>R</kbd> / <kbd>Alt</kbd>+<kbd>U</kbd>):** Reverses playback at `-1.0x` while held while tracking forward time silently underneath, snapping back in phase on release.

### 2.3 Real-Time 4-Stem Isolator Pads and Discrete Neural Cache

Each deck exposes four real-time stem channels under the **Stems** pad tab:

- **D: Drums** (<kbd>Q</kbd> / <kbd>U</kbd>)
- **B: Bass** (<kbd>W</kbd> / <kbd>I</kbd>)
- **V: Vocals** (<kbd>E</kbd> / <kbd>O</kbd>)
- **O: Other** (<kbd>R</kbd> / <kbd>P</kbd>)

Click **M** (or press the stem key) to mute a stem, or click **S** (or press <kbd>Shift</kbd> plus the stem key on `W/E/R/U/I/O/P`) to solo that stem and mute the other three. When all four stem gains are at `1.0`, `RtStemIsolator` bypasses processing for bit-exact `0.0 dB` transparency.

For offline neural stem separation, open **Preferences / Library & Recording** to import 4 discrete `Demucs` `.wav` stem files (`+ Import 4 Discrete Stems`) or run `demucs` CLI separation into `userData/stem-cache/<trackId>` (`Separate Deck A (Demucs)`) alongside the zero-latency real-time DSP isolator.

### 2.4 Beat-Synced 3/16 Dotted Dub Echo and Cross-Deck Auto-Carve

Turn the **ECHO** knob on Channel A or B (or C/D in `4D` mode) to feed audio into `DubEchoDelay`, a pre-allocated stereo ping-pong delay locked to a `3/16` dotted-eighth note (`0.75 * 60 / BPM` seconds). The feedback loop passes through a `260 Hz` high-pass filter, a `4.2 kHz` low-pass filter, and soft `tanh` saturation so echo tails decay warmly without muddying sub-bass.

When overlapping two tracks with active vocals or sub-bass, enable **Cross-Deck Auto-Carve** (via the AI Co-Pilot Palette or `set_ai_auto_carve`). `CrossDeckAutoCarver` passes solo playback untouched (`0.0 dB`), and when two or more decks collide, carves competing decks at `1850 Hz` (`-4.5 dB` default Mid vocal pocket) and `< 145 Hz` (`-4.0 dB` default sub-bass shelf) with `10 ms` attack and `150 ms` release.

### 2.5 Four-Deck Layout (`2D | 4D`), Instant Doubles, and Live WAV Recording

- **2D / 4D Switch (<kbd>Shift</kbd>+<kbd>F2</kbd>):** Expands the center mixer from 2 channels (`280 px`) to 4 channels (`368 px`) covering Decks A, B, C, and D. Use <kbd>G</kbd> to toggle left deck focus (`A` or `C`) and <kbd>H</kbd> to toggle right deck focus (`B` or `D`).
- **Instant Doubles (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>Left</kbd>/<kbd>Right</kbd>, or <kbd>Shift</kbd>+<kbd>G</kbd> / <kbd>Shift</kbd>+<kbd>H</kbd>):** Clones the loaded track, exact fractional sample playhead, transport state, active loop, hot cues, and tempo settings onto the target deck inside the same audio callback tick (`0-sample` phase delta).
- **Live Mix Recording (`REC` button or <kbd>Ctrl</kbd>/<kbd>Cmd</kbd>+<kbd>R</kbd>):** Streams the post-limiter master bus through a `131,072`-frame lock-free `rtrb` ring (`2.73 s` at `48 kHz`) onto a dedicated writer thread that outputs a standard `16-bit PCM` stereo `.wav` file in your configured **Recordings Folder**.

---

## Part 3: Mastering Scopes, EQ Crossovers, and Arrange Timeline

### 3.1 Master and Metering Drawer (`F4`)

Press <kbd>F4</kbd> or click the live LUFS readout in the top-right rail to open **Master & Metering**:

1. **ITU-R BS.1770-4 Loudness Bank:** Reports **Integrated**, **Short-Term (`3.0 s`)**, and **Momentary (`400 ms`)** loudness in `LUFS`, **Loudness Range (`LRA`)** in `LU`, and `4x` oversampled **True-Peak Ceiling** in `dBTP`. Target `-14.0 LUFS` with peaks below `-1.0 dBTP` for streaming exports.
2. **64-Band FFT Spectrum (`20 Hz` to `20 kHz`):** Driven by a `2048-point` Hann-windowed radix-2 FFT. Toggle between `4.5 dB/octave` and `3.0 dB/octave` tilt weighting, **Peak** hold contour, and the **60 Hz** sub-bass mono reference band.
3. **Lissajous Vectorscope and Phase Correlation:** Displays `128` recent `[L, R]` pairs rotated onto `+45 deg` Left, `-45 deg` Right, `+M` (Mid), and `S` (Side) axes alongside a live Pearson phase correlation bar (`+1.0` pure mono, `0.0` wide stereo, `-1.0` phase inversion). Keep sub-bass blends positive (`> +0.3`) to prevent bass cancellation on club mono subwoofers.
4. **LR4 `24 dB/octave` Crossover Tuning:** Adjust **Low/Mid** (default `250 Hz`, range `60 Hz` to `800 Hz`) and **Mid/High** (default `2500 Hz`) in real time. Both splits use cascaded Butterworth filters with a 2nd-order all-pass phase compensator on the Low branch to keep unity sum within `+-0.005 dB`.

### 3.2 Multi-Track AI Set Architect and Offline Exports in Arrange (`F3`)

Press <kbd>F3</kbd> to switch to **Arrange**, a bar-snapped timeline editor (`8`, `16`, or `32` bars overlap) for designing single transitions or full multi-track sets between an outgoing track (`OUT A`) and incoming track (`IN B`):

1. Click **AI Architect Crate Mix** to order `2` to `12` library tracks for harmonic compatibility and minimum vocal collision, inspect transitions in the **AI Set Queue** strip, and load synthesized multi-lane Stem, EQ, and Dub Echo transitions automatically.
2. Or select a preset curve (**Bass Swap**, **Equal Power**, **Dub Wash Out**, or **Smooth Blend**) and drag breakpoints directly on the fader and `Low EQ` automation lanes.
3. Press <kbd>Space</kbd> to audition the transition live and watch the **Dry-Run Summed Peak** readout (`-0.57 dBTP` clip-safe indicator) and **Summed Mixdown** preview polygon.
4. Click **Stage to Perform Ghost (F2)** to send the curve to the live **Perform** booth, **Export Mix (.wav)** to render an offline `16-bit PCM` stereo WAV transition file, or **Export .CUE** (when an AI Set plan is active) to save a `.cue` chapter tracklist alongside your mix.

---

## Part 4: Complete QWERTY Keyboard Shortcut Reference

Single-key deck bindings automatically suspend whenever any text input, search field, or modal input has focus (`isEditableFocusTarget`). **Emergency Hardware Panic (<kbd>Shift</kbd>+<kbd>Esc</kbd>)** remains active globally at all times.

### Global, Workspaces, and Drawers

| Shortcut | Action |
|---|---|
| <kbd>F1</kbd> | Open **Library** view |
| <kbd>F2</kbd> | Open **Perform** booth |
| <kbd>Shift</kbd>+<kbd>F2</kbd> | Toggle `2D` / `4D` deck layout |
| <kbd>F3</kbd> | Open **Arrange** transition timeline |
| <kbd>F4</kbd> | Toggle **Master & Metering** drawer |
| <kbd>F5</kbd> | Open **Preferences** on **AI & MCP Bridge** tab |
| <kbd>Ctrl</kbd>/<kbd>Cmd</kbd>+<kbd>,</kbd> | Open **Preferences** |
| <kbd>Tab</kbd> | Toggle **Quick Crate** drawer (in **Perform**) |
| <kbd>Ctrl</kbd>/<kbd>Cmd</kbd>+<kbd>F</kbd> | Focus Crate search input |
| <kbd>Ctrl</kbd>/<kbd>Cmd</kbd>+<kbd>O</kbd> | Import audio files dialog |
| <kbd>Ctrl</kbd>/<kbd>Cmd</kbd>+<kbd>R</kbd> | Start or stop live `16-bit PCM` WAV recording |
| <kbd>\\</kbd> or <kbd>Ctrl</kbd>/<kbd>Cmd</kbd>+<kbd>K</kbd> | Open **AI Co-Pilot Palette** |
| <kbd>Shift</kbd>+<kbd>Q</kbd> | Toggle Global Beat **Quantize** (`Q`) |
| <kbd>=</kbd> / <kbd>-</kbd> | Focal-anchored waveform zoom in / out |
| <kbd>Enter</kbd> | Approve currently `STAGED` Ghost-Fader transition |
| <kbd>Esc</kbd> | Close active popover/modal/drawer or abort staged Ghost transition |
| <kbd>Shift</kbd>+<kbd>Esc</kbd> | **Emergency Hardware Panic** (clears all AI automation and restores human lanes) |
| <kbd>Space</kbd> | Unbound in **Perform** (safety); Play/Pause audition in **Arrange** |
| <kbd>Shift</kbd>+<kbd>Left</kbd> / <kbd>Shift</kbd>+<kbd>Right</kbd> | Load selected crate track onto active left / right deck |
| <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>Left</kbd> / <kbd>Right</kbd> | Sample-exact **Instant Doubles** across active left / right decks |
| <kbd>Alt</kbd>+<kbd>W</kbd> | Drop elastic warp anchor on active left deck |

### Left Deck Matrix (Deck A, or Deck C when focused)

| Key | Primary Action | With <kbd>Shift</kbd> or <kbd>Alt</kbd> |
|---|---|---|
| <kbd>A</kbd> | Play / Pause | <kbd>Shift</kbd>+<kbd>A</kbd>: Override On-Air Lock (when playing) or toggle Vinyl Mode (when paused) |
| <kbd>S</kbd> | CUE (hold to preview; tap when paused to set Cue) | <kbd>Shift</kbd>+<kbd>S</kbd>: Stutter Cue / <kbd>Alt</kbd>+<kbd>S</kbd>: CUP |
| <kbd>D</kbd> | Sync (double-tap within `300 ms` sets Master Deck) | <kbd>Shift</kbd>+<kbd>D</kbd>: Toggle Keylock |
| <kbd>F</kbd> | Toggle PFL Headphone Cue | <kbd>Shift</kbd>+<kbd>F</kbd>: Toggle Slip Mode |
| <kbd>1</kbd>, <kbd>2</kbd>, <kbd>3</kbd>, <kbd>4</kbd> | Set or jump to Hot Cue `1` to `4` | <kbd>Shift</kbd>+<kbd>1</kbd>–<kbd>4</kbd>: Clear Hot Cue slot |
| <kbd>Q</kbd>, <kbd>W</kbd>, <kbd>E</kbd>, <kbd>R</kbd> | Toggle Stem Mute: Drums (`Q`), Bass (`W`), Vocals (`E`), Other (`R`) | <kbd>Shift</kbd>+<kbd>W</kbd>/<kbd>E</kbd>/<kbd>R</kbd>: Solo stem / <kbd>Alt</kbd>+<kbd>R</kbd>: Momentary Censor (`-1.0x`) |
| <kbd>T</kbd> | Toggle `4-beat` Auto-Loop | <kbd>Shift</kbd>+<kbd>T</kbd>: Toggle Saved Loop Auto-Engage |
| <kbd>Z</kbd> / <kbd>X</kbd> | Halve (`1/2`) / Double (`2x`) active loop | <kbd>Shift</kbd>+<kbd>Z</kbd>/<kbd>X</kbd>: Beatjump `-4` / `+4` beats |
| <kbd>C</kbd> / <kbd>V</kbd> | Beatjump `-4` / `+4` beats | <kbd>Shift</kbd>+<kbd>C</kbd>/<kbd>V</kbd>: Tempo `-0.5%` / `+0.5%` |
| <kbd>G</kbd> | Toggle left focus between Deck `A` and Deck `C` | <kbd>Shift</kbd>+<kbd>G</kbd>: Instant Doubles `A` to `C` |

### Right Deck Matrix (Deck B, or Deck D when focused)

| Key | Primary Action | With <kbd>Shift</kbd> or <kbd>Alt</kbd> |
|---|---|---|
| <kbd>J</kbd> | Play / Pause | <kbd>Shift</kbd>+<kbd>J</kbd>: Override On-Air Lock (when playing) or toggle Vinyl Mode (when paused) |
| <kbd>K</kbd> | CUE (hold to preview; tap when paused to set Cue) | <kbd>Shift</kbd>+<kbd>K</kbd>: Stutter Cue / <kbd>Alt</kbd>+<kbd>K</kbd>: CUP |
| <kbd>L</kbd> | Sync (double-tap within `300 ms` sets Master Deck) | <kbd>Shift</kbd>+<kbd>L</kbd>: Toggle Keylock |
| <kbd>;</kbd> | Toggle PFL Headphone Cue | <kbd>Shift</kbd>+<kbd>;</kbd>: Toggle Slip Mode |
| <kbd>7</kbd>, <kbd>8</kbd>, <kbd>9</kbd>, <kbd>0</kbd> | Set or jump to Hot Cue `1` to `4` | <kbd>Shift</kbd>+<kbd>7</kbd>/<kbd>8</kbd>/<kbd>9</kbd>/<kbd>0</kbd>: Clear Hot Cue slot |
| <kbd>U</kbd>, <kbd>I</kbd>, <kbd>O</kbd>, <kbd>P</kbd> | Toggle Stem Mute: Drums (`U`), Bass (`I`), Vocals (`O`), Other (`P`) | <kbd>Shift</kbd>+<kbd>U</kbd>/<kbd>I</kbd>/<kbd>O</kbd>/<kbd>P</kbd>: Solo stem / <kbd>Alt</kbd>+<kbd>U</kbd>: Momentary Censor (`-1.0x`) |
| <kbd>Y</kbd> | Toggle `4-beat` Auto-Loop | <kbd>Shift</kbd>+<kbd>Y</kbd>: Toggle Saved Loop Auto-Engage |
| <kbd>M</kbd> / <kbd>,</kbd> | Halve (`1/2`) / Double (`2x`) active loop | <kbd>Shift</kbd>+<kbd>M</kbd>/<kbd>,</kbd>: Beatjump `-4` / `+4` beats |
| <kbd>.</kbd> / <kbd>/</kbd> | Beatjump `-4` / `+4` beats | <kbd>Shift</kbd>+<kbd>.</kbd>/<kbd>/</kbd>: Tempo `-0.5%` / `+0.5%` |
| <kbd>H</kbd> | Toggle right focus between Deck `B` and Deck `D` | <kbd>Shift</kbd>+<kbd>H</kbd>: Instant Doubles `B` to `D` |
