// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::mpsc;

use napi::bindgen_prelude::{AsyncTask, Float32Array, Float64Array, Result as NapiResult, Task, Uint16Array};
use napi::{Env, Error as NapiError, Status};
use napi_derive::napi;
use opendj_dsp::automation::DeckIndex;
use opendj_engine::commands::{AudioBackendMode, RtCommand};
use opendj_engine::track::{TrackDecodeError, TrackLoadOutput};
use opendj_engine::{EngineConfig, OpenDjEngineHandle};

#[napi(object)]
pub struct JsEngineConfig {
    pub sample_rate: Option<u32>,
    pub buffer_frames: Option<u32>,
    pub prefer_hardware_audio: Option<bool>,
    pub require_explicit_approve: Option<bool>,
}

#[napi(object)]
pub struct JsAudioDeviceInfo {
    pub name: String,
    pub is_default: bool,
    pub min_sample_rate: u32,
    pub max_sample_rate: u32,
    pub channels: u32,
}

#[napi(object)]
pub struct JsTrackMetadata {
    pub track_id: f64,
    pub file_path: String,
    pub title: String,
    pub artist: String,
    pub sample_rate: u32,
    pub original_sample_rate: u32,
    pub total_frames: f64,
    pub duration_sec: f64,
    pub original_bpm: f64,
    pub first_beat_sample: f64,
    pub integrated_lufs: f64,
    pub autogain_trim_db: f64,
    pub sample_peak_dbfs: f64,
}

#[napi(object)]
pub struct JsWaveformMipmapLevel {
    pub level: u32,
    pub samples_per_texel: u32,
    pub texel_count: u32,
    /// Contiguous `[min_amp, max_amp, low_rms, mid_rms, high_rms, peak_env]` (`6 * texel_count` `f32`s).
    #[napi(js_name = "packedF32")]
    pub packed_f32: Float32Array,
    /// Contiguous `RGBA16F` half-float texel buffer (`4 * texel_count` `u16`s).
    #[napi(js_name = "rgba16fSpectral")]
    pub rgba16f_spectral: Uint16Array,
}

#[napi(object)]
pub struct JsPhraseSegment {
    pub label: String,
    pub start_sample: f64,
    pub end_sample: f64,
}

#[napi(object)]
pub struct JsMasterVisualAnalysis {
    pub phase_correlation: f64,
    pub spectrum_db: Float32Array,
    pub vectorscope_pairs: Float32Array,
}

#[napi(object)]
pub struct JsRecordingSummary {
    pub file_path: String,
    pub sample_rate: u32,
    pub total_frames: f64,
    pub duration_sec: f64,
    pub data_bytes: u32,
}

#[napi(object)]
pub struct JsLoadedTrack {
    pub metadata: JsTrackMetadata,
    pub mipmaps: Vec<JsWaveformMipmapLevel>,
    pub detected_bpm: f64,
    pub first_beat_sample: f64,
    pub beatgrid_confidence: f64,
    pub phrases: Vec<JsPhraseSegment>,
}

pub struct LoadTrackTask {
    rx: mpsc::Receiver<std::result::Result<TrackLoadOutput, TrackDecodeError>>,
}

#[napi]
impl Task for LoadTrackTask {
    type Output = TrackLoadOutput;
    type JsValue = JsLoadedTrack;

    fn compute(&mut self) -> NapiResult<Self::Output> {
        let res = self
            .rx
            .recv()
            .map_err(|_| NapiError::new(Status::GenericFailure, "Thread 2 decode channel closed"))?;
        res.map_err(|e| NapiError::new(Status::GenericFailure, e.to_string()))
    }

    fn resolve(&mut self, _env: Env, output: Self::Output) -> NapiResult<Self::JsValue> {
        let m = output.metadata;
        let pyr = output.waveform;
        let mipmaps = pyr
            .levels
            .into_iter()
            .map(|lvl| JsWaveformMipmapLevel {
                level: lvl.level as u32,
                samples_per_texel: lvl.samples_per_texel,
                texel_count: lvl.texel_count as u32,
                packed_f32: Float32Array::new(lvl.packed_f32),
                rgba16f_spectral: Uint16Array::new(lvl.rgba16f_spectral),
            })
            .collect();

        let phrases = pyr
            .phrases
            .into_iter()
            .map(|p| JsPhraseSegment {
                label: p.label,
                start_sample: p.start_sample as f64,
                end_sample: p.end_sample as f64,
            })
            .collect();

        Ok(JsLoadedTrack {
            metadata: JsTrackMetadata {
                track_id: m.track_id as f64,
                file_path: m.file_path,
                title: m.title,
                artist: m.artist,
                sample_rate: m.sample_rate,
                original_sample_rate: m.original_sample_rate,
                total_frames: m.total_frames as f64,
                duration_sec: m.duration_sec,
                original_bpm: m.original_bpm as f64,
                first_beat_sample: m.first_beat_sample as f64,
                integrated_lufs: m.integrated_lufs as f64,
                autogain_trim_db: m.autogain_trim_db as f64,
                sample_peak_dbfs: m.sample_peak_dbfs as f64,
            },
            mipmaps,
            detected_bpm: pyr.beatgrid.bpm as f64,
            first_beat_sample: pyr.beatgrid.first_beat_sample as f64,
            beatgrid_confidence: pyr.beatgrid.confidence as f64,
            phrases,
        })
    }
}

/// Packed flat telemetry stride constants for zero-GC 120 FPS UI WebGPU render loops:
/// Header: 16 `f64` slots (`0..16`), followed by 4 decks x 20 `f64` slots (`16..96`, total `96` `f64`s).
pub const TELEMETRY_BUFFER_LEN: usize = 96;

#[napi]
pub struct OpenDjEngine {
    inner: OpenDjEngineHandle,
}

#[napi]
impl OpenDjEngine {
    #[napi(constructor)]
    pub fn new(config: Option<JsEngineConfig>) -> Self {
        let defaults = EngineConfig::default();
        let cfg = match config {
            Some(c) => EngineConfig {
                sample_rate: c.sample_rate.unwrap_or(defaults.sample_rate),
                buffer_frames: c.buffer_frames.unwrap_or(defaults.buffer_frames),
                prefer_hardware_audio: c
                    .prefer_hardware_audio
                    .unwrap_or(defaults.prefer_hardware_audio),
                require_explicit_approve: c
                    .require_explicit_approve
                    .unwrap_or(defaults.require_explicit_approve),
            },
            None => defaults,
        };
        Self {
            inner: OpenDjEngineHandle::new(cfg),
        }
    }

    #[napi]
    pub fn list_audio_devices(&self) -> Vec<JsAudioDeviceInfo> {
        Self::enumerate_audio_devices()
    }

    #[napi(js_name = "enumerateAudioDevices")]
    pub fn enumerate_audio_devices() -> Vec<JsAudioDeviceInfo> {
        OpenDjEngineHandle::list_audio_devices()
            .into_iter()
            .map(|d| JsAudioDeviceInfo {
                name: d.name,
                is_default: d.is_default,
                min_sample_rate: d.min_sample_rate,
                max_sample_rate: d.max_sample_rate,
                channels: d.channels as u32,
            })
            .collect()
    }

    /// Asynchronously decodes an audio file on Thread 2 (`symphonia` + `rubato` + BS.1770-4 LUFS +
    /// 4-level WebGPU mipmaps), hands the pre-allocated PCM buffer to Thread 1 via `rtrb`, and
    /// returns track metadata + `Float32Array` / `Uint16Array` mipmap buffers.
    #[napi]
    pub fn load_track(
        &self,
        deck_id: String,
        file_path: String,
        shift_override: Option<bool>,
    ) -> NapiResult<AsyncTask<LoadTrackTask>> {
        let deck = DeckIndex::parse_str(&deck_id).ok_or_else(|| {
            NapiError::new(
                Status::InvalidArg,
                format!("Invalid deckId '{deck_id}' (expected 'A', 'B', 'C', 'D', or 'deck_a'..'deck_d')"),
            )
        })?;
        let rx = self
            .inner
            .request_load_track(deck, file_path, shift_override.unwrap_or(false))
            .map_err(|e| NapiError::new(Status::GenericFailure, e.to_string()))?;
        Ok(AsyncTask::new(LoadTrackTask { rx }))
    }

    /// Dispatches a real-time engine command (accepts either a structured JS object or JSON string).
    #[napi]
    pub fn dispatch_command(&mut self, cmd: serde_json::Value) -> NapiResult<()> {
        let parsed: RtCommand = if let Some(s) = cmd.as_str() {
            serde_json::from_str(s)
                .map_err(|e| NapiError::new(Status::InvalidArg, format!("Invalid command JSON: {e}")))?
        } else {
            serde_json::from_value(cmd)
                .map_err(|e| NapiError::new(Status::InvalidArg, format!("Invalid command object: {e}")))?
        };
        self.inner
            .dispatch_command(parsed)
            .map_err(|e| NapiError::new(Status::GenericFailure, e.to_string()))
    }

    /// Validates and stages a Beat-Quantized `ScheduledTransaction` Ghost-Fader curve.
    /// Does NOT auto-arm when `require_explicit_approve` is `true` (default).
    #[napi]
    pub fn stage_transaction(&mut self, tx_input: serde_json::Value) -> NapiResult<serde_json::Value> {
        let rec = if let Some(s) = tx_input.as_str() {
            self.inner
                .stage_transaction_json(s)
                .map_err(|e| NapiError::new(Status::InvalidArg, e.to_string()))?
        } else {
            let tx = serde_json::from_value(tx_input)
                .map_err(|e| NapiError::new(Status::InvalidArg, e.to_string()))?;
            self.inner
                .stage_transaction(tx)
                .map_err(|e| NapiError::new(Status::InvalidArg, e.to_string()))?
        };
        serde_json::to_value(rec)
            .map_err(|e| NapiError::new(Status::GenericFailure, e.to_string()))
    }

    /// Explicitly approves a `STAGED` Ghost-Fader transaction, pushing its fixed `AutomationBlock` to Thread 1.
    #[napi]
    pub fn approve_transaction(&mut self, tx_id: String) -> NapiResult<()> {
        self.inner
            .approve_transaction(&tx_id)
            .map_err(|e| NapiError::new(Status::InvalidArg, e.to_string()))
    }

    /// Aborts a `STAGED` or `ARMED` Ghost-Fader transaction atomically.
    #[napi]
    pub fn abort_transaction(&mut self, tx_id: String) -> NapiResult<()> {
        self.inner
            .abort_transaction(&tx_id)
            .map_err(|e| NapiError::new(Status::InvalidArg, e.to_string()))
    }

    /// Unlocks or locks live AI auto-arming (`control_live_transport_and_mixer` in View 5; default locked).
    #[napi]
    pub fn set_require_explicit_approve(&mut self, require_approve: bool) {
        self.inner.set_require_explicit_approve(require_approve);
    }

    /// Switches live audio backend (`"wasapi_exclusive"`, `"wasapi_shared"`, or `"null_clock"`),
    /// returning the truthful active backend mode string.
    #[napi]
    pub fn set_audio_backend_mode(&mut self, mode: String) -> NapiResult<String> {
        let parsed = match mode.trim().to_ascii_lowercase().as_str() {
            "wasapi_exclusive" | "wasapi exclusive" | "exclusive" => {
                AudioBackendMode::WasapiExclusive
            }
            "wasapi_shared" | "wasapi shared" | "shared" => AudioBackendMode::WasapiShared,
            "core_audio" => AudioBackendMode::CoreAudio,
            "pipe_wire_alsa" => AudioBackendMode::PipeWireAlsa,
            "null_clock" | "null" => AudioBackendMode::NullClock,
            _ => {
                return Err(NapiError::new(
                    Status::InvalidArg,
                    format!("Unsupported audio backend mode '{mode}'"),
                ));
            }
        };
        let active = self.inner.set_audio_backend_mode(parsed);
        let label = match active {
            AudioBackendMode::WasapiExclusive => "wasapi_exclusive",
            AudioBackendMode::WasapiShared => "wasapi_shared",
            AudioBackendMode::CoreAudio => "core_audio",
            AudioBackendMode::PipeWireAlsa => "pipe_wire_alsa",
            AudioBackendMode::NullClock => "null_clock",
        };
        Ok(label.to_string())
    }

    /// Computes live 2048-pt FFT 64-band log spectrum, Pearson stereo phase correlation, and 128-pair Lissajous vectorscope.
    #[napi]
    pub fn poll_visual_analysis(&mut self) -> JsMasterVisualAnalysis {
        let vis = self.inner.poll_visual_analysis();
        JsMasterVisualAnalysis {
            phase_correlation: vis.phase_correlation,
            spectrum_db: Float32Array::new(vis.spectrum_db),
            vectorscope_pairs: Float32Array::new(vis.vectorscope_pairs),
        }
    }

    /// Starts lock-free 16-bit PCM WAV recording of the master summing bus.
    #[napi]
    pub fn start_recording(&mut self, file_path: String) -> NapiResult<()> {
        self.inner
            .start_recording(file_path)
            .map_err(|e| NapiError::new(Status::GenericFailure, e))
    }

    /// Stops WAV recording, finalizes RIFF header byte sizes, and returns recording summary.
    #[napi]
    pub fn stop_recording(&mut self) -> NapiResult<JsRecordingSummary> {
        let s = self
            .inner
            .stop_recording()
            .map_err(|e| NapiError::new(Status::GenericFailure, e))?;
        Ok(JsRecordingSummary {
            file_path: s.file_path,
            sample_rate: s.sample_rate,
            total_frames: s.total_frames as f64,
            duration_sec: s.duration_sec,
            data_bytes: s.data_bytes,
        })
    }

    #[napi(getter)]
    pub fn is_recording(&self) -> bool {
        self.inner.is_recording()
    }

    #[napi(getter)]
    pub fn recorded_seconds(&self) -> f64 {
        self.inner.recorded_seconds()
    }

    /// Zero-GC packed `Float64Array` (`96` `f64`s) for 120 FPS WebGPU waveform & meter rendering.
    #[napi]
    pub fn poll_telemetry_buffer(&mut self) -> Float64Array {
        let snap = self.inner.poll_telemetry();
        let (p50_us, p99_us, max_us) = self
            .inner
            .shared_atomics()
            .compute_latency_percentiles();

        let mut buf = vec![0.0_f64; TELEMETRY_BUFFER_LEN];
        buf[0] = snap.sample_clock as f64;
        buf[1] = snap.sample_rate as f64;
        buf[2] = snap.buffer_frames as f64;
        buf[3] = snap.callbacks_executed as f64;
        buf[4] = snap.xruns as f64;
        buf[5] = p50_us as f64;
        buf[6] = p99_us as f64;
        buf[7] = max_us as f64;
        buf[8] = snap.master_bpm as f64;
        buf[9] = snap.master_peak_dbfs as f64;
        buf[10] = snap.master_rms_dbfs as f64;
        buf[11] = snap.master_momentary_lufs as f64;
        buf[12] = snap.master_short_term_lufs as f64;
        buf[13] = snap.master_true_peak_dbtp as f64;
        buf[14] = snap.crossfader.position as f64;
        buf[15] = if snap.manual_override_active { 1.0 } else { 0.0 };

        for d in 0..4 {
            let base = 16 + d * 20;
            let dk = &snap.decks[d];
            buf[base] = if dk.loaded { 1.0 } else { 0.0 };
            buf[base + 1] = dk.transport as u8 as f64;
            buf[base + 2] = dk.playhead_sample;
            buf[base + 3] = dk.virtual_bg_playhead_sample;
            buf[base + 4] = dk.position_sec;
            buf[base + 5] = dk.remaining_sec;
            buf[base + 6] = dk.original_bpm as f64;
            buf[base + 7] = dk.effective_bpm as f64;
            buf[base + 8] = dk.pitch_ratio;
            buf[base + 9] = dk.phase_offset_ms as f64;
            buf[base + 10] = dk.beat_pos;
            buf[base + 11] = dk.bar as f64;
            buf[base + 12] = dk.channel_fader as f64;
            buf[base + 13] = dk.audible_weight as f64;
            buf[base + 14] = if dk.on_air_locked { 1.0 } else { 0.0 };
            buf[base + 15] = dk.pitch_pickup_delta as f64;
            buf[base + 16] = dk.fader_pickup_delta as f64;
            buf[base + 17] = dk.peak_dbfs as f64;
            buf[base + 18] = dk.rms_dbfs as f64;
            buf[base + 19] = dk.track_end_warning as u8 as f64;
        }

        Float64Array::new(buf)
    }

    /// Full structured telemetry & Ghost-Fader transaction snapshot for UI state & MCP inspection.
    #[napi]
    pub fn get_snapshot(&mut self) -> NapiResult<serde_json::Value> {
        let events = self.inner.drain_events();
        let snap = self.inner.poll_telemetry();
        let (p50_us, p99_us, max_us) = self
            .inner
            .shared_atomics()
            .compute_latency_percentiles();
        let txs = self.inner.staged_transactions().to_vec();
        let vis = self.inner.poll_visual_analysis();

        Ok(serde_json::json!({
            "telemetry": snap,
            "latency_us": {
                "p50_us": p50_us,
                "p99_us": p99_us,
                "max_us": max_us,
            },
            "ghost_transactions": txs,
            "recent_events": events,
            "visual": {
                "phase_correlation": vis.phase_correlation,
                "spectrum_db": vis.spectrum_db,
                "vectorscope_pairs": vis.vectorscope_pairs,
            },
            "recording": {
                "is_recording": self.inner.is_recording(),
                "recorded_seconds": self.inner.recorded_seconds(),
            },
        }))
    }
}
