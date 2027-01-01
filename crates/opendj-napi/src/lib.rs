// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::mpsc;

use napi::bindgen_prelude::{AsyncTask, Float32Array, Float64Array, Result as NapiResult, Task, Uint16Array};
use napi::{Env, Error as NapiError, Status};
use napi_derive::napi;
use opendj_dsp::automation::DeckIndex;
use opendj_engine::choreography::{CustomKeyframe, CustomLaneEnvelope, PreRenderedMasker};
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
pub struct JsBarAcousticPoint {
    pub bar_index: u32,
    pub start_sample: f64,
    pub end_sample: f64,
    pub rms_db: f64,
    pub sub_bass_energy: f64,
    pub vocal_presence: f64,
    pub percussive_energy: f64,
}

#[napi(object)]
pub struct JsCustomKeyframe {
    pub beat_offset: f64,
    pub value: f64,
    pub curve: Option<String>,
}

#[napi(object)]
pub struct JsCustomLaneEnvelope {
    pub deck: String,
    pub target: String,
    pub keyframes: Vec<JsCustomKeyframe>,
}

#[napi(object)]
pub struct JsTransitionAnalysis {
    pub from_deck: String,
    pub to_deck: String,
    pub vocal_clash_score: f64,
    pub vocal_clash_bars: Vec<u32>,
    pub bass_clash_score: f64,
    pub recommended_out_bar: u32,
    pub recommended_in_bar: u32,
    pub recommended_key_shift_semitones: i32,
    pub tempo_delta_bpm: f64,
    pub recommend_auto_carve: bool,
    pub rationale: String,
    pub choreography_lanes: Vec<JsCustomLaneEnvelope>,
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
    pub acoustic_bars: Vec<JsBarAcousticPoint>,
    pub optimal_mix_in_bar: u32,
    pub optimal_mix_out_bar: u32,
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

        let acoustic_bars = pyr
            .acoustic_bars
            .into_iter()
            .map(|b| JsBarAcousticPoint {
                bar_index: b.bar_index,
                start_sample: b.start_sample as f64,
                end_sample: b.end_sample as f64,
                rms_db: b.rms_db as f64,
                sub_bass_energy: b.sub_bass_energy as f64,
                vocal_presence: b.vocal_presence as f64,
                percussive_energy: b.percussive_energy as f64,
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
            acoustic_bars,
            optimal_mix_in_bar: pyr.optimal_mix_in_bar,
            optimal_mix_out_bar: pyr.optimal_mix_out_bar,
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

    /// Asynchronously decodes a region overdub stem off the RT thread with 15 ms cosine edge fades
    /// and attaches it cleanly to a deck slot (`0..3`) for sub-sample phase-locked playback.
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn load_deck_overdub(
        &mut self,
        deck_id: String,
        slot: u32,
        file_path: String,
        start_sec: f64,
        gain: Option<f64>,
        label: Option<String>,
        instrument: Option<String>,
    ) -> NapiResult<()> {
        let deck = DeckIndex::parse_str(&deck_id).ok_or_else(|| {
            NapiError::new(
                Status::InvalidArg,
                format!("Invalid deckId '{deck_id}' (expected 'A'..'D' or 'deck_a'..'deck_d')"),
            )
        })?;
        self.inner
            .load_deck_overdub(
                deck,
                slot as usize,
                file_path,
                start_sec,
                gain.unwrap_or(1.0) as f32,
                label.as_deref().unwrap_or("AI Overdub"),
                instrument.as_deref().unwrap_or("other"),
            )
            .map_err(|e| NapiError::new(Status::GenericFailure, e.to_string()))
    }

    /// Asynchronously decodes 4 discrete neural stem files (`drums`, `bass`, `vocals`, `other`)
    /// onto a deck so `RtDeck` mixes the discrete 4-stem buffers directly.
    #[napi]
    pub fn load_track_discrete_stems(
        &self,
        deck_id: String,
        drums_path: String,
        bass_path: String,
        vocals_path: String,
        other_path: String,
        shift_override: Option<bool>,
    ) -> NapiResult<AsyncTask<LoadTrackTask>> {
        let deck = DeckIndex::parse_str(&deck_id).ok_or_else(|| {
            NapiError::new(
                Status::InvalidArg,
                format!("Invalid deckId '{deck_id}' (expected 'A'..'D' or 'deck_a'..'deck_d')"),
            )
        })?;
        let rx = self
            .inner
            .request_load_discrete_stems(
                deck,
                drums_path,
                bass_path,
                vocals_path,
                other_path,
                shift_override.unwrap_or(false),
            )
            .map_err(|e| NapiError::new(Status::GenericFailure, e.to_string()))?;
        Ok(AsyncTask::new(LoadTrackTask { rx }))
    }

    /// Pairwise acoustic clash solver & multi-lane choreography generator between two loaded decks.
    #[napi]
    pub fn analyze_deck_transition(
        &mut self,
        from_deck: String,
        to_deck: String,
        overlap_bars: u32,
        camelot_from: Option<String>,
        camelot_to: Option<String>,
    ) -> NapiResult<JsTransitionAnalysis> {
        let from_dk = DeckIndex::parse_str(&from_deck).ok_or_else(|| {
            NapiError::new(Status::InvalidArg, format!("Invalid fromDeck '{from_deck}'"))
        })?;
        let to_dk = DeckIndex::parse_str(&to_deck).ok_or_else(|| {
            NapiError::new(Status::InvalidArg, format!("Invalid toDeck '{to_deck}'"))
        })?;
        let res = self.inner.analyze_deck_transition(
            from_dk,
            to_dk,
            overlap_bars,
            camelot_from.as_deref(),
            camelot_to.as_deref(),
        );
        let choreography_lanes = res
            .choreography_lanes
            .into_iter()
            .map(|l| JsCustomLaneEnvelope {
                deck: l.deck,
                target: l.target,
                keyframes: l
                    .keyframes
                    .into_iter()
                    .map(|k| JsCustomKeyframe {
                        beat_offset: k.beat_offset,
                        value: k.value as f64,
                        curve: k.curve,
                    })
                    .collect(),
            })
            .collect();

        Ok(JsTransitionAnalysis {
            from_deck: res.from_deck,
            to_deck: res.to_deck,
            vocal_clash_score: res.vocal_clash_score as f64,
            vocal_clash_bars: res.vocal_clash_bars,
            bass_clash_score: res.bass_clash_score as f64,
            recommended_out_bar: res.recommended_out_bar,
            recommended_in_bar: res.recommended_in_bar,
            recommended_key_shift_semitones: res.recommended_key_shift_semitones,
            tempo_delta_bpm: res.tempo_delta_bpm as f64,
            recommend_auto_carve: res.recommend_auto_carve,
            rationale: res.rationale,
            choreography_lanes,
        })
    }

    /// Stages multi-lane custom choreography keyframes (`fader`, `eq_*`, `filter`, `stem_*`, `dub_echo_send`)
    /// into `TransactionManager` and returns the generated `txId`.
    #[napi]
    pub fn stage_custom_choreography(
        &mut self,
        anchor_deck: String,
        anchor_bar: u32,
        duration_bars: u32,
        summary: String,
        lanes: Vec<JsCustomLaneEnvelope>,
    ) -> NapiResult<String> {
        let dk = DeckIndex::parse_str(&anchor_deck).ok_or_else(|| {
            NapiError::new(Status::InvalidArg, format!("Invalid anchorDeck '{anchor_deck}'"))
        })?;
        let rust_lanes: Vec<CustomLaneEnvelope> = lanes
            .into_iter()
            .map(|l| CustomLaneEnvelope {
                deck: l.deck,
                target: l.target,
                keyframes: l
                    .keyframes
                    .into_iter()
                    .map(|k| CustomKeyframe {
                        beat_offset: k.beat_offset,
                        value: k.value as f32,
                        curve: k.curve,
                    })
                    .collect(),
            })
            .collect();
        self.inner
            .stage_custom_choreography(dk, anchor_bar, duration_bars, summary, &rust_lanes)
            .map_err(|e| NapiError::new(Status::InvalidArg, e.to_string()))
    }

    /// Parses a Python-emitted `TransitionPlan` JSON payload (`E7/E8 v0.2`), loads any on-disk
    /// `pre_rendered_maskers` into slots `4..5`, and stages all automation lanes into `TransactionManager`.
    #[napi]
    pub fn submit_transition_plan(&mut self, plan_json: String) -> NapiResult<bool> {
        #[derive(serde::Deserialize)]
        struct TransitionPlanInput {
            anchor_deck: String,
            anchor_bar: u32,
            #[serde(default)]
            plan_id: Option<String>,
            #[serde(default)]
            technique: Option<String>,
            #[serde(default, alias = "choreography_lanes")]
            lanes: Vec<CustomLaneEnvelope>,
            #[serde(default)]
            pre_rendered_maskers: Vec<PreRenderedMasker>,
        }

        let plan: TransitionPlanInput = serde_json::from_str(&plan_json)
            .map_err(|e| NapiError::new(Status::InvalidArg, format!("Invalid TransitionPlan JSON: {e}")))?;

        let anchor_dk = DeckIndex::parse_str(&plan.anchor_deck).ok_or_else(|| {
            NapiError::new(
                Status::InvalidArg,
                format!("Invalid anchor_deck '{}' in TransitionPlan", plan.anchor_deck),
            )
        })?;

        if !plan.pre_rendered_maskers.is_empty() {
            let tel = self.inner.poll_telemetry();
            let sr = tel.sample_rate.max(8000) as f64;
            let anchor_tel = &tel.decks[anchor_dk.as_usize()];
            let bpm = (anchor_tel.original_bpm as f64).max(30.0);
            let spb_sec = 60.0 / bpm;
            let first_beat_sec = (anchor_tel.playhead_sample / sr) - anchor_tel.beat_pos * spb_sec;
            let anchor_bar_beats = (plan.anchor_bar.saturating_sub(1) as f64) * 4.0;

            for masker in &plan.pre_rendered_maskers {
                if masker.wav_path.trim().is_empty() || !std::path::Path::new(&masker.wav_path).exists() {
                    continue;
                }
                let dk = DeckIndex::parse_str(&masker.deck).unwrap_or(anchor_dk);
                let start_sec = (first_beat_sec + (anchor_bar_beats + masker.start_beat_offset) * spb_sec).max(0.0);
                self.inner
                    .load_deck_overdub(
                        dk,
                        masker.slot as usize,
                        &masker.wav_path,
                        start_sec,
                        masker.gain.clamp(0.0, 2.0),
                        &masker.label,
                        &masker.instrument,
                    )
                    .map_err(|e| NapiError::new(Status::GenericFailure, e.to_string()))?;
            }
        }

        let summary = match (plan.technique.as_deref(), plan.plan_id.as_deref()) {
            (Some(tech), Some(pid)) => format!("TransitionPlan {tech} ({pid})"),
            (Some(tech), None) => format!("TransitionPlan {tech}"),
            _ => "TransitionPlan".to_string(),
        };
        let _tx_id = self
            .inner
            .stage_custom_choreography(anchor_dk, plan.anchor_bar.max(1), 0, summary, &plan.lanes)
            .map_err(|e| NapiError::new(Status::InvalidArg, e.to_string()))?;
        Ok(true)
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

    /// Dispatches an array of real-time engine commands in a single N-API crossing.
    #[napi]
    pub fn dispatch_commands_batch(&mut self, cmds: serde_json::Value) -> NapiResult<u32> {
        let parsed_list: Vec<RtCommand> = if let Some(s) = cmds.as_str() {
            serde_json::from_str(s).map_err(|e| {
                NapiError::new(Status::InvalidArg, format!("Invalid command batch JSON: {e}"))
            })?
        } else {
            serde_json::from_value(cmds).map_err(|e| {
                NapiError::new(
                    Status::InvalidArg,
                    format!("Invalid command batch array: {e}"),
                )
            })?
        };
        let count = parsed_list.len() as u32;
        for parsed in parsed_list {
            self.inner
                .dispatch_command(parsed)
                .map_err(|e| NapiError::new(Status::GenericFailure, e.to_string()))?;
        }
        Ok(count)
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

    #[napi(getter)]
    pub fn active_sample_rate(&self) -> u32 {
        self.inner.sample_rate()
    }

    #[napi(getter)]
    pub fn backend_error(&self) -> Option<String> {
        self.inner.backend_error().map(str::to_string)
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
    /// Visual FFT/vectorscope computation is skipped unless `include_visual` is explicitly `true`.
    #[napi]
    pub fn get_snapshot(&mut self, include_visual: Option<bool>) -> NapiResult<serde_json::Value> {
        let events = self.inner.drain_events();
        let snap = self.inner.poll_telemetry();
        let (p50_us, p99_us, max_us) = self
            .inner
            .shared_atomics()
            .compute_latency_percentiles();
        let txs = self.inner.staged_transactions().to_vec();
        let visual = if include_visual.unwrap_or(false) {
            let vis = self.inner.poll_visual_analysis();
            serde_json::json!({
                "phase_correlation": vis.phase_correlation,
                "spectrum_db": vis.spectrum_db,
                "vectorscope_pairs": vis.vectorscope_pairs,
            })
        } else {
            serde_json::Value::Null
        };
        let active_sr = self.inner.sample_rate();
        let backend_err = self.inner.backend_error().map(str::to_string);
        let mut tel_val = serde_json::to_value(snap)
            .map_err(|e| NapiError::new(Status::GenericFailure, e.to_string()))?;
        for (d, dk_idx) in DeckIndex::ALL.into_iter().enumerate() {
            let mut ov_arr = Vec::with_capacity(snap.decks[d].overdubs.len());
            for (s, ov) in snap.decks[d].overdubs.iter().enumerate() {
                let meta = self.inner.overdub_meta(dk_idx, s);
                ov_arr.push(serde_json::json!({
                    "slot": ov.slot,
                    "loaded": ov.loaded,
                    "label": if ov.loaded { meta.label.as_str() } else { "" },
                    "instrument": if ov.loaded { meta.instrument.as_str() } else { "" },
                    "start_sec": ov.start_sec,
                    "duration_sec": ov.duration_sec,
                    "gain": ov.gain,
                    "muted": ov.muted,
                    "active_now": ov.active_now,
                }));
            }
            if let Some(dk_obj) = tel_val
                .get_mut("decks")
                .and_then(|arr| arr.get_mut(d))
                .and_then(|v| v.as_object_mut())
            {
                dk_obj.insert("overdubs".to_string(), serde_json::Value::Array(ov_arr));
            }
        }

        Ok(serde_json::json!({
            "telemetry": tel_val,
            "active_sample_rate": active_sr,
            "backend_error": backend_err,
            "latency_us": {
                "p50_us": p50_us,
                "p99_us": p99_us,
                "max_us": max_us,
            },
            "ghost_transactions": txs,
            "recent_events": events,
            "visual": visual,
            "recording": {
                "is_recording": self.inner.is_recording(),
                "recorded_seconds": self.inner.recorded_seconds(),
            },
            "auto_carve": {
                "enabled": snap.auto_carve.enabled,
                "active_vocal_duck_db": snap.auto_carve.active_vocal_duck_db,
                "active_bass_duck_db": snap.auto_carve.active_bass_duck_db,
            },
        }))
    }
}
