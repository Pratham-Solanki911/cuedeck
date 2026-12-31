// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use opendj_dsp::automation::DeckIndex;
use opendj_dsp::lufs::{analyze_integrated_lufs, DEFAULT_TARGET_LUFS, MAX_AUTOGAIN_BOOST_DB};
use opendj_waveform::{generate_waveform_pyramid, BarAcousticPoint, WaveformPyramid};
use rubato::{FftFixedInOut, Resampler};
use serde::{Deserialize, Serialize};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::{MetadataOptions, StandardTagKey};
use symphonia::core::probe::Hint;
use thiserror::Error;

/// Authoritative per-deck streaming buffer window (`2^18 = 262,144` stereo frames = `5.46 s` at `48 kHz`).
pub const DECK_STREAM_RING_FRAMES: usize = 262_144;

static NEXT_TRACK_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Error)]
pub enum TrackDecodeError {
    #[error("failed to open audio file '{path}': {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
    #[error("unsupported or corrupt audio format in '{path}': {reason}")]
    Decode { path: String, reason: String },
    #[error("sample-rate conversion error ({src_sr} -> {dst_sr} Hz): {reason}")]
    Resample {
        src_sr: u32,
        dst_sr: u32,
        reason: String,
    },
    #[error("disk worker thread stopped")]
    WorkerStopped,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrackMetadata {
    pub track_id: u64,
    pub file_path: String,
    pub title: String,
    pub artist: String,
    pub sample_rate: u32,
    pub original_sample_rate: u32,
    pub total_frames: u64,
    pub duration_sec: f64,
    pub original_bpm: f32,
    pub first_beat_sample: u64,
    pub integrated_lufs: f32,
    pub autogain_trim_db: f32,
    pub sample_peak_dbfs: f32,
}

/// Immutable decoded track buffer owned exclusively by Thread 1 (and retired exclusively to Thread 2!).
pub struct DecodedTrack {
    pub track_id: u64,
    pub sample_rate: u32,
    pub frames: Vec<[f32; 2]>,
    pub discrete_stems: Option<[Vec<[f32; 2]>; 4]>,
    pub original_bpm: f32,
    pub first_beat_sample: u64,
    pub integrated_lufs: f32,
    pub autogain_trim_db: f32,
    pub autogain_linear: f32,
}

/// Lightweight bar-level acoustic summary forwarded from Thread 2 to Thread 3/4 for transition solving.
#[derive(Clone, Debug)]
pub struct LoadedDeckAnalysis {
    pub deck: DeckIndex,
    pub original_bpm: f32,
    pub acoustic_bars: Vec<BarAcousticPoint>,
    pub optimal_mix_in_bar: u32,
    pub optimal_mix_out_bar: u32,
}

impl DecodedTrack {
    /// Creates a synthetic stereo test track (e.g., for unit tests & `--synthetic` soak runs).
    pub fn synthetic_beat_track(
        sample_rate: u32,
        duration_sec: f32,
        bpm: f32,
        tone_hz: f32,
    ) -> Arc<Self> {
        let total = ((sample_rate as f32) * duration_sec).round().max(1024.0) as usize;
        let frames_per_beat = ((60.0 * (sample_rate as f32)) / bpm.max(40.0)).round() as usize;
        let mut frames = Vec::with_capacity(total);
        for i in 0..total {
            let t = (i as f32) / (sample_rate as f32);
            let in_beat = i % frames_per_beat.max(1);
            let tb = (in_beat as f32) / (sample_rate as f32);
            let kick = (-tb * 24.0).exp() * (2.0 * std::f32::consts::PI * 62.0 * tb).sin();
            let lead = 0.28 * (2.0 * std::f32::consts::PI * tone_hz * t).sin();
            let l = (0.65 * kick + lead).clamp(-0.98, 0.98);
            let r = (0.65 * kick + lead * 0.92).clamp(-0.98, 0.98);
            frames.push([l, r]);
        }
        let lufs = analyze_integrated_lufs(
            &frames,
            sample_rate,
            DEFAULT_TARGET_LUFS,
            MAX_AUTOGAIN_BOOST_DB,
        );
        Arc::new(Self {
            track_id: NEXT_TRACK_ID.fetch_add(1, Ordering::Relaxed),
            sample_rate,
            frames,
            discrete_stems: None,
            original_bpm: bpm,
            first_beat_sample: 0,
            integrated_lufs: lufs.integrated_lufs,
            autogain_trim_db: lufs.autogain_trim_db,
            autogain_linear: lufs.autogain_linear,
        })
    }
}

/// Asset handoff envelope (`Thread 2 -> Thread 1`) via wait-free `rtrb`.
pub struct LoadedDeckAsset {
    pub deck: DeckIndex,
    pub track: Arc<DecodedTrack>,
    pub shift_override: bool,
}

/// Decoded overdub stem clip handoff (`Thread 2 -> Thread 1`) via wait-free `rtrb`.
pub struct LoadedOverdubAsset {
    pub deck: DeckIndex,
    pub slot: usize,
    pub start_sample: u64,
    pub gain: f32,
    pub vocal_pocket_carve: bool,
    pub frames: Arc<Vec<[f32; 2]>>,
}

/// Retired asset envelope (`Thread 1 -> Thread 2`) so `Arc` buffers are NEVER freed on Thread 1!
pub enum RetiredAsset {
    Track(Arc<DecodedTrack>),
    Overdub(Arc<Vec<[f32; 2]>>),
}

/// Result returned to Thread 3/4 (`loadTrack` promise) containing metadata + 4-level waveform mipmaps.
/// Intentionally does NOT hold a clone of `Arc<DecodedTrack>` so Thread 1 -> Thread 2 retirement
/// deterministically owns 100% of `DecodedTrack` drops!
#[derive(Clone, Debug)]
pub struct TrackLoadOutput {
    pub metadata: TrackMetadata,
    pub waveform: WaveformPyramid,
}

/// Decodes `WAV`, `MP3`, `FLAC`, `OGG`, `AIFF`, `AAC`/`M4A` via `symphonia`, converts sample rate
/// to `target_sample_rate` via `rubato`, computes BS.1770-4 LUFS auto-gain, and builds 4-level mipmaps.
pub fn decode_and_analyze_file(
    path: &Path,
    target_sample_rate: u32,
) -> Result<(Arc<DecodedTrack>, TrackLoadOutput), TrackDecodeError> {
    let path_str = path.display().to_string();
    let file = File::open(path).map_err(|source| TrackDecodeError::Io {
        path: path_str.clone(),
        source,
    })?;

    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let mut probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| TrackDecodeError::Decode {
            path: path_str.clone(),
            reason: e.to_string(),
        })?;

    let mut tag_title: Option<String> = None;
    let mut tag_artist: Option<String> = None;
    let mut tag_bpm: Option<f32> = None;

    let mut extract_meta = |rev: &symphonia::core::meta::MetadataRevision| {
        for tag in rev.tags() {
            match tag.std_key {
                Some(StandardTagKey::TrackTitle) if tag_title.is_none() => {
                    tag_title = Some(tag.value.to_string());
                }
                Some(StandardTagKey::Artist) if tag_artist.is_none() => {
                    tag_artist = Some(tag.value.to_string());
                }
                Some(StandardTagKey::Bpm) if tag_bpm.is_none() => {
                    if let Ok(v) = tag.value.to_string().trim().parse::<f32>() {
                        if (40.0..=240.0).contains(&v) {
                            tag_bpm = Some(v);
                        }
                    }
                }
                _ => {}
            }
        }
    };

    if let Some(mut pre_meta) = probed.metadata.get() {
        while let Some(rev) = pre_meta.pop() {
            extract_meta(&rev);
        }
    }
    if let Some(rev) = probed.format.metadata().current() {
        extract_meta(rev);
    }

    let track_entry = probed
        .format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| TrackDecodeError::Decode {
            path: path_str.clone(),
            reason: "no supported audio track found".to_string(),
        })?;

    let track_num_id = track_entry.id;
    let src_sample_rate = track_entry
        .codec_params
        .sample_rate
        .unwrap_or(target_sample_rate);
    let mut decoder = symphonia::default::get_codecs()
        .make(&track_entry.codec_params, &DecoderOptions::default())
        .map_err(|e| TrackDecodeError::Decode {
            path: path_str.clone(),
            reason: e.to_string(),
        })?;

    let mut raw_stereo: Vec<[f32; 2]> = Vec::with_capacity(src_sample_rate as usize * 180);
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match probed.format.next_packet() {
            Ok(pkt) => pkt,
            Err(SymphoniaError::IoError(ref io_err))
                if io_err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => {
                return Err(TrackDecodeError::Decode {
                    path: path_str.clone(),
                    reason: e.to_string(),
                });
            }
        };

        if packet.track_id() != track_num_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(audio_ref) => {
                let spec = *audio_ref.spec();
                let capacity = audio_ref.capacity() as u64;
                let channels = spec.channels.count().max(1);
                let sbuf = sample_buf.get_or_insert_with(|| SampleBuffer::<f32>::new(capacity, spec));
                if sbuf.capacity() < audio_ref.frames() * channels {
                    *sbuf = SampleBuffer::<f32>::new(capacity.max(audio_ref.frames() as u64), spec);
                }
                sbuf.copy_interleaved_ref(audio_ref);
                let samples = sbuf.samples();
                let frames = samples.len() / channels;
                raw_stereo.reserve(frames);
                if channels == 1 {
                    for &m in &samples[..frames] {
                        raw_stereo.push([m, m]);
                    }
                } else {
                    for chunk in samples.chunks_exact(channels) {
                        raw_stereo.push([chunk[0], chunk[1]]);
                    }
                }
            }
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::IoError(ref io_err))
                if io_err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(e) => {
                return Err(TrackDecodeError::Decode {
                    path: path_str.clone(),
                    reason: e.to_string(),
                });
            }
        }
    }

    if raw_stereo.is_empty() {
        return Err(TrackDecodeError::Decode {
            path: path_str,
            reason: "decoded 0 audio frames".to_string(),
        });
    }

    // Sample-rate conversion on Thread 2 via `rubato` if source sample rate differs from engine clock
    let final_frames = if src_sample_rate != target_sample_rate {
        resample_stereo_rubato(&raw_stereo, src_sample_rate, target_sample_rate)?
    } else {
        raw_stereo
    };

    let lufs = analyze_integrated_lufs(
        &final_frames,
        target_sample_rate,
        DEFAULT_TARGET_LUFS,
        MAX_AUTOGAIN_BOOST_DB,
    );
    let waveform = generate_waveform_pyramid(&final_frames, target_sample_rate);
    let bpm = tag_bpm.unwrap_or(waveform.beatgrid.bpm);
    let first_beat_sample = waveform.beatgrid.first_beat_sample;

    let fallback_title = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Untitled Track")
        .to_string();
    let title = tag_title.unwrap_or(fallback_title);
    let artist = tag_artist.unwrap_or_else(|| "Unknown Artist".to_string());

    let track_id = NEXT_TRACK_ID.fetch_add(1, Ordering::Relaxed);
    let total_frames = final_frames.len() as u64;
    let duration_sec = (total_frames as f64) / (target_sample_rate as f64);

    let metadata = TrackMetadata {
        track_id,
        file_path: path_str,
        title,
        artist,
        sample_rate: target_sample_rate,
        original_sample_rate: src_sample_rate,
        total_frames,
        duration_sec,
        original_bpm: bpm,
        first_beat_sample,
        integrated_lufs: lufs.integrated_lufs,
        autogain_trim_db: lufs.autogain_trim_db,
        sample_peak_dbfs: lufs.sample_peak_dbfs,
    };

    let decoded = Arc::new(DecodedTrack {
        track_id,
        sample_rate: target_sample_rate,
        frames: final_frames,
        discrete_stems: None,
        original_bpm: bpm,
        first_beat_sample,
        integrated_lufs: lufs.integrated_lufs,
        autogain_trim_db: lufs.autogain_trim_db,
        autogain_linear: lufs.autogain_linear,
    });

    Ok((decoded, TrackLoadOutput { metadata, waveform }))
}

struct DecodedRawStem {
    frames: Vec<[f32; 2]>,
    src_sample_rate: u32,
    tag_title: Option<String>,
    tag_artist: Option<String>,
    tag_bpm: Option<f32>,
}

fn decode_file_to_target_sr(path: &Path, target_sample_rate: u32) -> Result<DecodedRawStem, TrackDecodeError> {
    let path_str = path.display().to_string();
    let file = File::open(path).map_err(|source| TrackDecodeError::Io {
        path: path_str.clone(),
        source,
    })?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| TrackDecodeError::Decode {
            path: path_str.clone(),
            reason: e.to_string(),
        })?;

    let mut tag_title: Option<String> = None;
    let mut tag_artist: Option<String> = None;
    let mut tag_bpm: Option<f32> = None;
    let mut extract_meta = |rev: &symphonia::core::meta::MetadataRevision| {
        for tag in rev.tags() {
            match tag.std_key {
                Some(StandardTagKey::TrackTitle) if tag_title.is_none() => {
                    tag_title = Some(tag.value.to_string());
                }
                Some(StandardTagKey::Artist) if tag_artist.is_none() => {
                    tag_artist = Some(tag.value.to_string());
                }
                Some(StandardTagKey::Bpm) if tag_bpm.is_none() => {
                    if let Ok(v) = tag.value.to_string().trim().parse::<f32>() {
                        if (40.0..=240.0).contains(&v) {
                            tag_bpm = Some(v);
                        }
                    }
                }
                _ => {}
            }
        }
    };
    if let Some(mut pre_meta) = probed.metadata.get() {
        while let Some(rev) = pre_meta.pop() {
            extract_meta(&rev);
        }
    }
    if let Some(rev) = probed.format.metadata().current() {
        extract_meta(rev);
    }

    let track_entry = probed
        .format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| TrackDecodeError::Decode {
            path: path_str.clone(),
            reason: "no supported audio track found".to_string(),
        })?;

    let track_num_id = track_entry.id;
    let src_sample_rate = track_entry
        .codec_params
        .sample_rate
        .unwrap_or(target_sample_rate);
    let mut decoder = symphonia::default::get_codecs()
        .make(&track_entry.codec_params, &DecoderOptions::default())
        .map_err(|e| TrackDecodeError::Decode {
            path: path_str.clone(),
            reason: e.to_string(),
        })?;

    let mut raw_stereo: Vec<[f32; 2]> = Vec::with_capacity(src_sample_rate as usize * 180);
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match probed.format.next_packet() {
            Ok(pkt) => pkt,
            Err(SymphoniaError::IoError(ref io_err))
                if io_err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => {
                return Err(TrackDecodeError::Decode {
                    path: path_str.clone(),
                    reason: e.to_string(),
                });
            }
        };
        if packet.track_id() != track_num_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(audio_ref) => {
                let spec = *audio_ref.spec();
                let capacity = audio_ref.capacity() as u64;
                let channels = spec.channels.count().max(1);
                let sbuf = sample_buf.get_or_insert_with(|| SampleBuffer::<f32>::new(capacity, spec));
                if sbuf.capacity() < audio_ref.frames() * channels {
                    *sbuf = SampleBuffer::<f32>::new(capacity.max(audio_ref.frames() as u64), spec);
                }
                sbuf.copy_interleaved_ref(audio_ref);
                let samples = sbuf.samples();
                let frames = samples.len() / channels;
                raw_stereo.reserve(frames);
                if channels == 1 {
                    for &m in &samples[..frames] {
                        raw_stereo.push([m, m]);
                    }
                } else {
                    for chunk in samples.chunks_exact(channels) {
                        raw_stereo.push([chunk[0], chunk[1]]);
                    }
                }
            }
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::IoError(ref io_err))
                if io_err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(e) => {
                return Err(TrackDecodeError::Decode {
                    path: path_str.clone(),
                    reason: e.to_string(),
                });
            }
        }
    }

    if raw_stereo.is_empty() {
        return Err(TrackDecodeError::Decode {
            path: path_str,
            reason: "decoded 0 audio frames".to_string(),
        });
    }

    let frames = if src_sample_rate != target_sample_rate {
        resample_stereo_rubato(&raw_stereo, src_sample_rate, target_sample_rate)?
    } else {
        raw_stereo
    };

    Ok(DecodedRawStem {
        frames,
        src_sample_rate,
        tag_title,
        tag_artist,
        tag_bpm,
    })
}

/// Decodes 4 discrete neural stem files (`drums`, `bass`, `vocals`, `other`), sums them for
/// waveform/LUFS/acoustic analysis, and stores the aligned 4 buffers on `DecodedTrack::discrete_stems`.
pub fn decode_discrete_stems_and_analyze(
    drums_path: &Path,
    bass_path: &Path,
    vocals_path: &Path,
    other_path: &Path,
    target_sample_rate: u32,
) -> Result<(Arc<DecodedTrack>, TrackLoadOutput), TrackDecodeError> {
    let mut s_drums = decode_file_to_target_sr(drums_path, target_sample_rate)?;
    let mut s_bass = decode_file_to_target_sr(bass_path, target_sample_rate)?;
    let mut s_vocals = decode_file_to_target_sr(vocals_path, target_sample_rate)?;
    let mut s_other = decode_file_to_target_sr(other_path, target_sample_rate)?;

    let max_len = s_drums
        .frames
        .len()
        .max(s_bass.frames.len())
        .max(s_vocals.frames.len())
        .max(s_other.frames.len());
    s_drums.frames.resize(max_len, [0.0, 0.0]);
    s_bass.frames.resize(max_len, [0.0, 0.0]);
    s_vocals.frames.resize(max_len, [0.0, 0.0]);
    s_other.frames.resize(max_len, [0.0, 0.0]);

    let mut composite = Vec::with_capacity(max_len);
    for i in 0..max_len {
        let l = (s_drums.frames[i][0]
            + s_bass.frames[i][0]
            + s_vocals.frames[i][0]
            + s_other.frames[i][0])
            .clamp(-1.0, 1.0);
        let r = (s_drums.frames[i][1]
            + s_bass.frames[i][1]
            + s_vocals.frames[i][1]
            + s_other.frames[i][1])
            .clamp(-1.0, 1.0);
        composite.push([l, r]);
    }

    let lufs = analyze_integrated_lufs(
        &composite,
        target_sample_rate,
        DEFAULT_TARGET_LUFS,
        MAX_AUTOGAIN_BOOST_DB,
    );
    let waveform = generate_waveform_pyramid(&composite, target_sample_rate);
    let bpm = s_drums.tag_bpm.unwrap_or(waveform.beatgrid.bpm);
    let first_beat_sample = waveform.beatgrid.first_beat_sample;

    let fallback_title = drums_path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("Discrete 4-Stem Track")
        .to_string();
    let title = s_drums
        .tag_title
        .or(s_vocals.tag_title)
        .unwrap_or(fallback_title);
    let artist = s_drums
        .tag_artist
        .or(s_vocals.tag_artist)
        .unwrap_or_else(|| "Neural Stems".to_string());

    let track_id = NEXT_TRACK_ID.fetch_add(1, Ordering::Relaxed);
    let total_frames = composite.len() as u64;
    let duration_sec = (total_frames as f64) / (target_sample_rate as f64);

    let metadata = TrackMetadata {
        track_id,
        file_path: drums_path.display().to_string(),
        title,
        artist,
        sample_rate: target_sample_rate,
        original_sample_rate: s_drums.src_sample_rate,
        total_frames,
        duration_sec,
        original_bpm: bpm,
        first_beat_sample,
        integrated_lufs: lufs.integrated_lufs,
        autogain_trim_db: lufs.autogain_trim_db,
        sample_peak_dbfs: lufs.sample_peak_dbfs,
    };

    let decoded = Arc::new(DecodedTrack {
        track_id,
        sample_rate: target_sample_rate,
        frames: composite,
        discrete_stems: Some([s_drums.frames, s_bass.frames, s_vocals.frames, s_other.frames]),
        original_bpm: bpm,
        first_beat_sample,
        integrated_lufs: lufs.integrated_lufs,
        autogain_trim_db: lufs.autogain_trim_db,
        autogain_linear: lufs.autogain_linear,
    });

    Ok((decoded, TrackLoadOutput { metadata, waveform }))
}

fn resample_stereo_rubato(
    input: &[[f32; 2]],
    src_sr: u32,
    dst_sr: u32,
) -> Result<Vec<[f32; 2]>, TrackDecodeError> {
    let mut resampler = FftFixedInOut::<f32>::new(src_sr as usize, dst_sr as usize, 1024, 2)
        .map_err(|e| TrackDecodeError::Resample {
            src_sr,
            dst_sr,
            reason: e.to_string(),
        })?;

    let expected_out =
        ((input.len() as u64 * dst_sr as u64) / (src_sr.max(1) as u64)) as usize + 2048;
    let mut output = Vec::with_capacity(expected_out);

    let mut in_buf = resampler.input_buffer_allocate(true);
    let mut out_buf = resampler.output_buffer_allocate(true);

    let mut pos = 0_usize;
    while pos < input.len() {
        let needed = resampler.input_frames_next();
        let avail = (input.len() - pos).min(needed);
        for i in 0..avail {
            in_buf[0][i] = input[pos + i][0];
            in_buf[1][i] = input[pos + i][1];
        }
        for i in avail..needed {
            in_buf[0][i] = 0.0;
            in_buf[1][i] = 0.0;
        }
        pos += avail;

        let (_used_in, produced_out) = resampler
            .process_into_buffer(&in_buf, &mut out_buf, None)
            .map_err(|e| TrackDecodeError::Resample {
                src_sr,
                dst_sr,
                reason: e.to_string(),
            })?;

        for i in 0..produced_out {
            output.push([out_buf[0][i], out_buf[1][i]]);
        }
    }

    let target_len = ((input.len() as f64) * (dst_sr as f64) / (src_sr as f64)).round() as usize;
    if output.len() > target_len {
        output.truncate(target_len);
    }
    Ok(output)
}

/// Returns `true` when an overdub stem should receive the `-2.8 dB @ 1850 Hz` (`Q = 0.9`)
/// Mid-channel vocal-pocket carve so melodic instruments sit cleanly around the main vocal,
/// while leaving extracted vocals and rhythm/bass stems un-carved.
pub fn should_carve_overdub_vocal_pocket(instrument_kind: &str) -> bool {
    let lower_inst = instrument_kind.trim().to_ascii_lowercase();
    if lower_inst == "stem_vocals"
        || lower_inst == "stem_drums"
        || lower_inst == "stem_bass"
        || lower_inst == "drums"
    {
        return false;
    }
    lower_inst == "electric_guitar"
        || lower_inst == "guitar_and_drums"
        || lower_inst == "stem_other"
        || lower_inst == "violin"
        || lower_inst.contains("guitar")
}

/// Applies a 15 ms smooth raised-cosine fade-in / fade-out onto an overdub clip so
/// region entry and exit never produce step clicks.
pub fn apply_overdub_edge_fades(frames: &mut [[f32; 2]], sample_rate: u32) {
    let len = frames.len();
    if len < 4 {
        return;
    }
    let fade_frames = (((sample_rate.max(8000) as f32) * 0.015).round() as usize).min(len / 2);
    if fade_frames == 0 {
        return;
    }
    let denom = fade_frames as f32;
    for i in 0..fade_frames {
        let w = 0.5 * (1.0 - (std::f32::consts::PI * ((i as f32) + 0.5) / denom).cos());
        frames[i][0] *= w;
        frames[i][1] *= w;
        let tail = len - 1 - i;
        frames[tail][0] *= w;
        frames[tail][1] *= w;
    }
}

/// Decodes and resamples an overdub stem file off the RT thread and applies 15 ms boundary fades.
pub fn decode_overdub_stem(
    path: &Path,
    target_sample_rate: u32,
) -> Result<Arc<Vec<[f32; 2]>>, TrackDecodeError> {
    let mut raw = decode_file_to_target_sr(path, target_sample_rate)?;
    apply_overdub_edge_fades(&mut raw.frames, target_sample_rate);
    Ok(Arc::new(raw.frames))
}

enum DiskJob {
    LoadFile {
        deck: DeckIndex,
        path: std::path::PathBuf,
        shift_override: bool,
        reply: mpsc::Sender<Result<TrackLoadOutput, TrackDecodeError>>,
    },
    LoadDiscreteStems {
        deck: DeckIndex,
        drums_path: std::path::PathBuf,
        bass_path: std::path::PathBuf,
        vocals_path: std::path::PathBuf,
        other_path: std::path::PathBuf,
        shift_override: bool,
        reply: mpsc::Sender<Result<TrackLoadOutput, TrackDecodeError>>,
    },
    LoadOverdub {
        deck: DeckIndex,
        slot: usize,
        path: std::path::PathBuf,
        start_sec: f64,
        gain: f32,
        vocal_pocket_carve: bool,
    },
    Shutdown,
}

/// Thread 2: Background Disk Decoder, `rubato` SRC, Waveform Pyramid Builder,
/// `262,144`-frame `rtrb` Stream Buffer Pre-Filler, and Wait-Free Asset Retire/GC Collector.
pub struct DiskWorkerHandle {
    job_tx: mpsc::Sender<DiskJob>,
    engine_sample_rate: Arc<std::sync::atomic::AtomicU32>,
    stop_flag: Arc<AtomicBool>,
    join_handle: Option<JoinHandle<()>>,
}

impl DiskWorkerHandle {
    pub fn spawn(
        engine_sample_rate: u32,
        mut track_handoff_tx: rtrb::Producer<LoadedDeckAsset>,
        mut overdub_handoff_tx: rtrb::Producer<LoadedOverdubAsset>,
        mut deck_stream_producers: [rtrb::Producer<[f32; 2]>; 4],
        mut retire_rx: rtrb::Consumer<RetiredAsset>,
        analysis_tx: mpsc::Sender<LoadedDeckAnalysis>,
    ) -> Self {
        let (job_tx, job_rx) = mpsc::channel::<DiskJob>();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);
        let sr_atomic = Arc::new(std::sync::atomic::AtomicU32::new(engine_sample_rate.max(8000)));
        let sr_clone = Arc::clone(&sr_atomic);

        let join_handle = thread::Builder::new()
            .name("opendj-disk-gc-t2".to_string())
            .spawn(move || {
                while !stop_clone.load(Ordering::Acquire) {
                    // 1. Always drain retired assets from Thread 1 so memory is freed strictly on Thread 2
                    while let Ok(retired) = retire_rx.pop() {
                        drop(retired);
                    }

                    let target_sr = sr_clone.load(Ordering::Acquire);
                    // 2. Poll decode / load requests with short timeout to keep retire queue serviced
                    match job_rx.recv_timeout(Duration::from_millis(10)) {
                        Ok(DiskJob::LoadFile {
                            deck,
                            path,
                            shift_override,
                            reply,
                        }) => {
                            let res = decode_and_analyze_file(&path, target_sr);
                            match res {
                                Ok((track_arc, output)) => {
                                    let _ = analysis_tx.send(LoadedDeckAnalysis {
                                        deck,
                                        original_bpm: output.metadata.original_bpm,
                                        acoustic_bars: output.waveform.acoustic_bars.clone(),
                                        optimal_mix_in_bar: output.waveform.optimal_mix_in_bar,
                                        optimal_mix_out_bar: output.waveform.optimal_mix_out_bar,
                                    });
                                    let stream_tx = &mut deck_stream_producers[deck.as_usize()];
                                    let prefill_count =
                                        track_arc.frames.len().min(DECK_STREAM_RING_FRAMES);
                                    for &frame in &track_arc.frames[..prefill_count] {
                                        if stream_tx.push(frame).is_err() {
                                            break;
                                        }
                                    }

                                    let asset = LoadedDeckAsset {
                                        deck,
                                        track: track_arc,
                                        shift_override,
                                    };
                                    let _ = track_handoff_tx.push(asset);
                                    let _ = reply.send(Ok(output));
                                }
                                Err(err) => {
                                    let _ = reply.send(Err(err));
                                }
                            }
                        }
                        Ok(DiskJob::LoadDiscreteStems {
                            deck,
                            drums_path,
                            bass_path,
                            vocals_path,
                            other_path,
                            shift_override,
                            reply,
                        }) => {
                            let res = decode_discrete_stems_and_analyze(
                                &drums_path,
                                &bass_path,
                                &vocals_path,
                                &other_path,
                                target_sr,
                            );
                            match res {
                                Ok((track_arc, output)) => {
                                    let _ = analysis_tx.send(LoadedDeckAnalysis {
                                        deck,
                                        original_bpm: output.metadata.original_bpm,
                                        acoustic_bars: output.waveform.acoustic_bars.clone(),
                                        optimal_mix_in_bar: output.waveform.optimal_mix_in_bar,
                                        optimal_mix_out_bar: output.waveform.optimal_mix_out_bar,
                                    });
                                    let stream_tx = &mut deck_stream_producers[deck.as_usize()];
                                    let prefill_count =
                                        track_arc.frames.len().min(DECK_STREAM_RING_FRAMES);
                                    for &frame in &track_arc.frames[..prefill_count] {
                                        if stream_tx.push(frame).is_err() {
                                            break;
                                        }
                                    }

                                    let asset = LoadedDeckAsset {
                                        deck,
                                        track: track_arc,
                                        shift_override,
                                    };
                                    let _ = track_handoff_tx.push(asset);
                                    let _ = reply.send(Ok(output));
                                }
                                Err(err) => {
                                    let _ = reply.send(Err(err));
                                }
                            }
                        }
                        Ok(DiskJob::LoadOverdub {
                            deck,
                            slot,
                            path,
                            start_sec,
                            gain,
                            vocal_pocket_carve,
                        }) => {
                            if let Ok(frames) = decode_overdub_stem(&path, target_sr) {
                                let start_sample =
                                    (start_sec.max(0.0) * (target_sr as f64)).round() as u64;
                                let _ = overdub_handoff_tx.push(LoadedOverdubAsset {
                                    deck,
                                    slot,
                                    start_sample,
                                    gain: gain.clamp(0.0, 2.0),
                                    vocal_pocket_carve,
                                    frames,
                                });
                            }
                        }
                        Ok(DiskJob::Shutdown) => break,
                        Err(mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }

                // Final drain on shutdown
                while let Ok(retired) = retire_rx.pop() {
                    drop(retired);
                }
            })
            .expect("failed to spawn Thread 2 disk/GC worker");

        Self {
            job_tx,
            engine_sample_rate: sr_atomic,
            stop_flag,
            join_handle: Some(join_handle),
        }
    }

    pub fn set_sample_rate(&self, sample_rate: u32) {
        self.engine_sample_rate
            .store(sample_rate.max(8000), Ordering::Release);
    }

    /// Submits a track decode + load job to Thread 2 and returns a receiver for async completion.
    pub fn request_load(
        &self,
        deck: DeckIndex,
        path: impl AsRef<Path>,
        shift_override: bool,
    ) -> Result<mpsc::Receiver<Result<TrackLoadOutput, TrackDecodeError>>, TrackDecodeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.job_tx
            .send(DiskJob::LoadFile {
                deck,
                path: path.as_ref().to_path_buf(),
                shift_override,
                reply: reply_tx,
            })
            .map_err(|_| TrackDecodeError::WorkerStopped)?;
        Ok(reply_rx)
    }

    /// Submits a discrete 4-stem decode + load job to Thread 2.
    pub fn request_load_discrete_stems(
        &self,
        deck: DeckIndex,
        drums_path: impl AsRef<Path>,
        bass_path: impl AsRef<Path>,
        vocals_path: impl AsRef<Path>,
        other_path: impl AsRef<Path>,
        shift_override: bool,
    ) -> Result<mpsc::Receiver<Result<TrackLoadOutput, TrackDecodeError>>, TrackDecodeError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.job_tx
            .send(DiskJob::LoadDiscreteStems {
                deck,
                drums_path: drums_path.as_ref().to_path_buf(),
                bass_path: bass_path.as_ref().to_path_buf(),
                vocals_path: vocals_path.as_ref().to_path_buf(),
                other_path: other_path.as_ref().to_path_buf(),
                shift_override,
                reply: reply_tx,
            })
            .map_err(|_| TrackDecodeError::WorkerStopped)?;
        Ok(reply_rx)
    }

    /// Submits a region overdub decode + 15 ms edge-fade job to Thread 2 (`Thread 2 -> rtrb -> Thread 1`).
    pub fn request_load_overdub(
        &self,
        deck: DeckIndex,
        slot_index: usize,
        path: impl AsRef<Path>,
        start_sec: f64,
        gain: f32,
        _label: &str,
        instrument_kind: &str,
    ) -> Result<(), TrackDecodeError> {
        let vocal_pocket_carve = should_carve_overdub_vocal_pocket(instrument_kind);
        self.job_tx
            .send(DiskJob::LoadOverdub {
                deck,
                slot: slot_index.min(crate::commands::MAX_OVERDUB_SLOTS - 1),
                path: path.as_ref().to_path_buf(),
                start_sec: start_sec.max(0.0),
                gain: gain.clamp(0.0, 2.0),
                vocal_pocket_carve,
            })
            .map_err(|_| TrackDecodeError::WorkerStopped)?;
        Ok(())
    }

    /// Synchronous convenience helper for CLI / tests.
    pub fn load_blocking(
        &self,
        deck: DeckIndex,
        path: impl AsRef<Path>,
        shift_override: bool,
    ) -> Result<TrackLoadOutput, TrackDecodeError> {
        let rx = self.request_load(deck, path, shift_override)?;
        rx.recv().map_err(|_| TrackDecodeError::WorkerStopped)?
    }
}

impl Drop for DiskWorkerHandle {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        let _ = self.job_tx.send(DiskJob::Shutdown);
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}
