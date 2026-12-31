// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::{Deserialize, Serialize};

pub const RECORDER_RING_FRAMES: usize = 131_072; // ~2.73 s @ 48 kHz

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecordingSummary {
    pub file_path: String,
    pub sample_rate: u32,
    pub total_frames: u64,
    pub duration_sec: f64,
    pub data_bytes: u32,
}

enum RecorderCmd {
    Start {
        path: PathBuf,
        sample_rate: u32,
        reply: mpsc::Sender<Result<(), String>>,
    },
    Stop {
        reply: mpsc::Sender<Result<RecordingSummary, String>>,
    },
    Shutdown,
}

struct ActiveWavWriter {
    path: PathBuf,
    sample_rate: u32,
    writer: BufWriter<File>,
    frames_written: u64,
}

impl ActiveWavWriter {
    fn open(path: &Path, sample_rate: u32) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create recording directory: {e}"))?;
            }
        }
        let file = File::create(path)
            .map_err(|e| format!("failed to create WAV file '{}': {e}", path.display()))?;
        let mut writer = BufWriter::with_capacity(65_536, file);
        write_wav_header(&mut writer, sample_rate, 0)
            .map_err(|e| format!("failed to write WAV header: {e}"))?;

        Ok(Self {
            path: path.to_path_buf(),
            sample_rate,
            writer,
            frames_written: 0,
        })
    }

    fn write_frames(&mut self, frames: &[[f32; 2]]) -> Result<(), String> {
        let mut buf = [0_u8; 4096];
        let mut pos = 0_usize;
        for f in frames {
            let l = (f[0].clamp(-1.0, 1.0) * 32767.0).round() as i16;
            let r = (f[1].clamp(-1.0, 1.0) * 32767.0).round() as i16;
            let lb = l.to_le_bytes();
            let rb = r.to_le_bytes();
            buf[pos] = lb[0];
            buf[pos + 1] = lb[1];
            buf[pos + 2] = rb[0];
            buf[pos + 3] = rb[1];
            pos += 4;
            if pos == buf.len() {
                self.writer
                    .write_all(&buf[..pos])
                    .map_err(|e| format!("WAV write failed: {e}"))?;
                pos = 0;
            }
        }
        if pos > 0 {
            self.writer
                .write_all(&buf[..pos])
                .map_err(|e| format!("WAV write failed: {e}"))?;
        }
        self.frames_written += frames.len() as u64;
        Ok(())
    }

    fn finalize(mut self) -> Result<RecordingSummary, String> {
        self.writer
            .flush()
            .map_err(|e| format!("WAV flush failed: {e}"))?;
        let data_bytes = (self.frames_written.saturating_mul(4)).min(u32::MAX as u64) as u32;
        let riff_size = data_bytes.saturating_add(36);

        let mut file = self
            .writer
            .into_inner()
            .map_err(|e| format!("WAV unwrap failed: {e}"))?;
        file.seek(SeekFrom::Start(4))
            .map_err(|e| format!("WAV seek RIFF size failed: {e}"))?;
        file.write_all(&riff_size.to_le_bytes())
            .map_err(|e| format!("WAV patch RIFF size failed: {e}"))?;
        file.seek(SeekFrom::Start(40))
            .map_err(|e| format!("WAV seek data size failed: {e}"))?;
        file.write_all(&data_bytes.to_le_bytes())
            .map_err(|e| format!("WAV patch data size failed: {e}"))?;
        file.flush()
            .map_err(|e| format!("WAV final flush failed: {e}"))?;

        let duration_sec = (self.frames_written as f64) / (self.sample_rate.max(1) as f64);
        Ok(RecordingSummary {
            file_path: self.path.display().to_string(),
            sample_rate: self.sample_rate,
            total_frames: self.frames_written,
            duration_sec,
            data_bytes,
        })
    }
}

fn write_wav_header<W: Write>(w: &mut W, sample_rate: u32, data_bytes: u32) -> std::io::Result<()> {
    let channels: u16 = 2;
    let bits_per_sample: u16 = 16;
    let block_align: u16 = channels * (bits_per_sample / 8);
    let byte_rate: u32 = sample_rate * (block_align as u32);
    let riff_size: u32 = data_bytes.saturating_add(36);

    w.write_all(b"RIFF")?;
    w.write_all(&riff_size.to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&16_u32.to_le_bytes())?;
    w.write_all(&1_u16.to_le_bytes())?; // 1 = PCM
    w.write_all(&channels.to_le_bytes())?;
    w.write_all(&sample_rate.to_le_bytes())?;
    w.write_all(&byte_rate.to_le_bytes())?;
    w.write_all(&block_align.to_le_bytes())?;
    w.write_all(&bits_per_sample.to_le_bytes())?;
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;
    Ok(())
}

/// Thread 5: Lock-free `rtrb` master-bus WAV recorder draining audio frames off the RT callback.
pub struct RecorderHandle {
    cmd_tx: mpsc::Sender<RecorderCmd>,
    recording_active: Arc<AtomicBool>,
    recorded_frames: Arc<AtomicU64>,
    sample_rate: Arc<AtomicU32>,
    stop_flag: Arc<AtomicBool>,
    join_handle: Option<JoinHandle<()>>,
}

impl RecorderHandle {
    pub fn spawn(
        mut rec_rx: rtrb::Consumer<[f32; 2]>,
        recording_active: Arc<AtomicBool>,
        initial_sample_rate: u32,
    ) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<RecorderCmd>();
        let recorded_frames = Arc::new(AtomicU64::new(0));
        let sample_rate_atomic = Arc::new(AtomicU32::new(initial_sample_rate.max(8000)));
        let stop_flag = Arc::new(AtomicBool::new(false));

        let active_w = Arc::clone(&recording_active);
        let frames_w = Arc::clone(&recorded_frames);
        let sr_w = Arc::clone(&sample_rate_atomic);
        let stop_w = Arc::clone(&stop_flag);

        let join_handle = thread::Builder::new()
            .name("opendj-recorder-t5".to_string())
            .spawn(move || {
                let mut writer_opt: Option<ActiveWavWriter> = None;
                let mut chunk = Vec::<[f32; 2]>::with_capacity(2048);

                let drain_into_writer =
                    |rx: &mut rtrb::Consumer<[f32; 2]>,
                     w_opt: &mut Option<ActiveWavWriter>,
                     buf: &mut Vec<[f32; 2]>,
                     frames_cnt: &AtomicU64| {
                        buf.clear();
                        while buf.len() < 2048 {
                            match rx.pop() {
                                Ok(s) => buf.push(s),
                                Err(_) => break,
                            }
                        }
                        if !buf.is_empty() {
                            if let Some(w) = w_opt.as_mut() {
                                if w.write_frames(buf).is_ok() {
                                    frames_cnt.store(w.frames_written, Ordering::Relaxed);
                                }
                            }
                        }
                    };

                while !stop_w.load(Ordering::Acquire) {
                    if writer_opt.is_some() {
                        drain_into_writer(&mut rec_rx, &mut writer_opt, &mut chunk, &frames_w);
                    } else {
                        while rec_rx.pop().is_ok() {}
                    }

                    match cmd_rx.recv_timeout(Duration::from_millis(5)) {
                        Ok(RecorderCmd::Start {
                            path,
                            sample_rate,
                            reply,
                        }) => {
                            if let Some(prev) = writer_opt.take() {
                                let _ = prev.finalize();
                            }
                            while rec_rx.pop().is_ok() {}
                            frames_w.store(0, Ordering::Relaxed);
                            sr_w.store(sample_rate.max(8000), Ordering::Relaxed);
                            match ActiveWavWriter::open(&path, sample_rate.max(8000)) {
                                Ok(w) => {
                                    writer_opt = Some(w);
                                    active_w.store(true, Ordering::Release);
                                    let _ = reply.send(Ok(()));
                                }
                                Err(e) => {
                                    active_w.store(false, Ordering::Release);
                                    let _ = reply.send(Err(e));
                                }
                            }
                        }
                        Ok(RecorderCmd::Stop { reply }) => {
                            active_w.store(false, Ordering::Release);
                            // Drain any remaining samples already pushed by RT thread
                            for _ in 0..64 {
                                drain_into_writer(
                                    &mut rec_rx,
                                    &mut writer_opt,
                                    &mut chunk,
                                    &frames_w,
                                );
                                if rec_rx.is_empty() {
                                    break;
                                }
                            }
                            let res = match writer_opt.take() {
                                Some(w) => w.finalize(),
                                None => Err("recording is not active".to_string()),
                            };
                            let _ = reply.send(res);
                        }
                        Ok(RecorderCmd::Shutdown) => break,
                        Err(mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }

                active_w.store(false, Ordering::Release);
                if let Some(mut w) = writer_opt.take() {
                    while let Ok(s) = rec_rx.pop() {
                        let _ = w.write_frames(&[s]);
                    }
                    let _ = w.finalize();
                }
            })
            .expect("failed to spawn Thread 5 WAV recorder");

        Self {
            cmd_tx,
            recording_active,
            recorded_frames,
            sample_rate: sample_rate_atomic,
            stop_flag,
            join_handle: Some(join_handle),
        }
    }

    pub fn set_sample_rate(&self, sample_rate: u32) {
        self.sample_rate
            .store(sample_rate.max(8000), Ordering::Relaxed);
    }

    pub fn start_recording(&self, path: impl AsRef<Path>, sample_rate: u32) -> Result<(), String> {
        let (tx, rx) = mpsc::channel();
        self.cmd_tx
            .send(RecorderCmd::Start {
                path: path.as_ref().to_path_buf(),
                sample_rate,
                reply: tx,
            })
            .map_err(|_| "recorder worker stopped".to_string())?;
        rx.recv().map_err(|_| "recorder worker stopped".to_string())?
    }

    pub fn stop_recording(&self) -> Result<RecordingSummary, String> {
        let (tx, rx) = mpsc::channel();
        self.cmd_tx
            .send(RecorderCmd::Stop { reply: tx })
            .map_err(|_| "recorder worker stopped".to_string())?;
        rx.recv().map_err(|_| "recorder worker stopped".to_string())?
    }

    pub fn is_recording(&self) -> bool {
        self.recording_active.load(Ordering::Acquire)
    }

    pub fn recorded_seconds(&self) -> f64 {
        let frames = self.recorded_frames.load(Ordering::Relaxed);
        let sr = self.sample_rate.load(Ordering::Relaxed).max(1);
        (frames as f64) / (sr as f64)
    }
}

impl Drop for RecorderHandle {
    fn drop(&mut self) {
        self.recording_active.store(false, Ordering::Release);
        self.stop_flag.store(true, Ordering::Release);
        let _ = self.cmd_tx.send(RecorderCmd::Shutdown);
        if let Some(h) = self.join_handle.take() {
            let _ = h.join();
        }
    }
}
