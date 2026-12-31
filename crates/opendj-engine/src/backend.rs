// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{BufferSize, SampleFormat, SampleRate, Stream, StreamConfig};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::commands::AudioBackendMode;
use crate::rt_core::RtEngineCore;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AudioDeviceInfo {
    pub name: String,
    pub is_default: bool,
    pub min_sample_rate: u32,
    pub max_sample_rate: u32,
    pub channels: u16,
}

#[derive(Debug, Error)]
pub enum BackendError {
    #[error("audio stream initialization failed: {0}")]
    StreamInit(String),
}

/// Elevates the calling Hard-RT audio thread once via Windows MMCSS `AvSetMmThreadCharacteristicsW("Pro Audio")`.
/// Uses a static UTF-16 `.rodata` literal so zero heap allocation occurs on callback entry.
#[cfg(target_os = "windows")]
#[inline]
pub fn elevate_current_thread_pro_audio_once(registered: &mut bool, mmcss_handle: &mut isize) {
    if *registered {
        return;
    }
    *registered = true;
    const PRO_AUDIO_WIDE: [u16; 10] = [
        b'P' as u16,
        b'r' as u16,
        b'o' as u16,
        b' ' as u16,
        b'A' as u16,
        b'u' as u16,
        b'd' as u16,
        b'i' as u16,
        b'o' as u16,
        0,
    ];
    let mut task_index: u32 = 0;
    let handle = unsafe {
        let h = windows_sys::Win32::System::Threading::AvSetMmThreadCharacteristicsW(
            PRO_AUDIO_WIDE.as_ptr(),
            &mut task_index,
        );
        if !h.is_null() {
            // AVRT_PRIORITY_CRITICAL = 2
            let _ = windows_sys::Win32::System::Threading::AvSetMmThreadPriority(h, 2);
        }
        h
    };
    *mmcss_handle = handle as isize;
}

#[cfg(not(target_os = "windows"))]
#[inline]
pub fn elevate_current_thread_pro_audio_once(registered: &mut bool, _mmcss_handle: &mut isize) {
    *registered = true;
}

pub fn list_output_devices() -> Vec<AudioDeviceInfo> {
    let host = cpal::default_host();
    let default_name = host.default_output_device().and_then(|d| d.name().ok());
    let mut out = Vec::new();
    if let Ok(devices) = host.output_devices() {
        for dev in devices {
            let name = dev.name().unwrap_or_else(|_| "Unknown Audio Output".to_string());
            let is_default = default_name.as_deref() == Some(name.as_str());
            let mut min_sr = 44_100;
            let mut max_sr = 48_000;
            let mut ch = 2;
            if let Ok(mut configs) = dev.supported_output_configs() {
                if let Some(cfg) = configs.next() {
                    min_sr = cfg.min_sample_rate().0;
                    max_sr = cfg.max_sample_rate().0;
                    ch = cfg.channels();
                }
            }
            out.push(AudioDeviceInfo {
                name,
                is_default,
                min_sample_rate: min_sr,
                max_sample_rate: max_sr,
                channels: ch,
            });
        }
    }
    out
}

pub enum ActiveAudioStream {
    WasapiExclusive {
        stop_flag: Arc<AtomicBool>,
        join_handle: Option<JoinHandle<Option<Box<RtEngineCore>>>>,
        actual_sample_rate: u32,
        actual_buffer_frames: u32,
    },
    Cpal {
        stream: Option<Stream>,
        rt_core_ptr: Arc<AtomicPtr<RtEngineCore>>,
        mode: AudioBackendMode,
        actual_sample_rate: u32,
        actual_buffer_frames: u32,
    },
    NullClock {
        stop_flag: Arc<AtomicBool>,
        join_handle: Option<JoinHandle<Option<Box<RtEngineCore>>>>,
        sample_rate: u32,
        buffer_frames: u32,
        last_error: Option<String>,
    },
}

// `ActiveAudioStream` is held inside `OpenDjEngineHandle` on the control thread (`napi-rs` wraps classes cleanly across libuv).
unsafe impl Send for ActiveAudioStream {}

impl ActiveAudioStream {
    pub fn into_rt_core(mut self) -> Option<Box<RtEngineCore>> {
        match &mut self {
            Self::WasapiExclusive {
                stop_flag,
                join_handle,
                ..
            }
            | Self::NullClock {
                stop_flag,
                join_handle,
                ..
            } => {
                stop_flag.store(true, Ordering::Release);
                join_handle.take().and_then(|h| h.join().ok().flatten())
            }
            Self::Cpal {
                stream,
                rt_core_ptr,
                ..
            } => {
                if let Some(s) = stream.take() {
                    let _ = s.pause();
                    drop(s);
                }
                let raw = rt_core_ptr.swap(std::ptr::null_mut(), Ordering::AcqRel);
                if raw.is_null() {
                    None
                } else {
                    Some(unsafe { Box::from_raw(raw) })
                }
            }
        }
    }
    pub fn mode(&self) -> AudioBackendMode {
        match self {
            Self::WasapiExclusive { .. } => AudioBackendMode::WasapiExclusive,
            Self::Cpal { mode, .. } => *mode,
            Self::NullClock { .. } => AudioBackendMode::NullClock,
        }
    }

    pub fn sample_rate(&self) -> u32 {
        match self {
            Self::WasapiExclusive {
                actual_sample_rate, ..
            } => *actual_sample_rate,
            Self::Cpal {
                actual_sample_rate, ..
            } => *actual_sample_rate,
            Self::NullClock { sample_rate, .. } => *sample_rate,
        }
    }

    pub fn buffer_frames(&self) -> u32 {
        match self {
            Self::WasapiExclusive {
                actual_buffer_frames,
                ..
            } => *actual_buffer_frames,
            Self::Cpal {
                actual_buffer_frames,
                ..
            } => *actual_buffer_frames,
            Self::NullClock { buffer_frames, .. } => *buffer_frames,
        }
    }

    pub fn backend_error(&self) -> Option<&str> {
        match self {
            Self::NullClock { last_error, .. } => last_error.as_deref(),
            _ => None,
        }
    }
}

impl Drop for ActiveAudioStream {
    fn drop(&mut self) {
        match self {
            Self::WasapiExclusive {
                stop_flag,
                join_handle,
                ..
            }
            | Self::NullClock {
                stop_flag,
                join_handle,
                ..
            } => {
                stop_flag.store(true, Ordering::Release);
                if let Some(h) = join_handle.take() {
                    let _ = h.join();
                }
            }
            Self::Cpal {
                stream,
                rt_core_ptr,
                ..
            } => {
                // 1. Stop and drop the OS audio stream FIRST so no RT callback can execute afterward
                if let Some(s) = stream.take() {
                    let _ = s.pause();
                    drop(s);
                }
                // 2. Reclaim and free `RtEngineCore` safely on the control thread
                let raw = rt_core_ptr.swap(std::ptr::null_mut(), Ordering::AcqRel);
                if !raw.is_null() {
                    unsafe {
                        drop(Box::from_raw(raw));
                    }
                }
            }
        }
    }
}

/// Ownership-preserving Hard-RT backend launcher:
/// 1. On Windows: attempts **WASAPI Exclusive Event-Driven** (`AudioBackendMode::WasapiExclusive`) first.
/// 2. Falls back automatically to **`cpal` WASAPI Shared / CoreAudio / PipeWire** (`AudioBackendMode::WasapiShared`).
/// 3. Falls back deterministically to **`NullClock`** (`AudioBackendMode::NullClock`) if headless / CI / locked.
pub fn launch_audio_backend(
    mut rt_core: Box<RtEngineCore>,
    requested_sample_rate: u32,
    requested_frames: u32,
    prefer_hardware: bool,
) -> ActiveAudioStream {
    let mut fallback_err: Option<String> = None;
    if prefer_hardware {
        #[cfg(target_os = "windows")]
        {
            match try_launch_wasapi_exclusive(rt_core, requested_sample_rate, requested_frames) {
                Ok(excl_stream) => return excl_stream,
                Err(returned_core) => {
                    rt_core = returned_core;
                }
            }
        }

        match try_launch_cpal_shared(rt_core, requested_sample_rate, requested_frames) {
            Ok(cpal_stream) => return cpal_stream,
            Err((returned_core, err_msg)) => {
                rt_core = returned_core;
                fallback_err = Some(err_msg);
            }
        }
    }

    rt_core.backend_mode = AudioBackendMode::NullClock;
    rt_core.set_sample_rate(requested_sample_rate);
    rt_core.buffer_frames = requested_frames;
    spawn_null_clock_stream(rt_core, requested_sample_rate, requested_frames, fallback_err)
}

/// Switches to an explicit backend mode (`WasapiExclusive`, `WasapiShared`, or `NullClock`),
/// falling back cleanly if the requested hardware mode is unavailable on this host.
pub fn launch_audio_backend_mode(
    mut rt_core: Box<RtEngineCore>,
    requested_sample_rate: u32,
    requested_frames: u32,
    target_mode: AudioBackendMode,
) -> ActiveAudioStream {
    match target_mode {
        AudioBackendMode::NullClock => {
            rt_core.backend_mode = AudioBackendMode::NullClock;
            rt_core.set_sample_rate(requested_sample_rate);
            rt_core.buffer_frames = requested_frames;
            spawn_null_clock_stream(rt_core, requested_sample_rate, requested_frames, None)
        }
        AudioBackendMode::WasapiShared
        | AudioBackendMode::CoreAudio
        | AudioBackendMode::PipeWireAlsa => {
            match try_launch_cpal_shared(rt_core, requested_sample_rate, requested_frames) {
                Ok(cpal_stream) => cpal_stream,
                Err((mut returned_core, err_msg)) => {
                    returned_core.backend_mode = AudioBackendMode::NullClock;
                    returned_core.set_sample_rate(requested_sample_rate);
                    returned_core.buffer_frames = requested_frames;
                    spawn_null_clock_stream(
                        returned_core,
                        requested_sample_rate,
                        requested_frames,
                        Some(err_msg),
                    )
                }
            }
        }
        AudioBackendMode::WasapiExclusive => {
            launch_audio_backend(rt_core, requested_sample_rate, requested_frames, true)
        }
    }
}

#[cfg(target_os = "windows")]
fn try_launch_wasapi_exclusive(
    mut rt_core: Box<RtEngineCore>,
    requested_sr: u32,
    requested_frames: u32,
) -> Result<ActiveAudioStream, Box<RtEngineCore>> {
    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_clone = Arc::clone(&stop_flag);

    let (init_tx, init_rx) = mpsc::sync_channel::<Result<(u32, u32), ()>>(1);
    let (core_tx, core_rx) = mpsc::sync_channel::<Box<RtEngineCore>>(1);

    let handle = match thread::Builder::new()
        .name("opendj-rt-wasapi-excl-t1".to_string())
        .spawn(move || {
            windows_wasapi_exclusive_thread(
                requested_sr,
                requested_frames,
                stop_clone,
                init_tx,
                core_rx,
            )
        }) {
        Ok(h) => h,
        Err(_) => return Err(rt_core),
    };

    match init_rx.recv_timeout(Duration::from_millis(1500)) {
        Ok(Ok((actual_sr, actual_frames))) => {
            rt_core.backend_mode = AudioBackendMode::WasapiExclusive;
            rt_core.sample_rate = actual_sr;
            rt_core.buffer_frames = actual_frames;
            if core_tx.send(rt_core).is_err() {
                stop_flag.store(true, Ordering::Release);
                let _ = handle.join();
                // Cannot recover core if thread died mid-handshake (practically unreachable)
                panic!("WASAPI exclusive worker dropped channel unexpectedly");
            }
            Ok(ActiveAudioStream::WasapiExclusive {
                stop_flag,
                join_handle: Some(handle),
                actual_sample_rate: actual_sr,
                actual_buffer_frames: actual_frames,
            })
        }
        _ => {
            stop_flag.store(true, Ordering::Release);
            let _ = handle.join();
            Err(rt_core)
        }
    }
}

#[cfg(target_os = "windows")]
fn windows_wasapi_exclusive_thread(
    requested_sr: u32,
    requested_frames: u32,
    stop_flag: Arc<AtomicBool>,
    init_tx: mpsc::SyncSender<Result<(u32, u32), ()>>,
    core_rx: mpsc::Receiver<Box<RtEngineCore>>,
) -> Option<Box<RtEngineCore>> {
    use windows::core::GUID;
    use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    use windows::Win32::Media::Audio::{
        eConsole, eRender, IAudioClient, IAudioRenderClient, IMMDeviceEnumerator,
        MMDeviceEnumerator, AUDCLNT_E_BUFFER_SIZE_NOT_ALIGNED, AUDCLNT_SHAREMODE_EXCLUSIVE,
        AUDCLNT_STREAMFLAGS_EVENTCALLBACK, WAVEFORMATEX, WAVEFORMATEXTENSIBLE, WAVE_FORMAT_PCM,
    };
    use windows::Win32::Media::KernelStreaming::{KSDATAFORMAT_SUBTYPE_PCM, WAVE_FORMAT_EXTENSIBLE};
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_ALL, COINIT_MULTITHREADED,
    };
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    const SUBTYPE_IEEE_FLOAT: GUID = GUID::from_u128(0x00000003_0000_0010_8000_00aa00389b71);

    #[derive(Clone, Copy)]
    enum ExclFormat {
        F32,
        I16,
    }

    fn make_f32_format(sr: u32) -> WAVEFORMATEXTENSIBLE {
        WAVEFORMATEXTENSIBLE {
            Format: WAVEFORMATEX {
                wFormatTag: WAVE_FORMAT_EXTENSIBLE as u16,
                nChannels: 2,
                nSamplesPerSec: sr,
                nAvgBytesPerSec: sr * 8,
                nBlockAlign: 8,
                wBitsPerSample: 32,
                cbSize: 22,
            },
            Samples: windows::Win32::Media::Audio::WAVEFORMATEXTENSIBLE_0 {
                wValidBitsPerSample: 32,
            },
            dwChannelMask: 0x3, // SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT
            SubFormat: SUBTYPE_IEEE_FLOAT,
        }
    }

    fn make_i16_format(sr: u32) -> WAVEFORMATEXTENSIBLE {
        WAVEFORMATEXTENSIBLE {
            Format: WAVEFORMATEX {
                wFormatTag: WAVE_FORMAT_EXTENSIBLE as u16,
                nChannels: 2,
                nSamplesPerSec: sr,
                nAvgBytesPerSec: sr * 4,
                nBlockAlign: 4,
                wBitsPerSample: 16,
                cbSize: 22,
            },
            Samples: windows::Win32::Media::Audio::WAVEFORMATEXTENSIBLE_0 {
                wValidBitsPerSample: 16,
            },
            dwChannelMask: 0x3,
            SubFormat: KSDATAFORMAT_SUBTYPE_PCM,
        }
    }

    fn make_i16_plain(sr: u32) -> WAVEFORMATEX {
        WAVEFORMATEX {
            wFormatTag: WAVE_FORMAT_PCM as u16,
            nChannels: 2,
            nSamplesPerSec: sr,
            nAvgBytesPerSec: sr * 4,
            nBlockAlign: 4,
            wBitsPerSample: 16,
            cbSize: 0,
        }
    }

    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);

        let setup_result: Result<
            (
                IAudioClient,
                IAudioRenderClient,
                windows::Win32::Foundation::HANDLE,
                u32,
                u32,
                ExclFormat,
            ),
            (),
        > = (|| {
            let enumerator: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL).map_err(|_| ())?;
            let endpoint = enumerator
                .GetDefaultAudioEndpoint(eRender, eConsole)
                .map_err(|_| ())?;
            let mut client: IAudioClient = endpoint.Activate(CLSCTX_ALL, None).map_err(|_| ())?;

            // Candidate formats in priority order: 48k/requested F32 -> 48k/requested I16 Extensible -> I16 Plain
            let sr_candidates = if requested_sr == 48_000 {
                [48_000_u32, 44_100_u32]
            } else {
                [requested_sr, 48_000_u32]
            };

            let mut chosen_sr = 0_u32;
            let mut chosen_kind = ExclFormat::F32;
            let mut fmt_ext = make_f32_format(requested_sr);
            let mut fmt_plain = make_i16_plain(requested_sr);
            let mut use_plain = false;
            let mut found = false;

            'outer: for &sr in &sr_candidates {
                let f32_ext = make_f32_format(sr);
                if client
                    .IsFormatSupported(
                        AUDCLNT_SHAREMODE_EXCLUSIVE,
                        &f32_ext.Format as *const WAVEFORMATEX,
                        None,
                    )
                    .is_ok()
                {
                    chosen_sr = sr;
                    chosen_kind = ExclFormat::F32;
                    fmt_ext = f32_ext;
                    use_plain = false;
                    found = true;
                    break 'outer;
                }

                let i16_ext = make_i16_format(sr);
                if client
                    .IsFormatSupported(
                        AUDCLNT_SHAREMODE_EXCLUSIVE,
                        &i16_ext.Format as *const WAVEFORMATEX,
                        None,
                    )
                    .is_ok()
                {
                    chosen_sr = sr;
                    chosen_kind = ExclFormat::I16;
                    fmt_ext = i16_ext;
                    use_plain = false;
                    found = true;
                    break 'outer;
                }

                let i16_pl = make_i16_plain(sr);
                if client
                    .IsFormatSupported(
                        AUDCLNT_SHAREMODE_EXCLUSIVE,
                        &i16_pl as *const WAVEFORMATEX,
                        None,
                    )
                    .is_ok()
                {
                    chosen_sr = sr;
                    chosen_kind = ExclFormat::I16;
                    fmt_plain = i16_pl;
                    use_plain = true;
                    found = true;
                    break 'outer;
                }
            }

            if !found {
                return Err(());
            }

            let mut default_period = 0_i64;
            let mut min_period = 0_i64;
            client
                .GetDevicePeriod(Some(&mut default_period), Some(&mut min_period))
                .map_err(|_| ())?;

            let req_hns = ((requested_frames as i64) * 10_000_000) / (chosen_sr as i64);
            let period_hns = req_hns.max(min_period.max(10_000));

            let fmt_ptr: *const WAVEFORMATEX = if use_plain {
                &fmt_plain
            } else {
                &fmt_ext.Format
            };

            let init_res = client.Initialize(
                AUDCLNT_SHAREMODE_EXCLUSIVE,
                AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                period_hns,
                period_hns,
                fmt_ptr,
                None,
            );

            if let Err(err) = init_res {
                if err.code() == AUDCLNT_E_BUFFER_SIZE_NOT_ALIGNED {
                    let aligned_frames = client.GetBufferSize().map_err(|_| ())?;
                    drop(client);
                    client = endpoint.Activate(CLSCTX_ALL, None).map_err(|_| ())?;
                    let aligned_hns =
                        ((10_000_000.0 * (aligned_frames as f64) / (chosen_sr as f64)) + 0.5)
                            as i64;
                    client
                        .Initialize(
                            AUDCLNT_SHAREMODE_EXCLUSIVE,
                            AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                            aligned_hns,
                            aligned_hns,
                            fmt_ptr,
                            None,
                        )
                        .map_err(|_| ())?;
                } else {
                    return Err(());
                }
            }

            let event = CreateEventW(None, false, false, None).map_err(|_| ())?;
            if let Err(_) = client.SetEventHandle(event) {
                let _ = CloseHandle(event);
                return Err(());
            }

            let actual_frames = client.GetBufferSize().map_err(|_| ())?;
            let render_client: IAudioRenderClient = match client.GetService() {
                Ok(rc) => rc,
                Err(_) => {
                    let _ = CloseHandle(event);
                    return Err(());
                }
            };

            Ok((
                client,
                render_client,
                event,
                chosen_sr,
                actual_frames,
                chosen_kind,
            ))
        })();

        let (client, render_client, event, actual_sr, actual_frames, fmt_kind) = match setup_result
        {
            Ok(ok) => ok,
            Err(()) => {
                let _ = init_tx.send(Err(()));
                CoUninitialize();
                return None;
            }
        };

        let mut mmcss_done = false;
        let mut mmcss_handle: isize = 0;
        elevate_current_thread_pro_audio_once(&mut mmcss_done, &mut mmcss_handle);

        // Pre-allocate f32 scratch buffer before entering RT render loop
        let mut f32_scratch = vec![0.0_f32; (actual_frames as usize) * 2];

        if init_tx.send(Ok((actual_sr, actual_frames))).is_err() {
            let _ = CloseHandle(event);
            CoUninitialize();
            return None;
        }

        let Ok(mut rt_core) = core_rx.recv() else {
            let _ = CloseHandle(event);
            CoUninitialize();
            return None;
        };

        // Prime initial silence buffer before Start() per WASAPI Exclusive contract
        if let Ok(buf_ptr) = render_client.GetBuffer(actual_frames) {
            let byte_len = (actual_frames as usize)
                * match fmt_kind {
                    ExclFormat::F32 => 8,
                    ExclFormat::I16 => 4,
                };
            std::ptr::write_bytes(buf_ptr, 0, byte_len);
            let _ = render_client.ReleaseBuffer(actual_frames, 0);
        }

        if client.Start().is_err() {
            let _ = CloseHandle(event);
            CoUninitialize();
            return Some(rt_core);
        }

        // === HARD-RT WASAPI EXCLUSIVE EVENT-DRIVEN LOOP (ZERO ALLOCS, ZERO LOCKS) ===
        while !stop_flag.load(Ordering::Acquire) {
            let wait_res = WaitForSingleObject(event, 50);
            if wait_res != WAIT_OBJECT_0 {
                continue;
            }
            if let Ok(buf_ptr) = render_client.GetBuffer(actual_frames) {
                let total_samples = (actual_frames as usize) * 2;
                match fmt_kind {
                    ExclFormat::F32 => {
                        let out_slice =
                            std::slice::from_raw_parts_mut(buf_ptr as *mut f32, total_samples);
                        rt_core.process_interleaved_timed(out_slice, 2);
                    }
                    ExclFormat::I16 => {
                        rt_core.process_interleaved_timed(&mut f32_scratch[..total_samples], 2);
                        let out_i16 =
                            std::slice::from_raw_parts_mut(buf_ptr as *mut i16, total_samples);
                        for i in 0..total_samples {
                            let s = (f32_scratch[i].clamp(-1.0, 1.0) * 32767.0) as i16;
                            out_i16[i] = s;
                        }
                    }
                }
                let _ = render_client.ReleaseBuffer(actual_frames, 0);
            }
        }

        let _ = client.Stop();
        let _ = CloseHandle(event);
        CoUninitialize();
        Some(rt_core)
    }
}

fn render_cpal_f32(
    core: &mut RtEngineCore,
    data: &mut [f32],
    ch_usize: usize,
    req_f: usize,
) {
    let os_frames = data.len() / ch_usize.max(1);
    let os_budget_us =
        ((os_frames as u64 * 1_000_000) / (core.sample_rate.max(1) as u64)) as u32;
    let cb_t0 = Instant::now();
    let step_samples = (req_f * ch_usize).max(ch_usize).max(1);
    for chunk in data.chunks_mut(step_samples) {
        let chunk_t0 = Instant::now();
        core.process_interleaved_pure(chunk, ch_usize);
        let chunk_us = chunk_t0.elapsed().as_micros() as u32;
        // Record 128-frame DSP slice latency without false XRUN against larger OS shared quantum
        core.shared_atomics.record_callback_us(chunk_us, u32::MAX);
    }
    let total_cb_us = cb_t0.elapsed().as_micros() as u32;
    if total_cb_us > os_budget_us.max(1) {
        core.shared_atomics.xruns.fetch_add(1, Ordering::Relaxed);
    }
}

fn try_launch_cpal_shared(
    mut rt_core: Box<RtEngineCore>,
    requested_sr: u32,
    requested_frames: u32,
) -> Result<ActiveAudioStream, (Box<RtEngineCore>, String)> {
    let host = cpal::default_host();
    let Some(device) = host.default_output_device() else {
        return Err((rt_core, "No default audio output device found".to_string()));
    };
    let Some((channels, sr, sample_format, supports_fixed)) =
        pick_best_device_config(&device, requested_sr, requested_frames)
    else {
        return Err((
            rt_core,
            "No compatible F32/I16/U16 output stream config found on default device".to_string(),
        ));
    };

    let platform_mode = if cfg!(target_os = "windows") {
        AudioBackendMode::WasapiShared
    } else if cfg!(target_os = "macos") {
        AudioBackendMode::CoreAudio
    } else {
        AudioBackendMode::PipeWireAlsa
    };

    let cfg = StreamConfig {
        channels,
        sample_rate: SampleRate(sr),
        buffer_size: if supports_fixed {
            BufferSize::Fixed(requested_frames)
        } else {
            BufferSize::Default
        },
    };

    rt_core.backend_mode = platform_mode;
    rt_core.set_sample_rate(sr);
    rt_core.buffer_frames = requested_frames;

    // Ownership-safe AtomicPtr bridge: `rt_core` is only published AFTER `build_output_stream` succeeds!
    let rt_ptr = Arc::new(AtomicPtr::<RtEngineCore>::new(std::ptr::null_mut()));
    let ch_usize = channels.max(1) as usize;
    let req_f = requested_frames as usize;

    let stream = match sample_format {
        SampleFormat::F32 => {
            let rt_ptr_cb = Arc::clone(&rt_ptr);
            let mut mmcss_done = false;
            let mut mmcss_handle: isize = 0;
            device.build_output_stream(
                &cfg,
                move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                    elevate_current_thread_pro_audio_once(&mut mmcss_done, &mut mmcss_handle);
                    let raw = rt_ptr_cb.load(Ordering::Acquire);
                    if raw.is_null() {
                        data.fill(0.0);
                        return;
                    }
                    let core = unsafe { &mut *raw };
                    render_cpal_f32(core, data, ch_usize, req_f);
                },
                |_err| {},
                None,
            )
        }
        SampleFormat::I16 => {
            let rt_ptr_cb = Arc::clone(&rt_ptr);
            let mut mmcss_done = false;
            let mut mmcss_handle: isize = 0;
            let mut f32_scratch = vec![0.0_f32; 8192 * ch_usize];
            device.build_output_stream(
                &cfg,
                move |data: &mut [i16], _: &cpal::OutputCallbackInfo| {
                    elevate_current_thread_pro_audio_once(&mut mmcss_done, &mut mmcss_handle);
                    let raw = rt_ptr_cb.load(Ordering::Acquire);
                    if raw.is_null() {
                        data.fill(0);
                        return;
                    }
                    let n = data.len();
                    if f32_scratch.len() < n {
                        f32_scratch.resize(n, 0.0);
                    }
                    let core = unsafe { &mut *raw };
                    render_cpal_f32(core, &mut f32_scratch[..n], ch_usize, req_f);
                    for (dst, &src) in data.iter_mut().zip(f32_scratch[..n].iter()) {
                        *dst = (src.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                    }
                },
                |_err| {},
                None,
            )
        }
        SampleFormat::U16 => {
            let rt_ptr_cb = Arc::clone(&rt_ptr);
            let mut mmcss_done = false;
            let mut mmcss_handle: isize = 0;
            let mut f32_scratch = vec![0.0_f32; 8192 * ch_usize];
            device.build_output_stream(
                &cfg,
                move |data: &mut [u16], _: &cpal::OutputCallbackInfo| {
                    elevate_current_thread_pro_audio_once(&mut mmcss_done, &mut mmcss_handle);
                    let raw = rt_ptr_cb.load(Ordering::Acquire);
                    if raw.is_null() {
                        data.fill(32768);
                        return;
                    }
                    let n = data.len();
                    if f32_scratch.len() < n {
                        f32_scratch.resize(n, 0.0);
                    }
                    let core = unsafe { &mut *raw };
                    render_cpal_f32(core, &mut f32_scratch[..n], ch_usize, req_f);
                    for (dst, &src) in data.iter_mut().zip(f32_scratch[..n].iter()) {
                        *dst = ((src.clamp(-1.0, 1.0) * 0.5 + 0.5) * 65535.0).round() as u16;
                    }
                },
                |_err| {},
                None,
            )
        }
        other => {
            return Err((
                rt_core,
                format!("Unsupported cpal sample format: {other:?}"),
            ));
        }
    };

    let stream = match stream {
        Ok(s) => s,
        Err(e) => return Err((rt_core, format!("build_output_stream failed: {e}"))),
    };

    let boxed_ptr = Box::into_raw(rt_core);
    rt_ptr.store(boxed_ptr, Ordering::Release);

    if let Err(e) = stream.play() {
        drop(stream);
        let reclaimed_ptr = rt_ptr.swap(std::ptr::null_mut(), Ordering::AcqRel);
        let recovered = unsafe { Box::from_raw(reclaimed_ptr) };
        return Err((recovered, format!("stream.play failed: {e}")));
    }

    Ok(ActiveAudioStream::Cpal {
        stream: Some(stream),
        rt_core_ptr: rt_ptr,
        mode: platform_mode,
        actual_sample_rate: sr,
        actual_buffer_frames: requested_frames,
    })
}

fn supports_fixed_frames(buf: &cpal::SupportedBufferSize, requested_frames: u32) -> bool {
    match buf {
        cpal::SupportedBufferSize::Range { min, max } => {
            requested_frames >= *min && requested_frames <= *max
        }
        cpal::SupportedBufferSize::Unknown => false,
    }
}

fn pick_best_device_config(
    device: &cpal::Device,
    requested_sr: u32,
    requested_frames: u32,
) -> Option<(u16, u32, SampleFormat, bool)> {
    // 1. Prefer exact stereo F32 at requested_sr (48,000 Hz) if supported cleanly (critical for Mac speakers at 44.1 kHz default!)
    if let Ok(configs) = device.supported_output_configs() {
        for range in configs {
            if range.sample_format() == SampleFormat::F32
                && range.channels() == 2
                && requested_sr >= range.min_sample_rate().0
                && requested_sr <= range.max_sample_rate().0
            {
                let fixed = supports_fixed_frames(range.buffer_size(), requested_frames);
                return Some((2, requested_sr, SampleFormat::F32, fixed));
            }
        }
    }

    // 2. Fall back to device default config if F32, I16, or U16
    if let Ok(def) = device.default_output_config() {
        let fmt = def.sample_format();
        if matches!(fmt, SampleFormat::F32 | SampleFormat::I16 | SampleFormat::U16) {
            let sr = def.sample_rate().0;
            let fixed = supports_fixed_frames(def.buffer_size(), requested_frames);
            return Some((def.channels(), sr, fmt, fixed));
        }
    }

    // 3. Last resort: pick any F32, I16, or U16 config (preferring stereo and closest sample rate)
    if let Ok(configs) = device.supported_output_configs() {
        let mut best: Option<(u8, u16, u32, SampleFormat, bool)> = None;
        for range in configs {
            let fmt = range.sample_format();
            let fmt_rank = match fmt {
                SampleFormat::F32 => 0_u8,
                SampleFormat::I16 => 1_u8,
                SampleFormat::U16 => 2_u8,
                _ => continue,
            };
            let ch_penalty = if range.channels() == 2 {
                0_u8
            } else if range.channels() > 2 {
                1_u8
            } else {
                2_u8
            };
            let sr = requested_sr.clamp(range.min_sample_rate().0, range.max_sample_rate().0);
            let sr_penalty = if sr == requested_sr { 0_u8 } else { 3_u8 };
            let rank = fmt_rank * 10 + ch_penalty * 2 + sr_penalty;
            let fixed = supports_fixed_frames(range.buffer_size(), requested_frames);
            if best.map(|b| rank < b.0).unwrap_or(true) {
                best = Some((rank, range.channels(), sr, fmt, fixed));
            }
        }
        if let Some((_, ch, sr, fmt, fixed)) = best {
            return Some((ch, sr, fmt, fixed));
        }
    }
    None
}

fn spawn_null_clock_stream(
    mut rt_core: Box<RtEngineCore>,
    sample_rate: u32,
    buffer_frames: u32,
    last_error: Option<String>,
) -> ActiveAudioStream {
    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_clone = Arc::clone(&stop_flag);

    let join_handle = thread::Builder::new()
        .name("opendj-rt-nullclock-t1".to_string())
        .spawn(move || {
            let mut mmcss_done = false;
            let mut mmcss_handle: isize = 0;
            elevate_current_thread_pro_audio_once(&mut mmcss_done, &mut mmcss_handle);

            let frames = buffer_frames.max(32) as usize;
            let mut scratch_out = vec![0.0_f32; frames * 2];
            let period_ns = ((frames as u64) * 1_000_000_000) / (sample_rate.max(8000) as u64);
            let period = Duration::from_nanos(period_ns);
            let mut next_tick = Instant::now() + period;

            while !stop_clone.load(Ordering::Acquire) {
                rt_core.process_interleaved_timed(&mut scratch_out, 2);

                let now = Instant::now();
                if next_tick > now {
                    let rem = next_tick - now;
                    if rem > Duration::from_micros(1500) {
                        thread::sleep(rem - Duration::from_micros(1000));
                    }
                    while Instant::now() < next_tick {
                        std::hint::spin_loop();
                    }
                }
                next_tick += period;
                let after = Instant::now();
                if after > next_tick + period * 4 {
                    next_tick = after + period;
                }
            }
            Some(rt_core)
        })
        .expect("failed to spawn NullClock RT thread");

    ActiveAudioStream::NullClock {
        stop_flag,
        join_handle: Some(join_handle),
        sample_rate,
        buffer_frames,
        last_error,
    }
}
