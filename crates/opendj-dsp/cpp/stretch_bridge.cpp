/*
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Thin C-ABI bridge for MIT-licensed Signalsmith Stretch (Geraint Luff / Signalsmith Audio Ltd.).
 * All internal STFT, peak, formant, and prediction vectors are pre-allocated during
 * opendj_stretch_create / opendj_stretch_configure so real-time audio callbacks perform
 * zero heap allocations or deallocations.
 */

#define _USE_MATH_DEFINES
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>

#include "signalsmith-stretch.h"

struct OpenDjStretchHandle {
    signalsmith::stretch::SignalsmithStretch<float> impl;

    explicit OpenDjStretchHandle(long seed) : impl(seed) {}
};

extern "C" {

OpenDjStretchHandle* opendj_stretch_create(int channels, float sample_rate, int split_computation) {
    OpenDjStretchHandle* handle = new (std::nothrow) OpenDjStretchHandle(0x4F50444AL);
    if (!handle) {
        return nullptr;
    }
    handle->impl.presetDefault(channels, sample_rate, split_computation != 0);
    return handle;
}

void opendj_stretch_destroy(OpenDjStretchHandle* handle) {
    delete handle;
}

void opendj_stretch_configure(
    OpenDjStretchHandle* handle,
    int channels,
    int block_samples,
    int interval_samples,
    int split_computation
) {
    if (!handle) return;
    handle->impl.configure(channels, block_samples, interval_samples, split_computation != 0);
}

void opendj_stretch_reset(OpenDjStretchHandle* handle) {
    if (!handle) return;
    handle->impl.reset();
}

int opendj_stretch_input_latency(const OpenDjStretchHandle* handle) {
    if (!handle) return 0;
    return handle->impl.inputLatency();
}

int opendj_stretch_output_latency(const OpenDjStretchHandle* handle) {
    if (!handle) return 0;
    return handle->impl.outputLatency();
}

int opendj_stretch_seek_length(const OpenDjStretchHandle* handle) {
    if (!handle) return 0;
    return handle->impl.seekLength();
}

void opendj_stretch_set_transpose_semitones(
    OpenDjStretchHandle* handle,
    float semitones,
    float tonality_limit
) {
    if (!handle) return;
    handle->impl.setTransposeSemitones(semitones, tonality_limit);
}

void opendj_stretch_set_formant_semitones(
    OpenDjStretchHandle* handle,
    float semitones,
    int compensate_pitch
) {
    if (!handle) return;
    handle->impl.setFormantSemitones(semitones, compensate_pitch != 0);
}

void opendj_stretch_set_formant_base(OpenDjStretchHandle* handle, float base_freq_norm) {
    if (!handle) return;
    handle->impl.setFormantBase(base_freq_norm);
}

void opendj_stretch_seek_stereo(
    OpenDjStretchHandle* handle,
    const float* left_in,
    const float* right_in,
    int input_samples,
    double playback_rate
) {
    if (!handle || !left_in || !right_in || input_samples <= 0) return;
    const float* inputs[2] = {left_in, right_in};
    handle->impl.seek(inputs, input_samples, playback_rate);
}

void opendj_stretch_process_stereo(
    OpenDjStretchHandle* handle,
    const float* left_in,
    const float* right_in,
    int input_samples,
    float* left_out,
    float* right_out,
    int output_samples
) {
    if (!handle || !left_out || !right_out || output_samples <= 0) return;
    static const float kZeroSample = 0.0f;
    const float* inputs[2] = {
        (left_in && input_samples > 0) ? left_in : &kZeroSample,
        (right_in && input_samples > 0) ? right_in : &kZeroSample
    };
    float* outputs[2] = {left_out, right_out};
    handle->impl.process(inputs, input_samples < 0 ? 0 : input_samples, outputs, output_samples);
}

} // extern "C"
