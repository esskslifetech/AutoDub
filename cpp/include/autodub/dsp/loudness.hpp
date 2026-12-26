#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace autodub::dsp {

struct LoudnessReport {
    float integrated_lufs{-70.0f};
    float short_term_max_lufs{-70.0f};
    float true_peak_dbfs{-90.0f};
};

// Compute ITU-R BS.1770-4 / EBU R128 integrated loudness (LUFS) & peak
LoudnessReport measure_loudness_r128(std::span<const float> signal,
                                     int sample_rate = 48000);

// Normalize signal to `target_lufs` (e.g. -23.0 or -16.0 LUFS) with true-peak ceiling
std::vector<float> normalize_loudness_r128(std::span<const float> signal,
                                           float target_lufs = -23.0f,
                                           float max_true_peak_dbfs = -1.0f,
                                           int sample_rate = 48000);

}  // namespace autodub::dsp
