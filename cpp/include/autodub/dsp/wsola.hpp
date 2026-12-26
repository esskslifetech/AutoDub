#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace autodub::dsp {

// Stretch or compress audio by `duration_ratio` (out_len / in_len).
// e.g. duration_ratio = 0.85 compresses duration by 15% (faster speech).
//      duration_ratio = 1.15 expands duration by 15% (slower speech).
std::vector<float> wsola_stretch(std::span<const float> signal,
                                 double duration_ratio,
                                 int sample_rate = 48000,
                                 std::size_t target_samples = 0);

}  // namespace autodub::dsp
