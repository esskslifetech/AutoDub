#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace autodub::dsp {

std::vector<float> phase_vocoder_stretch(std::span<const float> signal,
                                         double duration_ratio,
                                         std::size_t n_fft = 1024,
                                         std::size_t hop_length = 256,
                                         std::size_t target_samples = 0);

}  // namespace autodub::dsp
