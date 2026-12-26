#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace autodub::dsp {

std::vector<float> polyphase_resample(std::span<const float> signal,
                                      int src_rate,
                                      int dst_rate,
                                      std::size_t num_taps_per_phase = 16);

}  // namespace autodub::dsp
