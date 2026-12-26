#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace autodub::dsp {

// Estimate pitch epoch marks (glottal closure instants) in sample indices
std::vector<std::size_t> estimate_pitch_marks(std::span<const float> signal,
                                              int sample_rate = 48000,
                                              float f0_floor_hz = 75.0f,
                                              float f0_ceil_hz = 450.0f);

// Pitch-Synchronous Overlap-Add (TD-PSOLA) for F0-aware duration & pitch modification
std::vector<float> psola_transform(std::span<const float> signal,
                                   double duration_ratio = 1.0,
                                   double pitch_scale = 1.0,
                                   int sample_rate = 48000,
                                   std::size_t target_samples = 0);

}  // namespace autodub::dsp
