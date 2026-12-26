#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace autodub::dsp {

struct WorldAnalysis {
    int sample_rate{48000};
    double frame_period_ms{10.0};  // 100 Hz frame grid
    std::vector<float> f0_contour;
    std::vector<float> energy_contour;
    float mean_f0{0.0f};
    std::vector<float> spectral_tilt;  // 16-band log-mel envelope summary
};

// Analyze pitch (F0), frame energy, and spectral envelope on a 100 Hz grid
WorldAnalysis world_analyze(std::span<const float> signal,
                            int sample_rate = 48000,
                            double frame_period_ms = 10.0,
                            float f0_floor_hz = 65.0f,
                            float f0_ceil_hz = 500.0f);

// Transfer prosody (F0 contour shape + energy dynamics + speaker spectral envelope)
// from `source_analysis` to `synth_signal`.
std::vector<float> world_transfer_prosody(std::span<const float> synth_signal,
                                          const WorldAnalysis& source_analysis,
                                          float target_speaker_mean_f0 = 0.0f,
                                          float pitch_strength = 0.85f,
                                          float energy_strength = 0.75f,
                                          int sample_rate = 48000);

}  // namespace autodub::dsp
