#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace autodub::audio {

struct PlacedSegment {
    double start_sec{0.0};
    double end_sec{0.0};
    bool is_overflow{false};
    std::vector<float> samples;
};

struct MixConfig {
    int sample_rate{48000};
    bool duck_bg{true};
    float bg_gain_db{-6.0f};
    float dub_gain_db{0.0f};
    float dub_target_lufs{-16.0f};
    float duck_attenuation_db{-9.5f};
    float overflow_duck_db{-14.0f};
    double crossfade_ms{20.0};
    bool keep_source_stem{false};
    float source_stem_gain_db{-22.0f};
};

// Render multitrack mix of background bed, optional source vocal bed, and placed dub segments
std::vector<float> mix_multitrack(std::span<const float> bg_stem,
                                  std::span<const float> source_vocal_stem,
                                  const std::vector<PlacedSegment>& segments,
                                  const MixConfig& cfg = {});

}  // namespace autodub::audio
