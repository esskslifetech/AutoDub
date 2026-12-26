#pragma once

#include "autodub/timeline/gap_map.hpp"
#include "autodub/timeline/segment.hpp"
#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace autodub::timeline {

struct FitterConfig {
    int sample_rate{48000};
    double lock_tolerance_ms{40.0};
    double l3_min_ratio{0.85};        // max 15% compression
    double l3_max_ratio{1.15};        // max 15% expansion
    std::string l3_algorithm{"wsola"}; // "wsola", "phase_vocoder", or "psola"
    double l4_min_silence_ms{120.0};
    double l4_max_steal_ratio{0.40};
    double l5_crossfade_ms{20.0};
    // L2.5 PauseSqueeze: compress internal pauses before touching any phones.
    bool enable_pause_squeeze{true};
    double pause_max_ms{120.0};
    double pause_target_ms{75.0};
    double breath_keep_ratio{0.70};
    // L3 PhonemeElastic bounds (used when l3_algorithm == "elastic").
    double elastic_min_ratio{0.80};
    double elastic_max_ratio{1.25};
};

struct FitResult {
    std::string utt_id;
    FitStrategy strategy{FitStrategy::FIT_NONE};
    float fit_ratio{1.0f};            // target_duration / synth_duration (e.g. 0.85 = compressed 15%)
    double locked_start_sec{0.0};
    double locked_end_sec{0.0};
    double synth_duration_sec{0.0};
    double final_duration_sec{0.0};
    double borrowed_lead_ms{0.0};
    double borrowed_trail_ms{0.0};
    double start_drift_ms{0.0};
    double end_drift_ms{0.0};
    bool needs_review{false};
    std::vector<float> fitted_audio;
};

class TimelineFitter {
public:
    explicit TimelineFitter(FitterConfig config = {});

    FitResult fit_segment(const std::string& utt_id,
                          std::size_t utt_index,
                          double src_start_sec,
                          double src_end_sec,
                          std::span<const float> synth_audio,
                          GapMap& gap_map,
                          bool was_l1_redecoded = false,
                          bool was_l2_duration_scaled = false) const;

    const FitterConfig& config() const noexcept { return cfg_; }

private:
    std::vector<float> run_stretch(std::span<const float> audio,
                                   double ratio,
                                   std::size_t target_samples) const;

    FitterConfig cfg_;
};

}  // namespace autodub::timeline
