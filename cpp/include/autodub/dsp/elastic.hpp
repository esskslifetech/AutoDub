#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace autodub::dsp {

// A phoneme-like stretch region: sample span + elasticity (0..1).
// Vowels are elastic (1.0), nasals 0.7, fricatives 0.3, stops 0.15.
struct ElasticRegion {
    std::size_t start{0};
    std::size_t length{0};
    float elasticity{1.0f};
};

// Classify 10 ms frames into phoneme-like regions from the waveform itself
// (RMS + zero-crossing rate + onset bursts). Used when no phoneme map is given.
std::vector<ElasticRegion> classify_elastic_regions(std::span<const float> audio,
                                                    int sample_rate);

// Weighted least-squares region ratios in the log domain:
//   minimize sum_i (log r_i)^2 / w_i   s.t. sum_i L_i r_i = target_samples
// Solved exactly by bisection on the Lagrange multiplier, clamped to
// [min_ratio, max_ratio] per region.
std::vector<double> solve_elastic_ratios(std::span<const ElasticRegion> regions,
                                         std::size_t target_samples,
                                         double min_ratio = 0.80,
                                         double max_ratio = 1.25);

// Region-wise WSOLA with equal-power boundary crossfades. Output is exactly
// `target_samples` long. Same total compression as plain WSOLA, but plosive
// transients and sibilants stay crisp because they are barely stretched.
std::vector<float> phoneme_elastic_stretch(std::span<const float> audio,
                                           std::span<const ElasticRegion> regions,
                                           std::size_t target_samples,
                                           int sample_rate,
                                           double min_ratio = 0.80,
                                           double max_ratio = 1.25);

// Compress internal pauses longer than `max_pause_ms` toward `target_pause_ms`
// before touching any phones. Breath-like pauses (broadband, high ZCR) keep at
// least `breath_keep_ratio` of their length.
std::vector<float> pause_squeeze(std::span<const float> audio,
                                 int sample_rate,
                                 double max_pause_ms = 120.0,
                                 double target_pause_ms = 75.0,
                                 double breath_keep_ratio = 0.70);

}  // namespace autodub::dsp
