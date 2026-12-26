#include "autodub/audio/mix.hpp"
#include "autodub/dsp/fades.hpp"
#include "autodub/dsp/loudness.hpp"

#include <algorithm>
#include <cmath>

namespace autodub::audio {

std::vector<float> mix_multitrack(std::span<const float> bg_stem,
                                  std::span<const float> source_vocal_stem,
                                  const std::vector<PlacedSegment>& segments,
                                  const MixConfig& cfg) {
    const int sr = std::max(1, cfg.sample_rate);
    std::size_t total_samples = std::max(bg_stem.size(), source_vocal_stem.size());
    for (const auto& seg : segments) {
        const std::size_t s_start = static_cast<std::size_t>(
            std::max<long long>(0LL, std::llround(seg.start_sec * sr)));
        total_samples = std::max(total_samples, s_start + seg.samples.size());
    }
    if (total_samples == 0) return {};

    std::vector<float> dub_bus(total_samples, 0.0f);
    std::vector<float> duck_mask(total_samples, 1.0f);

    const std::size_t fade_len = static_cast<std::size_t>(
        std::max<long long>(1LL, std::llround(sr * (cfg.crossfade_ms / 1000.0))));
    const float normal_duck_gain = std::pow(10.0f, cfg.duck_attenuation_db / 20.0f);
    const float overflow_duck_gain = std::pow(10.0f, cfg.overflow_duck_db / 20.0f);

    for (const auto& seg : segments) {
        if (seg.samples.empty()) continue;
        std::vector<float> clip = seg.samples;
        autodub::dsp::apply_fade_in(clip, std::min(fade_len, clip.size() / 6),
                                    autodub::dsp::FadeCurve::EQUAL_POWER);
        autodub::dsp::apply_fade_out(clip, std::min(fade_len, clip.size() / 6),
                                     autodub::dsp::FadeCurve::EQUAL_POWER);

        const std::size_t start_idx = static_cast<std::size_t>(
            std::max<long long>(0LL, std::llround(seg.start_sec * sr)));
        const float target_duck = seg.is_overflow ? overflow_duck_gain : normal_duck_gain;

        for (std::size_t i = 0; i < clip.size() && (start_idx + i) < total_samples; ++i) {
            dub_bus[start_idx + i] += clip[i];
            if (cfg.duck_bg) {
                duck_mask[start_idx + i] = std::min(duck_mask[start_idx + i], target_duck);
            }
        }
    }

    // Normalize dub vocal bus to target LUFS (-16 LUFS default) + dub_gain_db
    dub_bus = autodub::dsp::normalize_loudness_r128(dub_bus, cfg.dub_target_lufs, -1.0f, sr);
    const float dub_linear = std::pow(10.0f, cfg.dub_gain_db / 20.0f);

    // Smooth ducking envelope (15 ms attack, 160 ms release)
    const float attack_coeff = std::exp(-1.0f / std::max(1.0f, sr * 0.015f));
    const float release_coeff = std::exp(-1.0f / std::max(1.0f, sr * 0.160f));
    float env = 1.0f;

    const float bg_linear = std::pow(10.0f, cfg.bg_gain_db / 20.0f);
    const float src_linear = cfg.keep_source_stem
                                 ? std::pow(10.0f, cfg.source_stem_gain_db / 20.0f)
                                 : 0.0f;

    std::vector<float> out(total_samples, 0.0f);
    for (std::size_t i = 0; i < total_samples; ++i) {
        const float target = duck_mask[i];
        if (target < env) {
            env = attack_coeff * env + (1.0f - attack_coeff) * target;
        } else {
            env = release_coeff * env + (1.0f - release_coeff) * target;
        }

        const float bg_s = (i < bg_stem.size()) ? (bg_stem[i] * bg_linear * env) : 0.0f;
        const float src_s = (i < source_vocal_stem.size())
                                ? (source_vocal_stem[i] * src_linear * env)
                                : 0.0f;
        const float dub_s = dub_bus[i] * dub_linear;

        out[i] = std::clamp(bg_s + src_s + dub_s, -0.995f, 0.995f);
    }

    return out;
}

}  // namespace autodub::audio
