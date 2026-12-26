#include "autodub/dsp/elastic.hpp"

#include "autodub/dsp/fades.hpp"
#include "autodub/dsp/wsola.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace autodub::dsp {
namespace {

constexpr double kFrameSec = 0.010;

struct FrameStats {
    std::vector<float> rms;
    std::vector<float> zcr;
};

FrameStats frame_stats(std::span<const float> audio, int sample_rate) {
    FrameStats out;
    const std::size_t hop = std::max<std::size_t>(1, static_cast<std::size_t>(sample_rate * kFrameSec));
    const std::size_t n = audio.size() / hop;
    out.rms.resize(n);
    out.zcr.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        const float* p = audio.data() + i * hop;
        double energy = 0.0;
        std::size_t crossings = 0;
        for (std::size_t j = 0; j < hop; ++j) {
            energy += static_cast<double>(p[j]) * p[j];
            if (j > 0 && ((p[j - 1] >= 0.0f) != (p[j] >= 0.0f))) ++crossings;
        }
        out.rms[i] = static_cast<float>(std::sqrt(energy / static_cast<double>(hop)));
        out.zcr[i] = static_cast<float>(crossings) / static_cast<float>(hop);
    }
    return out;
}

float percentile(std::vector<float> values, double q) {
    if (values.empty()) return 0.0f;
    const std::size_t idx = std::min(values.size() - 1,
                                    static_cast<std::size_t>(q * static_cast<double>(values.size() - 1)));
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(idx), values.end());
    return values[idx];
}

struct FrameLevels {
    float silence_thr{0.0f};
    float active_rms{0.0f};
    bool has_pauses{false};
};

// A pause detector must first prove that the clip *has* pauses.  Using
// ``p10 * 1.5`` as the floor made a steady vowel/tone look entirely silent
// (every frame was below 1.5x its own 10th percentile), which collapsed long
// clips.  Compare a low percentile to the loud reference instead: without real
// dynamic range there is no pause to squeeze, and the caller leaves audio alone.
FrameLevels frame_levels(const FrameStats& stats) {
    const float low = percentile(stats.rms, 0.05);
    const float loud = percentile(stats.rms, 0.90);
    if (loud <= 1e-7f) return {1.0f, 0.0f, false};
    const bool has_pauses = low < 0.30f * loud;
    if (!has_pauses) return {0.0f, loud, false};
    const float thr = std::min(std::max(low * 1.5f + 1e-6f, 0.05f * loud), 0.25f * loud);
    return {thr, loud, true};
}

enum class PhoneClass { SILENCE, STOP, FRICATIVE, NASAL, VOWEL };

float class_elasticity(PhoneClass c) {
    switch (c) {
        case PhoneClass::SILENCE: return 0.10f;
        case PhoneClass::STOP: return 0.15f;
        case PhoneClass::FRICATIVE: return 0.30f;
        case PhoneClass::NASAL: return 0.70f;
        case PhoneClass::VOWEL: return 1.00f;
    }
    return 1.0f;
}

}  // namespace

std::vector<ElasticRegion> classify_elastic_regions(std::span<const float> audio,
                                                    int sample_rate) {
    std::vector<ElasticRegion> regions;
    if (audio.size() < 64 || sample_rate <= 0) return regions;

    const FrameStats stats = frame_stats(audio, sample_rate);
    if (stats.rms.empty()) return regions;

    const FrameLevels levels = frame_levels(stats);
    const float active_rms = levels.active_rms;
    const float silence_thr = levels.silence_thr;

    std::vector<PhoneClass> labels(stats.rms.size());
    for (std::size_t i = 0; i < stats.rms.size(); ++i) {
        if (stats.rms[i] < silence_thr) {
            labels[i] = PhoneClass::SILENCE;
        } else if (stats.zcr[i] > 0.30f) {
            labels[i] = PhoneClass::FRICATIVE;
        } else if (stats.zcr[i] > 0.14f) {
            labels[i] = PhoneClass::NASAL;
        } else {
            labels[i] = PhoneClass::VOWEL;
        }
        // Plosive burst: sudden energy onset followed by a short high-energy run.
        if (i > 0 && stats.rms[i] > 2.8f * stats.rms[i - 1] && stats.rms[i] > 0.6f * active_rms) {
            labels[i] = PhoneClass::STOP;
            if (i + 1 < labels.size() && stats.rms[i + 1] > silence_thr) {
                labels[i + 1] = PhoneClass::STOP;
            }
        }
    }

    const std::size_t hop = std::max<std::size_t>(1, static_cast<std::size_t>(sample_rate * kFrameSec));
    const std::size_t min_frames = 2;  // 20 ms
    std::size_t run_start = 0;
    while (run_start < labels.size()) {
        std::size_t run_end = run_start + 1;
        while (run_end < labels.size() && labels[run_end] == labels[run_start]) ++run_end;
        const std::size_t run_len = run_end - run_start;
        if (run_len >= min_frames) {
            ElasticRegion r;
            r.start = run_start * hop;
            r.length = std::min(audio.size() - r.start, run_len * hop);
            r.elasticity = class_elasticity(labels[run_start]);
            regions.push_back(r);
        } else if (!regions.empty()) {
            regions.back().length += run_len * hop;  // fold micro-runs into the neighbour
        } else if (run_end * hop <= audio.size()) {
            ElasticRegion r;
            r.start = 0;
            r.length = run_end * hop;
            r.elasticity = class_elasticity(labels[run_start]);
            regions.push_back(r);
        }
        run_start = run_end;
    }

    // Cover any remainder so regions span the whole signal.
    if (!regions.empty()) {
        regions.back().length = audio.size() - regions.back().start;
    } else if (!audio.empty()) {
        regions.push_back(ElasticRegion{0, audio.size(), 1.0f});
    }
    return regions;
}

std::vector<double> solve_elastic_ratios(std::span<const ElasticRegion> regions,
                                         std::size_t target_samples,
                                         double min_ratio,
                                         double max_ratio) {
    std::vector<double> ratios(regions.size(), 1.0);
    if (regions.empty()) return ratios;
    min_ratio = std::max(0.10, min_ratio);
    max_ratio = std::max(min_ratio, max_ratio);

    double base = 0.0;
    for (const auto& r : regions) base += static_cast<double>(r.length);
    if (base <= 0.0) return ratios;
    const double target = static_cast<double>(target_samples);
    if (std::abs(target - base) < 1e-6) return ratios;

    auto total_for = [&](double lambda) {
        double total = 0.0;
        for (const auto& r : regions) {
            const double w = std::max(0.05, static_cast<double>(r.elasticity));
            const double exponent = lambda * w * static_cast<double>(r.length) / (2.0 * base);
            const double ratio = std::clamp(std::exp(exponent), min_ratio, max_ratio);
            total += static_cast<double>(r.length) * ratio;
        }
        return total;
    };

    double lo = -40.0;
    double hi = 40.0;
    for (int iter = 0; iter < 80; ++iter) {
        const double mid = 0.5 * (lo + hi);
        if (total_for(mid) < target) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const double lambda = 0.5 * (lo + hi);
    for (std::size_t i = 0; i < regions.size(); ++i) {
        const double w = std::max(0.05, static_cast<double>(regions[i].elasticity));
        const double exponent = lambda * w * static_cast<double>(regions[i].length) / (2.0 * base);
        ratios[i] = std::clamp(std::exp(exponent), min_ratio, max_ratio);
    }
    return ratios;
}

std::vector<float> phoneme_elastic_stretch(std::span<const float> audio,
                                           std::span<const ElasticRegion> regions,
                                           std::size_t target_samples,
                                           int sample_rate,
                                           double min_ratio,
                                           double max_ratio) {
    if (audio.empty()) return std::vector<float>(target_samples, 0.0f);
    std::vector<ElasticRegion> local;
    if (regions.empty()) {
        local = classify_elastic_regions(audio, sample_rate);
        regions = local;
    }
    const std::vector<double> ratios = solve_elastic_ratios(regions, target_samples, min_ratio, max_ratio);

    std::vector<float> out;
    out.reserve(target_samples + 64);
    const std::size_t crossfade_n =
        std::max<std::size_t>(2, static_cast<std::size_t>(sample_rate * 0.005));
    for (std::size_t i = 0; i < regions.size(); ++i) {
        const auto& region = regions[i];
        if (region.length == 0 || region.start >= audio.size()) continue;
        const std::size_t len = std::min(region.length, audio.size() - region.start);
        const std::size_t want = std::max<std::size_t>(1, static_cast<std::size_t>(std::llround(len * ratios[i])));
        auto clip = wsola_stretch(audio.subspan(region.start, len), ratios[i], sample_rate, want);
        if (out.empty()) {
            out = std::move(clip);
            continue;
        }
        const std::size_t xf = std::min({crossfade_n, out.size() / 2, clip.size() / 2});
        if (xf >= 2) {
            out = crossfade(out, clip, xf);
        } else {
            out.insert(out.end(), clip.begin(), clip.end());
        }
    }

    if (out.size() > target_samples) {
        out.resize(target_samples);
    } else if (out.size() < target_samples) {
        out.resize(target_samples, 0.0f);
    }
    const std::size_t fade = std::min<std::size_t>(out.size() / 4,
                                                  static_cast<std::size_t>(sample_rate * 0.003));
    if (fade >= 2) {
        apply_fade_in(out, fade);
        apply_fade_out(out, fade);
    }
    return out;
}

std::vector<float> pause_squeeze(std::span<const float> audio,
                                 int sample_rate,
                                 double max_pause_ms,
                                 double target_pause_ms,
                                 double breath_keep_ratio) {
    if (audio.size() < 64 || sample_rate <= 0) return std::vector<float>(audio.begin(), audio.end());
    const std::size_t hop = std::max<std::size_t>(1, static_cast<std::size_t>(sample_rate * kFrameSec));
    const FrameStats stats = frame_stats(audio, sample_rate);
    const std::size_t n = stats.rms.size();
    if (n < 4) return std::vector<float>(audio.begin(), audio.end());

    const FrameLevels levels = frame_levels(stats);
    if (!levels.has_pauses) return std::vector<float>(audio.begin(), audio.end());
    const float silence_thr = levels.silence_thr;

    const std::size_t max_frames = static_cast<std::size_t>(std::max(1.0, max_pause_ms / 10.0));
    const std::size_t target_frames = static_cast<std::size_t>(std::max(1.0, target_pause_ms / 10.0));
    const std::size_t fade_n = std::max<std::size_t>(2, static_cast<std::size_t>(sample_rate * 0.003));

    std::vector<float> out;
    out.reserve(audio.size());
    std::size_t i = 0;
    while (i < n) {
        const bool silent = stats.rms[i] < silence_thr;
        std::size_t j = i + 1;
        while (j < n && (stats.rms[j] < silence_thr) == silent) ++j;
        const std::size_t run = j - i;
        std::size_t keep = run;
        bool squeezed = false;
        if (silent && run > max_frames) {
            const std::size_t s0 = i * hop;
            const std::size_t s1 = std::min(audio.size(), j * hop);
            double crossings = 0.0;
            for (std::size_t k = s0 + 1; k < s1; ++k) {
                if ((audio[k - 1] >= 0.0f) != (audio[k] >= 0.0f)) crossings += 1.0;
            }
            const double zcr = crossings / std::max(1.0, static_cast<double>(s1 - s0));
            const bool breath = zcr > 0.045;
            keep = breath
                ? std::max<std::size_t>(1, static_cast<std::size_t>(std::llround(run * std::clamp(breath_keep_ratio, 0.0, 1.0))))
                : std::min(run, target_frames);
            squeezed = keep < run;
        }
        const std::size_t s0 = i * hop;
        const std::size_t s1 = std::min(audio.size(), j * hop);
        const std::size_t keep_samples = squeezed ? std::min(s1 - s0, keep * hop) : (s1 - s0);
        if (keep_samples > 0) {
            const std::size_t base = out.size();
            out.insert(out.end(), audio.begin() + static_cast<std::ptrdiff_t>(s0),
                       audio.begin() + static_cast<std::ptrdiff_t>(s0 + keep_samples));
            const std::size_t fade = std::min({fade_n, keep_samples / 4, base / 4});
            if (squeezed && fade >= 2) {
                apply_fade_in(std::span<float>(out.data() + base, keep_samples), fade);
                apply_fade_out(std::span<float>(out.data() + base, keep_samples), fade);
            }
        }
        i = j;
    }
    const std::size_t consumed = n * hop;
    if (consumed < audio.size()) {
        out.insert(out.end(), audio.begin() + static_cast<std::ptrdiff_t>(consumed), audio.end());
    }
    return out;
}

}  // namespace autodub::dsp
