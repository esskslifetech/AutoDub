#include "autodub/dsp/psola.hpp"
#include "autodub/util/simd.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace autodub::dsp {

std::vector<std::size_t> estimate_pitch_marks(std::span<const float> signal,
                                              int sample_rate,
                                              float f0_floor_hz,
                                              float f0_ceil_hz) {
    if (signal.empty()) return {};

    const std::size_t min_period = std::max<std::size_t>(
        16, static_cast<std::size_t>(std::round(sample_rate / std::max(f0_ceil_hz, 80.0f))));
    const std::size_t max_period = std::max<std::size_t>(
        min_period + 8, static_cast<std::size_t>(std::round(sample_rate / std::max(f0_floor_hz, 40.0f))));
    const std::size_t default_period = (min_period + max_period) / 2;

    std::vector<std::size_t> marks;
    marks.reserve(signal.size() / min_period + 2);

    std::size_t pos = default_period;
    while (pos + max_period * 2 < signal.size()) {
        // Estimate local pitch period via autocorrelation over 2 periods
        const std::size_t corr_win = max_period;
        float best_corr = 0.25f;
        std::size_t period = default_period;

        for (std::size_t lag = min_period; lag <= max_period; lag += 4) {
            const float c = autodub::util::simd::normalized_cross_correlation(
                signal.data() + pos, signal.data() + pos + lag, corr_win);
            if (c > best_corr) {
                best_corr = c;
                period = lag;
            }
        }

        // Refine peak within +/- period/4 around pos
        const std::size_t search_radius = period / 4;
        const std::size_t s_start = (pos > search_radius) ? (pos - search_radius) : 0;
        const std::size_t s_end = std::min(signal.size() - 1, pos + search_radius);
        std::size_t peak_idx = pos;
        float max_amp = -1.0f;
        for (std::size_t i = s_start; i <= s_end; ++i) {
            const float a = std::abs(signal[i]);
            if (a > max_amp) {
                max_amp = a;
                peak_idx = i;
            }
        }

        if (marks.empty() || peak_idx > marks.back() + min_period / 2) {
            marks.push_back(peak_idx);
        }
        pos = (marks.empty() ? pos : marks.back()) + period;
    }

    if (marks.size() < 2) {
        marks.clear();
        for (std::size_t p = default_period; p < signal.size(); p += default_period) {
            marks.push_back(p);
        }
    }
    return marks;
}

std::vector<float> psola_transform(std::span<const float> signal,
                                   double duration_ratio,
                                   double pitch_scale,
                                   int sample_rate,
                                   std::size_t target_samples) {
    if (signal.empty()) return {};

    duration_ratio = std::clamp(duration_ratio, 0.25, 4.0);
    pitch_scale = std::clamp(pitch_scale, 0.5, 2.0);

    const std::size_t out_len = (target_samples > 0)
                                    ? target_samples
                                    : std::max<std::size_t>(
                                          1, static_cast<std::size_t>(std::llround(signal.size() * duration_ratio)));
    if (out_len == signal.size() && std::abs(pitch_scale - 1.0) < 1e-4) {
        return std::vector<float>(signal.begin(), signal.end());
    }

    const auto marks = estimate_pitch_marks(signal, sample_rate);
    if (marks.size() < 2) {
        return std::vector<float>(out_len, 0.0f);
    }

    const double effective_dur = static_cast<double>(out_len) / static_cast<double>(signal.size());
    std::vector<float> out(out_len, 0.0f);
    std::vector<float> norm(out_len, 0.0f);

    double syn_mark = static_cast<double>(marks.front()) * effective_dur;
    while (syn_mark < static_cast<double>(out_len)) {
        const double ana_target = syn_mark / effective_dur;

        // Find closest analysis pitch mark
        auto it = std::lower_bound(marks.begin(), marks.end(),
                                   static_cast<std::size_t>(std::max(0.0, ana_target)));
        std::size_t k = 0;
        if (it == marks.end()) {
            k = marks.size() - 1;
        } else {
            k = static_cast<std::size_t>(std::distance(marks.begin(), it));
            if (k > 0) {
                const double d1 = std::abs(static_cast<double>(marks[k]) - ana_target);
                const double d0 = std::abs(static_cast<double>(marks[k - 1]) - ana_target);
                if (d0 < d1) --k;
            }
        }

        const std::size_t left_period = (k > 0) ? (marks[k] - marks[k - 1]) : (marks[1] - marks[0]);
        const std::size_t right_period = (k + 1 < marks.size()) ? (marks[k + 1] - marks[k]) : left_period;
        const std::size_t half_win = std::clamp<std::size_t>((left_period + right_period) / 2, 32, 2048);

        const std::ptrdiff_t ana_center = static_cast<std::ptrdiff_t>(marks[k]);
        const std::ptrdiff_t syn_center = static_cast<std::ptrdiff_t>(std::llround(syn_mark));

        for (std::ptrdiff_t offset = -static_cast<std::ptrdiff_t>(half_win);
             offset <= static_cast<std::ptrdiff_t>(half_win); ++offset) {
            const std::ptrdiff_t a_idx = ana_center + offset;
            const std::ptrdiff_t s_idx = syn_center + offset;
            if (a_idx >= 0 && a_idx < static_cast<std::ptrdiff_t>(signal.size()) &&
                s_idx >= 0 && s_idx < static_cast<std::ptrdiff_t>(out_len)) {
                const float u = static_cast<float>(offset + static_cast<std::ptrdiff_t>(half_win)) /
                                static_cast<float>(2 * half_win);
                const float w = 0.5f * (1.0f - std::cos(2.0f * std::numbers::pi_v<float> * u));
                out[static_cast<std::size_t>(s_idx)] += signal[static_cast<std::size_t>(a_idx)] * w;
                norm[static_cast<std::size_t>(s_idx)] += w;
            }
        }

        const double local_syn_period =
            static_cast<double>(right_period) / std::max(0.5, pitch_scale);
        syn_mark += std::max(16.0, local_syn_period);
    }

    for (std::size_t i = 0; i < out_len; ++i) {
        if (norm[i] > 1e-5f) {
            out[i] /= norm[i];
        }
    }
    return out;
}

}  // namespace autodub::dsp
