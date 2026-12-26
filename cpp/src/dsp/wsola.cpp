#include "autodub/dsp/wsola.hpp"
#include "autodub/dsp/stft.hpp"
#include "autodub/util/simd.hpp"

#include <algorithm>
#include <cmath>

namespace autodub::dsp {

std::vector<float> wsola_stretch(std::span<const float> signal,
                                 double duration_ratio,
                                 int sample_rate,
                                 std::size_t target_samples) {
    if (signal.empty()) return {};

    duration_ratio = std::clamp(duration_ratio, 0.25, 4.0);
    const std::size_t in_len = signal.size();
    const std::size_t out_len = (target_samples > 0)
                                    ? target_samples
                                    : std::max<std::size_t>(
                                          1, static_cast<std::size_t>(std::llround(in_len * duration_ratio)));

    if (out_len == in_len) {
        return std::vector<float>(signal.begin(), signal.end());
    }

    // 25 ms synthesis window, 12.5 ms synthesis hop, +/- 7.5 ms cross-correlation search
    const std::size_t win_len = std::clamp<std::size_t>(
        static_cast<std::size_t>((sample_rate * 25) / 1000) & ~std::size_t(1), 128, 4096);
    const std::size_t syn_hop = win_len / 2;
    const std::size_t search_tol = std::max<std::size_t>(16, win_len / 3);

    if (in_len <= win_len * 2 || out_len <= win_len) {
        // Fallback linear interpolation for ultra-short clips (< 50 ms)
        std::vector<float> out(out_len, 0.0f);
        for (std::size_t i = 0; i < out_len; ++i) {
            const double pos = (static_cast<double>(i) * static_cast<double>(in_len - 1)) /
                               static_cast<double>(std::max<std::size_t>(1, out_len - 1));
            const std::size_t idx = static_cast<std::size_t>(pos);
            const float frac = static_cast<float>(pos - static_cast<double>(idx));
            const float s0 = signal[idx];
            const float s1 = signal[std::min(in_len - 1, idx + 1)];
            out[i] = s0 + frac * (s1 - s0);
        }
        return out;
    }

    const double effective_ratio = static_cast<double>(out_len) / static_cast<double>(in_len);
    const double ana_hop_f = static_cast<double>(syn_hop) / effective_ratio;

    const std::vector<float> window = hann_window(win_len);
    std::vector<float> out(out_len + win_len, 0.0f);
    std::vector<float> norm(out_len + win_len, 0.0f);

    // Copy first synthesis frame from start of input
    for (std::size_t i = 0; i < win_len; ++i) {
        out[i] += signal[i] * window[i];
        norm[i] += window[i];
    }

    std::size_t prev_chosen_pos = 0;
    std::size_t syn_pos = syn_hop;
    std::size_t frame_idx = 1;

    while (syn_pos < out_len) {
        const double nominal_ana = static_cast<double>(frame_idx) * ana_hop_f;
        const std::size_t natural_pred = std::min(in_len - win_len, prev_chosen_pos + syn_hop);

        const std::size_t center_pos = static_cast<std::size_t>(
            std::clamp<double>(nominal_ana, 0.0, static_cast<double>(in_len - win_len)));

        const std::size_t min_search = (center_pos > search_tol) ? (center_pos - search_tol) : 0;
        const std::size_t max_search = std::min(in_len - win_len, center_pos + search_tol);

        std::size_t best_pos = center_pos;
        float best_corr = -2.0f;

        // Compare candidate frames against the natural continuation from previous frame
        const float* ref_ptr = signal.data() + natural_pred;
        const std::size_t corr_len = syn_hop;

        // Step by 2 samples for speed, refine around best
        for (std::size_t cand = min_search; cand <= max_search; cand += 2) {
            const float c = autodub::util::simd::normalized_cross_correlation(
                ref_ptr, signal.data() + cand, corr_len);
            if (c > best_corr) {
                best_corr = c;
                best_pos = cand;
            }
        }
        // Fine 1-sample check around best_pos
        for (int delta = -1; delta <= 1; delta += 2) {
            const std::ptrdiff_t p = static_cast<std::ptrdiff_t>(best_pos) + delta;
            if (p >= static_cast<std::ptrdiff_t>(min_search) &&
                p <= static_cast<std::ptrdiff_t>(max_search)) {
                const float c = autodub::util::simd::normalized_cross_correlation(
                    ref_ptr, signal.data() + p, corr_len);
                if (c > best_corr) {
                    best_corr = c;
                    best_pos = static_cast<std::size_t>(p);
                }
            }
        }

        // Overlap-add chosen frame
        for (std::size_t i = 0; i < win_len; ++i) {
            out[syn_pos + i] += signal[best_pos + i] * window[i];
            norm[syn_pos + i] += window[i];
        }

        prev_chosen_pos = best_pos;
        syn_pos += syn_hop;
        ++frame_idx;
    }

    out.resize(out_len);
    for (std::size_t i = 0; i < out_len; ++i) {
        if (norm[i] > 1e-6f) {
            out[i] /= norm[i];
        }
    }
    return out;
}

}  // namespace autodub::dsp
