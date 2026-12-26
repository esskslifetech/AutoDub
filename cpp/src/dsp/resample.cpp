#include "autodub/dsp/resample.hpp"
#include "autodub/util/simd.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace autodub::dsp {

namespace {
inline float sinc(float x) noexcept {
    if (std::abs(x) < 1e-6f) return 1.0f;
    const float px = std::numbers::pi_v<float> * x;
    return std::sin(px) / px;
}
}  // namespace

std::vector<float> polyphase_resample(std::span<const float> signal,
                                      int src_rate,
                                      int dst_rate,
                                      std::size_t num_taps_per_phase) {
    if (signal.empty() || src_rate <= 0 || dst_rate <= 0) return {};
    if (src_rate == dst_rate) {
        return std::vector<float>(signal.begin(), signal.end());
    }

    const double ratio = static_cast<double>(dst_rate) / static_cast<double>(src_rate);
    const std::size_t out_len = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(signal.size() * ratio)));

    // Precompute 256-phase windowed-sinc filter table
    constexpr std::size_t num_phases = 256;
    const std::size_t taps = std::max<std::size_t>(8, num_taps_per_phase & ~std::size_t(1));
    const std::size_t half_taps = taps / 2;
    const float cutoff = (ratio < 1.0) ? static_cast<float>(ratio * 0.92) : 0.92f;

    std::vector<float> filter_bank(num_phases * taps, 0.0f);
    for (std::size_t p = 0; p < num_phases; ++p) {
        const float frac = static_cast<float>(p) / static_cast<float>(num_phases);
        float sum = 0.0f;
        for (std::size_t t = 0; t < taps; ++t) {
            const float x = (static_cast<float>(t) - static_cast<float>(half_taps - 1)) - frac;
            // Blackman-Harris / Hann window
            const float u = (static_cast<float>(t) + (1.0f - frac)) / static_cast<float>(taps);
            const float win = 0.5f * (1.0f - std::cos(2.0f * std::numbers::pi_v<float> * u));
            const float h = cutoff * sinc(cutoff * x) * win;
            filter_bank[p * taps + t] = h;
            sum += h;
        }
        if (std::abs(sum) > 1e-6f) {
            const float inv = 1.0f / sum;
            for (std::size_t t = 0; t < taps; ++t) {
                filter_bank[p * taps + t] *= inv;
            }
        }
    }

    // Pad input signal by half_taps on both sides
    std::vector<float> padded(signal.size() + 2 * taps, 0.0f);
    std::copy(signal.begin(), signal.end(), padded.begin() + static_cast<std::ptrdiff_t>(half_taps));

    std::vector<float> out(out_len, 0.0f);
    const double step = static_cast<double>(src_rate) / static_cast<double>(dst_rate);

    for (std::size_t i = 0; i < out_len; ++i) {
        const double src_pos = static_cast<double>(i) * step;
        const std::size_t base_idx = static_cast<std::size_t>(std::floor(src_pos));
        const double frac = src_pos - static_cast<double>(base_idx);
        const std::size_t phase = std::min<std::size_t>(
            num_phases - 1, static_cast<std::size_t>(frac * num_phases));

        const float* coeffs = filter_bank.data() + phase * taps;
        const float* src_ptr = padded.data() + base_idx + 1;
        out[i] = autodub::util::simd::dot_product(src_ptr, coeffs, taps);
    }

    return out;
}

}  // namespace autodub::dsp
