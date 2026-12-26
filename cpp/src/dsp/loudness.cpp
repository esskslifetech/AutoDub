#include "autodub/dsp/loudness.hpp"
#include "autodub/util/simd.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace autodub::dsp {

namespace {

struct Biquad {
    double b0, b1, b2, a1, a2;
    double z1{0.0}, z2{0.0};

    inline float process(float x) noexcept {
        const double in = static_cast<double>(x);
        const double out = b0 * in + z1;
        z1 = b1 * in - a1 * out + z2;
        z2 = b2 * in - a2 * out;
        return static_cast<float>(out);
    }
};

std::vector<float> apply_k_weighting(std::span<const float> signal) {
    // ITU-R BS.1770-4 K-weighting filter coefficients at 48 kHz
    Biquad pre_shelf{1.53512485958697, -2.69169618940638, 1.19839281085285,
                     -1.69065929318241, 0.73248077421585};
    Biquad rlb_hp{1.0, -2.0, 1.0, -1.99004745483398, 0.99007225036621};

    std::vector<float> y(signal.size(), 0.0f);
    for (std::size_t i = 0; i < signal.size(); ++i) {
        y[i] = rlb_hp.process(pre_shelf.process(signal[i]));
    }
    return y;
}

}  // namespace

LoudnessReport measure_loudness_r128(std::span<const float> signal, int sample_rate) {
    LoudnessReport rep;
    if (signal.empty() || sample_rate <= 0) return rep;

    float max_peak = 0.0f;
    for (float s : signal) {
        max_peak = std::max(max_peak, std::abs(s));
    }
    rep.true_peak_dbfs = (max_peak > 1e-6f) ? (20.0f * std::log10(max_peak)) : -90.0f;

    const std::vector<float> kw = apply_k_weighting(signal);

    // 400 ms gating blocks, 100 ms step (75% overlap)
    const std::size_t block_len = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(sample_rate * 0.400)));
    const std::size_t step_len = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(sample_rate * 0.100)));

    if (kw.size() < block_len) {
        const float ms = autodub::util::simd::sum_squares(kw.data(), kw.size()) /
                         static_cast<float>(kw.size());
        rep.integrated_lufs = (ms > 1e-10f) ? (-0.691f + 10.0f * std::log10(ms)) : -70.0f;
        rep.short_term_max_lufs = rep.integrated_lufs;
        return rep;
    }

    std::vector<float> block_energies;
    block_energies.reserve((kw.size() - block_len) / step_len + 1);
    float max_block_lufs = -70.0f;

    for (std::size_t pos = 0; pos + block_len <= kw.size(); pos += step_len) {
        const float ms = autodub::util::simd::sum_squares(kw.data() + pos, block_len) /
                         static_cast<float>(block_len);
        const float lufs = (ms > 1e-10f) ? (-0.691f + 10.0f * std::log10(ms)) : -70.0f;
        max_block_lufs = std::max(max_block_lufs, lufs);
        if (lufs > -70.0f) {  // Absolute gate (-70 LUFS)
            block_energies.push_back(ms);
        }
    }
    rep.short_term_max_lufs = max_block_lufs;

    if (block_energies.empty()) {
        rep.integrated_lufs = -70.0f;
        return rep;
    }

    double sum_abs = 0.0;
    for (float e : block_energies) sum_abs += e;
    const double mean_abs = sum_abs / static_cast<double>(block_energies.size());
    const float gamma_a = static_cast<float>(-0.691 + 10.0 * std::log10(std::max(1e-12, mean_abs)));
    const float rel_threshold_lufs = gamma_a - 10.0f;  // Relative gate (-10 LU)

    double sum_rel = 0.0;
    std::size_t count_rel = 0;
    for (float e : block_energies) {
        const float l = -0.691f + 10.0f * std::log10(std::max(1e-12f, e));
        if (l >= rel_threshold_lufs) {
            sum_rel += e;
            ++count_rel;
        }
    }

    const double final_mean = (count_rel > 0)
                                  ? (sum_rel / static_cast<double>(count_rel))
                                  : mean_abs;
    rep.integrated_lufs = static_cast<float>(-0.691 + 10.0 * std::log10(std::max(1e-12, final_mean)));
    return rep;
}

std::vector<float> normalize_loudness_r128(std::span<const float> signal,
                                           float target_lufs,
                                           float max_true_peak_dbfs,
                                           int sample_rate) {
    if (signal.empty()) return {};

    const LoudnessReport rep = measure_loudness_r128(signal, sample_rate);
    std::vector<float> out(signal.begin(), signal.end());
    if (rep.integrated_lufs <= -69.5f) {
        return out;
    }

    const float delta_db = std::clamp(target_lufs - rep.integrated_lufs, -30.0f, 30.0f);
    const float linear_gain = std::pow(10.0f, delta_db / 20.0f);
    const float peak_ceiling = std::pow(10.0f, max_true_peak_dbfs / 20.0f);

    for (std::size_t i = 0; i < out.size(); ++i) {
        float v = out[i] * linear_gain;
        // Soft-knee true-peak limiter above 90% of ceiling
        const float abs_v = std::abs(v);
        const float knee = 0.90f * peak_ceiling;
        if (abs_v > knee) {
            const float sign = (v >= 0.0f) ? 1.0f : -1.0f;
            const float excess = abs_v - knee;
            const float headroom = std::max(1e-4f, peak_ceiling - knee);
            v = sign * (knee + headroom * std::tanh(excess / headroom));
        }
        out[i] = v;
    }
    return out;
}

}  // namespace autodub::dsp
