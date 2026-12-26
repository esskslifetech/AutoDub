#include "autodub/dsp/phase_vocoder.hpp"
#include "autodub/dsp/stft.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace autodub::dsp {

namespace {
inline float principal_arg(float phase) noexcept {
    constexpr float two_pi = 2.0f * std::numbers::pi_v<float>;
    return phase - two_pi * std::round(phase / two_pi);
}
}  // namespace

std::vector<float> phase_vocoder_stretch(std::span<const float> signal,
                                         double duration_ratio,
                                         std::size_t n_fft,
                                         std::size_t hop_length,
                                         std::size_t target_samples) {
    if (signal.empty()) return {};

    duration_ratio = std::clamp(duration_ratio, 0.25, 4.0);
    const std::size_t out_len = (target_samples > 0)
                                    ? target_samples
                                    : std::max<std::size_t>(
                                          1, static_cast<std::size_t>(std::llround(signal.size() * duration_ratio)));
    if (out_len == signal.size()) {
        return std::vector<float>(signal.begin(), signal.end());
    }

    const Spectrogram src_spec = stft(signal, n_fft, hop_length);
    if (src_spec.num_frames < 2) {
        return std::vector<float>(out_len, 0.0f);
    }

    const double effective_ratio = static_cast<double>(out_len) / static_cast<double>(signal.size());
    const std::size_t out_frames = std::max<std::size_t>(
        2, static_cast<std::size_t>(std::llround(src_spec.num_frames * effective_ratio)));

    Spectrogram dst_spec;
    dst_spec.n_fft = n_fft;
    dst_spec.hop_length = hop_length;
    dst_spec.num_bins = src_spec.num_bins;
    dst_spec.num_frames = out_frames;
    dst_spec.data.resize(out_frames * src_spec.num_bins);

    const std::size_t bins = src_spec.num_bins;
    std::vector<float> omega(bins);
    for (std::size_t k = 0; k < bins; ++k) {
        omega[k] = 2.0f * std::numbers::pi_v<float> * static_cast<float>(k * hop_length) /
                   static_cast<float>(n_fft);
    }

    std::vector<float> phase_acc(bins, 0.0f);
    for (std::size_t k = 0; k < bins; ++k) {
        phase_acc[k] = std::arg(src_spec.at(0, k));
    }

    for (std::size_t tf = 0; tf < out_frames; ++tf) {
        const double src_pos = static_cast<double>(tf) / effective_ratio;
        const std::size_t f0 = std::min(src_spec.num_frames - 2,
                                        static_cast<std::size_t>(std::floor(src_pos)));
        const std::size_t f1 = f0 + 1;
        const float alpha = static_cast<float>(src_pos - static_cast<double>(f0));

        for (std::size_t k = 0; k < bins; ++k) {
            const auto c0 = src_spec.at(f0, k);
            const auto c1 = src_spec.at(f1, k);
            const float mag = (1.0f - alpha) * std::abs(c0) + alpha * std::abs(c1);
            dst_spec.at(tf, k) = std::polar(mag, phase_acc[k]);

            const float dphi = std::arg(c1) - std::arg(c0) - omega[k];
            const float inst_freq = omega[k] + principal_arg(dphi);
            phase_acc[k] = principal_arg(phase_acc[k] + inst_freq);
        }
    }

    return istft(dst_spec, out_len);
}

}  // namespace autodub::dsp
