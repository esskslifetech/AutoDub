#include "autodub/dsp/fades.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace autodub::dsp {

namespace {
inline float compute_gain(float t, FadeCurve curve) noexcept {
    t = std::clamp(t, 0.0f, 1.0f);
    switch (curve) {
        case FadeCurve::LINEAR:
            return t;
        case FadeCurve::EQUAL_POWER:
            return std::sin(t * 0.5f * std::numbers::pi_v<float>);
        case FadeCurve::S_CURVE:
            return t * t * (3.0f - 2.0f * t);
    }
    return t;
}
}  // namespace

void apply_fade_in(std::span<float> signal, std::size_t fade_samples, FadeCurve curve) noexcept {
    const std::size_t n = std::min(signal.size(), fade_samples);
    if (n == 0) return;
    const float inv = 1.0f / static_cast<float>(n);
    for (std::size_t i = 0; i < n; ++i) {
        const float t = static_cast<float>(i) * inv;
        signal[i] *= compute_gain(t, curve);
    }
}

void apply_fade_out(std::span<float> signal, std::size_t fade_samples, FadeCurve curve) noexcept {
    const std::size_t n = std::min(signal.size(), fade_samples);
    if (n == 0) return;
    const std::size_t offset = signal.size() - n;
    const float inv = 1.0f / static_cast<float>(n);
    for (std::size_t i = 0; i < n; ++i) {
        const float t = 1.0f - static_cast<float>(i) * inv;
        signal[offset + i] *= compute_gain(t, curve);
    }
}

std::vector<float> crossfade(std::span<const float> a, std::span<const float> b,
                             std::size_t crossfade_samples, FadeCurve curve) {
    const std::size_t xfade = std::min({crossfade_samples, a.size(), b.size()});
    if (xfade == 0) {
        std::vector<float> out;
        out.reserve(a.size() + b.size());
        out.insert(out.end(), a.begin(), a.end());
        out.insert(out.end(), b.begin(), b.end());
        return out;
    }

    const std::size_t total_len = a.size() + b.size() - xfade;
    std::vector<float> out(total_len, 0.0f);

    const std::size_t a_pre = a.size() - xfade;
    std::copy(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(a_pre), out.begin());

    const float inv = 1.0f / static_cast<float>(xfade);
    for (std::size_t i = 0; i < xfade; ++i) {
        const float t = static_cast<float>(i) * inv;
        const float g_in = compute_gain(t, curve);
        const float g_out = compute_gain(1.0f - t, curve);
        out[a_pre + i] = a[a_pre + i] * g_out + b[i] * g_in;
    }

    std::copy(b.begin() + static_cast<std::ptrdiff_t>(xfade), b.end(),
              out.begin() + static_cast<std::ptrdiff_t>(a.size()));
    return out;
}

}  // namespace autodub::dsp
