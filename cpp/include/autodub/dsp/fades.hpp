#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace autodub::dsp {

enum class FadeCurve {
    LINEAR = 0,
    EQUAL_POWER = 1,
    S_CURVE = 2
};

void apply_fade_in(std::span<float> signal, std::size_t fade_samples,
                   FadeCurve curve = FadeCurve::EQUAL_POWER) noexcept;

void apply_fade_out(std::span<float> signal, std::size_t fade_samples,
                    FadeCurve curve = FadeCurve::EQUAL_POWER) noexcept;

// Crossfades the tail of `a` with the head of `b` over `crossfade_samples`
std::vector<float> crossfade(std::span<const float> a, std::span<const float> b,
                             std::size_t crossfade_samples,
                             FadeCurve curve = FadeCurve::EQUAL_POWER);

}  // namespace autodub::dsp
