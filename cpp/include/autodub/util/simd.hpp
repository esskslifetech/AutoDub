#pragma once

#include <cstddef>
#include <string>

namespace autodub::util::simd {

// Returns the active SIMD instruction set ("AVX2", "SSE2", "NEON", or "SCALAR")
std::string active_isa();

// Dot product of two float arrays of length n
float dot_product(const float* a, const float* b, std::size_t n) noexcept;

// Sum of squares (energy) of float array of length n
float sum_squares(const float* a, std::size_t n) noexcept;

// Elementwise multiply: out[i] = a[i] * b[i]
void multiply(const float* a, const float* b, float* out, std::size_t n) noexcept;

// Multiply-accumulate: out[i] += a[i] * scale
void fmadd_scalar(const float* a, float scale, float* out, std::size_t n) noexcept;

// Multiply-accumulate: out[i] += a[i] * b[i]
void fmadd_vec(const float* a, const float* b, float* out, std::size_t n) noexcept;

// Normalized cross-correlation between a and b of length n
float normalized_cross_correlation(const float* a, const float* b, std::size_t n) noexcept;

}  // namespace autodub::util::simd
