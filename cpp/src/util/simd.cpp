#include "autodub/util/simd.hpp"

#include <cmath>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace autodub::util::simd {

std::string active_isa() {
#if defined(__AVX2__)
    return "AVX2";
#elif defined(__SSE2__)
    return "SSE2";
#elif defined(__ARM_NEON)
    return "NEON";
#else
    return "SCALAR";
#endif
}

float dot_product(const float* a, const float* b, std::size_t n) noexcept {
    std::size_t i = 0;
    float sum = 0.0f;

#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    for (int k = 0; k < 8; ++k) sum += tmp[k];
#elif defined(__SSE2__)
    __m128 acc = _mm_setzero_ps();
    for (; i + 4 <= n; i += 4) {
        __m128 va = _mm_loadu_ps(a + i);
        __m128 vb = _mm_loadu_ps(b + i);
        acc = _mm_add_ps(acc, _mm_mul_ps(va, vb));
    }
    alignas(16) float tmp[4];
    _mm_store_ps(tmp, acc);
    for (int k = 0; k < 4; ++k) sum += tmp[k];
#endif

    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

float sum_squares(const float* a, std::size_t n) noexcept {
    return dot_product(a, a, n);
}

void multiply(const float* a, const float* b, float* out, std::size_t n) noexcept {
    std::size_t i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(va, vb));
    }
#elif defined(__SSE2__)
    for (; i + 4 <= n; i += 4) {
        __m128 va = _mm_loadu_ps(a + i);
        __m128 vb = _mm_loadu_ps(b + i);
        _mm_storeu_ps(out + i, _mm_mul_ps(va, vb));
    }
#endif
    for (; i < n; ++i) {
        out[i] = a[i] * b[i];
    }
}

void fmadd_scalar(const float* a, float scale, float* out, std::size_t n) noexcept {
    std::size_t i = 0;
#if defined(__AVX2__)
    __m256 vs = _mm256_set1_ps(scale);
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vo = _mm256_loadu_ps(out + i);
        _mm256_storeu_ps(out + i, _mm256_add_ps(vo, _mm256_mul_ps(va, vs)));
    }
#elif defined(__SSE2__)
    __m128 vs = _mm_set1_ps(scale);
    for (; i + 4 <= n; i += 4) {
        __m128 va = _mm_loadu_ps(a + i);
        __m128 vo = _mm_loadu_ps(out + i);
        _mm_storeu_ps(out + i, _mm_add_ps(vo, _mm_mul_ps(va, vs)));
    }
#endif
    for (; i < n; ++i) {
        out[i] += a[i] * scale;
    }
}

void fmadd_vec(const float* a, const float* b, float* out, std::size_t n) noexcept {
    std::size_t i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 vo = _mm256_loadu_ps(out + i);
        _mm256_storeu_ps(out + i, _mm256_add_ps(vo, _mm256_mul_ps(va, vb)));
    }
#elif defined(__SSE2__)
    for (; i + 4 <= n; i += 4) {
        __m128 va = _mm_loadu_ps(a + i);
        __m128 vb = _mm_loadu_ps(b + i);
        __m128 vo = _mm_loadu_ps(out + i);
        _mm_storeu_ps(out + i, _mm_add_ps(vo, _mm_mul_ps(va, vb)));
    }
#endif
    for (; i < n; ++i) {
        out[i] += a[i] * b[i];
    }
}

float normalized_cross_correlation(const float* a, const float* b, std::size_t n) noexcept {
    if (n == 0) return 0.0f;
    const float xy = dot_product(a, b, n);
    const float xx = sum_squares(a, n);
    const float yy = sum_squares(b, n);
    const float denom = std::sqrt(xx * yy);
    if (denom < 1e-12f) return 0.0f;
    return xy / denom;
}

}  // namespace autodub::util::simd
