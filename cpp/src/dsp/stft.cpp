#include "autodub/dsp/stft.hpp"
#include "autodub/util/simd.hpp"

#include <fftw3.h>
#include <algorithm>
#include <cmath>
#include <mutex>
#include <numbers>

namespace autodub::dsp {

namespace {
std::mutex g_fftw_mutex;
}

std::vector<float> hann_window(std::size_t length) {
    std::vector<float> w(length, 0.0f);
    if (length == 0) return w;
    for (std::size_t i = 0; i < length; ++i) {
        w[i] = 0.5f * (1.0f - std::cos(2.0f * std::numbers::pi_v<float> *
                                       static_cast<float>(i) / static_cast<float>(length)));
    }
    return w;
}

Spectrogram stft(std::span<const float> signal, std::size_t n_fft, std::size_t hop_length) {
    Spectrogram spec;
    spec.n_fft = n_fft;
    spec.hop_length = hop_length;
    spec.num_bins = n_fft / 2 + 1;

    if (signal.empty() || n_fft == 0 || hop_length == 0) {
        return spec;
    }

    // Center-pad signal by n_fft / 2 on each side so edge samples have full window coverage
    const std::size_t pad = n_fft / 2;
    std::vector<float> padded(signal.size() + 2 * pad, 0.0f);
    std::copy(signal.begin(), signal.end(), padded.begin() + static_cast<std::ptrdiff_t>(pad));

    const std::size_t num_frames = (padded.size() >= n_fft)
                                       ? ((padded.size() - n_fft) / hop_length + 1)
                                       : 1;
    spec.num_frames = num_frames;
    spec.data.resize(num_frames * spec.num_bins);

    const std::vector<float> window = hann_window(n_fft);
    std::vector<float> time_buf(n_fft, 0.0f);
    std::vector<std::complex<float>> freq_buf(spec.num_bins);

    fftwf_plan plan;
    {
        std::lock_guard<std::mutex> lock(g_fftw_mutex);
        plan = fftwf_plan_dft_r2c_1d(static_cast<int>(n_fft), time_buf.data(),
                                     reinterpret_cast<fftwf_complex*>(freq_buf.data()),
                                     FFTW_ESTIMATE);
    }

    for (std::size_t f = 0; f < num_frames; ++f) {
        const std::size_t start = f * hop_length;
        const std::size_t avail = std::min(n_fft, padded.size() - start);
        autodub::util::simd::multiply(padded.data() + start, window.data(), time_buf.data(), avail);
        if (avail < n_fft) {
            std::fill(time_buf.begin() + static_cast<std::ptrdiff_t>(avail), time_buf.end(), 0.0f);
        }
        fftwf_execute(plan);
        std::copy(freq_buf.begin(), freq_buf.end(),
                  spec.data.begin() + static_cast<std::ptrdiff_t>(f * spec.num_bins));
    }

    {
        std::lock_guard<std::mutex> lock(g_fftw_mutex);
        fftwf_destroy_plan(plan);
    }
    return spec;
}

std::vector<float> istft(const Spectrogram& spec, std::size_t expected_length) {
    if (spec.num_frames == 0 || spec.n_fft == 0 || spec.hop_length == 0) {
        return {};
    }

    const std::size_t n_fft = spec.n_fft;
    const std::size_t hop = spec.hop_length;
    const std::size_t pad = n_fft / 2;
    const std::size_t padded_len = (spec.num_frames - 1) * hop + n_fft;

    std::vector<float> y(padded_len, 0.0f);
    std::vector<float> win_sum(padded_len, 0.0f);
    const std::vector<float> window = hann_window(n_fft);

    std::vector<std::complex<float>> freq_buf(spec.num_bins);
    std::vector<float> time_buf(n_fft, 0.0f);

    fftwf_plan plan;
    {
        std::lock_guard<std::mutex> lock(g_fftw_mutex);
        plan = fftwf_plan_dft_c2r_1d(static_cast<int>(n_fft),
                                     reinterpret_cast<fftwf_complex*>(freq_buf.data()),
                                     time_buf.data(), FFTW_ESTIMATE);
    }

    const float inv_n = 1.0f / static_cast<float>(n_fft);
    for (std::size_t f = 0; f < spec.num_frames; ++f) {
        std::copy(spec.data.begin() + static_cast<std::ptrdiff_t>(f * spec.num_bins),
                  spec.data.begin() + static_cast<std::ptrdiff_t>((f + 1) * spec.num_bins),
                  freq_buf.begin());
        fftwf_execute(plan);

        const std::size_t start = f * hop;
        for (std::size_t i = 0; i < n_fft; ++i) {
            const float w = window[i];
            y[start + i] += (time_buf[i] * inv_n) * w;
            win_sum[start + i] += w * w;
        }
    }

    {
        std::lock_guard<std::mutex> lock(g_fftw_mutex);
        fftwf_destroy_plan(plan);
    }

    for (std::size_t i = 0; i < padded_len; ++i) {
        if (win_sum[i] > 1e-7f) {
            y[i] /= win_sum[i];
        }
    }

    // Strip center padding
    if (padded_len <= 2 * pad) {
        return {};
    }
    const std::size_t unpadded_len = padded_len - 2 * pad;
    const std::size_t out_len = (expected_length > 0) ? expected_length : unpadded_len;
    std::vector<float> out(out_len, 0.0f);
    const std::size_t copy_len = std::min(out_len, unpadded_len);
    std::copy(y.begin() + static_cast<std::ptrdiff_t>(pad),
              y.begin() + static_cast<std::ptrdiff_t>(pad + copy_len),
              out.begin());
    return out;
}

}  // namespace autodub::dsp
