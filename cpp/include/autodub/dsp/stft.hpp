#pragma once

#include <complex>
#include <cstddef>
#include <span>
#include <vector>

namespace autodub::dsp {

struct Spectrogram {
    std::size_t num_frames{0};
    std::size_t num_bins{0};      // n_fft / 2 + 1
    std::size_t n_fft{1024};
    std::size_t hop_length{256};
    std::vector<std::complex<float>> data;  // row-major: [frame * num_bins + bin]

    std::complex<float>& at(std::size_t frame, std::size_t bin) noexcept {
        return data[frame * num_bins + bin];
    }
    const std::complex<float>& at(std::size_t frame, std::size_t bin) const noexcept {
        return data[frame * num_bins + bin];
    }
};

std::vector<float> hann_window(std::size_t length);

Spectrogram stft(std::span<const float> signal, std::size_t n_fft = 1024,
                 std::size_t hop_length = 256);

std::vector<float> istft(const Spectrogram& spec, std::size_t expected_length = 0);

}  // namespace autodub::dsp
