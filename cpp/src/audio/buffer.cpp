#include "autodub/audio/buffer.hpp"
#include "autodub/util/simd.hpp"

#include <algorithm>
#include <cmath>

namespace autodub::audio {

AudioBuffer::AudioBuffer(std::size_t num_frames, int sample_rate, int channels)
    : data_(num_frames * static_cast<std::size_t>(std::max(1, channels)), 0.0f),
      sample_rate_(sample_rate),
      channels_(std::max(1, channels)) {}

AudioBuffer::AudioBuffer(std::vector<float> samples, int sample_rate, int channels)
    : data_(std::move(samples)),
      sample_rate_(sample_rate),
      channels_(std::max(1, channels)) {}

AudioBuffer::AudioBuffer(std::span<const float> view, int sample_rate, int channels)
    : data_(view.begin(), view.end()),
      sample_rate_(sample_rate),
      channels_(std::max(1, channels)) {}

float AudioBuffer::rms() const noexcept {
    if (data_.empty()) return 0.0f;
    const float sq = autodub::util::simd::sum_squares(data_.data(), data_.size());
    return std::sqrt(sq / static_cast<float>(data_.size()));
}

float AudioBuffer::peak() const noexcept {
    float max_val = 0.0f;
    for (float v : data_) {
        max_val = std::max(max_val, std::abs(v));
    }
    return max_val;
}

AudioBuffer AudioBuffer::slice_sec(double start_sec, double end_sec) const {
    if (end_sec <= start_sec || data_.empty() || sample_rate_ <= 0) {
        return AudioBuffer(0, sample_rate_, channels_);
    }
    const std::size_t start_frame = static_cast<std::size_t>(
        std::max(0.0, std::round(start_sec * sample_rate_)));
    const std::size_t end_frame = static_cast<std::size_t>(
        std::min(static_cast<double>(num_frames()), std::round(end_sec * sample_rate_)));
    if (end_frame <= start_frame) {
        return AudioBuffer(0, sample_rate_, channels_);
    }
    const std::size_t s = start_frame * static_cast<std::size_t>(channels_);
    const std::size_t e = end_frame * static_cast<std::size_t>(channels_);
    return AudioBuffer(std::span<const float>(data_.data() + s, e - s), sample_rate_, channels_);
}

AudioBuffer AudioBuffer::to_mono() const {
    if (channels_ <= 1) return *this;
    const std::size_t frames = num_frames();
    std::vector<float> mono(frames, 0.0f);
    const float inv_ch = 1.0f / static_cast<float>(channels_);
    for (std::size_t f = 0; f < frames; ++f) {
        float sum = 0.0f;
        for (int c = 0; c < channels_; ++c) {
            sum += data_[f * static_cast<std::size_t>(channels_) + static_cast<std::size_t>(c)];
        }
        mono[f] = sum * inv_ch;
    }
    return AudioBuffer(std::move(mono), sample_rate_, 1);
}

}  // namespace autodub::audio
