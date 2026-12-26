#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace autodub::audio {

class AudioBuffer {
public:
    AudioBuffer() = default;
    AudioBuffer(std::size_t num_frames, int sample_rate = 48000, int channels = 1);
    AudioBuffer(std::vector<float> samples, int sample_rate = 48000, int channels = 1);
    AudioBuffer(std::span<const float> view, int sample_rate = 48000, int channels = 1);

    std::size_t num_samples() const noexcept { return data_.size(); }
    std::size_t num_frames() const noexcept {
        return channels_ > 0 ? data_.size() / static_cast<std::size_t>(channels_) : 0;
    }
    int sample_rate() const noexcept { return sample_rate_; }
    int channels() const noexcept { return channels_; }
    double duration_sec() const noexcept {
        return sample_rate_ > 0 ? static_cast<double>(num_frames()) / sample_rate_ : 0.0;
    }

    float* data() noexcept { return data_.data(); }
    const float* data() const noexcept { return data_.data(); }
    std::span<float> span() noexcept { return std::span<float>(data_); }
    std::span<const float> span() const noexcept { return std::span<const float>(data_); }
    const std::vector<float>& vector() const noexcept { return data_; }
    std::vector<float>& vector() noexcept { return data_; }

    float rms() const noexcept;
    float peak() const noexcept;

    AudioBuffer slice_sec(double start_sec, double end_sec) const;
    AudioBuffer to_mono() const;

private:
    std::vector<float> data_;
    int sample_rate_{48000};
    int channels_{1};
};

}  // namespace autodub::audio
