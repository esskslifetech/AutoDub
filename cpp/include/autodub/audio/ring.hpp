#pragma once

#include <atomic>
#include <cstddef>
#include <span>
#include <vector>

namespace autodub::audio {

class RingBuffer {
public:
    explicit RingBuffer(std::size_t capacity_samples);

    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t available_read() const noexcept;
    std::size_t available_write() const noexcept;

    std::size_t write(std::span<const float> src) noexcept;
    std::size_t read(std::span<float> dst) noexcept;
    void clear() noexcept;

private:
    std::size_t capacity_;
    std::vector<float> buffer_;
    std::atomic<std::size_t> read_pos_{0};
    std::atomic<std::size_t> write_pos_{0};
};

}  // namespace autodub::audio
