#include "autodub/audio/ring.hpp"

#include <algorithm>

namespace autodub::audio {

RingBuffer::RingBuffer(std::size_t capacity_samples)
    : capacity_(capacity_samples + 1), buffer_(capacity_samples + 1, 0.0f) {}

std::size_t RingBuffer::available_read() const noexcept {
    const std::size_t w = write_pos_.load(std::memory_order_acquire);
    const std::size_t r = read_pos_.load(std::memory_order_relaxed);
    if (w >= r) return w - r;
    return capacity_ - (r - w);
}

std::size_t RingBuffer::available_write() const noexcept {
    return (capacity_ - 1) - available_read();
}

std::size_t RingBuffer::write(std::span<const float> src) noexcept {
    const std::size_t avail = available_write();
    const std::size_t to_write = std::min(avail, src.size());
    std::size_t w = write_pos_.load(std::memory_order_relaxed);
    for (std::size_t i = 0; i < to_write; ++i) {
        buffer_[w] = src[i];
        w = (w + 1) % capacity_;
    }
    write_pos_.store(w, std::memory_order_release);
    return to_write;
}

std::size_t RingBuffer::read(std::span<float> dst) noexcept {
    const std::size_t avail = available_read();
    const std::size_t to_read = std::min(avail, dst.size());
    std::size_t r = read_pos_.load(std::memory_order_relaxed);
    for (std::size_t i = 0; i < to_read; ++i) {
        dst[i] = buffer_[r];
        r = (r + 1) % capacity_;
    }
    read_pos_.store(r, std::memory_order_release);
    return to_read;
}

void RingBuffer::clear() noexcept {
    read_pos_.store(0, std::memory_order_relaxed);
    write_pos_.store(0, std::memory_order_relaxed);
}

}  // namespace autodub::audio
