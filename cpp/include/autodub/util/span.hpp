#pragma once

#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace autodub::util {

template <typename T>
using Span = std::span<T>;

template <typename T>
using ConstSpan = std::span<const T>;

template <typename T>
inline Span<T> subspan_safe(Span<T> s, std::size_t offset, std::size_t count) {
    if (offset >= s.size()) {
        return Span<T>{};
    }
    const std::size_t actual_count = (offset + count > s.size()) ? (s.size() - offset) : count;
    return s.subspan(offset, actual_count);
}

template <typename T>
inline ConstSpan<T> subspan_safe(ConstSpan<T> s, std::size_t offset, std::size_t count) {
    if (offset >= s.size()) {
        return ConstSpan<T>{};
    }
    const std::size_t actual_count = (offset + count > s.size()) ? (s.size() - offset) : count;
    return s.subspan(offset, actual_count);
}

}  // namespace autodub::util
