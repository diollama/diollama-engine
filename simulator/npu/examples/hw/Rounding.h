#pragma once

#include <cstdint>

namespace diollama::npu::gemmini::examples
{
// Magnitude avoids a signed right shift and negating INT64_MIN.
inline int64_t shift_even(int64_t value, unsigned bits)
{
    if (!bits)
        return value;
    const uint64_t magnitude = value < 0 ? -uint64_t(value) : uint64_t(value);
    const auto half = uint64_t{1} << (bits - 1);
    const auto rest = magnitude & (2 * half - 1);
    const auto q = magnitude >> bits;
    const auto rounded = int64_t(q + (rest > half || (rest == half && (q & 1))));
    return value < 0 ? -rounded : rounded;
}
}
