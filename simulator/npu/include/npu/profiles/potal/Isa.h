#pragma once

#include "npu/isa/Decode.h"

namespace diollama::npu::potal
{

/* Base commands retain their Gemmini funct7 values. */
enum class Funct : uint8_t
{
    // PoTAL extensions.
    ScaleWrite           = 23,
    ScaleRelease         = 24,
    AcceleratorFence     = 25,

    IndexWrite           = 26,
    IndexConfig          = 27,

    ResidentView         = 28,
    LdbOnly              = 29,
    Stream               = 30,

    // Experimental PoTAL index queue.
    IndexQueueHeader     = 32,
    IndexQueueBegin      = 33,
    IndexQueuePush       = 34,
    IndexQueueSeal       = 35,
    IndexQueueApply      = 36,
    IndexQueueGuardFence = 37,
};

constexpr bool is_index_queue(Funct f) noexcept
{
    return f >= Funct::IndexQueueHeader && f <= Funct::IndexQueueGuardFence;
}

constexpr bool is_extension(Funct f) noexcept
{
    return (f >= Funct::ScaleWrite && f <= Funct::Stream) || is_index_queue(f);
}

isa::Decoder<Funct> decode;

} // namespace diollama::npu::potal
