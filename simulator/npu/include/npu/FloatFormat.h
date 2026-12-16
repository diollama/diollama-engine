#pragma once

#include "npu/NpuConfig.h"

namespace diollama::npu
{
    // Raw FP encodings, with FP16 and BF16 in bits [15:0].
    uint32_t to_format(Precision dst, Precision src, uint32_t bits);
    // Gemmini self.mac(a, b): round c + a*b once in fmt.
    uint32_t mac(Precision fmt, uint32_t c, uint32_t a, uint32_t b);
    uint32_t scale(Precision fmt, uint32_t x, Precision scale_fmt, uint32_t s);
    uint32_t relu(Precision fmt, uint32_t x);
    uint32_t acc_add(uint32_t acc, uint32_t incoming);
    bool greater(Precision fmt, uint32_t a, uint32_t b);
}
