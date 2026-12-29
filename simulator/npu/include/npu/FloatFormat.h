#pragma once

#include <string>
#include <string_view>

#include "npu/NpuConfig.h"

namespace diollama::npu
{
    // One spelling for a float type: fp32, fp16, bf16, or fp<exponent bits>_<significand bits>
    // as Chisel's Float(e, s) has them. float_type throws std::invalid_argument for anything else.
    std::string float_name(Precision type);
    Precision float_type(std::string_view name);

    // Raw FP encodings, in the low bits where a format has fewer than 32.
    uint32_t to_format(Precision dst, Precision src, uint32_t bits);
    // Gemmini self.mac(a, b): round c + a*b once in fmt.
    uint32_t mac(Precision fmt, uint32_t c, uint32_t a, uint32_t b);
    uint32_t scale(Precision fmt, uint32_t x, Precision scale_fmt, uint32_t s);
    uint32_t relu(Precision fmt, uint32_t x);
    uint32_t add(Precision fmt, uint32_t a, uint32_t b);
    bool greater(Precision fmt, uint32_t a, uint32_t b);

    // Generated units need to distinguish a non-finite operand (e.g. a
    // bad scale) from overflow of a product of two finite operands.
    template<class T>
    struct FpResult
    {
        T value;
        bool non_finite_input;
    };

    uint32_t int32_to_fp32(int32_t x);
    [[nodiscard]] FpResult<uint32_t> fp32_mul(uint32_t a, uint32_t b);
    // Round to nearest even, then saturate to a signed integer of up to 32 bits. Infinities saturate; NaN yields 0.
    [[nodiscard]] FpResult<int32_t> fp32_to_int_sat(uint32_t bits, uint32_t width);
    // The same between any format and signed integers of up to 64 bits.
    uint32_t int_to_fp(Precision dst, int64_t x);
    int64_t fp_to_int_sat(Precision src, uint32_t bits, uint32_t width);
}
