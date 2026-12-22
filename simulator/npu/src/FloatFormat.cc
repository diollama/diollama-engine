#include "npu/FloatFormat.h"

#include "softfloat.h"

#include <algorithm>

namespace diollama::npu
{
namespace
{
    // gem5's RISC-V instructions use the same SoftFloat globals.
    struct FloatScope
    {
        const uint_fast8_t mode = softfloat_roundingMode;
        const uint_fast8_t tininess = softfloat_detectTininess;
        const uint_fast8_t flags = softfloat_exceptionFlags;

        FloatScope()
        {
            softfloat_roundingMode = softfloat_round_near_even;
            softfloat_detectTininess = softfloat_tininess_afterRounding;
        }

        ~FloatScope()
        {
            softfloat_roundingMode = mode;
            softfloat_detectTininess = tininess;
            softfloat_exceptionFlags = flags;
        }
    };

    bool non_finite(uint32_t bits)
    {
        return (bits & 0x7f800000) == 0x7f800000;
    }

    float16_t half(uint32_t bits)
    {
        return {static_cast<uint16_t>(bits)};
    }

    float32_t widen(Precision src, uint32_t bits)
    {
        switch (src) {
          case Precision::Fp32: return {bits};
          case Precision::Fp16: return f16_to_f32(half(bits));
          case Precision::Bf16: return {bits << 16};
          case Precision::Int8: throw std::invalid_argument("Expected FP source");
        }
        throw std::invalid_argument("Unknown FP source");
    }

    uint32_t bf16(uint32_t bits)
    {
        if ((bits & 0x7fffffff) > 0x7f800000)
            return 0x7fc0;
        return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
    }
}

uint32_t to_format(Precision dst, Precision src, uint32_t bits)
{
    FloatScope scope;
    if (dst == src)
        return bits;
    const auto value = widen(src, bits);
    switch (dst) {
      case Precision::Fp32: return value.v;
      case Precision::Fp16: return f32_to_f16(value).v;
      case Precision::Bf16: return bf16(value.v);
      case Precision::Int8: break;
    }
    throw std::invalid_argument("Expected FP destination");
}

uint32_t mac(Precision fmt, uint32_t c, uint32_t a, uint32_t b)
{
    FloatScope scope;
    switch (fmt) {
      case Precision::Fp32:
        return f32_mulAdd({a}, {b}, {c}).v;
      case Precision::Fp16:
        return f16_mulAdd(half(a), half(b), half(c)).v;
      case Precision::Bf16:
        // Preserve which side of a BF16 midpoint an inexact FP32 result
        // lies on. Nearest-even here would manufacture exact ties.
        softfloat_roundingMode = softfloat_round_odd;
        return bf16(f32_mulAdd({a << 16}, {b << 16}, {c << 16}).v);
      case Precision::Int8: break;
    }
    throw std::invalid_argument("Expected FP MAC format");
}

uint32_t scale(Precision fmt, uint32_t x, Precision scale_fmt, uint32_t s)
{
    FloatScope scope;
    return mac(fmt, 0, x, to_format(fmt, scale_fmt, s));
}

uint32_t relu(Precision fmt, uint32_t x)
{
    FloatScope scope;
    const uint32_t sign = fmt == Precision::Fp32 ? 0x80000000u : 0x8000u;
    return (x & sign) && (x & (sign - 1)) ? 0 : x;
}

uint32_t acc_add(uint32_t acc, uint32_t incoming)
{
    FloatScope scope;
    return f32_mulAdd({incoming}, {0x3f800000}, {acc}).v;
}

bool greater(Precision fmt, uint32_t a, uint32_t b)
{
    FloatScope scope;
    return f32_lt_quiet(widen(fmt, b), widen(fmt, a));
}

uint32_t int32_to_fp32(int32_t x)
{
    FloatScope scope;
    return i32_to_f32(x).v;
}

FpResult<uint32_t> fp32_mul(uint32_t a, uint32_t b)
{
    FloatScope scope;
    return {f32_mul({a}, {b}).v, non_finite(a) || non_finite(b)};
}

FpResult<int8_t> fp32_to_int8_sat(uint32_t bits)
{
    FloatScope scope;
    if ((bits & 0x7fffffff) > 0x7f800000)
        return {0, true};
    const auto rounded = f32_to_i32({bits}, softfloat_round_near_even, false);
    return {static_cast<int8_t>(std::clamp<int_fast32_t>(rounded, -128, 127)),
            non_finite(bits)};
}
}
