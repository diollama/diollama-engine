#include "npu/FloatFormat.h"

#include "softfloat.h"

#include <algorithm>
#include <stdexcept>

namespace diollama::npu
{
    std::string float_name(Precision type)
    {
        if (type == Precision::Fp32)
            return "fp32";
        if (type == Precision::Fp16)
            return "fp16";
        if (type == Precision::Bf16)
            return "bf16";
        return "fp" + std::to_string(type.exponent) + "_" + std::to_string(type.significand);
    }

    Precision float_type(std::string_view name)
    {
        if (name == "fp32")
            return Precision::Fp32;
        if (name == "fp16")
            return Precision::Fp16;
        if (name == "bf16")
            return Precision::Bf16;
        // A custom type must fit a token lane. Gemmini checks its own
        // narrower arithmetic limits separately in validate_gemmini().
        const auto component = [](std::string_view digits) -> unsigned {
            if (digits.empty() || digits.size() > 2)
                return 0;
            unsigned value = 0;
            for (char c : digits) {
                if (c < '0' || c > '9')
                    return 0;
                value = value * 10 + unsigned(c - '0');
            }
            return value;
        };
        const auto split = name.find('_');
        if (name.substr(0, 2) == "fp" && split != std::string_view::npos) {
            const unsigned exponent = component(name.substr(2, split - 2));
            const unsigned significand = component(name.substr(split + 1));
            if (exponent && significand && exponent + significand <= 64)
                return {uint8_t(exponent), uint8_t(significand)};
        }
        throw std::invalid_argument("precision must be int8, fp32, fp16, bf16 or fp<exponent>_<significand>, not '" +
                                    std::string(name) + "'");
    }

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

    // Any supported format is exact in fp64, subnormals included.
    float64_t widen(Precision src, uint32_t bits)
    {
        if (!src.supported())
            throw std::invalid_argument("Expected FP source");
        const unsigned kept = src.significand - 1u;
        const uint64_t sign = uint64_t(bits >> (src.bits() - 1) & 1) << 63;
        const uint32_t fraction = bits & ((1u << kept) - 1), top = (1u << src.exponent) - 1;
        const uint32_t exponent = bits >> kept & top;
        const int bias = int(top >> 1);
        if (exponent == top)
            return {sign | 0x7ffull << 52 | (fraction ? 1ull << 51 : 0)};
        if (exponent)
            return {sign | uint64_t(int(exponent) - bias + 1023) << 52 | uint64_t(fraction) << (52 - kept)};
        if (!fraction)
            return {sign};
        const unsigned lead = 31u - unsigned(__builtin_clz(fraction));
        return {sign | uint64_t(1 - bias - int(kept) + int(lead) + 1023) << 52 |
                ((uint64_t(fraction) << (52 - lead)) & ((1ull << 52) - 1))};
    }

    // Round once to nearest even. @value may itself be rounded to odd.
    uint32_t narrow(Precision dst, uint64_t value)
    {
        if (!dst.supported())
            throw std::invalid_argument("Expected FP destination");
        const unsigned kept = dst.significand - 1u;
        const uint32_t top = (1u << dst.exponent) - 1, infinite = top << kept;
        const uint32_t sign = uint32_t(value >> 63) << (dst.bits() - 1);
        const int exponent = int(value >> 52 & 0x7ff), bias = int(top >> 1);
        const uint64_t fraction = value & ((1ull << 52) - 1);
        if (exponent == 0x7ff)
            return fraction ? infinite | 1u << (kept - 1) : sign | infinite;
        if (!exponent)
            return sign; // only a zero: the least product of a supported format is a normal fp64
        const int scale = exponent - 1023, least = 1 - bias;
        if (scale > bias)
            return sign | infinite;
        const uint64_t whole = 1ull << 52 | fraction;
        const unsigned drop = unsigned(std::min(52 - int(kept) + std::max(least - scale, 0), 62));
        const uint64_t rest = whole & ((1ull << drop) - 1), half = 1ull << (drop - 1);
        uint32_t rounded = uint32_t(whole >> drop);
        rounded += rest > half || (rest == half && (rounded & 1));
        // A carry goes on into the exponent, from subnormal to normal and up to infinity.
        return sign | (scale >= least ? (uint32_t(scale + bias) << kept) + (rounded - (1u << kept)) : rounded);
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
    // With the same exponent it is the same number, a NaN's payload included.
    if (dst.exponent == src.exponent && dst.significand >= src.significand)
        return bits << (dst.significand - src.significand);
    return narrow(dst, widen(src, bits).v);
}

uint32_t mac(Precision fmt, uint32_t c, uint32_t a, uint32_t b)
{
    FloatScope scope;
    // The usual formats have an operation of their own, which is faster.
    if (fmt == Precision::Fp32)
        return f32_mulAdd({a}, {b}, {c}).v;
    if (fmt == Precision::Fp16)
        return f16_mulAdd(half(a), half(b), half(c)).v;
    // Preserve which side of a midpoint an inexact result lies on.
    // Nearest-even here would manufacture exact ties.
    softfloat_roundingMode = softfloat_round_odd;
    if (fmt == Precision::Bf16)
        return bf16(f32_mulAdd({a << 16}, {b << 16}, {c << 16}).v);
    return narrow(fmt, f64_mulAdd(widen(fmt, a), widen(fmt, b), widen(fmt, c)).v);
}

uint32_t scale(Precision fmt, uint32_t x, Precision scale_fmt, uint32_t s)
{
    FloatScope scope;
    return mac(fmt, 0, x, to_format(fmt, scale_fmt, s));
}

uint32_t relu(Precision fmt, uint32_t x)
{
    const uint32_t sign = 1u << (fmt.bits() - 1);
    return (x & sign) && (x & (sign - 1)) ? 0 : x;
}

uint32_t add(Precision fmt, uint32_t a, uint32_t b)
{
    const uint32_t one = ((1u << (fmt.exponent - 1)) - 1) << (fmt.significand - 1);
    return mac(fmt, a, b, one);
}

bool greater(Precision fmt, uint32_t a, uint32_t b)
{
    FloatScope scope;
    return f64_lt_quiet(widen(fmt, b), widen(fmt, a));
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

FpResult<int32_t> fp32_to_int_sat(uint32_t bits, uint32_t width)
{
    FloatScope scope;
    if ((bits & 0x7fffffff) > 0x7f800000)
        return {0, true};
    const int64_t most = (int64_t(1) << (width - 1)) - 1;
    const int64_t rounded = f32_to_i32({bits}, softfloat_round_near_even, false);
    return {int32_t(std::clamp(rounded, -most - 1, most)), non_finite(bits)};
}

uint32_t int_to_fp(Precision dst, int64_t x)
{
    if (!x)
        return 0;
    const uint64_t size = x < 0 ? -uint64_t(x) : uint64_t(x);
    const unsigned lead = 63u - unsigned(__builtin_clzll(size)), drop = lead > 52 ? lead - 52 : 0;
    // What does not fit an fp64 is rounded to odd, so that narrow is the one rounding.
    const uint64_t whole = lead > 52 ? size >> drop | ((size & ((1ull << drop) - 1)) != 0) : size << (52 - lead);
    return narrow(dst, uint64_t(x < 0) << 63 | uint64_t(lead + 1023) << 52 | (whole & ((1ull << 52) - 1)));
}

int64_t fp_to_int_sat(Precision src, uint32_t bits, uint32_t width)
{
    const uint64_t value = widen(src, bits).v, fraction = value & ((1ull << 52) - 1);
    const int exponent = int(value >> 52 & 0x7ff) - 1023;
    const uint64_t most = (1ull << (width - 1)) - 1 + (value >> 63);
    if (exponent == 1024 && fraction)
        return 0;
    uint64_t size = 0;
    if (exponent >= int(width) - 1) {
        size = most;
    } else if (exponent >= 52) {
        size = (1ull << 52 | fraction) << (exponent - 52);
    } else if (exponent >= -1) {
        const uint64_t whole = 1ull << 52 | fraction;
        const unsigned drop = unsigned(52 - exponent);
        const uint64_t rest = whole & ((1ull << drop) - 1), half = 1ull << (drop - 1);
        size = whole >> drop;
        size = std::min(size + (rest > half || (rest == half && (size & 1))), most);
    }
    return int64_t(value >> 63 ? -size : size);
}
}
