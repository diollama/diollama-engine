#include "npu/FloatFormat.h"
#include "softfloat.h"

#include <cstdlib>
#include <iostream>

using namespace diollama::npu;

int main()
{
    int failures = 0;
    auto check = [&](const char *name, auto expected, auto operation) {
        softfloat_roundingMode = softfloat_round_max;
        softfloat_detectTininess = softfloat_tininess_beforeRounding;
        softfloat_exceptionFlags = softfloat_flag_infinite;
        const auto actual = operation();
        const bool restored = softfloat_roundingMode == softfloat_round_max &&
            softfloat_detectTininess == softfloat_tininess_beforeRounding &&
            softfloat_exceptionFlags == softfloat_flag_infinite;
        if (actual.value != expected.value ||
            actual.non_finite_input != expected.non_finite_input || !restored) {
            ++failures;
            std::cerr << "FAIL " << name << std::hex
                      << " expected=" << +expected.value << "/" << expected.non_finite_input
                      << " actual=" << +actual.value << "/" << actual.non_finite_input
                      << (restored ? "" : " leaked state") << '\n';
        } else {
            std::cout << "PASS " << name << '\n';
        }
    };

    using F = FpResult<uint32_t>;
    using I = FpResult<int32_t>;
    auto convert = [&](const char *name, int32_t x, uint32_t expected) {
        check(name, F{expected, false}, [=] { return F{int32_to_fp32(x), false}; });
    };
    convert("INT32_MIN", INT32_MIN, 0xcf000000);
    convert("INT32_MAX", INT32_MAX, 0x4f000000);
    convert("tie down", 16777217, 0x4b800000);
    convert("tie up", 16777219, 0x4b800002);

    check("signed zero", F{0x80000000, false}, [] { return fp32_mul(0, 0xbf800000); });
    check("exact subnormal", F{0x00400000, false}, [] { return fp32_mul(0x00800000, 0x3f000000); });
    check("half minimum", F{0, false}, [] { return fp32_mul(1, 0x3f000000); });
    check("subnormal tie up", F{2, false}, [] { return fp32_mul(3, 0x3f000000); });
    check("finite overflow", F{0x7f800000, false}, [] { return fp32_mul(0x7f7fffff, 0x40000000); });
    check("zero times infinity", F{0x7fc00000, true}, [] { return fp32_mul(0, 0x7f800000); });
    check("signaling NaN", F{0x7fc00000, true}, [] { return fp32_mul(0xff800001, 0x3f800000); });

    check("2.5", I{2, false}, [] { return fp32_to_int_sat(0x40200000, 8); });
    check("-3.5", I{-4, false}, [] { return fp32_to_int_sat(0xc0600000, 8); });
    check("127.5", I{127, false}, [] { return fp32_to_int_sat(0x42ff0000, 8); });
    check("-127.5", I{-128, false}, [] { return fp32_to_int_sat(0xc2ff0000, 8); });
    check("maximum finite", I{127, false}, [] { return fp32_to_int_sat(0x7f7fffff, 8); });
    check("minimum finite", I{-128, false}, [] { return fp32_to_int_sat(0xff7fffff, 8); });
    check("+infinity", I{127, true}, [] { return fp32_to_int_sat(0x7f800000, 8); });
    check("-infinity", I{-128, true}, [] { return fp32_to_int_sat(0xff800000, 8); });
    check("quiet NaN", I{0, true}, [] { return fp32_to_int_sat(0xffc00001, 8); });
    check("16 bits", I{300, false}, [] { return fp32_to_int_sat(0x43960000, 16); });
    check("16 bits at most", I{-32768, false}, [] { return fp32_to_int_sat(0xc7800100, 16); });
    check("32 bits at most", I{INT32_MAX, false}, [] { return fp32_to_int_sat(0x4f000000, 32); });

    using W = FpResult<int64_t>;
    constexpr Precision small{4, 4};
    auto whole = [&](const char *name, Precision fmt, uint32_t bits, uint32_t width, int64_t expected) {
        check(name, W{expected, false}, [=] { return W{fp_to_int_sat(fmt, bits, width), false}; });
    };
    auto real = [&](const char *name, Precision fmt, int64_t x, uint32_t expected) {
        check(name, F{expected, false}, [=] { return F{int_to_fp(fmt, x), false}; });
    };
    whole("fp16 2.5", Precision::Fp16, 0x4100, 8, 2);
    whole("fp16 -3.5", Precision::Fp16, 0xc300, 8, -4);
    whole("fp16 below a half", Precision::Fp16, 0x37ff, 8, 0);
    whole("fp16 at most", Precision::Fp16, 0x7bff, 8, 127);
    whole("fp16 -infinity", Precision::Fp16, 0xfc00, 12, -2048);
    whole("bf16 NaN", Precision::Bf16, 0x7fc0, 8, 0);
    whole("fp32 to 64 bits", Precision::Fp32, 0x5e800000, 64, int64_t(1) << 62);
    whole("fp32 to 64 bits at least", Precision::Fp32, 0xdf800000, 64, INT64_MIN);
    real("fp16 of 1 << 20", Precision::Fp16, 1 << 20, 0x7c00);
    real("fp32 of INT64_MIN", Precision::Fp32, INT64_MIN, 0xdf000000);
    // Rounded to fp32 first this would be a tie, and end one lower.
    real("one rounding", Precision::Bf16, (int64_t(0x101) << 32) + 1, 0x5381);
    // Every number of a small format that is whole comes back.
    for (int64_t x = -240; x <= 240; ++x)
        if (const int64_t back = fp_to_int_sat(small, int_to_fp(small, x), 9); back != x && std::abs(x) < 16) {
            ++failures;
            std::cerr << "FAIL fp4_4 of " << x << " comes back as " << back << '\n';
        }
    return failures ? 1 : 0;
}
