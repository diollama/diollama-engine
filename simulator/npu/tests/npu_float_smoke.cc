#include "npu/FloatFormat.h"
#include "softfloat.h"

#include <cmath>
#include <iostream>
#include <vector>
#include <cstring>

using namespace diollama::npu;

/* Every sum and product of a small format against its definition: the nearest of all its numbers,
 * an even one between two. They are exact in a double. */
static int exhaustive(Precision fmt)
{
  const uint32_t kept = fmt.significand - 1u, top = (1u << fmt.exponent) - 1, sign = 1u << (fmt.bits() - 1);
  const int bias = int(top >> 1);
  std::vector<double> numbers;
  for (uint32_t bits = 0; bits < top << kept; ++bits) {
    const int exponent = int(bits >> kept), fraction = int(bits & ((1u << kept) - 1));
    numbers.push_back(std::ldexp(exponent ? fraction + (1 << kept) : fraction, std::max(exponent, 1) - bias - int(kept)));
  }
  const double beyond = std::ldexp(1.0, bias + 1);
  const auto value = [&](uint32_t bits) { return bits & sign ? -numbers[bits & ~sign] : numbers[bits]; };
  const auto nearest = [&](double x) {
    const uint32_t minus = std::signbit(x) ? sign : 0;
    x = std::fabs(x);
    uint32_t best = 0;
    for (uint32_t at = 1; at <= numbers.size(); ++at) {
      const double next = at < numbers.size() ? numbers[at] : beyond, had = x - numbers[best];
      if (next - x < had || (next - x == had && !(at & 1)))
        best = at;
      if (best != at || at == numbers.size())
        break;
    }
    return minus | best;
  };
  int failures = 0;
  const uint32_t count = uint32_t(numbers.size());
  for (uint32_t i = 0; i < 2 * count; ++i)
    for (uint32_t j = 0; j < 2 * count; ++j)
      for (uint32_t k = 0; k < 2 * count; k += 3) {
        const auto of = [&](uint32_t n) { return n < count ? n : sign | (n - count); };
        const double exact = value(of(i)) + value(of(j)) * value(of(k));
        failures += mac(fmt, of(i), of(j), of(k)) != nearest(exact);
      }
  for (uint32_t bits = 0; bits < count; ++bits) {
    failures += to_format(fmt, Precision::Fp32, to_format(Precision::Fp32, fmt, bits)) != bits;
    failures += to_format(Precision::Fp32, fmt, bits) != f64_to_f32({[&] {
      uint64_t raw;
      std::memcpy(&raw, &numbers[bits], sizeof raw);
      return raw;
    }()}).v;
  }
  if (failures)
    std::cerr << "FLOAT_FAIL Float(" << +fmt.exponent << ", " << +fmt.significand << "): " << failures << '\n';
  return failures;
}

int main() {
  static constexpr auto F = Precision::Fp32;
  static constexpr auto H = Precision::Fp16;
  static constexpr auto B = Precision::Bf16;
  int failures = 0;
  auto check = [&](const char* name, uint32_t expected, auto operation) {
    softfloat_roundingMode = softfloat_round_max;
    softfloat_detectTininess = softfloat_tininess_beforeRounding;
    softfloat_exceptionFlags = softfloat_flag_infinite;
    const uint32_t actual = operation();
    const bool restored = softfloat_roundingMode == softfloat_round_max &&
                          softfloat_detectTininess == softfloat_tininess_beforeRounding &&
                          softfloat_exceptionFlags == softfloat_flag_infinite;
    if (actual != expected || !restored) {
      ++failures;
      std::cerr << "FLOAT_FAIL " << name << std::hex << " expected=" << expected
                << " actual=" << actual << (restored ? "" : " leaked state") << '\n';
    } else {
      std::cout << "FLOAT_PASS " << name << '\n';
    }
    return actual;
  };

  check("F fused", 0xa8800000, [] { return mac(F, 0xbf800000, 0x3f800001, 0x3f7ffffe); });
  check("H fused", 0x8010, [] { return mac(H, 0xbc00, 0x3c01, 0x3bfe); });
  check("B fused", 0xb880, [] { return mac(B, 0xbf80, 0x3f81, 0x3f7e); });
  check("B 0001,3fc0,3f83", 0x3fc5, [] { return mac(B, 0x0001, 0x3fc0, 0x3f83); });
  check("B 8001,3fe0,7f12", 0x7f7f, [] { return mac(B, 0x8001, 0x3fe0, 0x7f12); });
  check("B half minimum", 0, [] { return mac(B, 0, 1, 0x3f00); });
  check("B above half minimum", 1, [] { return mac(B, 0, 1, 0x3f01); });
  check("B negative underflow", 0x8000, [] { return mac(B, 0, 0x8001, 1); });
  check("B opposite zeros", 0, [] { return mac(B, 0x8000, 0x3f80, 0); });
  check("B negative zeros", 0x8000, [] { return mac(B, 0x8000, 0xbf80, 0); });
  check("B zero times infinity", 0x7fc0, [] { return mac(B, 0, 0, 0x7f80); });
  check("B signaling NaN", 0x7fc0, [] { return mac(B, 0, 0xff81, 0x3f80); });

  check("H scale negative zero", 0, [] { return scale(H, 0x8000, H, 0x3c00); });
  check("H scale low bits", 0x4000, [] { return scale(H, 0x3c00, H, 0xdead4000); });
  check("B resize before scale", 0x3fc0, [] { return scale(B, 0x3fc0, F, 0x3f808000); });
  const auto scaled = check("F accumulator scale", 0x3fc0c000, [] {
    return scale(F, 0x3fc00000, F, 0x3f808000);
  });
  check("B small accumulator read", 0x3fc1, [&] { return to_format(B, F, scaled); });
  check("F to H max finite", 0x7bff, [] { return to_format(H, F, 0x477fefff); });
  check("F to H overflow", 0x7c00, [] { return to_format(H, F, 0x477ff000); });
  check("B to F payload", 0xff810000, [] { return to_format(F, B, 0xff81); });
  // gem5's f16_to_f32 uses defaultNaNF32UI, unlike equal-exponent widening.
  check("H to F canonical NaN", 0x7fc00000, [] { return to_format(F, H, 0xfc01); });
  check("H to B", 0x3fc0, [] { return to_format(B, H, 0x3e00); });
  check("B to H", 0x3e00, [] { return to_format(H, B, 0x3fc0); });
  check("H identity payload", 0xfc01, [] { return to_format(H, H, 0xfc01); });
  check("F ReLU negative zero", 0x80000000, [] { return relu(F, 0x80000000); });
  check("F ReLU negative NaN", 0, [] { return relu(F, 0xffc00001); });
  check("F ReLU positive NaN", 0x7fa00001, [] { return relu(F, 0x7fa00001); });
  check("B ReLU negative infinity", 0, [] { return relu(B, 0xff80); });
  check("H greater negative", true, [] { return greater(H, 0xbc00, 0xc000); });
  check("B unordered", false, [] { return greater(B, 0xff81, 0x3f80); });
  check("F equal zeros", false, [] { return greater(F, 0, 0x80000000); });
  check("F accumulator tie", 0x3f800002, [] { return add(Precision::Fp32, 0x3f800001, 0x33800000); });

  constexpr uint32_t one = 0x3f800000;
  uint32_t d = one;
  d = check("D plus 2^24", 0x4b800000, [&] { return mac(F, d, 0x4b800000, one); });
  d = check("D minus 2^24", 0, [&] { return mac(F, d, 0xcb800000, one); });
  d = check("D plus one", one, [&] { return mac(F, d, one, one); });
  check("D ordered result", one, [&] { return mac(F, d, 0, one); });
  for (const Precision fmt : {Precision{3, 4}, Precision{4, 4}, Precision{2, 5}})
    failures += exhaustive(fmt);
  // The arithmetic for any format agrees with that of the usual ones.
  softfloat_roundingMode = softfloat_round_near_even;
  softfloat_detectTininess = softfloat_tininess_afterRounding;
  uint32_t bits = 1;
  for (int i = 0; i < 2000000 && failures < 20; ++i) {
    bits = bits * 1664525 + 1013904223;
    const uint32_t x = bits ^ bits >> 15;
    failures += to_format(H, F, x) != f32_to_f16({x}).v;
  }
  return failures ? 1 : 0;
}
