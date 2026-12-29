#include "diollama/hw/Module.h"

#include <cstdio>
#include <stdexcept>

#include "npu/FloatFormat.h"

namespace diollama::hw
{

std::string Type::text() const
{
    switch (kind) {
    case Kind::Int: return "int" + std::to_string(bits);
    case Kind::Fp: return npu::float_name(precision);
    case Kind::Bits: break;
    }
    return "bits" + std::to_string(bits);
}

Type Type::parse(std::string_view text)
{
    const std::string spelling(text);
    unsigned width = 0;
    int      read  = 0;
    if (std::sscanf(spelling.c_str(), "int%2u%n", &width, &read) == 1 && std::size_t(read) == spelling.size() &&
        width >= 1 && width <= 64)
        return integer(width);
    if (std::sscanf(spelling.c_str(), "bits%2u%n", &width, &read) == 1 && std::size_t(read) == spelling.size() &&
        width >= 1 && width <= 64)
        return raw(width);
    if (spelling.compare(0, 2, "fp") == 0 || spelling == "bf16")
        return fp(npu::float_type(spelling));
    throw std::invalid_argument("type must be int<1..64>, bits<1..64>, fp32, fp16, bf16 or fp<exponent>_<significand>, not '" +
                                spelling + "'");
}

} /* namespace diollama::hw */
