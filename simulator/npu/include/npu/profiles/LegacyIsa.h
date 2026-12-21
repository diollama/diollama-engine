#pragma once

#include "npu/profiles/gemmini/Isa.h"
#include "npu/profiles/potal/Isa.h"

namespace diollama::npu::isa
{

/* Compatibility for callers of the original two-argument decoder only.
 * Devices call their own profile directly. */
inline DecodedCommand decode_command(const RawCommand &cmd, Architecture arch) noexcept
{
    if (arch != Architecture::PoTAL)
        return gemmini::decode(cmd);
    const auto result = potal::decode(cmd);
    return {result.status, static_cast<Funct>(result.funct)};
}

} // namespace diollama::npu::isa
