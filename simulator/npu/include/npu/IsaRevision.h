#pragma once

#include <cstdint>
#include <stdexcept>

namespace diollama::npu
{

    enum class Architecture : uint8_t
    {
        Gemmini,
        PoTAL
    };

    // Simulator-defined ISA contract identifiers.
    // These are not official hardware version numbers.
    enum class IsaRevision : uint32_t
    {
        Unspecified   = 0,
        GemminiAisaV1 = 1, // gemmini-aisa @ 185293e
        // Simulator-defined PoTAL behavior; chipyard-aisa @ fab3d262
        // potal/ and potalw4/ are reference profiles, not separate contracts.
        PoTALAisaV1   = 2
    };

    inline Architecture architecture_of(IsaRevision revision)
    {
        switch (revision)
        {
        case IsaRevision::GemminiAisaV1:
            return Architecture::Gemmini;

        case IsaRevision::PoTALAisaV1:
            return Architecture::PoTAL;

        case IsaRevision::Unspecified:
            break;
        }

        throw std::invalid_argument(
            "Missing or unknown ISA revision");
    }
} // namespace diollama::npu
