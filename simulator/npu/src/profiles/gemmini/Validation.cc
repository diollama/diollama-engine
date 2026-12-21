#include "npu/NpuConfig.h"

namespace diollama::npu
{

void NpuConfig::validate_gemmini() const
{
    validate();
    if (architecture() != Architecture::Gemmini)
        throw std::invalid_argument(
            "GemminiDevice needs a Gemmini configuration");

    // Gemmini's loop engines compute DRAM offsets in whole bytes.
    // Generic LocalMemory/PoTAL packed precisions remain valid.
    if (input_bits % 8 != 0)
        throw std::invalid_argument(
            "GemminiDevice requires byte-aligned input elements");
    if (dma_max_bytes < spad_row_bytes() || dma_max_bytes > 32768)
        throw std::invalid_argument(
            "Gemmini DMA max bytes must fit a SPAD row and the ISA column field");
}

} // namespace diollama::npu
