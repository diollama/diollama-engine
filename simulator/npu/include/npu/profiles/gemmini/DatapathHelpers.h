#pragma once

#include <vector>

#include "npu/LocalMemory.h"
#include "npu/profiles/gemmini/Isa.h"

namespace diollama::npu::gemmini
{

uint32_t log2_up(uint64_t n);

inline uint32_t blocks_for(uint32_t cols, uint32_t dim)
{
    return (cols + dim - 1) / dim;
}

/* Shared with MVOUT, EX and loop expansion. */
uint32_t dma_max_blocks(const NpuConfig &config, uint32_t elem_bits);
void scale_row(std::vector<int64_t> &elems, uint32_t scale_bits, uint32_t bits);

/* EX and ST have separate controls but share the small ACC read path. */
void narrow_fp_acc(std::vector<int64_t> &row, const NpuConfig &config, uint32_t activation,
                   uint32_t scale_bits);

/* Read-only geometry shared by allocation and execution, not their registers. */
struct FootprintContext
{
    const NpuConfig               &config;
    const LocalMemory             &mem;
    const isa::LocalAddressLayout &layout;

    uint16_t narrow_local_stride(uint16_t stride) const;
    isa::MatrixOperand mesh_operand(uint64_t reg) const;

    /* The dataflow a CONFIG_EX selects: its own bit only when the array
     * supports both (ExecuteController.scala:77,559). */
    bool configured_ws(bool requested) const noexcept;
};

} /* namespace diollama::npu::gemmini */
