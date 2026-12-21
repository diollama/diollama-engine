#pragma once

#include "npu/LocalMemory.h"
#include "npu/gemmini/Commands.h"
#include "npu/isa/Decoder.h"
#include "npu/runtime/RowRange.h"

namespace diollama::npu::gemmini
{

uint32_t log2_up(uint64_t n);

inline uint32_t blocks_for(uint32_t cols, uint32_t dim)
{
    return (cols + dim - 1) / dim;
}

enum class Queue : uint8_t { Load, Execute, Store };

struct Footprint
{
    Queue             queue;
    runtime::RowRange opa;
    runtime::RowRange opb;
    bool              opa_is_dst;
};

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

struct AllocationState
{
    /* CONFIG values as seen at allocation, for operand ranges (the RTL
     * reads its config registers the same way). */
    uint16_t alloc_block_stride_[3] = {0, 0, 0};
    uint8_t  alloc_pixel_repeats_[3] = {1, 1, 1};
    uint16_t alloc_a_stride_        = 1;
    uint16_t alloc_c_stride_        = 1;
    bool     alloc_a_transpose_     = false;
    bool     alloc_b_transpose_     = false;
    bool     alloc_ws_              = false;
    uint32_t alloc_store_rows_      = 0;  /* pooled MVOUT ignores operand.rows */

    void apply_config(const RawCommand &cmd, const FootprintContext &ctx);
};

Footprint evaluate_footprint(const CommandSpec &spec, const RawCommand &cmd,
                             const AllocationState &state, const FootprintContext &ctx);

} /* namespace diollama::npu::gemmini */
