#pragma once

#include "npu/gemmini/Commands.h"
#include "npu/profiles/gemmini/DatapathHelpers.h"
#include "npu/runtime/RowRange.h"

namespace diollama::npu::gemmini
{

enum class Queue : uint8_t { Load, Execute, Store, Memory };

/* Row indices, not encoded local addresses. Widen before adding the extent. */
struct MemoryOperands
{
    explicit MemoryOperands(const RawCommand &cmd)
        : src(uint32_t(cmd.rs1)), scale(cmd.rs1 >> 32), dst(uint32_t(cmd.rs2)),
          rows(uint16_t(cmd.rs2 >> 32)), relu((cmd.rs2 >> 48) & 1) {}

    uint64_t src, scale, dst, rows;
    bool relu;
};

struct Footprint
{
    Queue             queue;
    runtime::RowRange opa;
    runtime::RowRange opb;
    bool              opa_is_dst;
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

/* Queue selection does not depend on allocation-time operand ranges. */
Queue command_queue(const CommandSpec &spec, const RawCommand &cmd);
Footprint evaluate_footprint(const CommandSpec &spec, const RawCommand &cmd,
                             const AllocationState &state, const FootprintContext &ctx);

} /* namespace diollama::npu::gemmini */
