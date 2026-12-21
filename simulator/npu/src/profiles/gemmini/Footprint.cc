#include "npu/profiles/gemmini/Footprint.h"

#include <algorithm>

namespace diollama::npu::gemmini
{

using isa::ConfigKind;

/* Chisel log2Up: bits needed to index @n entries (at least 1). */
uint32_t log2_up(uint64_t n)
{
    uint32_t bits = 1;
    while ((uint64_t{1} << bits) < n)
        ++bits;
    return bits;
}

/* CONFIG_LD block stride and CONFIG_EX A/C strides share this width
 * (GemminiConfigs.scala:166-169). */
uint16_t FootprintContext::narrow_local_stride(uint16_t stride) const
{
    const uint32_t bits = std::min<uint32_t>(
        16, std::max(log2_up(mem.acc_rows()), log2_up(mem.spad_rows())));
    return uint16_t(stride & ((1u << bits) - 1));
}

bool FootprintContext::configured_ws(bool requested) const noexcept
{
    switch (config.dataflow) {
    case Dataflow::WeightStationary: return true;
    case Dataflow::OutputStationary: return false;
    case Dataflow::Both:             break;
    }
    return requested;
}

isa::MatrixOperand FootprintContext::mesh_operand(uint64_t reg) const
{
    auto m = isa::decode_matrix_operand(reg, layout);
    /* EX:154-168 slices log2Up(DIM+1) bits, not all 16 bits of each
     * software field. DIM is a power of two. */
    m.rows &= 2 * config.dim - 1;
    m.cols &= 2 * config.dim - 1;
    return m;
}

void AllocationState::apply_config(const RawCommand &cmd, const FootprintContext &ctx)
{
    /* Later operand ranges see this CONFIG's strides (RTL: config regs). */
    switch (isa::decode_config_kind(cmd.rs1)) {
    case ConfigKind::Execute: {
        const auto f = isa::decode_config_ex(cmd.rs1, cmd.rs2);
        alloc_a_stride_ = ctx.narrow_local_stride(f.a_stride);
        alloc_c_stride_ = ctx.narrow_local_stride(f.c_stride);
        if (!f.set_only_strides) {
            alloc_a_transpose_ = f.a_transpose;
            alloc_b_transpose_ = f.b_transpose;
            alloc_ws_ = ctx.configured_ws(f.weight_stationary);
        }
        break;
    }
    case ConfigKind::Load: {
        const auto f = isa::decode_config_ld(cmd.rs1, cmd.rs2);
        if (f.state_id <= 2) {
            alloc_block_stride_[f.state_id] = ctx.narrow_local_stride(f.block_stride);
            alloc_pixel_repeats_[f.state_id] = std::max<uint8_t>(1, f.pixel_repeats);
        }
        break;
    }
    case ConfigKind::Store: {
        const auto f = isa::decode_config_st(cmd.rs1, cmd.rs2);
        alloc_store_rows_ = f.pool_stride || f.pool_size ? f.orows * f.ocols : 0;
        break;
    }
    default:
        break;
    }
}

} /* namespace diollama::npu::gemmini */
