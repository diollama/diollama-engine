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

/* ReservationStation.scala: op1 / op2 / dst, then opa / opb.
 * A garbage operand has no range and never conflicts. */
Footprint evaluate_footprint(const CommandSpec &spec, const RawCommand &cmd,
                             const AllocationState &state, const FootprintContext &ctx)
{
    const auto &fp = spec.footprint;
    Queue queue = Queue::Execute;          /* unlisted commands fault at start */
    switch (fp.queue) {
    case QueueRule::Execute: break;
    case QueueRule::Load:    queue = Queue::Load;  break;
    case QueueRule::Store:   queue = Queue::Store; break;
    case QueueRule::ConfigKind:
        switch (isa::decode_config_kind(cmd.rs1)) {
        case ConfigKind::Execute: break;
        case ConfigKind::Load:    queue = Queue::Load;  break;
        default:                  queue = Queue::Store; break;  /* ST/NORM */
        }
        break;
    }

    const auto dim = ctx.config.dim;
    auto range = [&](const OperandSpec &op) -> runtime::RowRange {
        if (op.extent == Extent::None)
            return {};
        const auto reg = op.reg == OperandReg::Rs1 ? cmd.rs1 : cmd.rs2;
        const auto m = queue == Queue::Execute ? ctx.mesh_operand(reg) :
                                                 isa::decode_matrix_operand(reg, ctx.layout);
        const auto &a = m.address;
        const auto id = spec.load_state;
        uint64_t rows = 0;
        switch (op.extent) {
        case Extent::None: return {};
        case Extent::LoadBlocks:
        case Extent::StoreBlocksOrSpatial: {
            const uint64_t blocks = blocks_for(m.cols, dim);
            const bool load = op.extent == Extent::LoadBlocks;
            const auto stride = load ? state.alloc_block_stride_[id] : dim;
            rows = !load && state.alloc_store_rows_ ? state.alloc_store_rows_ :
                   (blocks ? blocks - 1 : 0) * stride + m.rows;
            break;
        }
        case Extent::MeshOutputC:
            rows = uint64_t(m.rows) * std::max<uint16_t>(1, state.alloc_c_stride_);
            break;
        case Extent::MeshPreloadB:
            rows = state.alloc_ws_ && state.alloc_b_transpose_ ? m.cols : m.rows;
            break;
        case Extent::MeshInputA:
            rows = uint64_t(state.alloc_a_transpose_ ? m.cols : m.rows) *
                   std::max<uint16_t>(1, state.alloc_a_stride_);
            break;
        case Extent::MeshInputD:
            rows = !state.alloc_ws_ && state.alloc_b_transpose_ ? m.cols : m.rows;
            break;
        }

        runtime::RowRange r{!a.garbage && rows > 0, a.is_acc, a.row, a.row + rows};
        const uint64_t capacity = r.acc ? ctx.mem.acc_rows() : ctx.mem.spad_rows();
        if (op.extent == Extent::LoadBlocks && !r.acc) {
            const uint64_t floor = a.row < capacity / 2 ? 0 : capacity / 2;
            r.start -= std::min<uint64_t>(state.alloc_pixel_repeats_[id] - 1, r.start - floor);
        } else if (op.extent == Extent::MeshOutputC && !state.alloc_ws_ && r.valid) {
            /* OS counts backwards: base + DIM-1 - counter*c_stride. */
            const uint64_t end = uint64_t(a.row) + dim;
            const uint64_t offset = uint64_t(dim - 1) * state.alloc_c_stride_;
            const bool wraps = end <= offset || end > capacity;
            r.start = wraps ? 0 : end - 1 - offset;
            r.end = wraps ? capacity : end;
        } else if (queue == Queue::Execute && r.end > capacity) {
            r.start = 0;     /* one conservative interval for a wrapped tile */
            r.end = capacity;
        }
        return r;
    };
    return {queue, range(fp.opa), range(fp.opb), fp.opa.access == Access::Write};
}

} /* namespace diollama::npu::gemmini */
