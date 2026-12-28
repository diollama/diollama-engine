#include "npu/profiles/gemmini/LoadController.h"
#include "npu/FloatFormat.h"
#include "npu/profiles/gemmini/BitFields.h"
#include "npu/profiles/gemmini/DatapathHelpers.h"

namespace diollama::npu::gemmini
{

const char *LoadController::configure(const RawCommand &cmd, const FootprintContext &ctx)
{
    const auto f = isa::decode_config_ld(cmd.rs1, cmd.rs2);
    if (f.state_id > 2)
        return "CONFIG_LD state id 3 does not exist";
    load_[f.state_id] = {true, f.shrink, ctx.narrow_local_stride(f.block_stride),
                         f.dram_stride_bytes, std::max<uint8_t>(1, f.pixel_repeats),
                         f.scale_bits, stages_.empty() ? 0 : isa::get<uint32_t>(cmd.rs1, isa::LD_SETTING)};
    return nullptr;
}

/*
 * MVIN rs1 = DRAM address, rs2 = T(local, cols, rows).
 * DRAM row r (cols elements) is split into DIM-wide blocks; block b goes to
 * local row  base + b * block_stride + r.  DRAM address 0 means zero-fill.
 */
const char *LoadController::start_mvin(Slot &unit, const LoadState &ld,
                                       const FootprintContext &ctx) const
{
    constexpr uint32_t FP32_ONE = 0x3f800000u;
    const auto &cmd = unit.q.command;
    const auto dst = isa::decode_matrix_operand(cmd.rs2, ctx.layout);

    if (!ld.valid)
        return "MVIN before its CONFIG_LD";
    if (dst.address.garbage)
        return "MVIN to a garbage address";

    const bool     to_acc    = dst.address.is_acc;
    const uint32_t elem_bits = to_acc && !ld.shrink ? ctx.config.accumulator_bits
                                                    : ctx.config.input_bits;
    /* FP has no identity bypass, even for full ACC loads. Only the
     * zero writer skips the multiplier (including its +0 addend). */
    const bool scaled = cmd.rs1 != 0 && (ctx.config.is_float() ||
        ((!to_acc || ld.shrink) && ld.scale_bits != FP32_ONE));
    if (!ctx.config.is_float() && scaled && elem_bits != 8)
        return "MVIN scaling only modeled for INT8 inputs";
    const uint32_t blocks    = blocks_for(dst.cols, ctx.config.dim);
    const uint64_t available = to_acc ? ctx.mem.acc_rows() : ctx.mem.spad_rows();

    if (dst.rows == 0 || dst.rows > ctx.config.dim || dst.cols == 0)
        return "MVIN shape outside 1..DIM rows";
    if (blocks > dma_max_blocks(ctx.config, elem_bits))
        return "MVIN wider than the DMA block limit";
    if (blocks > 1 && ld.block_stride < dst.rows)
        return "MVIN block stride smaller than rows";
    if (dst.address.row + uint64_t(blocks - 1) * ld.block_stride + dst.rows > available)
        return "MVIN past the end of local memory";
    const uint8_t pixel_repeats = cmd.rs1 != 0 && to_acc && !ld.shrink ? 1 : ld.pixel_repeats;
    if (pixel_repeats > 1 && (to_acc || uint64_t(dst.cols) * pixel_repeats > ctx.config.dim))
        return "MVIN pixel packing outside SPAD row";

    /* The zero writer passes the stages by. */
    const auto stages = cmd.rs1 == 0 ? 0 : stages_.serving(
        stages_.taken(ld.setting, to_acc && !ld.shrink), unit.q.funct, unit.q.copy);
    if (stages && pixel_repeats > 1)
        return "MVIN pixel packing with a stage on the load path";

    unit.cur.stages           = stages;
    unit.cur.stage_setting    = ld.setting;
    unit.cur.stage_scale_bits = ld.scale_bits;
    unit.cur.dst           = dst;
    unit.cur.elem_bits     = elem_bits;
    unit.cur.wide_mvin     = to_acc && (ctx.config.is_float() ? !ld.shrink : elem_bits == ctx.config.accumulator_bits);
    unit.cur.block_stride  = ld.block_stride;
    unit.cur.pixel_repeats = pixel_repeats;
    if (scaled)
        unit.cur.mvin_scale_bits = ld.scale_bits;
    if (scale_ && cmd.rs1 != 0 && (!to_acc || ld.shrink))
        unit.cur.block_scale_bits = ld.scale_bits;
    unit.cur.rows.assign(dst.rows, std::vector<uint8_t>(packed_bytes(dst.cols, elem_bits), 0));

    unit.cur.zero_fill = cmd.rs1 == 0;
    unit.cur.broadcast = !unit.cur.zero_fill && ld.stride == 0;
    unit.phase = Phase::Memory;
    return nullptr;
}

/* Write the staged MVIN rows into SPAD/ACC, block by block. A row the user's
 * stage refuses faults the command before anything is written. */
const char *LoadController::apply_mvin(const Slot &unit, const NpuConfig &config, LocalMemory &mem)
{
    const auto &dst = unit.cur.dst;
    const uint32_t dim = config.dim;
    std::vector<int64_t> elems(dst.cols);

    const auto load_row = [&](uint32_t r) -> const char * {
        unpack_elements(unit.cur.rows[unit.cur.broadcast ? 0 : r].data(), elems.data(), dst.cols,
                        unit.cur.elem_bits, !config.is_float());
        if (unit.cur.block_scale_bits) {
            for (uint32_t at = 0; at < dst.cols; at += dim)
                if (const char *reason = scale_->apply({elems.data() + at, nullptr, std::min(dim, dst.cols - at),
                                                        *unit.cur.block_scale_bits, false}))
                    return reason;
        } else if (unit.cur.mvin_scale_bits && config.is_float()) {
            const auto fmt = config.precision;
            const auto scale_fmt = fmt == Precision::Fp16 ? fmt : Precision::Fp32;
            const auto bits = *unit.cur.mvin_scale_bits;
            const auto src = unit.cur.elem_bits == 32 ? Precision::Fp32 : fmt;
            for (auto &v : elems)
                v = scale(src, v, scale_fmt, bits);
        } else if (unit.cur.mvin_scale_bits)
            scale_row(elems, *unit.cur.mvin_scale_bits, 8);
        for (uint32_t at = 0; at < dst.cols; at += dim)
            if (const char *reason = stages_.apply(unit.cur.stages, {elems.data() + at, std::min(dim, dst.cols - at),
                    unit.cur.wide_mvin, unit.cur.stage_scale_bits,
                    unit.cur.stage_setting, r * ((dst.cols + dim - 1) / dim) + at / dim}))
                return reason;
        /* A row of the input type widens where the accumulator takes it. The zero writer's is zeros. */
        if (config.is_float() && dst.address.is_acc && !unit.cur.wide_mvin && !unit.cur.zero_fill)
            for (auto &v : elems)
                v = to_format(Precision::Fp32, config.precision, v);
        return nullptr;
    };
    if (unit.cur.stages || unit.cur.block_scale_bits)
        for (uint32_t r = 0; r < dst.rows; ++r)
            if (const char *reason = load_row(r))
                return reason;

    for (uint32_t r = 0; r < dst.rows; ++r) {
        load_row(r);
        for (uint32_t b = 0; b * dim < dst.cols; ++b) {
            const uint32_t count = std::min(dim, uint32_t(dst.cols) - b * dim);
            const uint64_t row   = dst.address.row + uint64_t(b) * unit.cur.block_stride + r;
            const int64_t *src   = elems.data() + b * dim;

            if (dst.address.is_acc)
                mem.write_acc(row, src, count, dst.address.accumulate);
            else {
                /* PixelRepeater.scala: shift each pixel into earlier rows,
                 * preserving unmasked columns; never cross a SPAD half. */
                const uint64_t floor = row < mem.spad_rows() / 2 ? 0 : mem.spad_rows() / 2;
                std::vector<int64_t> packed(dim);
                for (uint32_t p = unit.cur.pixel_repeats; p-- > 0;) {
                    if (p > row - floor)
                        continue;
                    mem.read_spad(row - p, packed.data(), false);   /* staging, not a port read */
                    std::copy_n(src, count, packed.data() + p * count);
                    mem.enter_spad(row - p, packed.data() + p * count, count);
                    mem.write_spad(row - p, packed.data(), dim, false);
                }
            }
        }
    }
    return nullptr;
}

} /* namespace diollama::npu::gemmini */
