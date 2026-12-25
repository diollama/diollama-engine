#include "npu/profiles/gemmini/StoreController.h"
#include "npu/profiles/gemmini/DatapathHelpers.h"
#include "npu/FloatFormat.h"

#include <algorithm>
#include <utility>

namespace diollama::npu::gemmini
{

void StoreController::configure(const RawCommand &cmd)
{
    constexpr uint32_t SCALE_KEEP = 0xffffffffu;   /* CONFIG_ST: keep previous scale */
    const auto f = isa::decode_config_st(cmd.rs1, cmd.rs2);
    store_.valid      = true;
    store_.config     = f;
    if (f.acc_scale_bits != SCALE_KEEP)
        store_.acc_scale_bits = f.acc_scale_bits;
    /* rs1[23:12] means nothing to the base command. */
    if (stage_)
        store_.setting = uint32_t(cmd.rs1 >> 12) & 0x3f;
    if (out_stage_)
        store_.out_setting = uint32_t(cmd.rs1 >> 18) & 0x3f;
}

/*
 * MVOUT rs1 = DRAM address, rs2 = T(local, cols, rows). cols may span
 * several DIM-wide blocks; block b of row r is local row
 * local + b * DIM + r (the RTL default store block stride).
 * From ACC: read_full writes accumulator-width values; otherwise each value
 * goes through the store activation/scale path and is clipped to the
 * input width. The writer can outlive the issuing RS entry.
 */
const char *StoreController::start_mvout(Slot &unit, const FootprintContext &ctx) const
{
    constexpr uint32_t FP32_ONE = 0x3f800000u;
    const auto &cmd = unit.q.command;
    const auto src = isa::decode_matrix_operand(cmd.rs2, ctx.layout);

    if (!store_.valid)
        return "MVOUT before CONFIG_ST";
    if (src.address.garbage)
        return "MVOUT from a garbage address";

    const bool     from_acc  = src.address.is_acc;
    const bool     full      = from_acc && src.address.read_full;
    const uint64_t available = from_acc ? ctx.mem.acc_rows() : ctx.mem.spad_rows();

    const uint32_t dim       = ctx.config.dim;
    const uint32_t blocks    = blocks_for(src.cols, dim);
    const uint32_t elem_bits = full ? ctx.config.accumulator_bits : ctx.config.input_bits;
    const auto &st = store_.config;
    const bool pool = st.pool_stride != 0;
    const bool spatial = pool || st.pool_size != 0;  /* stride zero: RTL 1-D MVOUT */
    const uint32_t local_rows = spatial ? st.orows * st.ocols : src.rows;
    if (!local_rows || (!spatial && src.rows > dim) || !src.cols ||
        src.address.row + uint64_t(blocks - 1) * dim + local_rows > available)
        return "MVOUT shape or range outside local memory";
    if ((spatial || full) && blocks > 1)
        return "spatial/full-width MVOUT requires a single channel block";
    if (spatial && (ctx.config.input_bits % 8 || (full && elem_bits < ctx.config.input_bits)))
        return "spatial MVOUT requires byte lanes that fit the read port";
    if (spatial && !pool && local_rows > (1u << 12))
        return "1-D MVOUT exceeds the StoreController row counter";
    if (pool && (!st.pool_size || !st.porows || !st.pocols))
        return "empty MVOUT pool window or output tile";
    if (blocks > dma_max_blocks(ctx.config, elem_bits))
        return "MVOUT wider than the DMA block limit";

    /* Float acc_scale_t (gemmini_params.h ACC_SCALE): round half to even of
     * float(acc) * scale. A CONFIG_ST that never set a scale means 1.0. */
    const uint32_t scale_bits = store_.acc_scale_bits.value_or(FP32_ONE);
    const bool staged = from_acc && stage_ && stage_->takes(store_.setting, full);
    const bool staged_out = out_stage_ && out_stage_->takes(store_.out_setting, full);
    if (staged_out && pool && full)
        return "full-width pooling with a stage before the DMA";
    const char *reason = nullptr;
    std::vector<int64_t> block(dim), values(std::size_t(blocks) * dim);
    auto read_block = [&](uint64_t offset, uint32_t lanes) {
        const uint64_t row = src.address.row + offset;
        if (!from_acc)
            ctx.mem.read_spad(row, block.data());
        else {
            ctx.mem.read_acc(row, block.data());
            if (!full && ctx.config.is_float())
                narrow_fp_acc(block, ctx.config.precision, st.activation, scale_bits);
            else if (!full) {
                for (auto &v : block)
                    if (st.activation == 1)
                        v = std::max<int64_t>(v, 0);
                if (scale_bits != FP32_ONE)
                    scale_row(block, scale_bits, ctx.config.input_bits);
                else
                    for (auto &v : block)
                        v = saturate_signed(v, ctx.config.input_bits);
            }
            if (staged && !reason)
                reason = stage_->apply({block.data(), lanes, full, scale_bits, store_.setting});
        }
    };
    const uint32_t rows = pool ? st.porows * st.pocols : local_rows;
    unit.cur.rows.assign(rows, std::vector<uint8_t>(packed_bytes(src.cols, elem_bits)));
    const auto pass_out = [&](uint32_t cols) {
        for (uint32_t at = 0; staged_out && !reason && at < cols; at += dim)
            reason = out_stage_->apply({values.data() + at, std::min(dim, cols - at), full, scale_bits,
                                        store_.out_setting});
    };
    std::vector<uint8_t> sample(pool && full ? packed_bytes(dim, elem_bits) : 0);
    for (uint32_t r = 0; r < rows; ++r) {
        auto &out = unit.cur.rows[r];
        if (!pool) {
            for (uint32_t b = 0; b < blocks; ++b) {
                read_block(uint64_t(b) * dim + r, std::min(dim, src.cols - b * dim));
                std::copy(block.begin(), block.end(), values.begin() + std::size_t(b) * dim);
            }
            pass_out(src.cols);
            pack_elements(out.data(), values.data(), src.cols, elem_bits);
            continue;
        }
        /* StreamWriter compares DIM input-width lanes, even on a
         * full ACC read. Higher bits retain the FIRST sample in the window;
         * the LAST request (possibly garbage) determines the write length. */
        for (int wy = 0; wy < st.pool_size; ++wy)
            for (int wx = 0; wx < st.pool_size; ++wx) {
                const int y = int(r / st.pocols) * st.pool_stride + wy - st.upad;
                const int x = int(r % st.pocols) * st.pool_stride + wx - st.lpad;
                const bool pad = y < 0 || y >= st.orows || x < 0 || x >= st.ocols;
                if (pad)
                    std::fill(block.begin(), block.end(), 0);
                else
                    read_block(y * st.ocols + x, dim);
                if (full) {
                    pack_elements(sample.data(), block.data(), dim, elem_bits);
                    if (!wy && !wx)
                        std::copy_n(sample.begin(), out.size(), out.begin());
                    unpack_elements(sample.data(), block.data(), dim, ctx.config.input_bits,
                                    !ctx.config.is_float());
                    if (pad && wy + 1 == st.pool_size && wx + 1 == st.pool_size)
                        out.resize(packed_bytes(src.cols, ctx.config.input_bits));
                }
                for (uint32_t i = 0; i < dim; ++i) {
                    if (ctx.config.is_float()) {
                        if ((!wy && !wx) || greater(ctx.config.precision, block[i], values[i]))
                            values[i] = block[i];
                    } else
                        values[i] = !wy && !wx ? block[i] : std::max(values[i], block[i]);
                }
            }
        pass_out(src.cols);
        const auto lanes = std::min<std::size_t>(dim, out.size() * 8 / ctx.config.input_bits);
        pack_elements(out.data(), values.data(), lanes, ctx.config.input_bits);
    }

    if (reason)
        return reason;

    unit.phase = Phase::Memory;
    unit.cur.staged = staged;
    unit.cur.staged_out = staged_out;
    unit.cur.pooled = pool;
    unit.cur.requests_per_row = pool ? st.pool_size * st.pool_size : blocks;
    unit.cur.from_acc = from_acc;
    unit.cur.dst = src; // local address used by the store-side read arbiter
    return nullptr;
}

StoreOccupancy StoreController::occupancy(const StoreRead &read) const
{
    const bool acc_held = read.acc_bank >= 0 && std::any_of(store_norm_.begin(), store_norm_.end(),
        [&](const StoreRow &row) { return row.acc_bank == read.acc_bank; });
    uint64_t sp_held = 0;
    if (read.sp_bank >= 0) {
        for (const auto *q : {&store_norm_, &store_scale_, &store_pipe_})
            sp_held += std::count_if(q->begin(), q->end(),
                [&](const StoreRow &row) { return row.sp_bank == read.sp_bank; });
    }
    return {acc_held, sp_held, store_norm_.size(), sp_read_delay_};
}

void StoreController::enqueue(Slot &unit, Tick now, int acc_bank, int sp_bank, bool last_block)
{
    auto &x = unit.cur;
    const Tick edge = clock_.edge_at_or_after(now);
    // SP data takes the parallel SRAM + Pipeline path
    // (Scratchpad.scala:159-166,496); padding has no data.
    const Tick ready = edge + (x.from_acc ? 1 : uint64_t(sp_read_delay_) + 1) * clock_.period;
    if (!pending())
        store_edge_ = edge + clock_.period;
    store_norm_.push_back({unit.q, ready, acc_bank, sp_bank, {}, {}, x.staged && acc_bank >= 0,
                           x.staged_out && (!x.pooled || last_block)});
    if (last_block) {
        const auto row = x.requests_sent / x.requests_per_row - 1;
        auto &out = store_norm_.back();
        out.data = std::move(x.rows[row]);
        while (!x.to_submit.empty() && x.to_submit.front().row == row) {
            out.packets.push_back(x.to_submit.front());
            x.to_submit.pop_front();
        }
    }
}

// Local read responses and metadata are ordered. A TL Put occupies the A
// channel for one edge per beat (DMA.scala:550-584), then lives on in the
// independent source-ID scoreboard until D ack. Neither holds an RS slot.
void StoreController::advance_pipeline(Tick now, const std::function<void(const StageSpan &)> &trace)
{
    if (!writer_row_ && !store_pipe_.empty() && store_pipe_.front().ready <= now) {
        if (!store_pipe_.front().packets.empty())
            writer_row_ = std::move(store_pipe_.front());
        store_pipe_.pop_front();
    }
    // Scratchpad.scala:248-282,600-610,704-723. Only issue_q is
    // pipe=true. The two normalizer data entries travel with ACC tags.
    const bool scale_space = store_scale_.size() < uint64_t(sp_read_delay_) + 2;
    const bool norm_space = std::count_if(store_scale_.begin(), store_scale_.end(),
        [](const StoreRow &row) { return row.acc_bank >= 0; }) < 2; // Normalizer.scala:621
    /* A row leaves the scaler with its last element and enters the stage if
     * that is free by then. The stage's own registers hold `latency` rows. */
    const Tick edge = clock_.edge_at_or_after(now);
    const Tick scaled = edge + (acc_scale_latency_ + scaler_cycles_ - 1) * clock_.period;
    const auto fits = [&](const StoreRow &row) {
        return store_pipe_.size() < uint64_t(sp_read_delay_) + 1 + (row.staged ? stage_->latency : 0) +
                                       (row.staged_out ? out_stage_->latency : 0) &&
               (row.acc_bank < 0 || scaler_free_ <= edge) && (!row.staged || stage_free_ <= scaled);
    };
    if (!store_scale_.empty() && fits(store_scale_.front())) {
        auto &row = store_scale_.front();
        if (row.acc_bank >= 0) {
            row.ready = scaled;
            scaler_free_ = edge + scaler_cycles_ * clock_.period;
        } else
            row.ready = std::max(row.ready, store_edge_);
        if (row.staged) {
            stage_free_ = scaled + stage_cycles_ * clock_.period;
            row.ready += (stage_cycles_ - 1 + stage_->latency) * clock_.period;
            trace({stage_, scaled, row.ready, row.q.command.command_id, row.q.parent});
        }
        if (row.staged_out) {
            /* Rows queue in front of this one in store_pipe_, in order. */
            const Tick in = std::max(row.ready, out_free_);
            out_free_ = in + out_cycles_ * clock_.period;
            row.ready = in + (out_cycles_ - 1 + out_stage_->latency) * clock_.period;
            trace({out_stage_, in, row.ready, row.q.command.command_id, row.q.parent});
        }
        store_pipe_.push_back(std::move(row));
        store_scale_.pop_front();
    }
    if (!store_norm_.empty() && scale_space && (store_norm_.front().acc_bank < 0 || norm_space)) {
        store_scale_.push_back(std::move(store_norm_.front()));
        store_norm_.pop_front();
    }
}

} /* namespace diollama::npu::gemmini */
