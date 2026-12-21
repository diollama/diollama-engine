#include "npu/profiles/gemmini/LocalPorts.h"

#include <algorithm>

namespace diollama::npu::gemmini
{

std::array<bool, 3> LocalPorts::mesh_grants(Tick now, const MeshReadSet &reads)
{
    sp_writes_.expire(now);
    const auto &writes = sp_writes_.records();
    const auto &mesh = reads.inputs;
    // ExecuteController.scala:316-359,424-439: counters advance independently,
    // at most one ahead. Address arbitration includes padded rows, SRAM reads
    // do not. Configs.scala:44 and Scratchpad.scala:137-165 give writes priority.
    int bank[3];
    std::array<bool, 3> fire;
    for (unsigned i = 0; i < 3; ++i) {
        const auto &s = mesh[i];
        const auto row = i == 2 ? reads.dim - 1 - s.sent : s.sent;
        const auto &a = s.tile.address;
        // ExecuteController.same_bank serializes any two ACC operands.
        bank[i] = a.garbage ? -1 : a.is_acc ? int(reads.spad_banks) :
            int((a.row + uint64_t(row) * (i ? 1 : reads.a_stride)) /
                spad_bank_rows_ % reads.spad_banks);
        fire[i] = s.sent < reads.rows &&
            (row >= s.tile.rows || writes.empty() || writes.front().edge != now ||
             int(writes.front().bank) != bank[i]);
    }
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 3; ++j)
            if (mesh[i].sent > mesh[j].sent ||
                (j < i && bank[i] >= 0 && bank[i] == bank[j] && mesh[i].sent == mesh[j].sent))
                fire[i] = false;
    return fire;
}

bool LocalPorts::store_read_blocked(Tick now, const StoreRead &read, const StoreOccupancy &held) const
{
    // AccumulatorMem.scala:294-310,326-335: one unconsumed response per bank.
    // Scratchpad.scala:138-166,463-466,496: one SRAM response plus the
    // configured read pipeline per bank. Padding still needs a metadata slot.
    if (held.norm_entries >= held.sp_read_delay + 2 ||
        held.acc_held || held.sp_held >= held.sp_read_delay + 1)
        return true;
    if (read.acc_bank < 0)
        return false;
    // AccumulatorMem.scala:294-310,326-335: RMW owns the read port,
    // and neither pending write register forwards to the same row.
    const auto &writes = acc_writes_.records();
    return std::any_of(writes.begin(), writes.end(), [&](const AccWrite &w) {
        return (w.accumulate && w.edge == now && int(w.row / read.acc_bank_rows) == read.acc_bank) ||
               (w.row == read.row && w.edge < now && now <= w.edge + 2 * period_);
    });
}

Tick LocalPorts::reserve_dma_writes(Tick now, const Request &request)
{
    const auto &[x, first, blocks, row, first_block] = request;
    auto &free = local_free_[x.dst.address.is_acc];
    // VectorScalarMultiplier.scala:65-77,131-138,158-179 and
    // PixelRepeater.scala:44-54,74-85. Identity bypasses the four scale
    // units, but neither broadcast nor packed pixels bypasses SRAM writes.
    const uint32_t repeats = x.broadcast && !x.mvin_scale_bits ? x.dst.rows : 1;
    const uint64_t writes = uint64_t(blocks) * repeats;
    const Tick step = x.pixel_repeats * period_;
    Tick start = std::max(first, free);
    if (!x.dst.address.is_acc) {
        sp_writes_.expire(now);
        for (uint32_t b = 0; b < blocks; ++b)
            for (uint32_t i = 0; i < repeats; ++i) {
                const uint64_t addr = x.dst.address.row + uint64_t(first_block + b) *
                    x.block_stride + row + repeats - 1 - i;
                const uint64_t floor = addr < spad_rows_ / 2 ? 0 : spad_rows_ / 2;
                for (uint32_t j = 0; j < x.pixel_repeats; ++j) {
                    const uint32_t sub = x.pixel_repeats - 1 - j;
                    if (addr >= floor + sub)
                        sp_writes_.append({start + (b * repeats + i) * step +
                            j * period_, uint32_t((addr - sub) / spad_bank_rows_)});
                }
            }
    } else {
        const Tick latency = 2 * period_; // GemminiConfigs.scala:48
        acc_writes_.expire(now, latency);
        const auto &pending = acc_writes_.records();
        for (uint32_t b = 0; b < blocks; ++b)
            for (uint32_t i = 0; i < repeats; ++i) {
                const auto addr = x.dst.address.row + (first_block + b) * x.block_stride +
                                  row + repeats - 1 - i;
                const Tick offset = (b * repeats + i) * step;
                if (x.dst.address.accumulate)
                    for (auto it = pending.rbegin(); it != pending.rend(); ++it) {
                        if (it->edge + latency < start + offset)
                            break;
                        if (it->row == addr) {
                            start = it->edge + latency + period_ - offset;
                            break;
                        }
                    }
                acc_writes_.append({start + offset, uint32_t(addr), x.dst.address.accumulate});
            }
    }
    free = start + writes * step;
    return free;
}

} /* namespace diollama::npu::gemmini */
