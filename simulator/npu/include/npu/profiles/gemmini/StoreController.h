#pragma once

#include <deque>
#include <optional>
#include <vector>

#include "npu/profiles/gemmini/ControllerTypes.h"

namespace diollama::npu::gemmini
{

/* EX and ST have separate controls but share the small ACC read path. */
void narrow_fp_acc(std::vector<int64_t> &row, Precision precision, uint32_t activation,
                   uint32_t scale_bits);

class StoreController
{
public:
    StoreController(Clock clock, uint32_t sp_read_delay, uint32_t acc_scale_latency)
        : clock_(clock), sp_read_delay_(sp_read_delay), acc_scale_latency_(acc_scale_latency) {}

    const isa::ConfigStFields &config() const { return store_.config; }
    void configure(const RawCommand &cmd);
    const char *start_mvout(Slot &unit, const FootprintContext &ctx) const;

    bool can_accept(int acc_bank, int sp_bank) const;
    void enqueue(Slot &unit, Tick now, int acc_bank, int sp_bank, bool last_block);
    Tick next_edge() const { return store_edge_; }
    bool pending() const {
        return !store_norm_.empty() || !store_scale_.empty() ||
               !store_pipe_.empty() || writer_row_.has_value();
    }

    // DMA.scala:550-604: on the final A beat the request register
    // can accept its successor, including a non-writing pooling tap.
    template<class Send>
    void store_edge(Tick now, Send send)
    {
        store_edge_ = clock_.edge_at_or_after(now) + clock_.period;
        if (writer_row_) {
            auto &row = *writer_row_;
            if (!row.packets.empty() && send(row.q, row.packets.front(), row.data))
                row.packets.pop_front();
            if (row.packets.empty())
                writer_row_.reset();
        }
        advance_pipeline(now);
    }

    template<class Visit>
    void for_each_buffered(Visit visit) const
    {
        for (const auto *rows : {&store_norm_, &store_scale_, &store_pipe_})
            for (const StoreRow &row : *rows)
                if (!row.packets.empty())
                    visit(row.q);
        if (writer_row_ && !writer_row_->packets.empty())
            visit(writer_row_->q);
    }

private:
    void advance_pipeline(Tick now);

    Clock clock_;
    uint32_t sp_read_delay_, acc_scale_latency_;
    struct StoreState
    {
        bool                    valid      = false;
        isa::ConfigStFields     config{};
        std::optional<uint32_t> acc_scale_bits;
    } store_;

    // One metadata entry per local read, not per outgoing DRAM row.
    struct StoreRow {
        Queued q;
        Tick ready;
        int acc_bank; // -1 for SP or garbage (no normalizer data)
        int sp_bank;  // -1 for ACC or garbage
        std::deque<Chunk> packets;
        std::vector<uint8_t> data;
    };
    std::deque<StoreRow> store_norm_, store_scale_, store_pipe_;
    std::optional<StoreRow> writer_row_;
    Tick store_edge_ = 0;
};

} /* namespace diollama::npu::gemmini */
