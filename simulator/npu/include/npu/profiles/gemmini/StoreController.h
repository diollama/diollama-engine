#pragma once

#include <deque>
#include <functional>
#include <optional>
#include <vector>

#include "npu/profiles/gemmini/GeneratedProfile.h"
#include "npu/profiles/gemmini/LocalPortRequests.h"

namespace diollama::npu::gemmini
{

class StoreController
{
public:
    struct StageSpan
    {
        const RowStage *stage;
        Tick     begin, end;
        uint64_t command_id, parent;
    };

    StoreController(Clock clock, uint32_t dim, uint32_t sp_read_delay, uint32_t acc_scale_latency,
                    uint32_t acc_scale_units, const RowStage *stage, const RowStage *out_stage)
        : clock_(clock), sp_read_delay_(sp_read_delay), acc_scale_latency_(acc_scale_latency),
          scaler_cycles_(row_cycles(dim, acc_scale_units)),
          stage_cycles_(stage ? row_cycles(dim, stage->rate) : 0),
          out_cycles_(out_stage ? row_cycles(dim, out_stage->rate) : 0), stage_(stage), out_stage_(out_stage) {}

    const isa::ConfigStFields &config() const { return store_.config; }
    void configure(const RawCommand &cmd);
    const char *start_mvout(Slot &unit, const FootprintContext &ctx) const;

    StoreOccupancy occupancy(const StoreRead &read) const;
    void enqueue(Slot &unit, Tick now, int acc_bank, int sp_bank, bool last_block);
    Tick next_edge() const { return store_edge_; }
    bool pending() const {
        return !store_norm_.empty() || !store_scale_.empty() ||
               !store_pipe_.empty() || writer_row_.has_value();
    }

    // DMA.scala:550-604: on the final A beat the request register
    // can accept its successor, including a non-writing pooling tap.
    template<class Send, class Trace>
    void store_edge(Tick now, Send send, Trace trace)
    {
        store_edge_ = clock_.edge_at_or_after(now) + clock_.period;
        if (writer_row_) {
            auto &row = *writer_row_;
            if (!row.packets.empty() && send(row.q, row.packets.front(), row.data))
                row.packets.pop_front();
            if (row.packets.empty())
                writer_row_.reset();
        }
        advance_pipeline(now, trace);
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
    void advance_pipeline(Tick now, const std::function<void(const StageSpan &)> &trace);

    Clock clock_;
    uint32_t sp_read_delay_, acc_scale_latency_;
    uint32_t scaler_cycles_, stage_cycles_, out_cycles_;   /* cycles one row occupies each */
    const RowStage *stage_, *out_stage_;                   /* before and behind pooling    */
    Tick scaler_free_ = 0, stage_free_ = 0, out_free_ = 0;
    struct StoreState
    {
        bool                    valid      = false;
        isa::ConfigStFields     config{};
        std::optional<uint32_t> acc_scale_bits;
        uint32_t                setting = 0, out_setting = 0;   /* the stages', 0 without one */
    } store_;

    // One metadata entry per local read, not per outgoing DRAM row.
    struct StoreRow {
        Queued q;
        Tick ready;
        int acc_bank; // -1 for SP or garbage (no normalizer data)
        int sp_bank;  // -1 for ACC or garbage
        std::deque<Chunk> packets;
        std::vector<uint8_t> data;
        bool staged, staged_out;
    };
    std::deque<StoreRow> store_norm_, store_scale_, store_pipe_;
    std::optional<StoreRow> writer_row_;
    Tick store_edge_ = 0;
};

} /* namespace diollama::npu::gemmini */
