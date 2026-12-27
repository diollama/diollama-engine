#pragma once

#include <deque>
#include <functional>

#include "npu/profiles/gemmini/IssuePolicy.h"
#include "npu/profiles/gemmini/LocalPorts.h"
#include "npu/profiles/gemmini/StageChain.h"

namespace diollama::npu::gemmini
{

class ExecuteController
{
    using Tile = std::vector<int64_t>;     /* row-major, zero-padded to DIM */

public:
    /* A single OS pass can drain both the delayed and the current tag. */
    struct Writeback
    {
        struct Result {
            isa::MatrixOperand destination;
            Tile tile;
            uint32_t rows, shift;
        };
        std::vector<Result> results;
        StageChain::Taken stages = 0;      /* that the results pass        */
        bool os_delayed = false;
        bool pending = false;
    };

    ExecuteController(const NpuConfig &config, LocalMemory &mem, const isa::LocalAddressLayout &layout,
                      const Station &rs, uint32_t min_rows, bool serial, const GeneratedProfile *profile)
        : config_(config), mem_(mem), layout_(layout), rs_(rs), min_rows_(min_rows), serial_(serial),
          pe_(profile && profile->pe ? &*profile->pe : nullptr),
          scale_(profile && profile->output_scale ? &*profile->output_scale : nullptr),
          transposer_(profile && profile->transposer ? &*profile->transposer : nullptr)
    {
        if (!profile)
            return;
        outputs_ = {profile->mesh_to_acc, config.dim};
        for (unsigned port = 0; port < 3; ++port)
            inputs_[port] = timed_[port] = {profile->spad_to_mesh[port], config.dim};
    }

    bool weight_stationary() const noexcept { return exec_.weight_stationary; }
    /* Whether passes run the user's PE operation instead of the base one. */
    bool pe_active() const noexcept { return pe_ && (pe_->always || exec_.pe_setting); }
    uint64_t macs_total() const noexcept { return macs_; }
    uint64_t ignored_dataflow_requests() const noexcept { return ignored_dataflow_requests_; }
    bool awaiting_compute(uint64_t seq) const
    {
        return seq == pending_preload_ || seq == delayed_preload_;
    }

    void start_preload(Slot &unit) const;
    void start_compute(Slot &unit);
    /* Advance one nonempty mesh pass by one edge; true on the last input. */
    bool mesh_edge(Current &x, Tick now, LocalPorts &ports);
    /* A row sent to @port enters the stage with a FIFO at @at; until then it is in the FIFO. */
    void queued(unsigned port, Tick at) { waiting_[port].push_back(at); }
    /* The stages on the way to A, B, D and from the array to the accumulator. */
    StageChain &inputs(unsigned port) { return inputs_[port]; }
    /* The cycles row @index of a tile, in the order they enter, occupies the stages at @port. */
    std::vector<uint32_t> input_busy(unsigned port, const isa::MatrixOperand &tile, uint32_t index);
    const StageChain &outputs() const { return outputs_; }
    StageChain::Taken input_stages(unsigned port, const isa::MatrixOperand &tile) const;

    /* Report each fault synchronously, including a drain that continues to update state. */
    using Fault = std::function<void(const char *)>;
    void configure(const RawCommand &cmd, const Fault &fault);
    void do_preload(const Slot &unit, const Fault &fault, Writeback *out);
    void do_compute(const Slot &unit, bool flip, const Fault &fault, Writeback *out);
    void commit(Writeback &out, const Fault &fault);
    bool os_delayed() const { return os_delayed_.has_value(); }

    /* A PRELOAD can outlive its slot. Retire each tag through the device
     * at the point its dependency clears, before processing the next tag. */
    template<class Complete>
    void finish(CommandKind kind, uint64_t seq, bool faulted, bool os_delayed, Complete complete)
    {
        const bool compute = kind == CommandKind::Compute;
        if (kind == CommandKind::Config) {
            for (auto *id : {&pending_preload_, &delayed_preload_}) {
                if (*id)
                    complete(**id);
                id->reset();
            }
        }
        if (delayed_preload_ && (compute || (kind == CommandKind::Preload && !os_delayed))) {
            complete(*delayed_preload_);
            delayed_preload_.reset();
        }
        if (kind == CommandKind::Preload && !serial_) {
            if (pending_preload_) {
                if (os_delayed) {
                    if (delayed_preload_)
                        complete(*delayed_preload_);
                    delayed_preload_ = pending_preload_;
                } else
                    complete(*pending_preload_);
            }
            pending_preload_.reset();
            if (!faulted)
                pending_preload_ = seq;
            else
                complete(seq);
        } else {
            if (compute && pending_preload_) {
                if (os_delayed)
                    delayed_preload_ = pending_preload_;
                else
                    complete(*pending_preload_);
                pending_preload_.reset();
            }
            complete(seq);
        }
    }

private:
    struct ExecState
    {
        bool     valid             = false;
        bool     weight_stationary = false;
        bool     a_transpose       = false;
        bool     b_transpose       = false;
        uint8_t  activation        = 0;
        uint32_t shift             = 0;
        uint32_t scale_bits        = 0;
        uint32_t pe_setting = 0;           /* PeStage's, 0 without one */
        uint16_t a_stride          = 0;
        uint16_t c_stride          = 0;
    };

    bool read_tile(const Fault &fault, isa::MatrixOperand m, bool transpose, uint16_t stride, Tile &tile,
                   unsigned port, bool inserted = false);
    Tile mesh_product(const Tile &a, const Tile &b, const Tile &d, uint32_t output_rows) const;
    const Entry *overlapping_preload(const Slot &unit, const isa::MatrixOperand &tag) const;
    void produce(const Fault &fault, Writeback *out, const isa::MatrixOperand &c,
                 Tile &&tile, uint32_t rows, uint32_t shift);
    void write_tile(const Fault &fault, const isa::MatrixOperand &c, const Tile &tile,
                    uint32_t rows, uint32_t shift);

    const NpuConfig               &config_;
    LocalMemory                   &mem_;
    const isa::LocalAddressLayout &layout_;
    const Station                 &rs_;
    uint32_t min_rows_;
    bool serial_;
    const PeStage *pe_;
    const Block *scale_;    /* the design's own output scaler, or null */
    const Block *transposer_;
    StageChain outputs_, inputs_[3];
    std::deque<Tick> waiting_[3];
    StageChain timed_[3];   /* the inputs' again, with state of their own: a pass is timed before it is done */

    ExecState                exec_;
    std::optional<isa::MatrixOperand> preload_;   /* PRELOAD output tag */
    std::optional<isa::MatrixOperand> os_delayed_; /* OS tag lags WS by one pass */
    bool                     fused_preload_ = false;
    Tile                     held_, incoming_;    /* active / propagating PE banks;
                                                     empty = no defined contents */
    uint32_t                 held_cols_ = 0, incoming_cols_ = 0; /* WS weight tile
                                                     columns (0: none), MAC count only */
    uint64_t                 macs_ = 0;
    bool                     flush_flip_ = false;
    uint64_t covered_preload_ = 0; /* seq of PRELOAD fed by a mul_pre pass */
    std::optional<uint64_t> pending_preload_;  /* completes with COMPUTE */
    std::optional<uint64_t> delayed_preload_;  /* OS tag still in flight */
    uint64_t ignored_dataflow_requests_ = 0;
};

} /* namespace diollama::npu::gemmini */
