#pragma once

#include <algorithm>
#include <deque>
#include <vector>

#include "npu/profiles/gemmini/DmaFabric.h"
#include "npu/profiles/gemmini/GeneratedProfile.h"

namespace diollama::npu::gemmini
{

class LoadController
{
public:
    struct LoadState                       /* one per MVIN, MVIN2, MVIN3   */
    {
        bool     valid        = false;
        bool     shrink       = false;
        uint16_t block_stride = 0;
        uint64_t stride       = 0;         /* DRAM bytes between rows      */
        uint8_t  pixel_repeats = 1;
        uint32_t scale_bits    = 0;
        uint32_t setting       = 0;        /* RowStage's, 0 without one    */
    };

    LoadController(uint32_t dim, const RowStage *stage)
        : stage_(stage), stage_cycles_(stage ? row_cycles(dim, stage->rate) : 0) {}

    const LoadState &state(unsigned id) const { return load_[id]; }
    /* Return a fault reason or nullptr; only the device reports faults. */
    const char *configure(const RawCommand &cmd, const FootprintContext &ctx);
    const char *start_mvin(Slot &unit, const LoadState &ld, const FootprintContext &ctx) const;
    const char *apply_mvin(const Slot &unit, const NpuConfig &config, LocalMemory &mem) const;

    /* Take a row that reaches the stage at @arrival through it. @reserve books
     * the local write and returns when it is done; a late write holds the stage.
     * Returns the edges at which the row enters and leaves. */
    template<class Reserve>
    std::pair<Tick, Tick> pass_stage(Tick arrival, Tick period, Reserve reserve)
    {
        const Tick in = std::max(arrival, stage_free_);
        const Tick out = in + (stage_cycles_ - 1 + stage_->latency) * period;
        const Tick done = reserve(out);
        stage_free_ = std::max(in + stage_cycles_ * period, done - stage_->latency * period);
        return {in, out};
    }

    /* Each reservation updates local_done before the next scaler tag is issued. */
    template<class Reserve>
    void scale_return(Slot &unit, const Chunk &chunk, Tick last, Clock clock,
                      const NpuConfig &config, DmaFabric &dma, Reserve reserve)
    {
        const auto &x = unit.cur;
        const auto row_bytes = packed_bytes(config.dim, x.elem_bits);
        const auto blocks = (chunk.offset + chunk.size - 1) / row_bytes - chunk.offset / row_bytes + 1;
        // BeatMerger output register, scaler input register; narrow identity
        // goes through the scale reorder entry and PixelRepeater as well.
        const bool wide = x.wide_mvin;
        if (x.mvin_scale_bits) {
            const Tick period = clock.period;
            const uint32_t repeats = x.broadcast ? x.dst.rows : 1;
            Tick input = clock.edge_at_or_after(last) + period;
            auto &fp = fp_scalers_[wide];
            Tick &input_free = config.is_float() ? fp.input_free : scale_input_free_;
            for (uint32_t b = 0; b < blocks; ++b) {
                input = std::max(input, input_free);
                // BeatMerger can accept the first beat of the next packet
                // on the edge its last local block enters the scaler.
                dma.hold_d_until(input);
                for (uint32_t i = 0; i < repeats; ++i) {
                    if (config.is_float()) {
                        // ConfigsFP: num_scale_units = -1. Each input register
                        // feeds a full vector per edge, even for scale 1.
                        // Only the narrow path passes through PixelRepeater.
                        const unsigned stages = wide ? 4 : 5;
                        input += period;
                        if (fp.writes.size() == stages) {
                            input = std::max(input, fp.writes.front());
                            fp.writes.pop_front();
                        }
                        reserve(input + stages * period, 1, chunk.row + repeats - 1 - i,
                                chunk.offset / row_bytes + b);
                        fp.writes.push_back(x.local_done - period);
                        input_free = input;
                        continue;
                    }
                    Tick tag = std::max(input + period, scale_tags_free_[scale_tail_]);
                    const Tick lanes = std::max(tag + period, scale_lanes_free_);
                    scale_lanes_free_ = lanes + ((config.dim + 3) / 4) * period;
                    // Registered arbitration, four multiply stages, registered
                    // completion mask; one more edge through PixelRepeater.
                    const Tick out = scale_lanes_free_ + 5 * period;
                    reserve(out + period, 1, chunk.row + repeats - 1 - i,
                            chunk.offset / row_bytes + b);
                    scale_tags_free_[scale_tail_] = std::max(out + period, x.local_done - period);
                    scale_tail_ = (scale_tail_ + 1) % 3;
                    input_free = tag;
                    input = tag;
                }
            }
        } else {
            reserve(clock.edge_at_or_after(last) +
                    (wide ? 2 : 4) * clock.period, blocks,
                    chunk.row, chunk.offset / row_bytes);
        }
    }

private:
    LoadState load_[3];
    const RowStage *stage_;
    uint32_t stage_cycles_;
    Tick stage_free_ = 0;
    // Independent input-width and full ACC pipelines, including write backpressure.
    struct FpScaler {
        Tick input_free = 0;
        std::deque<Tick> writes;
    } fp_scalers_[2];
    // INT8 mvin scaler: input register, three in-order vector tags and
    // four pipelined lanes (VectorScalarMultiplier.scala:65-67,100-121,
    // 158-179; Configs.scala:106). Edges at which each can be reused.
    Tick scale_input_free_ = 0, scale_lanes_free_ = 0, scale_tags_free_[3] = {};
    unsigned scale_tail_ = 0;
};

} /* namespace diollama::npu::gemmini */
