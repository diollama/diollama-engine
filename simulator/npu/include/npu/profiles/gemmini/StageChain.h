#pragma once

#include <algorithm>
#include <vector>

#include "npu/profiles/gemmini/GeneratedProfile.h"

namespace diollama::npu::gemmini
{

/* The stages at one place, as a row meets them. A command decides once which
 * of them take its rows; `Taken` keeps that choice, bit i for stage i. */
class StageChain
{
public:
    using Taken = uint32_t;

    StageChain() = default;
    StageChain(const Stages &stages, uint32_t dim) : stages_(&stages), in_(stages.size()), free_(stages.size())
    {
        for (const auto &stage : stages) {
            cycles_.push_back(row_cycles(dim, stage.rate));
            state_.emplace_back(stage.state);
            by_value_ |= stage.busy != nullptr;
        }
    }

    bool empty() const { return cycles_.empty(); }
    /* Whether the time of a row is in its values. */
    bool by_value() const { return by_value_; }

    Taken taken(uint32_t setting, bool wide, bool weight_stationary = true) const
    {
        Taken taken = 0;
        for (unsigned i = 0; i < cycles_.size(); ++i)
            taken |= Taken((*stages_)[i].takes(setting, wide, weight_stationary)) << i;
        return taken;
    }

    /* Those of @taken that take the rows of this command. */
    Taken serving(Taken taken, isa::Funct funct, uint8_t copy) const
    {
        each(Taken(taken), [&](const RowStage &stage, unsigned i) {
            if (!stage.serves(funct, copy))
                taken &= ~(Taken{1} << i);
        });
        return taken;
    }

    template<class F>
    void each(Taken taken, F f) const
    {
        for (unsigned i = 0; i < cycles_.size(); ++i)
            if (taken >> i & 1)
                f((*stages_)[i], i);
    }

    uint32_t latency(Taken taken) const
    {
        uint32_t cycles = 0;
        each(taken, [&](const RowStage &stage, unsigned) { cycles += stage.latency; });
        return cycles;
    }

    /* nullptr, or why the first stage that refuses the row does. @busy: the cycles the row
     * occupies each stage. A command's rows come here one after the other. */
    const char *apply(Taken taken, StageRow row, std::vector<uint32_t> *busy = nullptr)
    {
        const char *reason = nullptr;
        if (busy)
            *busy = cycles_;
        each(taken, [&](const RowStage &stage, unsigned i) {
            row.state = state_[i].data();
            if (busy && stage.busy && !reason)
                (*busy)[i] = std::max(1u, stage.busy(row));
            if (!reason)
                reason = stage.apply(row);
        });
        return reason;
    }

    /* When the first of the taken stages can start on a row. */
    Tick free(Taken taken) const
    {
        for (unsigned i = 0; i < cycles_.size(); ++i)
            if (taken >> i & 1)
                return free_[i];
        return 0;
    }

    /* Take a row that arrives at @arrival through the taken stages. @leave gets
     * the edge its last element comes out and returns when what follows has it.
     * A row that cannot move on holds its stage, and so the rows behind it.
     * @trace gets each stage's edges in and out. @busy: as apply() found it, or empty.
     * Returns the edge it enters. */
    template<class Leave, class Trace>
    Tick pass(Taken taken, Tick arrival, Tick period, Leave leave, Trace trace, const std::vector<uint32_t> &busy = {})
    {
        const auto &cycles = busy.empty() ? cycles_ : busy;
        Tick at = arrival;
        each(taken, [&](const RowStage &stage, unsigned i) {
            in_[i] = std::max(at, free_[i]);
            at = in_[i] + (cycles[i] - 1 + stage.latency) * period;
            trace(stage, in_[i], at);
        });
        Tick gone = leave(at);
        for (unsigned i = cycles_.size(); i-- > 0;)
            if (taken >> i & 1) {
                free_[i] = std::max(in_[i] + cycles[i] * period, gone - (*stages_)[i].latency * period);
                gone = in_[i];
            }
        return gone;
    }

private:
    const Stages *stages_ = nullptr;
    std::vector<uint32_t> cycles_;      /* a row occupies each stage        */
    std::vector<Tick> in_, free_;       /* the row in passage; next accept  */
    std::vector<std::vector<int64_t>> state_;
    bool by_value_ = false;
};

} // namespace diollama::npu::gemmini
