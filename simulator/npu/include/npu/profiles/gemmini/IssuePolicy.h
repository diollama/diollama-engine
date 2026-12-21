#pragma once

#include "npu/profiles/gemmini/ControllerTypes.h"
#include "npu/runtime/ReservationStation.h"

namespace diollama::npu::gemmini
{

using Station = runtime::ReservationStation<Entry, 3>;

class IssuePolicy
{
public:
    IssuePolicy(bool serial, uint32_t ex_in_flight)
        : serial_(serial), ex_in_flight_(ex_in_flight) {}

    bool conflicts(const Entry &newer, const Entry &older) const;
    void try_issue(Station &rs, std::vector<Slot> &units, Tick edge,
                   const Tick (&port_free)[3], bool draining_store) const;

    /* A PRELOAD can outlive its slot. Retire each tag through the device
     * at the point its dependency clears, before processing the next tag. */
    template<class Complete>
    void finish(Queue queue, isa::Funct funct, uint64_t seq, bool faulted,
                bool os_delayed, Complete complete)
    {
        using isa::Funct;
        const bool compute = funct == Funct::ComputePreloaded ||
                             funct == Funct::ComputeAccumulate;
        if (funct == Funct::Config && queue == Queue::Execute) {
            for (auto *id : {&pending_preload_, &delayed_preload_}) {
                if (*id)
                    complete(**id);
                id->reset();
            }
        }
        if (delayed_preload_ && (compute || (funct == Funct::Preload && !os_delayed))) {
            complete(*delayed_preload_);
            delayed_preload_.reset();
        }
        if (funct == Funct::Preload && !serial_) {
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
    bool     serial_;
    uint32_t ex_in_flight_;
    std::optional<uint64_t> pending_preload_;  /* completes with COMPUTE */
    std::optional<uint64_t> delayed_preload_;  /* OS tag still in flight */
};

} /* namespace diollama::npu::gemmini */
