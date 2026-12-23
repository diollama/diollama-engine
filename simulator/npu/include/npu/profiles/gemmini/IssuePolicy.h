#pragma once

#include "npu/profiles/gemmini/ControllerTypes.h"
#include "npu/runtime/ReservationStation.h"

namespace diollama::npu::gemmini
{

using Station = runtime::ReservationStation<Entry, 4>;

class ExecuteController;

class IssuePolicy
{
public:
    IssuePolicy(bool serial, uint32_t ex_in_flight, bool memory)
        : serial_(serial), ex_in_flight_(ex_in_flight), memory_(memory) {}

    bool conflicts(const Entry &newer, const Entry &older) const;
    void try_issue(Station &rs, std::vector<Slot> &units, Tick edge,
                   const Tick (&port_free)[4], bool draining_store,
                   const ExecuteController &execute) const;

private:
    bool     serial_;
    uint32_t ex_in_flight_;
    bool memory_;
};

} /* namespace diollama::npu::gemmini */
