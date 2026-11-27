/*
 * TogsimTrace.h - TraceSink writing TOGSim's instruction trace lines, so
 * SoCmulator runs can be compared with TOGSim runs by the same scripts.
 *
 * Format (TOGSim CoreTraceLog.cc, tags from TraceLogTags.h):
 *
 *   [<cycle>][Core <core>][INST_ISSUED][INST_ID=<id>] <name>      at Issued
 *   [<cycle>][Core <core>][INST_FINISHED][INST_ID=<id>] <name>    at Retired
 *
 * <cycle> is the device tick divided by @ticks_per_cycle; <core> is the
 * NPU index given at construction. Accepted and memory events have no
 * TOGSim counterpart and are not written.
 */
#pragma once

#include <cstdint>
#include <ostream>

#include "npu/Trace.h"

namespace socmulator::npu
{

class TogsimTraceWriter final : public TraceSink
{
public:
    TogsimTraceWriter(std::ostream &out, Tick ticks_per_cycle, uint32_t core = 0)
        : out_(out), ticks_per_cycle_(ticks_per_cycle), core_(core)
    {
    }

    void command(const CommandEvent &event) override;
    void memory(const MemoryEvent &) override {}

private:
    std::ostream &out_;
    Tick          ticks_per_cycle_;
    uint32_t      core_;
};

} /* namespace socmulator::npu */
