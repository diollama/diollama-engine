/*
 * ChromeTrace.h - TraceSink writing Chrome trace JSON (opens in Perfetto
 * and chrome://tracing).
 *
 * Layout of the timeline:
 *
 *   track      CONFIG / LOAD / EXECUTE / STORE   one slice per command,
 *                                                 Issued -> Retired
 *   track      DMA                                one async slice per
 *                                                 memory request
 *   track      HART n                             host-side waits, e.g. a
 *                                                 fence held by the device
 *
 * Slice args carry command_id, hart, the queue wait (Accepted -> Issued)
 * and whether the command faulted. Ticks are converted to microseconds,
 * the unit of the format, with @ticks_per_us.
 */
#pragma once

#include <cstdint>
#include <ostream>
#include <unordered_map>

#include "npu/Trace.h"

namespace socmulator::npu
{

class ChromeTraceWriter final : public TraceSink
{
public:
    ChromeTraceWriter(std::ostream &out, double ticks_per_us);
    ~ChromeTraceWriter();

    ChromeTraceWriter(const ChromeTraceWriter &)            = delete;
    ChromeTraceWriter &operator=(const ChromeTraceWriter &) = delete;

    void command(const CommandEvent &event) override;
    void memory(const MemoryEvent &event) override;

    /* A host thread @hart waited on the device from @start to @end. */
    void hart_wait(uint32_t hart, const char *name, Tick start, Tick end);

    /* Close the JSON array; later events are dropped. Called by the dtor. */
    void finish();

private:
    void   emit(const char *json);
    double us(Tick tick) const noexcept { return double(tick) / ticks_per_us_; }

    std::ostream &out_;
    double        ticks_per_us_;
    bool          first_  = true;
    bool          closed_ = false;

    std::unordered_map<uint64_t, Tick> accepted_;   /* command_id -> tick */
    std::unordered_map<uint64_t, Tick> issued_;
    std::unordered_map<uint32_t, bool> hart_named_;
};

} /* namespace socmulator::npu */
