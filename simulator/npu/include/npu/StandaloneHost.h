/*
 * StandaloneHost.h - a host for running a Device without gem5.
 *
 * Plays the parts gem5 plays in SoC mode, in the simplest faithful way:
 *
 *   time     an event queue; events run in tick order, ties in the order
 *            they were scheduled, so every run is deterministic
 *   CPU      commands are offered in program order; a Stall blocks the
 *            queue until command_unstalled(), like a full RoCC queue
 *   memory   a flat byte array with a fixed latency per request. Reads
 *            return the bytes present at completion time; writes become
 *            visible at completion time. No bandwidth or contention model:
 *            that belongs to gem5 or a DRAM model, not here.
 *
 * Callbacks from the device only record facts or schedule events, as the
 * contract in Device.h requires.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <queue>
#include <string>
#include <vector>

#include "npu/Device.h"

namespace socmulator::npu
{

class StandaloneHost final : public DeviceHost
{
public:
    struct Response { Tick when; uint64_t command_id; uint64_t value; };
    struct Fault    { Tick when; uint64_t command_id; std::string reason; };

    std::vector<Response> responses;  /* in delivery order          */
    std::vector<Fault>    faults;     /* ModelFaults, in order      */
    std::vector<Tick>     unstalls;   /* ticks of command_unstalled */
    std::vector<Tick>     accepts;    /* tick each command was taken */

    StandaloneHost(std::size_t memory_bytes, Tick memory_latency);

    void attach(Device &device) { device_ = &device; }

    /* Program-order command stream: offer @command no earlier than @at. */
    void issue(const RawCommand &command, Tick at);

    /* Run events up to @until (default: until nothing is left). */
    void run(Tick until = std::numeric_limits<Tick>::max());

    Tick now() const noexcept { return now_; }

    /* Direct access to simulated memory, for loading inputs and checking outputs. */
    void     write_bytes(uint64_t address, const std::vector<uint8_t> &bytes);
    std::vector<uint8_t> read_bytes(uint64_t address, std::size_t size) const;

    /* ---- DeviceHost ------------------------------------------------------ */
    void schedule_wakeup(Tick when) override;
    void memory_requests_pending(Tick now) override;
    void command_unstalled(Tick now) override;
    void response_ready(Tick now, uint64_t command_id, uint64_t value) override;
    void model_fault(Tick now, uint64_t command_id, const char *reason) override;

private:
    enum class Kind : uint8_t { Wakeup, MemoryDone, Issue };

    struct Event
    {
        Tick     when;
        uint64_t order;      /* scheduling order: deterministic ties */
        Kind     kind;
        uint64_t request_id; /* MemoryDone only */

        bool operator>(const Event &o) const
        {
            return when != o.when ? when > o.when : order > o.order;
        }
    };

    struct Pending { Tick at; RawCommand command; };

    void push(Tick when, Kind kind, uint64_t request_id = 0);
    void offer_head();
    void complete_memory(uint64_t request_id);
    bool in_range(uint64_t address, std::size_t size) const noexcept;

    Device                   *device_  = nullptr;
    Tick                      latency_;
    Tick                      now_     = 0;
    uint64_t                  order_   = 0;
    bool                      blocked_ = false;  /* head got Stall */
    std::vector<uint8_t>      memory_;
    std::deque<Pending>       commands_;
    std::deque<IssuedMemoryRequest> in_flight_;
    std::priority_queue<Event, std::vector<Event>, std::greater<Event>> events_;
};

} /* namespace socmulator::npu */
