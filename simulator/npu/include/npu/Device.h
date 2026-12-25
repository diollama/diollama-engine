/*
 * Device.h - the time contract between an NPU model and its host.
 *
 * The host is whoever owns simulated time: the gem5 adapter in SoC mode,
 * or a small event loop in standalone tests. The contract is:
 *
 *   1. Time only moves forward. Every entry point takes the host's current
 *      tick; a tick earlier than the device's own is a host bug.
 *   2. Before handling anything, an entry point first runs every device
 *      event scheduled at or before that tick (in tick order). So a command
 *      arriving at t = 1000 never sees state from an event that should have
 *      happened at t = 900 but did not run yet.
 *   3. After every entry point the device tells the host what it needs:
 *      a wakeup tick, memory requests to carry, a lifted stall, a response.
 *   4. "Busy but nothing scheduled" is a normal state: the device may be
 *      waiting for memory. on_memory_response() wakes it, not polling.
 *   5. A Stall from try_accept() is always followed, later, by exactly one
 *      command_unstalled(). The host retries then, never by polling.
 *   6. Several entry points at the same tick are delivered in one fixed
 *      order that the host documents (StandaloneHost: scheduling order).
 *      Results may depend on it, so a new host is checked against
 *      StandaloneHost on the same command trace.
 *   7. Device state (local memory, configuration, queues) is not
 *      serialized. A host may drain (switch CPUs) only while the device
 *      is quiescent; a checkpoint is meaningful only before the first
 *      command, since restore starts from an empty device.
 *   8. schedule_wakeup() is sent once per tick and never repeated, so a
 *      host must keep every requested tick, not only the earliest one.
 *      (A gem5 host that kept one event and dropped later ticks left the
 *      device waiting forever.)
 *
 * Device implements 1-3 once for every model (non-virtual entry points that
 * call protected hooks), so a Gemmini or PoTAL model only describes its own
 * events and cannot break the time rules by accident.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "npu/LocalMemory.h"
#include "npu/MemoryPort.h"
#include "npu/Time.h"
#include "npu/Trace.h"
#include "npu/isa/Command.h"

namespace diollama::npu
{

/*
 * DeviceHost - callbacks from a Device to its host.
 *
 * Callbacks run inside a Device entry point. They may use the device's
 * memory_port() (to take requests), but must not call try_accept(),
 * run_until() or on_memory_response() back; schedule that work instead.
 */
class DeviceHost
{
public:
    /* Call device.run_until(@when) at tick @when. Extra wakeups are harmless. */
    virtual void schedule_wakeup(Tick when) = 0;

    /* memory_port() holds requests: take them and start the transfers. */
    virtual void memory_requests_pending(Tick now) = 0;

    /* A command that got Stall may now be retried. */
    virtual void command_unstalled(Tick now) = 0;

    /* A responding command finished: write @value to its rd. */
    virtual void response_ready(Tick now, uint64_t command_id, uint64_t value) = 0;

    /*
     * The model met something it cannot simulate faithfully: a malformed
     * command with no defined hardware reaction, or a feature not modeled
     * yet. @reason is a static string. The run is no longer trustworthy;
     * the host decides whether to stop.
     */
    virtual void model_fault(Tick now, uint64_t command_id, const char *reason) = 0;

protected:
    ~DeviceHost() = default;
};

enum class Accept : uint8_t
{
    Accepted, /* the device owns the command now                  */
    Stall,    /* not taken; retry after command_unstalled()        */
};

struct WorkTotals
{
    uint64_t macs = 0;
    LocalMemory::Accesses rows;
};

/*
 * Device - base class of every NPU model.
 *
 * Public entry points (called by the host) enforce the time contract.
 * Protected hooks (implemented by a model) describe what happens at now().
 */
class Device
{
public:
    virtual ~Device() = default;

    Device(const Device &)            = delete;
    Device &operator=(const Device &) = delete;

    /* ---- host entry points ------------------------------------------- */

    /* Offer @command at tick @now. */
    Accept try_accept(const RawCommand &command, Tick now);

    /* Run every event scheduled at or before @now. */
    void run_until(Tick now);

    /* The host completed a request on memory_port() at tick @now. */
    void on_memory_response(Tick now);

    /* ---- queries ------------------------------------------------------ */

    std::optional<Tick> next_event_tick() const { return next_event(); }

    /* No command, event or memory transfer left: safe to drain/reset. */
    bool quiescent() const;

    Tick        now() const noexcept { return now_; }
    MemoryPort &memory_port() noexcept { return memory_; }

    /* Observation only. Profiles without a given counter report zero. */
    virtual WorkTotals work_totals() const noexcept { return {}; }
    virtual uint64_t diagnostic(std::string_view) const noexcept { return 0; }
    virtual std::vector<UnfinishedCommand> unfinished_commands() const { return {}; }

    /* Report events to @sink from now on; nullptr turns tracing off. */
    void set_trace(TraceSink *sink)
    {
        if (sink && sink != trace_)
            declare_tracks(*sink);
        trace_ = sink;
    }

protected:
    Device(DeviceHost &host, Clock clock, std::size_t memory_capacity);

    /* ---- hooks a model implements; all run at now() -------------------- */
    virtual void declare_tracks(TraceSink &) const {}
    void trace(const UnitSpan &span) const
    {
        if (trace_)
            trace_->span(span);
    }

    /* Take @command or return Stall. Must not block. */
    virtual Accept accept(const RawCommand &command) = 0;

    /* Tick of the earliest scheduled event, or nullopt (idle or waiting).
     * Only accept(), process_event() and memory_responded() may change it. */
    virtual std::optional<Tick> next_event() const = 0;

    /* Run the event at now() == next_event(); must consume or move it. */
    virtual void process_event() = 0;

    /* memory_port() has at least one new response to poll. */
    virtual void memory_responded() = 0;

    /* True while any accepted command has not finished. */
    virtual bool work_pending() const = 0;

    /* ---- services for models ------------------------------------------- */

    /* Tick of the clock edge @cycles cycles after the next edge (>= now()). */
    Tick edge_after_cycles(uint64_t cycles) const noexcept;

    /* Send rd @value for @command_id to the host at now(). */
    void respond(uint64_t command_id, uint64_t value);

    /* Resources freed: notify the host if a Stall is outstanding. */
    void unstall();

    /* Report a ModelFault for @command_id at now(). */
    void raise_fault(uint64_t command_id, const char *reason);

    const Clock &clock() const noexcept { return clock_; }

    /* Report @event at now() to the trace sink, if any. */
    void trace(CommandEvent event) const
    {
        if (trace_) {
            event.tick = now_;
            trace_->command(event);
        }
    }
    void trace(MemoryEvent event) const
    {
        if (trace_) {
            event.tick = now_;
            trace_->memory(event);
        }
    }

private:
    std::optional<Tick> earliest_event();
    void advance(Tick target);
    void notify_host();

    DeviceHost         &host_;
    Clock               clock_;
    MemoryPort          memory_;
    Tick                now_      = 0;     /* tick of the last entry point   */
    std::optional<Tick> wakeup_;           /* last wakeup sent to the host   */
    std::optional<std::optional<Tick>> earliest_; /* next_event(), if still valid */
    bool                stalled_  = false; /* a Stall is waiting for unstall */
    TraceSink          *trace_    = nullptr;
};

} /* namespace diollama::npu */
