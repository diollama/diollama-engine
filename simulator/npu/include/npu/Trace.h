/*
 * Trace.h - command lifecycle and memory events reported by a Device.
 *
 * A Device reports what it does to an optional TraceSink:
 *
 *   command   Accepted   taken into the device queue
 *             Issued     its unit started working on it
 *             Retired    finished; its effect is visible (faulted: none)
 *   memory    one event when a request enters memory_port(), one when its
 *             response is handled
 *
 * Every event carries the device tick it happened at. The sink only
 * observes: it must not call back into the device.
 */
#pragma once

#include <cstdint>
#include <vector>

#include "npu/MemoryPort.h"
#include "npu/Time.h"

namespace socmulator::npu
{

/* The hardware unit that executes a command (one timeline track each). */
enum class Unit : uint8_t
{
    Config,
    Load,
    Execute,
    Store,
};

enum class Stage : uint8_t
{
    Accepted,
    Issued,
    Retired,
};

struct CommandEvent
{
    Tick        tick       = 0;
    uint64_t    command_id = 0;
    uint32_t    hart_id    = 0;
    const char *name       = "";        /* static string, e.g. "MVIN"   */
    Unit        unit       = Unit::Config;
    Stage       stage      = Stage::Accepted;
    bool        faulted    = false;     /* Retired with no effect       */
    uint64_t    parent_id  = 0;         /* generating command (LOOP_WS) */
};

struct MemoryEvent
{
    Tick     tick       = 0;
    uint64_t request_id = 0;            /* memory_port() request id     */
    uint64_t command_id = 0;
    MemoryOp op         = MemoryOp::Read;
    uint64_t address    = 0;
    uint32_t size       = 0;
    bool     done       = false;        /* false: issued, true: handled */
};

class TraceSink
{
public:
    virtual void command(const CommandEvent &event) = 0;
    virtual void memory(const MemoryEvent &event)   = 0;

protected:
    ~TraceSink() = default;
};

/* Forwards every event to several sinks (e.g. Perfetto and TOGSim). */
class TraceFanout final : public TraceSink
{
public:
    void add(TraceSink *sink) { sinks_.push_back(sink); }
    bool empty() const noexcept { return sinks_.empty(); }

    void command(const CommandEvent &event) override
    {
        for (TraceSink *sink : sinks_)
            sink->command(event);
    }
    void memory(const MemoryEvent &event) override
    {
        for (TraceSink *sink : sinks_)
            sink->memory(event);
    }

private:
    std::vector<TraceSink *> sinks_;
};

} /* namespace socmulator::npu */
