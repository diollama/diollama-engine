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
#include <string>
#include <vector>

#include "npu/MemoryPort.h"
#include "npu/Time.h"

namespace diollama::npu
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

    /* Tick the host's post of this command was accepted by the frontend
     * (0: unknown). The device may accept it later. */
    Tick        post_tick  = 0;

    /*
     * Work done by the command's effect, reported on Retired only: useful
     * MACs and SPAD/ACC row accesses. A loop command reports the sum of
     * its generated commands, which report nothing themselves.
     */
    uint64_t    macs        = 0;
    uint64_t    spad_reads  = 0;
    uint64_t    spad_writes = 0;
    uint64_t    acc_reads   = 0;
    uint64_t    acc_writes  = 0;

    /* Retired loop commands: LOOP_CONV_WS sets conv; LOOP_WS sets
     * has_loop and its configured geometry. */
    bool        conv        = false;
    bool        has_loop    = false;
    uint32_t    i = 0, j = 0, k = 0;    /* tiles                        */
    uint32_t    pad_i = 0, pad_j = 0, pad_k = 0;
    uint64_t    c_base      = 0;        /* C DRAM base (0: no store)    */
    uint64_t    c_stride    = 0;        /* elements                     */
    bool        full_c      = false;
    bool        resadd      = false;
    const char *df          = nullptr;  /* executed dataflow of its
                                           COMPUTEs: ws, os, mixed     */
};

/*
 * A command that has not finished when a run is cut (see
 * ChromeTraceWriter::mark_unfinished). @reason is a static string.
 */
struct UnfinishedCommand
{
    uint64_t    command_id = 0;
    uint64_t    parent_id  = 0;
    uint32_t    hart_id    = 0;
    const char *name       = "";
    Tick        accepted   = 0;         /* device accept (queued: post) */
    Tick        posted     = 0;         /* 0: unknown                   */
    const char *reason     = "";
    bool        queued     = false;     /* posted, not yet accepted     */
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

/* Generated units have their own namespace, independent of command queues.
 * A span observes work; it must not create another command lifecycle. */
struct UnitTrack
{
    uint32_t    unit_id;
    uint64_t    tid;
    std::string name;
    bool        stage;
};

struct UnitSpan
{
    const std::string &unit;
    Tick               begin, end;
    uint64_t           command_id, parent_id;
};

class TraceSink
{
public:
    virtual void track(const UnitTrack &) {}
    virtual void span(const UnitSpan &) {}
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

    void track(const UnitTrack &unit) override
    {
        for (TraceSink *sink : sinks_)
            sink->track(unit);
    }
    void span(const UnitSpan &event) override
    {
        for (TraceSink *sink : sinks_)
            sink->span(event);
    }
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

} /* namespace diollama::npu */
