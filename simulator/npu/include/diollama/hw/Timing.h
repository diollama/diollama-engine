/*
 * Timing.h - how time passes inside a hardware model written against the SDK.
 *
 * The host owns time: gem5 in SoC mode, StandaloneHost in tests. The Device
 * base class (npu/Device.h) enforces that contract for every model, so a
 * model built with this SDK cannot move time on its own. Inside one model
 * the SDK adds the rules below. dio-describe reports the values they rest
 * on and tests/sdk/sdk_contract.cc checks each rule on a toy model.
 *
 *   edge      A model runs at the edges of one clock whose period comes
 *             from the configuration (Timing::clock). Nothing happens
 *             between two edges. The host may deliver several things at
 *             one tick (a command, a memory response, an event); every
 *             queued event at or before that tick runs first, in tick
 *             order, before the new input is looked at.
 *
 *   order     At an edge every module sees the state the previous edge
 *             left behind. A Register<T> reads its old value all through
 *             the edge and takes the written one when the edge is over.
 *             A module of latency 0 is evaluated after the modules that
 *             drive it over a Wire, so a value may cross any number of
 *             wires and zero-latency modules within one edge. Such a path
 *             that leads back to itself is a zero-cycle loop; elaboration
 *             refuses it and names the modules on it.
 *
 *   latency   Edges between a module admitting a token and that token
 *             leaving it: fixed per module (Module::set_timing), or given
 *             per token (Cycle::emit_at). A token can never leave before
 *             the edge it was given at: a module that announces such a
 *             completion commits a model fault, and the run ends with no
 *             result (DeviceHost::model_fault).
 *
 *   II        Edges between two admissions of one module (initiation
 *             interval). Independent of latency: latency 3 with II 1
 *             means three tokens inside the module at once.
 *
 *   links     A Wire carries a token within the edge. A Register holds one
 *             token for at least one edge. A Fifo holds up to depth tokens,
 *             each for at least one edge. Each output port releases tokens
 *             in emission order. Independent port heads leave at their own
 *             ready edges, in emission order for ties. A full buffer or a
 *             waiting wire reader holds that port's head at the producer,
 *             without replaying branches already served. This blocks new
 *             admissions until all ready heads leave, not the release of
 *             other ports. sdk.stalls and sdk.resumes count entry into and
 *             exit from this blocked state. A command the entry module cannot
 *             queue is a Stall to the host, followed by one
 *             command_unstalled() when the queue has room again.
 *
 *   ports     A bank port is a claim on a runtime::Resource at an edge
 *             (Memory.h). A module that needs ports at offsets from its
 *             admission (UnitTiming::uses) is admitted only when
 *             runtime::Reservations grants all of them; otherwise it waits
 *             for the next edge. Arbitration order is the module order of
 *             the elaborated design, which dio-describe prints.
 *
 *   memory    Main memory goes through Device::memory_port(), so the host
 *             carries the request and answers it (gem5's DMA path, or the
 *             flat memory of StandaloneHost). A module waiting for a
 *             response schedules nothing and is woken by the response.
 *             Nothing in the SDK estimates a latency it was not given.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <variant>

#include "npu/Time.h"
#include "npu/runtime/Stream.h"

namespace diollama::hw
{

using npu::Tick;

/* One configuration value: an integer, a real, a flag or a name. */
using Value = std::variant<int64_t, double, bool, std::string>;

/* A module's timing: latency and II in edges, and the bank ports it claims
 * at edges relative to its admission. The runtime type is reused so the
 * same record drives runtime::Reservations. */
using npu::runtime::UnitTiming;

enum class LinkKind : uint8_t
{
    Wire,      /* within the edge; no storage                    */
    Register,  /* one token, at least one edge                   */
    Fifo,      /* up to depth tokens, each at least one edge     */
};

struct LinkSpec
{
    LinkKind kind  = LinkKind::Wire;
    uint32_t depth = 0;   /* tokens held; 0 for a Wire, 1 for a Register */

    static LinkSpec wire() { return {LinkKind::Wire, 0}; }
    static LinkSpec reg() { return {LinkKind::Register, 1}; }
    static LinkSpec fifo(uint32_t depth) { return {LinkKind::Fifo, depth}; }

    /* Edges a token spends in the link at least. */
    uint32_t latency() const noexcept { return kind == LinkKind::Wire ? 0 : 1; }
    const char *name() const noexcept
    {
        return kind == LinkKind::Wire ? "wire" : kind == LinkKind::Register ? "register" : "fifo";
    }
};

/*
 * What a host supplies when it instantiates a model, beside the binary
 * geometry (NpuConfig): the clock the model runs at, how many main-memory
 * requests may be outstanding on its MemoryPort, and the configuration
 * values the binary ABI does not carry (the keys a model reads through
 * Hardware). Every field is required; a zero is missing, not a default.
 * The DeviceFactory passes this as its ProfileTiming.
 */
struct Timing
{
    npu::Clock                   clock{};
    std::size_t                  memory_capacity = 0;
    std::map<std::string, Value> parameters;
};

} /* namespace diollama::hw */
