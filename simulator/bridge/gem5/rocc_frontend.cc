// SPDX-License-Identifier: BSD-3-Clause
#include "bridge/gem5/rocc_frontend.hh"

#include "base/trace.hh"
#include "bridge/gem5/riscv_address_space.hh"
#include "cpu/thread_context.hh"
#include "debug/GemminiRocc.hh"
#include "npu/isa/Isa.h"
#include "sim/sim_exit.hh"

namespace gem5
{

namespace npu = diollama::npu;

namespace
{

/* The model's trace mnemonic of a command that never reached the device. */
const char *
postedName(const npu::RawCommand &command)
{
    using npu::isa::Funct;
    switch (Funct(command.funct7())) {
    case Funct::Mvin:              return "MVIN";
    case Funct::Mvin2:             return "MVIN2";
    case Funct::Mvin3:             return "MVIN3";
    case Funct::Mvout:             return "MVOUT";
    case Funct::Preload:           return "PRELOAD";
    case Funct::ComputePreloaded:  return "COMPUTE_PRELOADED";
    case Funct::ComputeAccumulate: return "COMPUTE_ACCUMULATED";
    case Funct::Config:            return "CONFIG";
    case Funct::Flush:             return "FLUSH";
    case Funct::LoopWs:            return "LOOP_WS";
    case Funct::Counter:           return "COUNTER";
    case Funct::LoopConvWs:        return "LOOP_CONV_WS";
    case Funct::LoopConvConfig1:
    case Funct::LoopConvConfig2:
    case Funct::LoopConvConfig3:
    case Funct::LoopConvConfig4:
    case Funct::LoopConvConfig5:
    case Funct::LoopConvConfig6:   return "LOOP_CONV_CONFIG";
    case Funct::LoopWsBounds:
    case Funct::LoopWsAddrsAB:
    case Funct::LoopWsAddrsDC:
    case Funct::LoopWsStridesAB:
    case Funct::LoopWsStridesDC:   return "LOOP_WS_CONFIG";
    default:                       return "OTHER";
    }
}

} // anonymous namespace

RoccFrontend::RoccFrontend(const GemminiRoccParams &p)
    : NpuBridge(p),
      hostContext(p.host_context),
      dispatchEvent([this] { dispatchPosted(); }, name() + ".router"),
      fenceRelease(p.fence_release_cycles),
      waitersEvent([this] { wakeWaiters(); }, name() + ".waiters")
{
    RiscvISA::registerRocc(p.system, this);
}

/* ---- RoCC side ---------------------------------------------------------- */

bool
RoccFrontend::attachedTo(ThreadContext *tc) const
{
    return tc->contextId() == hostContext;
}

/*
 * A re-executed instruction of a parked hart either collects its rd or,
 * after a Stall, offers its command again. A new command goes straight to
 * the device; nullopt makes the instruction fault with RoccRetry.
 */
std::optional<uint64_t>
RoccFrontend::issue(ThreadContext *tc, uint32_t inst,
                   uint64_t rs1, uint64_t rs2)
{
    const uint32_t hart = tc->contextId();
    if (auto w = waiters.find(hart); w != waiters.end()) {
        if (w->second.response) {
            if (!w->second.value)
                return std::nullopt;
            const uint64_t value = *w->second.value;
            waiters.erase(w);
            return value;
        }
        waiters.erase(w);
    }

    npu::RawCommand command;
    command.command_id  = nextCommandId;
    command.hart_id     = hart;
    command.instruction = inst;
    command.rs1         = rs1;
    command.rs2         = rs2;
    command.post_tick   = curTick();    /* trace only */

    // LazyRoCC.scala:415-423: a two-entry registered Queue before
    // Gemmini's raw_cmd_q. Never replay an accepted posted command.
    // Keep responding operations synchronous if possible, but never
    // let one pass an older post.
    if (posted.size() == 2 || (command.xd() && !posted.empty())) {
        waiters[hart] = Waiter{tc};
        ++stats.stalls;
        return std::nullopt;
    }
    if (!command.xd()) {
        const bool idle_queue = posted.empty();
        posted.push_back({command, captureRiscvAddressSpace(tc)});
        ++nextCommandId;
        ++stats.commands;
        DPRINTF(GemminiRocc, "cmd %d funct %d rs1 %#x rs2 %#x\n",
                command.command_id, command.funct7(), rs1, rs2);
        // QA only: cut the run while this post is still in the queue,
        // before its dispatch is scheduled.
        if (!params().qa_stop_after_post.empty() &&
            params().qa_stop_after_post == postedName(command)) {
            exitSimulationLoopClassicNow("dio_qa_stop");
            return 0;
        }
        if (idle_queue)
            schedule(dispatchEvent, clockEdge(Cycles(1)));
        return 0;
    }

    // COUNTER may answer inside submit; install its waiter first.
    Waiter w{tc};
    w.response = true;
    w.commandId = command.command_id;
    waiters[hart] = w;

    if (submit(command, captureRiscvAddressSpace(tc)) == npu::Accept::Stall) {
        waiters[hart] = Waiter{tc};
        ++stats.stalls;
        return std::nullopt;
    }

    ++nextCommandId;
    ++stats.commands;
    DPRINTF(GemminiRocc, "cmd %d funct %d rs1 %#x rs2 %#x\n",
            command.command_id, command.funct7(), rs1, rs2);

    const auto value = waiters.at(hart).value;
    if (value)
        waiters.erase(hart);
    return value;
}

/* Called from RoccRetry::invoke at commit; a retry that can already succeed does not park. */
void
RoccFrontend::parkUntilReady(ThreadContext *tc)
{
    auto w = waiters.find(tc->contextId());
    if (w == waiters.end() || w->second.ready)
        return;
    w->second.parked = true;
    w->second.since  = curTick();
    tc->quiesce();
}

void
RoccFrontend::wakeWaiters()
{
    for (auto &[hart, w] : waiters) {
        if (!w.ready || !w.parked)
            continue;
        w.parked = false;
        stats.stallTicks += curTick() - w.since;
        traceWait(hart, w.response ? "RD_WAIT" : "RS_FULL", w.since);
        w.tc->activate();
    }
}

std::vector<npu::UnfinishedCommand>
RoccFrontend::queuedCommands() const
{
    std::vector<npu::UnfinishedCommand> queued;
    for (const auto &p : posted) {
        const auto &c = p.command;
        queued.push_back({c.command_id, 0, c.hart_id, postedName(c),
                          c.post_tick, c.post_tick, "queued", true});
    }
    return queued;
}

bool
RoccFrontend::busy() const
{
    return !posted.empty() || deviceBusy();
}

/*
 * A FENCE that waited keeps the host core's interlock-to-retirement
 * distance after the device went idle: RocketCore.scala:354-358,905 stall
 * the fence in ID on io.rocc.busy, so busy falling at X retires the fence
 * at X+3 and the next instruction at X+4. Fences that never waited and
 * configurations with fence_release_cycles=0 see busy() alone.
 */
bool
RoccFrontend::fenceBlocked(ThreadContext *)
{
    return busy() || curTick() < fenceReady;
}

void
RoccFrontend::serialize(CheckpointOut &cp) const
{
    NpuBridge::serialize(cp);
    if (fenceRelease)
        SERIALIZE_SCALAR(fenceReady);
}

void
RoccFrontend::unserialize(CheckpointIn &cp)
{
    NpuBridge::unserialize(cp);
    if (fenceRelease)
        optParamIn(cp, "fenceReady", fenceReady, false);
}

void
RoccFrontend::observeFenceWait(ThreadContext *tc)
{
    if (!busy())
        return;
    if (interlocked.emplace(tc, curTick()).second)
        ++stats.fences;
}

/* From RoccRetry at commit: the device may have drained since execute. */
void
RoccFrontend::suspendUntilIdle(ThreadContext *tc)
{
    if (!busy())
        return;
    for (const auto &[waiting, since] : fenced)
        if (waiting == tc)
            return tc->quiesce();          /* re-run after an early wake */
    ++stats.fences;
    fenced.emplace_back(tc, curTick());
    tc->quiesce();
}

bool
RoccFrontend::idle() const
{
    return !busy() && waiters.empty() && fenced.empty();
}

DrainState
RoccFrontend::drain()
{
    return idle() ? DrainState::Drained : DrainState::Draining;
}

void
RoccFrontend::signalIfDrained()
{
    if (drainState() == DrainState::Draining && idle())
        signalDrainDone();
}

void
RoccFrontend::onDeviceProgress()
{
    if (busy())
        return signalIfDrained();
    if (fenceRelease && (!interlocked.empty() || !fenced.empty()))
        fenceReady = clockEdge(fenceRelease);
    for (auto [tc, since] : interlocked) {
        stats.fenceWaitTicks += curTick() - since;
        traceWait(tc->contextId(), "FENCE_WAIT", since);
    }
    interlocked.clear();
    for (auto [tc, since] : fenced) {
        stats.fenceWaitTicks += curTick() - since;
        traceWait(tc->contextId(), "FENCE_WAIT", since);
        tc->activate();
    }
    fenced.clear();
    signalIfDrained();
}

/* Called inside a device entry point: wake harts from an event, never re-enter now. */
void
RoccFrontend::command_unstalled(npu::Tick)
{
    if (!posted.empty() && !dispatchEvent.scheduled())
        schedule(dispatchEvent, clockEdge(Cycles(1)));
    if (posted.empty())
        notifySpace();
}

void
RoccFrontend::dispatchPosted()
{
    const auto &head = posted.front();
    if (submit(head.command, head.space) == npu::Accept::Stall)
        return; // resume on command_unstalled, not by polling
    posted.pop_front();
    if (!posted.empty() && !dispatchEvent.scheduled())
        schedule(dispatchEvent, clockEdge(Cycles(1)));
    if (posted.empty() && dispatchEvent.scheduled())
        deschedule(dispatchEvent);
    notifySpace();
    onDeviceProgress();
}

void
RoccFrontend::notifySpace()
{
    for (auto &[hart, w] : waiters)
        if (!w.response)
            w.ready = true;
    if (!waitersEvent.scheduled())
        schedule(waitersEvent, curTick());
}

void
RoccFrontend::response_ready(npu::Tick now, uint64_t command_id, uint64_t value)
{
    for (auto &[hart, w] : waiters)
        if (w.response && w.commandId == command_id) {
            w.value = value;
            w.ready = true;
        }
    if (!waitersEvent.scheduled())
        schedule(waitersEvent, now);
}

} // namespace gem5
