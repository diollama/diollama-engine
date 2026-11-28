#include "bridge/gem5/gemmini_rocc.hh"

#include <algorithm>

#include "base/logging.hh"
#include "base/output.hh"
#include "base/trace.hh"
#include "cpu/thread_context.hh"
#include "debug/GemminiRocc.hh"
#include "arch/generic/mmu.hh"
#include "arch/riscv/isa.hh"
#include "arch/riscv/regs/misc.hh"
#include "mem/request.hh"
#include "mem/snoop_filter.hh"
#include "sim/core.hh"
#include "sim/cur_tick.hh"
#include "sim/full_system.hh"
#include "sim/sim_exit.hh"
#include "sim/system.hh"

namespace gem5
{

namespace npu = socmulator::npu;

namespace
{

npu::NpuConfig
configFrom(const GemminiRoccParams &p)
{
    npu::NpuConfig c;
    c.isa_revision      = npu::IsaRevision::GemminiAisaV1;
    c.input_bits        = p.input_bits;
    c.array_output_bits = p.array_output_bits;
    c.accumulator_bits  = p.accumulator_bits;
    c.dim               = p.dim;
    c.spad_banks        = p.spad_banks;
    c.spad_bank_rows    = p.spad_bank_rows;
    c.acc_banks         = p.acc_banks;
    c.acc_rows          = p.acc_rows;
    c.dma_max_bytes     = p.dma_max_bytes;
    c.dma_bus_bits      = p.dma_bus_bits;
    try {
        c.validate_gemmini();
    } catch (const std::invalid_argument &e) {
        fatal("%s: invalid Gemmini configuration: %s", p.name, e.what());
    }
    return c;
}

npu::gemmini::GemminiTiming
timingFrom(const GemminiRoccParams &p, Tick period)
{
    npu::gemmini::GemminiTiming t;
    t.clock                  = npu::Clock{period};
    t.rs_entries_load        = p.rs_entries_load;
    t.rs_entries_execute     = p.rs_entries_execute;
    t.rs_entries_store       = p.rs_entries_store;
    t.serial                 = p.serial;
    t.dma_requests_in_flight = p.dma_requests_in_flight;
    t.xacts_per_stream       = p.xacts_per_stream;
    t.sp_read_delay          = p.sp_read_delay;
    t.acc_scale_latency      = p.acc_scale_latency;
    t.config_cycles          = p.config_cycles;
    t.load_commands_in_flight  = p.load_commands_in_flight;
    t.store_commands_in_flight = p.store_commands_in_flight;
    t.ex_in_flight             = p.ex_in_flight;
    t.ex_min_rows              = p.ex_min_rows;
    t.ex_latency_cycles        = p.ex_latency_cycles;
    return t;
}

} // anonymous namespace

GemminiRocc::GemminiRocc(const Params &p)
    : ClockedObject(p),
      system(p.system),
      dmaPort(this, p.system),
      readPort(this, p.system),
      putPort(*this, p.system),
      dmaMinResponseCycles(p.dma_min_response_cycles),
      device(*this, configFrom(p), timingFrom(p, clockPeriod())),
      stopOnFault(p.stop_on_fault),
      dispatchEvent([this] { dispatchPosted(); }, name() + ".router"),
      wakeEvent([this] {
                    wakeTicks.erase(wakeTicks.begin(),
                                    wakeTicks.upper_bound(curTick()));
                    device.run_until(curTick());
                    if (!wakeTicks.empty() && !wakeEvent.scheduled())
                        schedule(wakeEvent, *wakeTicks.begin());
                    wakeIdleHarts();
                }, name() + ".wake"),
      waitersEvent([this] { wakeWaiters(); }, name() + ".waiters"),
      stats(this)
{
    RiscvISA::registerRocc(system, this);
}

Port &
GemminiRocc::getPort(const std::string &if_name, PortID idx)
{
    if (if_name == "dma")
        return dmaPort;
    if (if_name == "dma_read")
        return readPort;
    if (if_name == "dma_put")
        return putPort;
    return ClockedObject::getPort(if_name, idx);
}

void
GemminiRocc::init()
{
    ClockedObject::init();
    fatal_if(!dmaPort.isConnected(), "%s: dma port not connected", name());
    fatal_if(putPort.isConnected() != bool(params().put_directory),
             "%s: dma_put requires the directory of its coherent bus", name());

    /* Tick frequency is fixed by now, so ticks -> us is known. */
    if (!params().trace_file.empty()) {
        traceFile.open(simout.resolve(params().trace_file));
        fatal_if(!traceFile, "%s: cannot open trace file", name());
        tracer = std::make_unique<npu::ChromeTraceWriter>(
            traceFile, double(sim_clock::as_int::us));
        traceSinks.add(tracer.get());
        registerExitCallback([this] { tracer->finish(); });
    }
    if (!params().togsim_trace_file.empty()) {
        togsimFile.open(simout.resolve(params().togsim_trace_file));
        fatal_if(!togsimFile, "%s: cannot open TOGSim trace file", name());
        togsimTracer = std::make_unique<npu::TogsimTraceWriter>(
            togsimFile, clockPeriod());
        traceSinks.add(togsimTracer.get());
        registerExitCallback([this] { togsimFile.flush(); });
    }
    if (!traceSinks.empty())
        device.set_trace(&traceSinks);
}

/* ---- RoCC side ---------------------------------------------------------- */

/*
 * A re-executed instruction of a parked hart either collects its rd or,
 * after a Stall, offers its command again. A new command goes straight to
 * the device; nullopt makes the instruction fault with RoccRetry.
 */
std::optional<uint64_t>
GemminiRocc::issue(ThreadContext *tc, uint32_t inst,
                   uint64_t rs1, uint64_t rs2)
{
    const uint32_t hart = tc->contextId();
    harts[hart] = tc;
    const Issuer issuer{tc->readMiscRegNoEffect(RiscvISA::MISCREG_SATP),
                        tc->readMiscRegNoEffect(RiscvISA::MISCREG_PRV)};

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
        if (posted.empty())
            schedule(dispatchEvent, clockEdge(Cycles(1)));
        posted.push_back({command, issuer});
        ++nextCommandId;
        ++stats.commands;
        return 0;
    }
    issuers[hart] = issuer;

    /* A responding command may be answered inside try_accept (COUNTER is),
     * so its waiter must exist before the device sees the command. */
    if (command.xd()) {
        Waiter w{tc};
        w.response  = true;
        w.commandId = command.command_id;
        waiters[hart] = w;
    }

    if (device.try_accept(command, curTick()) == npu::Accept::Stall) {
        waiters[hart] = Waiter{tc};
        ++stats.stalls;
        return std::nullopt;
    }

    ++nextCommandId;
    ++stats.commands;
    DPRINTF(GemminiRocc, "cmd %d funct %d rs1 %#x rs2 %#x\n",
            command.command_id, command.funct7(), rs1, rs2);

    if (command.xd()) {
        auto w = waiters.find(hart);
        if (!w->second.value)
            return std::nullopt;           /* answered later: park */
        const uint64_t value = *w->second.value;
        waiters.erase(w);
        return value;
    }
    return 0;
}

/* Called from RoccRetry::invoke at commit; a retry that can already succeed does not park. */
void
GemminiRocc::parkUntilReady(ThreadContext *tc)
{
    auto w = waiters.find(tc->contextId());
    if (w == waiters.end() || w->second.ready)
        return;
    w->second.parked = true;
    w->second.since  = curTick();
    tc->quiesce();
}

void
GemminiRocc::wakeWaiters()
{
    for (auto &[hart, w] : waiters) {
        if (!w.ready || !w.parked)
            continue;
        w.parked = false;
        stats.stallTicks += curTick() - w.since;
        if (tracer)
            tracer->hart_wait(hart, w.response ? "RD_WAIT" : "RS_FULL",
                              w.since, curTick());
        w.tc->activate();
    }
}

bool
GemminiRocc::busy() const
{
    return !posted.empty() || !device.quiescent();
}

void
GemminiRocc::observeFenceWait(ThreadContext *tc)
{
    if (interlocked.emplace(tc, curTick()).second)
        ++stats.fences;
}

/* From RoccRetry at commit: the device may have drained since execute. */
void
GemminiRocc::suspendUntilIdle(ThreadContext *tc)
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
GemminiRocc::idle() const
{
    return !busy() && waiters.empty() && fenced.empty();
}

DrainState
GemminiRocc::drain()
{
    return idle() ? DrainState::Drained : DrainState::Draining;
}

void
GemminiRocc::signalIfDrained()
{
    if (drainState() == DrainState::Draining && idle())
        signalDrainDone();
}

void
GemminiRocc::wakeIdleHarts()
{
    if (busy())
        return signalIfDrained();
    for (auto [tc, since] : interlocked) {
        stats.fenceWaitTicks += curTick() - since;
        if (tracer)
            tracer->hart_wait(tc->contextId(), "FENCE_WAIT", since, curTick());
    }
    interlocked.clear();
    for (auto [tc, since] : fenced) {
        stats.fenceWaitTicks += curTick() - since;
        if (tracer)
            tracer->hart_wait(tc->contextId(), "FENCE_WAIT", since, curTick());
        tc->activate();
    }
    fenced.clear();
    signalIfDrained();
}

/* ---- DeviceHost --------------------------------------------------------- */

/*
 * Every requested tick is kept: the device does not repeat a wakeup it has
 * already sent, so dropping a later one would leave it waiting forever.
 */
void
GemminiRocc::schedule_wakeup(npu::Tick when)
{
    wakeTicks.insert(when);
    if (!wakeEvent.scheduled())
        schedule(wakeEvent, when);
    else if (when < wakeEvent.when())
        reschedule(wakeEvent, when);
}

void
GemminiRocc::memory_requests_pending(npu::Tick)
{
    while (auto issued = device.memory_port().take_request())
        startTransfer(std::move(*issued));
}

/* Called inside a device entry point: wake harts from an event, never re-enter now. */
void
GemminiRocc::command_unstalled(npu::Tick)
{
    if (!posted.empty() && !dispatchEvent.scheduled())
        schedule(dispatchEvent, clockEdge(Cycles(1)));
    if (posted.empty())
        notifySpace();
}

void
GemminiRocc::dispatchPosted()
{
    const auto &head = posted.front();
    issuers[head.command.hart_id] = head.issuer;
    if (device.try_accept(head.command, curTick()) == npu::Accept::Stall)
        return; // resume on command_unstalled, not by polling
    posted.pop_front();
    if (!posted.empty() && !dispatchEvent.scheduled())
        schedule(dispatchEvent, clockEdge(Cycles(1)));
    if (posted.empty() && dispatchEvent.scheduled())
        deschedule(dispatchEvent);
    notifySpace();
    wakeIdleHarts();
}

void
GemminiRocc::notifySpace()
{
    for (auto &[hart, w] : waiters)
        if (!w.response)
            w.ready = true;
    if (!waitersEvent.scheduled())
        schedule(waitersEvent, curTick());
}

void
GemminiRocc::response_ready(npu::Tick now, uint64_t command_id, uint64_t value)
{
    for (auto &[hart, w] : waiters)
        if (w.response && w.commandId == command_id) {
            w.value = value;
            w.ready = true;
        }
    if (!waitersEvent.scheduled())
        schedule(waitersEvent, now);
}

/* A faulted responding command never answers: release its hart with rd = 0. */
void
GemminiRocc::model_fault(npu::Tick now, uint64_t command_id, const char *reason)
{
    response_ready(now, command_id, 0);
    ++stats.modelFaults;
    warn("%s: model fault on command %d: %s", name(), command_id, reason);
    if (stopOnFault)
        exitSimLoop("gemmini model fault", 1);
}

/* ---- DMA ------------------------------------------------------------------ */

/*
 * One MemoryRequest may cross a page; each page-contiguous piece is
 * translated on its own through the issuing hart's MMU (the SE page table,
 * or in FS a page walk with that hart's satp) and sent as one DmaPort
 * action. The request completes when every piece has.
 *
 * Translation uses the address space the hart had when it last issued a
 * command (satp and privilege mode, MPRV off), not the one it runs when the
 * DMA starts: the OS may have switched to another process, the kernel or
 * M-mode firmware by then. Exact while one process owns the accelerator.
 */
void
GemminiRocc::startTransfer(npu::IssuedMemoryRequest issued)
{
    const npu::MemoryRequest &req = issued.request;
    const bool write = req.op == npu::MemoryOp::Write;
    auto data = std::make_shared<std::vector<uint8_t>>(
        write ? req.data : std::vector<uint8_t>(req.size));

    auto hart = harts.find(req.hart_id);
    panic_if(hart == harts.end(), "%s: DMA for unknown hart %d",
             name(), req.hart_id);
    ThreadContext *tc = hart->second;
    const auto mode = write ? BaseMMU::Write : BaseMMU::Read;

    /* Swap the issuer's satp/privilege in for the functional walks only;
     * restored before anything else observes the hart. */
    struct IssuerView
    {
        ThreadContext *tc;
        RegVal satp, prv, status;
        IssuerView(ThreadContext *t, const Issuer &i)
            : tc(t),
              satp(t->readMiscRegNoEffect(RiscvISA::MISCREG_SATP)),
              prv(t->readMiscRegNoEffect(RiscvISA::MISCREG_PRV)),
              status(t->readMiscRegNoEffect(RiscvISA::MISCREG_STATUS))
        {
            RiscvISA::STATUS s = status;
            s.mprv = 0;
            t->setMiscRegNoEffect(RiscvISA::MISCREG_SATP, i.satp);
            t->setMiscRegNoEffect(RiscvISA::MISCREG_PRV, i.prv);
            t->setMiscRegNoEffect(RiscvISA::MISCREG_STATUS, s);
        }
        ~IssuerView()
        {
            tc->setMiscRegNoEffect(RiscvISA::MISCREG_SATP, satp);
            tc->setMiscRegNoEffect(RiscvISA::MISCREG_PRV, prv);
            tc->setMiscRegNoEffect(RiscvISA::MISCREG_STATUS, status);
        }
    };
    std::optional<IssuerView> view;
    if (FullSystem)
        view.emplace(tc, issuers.at(req.hart_id));

    struct Piece { Addr paddr; uint32_t offset; uint32_t size; };
    std::vector<Piece> pieces;
    constexpr Addr page = 4096;            /* RISC-V base page */
    for (uint32_t off = 0; off < req.size; ) {
        const Addr vaddr = req.address + off;
        const uint32_t size = std::min<uint64_t>(req.size - off,
                                                 page - vaddr % page);
        auto translation = std::make_shared<Request>(
            vaddr, size, 0, Request::funcRequestorId, 0, tc->contextId());
        const Fault fault =
            tc->getMMUPtr()->translateFunctional(translation, tc, mode);
        if (fault != NoFault) {
            warn("%s: DMA to unmapped address %#x", name(), vaddr);
            const uint64_t id = issued.id;
            schedule(new EventFunctionWrapper(
                         [this, id, op = req.op, data] {
                             finishTransfer(id, op, data, false);
                         }, name() + ".dmaFault", true),
                     curTick());
            return;
        }
        pieces.push_back({translation->getPaddr(), off, size});
        off += size;
    }
    view.reset();

    auto remaining = std::make_shared<size_t>(pieces.size());
    const auto cmd = write ? MemCmd::WriteReq : MemCmd::ReadReq;
    const Tick earliestResponse = curTick() + dmaMinResponseCycles * clockPeriod();
    for (const Piece &piece : pieces) {
        auto *done = new EventFunctionWrapper(
            [this, id = issued.id, op = req.op, data, remaining, earliestResponse] {
                if (--*remaining != 0)
                    return;
                if (curTick() >= earliestResponse) {
                    finishTransfer(id, op, data, true);
                    return;
                }
                schedule(new EventFunctionWrapper(
                    [this, id, op, data] { finishTransfer(id, op, data, true); },
                    name() + ".dmaResponse", true), earliestResponse);
            }, name() + ".dmaDone", true);
        if (!write && readPort.isConnected() && params().put_directory &&
            system->isTimingMode() &&
            params().put_directory->tracksLine(piece.paddr, false)) {
            // InclusiveCache MSHR.scala:625-633,204-208: a Trunk owner
            // supplies the complete block to the LLC before its Get.
            // Classic's directory says "possibly cached", not T vs B.
            // CleanShared(PoU) actually writes only a dirty block; a
            // subsequent coherent Get still observes intervening writes.
            const Addr line = piece.paddr & ~Addr(system->cacheLineSize()-1);
            auto &pending = probeReads[line];
            pending.emplace_back([this, piece, done, data] {
                readPort.dmaAction(MemCmd::ReadReq, piece.paddr, piece.size,
                                   done, data->data() + piece.offset, 0);
            });
            if (pending.size() == 1)
                readPort.dmaAction(MemCmd::CleanSharedReq, line,
                    system->cacheLineSize(), new EventFunctionWrapper([this, line] {
                        auto reads = std::move(probeReads.at(line));
                        probeReads.erase(line);
                        for (auto &get : reads)
                            get();
                    }, name() + ".probeAck", true), nullptr, 0,
                    Request::CLEAN | Request::DST_POU);
            continue;
        }
        auto &port = !write && readPort.isConnected() ? readPort :
            write && putPort.isConnected() && system->isTimingMode() ? putPort : dmaPort;
        port.dmaAction(cmd, piece.paddr, piece.size, done,
                       data->data() + piece.offset, 0);
    }
    (write ? stats.dmaWriteBytes : stats.dmaReadBytes) += req.size;
}

bool
GemminiRocc::PutPort::sendDmaPacket(PacketPtr pkt)
{
    // Negative lookup and acceptance must be atomic. A NACK is only
    // backpressure: recheck the directory on retry, not at dmaAction.
    const Addr line = pkt->getBlockAddr(cacheLineSize);
    if (!proxyWrites.count(line) &&
        !rocc.params().put_directory->tracksLine(line, pkt->isSecure()))
        return sendTimingReq(pkt);
    // Another cache may own the line (or be acquiring it). Let the
    // coherent proxy acquire it and preserve the untouched bytes.
    ++proxyWrites[line];
    auto *done = new EventFunctionWrapper([this, line, pkt] {
        if (--proxyWrites.at(line) == 0)
            proxyWrites.erase(line);
        pkt->makeResponse();
        handleRespPacket(pkt);
    }, rocc.name() + ".proxyPut", true);
    rocc.dmaPort.dmaAction(MemCmd::WriteReq, pkt->getAddr(), pkt->getSize(),
                           done, pkt->getPtr<uint8_t>(), 0);
    return true;
}

void
GemminiRocc::finishTransfer(uint64_t id, npu::MemoryOp op,
                            std::shared_ptr<std::vector<uint8_t>> data,
                            bool ok)
{
    npu::MemoryResponse response{id, npu::MemoryStatus::Ok, {}};
    if (!ok)
        response.status = npu::MemoryStatus::Error;
    else if (op == npu::MemoryOp::Read)
        response.data = *data;

    device.memory_port().complete(std::move(response));
    device.on_memory_response(curTick());
    wakeIdleHarts();
}

GemminiRocc::GemminiRoccStats::GemminiRoccStats(statistics::Group *parent)
    : statistics::Group(parent),
      ADD_STAT(commands, statistics::units::Count::get(),
               "RoCC commands issued by the cores"),
      ADD_STAT(fences, statistics::units::Count::get(),
               "Fences that waited for the accelerator"),
      ADD_STAT(stalls, statistics::units::Count::get(),
               "RoCC instructions retried because the RS was full"),
      ADD_STAT(stallTicks, statistics::units::Tick::get(),
               "Ticks cores spent parked on RoCC backpressure or rd"),
      ADD_STAT(dmaReadBytes, statistics::units::Byte::get(),
               "Bytes read by accelerator DMA"),
      ADD_STAT(dmaWriteBytes, statistics::units::Byte::get(),
               "Bytes written by accelerator DMA"),
      ADD_STAT(modelFaults, statistics::units::Count::get(),
               "Commands the model could not simulate faithfully"),
      ADD_STAT(fenceWaitTicks, statistics::units::Tick::get(),
               "Ticks cores spent in a fence waiting for the accelerator")
{
}

} // namespace gem5
