// SPDX-License-Identifier: BSD-3-Clause
#include "bridge/gem5/npu_bridge.hh"

#include <algorithm>
#include <cstdlib>
#include <string_view>

#include "base/logging.hh"
#include "base/output.hh"
#include "mem/snoop_filter.hh"
#include "npu/profiles/gemmini/GemminiDevice.h"
#include "npu/runtime/DeviceFactory.h"
#include "sim/core.hh"
#include "sim/cur_tick.hh"
#include "sim/sim_exit.hh"
#include "sim/system.hh"

namespace gem5
{

namespace npu = diollama::npu;

namespace
{

std::unique_ptr<npu::Device>
makeDevice(npu::DeviceHost &host, const NpuBridgeParams &p, Tick period)
{
    npu::ProfileConfig config;
    config.precision = p.precision;
    config.dataflow = p.dataflow;
    auto &c = config.geometry;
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
    t.acc_scale_units        = p.acc_scale_units;
    t.config_cycles          = p.config_cycles;
    t.load_commands_in_flight  = p.load_commands_in_flight;
    t.store_commands_in_flight = p.store_commands_in_flight;
    t.ex_in_flight             = p.ex_in_flight;
    t.ex_min_rows              = p.ex_min_rows;
    t.ex_latency_cycles        = p.ex_latency_cycles;
    if (p.mesh_output_delay < -1)
        fatal("%s: mesh_output_delay must be -1 or nonnegative", p.name);
    t.mesh_hop_cycles = p.mesh_hop_cycles;
    t.mesh_output_delay = static_cast<uint32_t>(p.mesh_output_delay);
    try {
        return npu::DeviceFactory::instance().create(
            p.npu_profile, npu::HostInterface::RoCC, host, config, t);
    } catch (const std::invalid_argument &e) {
        fatal("%s: invalid %s configuration: %s", p.name,
              p.npu_profile == "gemmini" ? "Gemmini" : p.npu_profile, e.what());
    }
}

} // anonymous namespace

NpuBridge::NpuBridge(const Params &p)
    : ClockedObject(p), stats(this),
      system(p.system),
      dmaPort(this, p.system),
      readPort(this, p.system),
      putPort(*this, p.system),
      dmaMinResponseCycles(p.dma_min_response_cycles),
      device(makeDevice(*this, p, clockPeriod())),
      stopOnFault(p.stop_on_fault),
      wakeEvent([this] {
                    wakeTicks.erase(wakeTicks.begin(),
                                    wakeTicks.upper_bound(curTick()));
                    device->run_until(curTick());
                    if (!wakeTicks.empty() && !wakeEvent.scheduled())
                        schedule(wakeEvent, *wakeTicks.begin());
                    syncCounters();
                    onDeviceProgress();
                }, name() + ".wake")
{
    stats.dataflowOverrides.functor(
        [this] { return double(device->diagnostic("ignored_dataflow_requests")); });
}

Port &
NpuBridge::getPort(const std::string &if_name, PortID idx)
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
NpuBridge::init()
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
            traceFile, double(sim_clock::as_int::us),
            params().trace_dma_requests);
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
        device->set_trace(&traceSinks);
    if (const char *flag = std::getenv("DIOLLAMA_NPU_COUNTS");
        flag && std::string_view(flag) == "1") {
        commandCounts.emplace();
        registerExitCallback([this] {
            std::ofstream out(simout.resolve("npu_commands.json"));
            out << '{';
            const char *separator = "";
            for (size_t i = 0; i < commandCounts->size(); ++i) {
                if (const auto count = (*commandCounts)[i]) {
                    out << separator << '"' << i << "\":" << count;
                    separator = ",";
                }
            }
            out << "}\n";
            out.close();
            fatal_if(!out, "%s: cannot write npu_commands.json", name());
        });
    }
}

void
NpuBridge::preDumpStats()
{
    ClockedObject::preDumpStats();
    syncCounters();
}

void
NpuBridge::syncCounters()
{
    const auto totals = device->work_totals();
    const auto &rows = totals.rows;
    stats.macs += totals.macs - synced.macs;
    stats.spadReadRows += rows.spad_reads - synced.rows.spad_reads;
    stats.spadWriteRows += rows.spad_writes - synced.rows.spad_writes;
    stats.accReadRows += rows.acc_reads - synced.rows.acc_reads;
    stats.accWriteRows += rows.acc_writes - synced.rows.acc_writes;
    synced = totals;
}

void
NpuBridge::markTraceUnfinished(const std::string &at)
{
    if (!tracer)
        return;
    auto others = queuedCommands();
    for (const auto &command : device->unfinished_commands())
        others.push_back(command);
    tracer->mark_unfinished(curTick(), at.c_str(), others);
}

std::vector<uint64_t>
NpuBridge::queuedCommandIds() const
{
    std::vector<uint64_t> ids;
    for (const auto &command : queuedCommands())
        ids.push_back(command.command_id);
    return ids;
}

npu::Accept
NpuBridge::submit(const npu::RawCommand &command, const AddressSpacePtr &space)
{
    spaces[command.hart_id] = space;
    const auto accept = device->try_accept(command, curTick());
    // A stalled post is retried here; commands expanded by loops never pass here.
    if (commandCounts && accept == npu::Accept::Accepted)
        ++(*commandCounts)[command.funct7()];
    syncCounters();
    return accept;
}

void
NpuBridge::traceWait(uint32_t issuer, const char *reason, Tick since)
{
    if (tracer)
        tracer->hart_wait(issuer, reason, since, curTick());
}

/* ---- DeviceHost --------------------------------------------------------- */

/*
 * Every requested tick is kept: the device does not repeat a wakeup it has
 * already sent, so dropping a later one would leave it waiting forever.
 */
void
NpuBridge::schedule_wakeup(npu::Tick when)
{
    wakeTicks.insert(when);
    if (!wakeEvent.scheduled())
        schedule(wakeEvent, when);
    else if (when < wakeEvent.when())
        reschedule(wakeEvent, when);
}

void
NpuBridge::memory_requests_pending(npu::Tick)
{
    while (auto issued = device->memory_port().take_request())
        startTransfer(std::move(*issued));
}

/* A faulted responding command never answers: release its hart with rd = 0. */
void
NpuBridge::model_fault(npu::Tick now, uint64_t command_id, const char *reason)
{
    response_ready(now, command_id, 0);
    ++stats.modelFaults;
    warn("%s: model fault on command %d: %s", name(), command_id, reason);
    if (stopOnFault)
        exitSimulationLoopClassic("gemmini model fault", 1);
}

/* ---- DMA ------------------------------------------------------------------ */

// Translate all page pieces before issuing any part of this DMA.
void
NpuBridge::startTransfer(npu::IssuedMemoryRequest issued)
{
    const npu::MemoryRequest &req = issued.request;
    const bool write = req.op == npu::MemoryOp::Write;
    auto data = std::make_shared<std::vector<uint8_t>>(
        write ? req.data : std::vector<uint8_t>(req.size));

    auto issuer = spaces.find(req.hart_id);
    panic_if(issuer == spaces.end(), "%s: DMA for unknown issuer %d",
             name(), req.hart_id);
    const auto &space = *issuer->second;

    struct Piece { Addr paddr; uint32_t offset; uint32_t size; };
    std::vector<Piece> pieces;
    const Addr page = space.pageSize;
    for (uint32_t off = 0; off < req.size; ) {
        const Addr vaddr = req.address + off;
        const uint32_t size = std::min<uint64_t>(req.size - off,
                                                 page - vaddr % page);
        auto paddr = space.translate(vaddr, write);
        if (!paddr) {
            warn("%s: DMA to unmapped address %#x", name(), vaddr);
            const uint64_t id = issued.id;
            schedule(new EventFunctionWrapper(
                         [this, id, op = req.op, data] {
                             finishTransfer(id, op, data, false);
                         }, name() + ".dmaFault", true),
                     curTick());
            return;
        }
        pieces.push_back({*paddr, off, size});
        off += size;
    }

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
NpuBridge::PutPort::sendDmaPacket(PacketPtr pkt)
{
    // Negative lookup and acceptance must be atomic. A NACK is only
    // backpressure: recheck the directory on retry, not at dmaAction.
    const Addr line = pkt->getBlockAddr(cacheLineSize);
    if (!proxyWrites.count(line) &&
        !bridge.params().put_directory->tracksLine(line, pkt->isSecure()))
        return sendTimingReq(pkt);
    // Another cache may own the line (or be acquiring it). Let the
    // coherent proxy acquire it and preserve the untouched bytes.
    ++proxyWrites[line];
    auto *done = new EventFunctionWrapper([this, line, pkt] {
        if (--proxyWrites.at(line) == 0)
            proxyWrites.erase(line);
        pkt->makeResponse();
        handleRespPacket(pkt);
    }, bridge.name() + ".proxyPut", true);
    bridge.dmaPort.dmaAction(MemCmd::WriteReq, pkt->getAddr(), pkt->getSize(),
                           done, pkt->getPtr<uint8_t>(), 0);
    return true;
}

void
NpuBridge::finishTransfer(uint64_t id, npu::MemoryOp op,
                            std::shared_ptr<std::vector<uint8_t>> data,
                            bool ok)
{
    npu::MemoryResponse response{id, npu::MemoryStatus::Ok, {}};
    if (!ok)
        response.status = npu::MemoryStatus::Error;
    else if (op == npu::MemoryOp::Read)
        response.data = *data;

    device->memory_port().complete(std::move(response));
    device->on_memory_response(curTick());
    syncCounters();
    onDeviceProgress();
}

NpuBridge::NpuStats::NpuStats(statistics::Group *parent)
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
               "Ticks cores spent in a fence waiting for the accelerator"),
      ADD_STAT(dataflowOverrides, statistics::units::Count::get(),
               "CONFIG_EX dataflow requests overridden by a fixed dataflow"),
      ADD_STAT(macs, statistics::units::Count::get(),
               "Useful multiply-accumulates of the array"),
      ADD_STAT(spadReadRows, statistics::units::Count::get(),
               "Scratchpad row reads"),
      ADD_STAT(spadWriteRows, statistics::units::Count::get(),
               "Scratchpad row writes"),
      ADD_STAT(accReadRows, statistics::units::Count::get(),
               "Accumulator row reads"),
      ADD_STAT(accWriteRows, statistics::units::Count::get(),
               "Accumulator row writes")
{
}

} // namespace gem5
