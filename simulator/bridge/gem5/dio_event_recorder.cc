/*
 * Copyright (c) 2026 Ajou University AISA Lab
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are
 * met: redistributions of source code must retain the above copyright
 * notice, this list of conditions and the following disclaimer;
 * redistributions in binary form must reproduce the above copyright
 * notice, this list of conditions and the following disclaimer in the
 * documentation and/or other materials provided with the distribution;
 * neither the name of the copyright holders nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 * OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 * SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 * LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "bridge/gem5/dio_event_recorder.hh"

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <string_view>

#include "base/bitfield.hh"
#include "base/output.hh"
#include "base/stats/info.hh"
#include "base/trace.hh"
#include "bridge/gem5/npu_bridge.hh"
#include "cpu/base.hh"
#include "cpu/thread_context.hh"
#include "debug/DioEvents.hh"
#include "mem/se_translating_port_proxy.hh"
#include "params/DioEventRecorder.hh"
#include "sim/cur_tick.hh"
#include "sim/full_system.hh"
#include "sim/sim_exit.hh"
#include "sim/system.hh"

namespace gem5
{

namespace
{

enum Tag
{
    Version, RoiBegin, RoiEnd, SpanBegin, SpanEnd, Step, Layer, Metric, Mark
};

constexpr std::array<const char *, 9> Kinds = {
    "version", "roi_begin", "roi_end", "span_begin", "span_end", "step",
    "layer", "metric", "mark"
};
constexpr std::array<std::string_view, 9> FixedNames = {
    "dio.version", "dio.roi", "dio.roi", "", "", "dio.step", "dio.layer",
    "", ""
};
constexpr int StepMarker = -2;
constexpr std::string_view CounterPrefix = "dio.counter.";

// A configured counter row name: one [a-z][a-z0-9_]* segment, the row name at most 63 bytes.
bool
validCounterName(const std::string &name)
{
    if (name.empty() || name.size() > 63 - CounterPrefix.size() ||
        name[0] < 'a' || name[0] > 'z') {
        return false;
    }
    for (const char c : name) {
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_'))
            return false;
    }
    return true;
}

std::optional<std::string_view>
readName(ThreadContext *tc, Addr va, std::array<char, 64> &buf)
{
    if (FullSystem || !va)
        return std::nullopt;
    SETranslatingPortProxy proxy(tc, SETranslatingPortProxy::Never);
    bool component_start = true;
    for (size_t i = 0; i < buf.size(); ++i) {
        if (va > std::numeric_limits<Addr>::max() - i ||
            !proxy.tryReadBlob(va + i, &buf[i], 1)) {
            return std::nullopt;
        }
        const char c = buf[i];
        if (c == '\0') {
            if (!component_start)
                return std::string_view(buf.data(), i);
            break;
        }
        const bool letter = c >= 'a' && c <= 'z';
        if (component_start ? !letter :
            !(letter || (c >= '0' && c <= '9') || c == '_' || c == '.')) {
            break;
        }
        component_start = c == '.';
    }
    return std::nullopt;
}

} // anonymous namespace

DioEventRecorder::DioEventRecorder(const Params &p)
    : SimObject(p), system(p.system), wiredHart(p.wired_hart), npu(p.npu),
      sdkVersion(p.sdk_version), switchStep(p.switch_step),
      switchLayer(p.switch_layer), exitStep(p.exit_step),
      exitLayer(p.exit_layer), unitDepth(p.unit_depth),
      detailedUnits(p.detailed_units.begin(), p.detailed_units.end()),
      currentStep(p.initial_step),
      recordCounters(p.record_counters),
      recordCounterGroups(p.record_counters && p.record_counter_groups),
      counterStats(p.counter_stats), counterNames(p.counter_names),
      cpuDetailed(p.initial_detailed),
      handoffEvent([this] { closeHandoff(); }, name() + ".handoff", false,
                   Event::Minimum_Pri),
      dumpUnits(p.dump_units), dumpStep(p.dump_step),
      dumpRoiEnd(p.dump_roi_end),
      recordStates(p.record_states), samplePeriod(p.sample_period),
      sampleEvent([this] {
          sample();
          schedule(sampleEvent, curTick() + samplePeriod);
      }, name() + ".sample", false, Event::Progress_Event_Pri), stats(this)
{
    fatal_if(counterStats.size() != counterNames.size(),
             "%s: counter_stats has %d entries, counter_names %d", name(),
             counterStats.size(), counterNames.size());
    for (const auto &counter : counterNames) {
        fatal_if(!validCounterName(counter),
                 "%s: counter name '%s' must match [a-z][a-z0-9_]* and fit "
                 "a 63-byte row name", name(), counter);
    }
}

DioEventRecorder::~DioEventRecorder()
{
    if (sampleEvent.scheduled())
        deschedule(sampleEvent);
    if (handoffEvent.scheduled())
        deschedule(handoffEvent);
    RiscvISA::registerDioEventSink(system, nullptr);
}

void
DioEventRecorder::init()
{
    SimObject::init();
    out.open(simout.resolve(params().file));
    fatal_if(!out, "%s: cannot open event file %s", name(), params().file);
    out << "tick\thart\tkind\tname\tvalue\n";
    RiscvISA::registerDioEventSink(system, this);
    registerExitCallback([this] { finishGroup(); flush(); });
}

void
DioEventRecorder::flush()
{
    out.flush();
    fatal_if(!out, "%s: cannot write event file %s", name(), params().file);
}

DrainState
DioEventRecorder::drain()
{
    flush();
    return DrainState::Drained;
}

DioEventRecorder::EventStats::EventStats(statistics::Group *parent)
    : statistics::Group(parent),
      ADD_STAT(events, statistics::units::Count::get(), "Valid DIO events"),
      ADD_STAT(badEvents, statistics::units::Count::get(),
               "Malformed DIO events"),
      ADD_STAT(badCounterStats, statistics::units::Count::get(),
               "Counter rows skipped because their stat is not a scalar")
{
}

void
DioEventRecorder::badEvent(ThreadContext *tc, const char *reason)
{
    ++stats.badEvents;
    DPRINTF(DioEvents, "hart %u: dropping DIO event: %s\n",
            tc->contextId(), reason);
}

void
DioEventRecorder::advanceGroup(Tick tick)
{
    if (!groupKind.empty() && tick != groupTick)
        finishGroup();
}

void
DioEventRecorder::finishGroup()
{
    if (groupKind.empty())
        return;
    // The index witnesses the manifest even when the group has no payload.
    for (const char *row : {"group_index", "group"}) {
        out << groupTick << '\t' << wiredHart << "\tcounter\t" << CounterPrefix
            << row << '\t' << groupSeq << "\trecorder\t" << groupKind;
        if (std::string_view(row) == "group")
            out << '\t' << groupMembers;
        out << '\n';
    }
    ++groupSeq;
    groupKind.clear();
    groupMembers.clear();
}

void
DioEventRecorder::writeCounter(Tick tick, ContextID hart,
                               const std::string &name, uint64_t value)
{
    out << tick << '\t' << hart << "\tcounter\t" << CounterPrefix
        << name << '\t' << value;
    if (recordCounterGroups) {
        out << "\trecorder";
        if (!groupMembers.empty())
            groupMembers += ',';
        groupMembers += name + '@' + std::to_string(hart);
    }
    out << '\n';
}

void
DioEventRecorder::snapshotCounters(Tick tick, const char *kind,
                                   const std::vector<BaseCPU *> *cpus)
{
    if (!recordCounters)
        return;

    if (recordCounterGroups) {
        advanceGroup(tick);
        groupTick = tick;
        if (groupKind.empty() || std::string_view(kind) == "exit")
            groupKind = kind;
    }
    auto write = [&](ContextID hart, const char *stat, Counter value) {
        writeCounter(tick, hart, stat, value);
    };
    size_t thread = 0;
    for (auto *tc : system->threads) {
        const auto *cpu = cpus ? (*cpus)[thread++] : tc->getCpuPtr();
        write(tc->contextId(), "cycles", cpu->baseStats.numCycles.value());
        write(tc->contextId(), "insts", cpu->totalInsts());
    }
    if (const auto *commands = dynamic_cast<const statistics::ScalarInfo *>(
            system->resolveStat("gemmini.commands"))) {
        write(wiredHart, "gemmini_commands", commands->value());
    }
    for (size_t i = 0; i < counterStats.size(); ++i) {
        const auto *stat = dynamic_cast<const statistics::ScalarInfo *>(
            system->resolveStat(counterStats[i]));
        if (!stat) {
            ++stats.badCounterStats;
            continue;
        }
        // Rounded down (DRAM energy is fractional pJ). A DRAM rank's totalEnergy
        // advances only at DRAMPower updates (refresh start, stats dump,
        // power-state change), so here it lags by the energy since the last
        // such update; that lag has no hard bound.
        writeCounter(tick, wiredHart, counterNames[i],
                     uint64_t(std::floor(stat->result())));
    }
    write(wiredHart, "detailed", cpuDetailed ? 1 : 0);
}

void
DioEventRecorder::writeControl(const char *control, uint64_t value)
{
    if (!recordCounters)
        return;

    const auto tick = curTick();
    if (recordCounterGroups) {
        advanceGroup(tick);
        groupTick = tick;
        if (groupKind.empty() || std::string_view(control).substr(0, 6) == "close_")
            groupKind = control;
    }
    writeCounter(tick, wiredHart, control, value);
}

void
DioEventRecorder::markHandoff()
{
    resetInHandoff = false;
    writeControl("handoff", ++handoffs);
}

void
DioEventRecorder::markClose(const std::string &kind)
{
    fatal_if(kind != "step" && kind != "layer",
             "%s: close kind must be step or layer, not '%s'", name(), kind);
    writeControl(("close_" + kind).c_str(), cutTick);
}

void
DioEventRecorder::markEpoch()
{
    resetInHandoff = true;
    writeControl("epoch", ++epochs);
}

void
DioEventRecorder::markCpuEpoch()
{
    writeControl("epoch_cpu", ++cpuEpochs);
}

void
DioEventRecorder::snapshotCountersNow()
{
    snapshotCounters(curTick(), "handoff");
}

void
DioEventRecorder::rememberCpus()
{
    rememberedCpus.clear();
    for (auto *tc : system->threads)
        rememberedCpus.push_back(tc->getCpuPtr());
}

void
DioEventRecorder::snapshotRememberedCpus()
{
    fatal_if(rememberedCpus.size() != system->threads.size(),
             "%s: snapshot of remembered CPUs before rememberCpus", name());
    snapshotCounters(curTick(), "handoff", &rememberedCpus);
}

void
DioEventRecorder::setDetailed(bool timed)
{
    cpuDetailed = timed;
}

void
DioEventRecorder::deferHandoffClose(bool new_detailed)
{
    fatal_if(handoffEvent.scheduled(), "%s: handoff already pending", name());
    newDetailed = new_detailed;
    // Minimum priority: after the drained objects resume, before any CPU
    // tick of this tick. It only writes rows.
    schedule(handoffEvent, curTick());
}

/*
 * The switched-out CPUs' final counts, the epoch (epoch_cpu after a stats
 * reset, whose own epoch is already written), the new detail flag and the
 * post-switch snapshot.
 */
void
DioEventRecorder::closeHandoff()
{
    snapshotRememberedCpus();
    if (resetInHandoff)
        markCpuEpoch();
    else
        markEpoch();
    cpuDetailed = newDetailed;
    snapshotCounters(curTick(), "handoff");
    flush();
    if (dumpUnits)
        exitSimulationLoopClassicNow("dio_dump");
}

double
DioEventRecorder::readStat(const std::string &path) const
{
    const auto *stat = dynamic_cast<const statistics::ScalarInfo *>(
        system->resolveStat(path));
    fatal_if(!stat, "%s: no scalar stat %s", name(), path);
    return stat->result();
}

void
DioEventRecorder::HartSample::account(Tick tick)
{
    if (active)
        activeTicks += tick - lastChange;
    lastChange = tick;
}

void
DioEventRecorder::writeState(const HartSample &hart)
{
    advanceGroup(curTick());
    out << curTick() << '\t' << hart.hart << "\tstate\tdio.state."
        << (hart.active ? "run" : "idle") << "\t0\n";
}

void
DioEventRecorder::startActivity(bool restoredRoi, bool allowSamples)
{
    const bool collectSamples = allowSamples && samplePeriod;
    if ((!recordStates && !collectSamples) || (!inRoi && !restoredRoi) ||
        !sampledHarts.empty())
        return;

    sampling = collectSamples;
    sampleBegin = curTick();
    // This SE runner uses one thread context per CPU. Sleeping is gem5's
    // CPU suspend/wake probe, not an inference from low IPC or guest spans.
    sampledHarts.reserve(system->threads.size());
    for (auto *tc : system->threads) {
        auto *cpu = tc->getCpuPtr();
        auto &hart = sampledHarts.emplace_back(HartSample{
            tc->contextId(), cpu, sampling ? cpu->totalInsts() : 0, 0, sampleBegin,
            tc->status() == ThreadContext::Active, nullptr
        });
        hart.listener = cpu->getProbeManager()->connect<ProbeListenerArgFunc<bool>>(
            "Sleeping", [this, &hart](const bool &sleeping) {
                if (hart.active == !sleeping)
                    return;
                if (sampling)
                    hart.account(curTick());
                hart.active = !sleeping;
                if (recordStates)
                    writeState(hart);
            });
        if (recordStates)
            writeState(hart);
    }
    if (sampling)
        schedule(sampleEvent, sampleBegin + samplePeriod);
}

std::vector<int>
DioEventRecorder::busyHarts() const
{
    std::vector<int> harts;
    for (auto *tc : system->threads)
        if (tc->status() != ThreadContext::Halted)
            harts.push_back(tc->contextId());
    return harts;
}

void
DioEventRecorder::sample()
{
    const Tick end = curTick();
    if (end == sampleBegin)
        return;
    advanceGroup(end);
    out << end << "\t0\tsample\tdio.sample.duration_ticks\t"
        << end - sampleBegin << '\n';
    for (auto &hart : sampledHarts) {
        hart.account(end);
        const auto insts = hart.cpu->totalInsts();
        out << end << '\t' << hart.hart << "\tsample\tdio.sample.insts\t"
            << insts - hart.insts << '\n'
            << end << '\t' << hart.hart
            << "\tsample\tdio.sample.active_ticks\t" << hart.activeTicks << '\n';
        hart.insts = insts;
        hart.activeTicks = 0;
    }
    sampleBegin = end;
}

void
DioEventRecorder::stopActivity()
{
    if (sampledHarts.empty())
        return;
    if (sampleEvent.scheduled()) {
        deschedule(sampleEvent);
        sample();
    }
    sampledHarts.clear();
    flush();
}

void
DioEventRecorder::event(ThreadContext *tc, uint64_t name_va, uint64_t word)
{
    const auto tag = bits(word, 63, 60);
    const auto payload = bits(word, 59, 0);
    if (tag >= Kinds.size())
        return badEvent(tc, "reserved tag");
    if (tag == Version || tag == Step || tag == Layer) {
        if (payload > std::numeric_limits<uint32_t>::max())
            return badEvent(tc, "payload exceeds 32 bits");
        if (tag == Version && sdkVersion && payload != sdkVersion)
            return badEvent(tc, "version differs from ELF declaration");
    } else if (tag != Metric && payload != 0) {
        return badEvent(tc, "nonzero reserved payload");
    }

    std::array<char, 64> buf;
    const auto guest_name = readName(tc, name_va, buf);
    if (!guest_name)
        return badEvent(tc, "unreadable or invalid name");
    const auto fixed = FixedNames[tag];
    // Spans may use the protocol's structure names (dio.part.*, dio.node.*); every other dio name is reserved.
    const bool part = guest_name->rfind("dio.part.", 0) == 0;
    const bool structure = (tag == SpanBegin || tag == SpanEnd) &&
                           (part || guest_name->rfind("dio.node.", 0) == 0);
    if (fixed.empty() ? (!structure && (*guest_name == "dio" ||
                                        guest_name->substr(0, 4) == "dio.")) :
                        *guest_name != fixed) {
        return badEvent(tc, "incorrect built-in or reserved name");
    }

    const auto &event_name = *names.emplace(*guest_name).first;
    const auto hart = tc->contextId();
    const char *unit_switch = nullptr;
    // If restored inside an ROI, its prior stack is not in this shard.
    // Leave unmatched endpoints for the segment reader to reconcile.
    if (tag == RoiBegin) {
        inRoi = true;
    } else if (tag == SpanBegin) {
        spans[hart].push_back(&event_name);
        if (inUnitLayer && hart == 0 && spans[hart].size() == unitDepth &&
            !detailed && detailedUnits.count(unitOrdinal)) {
            detailed = true;
            unit_switch = "dio_unit_on";
        }
    } else if (tag == SpanEnd) {
        auto &stack = spans[hart];
        if (!stack.empty()) {
            if (stack.back() != &event_name)
                return badEvent(tc, "span end does not match open span");
            if (inUnitLayer && hart == 0 && stack.size() == unitDepth) {
                ++unitOrdinal;
                if (detailed && !detailedUnits.count(unitOrdinal)) {
                    detailed = false;
                    unit_switch = "dio_unit_off";
                }
            }
            stack.pop_back();
        } else if (inRoi) {
            return badEvent(tc, "span end without matching begin");
        }
    } else if (tag == RoiEnd) {
        for (const auto &entry : spans) {
            if (!entry.second.empty())
                return badEvent(tc, "ROI end with open spans");
        }
        stopActivity();
        inRoi = false;
        spans.clear();
    }

    const auto tick = curTick();
    advanceGroup(tick);
    if (tag == RoiEnd) {
        snapshotCounters(tick, "exit");
        // Commands still in flight cross the ROI end: their slices are not all ROI work.
        if (npu)
            npu->markTraceUnfinished("roi_end");
    }
    const int64_t value = tag == Metric ? sext<60>(payload) : payload;
    out << tick << '\t' << hart << '\t' << Kinds[tag] << '\t'
        << event_name << '\t' << value << '\n';
    // Layer and part markers have no inRoi gate: restored shards never see RoiBegin.
    const bool part_edge = structure && part && hart == 0;
    if (tag == RoiBegin || tag == Step || (tag == Layer && hart == 0) || part_edge)
        snapshotCounters(tick, tag == RoiBegin ? "roi_begin" :
                         tag == Step ? "close_step" :
                         tag == Layer ? "layer_begin" :
                         tag == SpanBegin ? "part_begin" : "part_close");
    if (tag == RoiBegin)
        startActivity(false, true);
    ++stats.events;

    // QA only: let the runner dump stats at this marker before any CPU tick.
    const bool dump_marker = dumpStep >= 0 && hart == 0 &&
        (tag == Step ? value == dumpStep || value == int64_t(dumpStep) + 1 :
         (tag == Layer || part_edge) && currentStep == dumpStep);
    if (dump_marker || (dumpRoiEnd && tag == RoiEnd)) {
        flush();
        exitSimulationLoopClassicNow("dio_dump");
    }

    if (unit_switch) {
        flush();
        exitSimLoop(unit_switch);
        return;
    }
    if (hart != 0 || (tag != Step && tag != Layer))
        return;
    if (tag == Step)
        currentStep = value;
    const int64_t layer = tag == Step ? StepMarker : value;
    const bool switch_marker = switchStep >= 0 && currentStep == switchStep && layer == switchLayer;
    inUnitLayer = unitDepth && switch_marker;
    unitOrdinal = 0;
    // If both controls name this marker, stopping takes precedence.
    if (exitStep >= 0 && currentStep == exitStep && layer == exitLayer) {
        cutTick = tick;
        flush();
        exitSimLoop("dio_exit");
    } else if (switch_marker && !unitDepth) {
        cutTick = tick;
        flush();
        exitSimLoop("dio_switch");
    }
}

} // namespace gem5
