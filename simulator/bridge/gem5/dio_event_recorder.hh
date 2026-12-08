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

#ifndef __BRIDGE_GEM5_DIO_EVENT_RECORDER_HH__
#define __BRIDGE_GEM5_DIO_EVENT_RECORDER_HH__

#include <fstream>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "arch/riscv/dio_event.hh"
#include "base/statistics.hh"
#include "sim/eventq.hh"
#include "sim/probe/probe.hh"
#include "sim/sim_object.hh"

namespace gem5
{

struct DioEventRecorderParams;
class BaseCPU;

class DioEventRecorder : public SimObject, public RiscvISA::DioEventSink
{
  public:
    PARAMS(DioEventRecorder);
    explicit DioEventRecorder(const Params &p);
    ~DioEventRecorder() override;
    void init() override;
    DrainState drain() override;
    void event(ThreadContext *tc, uint64_t name_va, uint64_t word) override;
    void stopActivity();
    void startActivity(bool restoredRoi, bool allowSamples);
    // Harts whose context is not halted.
    std::vector<int> busyHarts() const;

  private:
    System *const system;
    const uint32_t wiredHart;
    const uint32_t sdkVersion;
    const int switchStep;
    const int switchLayer;
    const int exitStep;
    const int exitLayer;
    // Unit switching: inside the switch layer, only the coordinator's spans at this depth whose
    // ordinals are listed run on the switch CPU; the rest of the layer stays on the first CPU.
    const unsigned unitDepth;
    const std::set<unsigned> detailedUnits;
    bool inUnitLayer = false;
    bool detailed = false;
    unsigned unitOrdinal = 0;
    int64_t currentStep;
    std::ofstream out;
    std::unordered_set<std::string> names;
    std::unordered_map<ContextID, std::vector<const std::string *>> spans;
    bool inRoi = false;

    struct HartSample
    {
        ContextID hart;
        BaseCPU *cpu;
        Counter insts;
        Tick activeTicks = 0;
        Tick lastChange;
        bool active;
        ProbeListenerPtr<ProbeListenerArgFunc<bool>> listener;

        void account(Tick tick);
    };
    const bool recordStates;
    const Tick samplePeriod;
    bool sampling = false;
    EventFunctionWrapper sampleEvent;
    Tick sampleBegin = 0;
    std::vector<HartSample> sampledHarts;

    struct EventStats : public statistics::Group
    {
        explicit EventStats(statistics::Group *parent);
        statistics::Scalar events;
        statistics::Scalar badEvents;
    } stats;

    void flush();
    void sample();
    void writeState(const HartSample &hart);
    void snapshotCounters(Tick tick);
    void badEvent(ThreadContext *tc, const char *reason);
};

} // namespace gem5

#endif // __BRIDGE_GEM5_DIO_EVENT_RECORDER_HH__
