/*
 * GemminiRocc - socmulator_npu's GemminiDevice as a RoCC accelerator.
 *
 * This object is the DeviceHost of one GemminiDevice inside gem5:
 *
 *   commands  RoCC instructions arrive from RiscvISA::roccIssue() at
 *             execute time and are offered in program order; a Stall keeps
 *             them in a host-side FIFO until command_unstalled()
 *   time      gem5 ticks are the device's ticks; wakeups become gem5 events
 *   memory    DMA addresses are process virtual addresses (Gemmini
 *             semantics); they are translated page by page through the SE
 *             page table of the issuing hart and sent through a DmaPort
 *   fence     a fence on a hart suspends it until the device is quiescent
 *
 * Limits of this first version: SE mode only, rd is always 0 (responding
 * commands are faulted by the model), no checkpoint or CPU switching.
 */

#ifndef __BRIDGE_GEM5_GEMMINI_ROCC_HH__
#define __BRIDGE_GEM5_GEMMINI_ROCC_HH__

#include <cstdint>
#include <deque>
#include <fstream>
#include <memory>
#include <set>
#include <unordered_map>
#include <vector>

#include "arch/riscv/rocc.hh"
#include "base/statistics.hh"
#include "dev/dma_device.hh"
#include "npu/ChromeTrace.h"
#include "npu/Device.h"
#include "npu/TogsimTrace.h"
#include "npu/gemmini/GemminiDevice.h"
#include "params/GemminiRocc.hh"
#include "sim/clocked_object.hh"
#include "sim/eventq.hh"

namespace gem5
{

class GemminiRocc : public ClockedObject,
                    public socmulator::npu::DeviceHost,
                    public RiscvISA::RoccAccelerator
{
  public:
    PARAMS(GemminiRocc);
    explicit GemminiRocc(const Params &p);

    Port &getPort(const std::string &if_name,
                  PortID idx = InvalidPortID) override;
    void init() override;

    uint64_t issue(ThreadContext *tc, uint32_t inst,
                   uint64_t rs1, uint64_t rs2) override;
    bool busy() const override;
    void suspendUntilIdle(ThreadContext *tc) override;

    void schedule_wakeup(socmulator::npu::Tick when) override;
    void memory_requests_pending(socmulator::npu::Tick now) override;
    void command_unstalled(socmulator::npu::Tick now) override;
    void response_ready(socmulator::npu::Tick now, uint64_t command_id,
                        uint64_t value) override;
    void model_fault(socmulator::npu::Tick now, uint64_t command_id,
                     const char *reason) override;

  private:
    void offerCommands();
    void startTransfer(socmulator::npu::IssuedMemoryRequest issued);
    void finishTransfer(uint64_t id, socmulator::npu::MemoryOp op,
                        std::shared_ptr<std::vector<uint8_t>> data, bool ok);
    void wakeIdleHarts();

    System *system;
    DmaPort dmaPort;
    socmulator::npu::gemmini::GemminiDevice device;
    bool stopOnFault;

    std::deque<socmulator::npu::RawCommand> pending;
    bool stalled = false;
    uint64_t nextCommandId = 1;
    std::unordered_map<uint32_t, ThreadContext *> harts;
    std::vector<std::pair<ThreadContext *, Tick>> fenced;   /* hart, since */

    std::ofstream traceFile;
    std::ofstream togsimFile;
    std::unique_ptr<socmulator::npu::ChromeTraceWriter> tracer;
    std::unique_ptr<socmulator::npu::TogsimTraceWriter> togsimTracer;
    socmulator::npu::TraceFanout traceSinks;

    std::set<Tick> wakeTicks;
    EventFunctionWrapper wakeEvent;
    EventFunctionWrapper retryEvent;

    struct GemminiRoccStats : public statistics::Group
    {
        GemminiRoccStats(statistics::Group *parent);

        statistics::Scalar commands;
        statistics::Scalar fences;
        statistics::Scalar dmaReadBytes;
        statistics::Scalar dmaWriteBytes;
        statistics::Scalar modelFaults;
        statistics::Scalar fenceWaitTicks;
    } stats;
};

} // namespace gem5

#endif // __BRIDGE_GEM5_GEMMINI_ROCC_HH__
