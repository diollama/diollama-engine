// SPDX-License-Identifier: BSD-3-Clause
#ifndef __BRIDGE_GEM5_NPU_BRIDGE_HH__
#define __BRIDGE_GEM5_NPU_BRIDGE_HH__

#include <cstdint>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <unordered_map>
#include <vector>

#include "base/statistics.hh"
#include "bridge/gem5/address_space.hh"
#include "dev/dma_device.hh"
#include "npu/ChromeTrace.h"
#include "npu/Device.h"
#include "npu/TogsimTrace.h"
#include "npu/gemmini/GemminiDevice.h"
#include "params/NpuBridge.hh"
#include "sim/clocked_object.hh"
#include "sim/eventq.hh"

namespace gem5
{

class NpuBridge : public ClockedObject, public socmulator::npu::DeviceHost
{
  public:
    PARAMS(NpuBridge);
    explicit NpuBridge(const Params &p);
    Port &getPort(const std::string &if_name,
                  PortID idx = InvalidPortID) override;
    void init() override;

  protected:
    socmulator::npu::Accept submit(const socmulator::npu::RawCommand &command,
                                   const AddressSpacePtr &space);
    bool deviceBusy() const { return !device.quiescent(); }
    virtual void onDeviceProgress() = 0;
    void traceWait(uint32_t issuer, const char *reason, Tick since);

    struct NpuStats : public statistics::Group
    {
        NpuStats(statistics::Group *parent);

        statistics::Scalar commands;
        statistics::Scalar fences;
        statistics::Scalar stalls;
        statistics::Scalar stallTicks;
        statistics::Scalar dmaReadBytes;
        statistics::Scalar dmaWriteBytes;
        statistics::Scalar modelFaults;
        statistics::Scalar fenceWaitTicks;
        statistics::Value dataflowOverrides;
    } stats;

  private:
    void schedule_wakeup(socmulator::npu::Tick when) override;
    void memory_requests_pending(socmulator::npu::Tick now) override;
    void model_fault(socmulator::npu::Tick now, uint64_t command_id,
                     const char *reason) override;
    void startTransfer(socmulator::npu::IssuedMemoryRequest issued);
    void finishTransfer(uint64_t id, socmulator::npu::MemoryOp op,
                        std::shared_ptr<std::vector<uint8_t>> data, bool ok);

    // As before, DMA uses the last address space submitted by this issuer.
    // This assumes one process owns the accelerator while work is in flight.
    std::unordered_map<uint32_t, AddressSpacePtr> spaces;
    System *system;
    DmaPort dmaPort;
    DmaPort readPort;
    // Gets queued behind the same full-line probe response.
    std::unordered_map<Addr, std::vector<std::function<void()>>> probeReads;
    class PutPort : public DmaPort
    {
        NpuBridge &bridge;
        std::unordered_map<Addr, unsigned> proxyWrites;
        bool sendDmaPacket(PacketPtr pkt) override;
      public:
        PutPort(NpuBridge &owner, System *sys)
            : DmaPort(&owner, sys), bridge(owner) {}
    } putPort;
    const unsigned dmaMinResponseCycles;
    socmulator::npu::gemmini::GemminiDevice device;
    bool stopOnFault;

    std::ofstream traceFile;
    std::ofstream togsimFile;
    std::unique_ptr<socmulator::npu::ChromeTraceWriter> tracer;
    std::unique_ptr<socmulator::npu::TogsimTraceWriter> togsimTracer;
    socmulator::npu::TraceFanout traceSinks;

    std::set<Tick> wakeTicks;
    EventFunctionWrapper wakeEvent;
};

} // namespace gem5

#endif // __BRIDGE_GEM5_NPU_BRIDGE_HH__
