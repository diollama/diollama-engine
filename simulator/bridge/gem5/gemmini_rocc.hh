/*
 * GemminiRocc - socmulator_npu's GemminiDevice as a RoCC accelerator.
 *
 * This object is the DeviceHost of one GemminiDevice inside gem5:
 *
 *   commands  RoCC instructions arrive from RiscvISA::roccIssue() at
 *             execute time. Posted commands use the Rocket router FIFO.
 *             Backpressure or a responding command whose rd is not ready parks
 *             the hart through a RoccRetry fault; command_unstalled() /
 *             response_ready() wake it and the instruction runs again
 *   time      gem5 ticks are the device's ticks; wakeups become gem5 events
 *   memory    DMA addresses are process virtual addresses (Gemmini
 *             semantics); they are translated page by page through the SE
 *             page table of the issuing hart and sent through a DmaPort
 *   fence     a fence on a hart suspends it until the device is quiescent
 *
 * Core-side waits use commit-time fault invocation on TimingSimple, Minor,
 * and O3. O3 issues non-speculative commands only from the ROB head.
 *
 * Limits:
 * Drain (CPU switch, checkpoint) completes only while the device is idle
 * and no hart is parked; device state is not serialized, so a checkpoint
 * is only meaningful before the first command.
 */

#ifndef __BRIDGE_GEM5_GEMMINI_ROCC_HH__
#define __BRIDGE_GEM5_GEMMINI_ROCC_HH__

#include <cstdint>
#include <deque>
#include <fstream>
#include <memory>
#include <optional>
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
    DrainState drain() override;

    std::optional<uint64_t> issue(ThreadContext *tc, uint32_t inst,
                                  uint64_t rs1, uint64_t rs2) override;
    void parkUntilReady(ThreadContext *tc) override;
    bool busy() const override;
    void observeFenceWait(ThreadContext *tc) override;
    void suspendUntilIdle(ThreadContext *tc) override;

    void schedule_wakeup(socmulator::npu::Tick when) override;
    void memory_requests_pending(socmulator::npu::Tick now) override;
    void command_unstalled(socmulator::npu::Tick now) override;
    void response_ready(socmulator::npu::Tick now, uint64_t command_id,
                        uint64_t value) override;
    void model_fault(socmulator::npu::Tick now, uint64_t command_id,
                     const char *reason) override;

  private:
    void wakeWaiters();
    void dispatchPosted();
    void notifySpace();
    bool idle() const;
    void signalIfDrained();
    void startTransfer(socmulator::npu::IssuedMemoryRequest issued);
    void finishTransfer(uint64_t id, socmulator::npu::MemoryOp op,
                        std::shared_ptr<std::vector<uint8_t>> data, bool ok);
    void wakeIdleHarts();

    System *system;
    DmaPort dmaPort;
    DmaPort readPort;
    // Gets queued behind the same full-line probe response.
    std::unordered_map<Addr, std::vector<std::function<void()>>> probeReads;
    class PutPort : public DmaPort
    {
        GemminiRocc &rocc;
        std::unordered_map<Addr, unsigned> proxyWrites;
        bool sendDmaPacket(PacketPtr pkt) override;
      public:
        PutPort(GemminiRocc &owner, System *sys)
            : DmaPort(&owner, sys), rocc(owner) {}
    } putPort;
    const unsigned dmaMinResponseCycles;
    socmulator::npu::gemmini::GemminiDevice device;
    bool stopOnFault;

    /* A hart whose last RoCC instruction must run again. */
    struct Waiter
    {
        ThreadContext          *tc = nullptr;
        bool                    response = false;  /* else: RS was full */
        uint64_t                commandId = 0;
        std::optional<uint64_t> value;             /* rd, once ready   */
        bool                    ready = false;
        bool                    parked = false;
        Tick                    since = 0;
    };
    std::unordered_map<uint32_t, Waiter> waiters;   /* by hart */
    uint64_t nextCommandId = 1;
    std::unordered_map<uint32_t, ThreadContext *> harts;
    /* Address space of the last command each hart issued: its satp and
     * privilege mode at issue time, which DMA translation uses instead of
     * whatever the hart runs when the transfer starts. */
    struct Issuer
    {
        RegVal satp = 0;
        RegVal prv  = 0;
    };
    std::unordered_map<uint32_t, Issuer> issuers;
    struct Posted { socmulator::npu::RawCommand command; Issuer issuer; };
    std::deque<Posted> posted;
    EventFunctionWrapper dispatchEvent;
    std::vector<std::pair<ThreadContext *, Tick>> fenced;   /* hart, since */
    std::unordered_map<ThreadContext *, Tick> interlocked;

    std::ofstream traceFile;
    std::ofstream togsimFile;
    std::unique_ptr<socmulator::npu::ChromeTraceWriter> tracer;
    std::unique_ptr<socmulator::npu::TogsimTraceWriter> togsimTracer;
    socmulator::npu::TraceFanout traceSinks;

    std::set<Tick> wakeTicks;
    EventFunctionWrapper wakeEvent;
    EventFunctionWrapper waitersEvent;

    struct GemminiRoccStats : public statistics::Group
    {
        GemminiRoccStats(statistics::Group *parent);

        statistics::Scalar commands;
        statistics::Scalar fences;
        statistics::Scalar stalls;
        statistics::Scalar stallTicks;
        statistics::Scalar dmaReadBytes;
        statistics::Scalar dmaWriteBytes;
        statistics::Scalar modelFaults;
        statistics::Scalar fenceWaitTicks;
    } stats;
};

} // namespace gem5

#endif // __BRIDGE_GEM5_GEMMINI_ROCC_HH__
