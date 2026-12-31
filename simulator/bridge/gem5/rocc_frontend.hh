// SPDX-License-Identifier: BSD-3-Clause
#ifndef __BRIDGE_GEM5_ROCC_FRONTEND_HH__
#define __BRIDGE_GEM5_ROCC_FRONTEND_HH__

#include <deque>

#include "arch/riscv/rocc.hh"
#include "bridge/gem5/npu_bridge.hh"
#include "params/GemminiRocc.hh"

namespace gem5
{

// Device state is not serialized; checkpoint before the first command.
class RoccFrontend : public NpuBridge, public RiscvISA::RoccAccelerator
{
  public:
    explicit RoccFrontend(const GemminiRoccParams &p);
    DrainState drain() override;
    void serialize(CheckpointOut &cp) const override;
    void unserialize(CheckpointIn &cp) override;
    std::optional<uint64_t> issue(ThreadContext *tc, uint32_t inst,
                                  uint64_t rs1, uint64_t rs2) override;
    void parkUntilReady(ThreadContext *tc) override;
    bool busy() const override;
    bool fenceBlocked(ThreadContext *tc) override;
    void observeFenceWait(ThreadContext *tc) override;
    void suspendUntilIdle(ThreadContext *tc) override;
    bool attachedTo(ThreadContext *tc) const override;

  private:
    const ContextID hostContext;
    void command_unstalled(diollama::npu::Tick now) override;
    void response_ready(diollama::npu::Tick now, uint64_t command_id,
                        uint64_t value) override;
    void wakeWaiters();
    void dispatchPosted();
    void notifySpace();
    bool idle() const;
    void signalIfDrained();
    void onDeviceProgress() override;
    std::vector<diollama::npu::UnfinishedCommand> queuedCommands() const override;

    /* A hart whose last RoCC instruction must run again. */
    struct Waiter
    {
        ThreadContext          *tc = nullptr;
        bool                    response = false;  /* else: RS was full */
        uint64_t                commandId = 0;
        std::optional<uint64_t> value = std::nullopt; /* rd, once ready */
        bool                    ready = false;
        bool                    parked = false;
        Tick                    since = 0;
    };
    std::unordered_map<uint32_t, Waiter> waiters;   /* by hart */
    uint64_t nextCommandId = 1;
    struct Posted
    {
        diollama::npu::RawCommand command;
        AddressSpacePtr space;
    };
    std::deque<Posted> posted;
    EventFunctionWrapper dispatchEvent;
    std::vector<std::pair<ThreadContext *, Tick>> fenced;   /* hart, since */
    std::unordered_map<ThreadContext *, Tick> interlocked;
    // Only hostContext can wait. A checkpoint may replace its C++ object.
    Tick fenceReady = 0;
    const Cycles fenceRelease;

    EventFunctionWrapper waitersEvent;
};

} // namespace gem5

#endif // __BRIDGE_GEM5_ROCC_FRONTEND_HH__
