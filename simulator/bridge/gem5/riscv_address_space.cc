// SPDX-License-Identifier: BSD-3-Clause
#include "bridge/gem5/riscv_address_space.hh"

#include "arch/generic/mmu.hh"
#include "arch/riscv/isa.hh"
#include "arch/riscv/page_size.hh"
#include "arch/riscv/regs/misc.hh"
#include "cpu/thread_context.hh"
#include "sim/full_system.hh"

namespace gem5
{
namespace
{
using namespace RiscvISA;

class HartAddressSpace : public AddressSpace
{
    ThreadContext *tc;
    const RegVal satp, prv;

  public:
    HartAddressSpace(ThreadContext *tc, RegVal satp, RegVal prv)
        : AddressSpace(PageBytes), tc(tc), satp(satp), prv(prv) {}

    std::optional<Addr> translate(Addr va, bool write) const override
    {
        // Only the synchronous walker may see this view. Writing through
        // ThreadContext here would also request an architectural squash on O3.
        auto *isa = tc->getIsaPtr();
        auto savedSatp = isa->readMiscRegNoEffect(MISCREG_SATP);
        auto savedPrv = isa->readMiscRegNoEffect(MISCREG_PRV);
        auto status = isa->readMiscRegNoEffect(MISCREG_STATUS);
        isa->setMiscRegNoEffect(MISCREG_SATP, satp);
        isa->setMiscRegNoEffect(MISCREG_PRV, prv);
        isa->setMiscRegNoEffect(MISCREG_STATUS, status & ~STATUS_MPRV_MASK);
        auto req = std::make_shared<Request>(va, 1, 0,
            Request::funcRequestorId, 0, tc->contextId());
        auto fault = tc->getMMUPtr()->translateFunctional(req, tc,
            write ? BaseMMU::Write : BaseMMU::Read);
        isa->setMiscRegNoEffect(MISCREG_SATP, savedSatp);
        isa->setMiscRegNoEffect(MISCREG_PRV, savedPrv);
        isa->setMiscRegNoEffect(MISCREG_STATUS, status);
        if (fault != NoFault)
            return std::nullopt;
        return req->getPaddr();
    }
};
} // anonymous namespace

AddressSpacePtr
captureRiscvAddressSpace(ThreadContext *tc)
{
    using namespace RiscvISA;
    const bool rv32 = static_cast<ISA *>(tc->getIsaPtr())->rvType() == RV32;
    if (!FullSystem)
        return std::make_shared<ProcessAddressSpace>(*tc->getProcessPtr(),
            rv32 ? Addr(UINT32_MAX) : MaxAddr);
    const auto prv = tc->readMiscRegNoEffect(MISCREG_PRV);
    if (!rv32 && prv == PRV_M) {
        static auto physical = std::make_shared<PhysicalAddressSpace>(PageBytes);
        return physical;
    }
    return std::make_shared<HartAddressSpace>(tc,
        tc->readMiscRegNoEffect(MISCREG_SATP), prv);
}

} // namespace gem5
