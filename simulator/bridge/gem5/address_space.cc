// SPDX-License-Identifier: BSD-3-Clause
#include "bridge/gem5/address_space.hh"

#include "mem/page_table.hh"
#include "sim/process.hh"

namespace gem5
{

ProcessAddressSpace::ProcessAddressSpace(Process &p, Addr mask)
    : AddressSpace(p.pTable->pageSize()), process(p), addressMask(mask)
{}

std::optional<Addr>
ProcessAddressSpace::translate(Addr va, bool) const
{
    Addr pa;
    va &= addressMask;
    if (process.pTable->translate(va, pa) ||
        (process.fixupFault(va) && process.pTable->translate(va, pa)))
        return pa;
    return std::nullopt;
}

} // namespace gem5
