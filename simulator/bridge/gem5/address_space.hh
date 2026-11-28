// SPDX-License-Identifier: BSD-3-Clause
#ifndef __BRIDGE_GEM5_ADDRESS_SPACE_HH__
#define __BRIDGE_GEM5_ADDRESS_SPACE_HH__

#include <memory>
#include <optional>

#include "base/types.hh"

namespace gem5
{

class Process;

// DMA must split before crossing a translation boundary.
class AddressSpace
{
  public:
    const Addr pageSize;
    explicit AddressSpace(Addr page) : pageSize(page) {}
    virtual ~AddressSpace() = default;
    virtual std::optional<Addr> translate(Addr va, bool write) const = 0;
};

using AddressSpacePtr = std::shared_ptr<const AddressSpace>;

class PhysicalAddressSpace : public AddressSpace
{
  public:
    using AddressSpace::AddressSpace;
    std::optional<Addr> translate(Addr va, bool) const override { return va; }
};

class ProcessAddressSpace : public AddressSpace
{
  public:
    ProcessAddressSpace(Process &process, Addr addressMask);
    std::optional<Addr> translate(Addr va, bool write) const override;
  private:
    Process &process;
    const Addr addressMask;
};

} // namespace gem5

#endif // __BRIDGE_GEM5_ADDRESS_SPACE_HH__
