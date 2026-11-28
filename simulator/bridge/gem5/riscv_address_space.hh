// SPDX-License-Identifier: BSD-3-Clause
#ifndef __BRIDGE_GEM5_RISCV_ADDRESS_SPACE_HH__
#define __BRIDGE_GEM5_RISCV_ADDRESS_SPACE_HH__

#include "bridge/gem5/address_space.hh"

namespace gem5
{

class ThreadContext;
AddressSpacePtr captureRiscvAddressSpace(ThreadContext *tc);

} // namespace gem5

#endif // __BRIDGE_GEM5_RISCV_ADDRESS_SPACE_HH__
