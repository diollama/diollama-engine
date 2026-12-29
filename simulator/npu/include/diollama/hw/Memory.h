/*
 * Memory.h - local memory ports and main memory from inside a model.
 *
 * A bank port is a runtime::Resource: a memory, a bank and one of its
 * ports, shared or split into read and write sides. A module claims ports
 * at edges relative to its admission (Module::use) and is admitted only
 * when runtime::Reservations grants every claim, so two modules that meet
 * on one port at one edge are serialized the way the Gemmini model does
 * it. Main memory is reached through Device::memory_port(): MemoryClient
 * builds the requests and keeps the ids, the host moves the bytes and the
 * response comes back through Module::on_memory.
 */
#pragma once

#include <cstdint>
#include <optional>
#include <set>
#include <vector>

#include "diollama/hw/Module.h"
#include "npu/runtime/Reservations.h"

namespace diollama::hw
{

using npu::runtime::Access;
using npu::runtime::PortClass;

struct BankPort
{
    uint32_t  memory;
    uint32_t  bank;
    uint32_t  port  = 0;
    PortClass ports = PortClass::Shared;

    npu::runtime::Resource resource() const { return {memory, bank, ports, port}; }
};

/* A claim on @port with @access to @row, @edge edges after admission. */
inline npu::runtime::Reservation use(uint32_t edge, BankPort port, Access access, uint32_t row = 0)
{
    return {edge, port.resource(), access, row};
}

class MemoryClient
{
public:
    explicit MemoryClient(uint32_t hart_id = 0) : hart_(hart_id) {}

    std::optional<uint64_t> read(Cycle &cycle, uint64_t address, uint32_t size, uint64_t command_id);
    std::optional<uint64_t> write(Cycle &cycle, uint64_t address, std::vector<uint8_t> bytes,
                                  uint64_t command_id);

    bool        owns(uint64_t request_id) const { return pending_.count(request_id) != 0; }
    void        completed(uint64_t request_id) { pending_.erase(request_id); }
    std::size_t outstanding() const noexcept { return pending_.size(); }

private:
    std::optional<uint64_t> submit(Cycle &cycle, npu::MemoryRequest request);

    uint32_t           hart_;
    std::set<uint64_t> pending_;
};

} /* namespace diollama::hw */
