#include "diollama/hw/Memory.h"

namespace diollama::hw
{

std::optional<uint64_t> MemoryClient::read(Cycle &cycle, uint64_t address, uint32_t size,
                                           uint64_t command_id)
{
    npu::MemoryRequest request;
    request.op         = npu::MemoryOp::Read;
    request.address    = address;
    request.size       = size;
    request.command_id = command_id;
    request.hart_id    = hart_;
    return submit(cycle, std::move(request));
}

std::optional<uint64_t> MemoryClient::write(Cycle &cycle, uint64_t address, std::vector<uint8_t> bytes,
                                            uint64_t command_id)
{
    npu::MemoryRequest request;
    request.op         = npu::MemoryOp::Write;
    request.address    = address;
    request.size       = uint32_t(bytes.size());
    request.data       = std::move(bytes);
    request.command_id = command_id;
    request.hart_id    = hart_;
    return submit(cycle, std::move(request));
}

std::optional<uint64_t> MemoryClient::submit(Cycle &cycle, npu::MemoryRequest request)
{
    const auto id = cycle.request(request);
    if (id)
        pending_.insert(*id);
    return id;
}

} /* namespace diollama::hw */
