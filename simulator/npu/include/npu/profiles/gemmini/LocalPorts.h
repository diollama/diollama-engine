#pragma once

#include <array>

#include "npu/profiles/gemmini/LocalPortRequests.h"
#include "npu/runtime/ReservationCalendar.h"

namespace diollama::npu::gemmini
{

class LocalPorts
{
public:
    LocalPorts(Clock clock, uint64_t spad_rows, uint32_t spad_bank_rows)
        : period_(clock.period), spad_rows_(spad_rows), spad_bank_rows_(spad_bank_rows) {}

    struct Request {
        const Current &load;
        Tick first;
        uint32_t blocks, row, first_block;
    };

    Tick reserve_dma_writes(Tick now, const Request &request);
    std::array<bool, 3> mesh_grants(Tick now, const MeshReadSet &reads);
    bool store_read_blocked(Tick now, const StoreRead &read, const StoreOccupancy &held) const;

private:
    Tick period_;
    uint64_t spad_rows_;
    uint32_t spad_bank_rows_;
    Tick local_free_[2] = {}; // SPAD / ACC DMA writeback
    struct AccWrite { Tick edge; uint32_t row; bool accumulate; };
    struct SpWrite { Tick edge; uint32_t bank; };
    runtime::ReservationCalendar<AccWrite> acc_writes_;
    runtime::ReservationCalendar<SpWrite> sp_writes_; // single-ported SPAD write priority
};

} /* namespace diollama::npu::gemmini */
