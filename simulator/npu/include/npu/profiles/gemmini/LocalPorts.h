#pragma once

#include "npu/profiles/gemmini/ControllerTypes.h"
#include "npu/runtime/ReservationCalendar.h"

namespace diollama::npu::gemmini
{

struct SpWrite { Tick edge; uint32_t bank; };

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
    bool blocks_acc_read(Tick now, int bank, uint32_t row, uint64_t bank_rows) const;

    const std::deque<SpWrite> &mesh_writes(Tick now)
    {
        sp_writes_.expire(now);
        return sp_writes_.records();
    }

private:
    Tick period_;
    uint64_t spad_rows_;
    uint32_t spad_bank_rows_;
    Tick local_free_[2] = {}; // SPAD / ACC DMA writeback
    struct AccWrite { Tick edge; uint32_t row; bool accumulate; };
    runtime::ReservationCalendar<AccWrite> acc_writes_;
    runtime::ReservationCalendar<SpWrite> sp_writes_; // single-ported SPAD write priority
};

} /* namespace diollama::npu::gemmini */
