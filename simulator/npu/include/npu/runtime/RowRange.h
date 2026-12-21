#pragma once

#include <cstdint>

namespace diollama::npu::runtime
{

struct RowRange                        /* local rows [start, end)      */
{
    bool     valid = false;            /* false: garbage or no operand */
    bool     acc   = false;            /* ACC rows, else SPAD rows     */
    uint64_t start = 0;
    uint64_t end   = 0;

    bool overlaps(const RowRange &o) const noexcept
    {
        return valid && o.valid && acc == o.acc && start < o.end && o.start < end;
    }
};

} /* namespace diollama::npu::runtime */
