#pragma once

#include "npu/profiles/gemmini/ControllerTypes.h"

namespace diollama::npu::gemmini
{

struct MeshReadSet {
    const Current::Input (&inputs)[3]; // A, B, D before any grant takes effect
    uint32_t rows, dim, spad_banks;
    uint16_t a_stride;
};

struct StoreRead {
    int acc_bank, sp_bank; // both -1 for a padding tap
    uint32_t row;
    uint64_t acc_bank_rows;
};

struct StoreOccupancy {
    bool acc_held;
    uint64_t sp_held, norm_entries, sp_read_delay;
};

} /* namespace diollama::npu::gemmini */
