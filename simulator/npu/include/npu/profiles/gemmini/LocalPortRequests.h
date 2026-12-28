#pragma once

#include <array>

#include "npu/profiles/gemmini/ControllerTypes.h"

namespace diollama::npu::gemmini
{

/* The users of a bank: the reads for the array's A, B and D, whatever writes, and the reads of a store. */
enum BankUser : unsigned { ReadA, ReadB, ReadD, Writes, Stores };
using SpadWires = std::array<uint8_t, 5>;   /* by user, its port */

struct MeshReadSet {
    const Current::Input (&inputs)[3]; // A, B, D before any grant takes effect
    uint32_t rows, dim, spad_banks;
    uint16_t a_stride;
    std::array<bool, 3> held{};   /* inputs whose FIFO is full */
};

struct StoreRead {
    int acc_bank, sp_bank; // both -1 for a padding tap
    uint32_t row;
};

struct StoreOccupancy {
    bool acc_held;
    uint64_t sp_held, norm_entries, sp_read_delay;
};

} /* namespace diollama::npu::gemmini */
