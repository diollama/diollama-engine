#pragma once

#include <array>

#include "npu/NpuConfig.h"
#include "npu/profiles/gemmini/LocalPortRequests.h"
#include "npu/runtime/Reservations.h"

namespace diollama::npu::gemmini
{

class LocalPorts
{
public:
    LocalPorts(Clock clock, const NpuConfig &config, bool spad_split, bool spad_interleaved = false)
        : period_(clock.period), spad_rows_(config.spad_rows()), spad_banks_(config.spad_banks),
          spad_run_(spad_interleaved ? config.dim : config.spad_bank_rows), acc_bank_rows_(config.acc_bank_rows()),
          spad_ports_(spad_split ? runtime::PortClass::Split : runtime::PortClass::Shared) {}

    struct Request {
        const Current &load;
        Tick first;
        uint32_t blocks, row, first_block;
    };

    /* The bank a scratchpad row is in. */
    uint32_t spad_bank(uint64_t row) const { return uint32_t(row / spad_run_ % spad_banks_); }
    Tick reserve_dma_writes(Tick now, const Request &request);
    std::array<bool, 3> mesh_grants(Tick now, const MeshReadSet &reads);
    bool store_read_blocked(Tick now, const StoreRead &read, const StoreOccupancy &held) const;
    void enable_memory_unit() { shared_ = true; }
    void store_granted(Tick now, const StoreRead &read);
    /* A unit's access at @now, if its port is free. */
    bool read_acc(Tick now, uint32_t row);
    bool read_spad(Tick now, uint32_t row);
    bool write_acc(Tick now, uint32_t row, bool accumulate);
    bool write_spad(Tick now, uint32_t row);

private:
    runtime::Resource spad(uint32_t bank) const { return {0, bank, spad_ports_}; }

    Tick period_;
    uint64_t spad_rows_;
    uint32_t spad_banks_, spad_run_; /* rows in a bank before the next one's */
    uint32_t acc_bank_rows_;
    runtime::PortClass spad_ports_;
    Tick local_free_[2] = {}; // SPAD / ACC DMA writeback
    runtime::Reservations acc_writes_, sp_writes_;
    bool shared_ = false;
    runtime::Reservations reads_, memory_;
};

} /* namespace diollama::npu::gemmini */
