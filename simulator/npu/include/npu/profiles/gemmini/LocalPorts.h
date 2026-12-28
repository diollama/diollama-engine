#pragma once

#include <algorithm>
#include <array>
#include <numeric>
#include <utility>
#include <vector>

#include "npu/NpuConfig.h"
#include "npu/profiles/gemmini/LocalPortRequests.h"
#include "npu/runtime/Reservations.h"

namespace diollama::npu::gemmini
{

/* Which bank a row of a local memory is in. */
class BankMap
{
public:
    /* @count banks alike, @run rows to one before the next. */
    BankMap(uint32_t run, uint32_t count) : run_(run), count_(count) {}
    /* Banks of @sizes rows, one after another. */
    explicit BankMap(const std::vector<uint32_t> &sizes) : ends_(sizes)
    {
        std::partial_sum(ends_.begin(), ends_.end(), ends_.begin());
    }
    /* Runs of rows, each with where it starts and the bank it is in. */
    explicit BankMap(const std::vector<std::pair<uint32_t, uint32_t>> &runs) : runs_(runs) {}
    uint32_t of(uint64_t row) const
    {
        if (!runs_.empty())
            return std::prev(after(row))->second;
        return ends_.empty() ? uint32_t(row / run_ % count_)
                             : uint32_t(std::upper_bound(ends_.begin(), ends_.end(), row) - ends_.begin());
    }
    /* The first row after @row that is in another bank. */
    uint64_t end(uint64_t row) const
    {
        if (!runs_.empty())
            return after(row) == runs_.end() ? UINT64_MAX : after(row)->first;
        return ends_.empty() ? (row / run_ + 1) * run_ : ends_[of(row)];
    }

private:
    std::vector<std::pair<uint32_t, uint32_t>>::const_iterator after(uint64_t row) const
    {
        return std::upper_bound(runs_.begin(), runs_.end(), row,
                                [](uint64_t at, const auto &run) { return at < run.first; });
    }

    std::vector<std::pair<uint32_t, uint32_t>> runs_;
    uint32_t run_ = 0, count_ = 0;
    std::vector<uint32_t> ends_;
};

class LocalPorts
{
public:
    /* @spad_ports: 1 or 2 for each bank; empty for @spad_split everywhere. */
    LocalPorts(Clock clock, const NpuConfig &config, bool spad_split, BankMap spad, BankMap acc,
               std::vector<uint8_t> spad_ports = {})
        : period_(clock.period), spad_rows_(config.spad_rows()), spad_banks_(std::move(spad)), acc_banks_(std::move(acc)),
          spad_ports_(spad_split ? runtime::PortClass::Split : runtime::PortClass::Shared),
          spad_each_(std::move(spad_ports)) {}

    struct Request {
        const Current &load;
        Tick first;
        uint32_t blocks, row, first_block;
    };

    uint32_t spad_bank(uint64_t row) const { return spad_banks_.of(row); }
    const BankMap &acc_banks() const { return acc_banks_; }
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
    runtime::Resource spad(uint32_t bank) const
    {
        if (bank >= spad_each_.size())
            return {0, bank, spad_ports_};
        return {0, bank, spad_each_[bank] > 1 ? runtime::PortClass::Split : runtime::PortClass::Shared};
    }
    static runtime::Resource acc(uint32_t bank) { return {1, bank, runtime::PortClass::Split}; }

    Tick period_;
    uint64_t spad_rows_;
    BankMap spad_banks_, acc_banks_;
    runtime::PortClass spad_ports_;
    std::vector<uint8_t> spad_each_;
    Tick local_free_[2] = {}; // SPAD / ACC DMA writeback
    runtime::Reservations acc_writes_, sp_writes_;
    bool shared_ = false;
    runtime::Reservations reads_, memory_;
};

} /* namespace diollama::npu::gemmini */
