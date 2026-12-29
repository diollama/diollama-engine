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
    /* Equal-bank layouts only. LocalMemory stores logical rows, so the
     * inverse is also the index from a physical address into that store. */
    uint64_t local(uint64_t logical) const
    {
        if (!run_ || !count_)
            throw std::invalid_argument("local address requires uniform banks");
        return logical / run_ / count_ * run_ + logical % run_;
    }
    uint64_t row(uint32_t bank, uint64_t local_row) const
    {
        if (!run_ || bank >= count_)
            throw std::invalid_argument("invalid uniform bank address");
        return (local_row / run_ * count_ + bank) * run_ + local_row % run_;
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
    /* @spad_wires: the port of each bank that each of its users is on; empty for one port that all share. */
    LocalPorts(Clock clock, const NpuConfig &config, BankMap spad, BankMap acc, std::vector<SpadWires> spad_wires = {})
        : period_(clock.period), spad_rows_(config.spad_rows()), spad_banks_(std::move(spad)), acc_banks_(std::move(acc)),
          spad_wires_(std::move(spad_wires)) {}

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
    /* The port of a bank that @user is on: two that share one cannot have the bank in the same cycle. */
    runtime::Resource spad(uint32_t bank, unsigned user) const
    {
        return {0, bank, runtime::PortClass::Shared, bank < spad_wires_.size() ? spad_wires_[bank][user] : 0u};
    }
    static runtime::Resource acc(uint32_t bank) { return {1, bank, runtime::PortClass::Split}; }

    Tick period_;
    uint64_t spad_rows_;
    BankMap spad_banks_, acc_banks_;
    std::vector<SpadWires> spad_wires_;
    Tick local_free_[2] = {}; // SPAD / ACC DMA writeback
    runtime::Reservations acc_writes_, sp_writes_;
    bool shared_ = false;
    runtime::Reservations reads_, memory_;
};

} /* namespace diollama::npu::gemmini */
