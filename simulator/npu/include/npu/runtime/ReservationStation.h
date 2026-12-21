#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <stdexcept>

namespace diollama::npu::runtime
{

/* One program-order list, partitioned only for capacity and issue.
 * Queue ids index the limits; issued entries stay visible until erased. */
template<class Entry, std::size_t Queues>
class ReservationStation
{
    using Queue = decltype(Entry::queue);
    using Iterator = typename std::deque<Entry>::iterator;

public:
    explicit ReservationStation(std::array<uint32_t, Queues> limits) : limits_(limits) {}

    bool empty() const { return entries_.empty(); }
    auto begin() const { return entries_.begin(); }
    auto end() const { return entries_.end(); }
    auto begin() { return entries_.begin(); }
    auto end() { return entries_.end(); }

    uint32_t occupancy(Queue queue) const
    {
        return uint32_t(std::count_if(begin(), end(),
                                      [&](const Entry &e) { return e.queue == queue; }));
    }

    Entry *allocate(const Entry &entry)
    {
        if (occupancy(entry.queue) >= limits_[std::size_t(entry.queue)])
            return nullptr;
        entries_.push_back(entry);
        entries_.back().seq = next_seq_++;
        return &entries_.back();
    }

    Iterator oldest_unissued(Queue queue, Iterator first)
    {
        return std::find_if(first, end(), [&](const Entry &e) {
            return e.queue == queue && !e.issued;
        });
    }

    Iterator find(uint64_t seq)
    {
        const auto it = std::find_if(begin(), end(), [&](const Entry &e) { return e.seq == seq; });
        if (it == end())
            throw std::logic_error("unknown RS entry");
        return it;
    }

    void erase(Iterator it) { entries_.erase(it); }

private:
    std::array<uint32_t, Queues> limits_;
    std::deque<Entry> entries_;
    uint64_t next_seq_ = 1;
};

} /* namespace diollama::npu::runtime */
