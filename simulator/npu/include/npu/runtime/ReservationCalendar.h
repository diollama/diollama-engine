#pragma once

#include <algorithm>
#include <deque>

#include "npu/Time.h"

namespace diollama::npu::runtime
{

/* Maintain edge order even when a port is claimed ahead of time. */
template<class Record>
class ReservationCalendar
{
public:
    void append(Record record) { records_.push_back(record); }
    void insert(Record record)
    {
        if (records_.empty() || records_.back().edge <= record.edge)
            append(record);
        else
            records_.insert(std::upper_bound(records_.begin(), records_.end(), record.edge,
                [](Tick edge, const Record &r) { return edge < r.edge; }), record);
    }
    const std::deque<Record> &records() const { return records_; }

    void expire(Tick now, Tick latency = 0)
    {
        while (!records_.empty() && records_.front().edge + latency < now)
            records_.pop_front();
    }

private:
    std::deque<Record> records_;
};

} /* namespace diollama::npu::runtime */
