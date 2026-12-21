#pragma once

#include <deque>

#include "npu/Time.h"

namespace diollama::npu::runtime
{

/* Ports append in edge order. The final occupied edge is inclusive. */
template<class Record>
class ReservationCalendar
{
public:
    void append(Record record) { records_.push_back(record); }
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
