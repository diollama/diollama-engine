#pragma once

#include "npu/runtime/ReservationCalendar.h"

namespace diollama::npu::runtime
{

enum class PortClass : uint8_t { Shared, Split }; // one port or independent read/write ports
enum class Access : uint8_t { Read, Write, ReadModifyWrite };

struct Resource {
    uint32_t memory, bank;
    PortClass ports;
    uint32_t port = 0;   // of a bank with several, each for itself

    bool operator==(const Resource &other) const
    {
        return memory == other.memory && bank == other.bank && ports == other.ports && port == other.port;
    }
};

struct Reservation {
    Tick edge;
    Resource resource;
    Access access;
    uint32_t row;
};

class Reservations
{
public:
    // Probe does not claim a port: simultaneous contenders can see one snapshot.
    bool probe(const Reservation &request) const
    {
        for (const auto &held : calendar_.records()) {
            if (held.edge > request.edge)
                break;
            if (held.edge != request.edge || !(held.resource == request.resource))
                continue;
            if (held.resource.ports == PortClass::Shared || held.access == request.access ||
                held.access == Access::ReadModifyWrite || request.access == Access::ReadModifyWrite)
                return false;
        }
        return true;
    }

    bool grant(const Reservation &request)
    {
        if (!probe(request))
            return false;
        reserve(request);
        return true;
    }

    // Already arbitrated, e.g. by a serialized DMA producer.
    void reserve(const Reservation &request) { calendar_.insert(request); }
    void expire(Tick now, Tick latency = 0) { calendar_.expire(now, latency); }

    // Search backwards for row hazards, separately from same-edge port use.
    const Reservation *last_write(Resource resource, uint32_t row, Tick at, Tick latency) const
    {
        const auto &records = calendar_.records();
        for (auto it = records.rbegin(); it != records.rend(); ++it) {
            if (it->edge + latency < at)
                break;
            if (it->edge < at && it->resource == resource && it->row == row &&
                it->access != Access::Read)
                return &*it;
        }
        return nullptr;
    }

private:
    ReservationCalendar<Reservation> calendar_;
};

} /* namespace diollama::npu::runtime */
