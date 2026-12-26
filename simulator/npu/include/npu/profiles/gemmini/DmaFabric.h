#pragma once

#include <deque>
#include <optional>
#include <unordered_map>

#include "npu/profiles/gemmini/ControllerTypes.h"

namespace diollama::npu::gemmini
{

/* Independent source IDs, shared TileLink A and D channels. The device
 * schedules each edge and submits the useful payload to MemoryPort. */
class DmaFabric
{
public:
    struct Stream {
        Slot *owner = nullptr;             /* one accepted row being packetized */
        uint32_t outstanding = 0;
    };
    struct WriteAck { Queued q; Chunk packet; };
    struct DReturn { Tick at; Slot *unit; uint64_t id; bool ok; };

    DmaFabric(Clock clock, uint32_t ids, uint32_t beat_bytes)
        : clock_(clock), ids_(ids), beat_bytes_(beat_bytes) {}

    const Stream &reader() const { return reader_; }
    const Stream &writer() const { return writer_; }
    const auto &write_acks() const { return write_acks_; }
    void begin_read(Slot &unit) { reader_.owner = &unit; }
    void drop_read(const Slot &unit)
    {
        if (reader_.owner == &unit)
            reader_.owner = nullptr;
    }

    /* Commit the final beat only after MemoryPort accepts the request. */
    bool can_get(Tick now) const;
    void accept_get(Tick now, Slot &unit, uint64_t id);
    /* @who holds the channel over the beats of its Put. */
    bool put_ready(Tick now, const Chunk &c, const void *who = nullptr);
    void accept_put(Tick now, const Queued &q, const Chunk &c, uint64_t id);

    bool queue_ack(Tick now, const MemoryResponse &response);
    Tick queue_read(Tick now, Slot &unit, const Chunk &chunk);
    void hold_d_until(Tick input);
    std::optional<Tick> next_return() const
    {
        if (d_returns_.empty())
            return std::nullopt;
        return d_returns_.front().at;
    }
    DReturn pop_return();
    void release_write(uint64_t id);

private:
    Clock clock_;
    uint32_t ids_, beat_bytes_;
    Stream reader_, writer_;
    uint32_t write_beat_ = 0;
    const void *put_owner_ = nullptr;
    Tick next_a_ = 0;
    bool prefer_get_ = false;
    std::unordered_map<uint64_t, WriteAck> write_acks_;
    // Shared TileLink D channel: Get data (unit), or Put ack (id).
    std::deque<DReturn> d_returns_;
    Tick last_d_beat_ = 0;
};

} /* namespace diollama::npu::gemmini */
