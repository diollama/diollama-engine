#include "npu/profiles/gemmini/DmaFabric.h"

#include <algorithm>

namespace diollama::npu::gemmini
{

bool DmaFabric::can_get(Tick now) const
{
    return reader_.outstanding != ids_ && now >= next_a_ && !write_beat_;
}

void DmaFabric::accept_get(Tick now, Slot &unit, uint64_t id)
{
    next_a_ = clock_.edge_at_or_after(now) + clock_.period;
    prefer_get_ = false;
    ++reader_.outstanding;
    auto &x = unit.cur;
    const Chunk &c = x.to_submit.front();
    x.in_flight.emplace(id, c);
    const auto row = c.row;
    x.to_submit.pop_front();
    if (x.to_submit.empty() || x.to_submit.front().row != row)
        reader_.owner = nullptr;
}

bool DmaFabric::put_ready(Tick now, const Chunk &c, const void *who)
{
    if (write_beat_ ? who != put_owner_ : writer_.outstanding == ids_)
        return false;
    // Scratchpad.scala:197-202, tilelink/Arbiter.scala:87-114:
    // one A grant, round-robin between messages, locked over Put beats.
    if (now < next_a_ || (!write_beat_ && prefer_get_ &&
        reader_.owner && reader_.owner->event == now && reader_.outstanding < ids_))
        return false;
    if (write_beat_ + 1 < c.packet_bytes / beat_bytes_) {
        if (write_beat_++ == 0)
            ++writer_.outstanding;
        put_owner_ = who;
        next_a_ = clock_.edge_at_or_after(now) + clock_.period;
        return false;
    }
    return true;
}

void DmaFabric::accept_put(Tick now, const Queued &q, const Chunk &c, uint64_t id)
{
    next_a_ = clock_.edge_at_or_after(now) + clock_.period;
    prefer_get_ = true;
    if (!write_beat_)
        ++writer_.outstanding;
    write_beat_ = 0;
    write_acks_.emplace(id, WriteAck{q, c});
}

bool DmaFabric::queue_ack(Tick now, const MemoryResponse &response)
{
    if (!write_acks_.count(response.id))
        return false;
    // Scratchpad.scala:197-202: a Put ack cannot pass a held Get beat.
    const Tick at = std::max(now, last_d_beat_);
    d_returns_.push_back({at, nullptr, response.id, response.status == MemoryStatus::Ok});
    last_d_beat_ = at + clock_.period;
    return true;
}

Tick DmaFabric::queue_read(Tick now, Slot &unit, const Chunk &chunk)
{
    // The host returns a whole packet, but StreamReader pops its ID
    // on the last D beat (DMA.scala:85-92). Serialize the returned
    // packets, not the Gets: up to 16 independent reads can be pending.
    const uint32_t beats = chunk.packet_bytes / beat_bytes_;
    const Tick first = std::max(now, last_d_beat_);
    const Tick last = first + (beats - 1) * clock_.period;
    last_d_beat_ = last + clock_.period;
    ++unit.cur.pending_returns;
    d_returns_.push_back({last, &unit, 0, true});
    return last;
}

void DmaFabric::hold_d_until(Tick input)
{
    last_d_beat_ = std::max(last_d_beat_, input);
}

DmaFabric::DReturn DmaFabric::pop_return()
{
    const auto d = d_returns_.front();
    d_returns_.pop_front();
    if (d.unit) {
        --reader_.outstanding;
        --d.unit->cur.pending_returns;
    }
    return d;
}

void DmaFabric::release_write(uint64_t id)
{
    write_acks_.erase(id);
    --writer_.outstanding;
}

} /* namespace diollama::npu::gemmini */
