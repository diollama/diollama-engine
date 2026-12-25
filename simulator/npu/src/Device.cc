/*
 * Device.cc - time-contract rules shared by every NPU model.
 */
#include "npu/Device.h"

#include <cassert>
#include <stdexcept>

namespace diollama::npu
{

Device::Device(DeviceHost &host, Clock clock, std::size_t memory_capacity)
    : host_(host), clock_(clock), memory_(memory_capacity)
{
    if (clock_.period == 0)
        throw std::invalid_argument("Device clock period must be positive");
}

Accept Device::try_accept(const RawCommand &command, Tick now)
{
    advance(now);

    const Accept result = accept(command);
    earliest_.reset();
    stalled_ = (result == Accept::Stall);

    notify_host();
    return result;
}

void Device::run_until(Tick now)
{
    advance(now);
    notify_host();
}

void Device::on_memory_response(Tick now)
{
    advance(now);
    memory_responded();
    earliest_.reset();
    notify_host();
}

bool Device::quiescent() const
{
    return !work_pending() && memory_.idle() && !next_event();
}

Tick Device::edge_after_cycles(uint64_t cycles) const noexcept
{
    return clock_.edge_at_or_after(now_) + cycles * clock_.period;
}

void Device::respond(uint64_t command_id, uint64_t value)
{
    host_.response_ready(now_, command_id, value);
}

void Device::unstall()
{
    if (!stalled_)
        return;
    stalled_ = false;
    host_.command_unstalled(now_);
}

void Device::raise_fault(uint64_t command_id, const char *reason)
{
    host_.model_fault(now_, command_id, reason);
}

/*
 * earliest_event - next_event(), kept until a hook may have changed it.
 *
 * The query that ends advance() also answers notify_host() and the start of
 * the next entry point. Every hook that changes model state drops the result.
 */
std::optional<Tick> Device::earliest_event()
{
    if (!earliest_)
        earliest_ = next_event();
    assert(*earliest_ == next_event());
    return *earliest_;
}

/*
 * advance - bring the device to @target (contract rules 1 and 2).
 *
 * Events run one by one in tick order, each with now_ set to its own tick,
 * so a model always sees the time at which the event happens. Afterwards
 * now_ is @target even if nothing ran: an idle device picks up the host's
 * time instead of continuing from a stale tick.
 */
void Device::advance(Tick target)
{
    if (target < now_)
        throw std::logic_error("Device time cannot move backwards");

    for (auto next = earliest_event(); next && *next <= target; next = earliest_event()) {
        if (*next < now_)
            throw std::logic_error("Device event scheduled in the past");
        now_ = *next;
        process_event();
        earliest_.reset();
    }
    now_ = target;

    /* A wakeup at or before now_ has been used up; allow re-requesting it. */
    if (wakeup_ && *wakeup_ <= now_)
        wakeup_.reset();
}

/*
 * notify_host - tell the host what the device now needs (contract rule 3).
 *
 * A wakeup is sent only when the earliest event differs from the one the
 * host already holds, so the host is not flooded with duplicates.
 */
void Device::notify_host()
{
    if (memory_.queued() > 0)
        host_.memory_requests_pending(now_);

    const auto next = earliest_event();
    if (next && next != wakeup_) {
        wakeup_ = next;
        host_.schedule_wakeup(*next);
    }
}

} /* namespace diollama::npu */
