/*
 * StandaloneHost.cc - event loop and flat memory for standalone runs.
 */
#include "npu/StandaloneHost.h"

#include <algorithm>
#include <stdexcept>

namespace socmulator::npu
{

StandaloneHost::StandaloneHost(std::size_t memory_bytes, Tick memory_latency)
    : latency_(memory_latency), memory_(memory_bytes, 0)
{
}

void StandaloneHost::issue(const RawCommand &command, Tick at)
{
    if (!commands_.empty() && at < commands_.back().at)
        throw std::invalid_argument("commands must be issued in tick order");

    commands_.push_back({at, command});
    if (commands_.size() == 1)
        push(std::max(at, now_), Kind::Issue);
}

void StandaloneHost::run(Tick until)
{
    if (!device_)
        throw std::logic_error("StandaloneHost has no device attached");

    while (!events_.empty() && events_.top().when <= until) {
        const Event e = events_.top();
        events_.pop();
        now_ = e.when;

        switch (e.kind) {
        case Kind::Wakeup:
            device_->run_until(now_);
            break;
        case Kind::MemoryDone:
            complete_memory(e.request_id);
            device_->on_memory_response(now_);
            break;
        case Kind::Issue:
            offer_head();
            break;
        }
    }
}

/*
 * offer_head - give the oldest command to the device.
 *
 * Accepted: move on to the next command (no earlier than its own tick).
 * Stall:    stay blocked until command_unstalled() schedules a retry.
 */
void StandaloneHost::offer_head()
{
    if (commands_.empty() || blocked_)
        return;

    const Pending head = commands_.front();
    if (device_->try_accept(head.command, now_) == Accept::Stall) {
        blocked_ = true;
        return;
    }

    accepts.push_back(now_);
    commands_.pop_front();
    if (!commands_.empty())
        push(std::max(commands_.front().at, now_), Kind::Issue);
}

void StandaloneHost::write_bytes(uint64_t address, const std::vector<uint8_t> &bytes)
{
    if (!in_range(address, bytes.size()))
        throw std::out_of_range("StandaloneHost write outside memory");
    std::copy(bytes.begin(), bytes.end(), memory_.begin() + address);
}

std::vector<uint8_t> StandaloneHost::read_bytes(uint64_t address, std::size_t size) const
{
    if (!in_range(address, size))
        throw std::out_of_range("StandaloneHost read outside memory");
    return {memory_.begin() + address, memory_.begin() + address + size};
}

bool StandaloneHost::in_range(uint64_t address, std::size_t size) const noexcept
{
    return address <= memory_.size() && size <= memory_.size() - address;
}

/* ---- DeviceHost ------------------------------------------------------------ */

void StandaloneHost::schedule_wakeup(Tick when)
{
    push(when, Kind::Wakeup);
}

/* Take every queued request now; each completes after the fixed latency. */
void StandaloneHost::memory_requests_pending(Tick now)
{
    while (auto request = device_->memory_port().take_request()) {
        push(now + latency_, Kind::MemoryDone, request->id);
        in_flight_.push_back(std::move(*request));
    }
}

void StandaloneHost::command_unstalled(Tick now)
{
    unstalls.push_back(now);
    blocked_ = false;
    push(now, Kind::Issue);
}

void StandaloneHost::response_ready(Tick now, uint64_t command_id, uint64_t value)
{
    responses.push_back({now, command_id, value});
}

void StandaloneHost::model_fault(Tick now, uint64_t command_id, const char *reason)
{
    faults.push_back({now, command_id, reason});
}

/* ---- memory ------------------------------------------------------------------ */

void StandaloneHost::push(Tick when, Kind kind, uint64_t request_id)
{
    events_.push({when, order_++, kind, request_id});
}

/* Perform the transfer at completion time and hand the result to the port. */
void StandaloneHost::complete_memory(uint64_t request_id)
{
    const auto it = std::find_if(in_flight_.begin(), in_flight_.end(),
                                 [&](const IssuedMemoryRequest &r) { return r.id == request_id; });
    if (it == in_flight_.end())
        throw std::logic_error("StandaloneHost lost a memory request");

    const MemoryRequest &req = it->request;
    MemoryResponse response{request_id, MemoryStatus::Ok, {}};

    if (!in_range(req.address, req.size)) {
        response.status = MemoryStatus::Error;
    } else if (req.op == MemoryOp::Read) {
        response.data.assign(memory_.begin() + req.address,
                             memory_.begin() + req.address + req.size);
    } else {
        std::copy(req.data.begin(), req.data.end(), memory_.begin() + req.address);
    }

    in_flight_.erase(it);
    device_->memory_port().complete(std::move(response));
}

} /* namespace socmulator::npu */
