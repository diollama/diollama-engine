#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "npu/runtime/Reservations.h"

namespace diollama::npu::runtime
{

// A row owns its lanes across clock edges. A zero mask suppresses writes,
// not the transfer: even an entirely masked row can complete a command.
struct Transaction
{
    std::vector<int64_t>    payload;
    std::vector<bool>       lane_mask;
    uint32_t                destination = 0;
    bool                    accumulate = false;
    uint64_t                sequence = 0;
    uint64_t                parent_id = 0;
    std::optional<uint64_t> completion_tag;
    bool                    last = false;
};

enum class EdgeMode { NonStallable, ReadyValid };
enum class ChannelKind { Comb, Pipeline };

struct UnitTiming
{
    uint32_t latency = 0;  // fixed cycles from admission, absent backpressure
    uint32_t ii = 1;
    std::vector<Reservation> uses; // edge is relative to admission

    void validate(EdgeMode mode) const
    {
        if (mode == EdgeMode::NonStallable && ii != 1)
            throw std::invalid_argument("NonStallable requires II=1");
        if (!ii)
            throw std::invalid_argument("unit II must be positive");
    }
};

struct Transfer
{
    bool accepted;
    std::optional<Transaction> output; // only on a completed handshake
};

class Channel
{
public:
    explicit Channel(ChannelKind kind, std::size_t depth = 0) : depth_(depth)
    {
        if ((kind == ChannelKind::Comb) != (depth == 0))
            throw std::invalid_argument("comb requires depth 0, pipeline requires depth > 0");
    }

    bool buffered() const { return !queue_.empty(); }

    bool ready(bool draining) const
    {
        return draining || queue_.size() < depth_;
    }

    // One call per cycle. A full FIFO may replace its head on the same
    // edge, but an empty FIFO cannot forward the incoming row immediately.
    Transfer step(std::optional<Transaction> input, bool downstream_ready)
    {
        Transfer result{input.has_value() && ready(downstream_ready), std::nullopt};
        if (!depth_) {
            if (result.accepted)
                result.output = std::move(input);
            return result;
        }
        if (downstream_ready && !queue_.empty()) {
            result.output = std::move(queue_.front());
            queue_.pop_front();
        }
        if (result.accepted)
            queue_.push_back(std::move(*input));
        return result;
    }

private:
    std::size_t depth_;
    std::deque<Transaction> queue_;
};

} // namespace diollama::npu::runtime
