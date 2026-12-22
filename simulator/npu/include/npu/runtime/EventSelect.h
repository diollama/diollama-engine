#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>

#include "npu/Time.h"

namespace diollama::npu
{

/* Reduce one scan to one event. Rebuild after dispatch, even at the same
 * tick: the handler can change which sources are ready. Lower keys win. */
template<class Priority>
class EventSelect
{
public:
    struct Key {
        Tick        tick;
        Priority    priority;
        uint64_t    sequence;
        std::size_t source;   /* stable within a priority, not scan order */

        bool operator<(const Key &other) const
        {
            return std::tie(tick, priority, sequence, source) <
                   std::tie(other.tick, other.priority, other.sequence, other.source);
        }
    };

    void consider(Key candidate)
    {
        if (!best_ || candidate < *best_)
            best_ = candidate;
    }

    const std::optional<Key> &best() const { return best_; }

private:
    std::optional<Key> best_;
};

} /* namespace diollama::npu */
