/*
 * Time.h - simulated time for NPU devices.
 *
 * Tick is the single global time unit. In SoC mode it is gem5's tick
 * (1 tick = 1 ps by default) and gem5 owns it: a Device never moves time
 * forward on its own, it only runs up to the tick its host gives it.
 */
#pragma once

#include <cstdint>

namespace socmulator::npu
{

using Tick = uint64_t;

/*
 * Clock - one clock domain with an integer period in ticks.
 *
 * Edges sit at 0, period, 2*period, ... like a gem5 ClockDomain without a
 * phase offset. The period is supplied by the caller (the gem5 clock domain
 * or an experiment config); no frequency is assumed here. Converting a
 * frequency to ticks (e.g. 940 MHz -> 1063 ps) is the caller's decision.
 */
struct Clock
{
    Tick period = 0;

    /* First edge at or after @t. With period 1063: 1000 -> 1063, 1063 -> 1063. */
    Tick edge_at_or_after(Tick t) const noexcept
    {
        return (t + period - 1) / period * period;
    }
};

} /* namespace socmulator::npu */
