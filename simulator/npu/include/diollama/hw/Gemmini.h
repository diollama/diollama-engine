#pragma once

#include "diollama/hw/Model.h"

namespace diollama::hw
{
// describe(model, hardware) leaves missing timing inputs to the host:
// "host" in effective.* and dependent parameters, null for PE latency.
// Success then means the hardware can be completed, not that every host
// is valid. Pass &timing (CLI: --timing FILE) for the same resolution
// and checks as instantiate. Hardware overrides host parameters. Raw
// hardware and its digest retain selectors such as hop 0 and delay -1;
// effective.* reports what runs (clock period in decimal ticks).
// For hosts whose ABI only carries geometry and GemminiTiming. Link one
// registration TU with the same parameters into gem5, FF and replay.
// Call only at startup. Conflicting per-run settings are errors.
void bind_pe_parameters(Hardware parameters);
}
