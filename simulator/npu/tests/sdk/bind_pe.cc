#include "diollama/hw/Gemmini.h"

namespace
{
const bool registered = (diollama::hw::bind_pe_parameters(
    diollama::hw::Hardware::parse(R"({"roundBits":4})")), true);
}
