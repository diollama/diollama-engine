#include "npu/TogsimTrace.h"

namespace socmulator::npu
{

void TogsimTraceWriter::command(const CommandEvent &e)
{
    const char *tag;
    switch (e.stage) {
    case Stage::Issued:  tag = "INST_ISSUED";   break;
    case Stage::Retired: tag = "INST_FINISHED"; break;
    default:             return;               /* no TOGSim counterpart */
    }
    out_ << '[' << e.tick / ticks_per_cycle_ << "][Core " << core_ << "][" << tag
         << "][INST_ID=" << e.command_id << "] " << e.name << '\n';
}

} /* namespace socmulator::npu */
