#include "npu/profiles/gemmini/Emitter.h"

namespace diollama::npu::gemmini
{

void EmissionSink::emit(const EmissionSite &site, uint64_t rs1, uint64_t rs2)
{
    RawCommand cmd;
    cmd.command_id  = uint64_t{1} << 63 | next_internal++;
    cmd.hart_id     = parent.hart_id;
    cmd.instruction = uint32_t(site.funct) << 25 | 1u << 13 | 1u << 12 | 0x7b;
    cmd.rs1         = rs1;
    cmd.rs2         = rs2;
    generated.push_back({cmd, site.funct, parent.command_id});
}

} /* namespace diollama::npu::gemmini */
