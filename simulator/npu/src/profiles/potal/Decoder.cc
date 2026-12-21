#include "npu/profiles/potal/Isa.h"
#include "npu/profiles/gemmini/Isa.h"

namespace diollama::npu::potal
{

isa::DecodeResult<Funct> decode(const RawCommand &cmd) noexcept
{
    using isa::DecodeStatus;

    if (cmd.opcode() != isa::CUSTOM_OPCODE)
        return {};

    const auto funct = static_cast<Funct>(cmd.funct7());
    // LOOP_WS accepts both the legacy run and an acknowledged run.
    const bool loop = static_cast<isa::Funct>(cmd.funct7()) == isa::Funct::LoopWs;
    if (!loop && !is_extension(funct))
        return {gemmini::decode(cmd).status, funct};

    // Extensions must respond; the index queue also requires a nonzero rd.
    if (!isa::valid_registers(cmd) || (!loop && !cmd.xd()) ||
        (is_index_queue(funct) && cmd.rd() == 0))
        return {DecodeStatus::BadFraming, funct};
    return {DecodeStatus::Ok, funct};
}

} // namespace diollama::npu::potal
