#pragma once

#include "npu/isa/Command.h"

namespace diollama::npu::isa
{

constexpr uint8_t CUSTOM_OPCODE = 0x7b;

/* Faults are checked in this order. */
enum class DecodeStatus : uint8_t
{
    Ok,                /* known command, canonical framing             */
    NotAccelerator,    /* opcode is not custom-3 (0x7b)                */
    UnknownFunct,      /* funct7 not defined by any architecture       */
    NotInArchitecture, /* known command outside this profile           */
    BadFraming,        /* xd/xs1/xs2/rd differ from the canonical form */
};

/* Preserve the command id on all faults except an unrelated opcode. */
template <class Id>
struct DecodeResult
{
    DecodeStatus status = DecodeStatus::NotAccelerator;
    Id           funct{};
};

/* A profile supplies a pure decoder; the device decides how to report faults. */
template <class Id>
using Decoder = DecodeResult<Id>(const RawCommand &) noexcept;

inline bool valid_registers(const RawCommand &cmd) noexcept
{
    return cmd.xs1() && cmd.xs2() && (cmd.xd() || cmd.rd() == 0);
}

} // namespace diollama::npu::isa
