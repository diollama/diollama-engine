/*
 * Decoder.h - recognize accelerator commands and extract their fields.
 *
 * The decoder is pure: it never executes, never changes state and never
 * checks ranges against capacity. It answers two questions:
 *
 *   1. decode_command():  which command is this, and is it framed correctly?
 *   2. decode_*():        what are the values of its fields?
 *
 * Malformed commands are ordinary input from target software, so they are
 * reported through DecodeStatus, never thrown. What to do with a non-Ok
 * result (ModelFault, a status response, ...) is decided by the Device.
 */
#pragma once

#include <cstdint>

#include "npu/isa/Command.h"
#include "npu/isa/Isa.h"
#include "npu/isa/Operands.h"

namespace socmulator::npu::isa
{

/* Outcome of decode_command(), checked in this order. */
enum class DecodeStatus : uint8_t
{
    Ok,                /* known command, canonical framing             */
    NotAccelerator,    /* opcode is not custom-3 (0x7b)                */
    UnknownFunct,      /* funct7 not defined by any architecture       */
    NotInArchitecture, /* PoTAL extension command sent to Gemmini      */
    BadFraming,        /* xd/xs1/xs2/rd differ from the canonical form */
};

/*
 * DecodedCommand - result of decode_command().
 *
 * funct is filled in for every status except NotAccelerator, including
 * BadFraming, so the Device can tell *which* command was malformed.
 */
struct DecodedCommand
{
    DecodeStatus status = DecodeStatus::NotAccelerator;
    Funct        funct  = Funct::Config;
};

/* Identify @command and check its framing for @architecture. */
DecodedCommand decode_command(const RawCommand &command,
                              Architecture architecture) noexcept;

/* Split a 32-bit local address word (see LocalAddress). */
LocalAddress decode_local_address(uint32_t word,
                                  const LocalAddressLayout &layout) noexcept;

/* Split a 64-bit T(address, cols, rows) operand (see MatrixOperand). */
MatrixOperand decode_matrix_operand(uint64_t operand,
                                    const LocalAddressLayout &layout) noexcept;

/*
 * Field extraction. The caller has already identified the command with
 * decode_command(); for CONFIG it also picks the sub-mode with
 * decode_config_kind() before calling decode_config_ex/ld/st/norm().
 */
ConfigKind       decode_config_kind(uint64_t rs1) noexcept;
ConfigExFields   decode_config_ex(uint64_t rs1, uint64_t rs2) noexcept;
ConfigLdFields   decode_config_ld(uint64_t rs1, uint64_t rs2) noexcept;
ConfigStFields   decode_config_st(uint64_t rs1, uint64_t rs2) noexcept;
ConfigNormFields decode_config_norm(uint64_t rs1, uint64_t rs2) noexcept;
LoopWsBounds     decode_loop_ws_bounds(uint64_t rs1, uint64_t rs2) noexcept;
LoopWsFields     decode_loop_ws(uint64_t rs1, uint64_t rs2) noexcept;
CounterFields    decode_counter(uint64_t rs1) noexcept;
bool             decode_flush_skip(uint64_t rs1) noexcept; /* FLUSH rs1[0] */

} /* namespace socmulator::npu::isa */
