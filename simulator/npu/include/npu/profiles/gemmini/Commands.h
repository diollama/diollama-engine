/*
 * Commands.h - what each Gemmini command is, as data.
 *
 * One row per base-ISA funct7: the trace mnemonic and unit, what kind of
 * work the command is, and for the MVIN family which CONFIG_LD state it
 * reads. The model looks commands up here instead of repeating per-funct
 * switches, so an ISA extension adds rows rather than cases.
 */
#pragma once

#include <array>
#include <cstdint>
#include <initializer_list>
#include <string_view>

#include "npu/Trace.h"
#include "npu/profiles/gemmini/Isa.h"

namespace diollama::npu::gemmini
{

enum class CommandKind : uint8_t
{
    Load,
    Store,
    Preload,
    Compute,
    Config,
    Flush,
    LoopWs,
    LoopWsConfig,
    LoopConvWs,
    LoopConvConfig,
    Counter,
    Unknown,
};

enum class QueueRule : uint8_t { Load, Execute, Store, ConfigKind };
enum class OperandReg : uint8_t { Rs1, Rs2 };
enum class Access : uint8_t { Read, Write };
enum class Extent : uint8_t
{
    None,
    LoadBlocks,                 /* uses CommandSpec::load_state */
    StoreBlocksOrSpatial,
    MeshOutputC,
    MeshPreloadB,
    MeshInputA,
    MeshInputD,
};

struct OperandSpec
{
    OperandReg reg;
    Access     access;
    Extent     extent;
};

struct FootprintSpec
{
    QueueRule   queue = QueueRule::Execute;
    OperandSpec opa{};          /* destination or first source */
    OperandSpec opb{};          /* second source */
};

enum class WsRegister : uint8_t { Bounds, AddrsAB, AddrsDC, StridesAB, StridesDC };

struct CommandSpec
{
    isa::Funct  funct;
    const char *name;           /* static: trace events keep the pointer */
    Unit        unit;
    CommandKind kind;
    uint8_t     load_state;     /* CONFIG_LD state; Load kind only */
    FootprintSpec footprint{};
    bool        flip = false;                /* Compute: switch PE banks */
    WsRegister  ws_register = WsRegister::Bounds; /* LoopWsConfig */
    uint8_t     conv_register = 0;           /* LoopConvConfig */
};

/* The row for @funct; an unlisted funct gets kind Unknown, name "OTHER". */
const CommandSpec &command_spec(isa::Funct funct);

/* Operand names of the commands a design can encode its own way, those that loops
 * generate among them. CONFIG has a distinct
 * vocabulary for each kind; encoding stays with the ISA implementation. */
struct CommandFields
{
    isa::Funct funct;
    std::initializer_list<std::string_view> names;
    isa::ConfigKind config = isa::ConfigKind::Execute; // CONFIG only
};

inline constexpr std::initializer_list<std::string_view> transfer_fields =
    {"dram_addr", "local_addr", "cols", "rows"};
inline constexpr std::initializer_list<std::string_view> compute_fields =
    {"a_addr", "a_cols", "a_rows", "d_addr", "d_cols", "d_rows"};

inline constexpr std::array<CommandFields, 16> command_fields{{
    {isa::Funct::Mvin, transfer_fields},
    {isa::Funct::Mvin2, transfer_fields},
    {isa::Funct::Mvin3, transfer_fields},
    {isa::Funct::Mvout, transfer_fields},
    {isa::Funct::Preload, {"b_addr", "b_cols", "b_rows", "c_addr", "c_cols", "c_rows"}},
    {isa::Funct::ComputePreloaded, compute_fields},
    {isa::Funct::ComputeAccumulate, compute_fields},
    {isa::Funct::Config, {"kind", "shrink", "state_id", "pixel_repeats",
                          "block_stride", "scale_bits", "dram_stride_bytes"},
     isa::ConfigKind::Load},
    {isa::Funct::Config, {"kind", "activation", "pool_stride", "pool_size", "upad",
                          "lpad", "pool_out_dim", "porows", "pocols", "orows", "ocols",
                          "dram_stride_bytes", "acc_scale_bits"},
     isa::ConfigKind::Store},
    {isa::Funct::Config, {"kind", "dataflow", "activation", "set_only_strides", "a_transpose",
                          "b_transpose", "a_stride", "acc_scale_bits", "in_shift", "relu6_shift",
                          "c_stride"},
     isa::ConfigKind::Execute},
    {isa::Funct::LoopWs, {"ex_accumulate", "full_c", "low_d", "activation", "b_spad_id", "a_spad_id",
                          "a_transpose", "b_transpose", "is_resadd"}},
    {isa::Funct::LoopWsBounds, {"pad_i", "pad_j", "pad_k", "i", "j", "k"}},
    {isa::Funct::LoopWsAddrsAB, {"a", "b"}},
    {isa::Funct::LoopWsAddrsDC, {"d", "c"}},
    {isa::Funct::LoopWsStridesAB, {"a_stride", "b_stride"}},
    {isa::Funct::LoopWsStridesDC, {"d_stride", "c_stride"}},
}};

} /* namespace diollama::npu::gemmini */
