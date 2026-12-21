/*
 * Commands.h - what each Gemmini command is, as data.
 *
 * One row per base-ISA funct7: the trace mnemonic and unit, what kind of
 * work the command is, and for the MVIN family which CONFIG_LD state it
 * reads. The model looks commands up here instead of repeating per-funct
 * switches, so an ISA extension adds rows rather than cases.
 */
#pragma once

#include <cstdint>

#include "npu/Trace.h"
#include "npu/isa/Isa.h"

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

} /* namespace diollama::npu::gemmini */
