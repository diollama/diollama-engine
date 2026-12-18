#include "npu/gemmini/Commands.h"

#include <array>
#include <cstddef>

namespace diollama::npu::gemmini
{
namespace
{

using isa::Funct;
using K = CommandKind;

constexpr CommandSpec rows[] = {
    {Funct::Mvin,              "MVIN",                Unit::Load,    K::Load,           0},
    {Funct::Mvin2,             "MVIN2",               Unit::Load,    K::Load,           1},
    {Funct::Mvin3,             "MVIN3",               Unit::Load,    K::Load,           2},
    {Funct::Mvout,             "MVOUT",               Unit::Store,   K::Store,          0},
    {Funct::Preload,           "PRELOAD",             Unit::Execute, K::Preload,        0},
    {Funct::ComputePreloaded,  "COMPUTE_PRELOADED",   Unit::Execute, K::Compute,        0},
    {Funct::ComputeAccumulate, "COMPUTE_ACCUMULATED", Unit::Execute, K::Compute,        0},
    {Funct::Config,            "CONFIG",              Unit::Config,  K::Config,         0},
    {Funct::Flush,             "FLUSH",               Unit::Config,  K::Flush,          0},
    {Funct::LoopWs,            "LOOP_WS",             Unit::Config,  K::LoopWs,         0},
    {Funct::LoopWsBounds,      "LOOP_WS_CONFIG",      Unit::Config,  K::LoopWsConfig,   0},
    {Funct::LoopWsAddrsAB,     "LOOP_WS_CONFIG",      Unit::Config,  K::LoopWsConfig,   0},
    {Funct::LoopWsAddrsDC,     "LOOP_WS_CONFIG",      Unit::Config,  K::LoopWsConfig,   0},
    {Funct::LoopWsStridesAB,   "LOOP_WS_CONFIG",      Unit::Config,  K::LoopWsConfig,   0},
    {Funct::LoopWsStridesDC,   "LOOP_WS_CONFIG",      Unit::Config,  K::LoopWsConfig,   0},
    {Funct::LoopConvWs,        "LOOP_CONV_WS",        Unit::Config,  K::LoopConvWs,     0},
    {Funct::LoopConvConfig1,   "LOOP_CONV_CONFIG",    Unit::Config,  K::LoopConvConfig, 0},
    {Funct::LoopConvConfig2,   "LOOP_CONV_CONFIG",    Unit::Config,  K::LoopConvConfig, 0},
    {Funct::LoopConvConfig3,   "LOOP_CONV_CONFIG",    Unit::Config,  K::LoopConvConfig, 0},
    {Funct::LoopConvConfig4,   "LOOP_CONV_CONFIG",    Unit::Config,  K::LoopConvConfig, 0},
    {Funct::LoopConvConfig5,   "LOOP_CONV_CONFIG",    Unit::Config,  K::LoopConvConfig, 0},
    {Funct::LoopConvConfig6,   "LOOP_CONV_CONFIG",    Unit::Config,  K::LoopConvConfig, 0},
    {Funct::Counter,           "COUNTER",             Unit::Config,  K::Counter,        0},
};

constexpr std::size_t FUNCTS = 128;

constexpr std::array<CommandSpec, FUNCTS> build_table()
{
    std::array<CommandSpec, FUNCTS> table{};
    for (std::size_t f = 0; f < FUNCTS; ++f)
        table[f] = {Funct(f), "OTHER", Unit::Config, K::Unknown, 0};
    for (const CommandSpec &row : rows)
        table[std::size_t(row.funct)] = row;
    return table;
}

constexpr std::array<CommandSpec, FUNCTS> table = build_table();

} /* namespace */

const CommandSpec &command_spec(isa::Funct funct)
{
    return table[std::size_t(funct) % FUNCTS];
}

} /* namespace diollama::npu::gemmini */
