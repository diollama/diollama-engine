#pragma once

#include <stdexcept>

#include "npu/gemmini/Commands.h"
#include "npu/profiles/gemmini/ControllerTypes.h"

namespace diollama::npu::gemmini
{

enum class FieldSource { Constant, LoopRegister, ParentOperand, Geometry, Derived, PreservedConfig };
enum class EmissionKind { Plain, LoadInput, LoadWeight, LoadBias, PoolSet, PoolRestore, Pooled };

struct FieldBinding
{
    std::string_view name;
    FieldSource source;

    constexpr FieldBinding(std::string_view field, FieldSource from) : name(field), source(from) {}
};

struct EmissionSite
{
    isa::Funct funct;
    EmissionKind kind;
    std::initializer_list<FieldBinding> fields;
};

struct EmitterSpec
{
    std::initializer_list<EmissionSite> sites;

    constexpr const EmissionSite &site(isa::Funct funct, EmissionKind kind = EmissionKind::Plain) const
    {
        for (const auto &s : sites)
            if (s.funct == funct && s.kind == kind)
                return s;
        throw std::logic_error("undeclared loop emission site");
    }
};

constexpr bool validate(const EmitterSpec &spec, decltype(command_fields) &table = command_fields)
{
    for (const auto &site : spec.sites) {
        const bool store = site.kind == EmissionKind::PoolSet || site.kind == EmissionKind::PoolRestore;
        const auto config = store ? isa::ConfigKind::Store : isa::ConfigKind::Load;
        const CommandFields *row = nullptr;
        for (const auto &cmd : table)
            if (cmd.funct == site.funct && (cmd.funct != isa::Funct::Config || cmd.config == config))
                row = &cmd;
        if (!row || row->names.size() != site.fields.size())
            return false;
        for (const auto name : row->names) {
            unsigned matches = 0;
            for (const auto &binding : site.fields)
                matches += binding.name == name;
            if (matches != 1)
                return false;
        }
    }
    return spec.sites.size() != 0;
}

namespace emission
{
using isa::Funct;
using K = EmissionKind;
using S = FieldSource;

inline constexpr std::initializer_list<FieldBinding> transfer = {
    {"dram_addr", S::Derived}, {"local_addr", S::Derived}, {"cols", S::Derived}, {"rows", S::Derived}};
inline constexpr std::initializer_list<FieldBinding> preload = {
    {"b_addr", S::Derived}, {"b_cols", S::Derived}, {"b_rows", S::Derived},
    {"c_addr", S::Derived}, {"c_cols", S::Derived}, {"c_rows", S::Derived}};
inline constexpr std::initializer_list<FieldBinding> ws_compute = {
    {"a_addr", S::Derived}, {"a_cols", S::Derived}, {"a_rows", S::Derived},
    {"d_addr", S::Constant}, {"d_cols", S::Geometry}, {"d_rows", S::Geometry}};
inline constexpr std::initializer_list<FieldBinding> conv_compute = {
    {"a_addr", S::Derived}, {"a_cols", S::Derived}, {"a_rows", S::Derived},
    {"d_addr", S::Constant}, {"d_cols", S::Derived}, {"d_rows", S::Derived}};

inline constexpr EmitterSpec loop_ws{{
    {Funct::Mvin3, K::Plain, transfer},
    {Funct::Mvin, K::Plain, transfer},
    {Funct::Mvin2, K::Plain, {{"dram_addr", S::Derived}, {"local_addr", S::Derived},
                             {"cols", S::Derived}, {"rows", S::Geometry}}},
    {Funct::Preload, K::Plain, preload},
    {Funct::ComputePreloaded, K::Plain, ws_compute},
    {Funct::ComputeAccumulate, K::Plain, ws_compute},
    {Funct::Mvout, K::Plain, transfer},
}};

inline constexpr EmitterSpec loop_conv{{
    {Funct::Config, K::LoadBias,
     {{"kind", S::Constant}, {"shrink", S::Constant}, {"state_id", S::Constant},
      {"pixel_repeats", S::Constant}, {"block_stride", S::Derived},
      {"scale_bits", S::Constant}, {"dram_stride_bytes", S::Constant}}},
    {Funct::Config, K::LoadInput,
     {{"kind", S::Constant}, {"shrink", S::Constant}, {"state_id", S::Constant},
      {"pixel_repeats", S::ParentOperand}, {"block_stride", S::Derived},
      {"scale_bits", S::Constant}, {"dram_stride_bytes", S::Derived}}},
    {Funct::Config, K::LoadWeight,
     {{"kind", S::Constant}, {"shrink", S::Constant}, {"state_id", S::Constant},
      {"pixel_repeats", S::Constant}, {"block_stride", S::Derived},
      {"scale_bits", S::Constant}, {"dram_stride_bytes", S::Derived}}},
    {Funct::Mvin3, K::Plain, transfer},
    {Funct::Mvin, K::Plain, transfer},
    {Funct::Mvin2, K::Plain, transfer},
    {Funct::Preload, K::Plain, preload},
    {Funct::ComputePreloaded, K::Plain, conv_compute},
    {Funct::ComputeAccumulate, K::Plain, conv_compute},
    {Funct::Config, K::PoolSet,
     {{"kind", S::Constant}, {"activation", S::ParentOperand},
      {"pool_stride", S::LoopRegister}, {"pool_size", S::LoopRegister},
      {"upad", S::LoopRegister}, {"lpad", S::LoopRegister}, {"pool_out_dim", S::LoopRegister},
      {"porows", S::LoopRegister}, {"pocols", S::LoopRegister},
      {"orows", S::LoopRegister}, {"ocols", S::LoopRegister},
      {"dram_stride_bytes", S::Derived}, {"acc_scale_bits", S::PreservedConfig}}},
    {Funct::Mvout, K::Pooled, {{"dram_addr", S::Derived}, {"local_addr", S::Derived},
                              {"cols", S::Derived}, {"rows", S::Constant}}},
    {Funct::Config, K::PoolRestore,
     {{"kind", S::Constant}, {"activation", S::ParentOperand},
      {"pool_stride", S::Constant}, {"pool_size", S::Constant},
      {"upad", S::Constant}, {"lpad", S::Constant}, {"pool_out_dim", S::Constant},
      {"porows", S::Constant}, {"pocols", S::Constant},
      {"orows", S::Constant}, {"ocols", S::Constant},
      {"dram_stride_bytes", S::Derived}, {"acc_scale_bits", S::PreservedConfig}}},
    {Funct::Mvout, K::Plain, transfer},
}};

static_assert(validate(loop_ws), "LOOP_WS field sources incomplete");
static_assert(validate(loop_conv), "LOOP_CONV field sources incomplete");
} // namespace emission

struct EmissionSink
{
    std::deque<Queued> &generated;
    uint64_t &next_internal;
    const RawCommand &parent;

    void emit(const EmissionSite &site, uint64_t rs1, uint64_t rs2);
};

} /* namespace diollama::npu::gemmini */
