#include <set>
#include "npu/profiles/gemmini/Commands.h"
#include "npu/profiles/gemmini/GemminiDevice.h"
#include "npu/profiles/gemmini/GeneratedProfile.h"
#include "npu/profiles/potal/Isa.h"

#include <cstdio>
#include <stdexcept>
#include <string_view>

namespace diollama::npu::gemmini
{
namespace
{

/* fp32, fp16, bf16, or fp<exponent bits>_<significand bits> as Chisel's Float(e, s) has them. */
Precision float_type(std::string_view name)
{
    if (name == "fp32")
        return Precision::Fp32;
    if (name == "fp16")
        return Precision::Fp16;
    if (name == "bf16")
        return Precision::Bf16;
    const std::string text(name);
    unsigned exponent = 0, significand = 0;
    int read = 0;
    if (std::sscanf(text.c_str(), "fp%2u_%2u%n", &exponent, &significand, &read) == 2 &&
        std::size_t(read) == text.size())
        return {uint8_t(exponent), uint8_t(significand)};
    throw std::invalid_argument("precision must be int8, fp32, fp16, bf16 or fp<exponent>_<significand>, not '" +
                                text + "'");
}

/* int8, or the types of the inputs, the array's results and the accumulator, a colon between them.
 * The results are as the inputs and the accumulator is fp32 where they are left out. A float is as wide as it says. */
void set_types(NpuConfig &c, std::string_view value)
{
    if (value == "int8")
        return;
    std::string_view names[3] = {value, {}, {}};
    for (int i = 0; i < 2; ++i)
        if (const auto at = names[i].find(':'); at != std::string_view::npos) {
            names[i + 1] = names[i].substr(at + 1);
            names[i] = names[i].substr(0, at);
        }
    c.precision = float_type(names[0]);
    if (!names[1].empty())
        c.array_output = float_type(names[1]);
    if (!names[2].empty())
        c.accumulator = float_type(names[2]);
    c.input_bits = c.precision.bits();
    c.array_output_bits = c.output_type().bits();
    c.accumulator_bits = c.accumulator.bits();
}

NpuConfig configure(const ProfileConfig &options)
{
    NpuConfig c = options.geometry;
    c.isa_revision = IsaRevision::GemminiAisaV1;
    if (options.precision)
        set_types(c, *options.precision);
    if (options.dataflow) {
        const auto value = *options.dataflow;
        if (value == "both")
            c.dataflow = Dataflow::Both;
        else if (value == "ws")
            c.dataflow = Dataflow::WeightStationary;
        else if (value == "os")
            c.dataflow = Dataflow::OutputStationary;
        else
            throw std::invalid_argument("dataflow must be both, ws or os, not '" +
                                        std::string(value) + "'");
    }
    c.validate_gemmini();
    return c;
}

const GemminiTiming &gemmini_timing(const ProfileTiming &timing)
{
    const auto *t = std::any_cast<GemminiTiming>(&timing);
    if (!t)
        throw std::invalid_argument("gemmini profile requires GemminiTiming");
    return *t;
}

std::unique_ptr<Device> construct(DeviceHost &host, const NpuConfig &config,
                                  const ProfileTiming &timing)
{
    return std::make_unique<GemminiDevice>(host, config, gemmini_timing(timing));
}

} // anonymous namespace

void register_profile(DeviceFactory &factory)
{
    ProfileCapabilities caps{
        HostInterface::RoCC,
        insertion_edges(),
        true,
        true};
    factory.add("gemmini", {caps, configure, construct});
}

void register_generated(DeviceFactory &factory, const std::string &digest,
                        GeneratedProfile additions)
{
    if (digest.empty() || digest.find('@') != std::string::npos)
        throw std::invalid_argument("invalid Gemmini profile digest");

    auto profile = factory.profile("gemmini");
    const auto &caps = profile.capabilities;
    if (!caps.command_extensions && !additions.descriptors.empty())
        throw std::invalid_argument("unsupported command extensions");
    if (additions.units.count(""))
        throw std::invalid_argument("empty generated unit name");
    for (const auto &[funct, desc] : additions.descriptors) {
        if (funct >= 128 || isa::is_base_funct(isa::Funct(funct)) ||
            potal::is_extension(potal::Funct(funct)))
            throw std::invalid_argument("unavailable funct7: " + std::to_string(funct));
        if (desc.name.empty() || !additions.units.count(desc.unit))
            throw std::invalid_argument("invalid command descriptor for unit: " + desc.unit);
    }
    std::set<uint8_t> moved, numbered, copies;
    for (const auto &encoded : additions.encodings)
        for (const auto &part : encoded.parts)
            if (!encoded.copy)
                moved.insert(part.base);
    for (const auto &encoded : additions.encodings) {
        const auto refuse_encoding = [&](const char *why) {
            throw std::invalid_argument("command encoding with funct7 " + std::to_string(encoded.funct) + ": " + why);
        };
        const auto &parts = encoded.parts;
        if (encoded.funct >= 128 || !numbered.insert(encoded.funct).second || additions.descriptors.count(encoded.funct) ||
            (isa::is_base_funct(isa::Funct(encoded.funct)) && !moved.count(encoded.funct)))
            refuse_encoding("the number is taken");
        if (parts.empty())
            refuse_encoding("no base command");
        if (encoded.copy) {
            const auto kind = command_spec(isa::Funct(parts.front().base)).kind;
            if (parts.size() != 1 || (kind != CommandKind::Load && kind != CommandKind::Store))
                refuse_encoding("a copy is of one load or store");
            if (encoded.copy > 32 || encoded.name.empty() || !copies.insert(encoded.copy).second)
                refuse_encoding("a copy has a name, and a number from 1 to 32 of its own");
        }
        uint64_t taken[2] = {};
        for (const auto &part : parts) {
            const auto kind = command_spec(isa::Funct(part.base)).kind;
            const bool config = kind == CommandKind::Config;
            if (!isa::is_base_funct(isa::Funct(part.base)) || kind == CommandKind::Counter || config != (part.config >= 0))
                refuse_encoding("not a base command it can hold");
            if (parts.size() > 1 && !config && &part != &parts.back() && kind != CommandKind::LoopWsConfig)
                refuse_encoding("only the last base command of several may be more than a loop's state");
            if (config && parts.front().config < 0)
                refuse_encoding("CONFIG is held alone");
            uint64_t own[2] = {}, base[2] = {};
            for (const auto &f : part.fields) {
                const unsigned width = f.width ? f.width : 1;
                if (f.base_reg < 1 || f.base_reg > 2 || f.base_low + width > 64 ||
                    (f.width && (f.reg < 1 || f.reg > 2 || f.low + f.width > 64)))
                    refuse_encoding("a field leaves the operands");
                if (!f.width)
                    continue;
                const uint64_t bits = f.width < 64 ? (uint64_t{1} << f.width) - 1 : UINT64_MAX;
                if ((own[f.reg - 1] & bits << f.low) || (!config && (taken[f.reg - 1] & bits << f.low)) ||
                    (base[f.base_reg - 1] & bits << f.base_low))
                    refuse_encoding("fields overlap");
                own[f.reg - 1] |= bits << f.low;
                base[f.base_reg - 1] |= bits << f.base_low;
            }
            taken[0] |= own[0];
            taken[1] |= own[1];
        }
    }
    for (const auto &[edge, unit] : additions.edges) {
        if (!caps.edges.count(edge))
            throw std::invalid_argument("unsupported edge: " + edge.first + " -> " + edge.second);
        if (!additions.units.count(unit))
            throw std::invalid_argument("unknown edge unit: " + unit);
    }

    if (additions.pe && (!additions.pe->apply || !additions.pe->chains || !additions.units.count(additions.pe->unit)))
        throw std::invalid_argument("invalid PE operation: " + additions.pe->unit);
    for (const auto *block : {&additions.load_scale, &additions.output_scale, &additions.accumulate, &additions.pool,
                              &additions.transposer})
        if (*block && (!(*block)->apply || !additions.units.count((*block)->unit) ||
                       ((*block)->latency && block != &additions.output_scale)))
            throw std::invalid_argument("invalid block: " + (*block)->unit);
    for (const auto *path : {&additions.spad_read, &additions.spad_write, &additions.acc_read, &additions.acc_write})
        for (const auto &stage : *path)
            if (!stage.apply || !stage.banks || !additions.units.count(stage.unit))
                throw std::invalid_argument("invalid bank stage: " + stage.unit);
    additions.for_each_row_stage([&](const RowStage &stage) {
        if (!stage.apply || !additions.units.count(stage.unit))
            throw std::invalid_argument("invalid row stage: " + stage.unit);
    });
    for (const auto *stages : {&additions.mesh_to_acc, &additions.dma_to_local})
        for (const auto &stage : *stages)
            if (stage.busy)
                throw std::invalid_argument(stage.unit + ": time by value is for the array's inputs and stores");
    for (const auto *stages : {&additions.mesh_to_acc, &additions.dma_to_local, &additions.acc_to_store, &additions.store_to_dma})
        for (const auto &stage : *stages)
            if (stage.queue)
                throw std::invalid_argument(stage.unit + ": only a stage on an input of the array has a FIFO");
    for (const auto &stages : additions.spad_to_mesh)
        if (std::count_if(stages.begin(), stages.end(), [](const RowStage &stage) { return stage.queue != 0; }) > 1)
            throw std::invalid_argument("one FIFO at each input of the array");
    const auto refuse = [](const Stages &stages, bool array) {
        if (stages.size() > 32)
            throw std::invalid_argument("more than 32 stages at one place");
        for (const auto &stage : stages)
            if (array ? stage.rate || !stage.always : stage.flow != RowStage::Both)
                throw std::invalid_argument(stage.unit + (array ? ": a stage on an array wire takes every row, one a cycle"
                                                                : ": only array wires know the dataflow"));
    };
    for (const auto *stages : {&additions.mesh_to_acc, &additions.spad_to_mesh[0], &additions.spad_to_mesh[1],
                               &additions.spad_to_mesh[2]})
        refuse(*stages, true);
    for (const auto *stages : {&additions.dma_to_local, &additions.acc_to_store, &additions.store_to_dma})
        refuse(*stages, false);
    if (additions.memory) {
        const auto &m = *additions.memory;
        if (!additions.descriptors.count(m.funct) || !m.apply || !m.entries || !m.slots || !m.latency)
            throw std::invalid_argument("invalid memory unit");
        const auto each = std::count_if(m.reads.begin(), m.reads.end(),
                                        [](const UnitPort &p) { return p.rows == UnitPort::Each; });
        if (m.reads.size() > 2 || !each || m.write.rows != UnitPort::Each ||
            (m.write.accumulate && m.write.memory != UnitPort::Acc))
            throw std::invalid_argument("a memory unit reads one or two rows a step and writes one");
        unsigned dram = m.write.memory == UnitPort::Dram;
        for (const auto &port : m.reads)
            dram += port.memory == UnitPort::Dram ? 1 + (port.rows == UnitPort::Once) : 0;
        if (dram > 1)
            throw std::invalid_argument("a memory unit has one port on main memory, for the rows it streams");
        std::vector<CommandField> fields = m.fields;
        fields.insert(fields.end(), {m.rows, m.write.start});
        for (const auto &port : m.reads)
            fields.push_back(port.start);
        uint64_t taken[2] = {};
        for (const auto &f : fields) {
            if (f.reg < 1 || f.reg > 2 || !f.width || f.low + f.width > 64 || (taken[f.reg - 1] & f.mask()))
                throw std::invalid_argument("a memory unit's command fields leave the operands or overlap");
            taken[f.reg - 1] |= f.mask();
        }
        if (additions.units.size() == 1 && additions.mesh_to_acc.empty() && additions.edges.empty())
            profile.capabilities.additive_track = {m.dim, additions.descriptors.at(m.funct).unit};
    }
    auto data = std::make_shared<const GeneratedProfile>(std::move(additions));
    profile.construct = [data](DeviceHost &host, const NpuConfig &config, const ProfileTiming &timing) {
        if (data->check)
            data->check(config);
        NpuConfig own = config;
        if (data->array_output_bits)
            own.array_output_bits = data->array_output_bits;
        own.validate_gemmini();
        if (data->accumulator_bits && (data->accumulator_bits < own.array_output_bits ||
                                       data->accumulator_bits > own.accumulator_bits || own.is_float()))
            throw std::invalid_argument("an accumulator holds the sums of an int8 array, in the base's bits at most");
        return std::make_unique<GemminiDevice>(host, own, gemmini_timing(timing), data);
    };
    factory.add("gemmini@" + digest, std::move(profile));
}

} // namespace diollama::npu::gemmini
