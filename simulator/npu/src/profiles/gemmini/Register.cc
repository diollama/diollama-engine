#include "npu/profiles/gemmini/GemminiDevice.h"
#include "npu/profiles/gemmini/GeneratedProfile.h"
#include "npu/profiles/potal/Isa.h"

#include <stdexcept>

namespace diollama::npu::gemmini
{
namespace
{

NpuConfig configure(const ProfileConfig &options)
{
    NpuConfig c = options.geometry;
    c.isa_revision = IsaRevision::GemminiAisaV1;
    if (options.precision) {
        const auto value = *options.precision;
        if (value == "int8")
            c.precision = Precision::Int8;
        else if (value == "fp32")
            c.precision = Precision::Fp32;
        else if (value == "fp16")
            c.precision = Precision::Fp16;
        else if (value == "bf16")
            c.precision = Precision::Bf16;
        else
            throw std::invalid_argument("precision must be int8, fp32, fp16 or bf16, not '" +
                                        std::string(value) + "'");
    }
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
        {Precision::Int8, Precision::Fp32, Precision::Fp16, Precision::Bf16},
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
    for (const auto &[edge, unit] : additions.edges) {
        if (!caps.edges.count(edge))
            throw std::invalid_argument("unsupported edge: " + edge.first + " -> " + edge.second);
        if (!additions.units.count(unit))
            throw std::invalid_argument("unknown edge unit: " + unit);
    }

    if (additions.pe && (!additions.pe->apply || !additions.pe->chains || !additions.units.count(additions.pe->unit)))
        throw std::invalid_argument("invalid PE operation: " + additions.pe->unit);
    additions.for_each_row_stage([&](const RowStage &stage) {
        if (!stage.apply || !additions.units.count(stage.unit))
            throw std::invalid_argument("invalid row stage: " + stage.unit);
    });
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
        return std::make_unique<GemminiDevice>(host, config, gemmini_timing(timing), data);
    };
    factory.add("gemmini@" + digest, std::move(profile));
}

} // namespace diollama::npu::gemmini
