#include "npu/profiles/gemmini/GemminiDevice.h"
#include "npu/runtime/DeviceFactory.h"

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

std::unique_ptr<Device> construct(DeviceHost &host, const NpuConfig &config,
                                  const ProfileTiming &timing)
{
    const auto *t = std::any_cast<GemminiTiming>(&timing);
    if (!t)
        throw std::invalid_argument("gemmini profile requires GemminiTiming");
    return std::make_unique<GemminiDevice>(host, config, *t);
}

} // anonymous namespace

void register_profile(DeviceFactory &factory)
{
    factory.add("gemmini", {HostInterface::RoCC, configure, construct});
}

} // namespace diollama::npu::gemmini
