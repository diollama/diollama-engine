#pragma once

#include "npu/runtime/DeviceFactory.h"

namespace diollama::npu::gemmini
{

/* Additions only. The base command table and built-in units remain shared. */
struct GeneratedProfile
{
    struct Descriptor
    {
        std::string name;
        std::string unit;
    };

    std::map<uint8_t, Descriptor> descriptors; // RoCC funct7
    std::set<std::string> units;
    std::map<ProfileEdge, std::string> edges;  // insertion edge -> unit
};

void register_generated(DeviceFactory &factory, const std::string &digest,
                        GeneratedProfile additions);

} // namespace diollama::npu::gemmini
