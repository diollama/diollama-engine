#pragma once

#include <optional>

#include "npu/profiles/gemmini/Isa.h"
#include "npu/runtime/DeviceFactory.h"

namespace diollama::npu::gemmini
{

/* Non-stallable mesh output. Active lanes are the prefix [0, lanes).
 * The payload is borrowed only for the duration of the stage call. */
struct MeshRow
{
    int64_t *payload;
    uint32_t lanes;
    isa::LocalAddress destination;
    uint64_t sequence, parent;
    bool last;
    std::optional<uint64_t> completion;
};

struct MeshStage
{
    uint32_t latency = 0;
    void (*apply)(const MeshRow &) = nullptr;
    enum Mode { Tile, WsRows } mode = Tile;
};

inline std::set<ProfileEdge> insertion_edges()
{
    return {{"mesh.resp", "acc.write"}, {"spad.read", "mesh.a"},
            {"spad.read", "mesh.b"}, {"spad.read", "mesh.d"}};
}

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
    std::optional<MeshStage> mesh_to_acc;
    /* Throws std::invalid_argument for a geometry the units were not compiled for. */
    void (*check)(const NpuConfig &) = nullptr;
};

void register_generated(DeviceFactory &factory, const std::string &digest,
                        GeneratedProfile additions);

} // namespace diollama::npu::gemmini
