#pragma once

#include <array>
#include <optional>

#include "npu/profiles/gemmini/Isa.h"
#include "npu/runtime/DeviceFactory.h"

namespace diollama::npu::gemmini
{

/* Non-stallable mesh stream. Active lanes are the prefix [0, lanes).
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

struct InputStage
{
    uint32_t latency;
    void (*apply)(const MeshRow &);
    enum Guard { Always, WS, OS } guard = Always;
};

using InputStages = std::array<std::optional<InputStage>, 3>; // A, B, D

inline std::set<ProfileEdge> insertion_edges()
{
    return {{"mesh.resp", "acc.write"}, {"spad.read", "mesh.a"},
            {"spad.read", "mesh.b"}, {"spad.read", "mesh.d"},
            /* dma_to_local, by width; acc_to_store on full rows; store_to_dma on the rest. */
            {"dma.read", "spad.write"}, {"dma.read_full", "acc.write"},
            {"acc.read", "dma.write_full"}, {"store.out", "dma.write"},
            /* pe: from the partial sum of the PE above to the one below. */
            {"pe.partial", "pe.sum"}};
}

struct MemoryStage
{
    uint8_t funct;
    uint32_t dim, latency, entries, slots;
    bool (*apply)(const int64_t *, const int64_t *, bool, int64_t *);
};

/* A row at a place in the data path, for the duration of the stage call.
 * Values are canonical lanes: sign-extended integers, or raw fp32 bits. */
struct StageRow
{
    int64_t *payload;
    uint32_t lanes;
    bool     wide;         /* accumulator-width elements, else input-width   */
    uint32_t scale_bits;   /* the scale the base commands set at this place  */
    uint32_t setting;      /* the stage's own field; 0 only if it is `always` */
};

/* What a user adds at a place: a row function and its timing. The function
 * returns nullptr, or why the command faults. Unless the stage is `always`,
 * only commands whose setting is not 0 pass their rows through it, so a
 * program that does not know it keeps the base behaviour and ticks. */
struct RowStage
{
    std::string unit;
    uint32_t latency = 0;  /* cycles from a row's last element in to it out  */
    uint32_t rate = 0;     /* elements taken a cycle; 0 takes a whole row    */
    const char *(*apply)(const StageRow &) = nullptr;
    bool always = false;   /* with any program, asked for or not             */
    enum Rows { Any, Wide, Narrow } rows = Any;   /* the element width it is for */

    bool takes(uint32_t setting, bool wide) const
    {
        return (always || setting) && (rows == Any || (rows == Wide) == wide);
    }
};

/* One step of a pass: @a meets a row of the other operand in one row of PEs. */
struct PeRow
{
    int64_t        a;
    const int64_t *b;
    int64_t       *partial;   /* in: from the PE above; out: to the PE below */
    uint32_t       lanes;     /* always DIM: padding is zeros, and is computed */
    uint32_t       setting;   /* 0 only if the operation is `always` */
};

/* The operation of every PE, instead of partial + a * b, and whatever sits
 * on the partial sum between two PEs. The device wraps each step to the
 * array's output width, as the register behind a PE does. Setting:
 * CONFIG_EX rs1[15:10]; 0 is the base operation. The added registers are
 * on the path of every pass, whatever the setting. */
struct PeStage
{
    std::string unit;
    uint32_t hop_latency = 0;  /* cycles added between neighbouring PEs */
    void (*apply)(const PeRow &) = nullptr;
    bool always = false;       /* setting 0 selects it too */
};

/* Cycles a row of @dim elements occupies something that takes @rate a cycle. */
inline uint32_t row_cycles(uint32_t dim, uint32_t rate)
{
    return rate ? (dim + rate - 1) / rate : 1;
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
    InputStages spad_to_mesh{};
    std::optional<MemoryStage> memory;
    std::optional<PeStage> pe;
    /* MVIN rows, behind the scaler and before the local write. Setting: CONFIG_LD rs1[7:5]. */
    std::optional<RowStage> dma_to_local;
    /* MVOUT rows from ACC, behind the scaler and before pooling. Setting: CONFIG_ST rs1[17:12]. */
    std::optional<RowStage> acc_to_store;
    /* MVOUT rows from either memory, behind pooling and before the DMA. Setting: CONFIG_ST rs1[23:18]. */
    std::optional<RowStage> store_to_dma;

    template<class F>
    void for_each_row_stage(F f) const
    {
        for (const auto *stage : {&dma_to_local, &acc_to_store, &store_to_dma})
            if (*stage)
                f(**stage);
    }
    /* Throws std::invalid_argument for a geometry the units were not compiled for. */
    void (*check)(const NpuConfig &) = nullptr;
};

void register_generated(DeviceFactory &factory, const std::string &digest,
                        GeneratedProfile additions);

} // namespace diollama::npu::gemmini
