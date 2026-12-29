#pragma once

#include <array>
#include <functional>
#include <map>
#include <optional>
#include <vector>

#include "npu/profiles/gemmini/Isa.h"
#include "npu/profiles/gemmini/LocalPortRequests.h"
#include "npu/runtime/DeviceFactory.h"

namespace diollama::npu::gemmini
{

inline std::set<ProfileEdge> insertion_edges()
{
    return {{"mesh.resp", "acc.write"}, {"spad.read", "mesh.a"},
            {"spad.read", "mesh.b"}, {"spad.read", "mesh.d"},
            /* dma_to_local, by width; acc_to_store on full rows; store_to_dma on the rest. */
            {"dma.read", "spad.write"}, {"dma.read_full", "acc.write"},
            {"acc.read", "dma.write_full"}, {"store.out", "dma.write"},
            /* pe: from the partial sum of the PE above to the one below. */
            {"pe.partial", "pe.sum"},
            /* Inside blocks of the base: load_scale and output_scale. */
            {"load.row", "load.scaled"}, {"output.row", "output.scaled"},
            {"pool.row", "pool.out"}, {"transposer.row", "transposer.out"},
            /* Between the cells of a bank and what uses it: spad_write and acc_write, spad_read and acc_read by user. */
            {"spad.in", "spad.kept"}, {"spad.cells", "spad.a"}, {"spad.cells", "spad.b"},
            {"spad.cells", "spad.d"}, {"spad.cells", "spad.store"},
            {"acc.in", "acc.kept"}, {"acc.cells", "acc.array"}, {"acc.cells", "acc.store"}};
}

/* Bits of a command's two operands. */
struct CommandField
{
    uint8_t reg, low, width;   /* rs1 or rs2 */

    uint64_t mask() const { return (width < 64 ? (uint64_t{1} << width) - 1 : ~uint64_t{0}) << low; }
    uint64_t of(const RawCommand &cmd) const { return ((reg == 1 ? cmd.rs1 : cmd.rs2) & mask()) >> low; }
};

/* Rows a unit's command names, from the row in @start on; in main memory, from
 * the byte address there on, one after the other. */
struct UnitPort
{
    enum Memory { Spad, Acc, Dram } memory;
    CommandField start;
    enum Rows { Each, Once } rows = Each;   /* Once: one row, read first and kept for the command */
    bool finite = false;                    /* read: fp32 values, and none may be inf or NaN      */
    bool accumulate = false;                /* write: add to the ACC row that is there            */
    enum Element { I8, I32, Fp32, Fp16, Bf16 } element = I8;   /* of a row in main memory */

    uint32_t bytes() const { return element == I8 ? 1 : element == Fp16 || element == Bf16 ? 2 : 4; }
};

/* One step of a unit's command, for the duration of the call. */
struct UnitRow
{
    const int64_t *const *in;   /* a row of each read port, in the ports' order           */
    int64_t        *out;        /* the row to write; what a reducing unit leaves on @last */
    int64_t        *state;      /* the unit's words, zero when the command starts         */
    const uint64_t *fields;     /* the command's own fields                               */
    uint32_t        index;
    bool            last;
};

/* A unit with a command of its own: it reads rows of the local memories, and
 * writes one for each, or one for all. One of its ports may be main memory,
 * over the DMA's channels, in no order with other commands' accesses there:
 * a FENCE gives that, as for MVIN and MVOUT. Rows enter one a cycle as the ports
 * allow. Its state lives for one command, so nothing is lost where a run is cut. */
struct MemoryUnit
{
    uint8_t funct;
    uint32_t dim, latency, entries, slots;
    std::vector<UnitPort> reads;        /* one or two; at least one `Each` */
    UnitPort write;
    CommandField rows;
    std::vector<CommandField> fields;
    uint32_t state = 0;                 /* words   */
    bool reduces = false;               /* one row out, after the last one in */
    /* nullptr, or why the command faults. */
    std::function<const char *(const UnitRow &)> apply{};
};

/* A row at a place in the data path, for the duration of the stage call.
 * Values are canonical lanes: sign-extended integers, or raw fp bits of the element's type. */
struct StageRow
{
    int64_t *payload;
    uint32_t lanes;
    bool     wide;         /* accumulator-width elements, else input-width   */
    uint32_t scale_bits;   /* the scale the base commands set at this place  */
    uint32_t setting;      /* the stage's own field; 0 only if it is `always` */
    uint32_t index = 0;    /* rows of this command that went before          */
    int64_t *state = nullptr;   /* the stage's words, as the row before left them; not cleared at index 0 */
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
    enum Flow { Both, WS, OS } flow = Both;       /* array wires: the dataflow   */
    /* Loads and stores whose rows it takes: bit n is base funct7 n, bit 31 + n the design's
     * n-th copy of a command. 0 takes all. */
    uint64_t commands = 0;
    uint32_t state = 0;    /* words it keeps from a row to the next, of one command */
    /* The cycles a row occupies the stage, 1 or more, by its values as it arrives; replaces
     * @rate. Only where they are known in time: on the array's inputs and on stores. */
    uint32_t (*busy)(const StageRow &) = nullptr;
    /* On the array's inputs: the rows a FIFO in front of the stage holds. When it is full the
     * scratchpad is not read for it. 0: any number. */
    uint32_t queue = 0;

    bool takes(uint32_t setting, bool wide, bool weight_stationary) const
    {
        return (always || setting) && (rows == Any || (rows == Wide) == wide) &&
               (flow == Both || (flow == WS) == weight_stationary);
    }
    bool serves(isa::Funct funct, uint8_t copy) const
    {
        return !commands || commands >> (copy ? 31u + copy : uint32_t(funct)) & 1;
    }
};

using Stages = std::vector<RowStage>;   /* in the order a row meets them */

/* One step of a pass: @a meets a row of the other operand in one row of PEs. */
struct PeRow
{
    int64_t        a;
    const int64_t *b;
    int64_t       *partial;   /* in: from the PE above; out: to the PE below */
    uint32_t       lanes;     /* always DIM: padding is zeros, and is computed */
    uint32_t       setting;   /* 0 only if the operation is `always` */
    bool           ws;        /* b holds weights and partial moves; under OS partial stays */
    uint32_t       row = 0;   /* the PEs' row in the array, from the top; lane j is column j */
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
    std::function<void(const PeRow &)> apply{};
    bool always = false;       /* setting 0 selects it too */
    int32_t extra_cycles = 0;  /* added once to a pass: its depth beyond the base array's */
    /* WS: a sum goes on to the PE this many rows down. That many run in a column, the
     * first from the bias and the rest from zero, and are added under the array. */
    uint32_t chains = 1;
    /* Passes in the array at once; 0 keeps the base's. MeshWithDelays has five for each register
     * a row meets in a PE, tile_latency + 1 over the PEs of a tile, and never fewer than five. */
    uint32_t in_flight = 0;
    /* OS: what a sum of the PEs in row @row is once it has left the array, instead of a rounding shift and
     * a clip to the sums' width. It passes the PEs below on its way, each of which does to it what it does. */
    void (*result)(int64_t *sums, uint32_t lanes, uint32_t row, uint32_t shift, uint32_t setting) = nullptr;
};

/* A row in a block of the base, for the duration of the call. */
struct BlockRow
{
    int64_t       *payload;     /* the row that enters, and what leaves          */
    const int64_t *stored;      /* acc_write: the row that is there; pool: the result so far; else null */
    uint32_t       lanes;
    uint32_t       scale_bits;  /* the scale the command set, 1.0 by default     */
    bool           relu;        /* output_scale: CONFIG asks for the activation  */
    bool           accumulate = false;   /* acc_write: the command adds to what is there */
};

/* What a block of the base computes, instead of its own function. The block keeps its place and
 * its timing; only the scaler of the output can be made deeper. The function returns nullptr, or
 * why the command faults. */
struct Block
{
    std::string unit;
    uint32_t latency = 0;
    const char *(*apply)(const BlockRow &) = nullptr;
};

/* What a row passes between the cells of a bank and what uses it. */
struct BankStage
{
    std::string unit;
    const char *(*apply)(const BlockRow &) = nullptr;   /* may not refuse a row */
    uint64_t banks = ~uint64_t{0};                      /* bit n: bank n; all ones: every bank */
    uint32_t users = ~uint32_t{0};                      /* bit n: BankUser n, of a read */

    bool serves(uint64_t bank, unsigned user) const
    {
        return (!~banks || (bank < 64 && banks >> bank & 1)) && (users >> user & 1);
    }
};

/* Cycles a row of @dim elements occupies something that takes @rate a cycle. */
inline uint32_t row_cycles(uint32_t dim, uint32_t rate)
{
    return rate ? (dim + rate - 1) / rate : 1;
}

/* Where a design's command carries one field of a base command: @width bits at @low of @reg
 * (1 rs1, 2 rs2). Width 0: the command does not carry it, and it is always @fixed. */
struct FieldPlace
{
    uint8_t  reg, low, width;
    uint8_t  base_reg, base_low;
    uint64_t fixed = 0;
};

/* A base command as a design's command holds it. CONFIG has one per kind. */
struct EncodedPart
{
    uint8_t                 base;            /* its base funct7 */
    int                     config = -1;     /* the kind, for CONFIG */
    std::vector<FieldPlace> fields;
};

/* A command of the design's own instruction set. The device turns it into base commands where
 * it enters, so all behind that point, the loops' own commands included, is the base's. More
 * than one part besides CONFIG's kinds: the command does them in order, all but the last only
 * setting the state of a loop. */
struct EncodedCommand
{
    uint8_t                  funct;
    std::vector<EncodedPart> parts;
    /* From 1 on: a copy of a load or store under this name, beside the command itself. It
     * does the same but for the stages that tell the two apart. */
    uint8_t                  copy = 0;
    std::string              name = {};
};

/* Additions, and a design's own encoding of base commands. The base command table and
 * built-in units remain shared. */
struct GeneratedProfile
{
    struct Descriptor
    {
        std::string name;
        std::string unit;
    };

    std::map<uint8_t, Descriptor> descriptors; // RoCC funct7
    std::vector<EncodedCommand> encodings;     // a base command in none keeps its base form
    std::set<std::string> units;
    std::multimap<ProfileEdge, std::string> edges;  // insertion edge -> its units
    /* Array wires carry no setting, so their stages are `always`, and take a row a cycle.
     * Rows of the result, before the accumulator. With a stage for WS alone they are
     * written one a cycle; otherwise the tile lands at once, as in the base design. */
    Stages mesh_to_acc;
    std::array<Stages, 3> spad_to_mesh;             // SPAD rows to A, B and D
    std::optional<MemoryUnit> memory;
    std::optional<PeStage> pe;
    /* Bits of spatialArrayOutputType, the sums between PEs; 0 keeps the base's. No program sees them. */
    uint32_t array_output_bits = 0;
    /* Bits of accType that an accumulator bank keeps; 0 is all of the base's. Main memory has the base's. */
    uint32_t accumulator_bits = 0;
    /* Rows of the input width that a load reads: scaled and clipped, before dma_to_local. */
    std::optional<Block> load_scale;
    /* Rows of the accumulator on their way out at the input width: activation, scale, clip. */
    std::optional<Block> output_scale;
    /* MVOUT with pooling: a further sample of a window and the result so far, which the first
     * sample starts. No latency. */
    std::optional<Block> pool;
    /* Rows of DIM elements, padding too, where the transposer takes them. WS: A or D when they are
     * transposed; OS: A unless it is, and a transposed B. No latency: it holds a tile anyway. */
    std::optional<Block> transposer;
    std::vector<BankStage> spad_read, spad_write, acc_read;
    /* What a bank of the accumulator keeps of the row that comes, of the one that is there and of whether the
     * command accumulates: the first that serves a bank is all its writes do. */
    std::vector<BankStage> acc_write;
    /* Registers behind the banks' read ports, on a store's way; on the array's they are stages. */
    uint32_t spad_read_latency = 0;
    bool spad_interleaved = false;                  /* DIM rows a bank, in turn, not one bank after another */
    /* The rows of each bank, one after another, for banks that are not alike; empty for the base's. A memory
     * has as many rows as ever, so no program sees how they are divided. */
    std::vector<uint32_t> spad_banks, acc_banks;
    /* Or the bank of every row, as runs of rows: where each starts, and its bank. */
    std::vector<std::pair<uint32_t, uint32_t>> spad_rows, acc_rows;
    /* Of each scratchpad bank, the port that A, B, D and what writes are on. Those on one port wait for
     * one another. Empty: a bank has one port, for all of them. */
    std::vector<SpadWires> spad_wires;
    /* LOOP_WS puts B into the other half of the scratchpad than its A. Programs keep an operand from one
     * loop to the next by naming halves, so each still has two, and only which pair makes a loop changes. */
    bool loop_ws_apart = false;
    /* MVIN rows, behind the scaler and before the local write. Setting: CONFIG_LD rs1[7:5]. */
    Stages dma_to_local;
    /* MVOUT rows from ACC, behind the scaler and before pooling. Setting: CONFIG_ST rs1[17:12]. */
    Stages acc_to_store;
    /* MVOUT rows from either memory, behind pooling and before the DMA. Setting: CONFIG_ST rs1[23:18]. */
    Stages store_to_dma;

    template<class F>
    void for_each_row_stage(F f) const
    {
        for (const auto *stages : {&mesh_to_acc, &spad_to_mesh[0], &spad_to_mesh[1], &spad_to_mesh[2],
                                   &dma_to_local, &acc_to_store, &store_to_dma})
            for (const auto &stage : *stages)
                f(stage);
    }
    /* Throws std::invalid_argument for a geometry the units were not compiled for. */
    void (*check)(const NpuConfig &) = nullptr;
};

void register_generated(DeviceFactory &factory, const std::string &digest,
                        GeneratedProfile additions);

} // namespace diollama::npu::gemmini
