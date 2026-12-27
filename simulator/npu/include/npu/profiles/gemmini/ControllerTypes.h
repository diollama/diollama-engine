#pragma once

#include <cstdint>
#include <deque>
#include <optional>
#include <unordered_map>
#include <vector>

#include "npu/MemoryPort.h"
#include "npu/Time.h"
#include "npu/isa/Command.h"
#include "npu/profiles/gemmini/Isa.h"
#include "npu/profiles/gemmini/Footprint.h"
#include "npu/runtime/RowRange.h"

namespace diollama::npu::gemmini
{

/* ---- the command being executed ----------------------------------- */
enum class Phase : uint8_t { Idle, Start, Memory, Mesh, Finish };

struct Chunk                           /* one DMA request              */
{
    uint64_t address;
    uint32_t row;                      /* staging row index            */
    uint32_t offset;                   /* byte offset in that row      */
    uint32_t size;
    uint32_t packet_bytes;             /* aligned TL envelope, not payload */
};

enum class RowState { First, WaitFirst, Sending, Done };

struct Current
{
    bool     faulted = false;
    MemoryOp op      = MemoryOp::Read;

    /* MVIN destination, applied when the last read returns. */
    isa::MatrixOperand dst;
    uint32_t           elem_bits    = 0;
    bool               wide_mvin    = false; // LoadController.has_acc_bitwidth
    uint16_t           block_stride = 0;
    uint8_t            pixel_repeats = 1;
    std::optional<uint32_t> mvin_scale_bits;
    std::optional<uint32_t> block_scale_bits; // a design's own load_scale takes the rows

    std::vector<std::vector<uint8_t>>    rows;       /* staging buffers */
    std::deque<Chunk>                    to_submit;
    std::unordered_map<uint64_t, Chunk>  in_flight;  /* by request id   */
    RowState row_state = RowState::First;
    uint32_t requests_per_row = 1;     /* store blocks or pooling taps */
    uint32_t requests_sent = 0, requests_total = 0;
    uint32_t pending_returns = 0;
    Tick local_done = 0;
    struct Input {
        isa::MatrixOperand tile{};
        uint32_t sent = 0;
    };
    Input mesh[3]; // A, B, D; D reads rows in reverse order
    uint32_t mesh_rows = 0;
    bool from_acc = false, pooled = false;
    uint32_t stages = 0;               /* StageChain::Taken of its rows */
    uint32_t stages_out = 0;           /* MVOUT: and before the DMA     */
    std::deque<std::vector<uint32_t>> busy, busy_out;   /* MVOUT: by read, cycles in each stage */
    uint32_t stage_setting = 0, stage_scale_bits = 0;   /* MVIN, latched */
    bool     zero_fill = false, broadcast = false;
};

struct Queued
{
    RawCommand command;
    isa::Funct funct;
    uint64_t   parent = 0;             /* LOOP_WS that generated it    */
    Tick       accepted = 0;           /* trace only                   */
    uint8_t    copy = 0;               /* EncodedCommand::copy         */
};

/* Work a command's effect did (trace only, never read by the model).
 * Always value-initialize it ({}). */
struct Work
{
    uint64_t macs, spad_reads, spad_writes, acc_reads, acc_writes;

    Work &operator+=(const Work &o) noexcept
    {
        macs += o.macs;
        spad_reads += o.spad_reads;
        spad_writes += o.spad_writes;
        acc_reads += o.acc_reads;
        acc_writes += o.acc_writes;
        return *this;
    }
    Work operator-(const Work &o) const noexcept
    {
        return {macs - o.macs, spad_reads - o.spad_reads, spad_writes - o.spad_writes,
                acc_reads - o.acc_reads, acc_writes - o.acc_writes};
    }
};

/* ---- reservation station -------------------------------------------- */
struct Entry
{
    uint64_t seq;                      /* program order                */
    Queued   q;
    Queue    queue;
    runtime::RowRange opa;             /* dst if opa_is_dst, else src  */
    runtime::RowRange opb;             /* second source                */
    bool     opa_is_dst = false;
    runtime::RowRange opc{};           /* command-wide source row      */
    bool     issued     = false;
    bool     faulted    = false;
    Tick     earliest   = 0;           /* uncontended controller arrival */
    Work     work{};                   /* credited at effect time      */
};

/* One in-flight command slot of a controller. */
struct Slot
{
    Queue    queue     = Queue::Load;
    bool     busy      = false;
    Phase    phase     = Phase::Idle;
    Tick     event     = 0;            /* Start, Finish, or next DMA   */
    bool     pace_wait = false;        /* Memory: next request at event */
    uint64_t seq       = 0;
    Queued   q;
    Current  cur;
};

} /* namespace diollama::npu::gemmini */
