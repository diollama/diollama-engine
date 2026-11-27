/*
 * GemminiDevice.h - first Gemmini model: functional WS path, serial timing.
 *
 * Supported commands (Gemmini RTL 185293e semantics, isa-contract.md):
 *
 *   CONFIG_EX / CONFIG_LD / CONFIG_ST   state updates
 *   MVIN / MVIN2 / MVIN3                DRAM -> SPAD or ACC, real payload
 *   MVOUT                               SPAD or ACC -> DRAM, real payload
 *   PRELOAD, COMPUTE_PRELOADED,         weight-stationary matrix multiply
 *   COMPUTE_ACCUMULATE                  into the accumulator
 *   FLUSH                               no effect (no TLB is modeled)
 *
 * Anything else, or a supported command in a configuration this model
 * does not reproduce yet, raises a ModelFault and is dropped. The model
 * never invents a result for behavior it does not implement.
 *
 * Timing is deliberately simple and NOT calibrated: commands run one at a
 * time in program order; DMA goes through the MemoryPort at the host's
 * latency; CONFIG/PRELOAD/COMPUTE take the cycle counts in GemminiTiming.
 * The reservation station, LD/EX/ST overlap and bank conflicts come with
 * the timing model (SIM 2C). Functional results are already exact.
 */
#pragma once

#include <cstdint>
#include <deque>
#include <optional>
#include <unordered_map>
#include <vector>

#include "npu/Device.h"
#include "npu/LocalMemory.h"
#include "npu/NpuConfig.h"
#include "npu/isa/Decoder.h"

namespace socmulator::npu::gemmini
{

/*
 * GemminiTiming - every timing number the model uses, supplied by the
 * caller. None has a default: these are placeholders until calibrated
 * against RTL, and they must be visible in every experiment record.
 */
struct GemminiTiming
{
    Clock    clock;                       /* NPU clock domain                  */
    uint32_t command_queue_depth    = 0;  /* commands buffered before Stall    */
    uint32_t dma_requests_in_flight = 0;  /* MemoryPort capacity               */
    uint32_t config_cycles          = 0;  /* CONFIG_* latency                  */
    uint32_t preload_cycles_per_row = 0;  /* PRELOAD, per weight row           */
    uint32_t compute_fixed_cycles   = 0;  /* COMPUTE pipeline fill/drain       */
    uint32_t compute_cycles_per_row = 0;  /* COMPUTE, per A row                */
};

class GemminiDevice final : public Device
{
public:
    GemminiDevice(DeviceHost &host, const NpuConfig &config, const GemminiTiming &timing);

    /* Read-only view of SPAD/ACC, for tests and debugging. */
    const LocalMemory &local_memory() const noexcept { return mem_; }

private:
    /* ---- Device hooks ------------------------------------------------- */
    Accept              accept(const RawCommand &command) override;
    std::optional<Tick> next_event() const override;
    void                process_event() override;
    void                memory_responded() override;
    bool                work_pending() const override { return !queue_.empty(); }

    /* ---- architectural state set by CONFIG ---------------------------- */
    struct LoadState                       /* one per MVIN, MVIN2, MVIN3   */
    {
        bool     valid        = false;
        bool     shrink       = false;
        uint16_t block_stride = 0;
        uint64_t stride       = 0;         /* DRAM bytes between rows      */
    };

    struct StoreState
    {
        bool                    valid      = false;
        uint8_t                 activation = 0;
        uint32_t                stride     = 0;
        std::optional<uint32_t> acc_scale_bits;
    };

    struct ExecState
    {
        bool     valid             = false;
        bool     weight_stationary = false;
        uint16_t a_stride          = 0;
        uint16_t c_stride          = 0;
    };

    struct Preloaded                       /* staged by PRELOAD            */
    {
        bool                 weights_garbage = true;
        std::vector<int64_t> weights;      /* DIM x DIM, row k = B row k   */
        isa::MatrixOperand   c;            /* output target                */
    };

    /* ---- the command being executed ----------------------------------- */
    enum class Phase : uint8_t { Idle, Start, Memory, Finish };

    struct Chunk                           /* one DMA request              */
    {
        uint64_t address;
        uint32_t row;                      /* staging row index            */
        uint32_t offset;                   /* byte offset in that row      */
        uint32_t size;
    };

    struct Current
    {
        bool     faulted = false;
        MemoryOp op      = MemoryOp::Read;

        /* MVIN destination, applied when the last read returns. */
        isa::MatrixOperand dst;
        uint32_t           elem_bits    = 0;
        uint16_t           block_stride = 0;

        std::vector<std::vector<uint8_t>>    rows;       /* staging buffers */
        std::deque<Chunk>                    to_submit;
        std::unordered_map<uint64_t, Chunk>  in_flight;  /* by request id   */
        std::size_t                          remaining = 0;
    };

    struct Queued
    {
        RawCommand command;
        isa::Funct funct;
    };

    /* ---- execution ------------------------------------------------------ */
    void start_front();
    void finish_front();
    void trace_command(const Queued &q, Stage stage) const;
    void schedule_finish(uint64_t cycles);
    void fault(const char *reason);
    void reject(const char *reason);

    void start_mvin(const RawCommand &cmd, const LoadState &ld);
    void start_mvout(const RawCommand &cmd);
    void apply_mvin();
    bool plan_transfer(MemoryOp op, uint64_t base, uint64_t stride);
    void submit_chunks();

    void do_config(const RawCommand &cmd);
    void do_preload(const RawCommand &cmd);
    void do_compute(const RawCommand &cmd, bool flip);

    bool fits(const isa::MatrixOperand &m, uint64_t row_step, uint64_t rows_available) const;
    uint32_t max_blocks(uint32_t elem_bits) const;

    NpuConfig               config_;
    GemminiTiming           timing_;
    isa::LocalAddressLayout layout_;
    LocalMemory             mem_;

    LoadState                load_[3];
    StoreState               store_;
    ExecState                exec_;
    std::optional<Preloaded> preload_;
    std::vector<int64_t>     weights_;         /* weights in the array */
    bool                     have_weights_ = false;

    std::deque<Queued> queue_;
    Phase              phase_ = Phase::Idle;
    Tick               event_ = 0;             /* tick of Start or Finish */
    Current            current_;
};

} /* namespace socmulator::npu::gemmini */
