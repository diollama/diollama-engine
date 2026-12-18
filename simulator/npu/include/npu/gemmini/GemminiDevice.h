/*
 * GemminiDevice.h - functional Gemmini model with transaction-level timing.
 *
 * Supported commands (Gemmini RTL 185293e semantics, isa-contract.md):
 *
 *   CONFIG_EX / CONFIG_LD / CONFIG_ST   state updates
 *   MVIN / MVIN2 / MVIN3                DRAM -> SPAD or ACC, real payload
 *   MVOUT                               SPAD or ACC -> DRAM, real payload
 *   PRELOAD, COMPUTE_PRELOADED,         OS / WS matrix multiply into SPAD
 *   COMPUTE_ACCUMULATE                  or the accumulator
 *   FLUSH                               no effect (no TLB is modeled)
 *   LOOP_WS + its 5 CONFIG commands     expanded like RTL LoopMatmul
 *   LOOP_CONV_WS + 6 CONFIG commands    NHWC, depthwise, dilation, downsample, pool
 *   COUNTER                            RS occupancy, snapshots and responses
 *
 * WS supports either A or B transposed, with logical command dimensions.
 * The single RTL transposer cannot handle both at once.
 *
 * Anything else, or a supported command in a configuration this model
 * does not reproduce yet, raises a ModelFault and is dropped. The model
 * never invents a result for behavior it does not implement.
 *
 * Timing is a transaction-level approximation of the pinned RTL:
 *
 *   RS        per-queue reservation station (LD / EX / ST entries); a
 *             command waits for older commands of its own queue to issue
 *             and for older, not yet completed commands of other queues
 *             whose local-memory row ranges conflict (RTL
 *             ReservationStation.scala rules)
 *   units     one LoadController, ExecuteController and StoreController,
 *             each running one command at a time, all three in parallel
 *   PRELOAD   completes together with the COMPUTE that consumes it, so a
 *             MVOUT of C waits for the result, as in the RTL
 *
 * DMA goes through the MemoryPort at the host's latency; CONFIG/PRELOAD/
 * COMPUTE take the cycle counts in GemminiTiming. GemminiTiming::serial
 * turns every older uncompleted command into a dependency, which gives
 * the reference one-at-a-time order. Functional results do not depend on
 * the mode.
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

namespace diollama::npu::gemmini
{

/*
 * GemminiTiming - every timing number the model uses, supplied by the
 * caller. Zero-initialized runtime fields below are not target settings.
 * Baseline provenance (185293e; CustomConfigs.scala:16-18,53):
 * clock: host clock (calib_micro.log: 500 MHz); RS LD/EX/ST: 8/16/4,
 * Configs.scala:52-55. Host port: 32 slots for two independent 16-ID
 * streams (Configs.scala:63; DMA.scala:75,401). CONFIG: one register
 * update (LoadController.scala:143-149; ExecuteController.scala:579-581).
 * LD/ST commands: xacts_per_stream / DIM + 1 (LoadController:84,
 * StoreController:141).
 * EX: 5 matmuls (MeshWithDelays.scala:48-54); WS row floor 4
 * (ExecuteController.scala:287-301). D16 WS tagged completion is 38
 * edges after the final input fire (RTL tap in calib-t2c); append 37
 * after the occupied input interval. This end-to-end measurement is not
 * a DIM scaling rule; use an explicit override if calibrated elsewhere.
 * Serial is a software reference
 * mode, off for calibration.
 */
struct GemminiTiming
{
    /* Structural limit, NOT MemoryPort capacity
     * or a latency knob: reader and writer each have this many source IDs. */
    uint32_t xacts_per_stream = 16; /* Configs.scala:63 */
    uint32_t sp_read_delay = 4; /* GemminiConfigs.scala:42 */
    uint32_t acc_scale_latency = 8; /* Configs.scala:148 */
    Clock    clock;                       /* NPU clock domain                  */
    uint32_t rs_entries_load        = 0;  /* RS entries per queue; a full      */
    uint32_t rs_entries_execute     = 0;  /*   queue makes try_accept Stall    */
    uint32_t rs_entries_store       = 0;  /*   (RTL default 8 / 16 / 4)        */
    uint32_t dma_requests_in_flight = 0;  /* MemoryPort capacity               */
    uint32_t config_cycles          = 0;  /* CONFIG_* latency                  */

    /* LD / ST commands waiting for DMA at once (RTL nCmds =
     * max_in_flight_mem_reqs / block_rows + 1: 2 on D16). They issue
     * their requests one command at a time. Zero selects that RTL rule. */
    uint32_t load_commands_in_flight  = 0;
    uint32_t store_commands_in_flight = 0;

    /* EX: a COMPUTE holds the mesh for max(A rows, B rows, ex_min_rows)
     * cycles (RTL total_rows, floor 4) and its result lands
     * ex_latency_cycles later; up to ex_in_flight operations overlap
     * (RTL >= 5). PRELOAD is fused with the next COMPUTE.                */
    uint32_t ex_in_flight             = 0;
    uint32_t ex_min_rows              = 0;
    uint32_t ex_latency_cycles        = 0;
    /* Cycles per PE hop: RTL tile_latency + 1 (INT8 1, FP 3).
     * Structural model, not calibrated. */
    uint32_t mesh_hop_cycles          = 1; /* 0 selects the precision default */
    uint32_t mesh_output_delay        = 1; /* UINT32_MAX selects INT8 1, FP 0 */

    int64_t mesh_extra_cycles(uint32_t dim, bool floating_point) const
    {
        const int64_t hops = floating_point ? mesh_hop_cycles : 1;
        const int64_t output_delay = floating_point ? mesh_output_delay : 1;
        return (2 * int64_t(dim) - 1) * (hops - 1) + output_delay - 1;
    }

    bool     serial                 = false; /* one command at a time        */
    bool     functional             = false; /* host drains each raw command */
};

class GemminiDevice final : public Device
{
public:
    GemminiDevice(DeviceHost &host, const NpuConfig &config, const GemminiTiming &timing);

    /* Read-only view of SPAD/ACC, for tests and debugging. */
    const LocalMemory &local_memory() const noexcept { return mem_; }

    /* Simulator diagnostics, not architectural COUNTER events. */
    uint64_t ignored_training_conv_commands() const noexcept { return ignored_training_conv_commands_; }
    uint64_t ignored_activation_commands() const noexcept { return ignored_activation_commands_; }
    uint64_t ignored_dataflow_requests() const noexcept { return ignored_dataflow_requests_; }

    /* Useful MACs of every product computed so far (COMPUTE and the
     * consecutive-WS-PRELOAD product). Observation only. */
    uint64_t macs_total() const noexcept { return macs_; }

    /* Retired stores whose data has not all reached memory: rows still
     * buffered before submission (store_buffered) or write requests not
     * yet acknowledged (dma_outstanding). One entry per command. */
    std::vector<UnfinishedCommand> unfinished_stores() const;

private:
    /* ---- Device hooks ------------------------------------------------- */
    Accept              accept(const RawCommand &command) override;
    std::optional<Tick> next_event() const override;
    void                process_event() override;
    void                memory_responded() override;
    bool work_pending() const override
    {
        return functional_active_ || !rs_.empty() || !generated_.empty() || !loops_.empty() ||
               store_pending() || !write_acks_.empty();
    }

    /* ---- architectural state set by CONFIG ---------------------------- */
    struct LoadState                       /* one per MVIN, MVIN2, MVIN3   */
    {
        bool     valid        = false;
        bool     shrink       = false;
        uint16_t block_stride = 0;
        uint64_t stride       = 0;         /* DRAM bytes between rows      */
        uint8_t  pixel_repeats = 1;
        uint32_t scale_bits    = 0;
    };

    struct StoreState
    {
        bool                    valid      = false;
        isa::ConfigStFields     config{};
        std::optional<uint32_t> acc_scale_bits;
    };

    struct ExecState
    {
        bool     valid             = false;
        bool     weight_stationary = false;
        bool     a_transpose       = false;
        bool     b_transpose       = false;
        uint8_t  activation        = 0;
        uint32_t shift             = 0;
        uint32_t scale_bits        = 0;
        uint16_t a_stride          = 0;
        uint16_t c_stride          = 0;
    };

    using Tile = std::vector<int64_t>;     /* row-major, zero-padded to DIM */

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
        bool from_acc = false;
        bool     zero_fill = false, broadcast = false;
    };

    struct Queued
    {
        RawCommand command;
        isa::Funct funct;
        uint64_t   parent = 0;             /* LOOP_WS that generated it    */
        Tick       accepted = 0;           /* trace only                   */
    };

    /* Work a command's effect did (trace only, never read by the model).
     * No member initializers, so it can be a default argument here;
     * always value-initialize it ({}). */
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

    /* LOOP_WS_CONFIG_* registers (RTL LoopMatmul loop_being_configured). */
    struct LoopConfig
    {
        isa::LoopWsBounds bounds;
        uint64_t a = 0, b = 0, d = 0, c = 0;              /* DRAM bases    */
        uint64_t a_stride = 0, b_stride = 0;               /* elements      */
        uint64_t d_stride = 0, c_stride = 0;
    };

    struct RunningLoop
    {
        Queued     q;
        uint64_t   left = 0;               /* generated, not completed     */
        LoopConfig cfg{};                  /* LOOP_WS registers at expansion */
        Work       work{};                 /* its children's effects       */
        uint8_t    dataflows = 0;          /* COMPUTEs ran: 1 WS, 2 OS     */
    };

    /* ---- reservation station -------------------------------------------- */
    enum class Queue : uint8_t { Load, Execute, Store };

    struct Range                           /* local rows [start, end)      */
    {
        bool     valid = false;            /* false: garbage or no operand */
        bool     acc   = false;            /* ACC rows, else SPAD rows     */
        uint64_t start = 0;
        uint64_t end   = 0;

        bool overlaps(const Range &o) const noexcept
        {
            return valid && o.valid && acc == o.acc && start < o.end && o.start < end;
        }
    };

    struct Entry
    {
        uint64_t seq;                      /* program order                */
        Queued   q;
        Queue    queue;
        Range    opa;                      /* dst if opa_is_dst, else src  */
        Range    opb;                      /* second source                */
        bool     opa_is_dst = false;
        bool     issued     = false;
        bool     faulted    = false;
        Tick     earliest   = 0;           /* uncontended controller arrival */
        Work     work{};                   /* credited at effect time      */
    };

    /* One controller: runs one issued command at a time. */
    /* One in-flight command slot of a controller. */
    struct Unit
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

    /* ---- execution ------------------------------------------------------ */
    bool  enqueue(const Queued &q);
    void  allocate_config(const Queued &q);
    void  feed();
    void  start_loop();
    bool  loop_needs_timing() const;
    void  run_functional(std::optional<Queued> first = std::nullopt);
    void  submit_functional_dma();
    void  functional_memory_responded();
    void  expand_loop_ws(const Queued &q);
    void  expand_loop_conv(const Queued &q);
    void  do_counter(const RawCommand &cmd);
    static bool event_active(uint8_t event, bool ld, bool st, bool ex);
    Tick  event_ticks(uint8_t event) const;
    void  track_activity();
    Entry make_entry(const Queued &q);
    bool  conflicts(const Entry &newer, const Entry &older) const;
    void  try_issue();
    void  complete(uint64_t seq);
    void  retire_loop_child(uint64_t parent);
    Entry *find(uint64_t seq);
    uint32_t capacity(Queue queue) const;

    bool issuing(Queue queue) const;
    void start_unit(Unit &unit);
    bool start_dma(const Queued &q);
    void apply_command(const Queued &q);
    void mesh_edge();
    void finish_unit(Unit &unit);
    void trace_command(const Queued &q, Stage stage, bool faulted = false,
                       const Work &work = {}) const;
    void trace_loop(const RunningLoop &loop, bool faulted = false) const;
    Work work_now() const noexcept;
    void credit(const Queued &q, Entry *entry, const Work &work);
    void retire_functional(const Queued &q, const Work &work);
    void schedule_finish(uint64_t cycles);

    /* The unit whose command is being started, finished or fed by DMA. */
    Current      &cur() noexcept { return active_->cur; }
    const Queued &front() const noexcept { return active_->q; }
    void fault(const char *reason);
    void reject(const char *reason);

    void start_mvin(const RawCommand &cmd, const LoadState &ld);
    void start_mvout(const RawCommand &cmd);
    void apply_mvin();
    void narrow_fp_acc(std::vector<int64_t> &row, uint32_t activation, uint32_t scale_bits) const;
    bool plan_transfer(MemoryOp op, uint64_t base, uint64_t stride,
                       uint32_t tile_cols = 0, uint32_t image_cols = 0);
    void dma_edge();
    void store_edge();
    bool issue_packet(); /* true when the stream has consumed the whole row */
    std::optional<uint64_t> submit_packet(const Queued &q, MemoryOp op, const Chunk &c,
                                          const std::vector<uint8_t> *row = nullptr);
    void finish_read_packet(const Chunk &c, const MemoryResponse &response);
    void finish_write_packet(const Queued &q, const Chunk &c, uint64_t id, bool ok);
    void finish_dma_if_ready();
    void reserve_local_writes(Tick first, uint32_t blocks, uint32_t row, uint32_t first_block);

    void do_config(const RawCommand &cmd);
    void do_preload(const RawCommand &cmd);
    void do_compute(const RawCommand &cmd, bool flip);

    isa::MatrixOperand mesh_operand(uint64_t reg) const;
    bool read_tile(isa::MatrixOperand m, bool transpose, uint16_t stride, Tile &tile);
    Tile mesh_product(const Tile &a, const Tile &b, const Tile &d, uint32_t output_rows) const;
    const Entry *overlapping_preload(const isa::MatrixOperand &tag) const;
    void write_tile(const isa::MatrixOperand &c, const Tile &tile, uint32_t rows, uint32_t shift);
    uint32_t max_blocks(uint32_t elem_bits) const;

    NpuConfig               config_;
    GemminiTiming           timing_;
    int64_t                 mesh_extra_cycles_;
    isa::LocalAddressLayout layout_;
    LocalMemory             mem_;

    LoadState                load_[3];
    StoreState               store_;
    ExecState                exec_;
    std::optional<isa::MatrixOperand> preload_;   /* PRELOAD output tag */
    std::optional<isa::MatrixOperand> os_delayed_; /* OS tag lags WS by one pass */
    bool                     fused_preload_ = false;
    Tile                     held_, incoming_;    /* active / propagating PE banks;
                                                     empty = no defined contents */
    uint32_t                 held_cols_ = 0, incoming_cols_ = 0; /* WS weight tile
                                                     columns (0: none), MAC count only */
    uint64_t                 macs_ = 0;
    Work                     functional_work_{};  /* functional command in DMA */
    bool                     flush_flip_ = false;

    std::deque<Entry>       rs_;               /* accepted, not completed */
    std::vector<Unit>       units_;            /* every slot, all queues  */
    static constexpr size_t NO_UNIT = SIZE_MAX;
    size_t earliest_unit() const;
    mutable size_t          earliest_unit_ = NO_UNIT; /* next_event()'s pick */
    Tick                    port_free_[3] = {0, 0, 0}; /* EX mesh issue    */
    struct Stream {
        Unit *owner = nullptr;             /* one accepted row being packetized */
        uint32_t outstanding = 0;
        uint32_t bytes = 0, latency = 0;   /* external counters wrap at 32 bits */
    };
    Stream reader_, writer_;
    // One metadata entry per local read, not per outgoing DRAM row.
    struct StoreRow {
        Queued q;
        Tick ready;
        int acc_bank; // -1 for SP or garbage (no normalizer data)
        int sp_bank;  // -1 for ACC or garbage
        std::deque<Chunk> packets;
        std::vector<uint8_t> data;
    };
    std::deque<StoreRow> store_norm_, store_scale_, store_pipe_;
    std::optional<StoreRow> writer_row_;
    bool store_pending() const {
        return !store_norm_.empty() || !store_scale_.empty() ||
               !store_pipe_.empty() || writer_row_.has_value();
    }
    void send_store_beat();
    Tick store_edge_ = 0;
    uint32_t write_beat_ = 0;
    Tick next_a_ = 0;
    bool prefer_get_ = false;
    struct WriteAck { Queued q; Chunk packet; };
    std::unordered_map<uint64_t, WriteAck> write_acks_;
    // Shared TileLink D channel: Get data (unit), or Put ack (id).
    struct DReturn { Tick at; Unit *unit; uint64_t id; bool ok; };
    std::deque<DReturn> d_returns_;
    Tick last_d_beat_ = 0;
    // Independent input-width and full ACC pipelines, including write backpressure.
    struct FpScaler {
        Tick input_free = 0;
        std::deque<Tick> writes;
    } fp_scalers_[2];
    // INT8 mvin scaler: input register, three in-order vector tags and
    // four pipelined lanes (VectorScalarMultiplier.scala:65-67,100-121,
    // 158-179; Configs.scala:106). Edges at which each can be reused.
    Tick scale_input_free_ = 0, scale_lanes_free_ = 0, scale_tags_free_[3] = {};
    unsigned scale_tail_ = 0;
    Tick local_free_[2] = {}; // SPAD / ACC DMA writeback
    struct AccReadUse { Tick edge; uint32_t bank; };
    struct AccWrite { Tick edge; uint32_t row; bool accumulate; };
    std::deque<AccWrite> acc_writes_;
    std::deque<AccReadUse> sp_writes_; // single-ported SPAD write priority
    uint64_t covered_preload_ = 0; /* seq of PRELOAD fed by a mul_pre pass */
    Unit                   *active_ = nullptr;
    std::optional<Unit> functional_unit_;
    bool functional_active_ = false;
    uint64_t                next_seq_ = 1;
    std::optional<uint64_t> pending_preload_;  /* completes with COMPUTE  */
    std::optional<uint64_t> delayed_preload_;  /* OS tag still in flight  */

    LoopConfig                                loop_;
    std::deque<Queued>                        generated_;   /* not yet in RS */
    std::optional<Tick>                      feed_event_;
    Tick                                     alloc_free_ = 0;
    std::unordered_map<uint64_t, RunningLoop> loops_;       /* by LOOP_WS id */
    uint64_t                                  loops_started_ = 0;
    uint64_t                                  c_partition_   = 0;
    uint64_t                                  next_internal_ = 1;

    /* Six architectural LOOP_CONV configuration pairs, packed as in
     * LoopConv.scala CONFIG_1..6. Expansion decodes a stable copy. */
    struct ConvConfig
    {
        uint64_t rs1[6] = {};
        uint64_t rs2[6] = {};
    } conv_;
    uint64_t conv_started_     = 0;
    uint64_t conv_c_partition_ = 0;
    uint64_t ignored_training_conv_commands_ = 0;
    uint64_t ignored_activation_commands_ = 0;
    uint64_t ignored_dataflow_requests_ = 0;

    /* The dataflow a CONFIG_EX selects: its own bit only when the array
     * supports both (ExecuteController.scala:77,559). */
    bool configured_ws(bool requested) const noexcept;

    /* CONFIG values as seen at allocation, for operand ranges (the RTL
     * reads its config registers the same way). */
    uint16_t alloc_block_stride_[3] = {0, 0, 0};
    uint8_t  alloc_pixel_repeats_[3] = {1, 1, 1};
    uint16_t alloc_a_stride_        = 1;
    uint16_t alloc_c_stride_        = 1;
    bool     alloc_a_transpose_     = false;
    bool     alloc_b_transpose_     = false;
    bool     alloc_ws_              = false;
    uint32_t alloc_store_rows_      = 0;  /* pooled MVOUT ignores operand.rows */

    /* CounterFile: selectors survive reset; snapshots do not; configure and
     * reset zero a counter (CounterFile.scala). External selectors 1/2/3 are
     * current LD/ST/EX RS occupancy. Internal events the model reproduces:
     *
     *   1..7   MAIN_*_CYCLES  which of LD / ST / EX have a busy slot
     *                         (exclusive combinations, Controller.scala)
     *   8..14  LD/ST first-row wait, sending_rows, req.valid && !ready;
     *          13 follows CONFIG_ST.pool_stride (even when idle).
     *   18,21  stream non-idle (request/packet issue, NOT waiting for ack)
     * External 4..7 are TL response bytes and integrated transaction occupancy.
     * Other events return zero: no TLB, TL A-channel ready signal, bank
     * arbitration, or detailed execute/RS/loop pipeline stall signals. */
    struct Counter
    {
        uint8_t  event    = 0;
        bool     external = false;
        uint32_t snapshot = 0;
        Tick     base     = 0;             /* event_ticks() when zeroed   */
    };
    Counter counters_[8];
    bool    counter_snapshot_ = false;

    /* Busy states change only inside device entry points, so each entry
     * first closes the state that held since the previous entry. */
    static constexpr unsigned EVENTS = 22;
    struct Activity
    {
        bool on    = false;
        Tick since = 0;
        Tick total = 0;
    };
    Activity activity_[EVENTS];
    Tick     last_entry_ = 0;
    /* Busy states are followed from the first counter configured to an internal event on: a
     * counter reads the ticks since its configure, so the history before it is never read. */
    bool     activity_followed_ = false;
};

} /* namespace diollama::npu::gemmini */
