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
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "npu/Device.h"
#include "npu/LocalMemory.h"
#include "npu/NpuConfig.h"
#include "npu/profiles/gemmini/LoopConvEmitter.h"
#include "npu/profiles/gemmini/Isa.h"
#include "npu/profiles/gemmini/ControllerTypes.h"
#include "npu/profiles/gemmini/DmaFabric.h"
#include "npu/profiles/gemmini/ExecuteController.h"
#include "npu/profiles/gemmini/Footprint.h"
#include "npu/profiles/gemmini/IssuePolicy.h"
#include "npu/profiles/gemmini/LoadController.h"
#include "npu/profiles/gemmini/LocalPorts.h"
#include "npu/profiles/gemmini/LoopWsEmitter.h"
#include "npu/profiles/gemmini/StoreController.h"
#include "npu/runtime/Stream.h"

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
    /* Scalers on ACC reads for MVOUT (RTL num_scale_units); 0 is one per
     * lane, the RTL default. Fewer: a throughput rule, not calibrated. */
    uint32_t acc_scale_units = 0;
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

struct GeneratedProfile;

/* Resolve before allocating any local memory or command slots. Only a
 * hardware-only description may leave inputs for the host to supply. */
class GemminiSetup
{
public:
    GemminiSetup(const NpuConfig &, GemminiTiming, std::shared_ptr<const GeneratedProfile>,
                 std::set<std::string> pending = {});

    bool known(const char *field) const { return !pending_.count(field); }
    const GemminiTiming &timing() const { return timing_; }
    std::optional<int64_t> pass_latency() const
    {
        if (!known("mesh_hop_cycles") || !known("mesh_output_delay") || !known("ex_latency_cycles"))
            return std::nullopt;
        return timing_.ex_latency_cycles + extra_;
    }

private:
    friend class GemminiDevice;
    NpuConfig config_;
    GemminiTiming timing_;
    std::shared_ptr<const GeneratedProfile> additions_;
    std::set<std::string> pending_;
    int64_t extra_ = 0;
};

class GemminiDevice final : public Device
{
public:
    GemminiDevice(DeviceHost &host, const GemminiSetup &setup);
    GemminiDevice(DeviceHost &host, const NpuConfig &config, const GemminiTiming &timing,
                  std::shared_ptr<const GeneratedProfile> additions = {});

    const GeneratedProfile *extensions() const noexcept { return additions_.get(); }
    const GemminiTiming &timing() const noexcept { return timing_; }
    int64_t pass_latency() const noexcept { return pass_latency_; }

    /* Read-only view of SPAD/ACC, for tests and debugging. */
    const LocalMemory &local_memory() const noexcept { return mem_; }

    /* Simulator diagnostics, not architectural COUNTER events. */
    uint64_t ignored_training_conv_commands() const noexcept { return ignored_training_conv_commands_; }
    uint64_t ignored_activation_commands() const noexcept { return ignored_activation_commands_; }
    uint64_t ignored_dataflow_requests() const noexcept { return execute_.ignored_dataflow_requests(); }

    /* Useful MACs of every product computed so far (COMPUTE and the
     * consecutive-WS-PRELOAD product). Observation only. */
    uint64_t macs_total() const noexcept { return execute_.macs_total(); }

    /* Retired stores whose data has not all reached memory: rows still
     * buffered before submission (store_buffered) or write requests not
     * yet acknowledged (dma_outstanding). One entry per command. */
    std::vector<UnfinishedCommand> unfinished_stores() const;

    WorkTotals work_totals() const noexcept override
    {
        return {macs_total(), mem_.accesses()};
    }
    uint64_t diagnostic(std::string_view name) const noexcept override
    {
        return name == "ignored_dataflow_requests" ? ignored_dataflow_requests() : 0;
    }
    std::vector<UnfinishedCommand> unfinished_commands() const override
    {
        return unfinished_stores();
    }

private:
    /* ---- Device hooks ------------------------------------------------- */
    void declare_tracks(TraceSink &sink) const override;
    Accept              accept(const RawCommand &command) override;
    std::optional<Tick> next_event() const override;
    void                process_event() override;
    void                memory_responded() override;
    bool work_pending() const override
    {
        return functional_active_ || !rs_.empty() || !generated_.empty() || !loops_.empty() ||
               store_.pending() || !dma_.write_acks().empty();
    }

    using LoopConfig = LoopWsEmitter::LoopConfig;

    struct RunningLoop
    {
        Queued     q;
        uint64_t   left = 0;               /* generated, not completed     */
        LoopConfig cfg{};                  /* LOOP_WS registers at expansion */
        Work       work{};                 /* its children's effects       */
        uint8_t    dataflows = 0;          /* COMPUTEs ran: 1 WS, 2 OS     */
    };

    /* ---- execution ------------------------------------------------------ */
    bool  enqueue(const Queued &q);
    void  feed();
    void  start_loop();
    bool  loop_needs_timing() const;
    void  run_functional(std::optional<Queued> first = std::nullopt);
    void  submit_functional_dma(Slot &unit);
    void  functional_memory_responded(Slot &unit);
    void  do_counter(const RawCommand &cmd);
    static bool event_active(uint8_t event, bool ld, bool st, bool ex);
    Tick  event_ticks(uint8_t event) const;
    void  track_activity();
    Entry make_entry(const Queued &q) const;
    void  try_issue();
    void  complete(uint64_t seq);
    void  retire_loop_child(uint64_t parent);

    void start_unit(Slot &unit);
    struct MemoryPipe {
        struct Pending {
            runtime::Transaction row;
            Tick start, ready;
        };
        bool started = false;
        std::vector<std::vector<int64_t>> in;   /* a row of each read port   */
        std::vector<bool> held;                 /* which of them are in      */
        std::vector<int64_t> state;
        std::deque<Pending> pending;
        uint32_t sent = 0;
        struct Arrival {
            uint32_t left;      /* bytes still to come */
            Tick ready;
        };
        std::vector<Arrival> arrivals;          /* rows from main memory     */
        std::deque<Chunk> chunks, puts;         /* rows to main memory, and the one on its way */
        bool last_put = false;
    };
    bool begin_memory(Slot &unit, MemoryPipe &pipe);
    bool memory_step(Slot &unit, MemoryPipe &pipe);
    bool stop_memory(Slot &unit, MemoryPipe &pipe);
    void advance_memory_dma(Slot &unit, MemoryPipe &pipe);
    void pace_memory(Slot &unit, const MemoryPipe &pipe);
    void wake_memory(Slot &unit, Tick at);
    MemoryPipe &pipe_of(const Slot &unit);
    MemoryPipe functional_pipe_;
    std::vector<MemoryPipe> pipes_;
    std::string bad_operands_, not_finite_;     /* the unit's faults, by its command's name */
    bool start_dma(Slot &unit);
    void apply_command(Slot &unit, ExecuteController::Writeback *out = nullptr);
    void advance_mesh(Slot &unit);
    void finish_unit(Slot &unit);
    bool finish_staged(Slot &unit, ExecuteController::Writeback &out, const Work &before);
    /* A base command, as every one is behind accept(). */
    Accept accept_base(const RawCommand &command);
    const char *decode_design(const RawCommand &command);
    void trace_command(const Queued &q, Stage stage, bool faulted = false,
                       const Work &work = {}) const;
    void trace_loop(const RunningLoop &loop, bool faulted = false) const;
    Work work_now() const noexcept;
    void credit(const Queued &q, Entry *entry, const Work &work);
    void retire_functional(const Slot &unit, const Work &work);
    void schedule_finish(Slot &unit, uint64_t cycles);

    void fault(Slot &unit, const char *reason);
    void reject(Slot &unit, const char *reason);

    bool split_rows(Slot &unit, uint64_t base, uint64_t stride, uint32_t tile_cols = 0, uint32_t image_cols = 0);
    bool plan_transfer(Slot &unit, MemoryOp op, uint64_t base, uint64_t stride,
                       uint32_t tile_cols = 0, uint32_t image_cols = 0);
    void dma_edge(Slot &unit);
    void issue_packet(Slot &unit);
    std::optional<uint64_t> submit_packet(const Queued &q, MemoryOp op, const Chunk &c,
                                          const std::vector<uint8_t> *row = nullptr);
    void finish_read_packet(Slot &unit, const Chunk &c, const MemoryResponse &response);
    void finish_write_packet(const Queued &q, const Chunk &c, uint64_t id, bool ok);
    void finish_dma_if_ready(Slot &unit);

    void do_config(Slot &unit);

    std::shared_ptr<const GeneratedProfile> additions_;
    NpuConfig               config_;
    GemminiTiming           timing_;
    int64_t                 pass_latency_;
    isa::LocalAddressLayout layout_;
    LocalMemory             mem_;

    LoadController           load_;
    StoreController          store_;
    Work                     functional_work_{};  /* functional command in DMA */

    Station                 rs_;               /* accepted, not completed */
    ExecuteController       execute_;
    IssuePolicy             issue_;
    /* Fixed after construction: Stream::owner and DReturn::unit point into this vector. */
    std::vector<Slot>       units_;
    std::vector<ExecuteController::Writeback> writebacks_;  /* staged profiles only, by slot */
    Tick                    last_commit_ = 0;
    /* A design's encoding: by funct7, 0 the base's own, -1 no command, else encodings[n - 1]. */
    std::array<int, 128>    encoded_{};
    std::vector<RawCommand> parts_;               /* of the command being taken */
    std::size_t             next_part_ = 0;
    uint64_t                parts_of_  = UINT64_MAX;
    bool                    quiet_     = false;   /* a part that is not a command of its own */
    uint8_t                 copy_      = 0;       /* EncodedCommand::copy of the command      */
    Tick                    next_input_ = 0; // next free skew edge, after input pipelines
    bool                    staged_inputs_ = false;
    enum class Priority { Feed, DReturn, Store, Unit };
    mutable Priority        selected_ = Priority::Feed;
    mutable size_t          selected_unit_ = 0;
    Tick                    port_free_[4] = {};
    DmaFabric dma_;
    struct StreamCounters {
        uint32_t bytes = 0, latency = 0;   /* external counters wrap at 32 bits */
    };
    StreamCounters read_stats_, write_stats_;
    LocalPorts local_ports_;
    std::optional<Slot> functional_unit_;
    bool functional_active_ = false;

    LoopWsEmitter                             loop_ws_;
    LoopConvEmitter                           loop_conv_;
    std::deque<Queued>                        generated_;   /* not yet in RS */
    std::optional<Tick>                      feed_event_;
    Tick                                     alloc_free_ = 0;
    std::unordered_map<uint64_t, RunningLoop> loops_;       /* by LOOP_WS id */
    uint64_t                                  next_internal_ = 1;

    uint64_t ignored_training_conv_commands_ = 0;
    uint64_t ignored_activation_commands_ = 0;

    AllocationState allocation_;
    FootprintContext footprint_context() const { return {config_, mem_, layout_}; }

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
