/*
 * GemminiDevice.cc - functional Gemmini OS/WS model with pipelined timing.
 *
 * Each command moves through up to three phases:
 *
 *   Start   (at a clock edge)  decode fields, check what is modeled, and
 *                              either submit DMA requests or schedule Finish
 *   Memory  (no event)         wait for DMA responses; MVIN data lands in
 *                              SPAD/ACC when the last read returns
 *   Finish  (at a clock edge)  apply CONFIG/PRELOAD/COMPUTE, retire the
 *                              command, lift a Stall, start the next one
 */
#include "npu/gemmini/GemminiDevice.h"
#include "npu/profiles/gemmini/DatapathHelpers.h"
#include "npu/gemmini/Commands.h"
#include "npu/isa/Decoder.h"

#include <algorithm>
#include <iterator>
#include <stdexcept>

namespace diollama::npu::gemmini
{

using isa::ConfigKind;
using isa::DecodeStatus;
using isa::Funct;

namespace
{

constexpr uint8_t IGELU         = 3;

const char *decode_reason(DecodeStatus status)
{
    switch (status) {
    case DecodeStatus::NotAccelerator:    return "not an accelerator instruction";
    case DecodeStatus::UnknownFunct:      return "unknown funct7";
    case DecodeStatus::NotInArchitecture: return "PoTAL command sent to Gemmini";
    case DecodeStatus::BadFraming:        return "non-canonical xd/xs1/xs2/rd framing";
    case DecodeStatus::Ok:                break;
    }
    return "decoder error";
}

NpuConfig validated_config(const NpuConfig &config)
{
    config.validate_gemmini();
    return config;
}

} /* anonymous namespace */

GemminiDevice::GemminiDevice(DeviceHost &host, const NpuConfig &config,
                             const GemminiTiming &timing)
    : Device(host, timing.clock, timing.dma_requests_in_flight),
      config_(validated_config(config)),
      timing_(timing),
      layout_(isa::LocalAddressLayout::from(config)),
      mem_(config, AccumulatePolicy::Wrap),
      store_(timing.clock, timing.sp_read_delay, timing.acc_scale_latency),
      rs_({timing.rs_entries_load, timing.rs_entries_execute, timing.rs_entries_store}),
      execute_(config_, mem_, layout_, rs_, timing.ex_min_rows, timing.serial),
      issue_(timing.serial, timing.ex_in_flight),
      dma_(timing.clock, timing.xacts_per_stream, config_.dma_bus_bits / 8)
{
    if (timing.rs_entries_load == 0 || timing.rs_entries_execute == 0 ||
        timing.rs_entries_store == 0 || timing.dma_requests_in_flight == 0 ||
        timing.xacts_per_stream == 0 || timing.ex_in_flight == 0)
        throw std::invalid_argument("GemminiTiming queue sizes must be positive");

    const bool fp = config_.is_float();
    if (timing_.mesh_hop_cycles == 0)
        timing_.mesh_hop_cycles = fp ? 3 : 1;
    if (timing_.mesh_output_delay == UINT32_MAX)
        timing_.mesh_output_delay = fp ? 0 : 1;
    mesh_extra_cycles_ = timing_.mesh_extra_cycles(config_.dim, fp);

    const uint32_t dma_commands = timing.xacts_per_stream / config_.dim + 1;
    const std::pair<Queue, uint32_t> slots[] = {
        {Queue::Load,    timing.load_commands_in_flight ? timing.load_commands_in_flight : dma_commands},
        // MeshWithDelays counts matmul tags, not the two command records
        // (COMPUTE and its PRELOAD) making up a mul_pre pass.
        {Queue::Execute, 2 * timing.ex_in_flight},
        {Queue::Store,   timing.store_commands_in_flight ? timing.store_commands_in_flight : dma_commands},
    };
    for (const auto &[queue, count] : slots)
        for (uint32_t n = 0; n < count; ++n) {
            Slot u;
            u.queue = queue;
            units_.push_back(u);
        }
}

/* ---- Device hooks -------------------------------------------------------- */

/*
 * A command enters the RS queue of its unit, or Stalls when that queue is
 * full. FLUSH (no TLB is modeled) and the LOOP_WS_CONFIG_* commands only
 * change state and retire at once. LOOP_WS expands into generated
 * commands that enter the RS as it has room; a later raw command waits
 * (Stall) until all of them are in, so program order holds.
 */
Accept GemminiDevice::accept(const RawCommand &command)
{
    if (functional_active_)
        return Accept::Stall;
    track_activity();
    const auto decoded = isa::decode_command(command, Architecture::Gemmini);
    if (decoded.status != DecodeStatus::Ok) {
        raise_fault(command.command_id, decode_reason(decoded.status));
        return Accept::Accepted;           /* dropped: no hardware reaction modeled */
    }

    const Queued q{command, decoded.funct};
    const auto &spec = command_spec(q.funct);
    if (spec.kind != CommandKind::Counter && !generated_.empty()) {
        // The second context can be configured while the head is generating
        // commands. Do not pass raw commands or mix the two unrollers.
        const auto head = command_spec(loops_.at(generated_.front().parent).q.funct).kind;
        const bool same = head == CommandKind::LoopWs ?
            (spec.kind == CommandKind::LoopWs || spec.kind == CommandKind::LoopWsConfig) :
            (spec.kind == CommandKind::LoopConvWs || spec.kind == CommandKind::LoopConvConfig);
        if (!same || generated_.front().parent != generated_.back().parent)
            return Accept::Stall;
    }
    auto retire_now = [&] {
        trace_command(q, Stage::Accepted);
        trace_command(q, Stage::Issued);
        trace_command(q, Stage::Retired);
        return Accept::Accepted;
    };

    switch (spec.kind) {
    case CommandKind::Counter:
        trace_command(q, Stage::Accepted);
        trace_command(q, Stage::Issued);
        do_counter(command);
        trace_command(q, Stage::Retired);
        return Accept::Accepted;
    case CommandKind::Flush:
        return retire_now();
    case CommandKind::LoopWsConfig:
        switch (spec.ws_register) {
        case WsRegister::Bounds:
            loop_.bounds = isa::decode_loop_ws_bounds(command.rs1, command.rs2);
            break;
        case WsRegister::AddrsAB:
            loop_.a = command.rs1;
            loop_.b = command.rs2;
            break;
        case WsRegister::AddrsDC:
            loop_.d = command.rs1;
            loop_.c = command.rs2;
            break;
        case WsRegister::StridesAB:
            loop_.a_stride = command.rs1;
            loop_.b_stride = command.rs2;
            break;
        case WsRegister::StridesDC:
            loop_.d_stride = command.rs1;
            loop_.c_stride = command.rs2;
            break;
        }
        return retire_now();
    case CommandKind::LoopWs:
        trace_command(q, Stage::Accepted);
        trace_command(q, Stage::Issued);
        expand_loop_ws(q);
        start_loop();
        return Accept::Accepted;
    case CommandKind::LoopConvConfig: {
        const auto index = spec.conv_register;
        conv_.rs1[index] = command.rs1;
        conv_.rs2[index] = command.rs2;
        return retire_now();
    }
    case CommandKind::LoopConvWs:
        trace_command(q, Stage::Accepted);
        trace_command(q, Stage::Issued);
        expand_loop_conv(q);
        start_loop();
        return Accept::Accepted;
    default:
        break;
    }

    if (timing_.functional && rs_.empty() && generated_.empty() &&
        !store_.pending() && dma_.write_acks().empty()) {
        run_functional(q);
        return Accept::Accepted;
    }
    if (!generated_.empty() || !enqueue(q))
        return Accept::Stall;
    try_issue();
    return Accept::Accepted;
}

/*
 * CounterController captures the read value before the same instruction's
 * reset/config/snapshot writes. CounterFile's take_value uses the addressed
 * slot's external bit even when capturing all slots; preserve that RTL detail.
 */
/* Is internal counter @event counting while the load, store and execute queues are @ld, @st, @ex busy? */
bool GemminiDevice::event_active(uint8_t event, bool ld, bool st, bool ex)
{
    switch (event) {
    case 1:  return  ld && !st && !ex;
    case 2:  return !ld &&  st && !ex;
    case 3:  return !ld && !st &&  ex;
    case 4:  return  ld &&  st && !ex;
    case 5:  return  ld && !st &&  ex;
    case 6:  return !ld &&  st &&  ex;
    case 7:  return  ld &&  st &&  ex;
    default: return false;
    }
}

/* Ticks internal counter @event has counted since construction. */
Tick GemminiDevice::event_ticks(uint8_t event) const
{
    if (timing_.functional || event >= EVENTS)
        return 0;
    const Activity &a = activity_[event];
    return a.total + (a.on ? now() - a.since : 0);
}

/* At the start of an entry point: close the busy states that held since the last one. */
void GemminiDevice::track_activity()
{
    if (timing_.functional)
        return;
    const Tick cycles = now() / timing_.clock.period - last_entry_ / timing_.clock.period;
    read_stats_.latency += uint32_t(cycles * dma_.reader().outstanding);
    write_stats_.latency += uint32_t(cycles * dma_.writer().outstanding);
    if (!activity_followed_) {
        last_entry_ = now();
        return;
    }
    // One pass over the units: this runs at every entry point.
    bool ld = false, st = false, ex = false;
    for (const Slot &u : units_) {
        if (!u.busy || u.phase == Phase::Start)
            continue;
        ld |= u.queue == Queue::Load;
        st |= u.queue == Queue::Store;
        ex |= u.queue == Queue::Execute;
    }
    for (uint8_t e : {1, 2, 3, 4, 5, 6, 7, 13}) {
        Activity  &a  = activity_[e];
        const bool on = e == 13 ? store_.config().pool_stride != 0 : event_active(e, ld, st, ex);
        if (on == a.on)
            continue;
        if (a.on)
            a.total += last_entry_ - a.since;
        else
            a.since = last_entry_;
        a.on = on;
    }
    last_entry_ = now();
}

void GemminiDevice::do_counter(const RawCommand &cmd)
{
    const auto f = isa::decode_counter(cmd.rs1);
    auto live = [&](const Counter &c, bool external) -> uint32_t {
        if (!external)
            return uint32_t((event_ticks(c.event) - c.base) / timing_.clock.period);
        switch (c.event) {
        case 4: return read_stats_.bytes;
        case 5: return write_stats_.bytes;
        case 6: return timing_.functional ? 0 : read_stats_.latency;
        case 7: return timing_.functional ? 0 : write_stats_.latency;
        }
        if (timing_.functional || c.event < 1 || c.event > 3)
            return 0;
        const Queue queue = c.event == 1 ? Queue::Load :
                            c.event == 2 ? Queue::Store : Queue::Execute;
        return rs_.occupancy(queue);
    };
    Counter &selected = counters_[f.index];
    const uint32_t value = counter_snapshot_ ? selected.snapshot :
                                              live(selected, selected.external);
    if (f.reset) {
        read_stats_ = write_stats_ = {};
        counter_snapshot_ = false;
        for (Counter &c : counters_) {
            c.snapshot = 0;
            c.base     = event_ticks(c.event);
        }
    } else if (f.snapshot_reset) {
        counter_snapshot_ = false;
    } else if (f.snapshot_take) {
        counter_snapshot_ = true;
        for (Counter &c : counters_)
            c.snapshot = live(c, selected.external);
    }
    if (f.configure) {
        if (!f.external && !activity_followed_) {
            activity_followed_ = true;
            track_activity();
        }
        selected.event    = f.event;
        selected.external = f.external;
        selected.base     = event_ticks(f.event);
    }
    respond(cmd.command_id, value);
}

/* Put @q into its RS queue if that queue has room. */
bool GemminiDevice::enqueue(const Queued &q)
{
    Entry *e = rs_.allocate(make_entry(q));
    if (!e)
        return false;

    if (command_spec(q.funct).kind == CommandKind::Config)
        allocation_.apply_config(q.command, footprint_context());

    // Controller.scala:131,145,155,162; LoopConv:1212, LoopMatmul:808.
    // Raw commands traverse four registered queues before RS, generated
    // matmul commands only unrolled_cmd (conv also traverses LoopMatmul).
    // RS alloc -> issue and controller command FIFO are also registered.
    const unsigned ingress = !q.parent ? 4 :
        command_spec(loops_.at(q.parent).q.funct).kind == CommandKind::LoopConvWs ? 2 : 1;
    e->earliest = edge_after_cycles(ingress + 2);
    e->q.accepted = now();
    trace_command(q, Stage::Accepted);
    return true;
}

void GemminiDevice::start_loop()
{
    if (timing_.functional && rs_.empty() && !store_.pending() &&
        dma_.write_acks().empty() && !loop_needs_timing())
        run_functional();
    else
        feed();
}

bool GemminiDevice::loop_needs_timing() const
{
    // OS fusion depends on which commands are visible to EX at writeback.
    // The RS also has no DRAM alias scoreboarding across LD and ST.
    LoadController::LoadState loads[3] = {load_.state(0), load_.state(1), load_.state(2)};
    auto st = store_.config();
    using Span = std::pair<uint64_t, uint64_t>; // inclusive byte bounds
    std::vector<Span> reads, writes;
    for (const auto &q : generated_) {
        const auto &cmd = q.command;
        switch (command_spec(q.funct).kind) {
        case CommandKind::Preload: case CommandKind::Compute:
            if (!execute_.weight_stationary())
                return true;
            continue;
        case CommandKind::Config:
            switch (isa::decode_config_kind(cmd.rs1)) {
            case ConfigKind::Load: {
                const auto ld = isa::decode_config_ld(cmd.rs1, cmd.rs2);
                if (ld.state_id <= 2) {
                    loads[ld.state_id].stride = ld.dram_stride_bytes;
                    loads[ld.state_id].shrink = ld.shrink;
                }
                break;
            }
            case ConfigKind::Store:
                st = isa::decode_config_st(cmd.rs1, cmd.rs2);
                break;
            default: return true;
            }
            continue;
        default: break;
        }
        const bool write = command_spec(q.funct).kind == CommandKind::Store;
        if (!write && !cmd.rs1)
            continue; // zero writer
        const auto m = isa::decode_matrix_operand(cmd.rs2, layout_);
        const auto &ld = loads[command_spec(q.funct).load_state];
        const auto bits = m.address.is_acc && (write ? m.address.read_full : !ld.shrink) ?
            config_.accumulator_bits : config_.input_bits;
        const uint64_t stride = write ? st.dram_stride_bytes : ld.stride;
        const uint64_t cols = write && st.pool_stride ? st.pocols : st.ocols;
        const uint64_t rows = write && st.pool_stride ? st.porows : st.orows;
        const uint64_t last_row = write && (st.pool_stride || st.pool_size) ?
            (rows && cols ? (rows - 1) * st.pool_out_dim + cols - 1 : 0) :
            (m.rows ? m.rows - 1 : 0);
        const uint64_t bytes = packed_bytes(m.cols, bits);
        uint64_t end;
        if (!bytes || __builtin_mul_overflow(last_row, stride, &end) ||
            __builtin_add_overflow(end, bytes - 1, &end) ||
            __builtin_add_overflow(end, cmd.rs1, &end))
            return true;
        (write ? writes : reads).emplace_back(cmd.rs1, end);
    }
    if (reads.empty() || writes.empty())
        return false;
    std::sort(reads.begin(), reads.end());
    std::sort(writes.begin(), writes.end());
    auto r = reads.begin(), w = writes.begin();
    while (r != reads.end() && w != writes.end()) {
        if (r->second < w->first)
            ++r;
        else if (w->second < r->first)
            ++w;
        else
            return true;
    }
    return false;
}

void GemminiDevice::run_functional(std::optional<Queued> first)
{
    while (first || !generated_.empty()) {
        const Queued q = first ? *first : generated_.front();
        if (!first)
            generated_.pop_front();
        first.reset();
        Slot &unit = functional_unit_.emplace();
        unit.q = q;
        unit.q.accepted = now();
        functional_active_ = true;
        if (command_spec(q.funct).kind == CommandKind::Config)
            allocation_.apply_config(q.command, footprint_context());
        trace_command(q, Stage::Accepted);
        trace_command(q, Stage::Issued);
        const Work before = work_now();
        if (start_dma(unit) && !unit.cur.to_submit.empty()) {
            functional_work_ = work_now() - before;
            submit_functional_dma(unit);
            return;
        }
        apply_command(unit);
        retire_functional(unit, work_now() - before);
    }
    functional_active_ = false;
    unstall();
}

void GemminiDevice::submit_functional_dma(Slot &unit)
{
    auto &x = unit.cur;
    while (!x.to_submit.empty()) {
        const Chunk c = x.to_submit.front();
        const auto id = submit_packet(unit.q, x.op, c,
                                      x.op == MemoryOp::Write ? &x.rows[c.row] : nullptr);
        if (!id)
            break;
        x.in_flight.emplace(*id, c);
        x.to_submit.pop_front();
    }
}

void GemminiDevice::functional_memory_responded(Slot &unit)
{
    auto &x = unit.cur;
    while (auto response = memory_port().poll_response()) {
        const auto it = x.in_flight.find(response->id);
        if (it == x.in_flight.end())
            throw std::logic_error("GemminiDevice: response for unknown request");
        const Chunk c = it->second;
        x.in_flight.erase(it);
        if (x.op == MemoryOp::Read)
            finish_read_packet(unit, c, *response);
        else
            finish_write_packet(unit.q, c, response->id, response->status == MemoryStatus::Ok);
    }
    if (!x.to_submit.empty())
        submit_functional_dma(unit);
    if (!x.in_flight.empty())
        return;
    const Work before = work_now();
    apply_command(unit);
    Work work = functional_work_;
    work += work_now() - before;
    functional_work_ = {};
    retire_functional(unit, work);
    run_functional();
}

/* Functional path: no RS entry; the work goes straight to the Retired
 * event, or into the loop of a generated command. */
void GemminiDevice::retire_functional(const Slot &unit, const Work &work)
{
    const auto &q = unit.q;
    credit(q, nullptr, work);
    trace_command(q, Stage::Retired, unit.cur.faulted, q.parent ? Work{} : work);
    retire_loop_child(q.parent);
}

/* Move generated LOOP_WS commands into the RS, in order, while it has room. */
void GemminiDevice::feed()
{
    // One arbiter output and one RS allocation port (Controller.scala:162-168,
    // LoopConv.scala:1216-1223). If the RS is full, completion calls feed.
    feed_event_.reset();
    if (!generated_.empty() && now() >= alloc_free_) {
        auto grant = generated_.begin();
        bool allocated = enqueue(*grant);
        // LoopMatmul.scala:831-846,866-870: a full EX partition
        // deasserts *its* valid, not the independent load FSM's valid.
        // Preserve LD order and do not cross an unpublished operand hazard.
        if (!allocated && !timing_.serial && make_entry(*grant).queue != Queue::Load) {
            auto ld = std::find_if(grant, generated_.end(), [&](const Queued &cmd) {
                return make_entry(cmd).queue == Queue::Load;
            });
            if (ld != generated_.end()) {
                const auto e = make_entry(*ld);
                std::optional<isa::ConfigStFields> future_store_config;
                const bool hazard = std::any_of(grant, ld, [&](const Queued &older) {
                    // LoopConv.scala:1243-1267: the next context's LD
                    // producer is independent of the store producer. A
                    // pending CONFIG_ST changes a *store* read range,
                    // not an LD range. Check later stores in that region
                    // conservatively; don't serialize disjoint SRAMs.
                    if (command_spec(older.funct).kind == CommandKind::Config) {
                        if (isa::decode_config_kind(older.command.rs1) != ConfigKind::Store)
                            return true;
                        future_store_config = isa::decode_config_st(older.command.rs1,
                                                                    older.command.rs2);
                        return false;
                    }
                    auto o = make_entry(older);
                    if (future_store_config && command_spec(older.funct).kind == CommandKind::Store) {
                        // ReservationStation.scala:237-249: a pooled store
                        // reads from its base through the end of its ACC
                        // bank, not through the other loop context's bank.
                        const auto &st = *future_store_config;
                        const auto bank_rows = mem_.acc_rows() / config_.acc_banks;
                        const auto end = (o.opa.start / bank_rows + 1) * bank_rows;
                        if (o.opa.acc && st.pool_stride &&
                            o.opa.start + st.orows * st.ocols <= end) {
                            o.opa.end = end;
                        } else {
                            o.opa.start = 0;
                            o.opa.end = o.opa.acc ? mem_.acc_rows() : mem_.spad_rows();
                        }
                        o.opa.valid = true;
                    }
                    return issue_.conflicts(e, o);
                });
                if (!hazard && enqueue(*ld)) {
                    grant = ld;
                    allocated = true;
                }
            }
        }
        if (allocated) {
            const auto old_head = generated_.front().parent;
            generated_.erase(grant);
            alloc_free_ = edge_after_cycles(1);
            if (!generated_.empty() && generated_.front().parent != old_head)
                unstall();
        }
    }
    if (!generated_.empty() && alloc_free_ > now())
        feed_event_ = alloc_free_;
    if (generated_.empty())
        unstall();                         /* raw commands may follow now */
    try_issue();
}

/* ---- LOOP_WS ------------------------------------------------------------------ */

/*
 * expand_loop_ws - the command stream RTL LoopMatmul generates for one
 * LOOP_WS (LoopMatmul.scala: LdA, LdB, LdD, Execute, StC), C = A * B + D:
 *
 *   SPAD     two concurrent-loop halves; loop n uses half n % 2 unless
 *            a_spad_id / b_spad_id select one. A tiles from the bottom of
 *            the half, the K x J B tiles end at its top.
 *   ACC      C (and D) tiles at c_start + (i * J + j) * DIM; c_start
 *            alternates between the two ACC halves for loops with C.
 *   order    all D loads (MVIN3), then execute in k, j, i order (i
 *            fastest): the B and A tiles a step needs are loaded just
 *            before it, PRELOAD (B only when i == 0, else keep weights),
 *            COMPUTE (flip when i == 0, else stay); after the last k of a
 *            C block, its MVOUT.
 *
 * The RTL generators run concurrently behind an arbiter; here they are
 * serialized into one stream and the RS supplies the overlap. As in the
 * RTL, each B load moves DIM rows even on the last K tile.
 */
void GemminiDevice::expand_loop_ws(const Queued &q)
{
    const auto f   = isa::decode_loop_ws(q.command.rs1, q.command.rs2);
    const auto &b  = loop_.bounds;
    const uint64_t loop_id = q.command.command_id;

    /* Only LayerNorm/Softmax switch LoopMatmul from the ordinary store to
     * the normalization sequence. IGELU uses the ordinary store path. */
    if ((f.a_transpose && f.b_transpose) ||
        (f.activation > 1 && f.activation != IGELU)) {
        raise_fault(loop_id, "LOOP_WS dual transpose/normalization unsupported");
        trace_loop({q, 0, loop_}, true);
        return;
    }

    const uint64_t dim  = config_.dim;
    const uint64_t I = b.i, J = b.j, K = b.k;
    const uint64_t pad_i = b.pad_i, pad_j = b.pad_j, pad_k = b.pad_k;
    if (!I || !J || (!f.is_resadd && (!K || pad_k >= dim)) || pad_i >= dim || pad_j >= dim ||
        (f.is_resadd && I * J * dim > mem_.acc_rows() / 2)) {
        raise_fault(loop_id, "LOOP_WS invalid bounds");
        trace_loop({q, 0, loop_}, true);
        return;
    }
    if (f.activation == IGELU)
        ++ignored_activation_commands_;

    const uint64_t half    = mem_.spad_rows() / 2;
    const uint64_t slot    = loops_started_++ % 2;
    const uint64_t a_start = f.a_spad_id == 0 ? slot * half : (f.a_spad_id - 1) * half;
    const uint64_t b_end   = f.b_spad_id == 0 ? (slot + 1) * half : f.b_spad_id * half;
    if (!f.is_resadd &&
        (a_start >= mem_.spad_rows() || b_end > mem_.spad_rows() ||
         I * K * dim > half || K * J * dim > half ||
         (a_start + half == b_end && (I + J) * K * dim > half) ||
         I * J * dim > mem_.acc_rows() / 2)) {
        raise_fault(loop_id, "LOOP_WS tile exceeds local memory");
        trace_loop({q, 0, loop_}, true);
        return;
    }
    const uint64_t b_start = b_end - K * J * dim;
    const uint64_t c_start = c_partition_;
    if (loop_.c != 0)
        c_partition_ = (c_partition_ + mem_.acc_rows() / 2) % mem_.acc_rows();

    const uint64_t in_bytes  = config_.input_bits / 8;
    const uint64_t acc_bytes = config_.accumulator_bits / 8;
    const uint64_t blocks_in  = dma_max_blocks(config_, config_.input_bits);
    const uint64_t blocks_acc = dma_max_blocks(config_, config_.accumulator_bits);

    auto local = [](uint64_t row, bool acc, bool accumulate = false, bool full = false) {
        return uint32_t(row) | uint32_t(acc) << 31 | uint32_t(accumulate) << 30 |
               uint32_t(full) << 29;
    };
    constexpr uint32_t GARBAGE = 0xffffffffu;
    auto T = [](uint32_t addr, uint64_t cols, uint64_t rows) {
        return rows << 48 | cols << 32 | addr;
    };
    auto dram = [](uint64_t base, uint64_t offset) {
        return base + (offset & 0xffffffffull);   /* LoopMatmul.castDramOffset */
    };
    auto emit = [&](Funct funct, uint64_t rs1, uint64_t rs2) {
        RawCommand c;
        c.command_id  = uint64_t{1} << 63 | next_internal_++;
        c.hart_id     = q.command.hart_id;
        c.instruction = uint32_t(funct) << 25 | 1u << 13 | 1u << 12 | 0x7b;
        c.rs1         = rs1;
        c.rs2         = rs2;
        generated_.push_back({c, funct, loop_id});
    };
    auto rows_of = [&](uint64_t it, uint64_t max, uint64_t pad) {
        return dim - (it == max - 1 ? pad : 0);
    };

    const std::size_t before = generated_.size();

    /* LdD: j in blocks, i fastest. */
    if (loop_.d != 0) {
        const uint64_t step = std::min(J, f.low_d ? blocks_in : blocks_acc);
        for (uint64_t j = 0; j < J; j += step)
            for (uint64_t i = 0; i < I; ++i) {
                const uint64_t n    = std::min(step, J - j);
                const uint64_t cols = n * dim - (j + n >= J ? pad_j : 0);
                emit(Funct::Mvin3,
                     dram(loop_.d, (i * loop_.d_stride + j) * dim * (f.low_d ? in_bytes : acc_bytes)),
                     T(local(c_start + (i * J + j) * dim, true), cols, rows_of(i, I, pad_i)));
            }
    }

    const uint64_t ak = f.is_resadd ? J : K, bk = f.is_resadd ? I : K;
    const uint64_t a_width = f.a_transpose ? I : ak;
    const uint64_t b_width = f.b_transpose ? bk : J;
    const uint64_t a_step = std::min(a_width, blocks_in);
    const uint64_t b_step = std::min(b_width, blocks_in);
    const uint64_t c_step = f.full_c ? 1 : std::min(J, blocks_in);
    std::vector<bool> a_loaded(I * ak, false), b_loaded(bk * J, false);
    const uint64_t resadd_base = slot * (mem_.acc_rows() / 2);

    auto load_a = [&](uint64_t i, uint64_t k) {
        const uint64_t row = f.a_transpose ? k : i;
        const uint64_t col = f.a_transpose ? i : k;
        const uint64_t cb = col - col % a_step;
        if (loop_.a == 0 || a_loaded[row * a_width + cb])
            return;
        a_loaded[row * a_width + cb] = true;
        const uint64_t n    = std::min(a_step, a_width - cb);
        const uint64_t a_pad = f.is_resadd ? pad_j : pad_k;
        const uint64_t cols = n * dim - (cb + n >= a_width ? (f.a_transpose ? pad_i : a_pad) : 0);
        const uint64_t base = f.is_resadd ? resadd_base : a_start;
        emit(Funct::Mvin, dram(loop_.a, (row * loop_.a_stride + cb) * dim * in_bytes),
             T(local(base + (row * a_width + cb) * dim, f.is_resadd), cols,
               f.a_transpose ? rows_of(k, ak, a_pad) : rows_of(i, I, pad_i)));
    };
    auto load_b = [&](uint64_t k, uint64_t j) {
        const uint64_t row = f.b_transpose ? j : k;
        const uint64_t col = f.b_transpose ? k : j;
        const uint64_t cb = col - col % b_step;
        if (loop_.b == 0 || b_loaded[row * b_width + cb])
            return;
        b_loaded[row * b_width + cb] = true;
        const uint64_t n    = std::min(b_step, b_width - cb);
        const uint64_t b_pad = f.is_resadd ? pad_i : pad_k;
        const uint64_t cols = n * dim - (cb + n >= b_width ? (f.b_transpose ? b_pad : pad_j) : 0);
        const uint64_t base = f.is_resadd ? resadd_base : b_start;
        emit(Funct::Mvin2, dram(loop_.b, (row * loop_.b_stride + cb) * dim * in_bytes),
             T(local(base + (row * b_width + cb) * dim, f.is_resadd, f.is_resadd), cols, dim));
    };
    auto store_c = [&](uint64_t i, uint64_t jb) {
        const uint64_t n    = std::min(c_step, J - jb);
        const uint64_t cols = n * dim - (jb + n >= J ? pad_j : 0);
        emit(Funct::Mvout,
             dram(loop_.c, (i * loop_.c_stride + jb) * dim * (f.full_c ? acc_bytes : in_bytes)),
             T(local((f.is_resadd ? resadd_base : c_start) + (i * J + jb) * dim,
                     true, false, f.full_c), cols, rows_of(i, I, pad_i)));
    };

    if (f.is_resadd) {
        /* LoopMatmul's forceA: initialize ACC before the same loop's
         * accumulating B loads. StC tracks ldB instead of the mesh. */
        for (uint64_t j = 0; j < J; ++j)
            for (uint64_t i = 0; i < I; ++i)
                load_a(i, j);
        uint64_t ci = 0, cj = 0;
        const uint64_t di = f.b_transpose ? b_step : 1;
        const uint64_t dj = f.b_transpose ? 1 : b_step;
        for (uint64_t i = 0; i < I; i += di)
            for (uint64_t j = 0; j < J; j += dj) {
                load_b(i, j);
                const bool end_row = j + dj >= J;
                const uint64_t next_i = end_row ? i + di : i;
                const uint64_t next_j = end_row ? 0 : j + dj;
                /* StC has arbiter priority and iterates i fastest. Drain
                 * eligible stores before issuing the next B load (632-636). */
                while (loop_.c && cj < J &&
                       (!loop_.b || next_i >= I || next_i > ci ||
                        (next_i == ci && next_j >= std::min(J, cj + c_step)))) {
                    store_c(ci, cj);
                    if (++ci == I) {
                        ci = 0;
                        cj += c_step;
                    }
                }
            }
    }

    for (uint64_t k = 0; !f.is_resadd && k < K; ++k)
        for (uint64_t j = 0; j < J; ++j)
            for (uint64_t i = 0; i < I; ++i) {
                if (i == 0)
                    load_b(k, j);
                load_a(i, k);

                const uint64_t a_cols = rows_of(k, K, pad_k);
                const uint64_t a_rows = rows_of(i, I, pad_i);
                const uint64_t b_cols = rows_of(j, J, pad_j);
                const uint64_t b_rows = rows_of(k, K, pad_k);
                const uint64_t a_tile = f.a_transpose ? k * I + i : i * K + k;
                const uint64_t b_tile = f.b_transpose ? j * K + k : k * J + j;
                const uint32_t b_addr = i == 0 ? local(b_start + b_tile * dim, false)
                                               : GARBAGE;
                emit(Funct::Preload, T(b_addr, b_cols, b_rows),
                     T(local(c_start + (i * J + j) * dim, true, f.ex_accumulate || k != 0),
                       b_cols, a_rows));
                emit(i == 0 ? Funct::ComputePreloaded : Funct::ComputeAccumulate,
                     T(local(a_start + a_tile * dim, false), a_cols, a_rows),
                     T(GARBAGE, dim, dim));

                const bool block_done = (j + 1) % c_step == 0 || j == J - 1;
                if (k == K - 1 && loop_.c != 0 && block_done)
                    store_c(i, j - j % c_step);
            }

    const uint64_t count = generated_.size() - before;
    if (count == 0)
        trace_loop({q, 0, loop_});
    else
        loops_[loop_id] = {q, count, loop_};
}

/* Earliest event of any slot: Start, Finish, or a DMA request held by the beat pace. */
std::optional<Tick> GemminiDevice::next_event() const
{
    if (functional_active_)
        return std::nullopt;
    std::optional<Tick> next;
    if (store_.pending())
        next = store_.next_edge();
    if (const auto d = dma_.next_return(); d && (!next || *d < *next))
        next = d;
    if (feed_event_ && (!next || *feed_event_ < *next))
        next = feed_event_;
    earliest_unit_ = earliest_unit();
    if (earliest_unit_ != NO_UNIT && (!next || units_[earliest_unit_].event < *next))
        next = units_[earliest_unit_].event;
    return next;
}

/* The unit with the earliest event, equal ticks in program order (RS seq). */
size_t GemminiDevice::earliest_unit() const
{
    size_t next = NO_UNIT;
    for (size_t i = 0; i < units_.size(); ++i) {
        const Slot &u = units_[i];
        const bool has_event = u.phase == Phase::Start || u.phase == Phase::Finish || u.phase == Phase::Mesh ||
                               (u.phase == Phase::Memory && u.pace_wait);
        if (has_event && (next == NO_UNIT || u.event < units_[next].event ||
                          (u.event == units_[next].event && u.seq < units_[next].seq)))
            next = i;
    }
    return next;
}

/*
 * Run the earliest event; equal ticks go in program order (RS seq), so an
 * EX pipeline retires in issue order even when two results land together.
 */
void GemminiDevice::process_event()
{
    track_activity();
    if (feed_event_ && *feed_event_ == now()) {
        feed();
        return;
    }
    if (dma_.next_return() == now()) {
        const auto d = dma_.pop_return();
        if (d.unit) {
            finish_dma_if_ready(*d.unit);
        } else {
            const auto &[q, c] = dma_.write_acks().at(d.id);
            finish_write_packet(q, c, d.id, d.ok);
            dma_.release_write(d.id);
            if (timing_.serial)
                try_issue();
        }
        return;
    }
    if (store_.pending() && store_.next_edge() == now()) {
        store_.store_edge(now(), [this](const Queued &q, const Chunk &c, const std::vector<uint8_t> &data) {
            activity_[21].total += timing_.clock.period;
            if (!dma_.put_ready(now(), c))
                return false;
            const auto id = submit_packet(q, MemoryOp::Write, c, &data);
            if (!id)
                return false;
            dma_.accept_put(now(), q, c, *id);
            return true;
        });
        return;
    }
    /* Device::advance asks next_event() right before this and only sets now() in between. */
    const size_t index = earliest_unit_ != NO_UNIT ? earliest_unit_ : earliest_unit();
    earliest_unit_ = NO_UNIT;
    Slot &unit = units_[index];

    if (unit.phase == Phase::Start) {
        start_unit(unit);
    } else if (unit.phase == Phase::Mesh) {
        advance_mesh(unit);
    } else if (unit.phase == Phase::Finish) {
        finish_unit(unit);
    } else {
        unit.pace_wait = false;
        dma_edge(unit);
    }
}

/*
 * Return the source ID to its stream. Only clock edges issue new rows;
 * a response can arrive between edges or out of command order.
 */
void GemminiDevice::memory_responded()
{
    if (functional_active_)
        return functional_memory_responded(*functional_unit_);
    track_activity();
    while (auto response = memory_port().poll_response()) {
        if (dma_.queue_ack(now(), *response))
            continue;
        Slot *owner = nullptr;
        for (Slot &u : units_)
            if (u.busy && u.cur.in_flight.count(response->id))
                owner = &u;
        if (!owner)
            throw std::logic_error("GemminiDevice: response for unknown request");

        Slot &unit = *owner;
        auto &x = unit.cur;
        const auto it = x.in_flight.find(response->id);
        const Chunk chunk = it->second;
        x.in_flight.erase(it);
        const Tick last = dma_.queue_read(now(), unit, chunk);
        load_.scale_return(unit, chunk, last, timing_.clock, config_, dma_,
            [this, &unit](Tick first, uint32_t blocks, uint32_t row, uint32_t first_block) {
                reserve_local_writes(unit, first, blocks, row, first_block);
            });
        finish_read_packet(unit, chunk, *response);
        finish_dma_if_ready(unit);
    }
}

void GemminiDevice::finish_read_packet(Slot &unit, const Chunk &c, const MemoryResponse &response)
{
    trace(MemoryEvent{0, response.id, unit.q.command.command_id,
                      MemoryOp::Read, c.address, c.size, true});
    if (response.status != MemoryStatus::Ok) {
        if (!unit.cur.faulted)
            fault(unit, "DMA request failed");
        return;
    }
    /* DMA.scala:317/618 counts each Get D beat, but only one Put ack. */
    read_stats_.bytes += c.packet_bytes * (c.packet_bytes / (config_.dma_bus_bits / 8));
    std::copy(response.data.begin(), response.data.end(),
              unit.cur.rows[c.row].begin() + c.offset);
}

void GemminiDevice::finish_write_packet(const Queued &q, const Chunk &c, uint64_t id, bool ok)
{
    trace(MemoryEvent{0, id, q.command.command_id, MemoryOp::Write, c.address, c.size, true});
    if (ok)
        write_stats_.bytes += c.packet_bytes;
    else
        raise_fault(q.parent ? q.parent : q.command.command_id, "DMA write failed");
}

/* ---- reservation station --------------------------------------------------- */

Entry GemminiDevice::make_entry(const Queued &q) const
{
    const auto fp = evaluate_footprint(command_spec(q.funct), q.command, allocation_,
                                       footprint_context());
    return {0, q, fp.queue, fp.opa, fp.opb, fp.opa_is_dst};
}

void GemminiDevice::try_issue()
{
    issue_.try_issue(rs_, units_, edge_after_cycles(0), port_free_,
                     store_.pending() || !dma_.write_acks().empty(), execute_);
}

/* Retire an entry: its hazards clear and its RS slot frees. */
void GemminiDevice::complete(uint64_t seq)
{
    const auto it = rs_.find(seq);
    trace_command(it->q, Stage::Retired, it->faulted, it->work);
    const uint64_t parent = it->q.parent;
    rs_.erase(it);
    unstall();
    retire_loop_child(parent);
}

void GemminiDevice::retire_loop_child(uint64_t parent)
{
    if (parent) {
        const auto loop = loops_.find(parent);
        if (--loop->second.left == 0) {
            trace_loop(loop->second);
            loops_.erase(loop);
        }
    }
}

/* Device totals now: work done between two calls is their difference. */
Work GemminiDevice::work_now() const noexcept
{
    const auto &a = mem_.accesses();
    return {macs_total(), a.spad_reads, a.spad_writes, a.acc_reads, a.acc_writes};
}

/* Credit an effect's work exactly once: a generated command's into its
 * loop, a standalone command's into its RS entry (timed) if it has one. */
void GemminiDevice::credit(const Queued &q, Entry *entry, const Work &work)
{
    if (q.parent)
        loops_.at(q.parent).work += work;
    else if (entry)
        entry->work += work;
}

std::vector<UnfinishedCommand> GemminiDevice::unfinished_stores() const
{
    std::vector<UnfinishedCommand> out;
    auto add = [&](const Queued &q, const char *reason) {
        for (const auto &u : out)
            if (u.command_id == q.command.command_id)
                return;
        out.push_back({q.command.command_id, q.parent, q.command.hart_id,
                       command_spec(q.funct).name, q.accepted, q.command.post_tick, reason, false});
    };
    store_.for_each_buffered([&](const Queued &q) { add(q, "store_buffered"); });
    for (const auto &[id, ack] : dma_.write_acks())
        add(ack.q, "dma_outstanding");
    std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) {
        return a.accepted != b.accepted ? a.accepted < b.accepted : a.command_id < b.command_id;
    });
    return out;
}

/* ---- command lifecycle ----------------------------------------------------- */

void GemminiDevice::schedule_finish(Slot &unit, uint64_t cycles)
{
    unit.phase = Phase::Finish;
    unit.event = edge_after_cycles(cycles);
}

void GemminiDevice::fault(Slot &unit, const char *reason)
{
    unit.cur.faulted = true;
    raise_fault(unit.q.parent ? unit.q.parent : unit.q.command.command_id, reason);
}

/* Fault while starting a command: it retires at once with no effect. */
void GemminiDevice::reject(Slot &unit, const char *reason)
{
    fault(unit, reason);
    if (!functional_active_)
        schedule_finish(unit, 0);
}

bool GemminiDevice::start_dma(Slot &unit)
{
    const auto &q = unit.q;
    switch (command_spec(q.funct).kind) {
    case CommandKind::Load: {
        const auto &ld = load_.state(command_spec(q.funct).load_state);
        if (const char *reason = load_.start_mvin(unit, ld, footprint_context()))
            reject(unit, reason);
        else if (!plan_transfer(unit, MemoryOp::Read, q.command.rs1, ld.stride))
            reject(unit, "MVIN DRAM range wraps past 2^64");
        return true;
    }
    case CommandKind::Store: {
        if (const char *reason = store_.start_mvout(unit, footprint_context())) {
            reject(unit, reason);
            return true;
        }
        const auto &st = store_.config();
        /* Baseline AccumulatorScale falls through to identity for activation
         * 2/3/4 (normalizations disabled). CONFIG_ST supplies only the low
         * two bits; CONFIG_NORM, which could set the high bit, still faults. */
        if (unit.cur.from_acc && !unit.cur.dst.address.read_full &&
            st.activation >= 2 && st.activation <= 4 && !unit.q.parent)
            ++ignored_activation_commands_;      /* count ISA commands, not generated stores */
        const auto tile_cols = st.pool_stride ? st.pocols : st.pool_size ? st.ocols : 0;
        if (!plan_transfer(unit, MemoryOp::Write, q.command.rs1, st.dram_stride_bytes,
                           tile_cols, st.pool_out_dim))
            reject(unit, "MVOUT DRAM range wraps past 2^64");
        return true;
    }
    default:                                       return false;
    }
}

void GemminiDevice::start_unit(Slot &unit)
{
    /* The mesh may have been reserved after this command was issued (by an
     * older COMPUTE starting at the same tick): start when it is free. */
    const Tick port = port_free_[int(unit.queue)];
    if (port > now()) {
        unit.event = port;
        return;
    }

    unit.cur = Current{};
    const Queued &q = unit.q;
    trace_command(q, Stage::Issued);
    const Work before = work_now();
    if (start_dma(unit)) {
        credit(q, &*rs_.find(unit.seq), work_now() - before);   /* MVOUT reads its rows now */
        return;
    }

    switch (command_spec(q.funct).kind) {
    case CommandKind::Config:
        if (unit.queue == Queue::Execute)
            port_free_[int(Queue::Execute)] = edge_after_cycles(timing_.config_cycles);
        schedule_finish(unit, timing_.config_cycles);
        return;

    case CommandKind::Preload:
        execute_.start_preload(unit);
        advance_mesh(unit);
        return;
    case CommandKind::Compute:
        execute_.start_compute(unit);
        advance_mesh(unit);
        return;
    default:
        reject(unit, "command not modeled yet");
        return;
    }
}

void GemminiDevice::advance_mesh(Slot &unit)
{
    auto &x = unit.cur;
    if (!x.mesh_rows) { // PRELOAD consumed on preceding mul_pre
        schedule_finish(unit, uint64_t(timing_.ex_latency_cycles + mesh_extra_cycles_));
        return;
    }
    const bool done = execute_.mesh_edge(x, now(), sp_writes_);
    port_free_[int(Queue::Execute)] = edge_after_cycles(1);
    if (done)
        schedule_finish(unit, uint64_t(timing_.ex_latency_cycles + mesh_extra_cycles_ + 1));
    else {
        unit.phase = Phase::Mesh;
        unit.event = edge_after_cycles(1);
    }
}

void GemminiDevice::trace_command(const Queued &q, Stage stage, bool faulted,
                                  const Work &work) const
{
    const CommandSpec &id = command_spec(q.funct);
    CommandEvent e{0, q.command.command_id, q.command.hart_id, id.name,
                   id.unit, stage, faulted, q.parent, q.command.post_tick};
    e.macs        = work.macs;
    e.spad_reads  = work.spad_reads;
    e.spad_writes = work.spad_writes;
    e.acc_reads   = work.acc_reads;
    e.acc_writes  = work.acc_writes;
    trace(e);
}

/* Retired loop command: its children's totals and, for LOOP_WS, the
 * geometry it was expanded with. */
void GemminiDevice::trace_loop(const RunningLoop &loop, bool faulted) const
{
    const CommandSpec &id = command_spec(loop.q.funct);
    CommandEvent e{0, loop.q.command.command_id, loop.q.command.hart_id, id.name,
                   id.unit, Stage::Retired, faulted, loop.q.parent,
                   loop.q.command.post_tick};
    e.macs        = loop.work.macs;
    e.spad_reads  = loop.work.spad_reads;
    e.spad_writes = loop.work.spad_writes;
    e.acc_reads   = loop.work.acc_reads;
    e.acc_writes  = loop.work.acc_writes;
    e.conv        = id.kind == CommandKind::LoopConvWs;
    if (id.kind == CommandKind::LoopWs) {
        const auto f = isa::decode_loop_ws(loop.q.command.rs1, loop.q.command.rs2);
        const auto &b = loop.cfg.bounds;
        e.has_loop = true;
        e.i = b.i;
        e.j = b.j;
        e.k = b.k;
        e.pad_i = b.pad_i;
        e.pad_j = b.pad_j;
        e.pad_k = b.pad_k;
        e.c_base   = loop.cfg.c;
        e.c_stride = loop.cfg.c_stride;
        e.full_c   = f.full_c;
        e.resadd   = f.is_resadd;
        e.df = loop.dataflows == 1 ? "ws" : loop.dataflows == 2 ? "os" :
               loop.dataflows == 3 ? "mixed" : nullptr;
    }
    trace(e);
}

/*
 * Apply the command's effect, free the unit, retire. A PRELOAD stays in
 * the RS until the COMPUTE that consumes it finishes (outside serial
 * mode), because a MVOUT of C depends on the PRELOAD entry.
 */
void GemminiDevice::apply_command(Slot &unit)
{
    const auto &q = unit.q;
    if (unit.cur.faulted)
        return;
    const auto &spec = command_spec(q.funct);
    auto report = [&](const char *reason) { fault(unit, reason); };
    switch (spec.kind) {
    case CommandKind::Load:    load_.apply_mvin(unit, config_, mem_); break;
    case CommandKind::Config:  do_config(unit); break;
    case CommandKind::Preload: execute_.do_preload(unit, report); break;
    case CommandKind::Compute:
        execute_.do_compute(unit, spec.flip, report);
        /* The dataflow in effect at execution, not at allocation. */
        if (q.parent)
            loops_.at(q.parent).dataflows |= execute_.weight_stationary() ? 1 : 2;
        break;
    case CommandKind::Store:   break;   /* effect already applied */
    default:                   fault(unit, "command not modeled yet"); break;
    }
}

void GemminiDevice::finish_unit(Slot &unit)
{
    const Queued   q   = unit.q;
    const uint64_t seq = unit.seq;
    const Work before = work_now();
    apply_command(unit);
    const bool faulted = unit.cur.faulted;
    const auto entry = rs_.find(seq);
    entry->faulted = faulted;
    credit(q, &*entry, work_now() - before);   /* the RS entry outlives this unit */
    const Queue queue = unit.queue;
    unit       = Slot{};
    unit.queue = queue;
    // DMACommandTracker.scala:67-80,89-94: alloc.ready observes the
    // registered valid bits, not a tag returned on this same edge.
    if (queue == Queue::Load && command_spec(q.funct).kind != CommandKind::Config)
        unit.event = edge_after_cycles(1);

    if (queue == Queue::Execute)
        execute_.finish(command_spec(q.funct).kind, seq, faulted, [this](uint64_t id) { complete(id); });
    else
        complete(seq);
    // A later MVIN may have all its payloads before an overlapping older
    // MVIN. Publish staged rows in command order, without holding up Gets.
    if (queue == Queue::Load) {
        for (auto &u : units_) {
            if (u.queue == queue && u.phase == Phase::Memory)
                finish_dma_if_ready(u);
        }
    }
    feed();
}

/* ---- helpers ------------------------------------------------------------------ */

/*
 * plan_transfer - split unit.cur.rows into DMA requests.
 * Row r lives at @base + r * @stride; each request is at most dma_max_bytes.
 */
bool GemminiDevice::plan_transfer(Slot &unit, MemoryOp op, uint64_t base, uint64_t stride,
                                  uint32_t tile_cols, uint32_t image_cols)
{
    unit.cur.op = op;
    const uint32_t rows = unit.cur.broadcast ? 1 : uint32_t(unit.cur.rows.size());
    unit.cur.requests_total = rows * unit.cur.requests_per_row;
    for (uint32_t r = 0; !unit.cur.zero_fill && r < rows; ++r) {
        const auto bytes = uint32_t(unit.cur.rows[r].size());

        /* The whole row, last byte included, must sit below 2^64. */
        uint64_t row_base;
        const uint64_t pixel = tile_cols ? uint64_t(r / tile_cols) * image_cols + r % tile_cols : r;
        if (__builtin_mul_overflow(pixel, stride, &row_base) ||
            __builtin_add_overflow(row_base, base, &row_base) ||
            bytes - 1 > UINT64_MAX - row_base) {
            unit.cur.to_submit.clear();
            return false;
        }

        /* DMA.scala:180-199,419-465: smallest aligned envelope that
         * covers the most remaining bytes. Only move its useful lanes. */
        for (uint32_t off = 0; off < bytes;) {
            uint32_t packet = 0, size = 0;
            for (uint64_t s = config_.dma_bus_bits / 8; s <= config_.dma_max_bytes; s *= 2) {
                const uint32_t covered = std::min<uint64_t>(bytes - off, s - ((row_base + off) % s));
                if (covered > size) {
                    size = covered;
                    packet = uint32_t(s);
                }
            }
            unit.cur.to_submit.push_back({row_base + off, r, off, size, packet});
            off += size;
        }
    }
    if (!functional_active_)
        dma_edge(unit);
    return true;
}

std::optional<uint64_t> GemminiDevice::submit_packet(const Queued &q, MemoryOp op, const Chunk &c,
                                                     const std::vector<uint8_t> *row)
{
    MemoryRequest req{op, c.address, c.size, {}};
    if (row)
        req.data.assign(row->begin() + c.offset, row->begin() + c.offset + c.size);
    req.command_id = q.command.command_id;
    req.hart_id = q.command.hart_id;
    const auto id = memory_port().try_submit(req);
    if (id)
        trace(MemoryEvent{0, *id, req.command_id, op, c.address, c.size, false});
    return id;
}

/*
 * One registered stream row per direction. A Get needs one issue edge,
 * a Put one per A beat. The next row can fire on the last packet's edge.
 * Trace/MemoryPort see useful payload only; no invented padding accesses.
 */
void GemminiDevice::issue_packet(Slot &unit)
{
    auto &x = unit.cur;
    if (!dma_.can_get(now()))
        return;
    if (const auto id = submit_packet(unit.q, x.op, x.to_submit.front()))
        dma_.accept_get(now(), unit, *id);
}

void GemminiDevice::dma_edge(Slot &unit)
{
    auto &x = unit.cur;
    const bool read = x.op == MemoryOp::Read;
    const auto &stream = read ? dma_.reader() : dma_.writer();
    auto count = [&](unsigned e) { activity_[e].total += timing_.clock.period; };
    if (stream.owner == &unit) {
        count(read ? 18 : 21);
        issue_packet(unit);
    }

    if (x.row_state != RowState::Done) {
        // On this target the ACC is two-port, not two-sub-bank SRAM.
        // An accumulating write takes its bank's read port for that edge
        // (AccumulatorMem.scala:137-147,326-335). Ordinary writes do not.
        const auto &st = store_.config();
        const auto n = x.requests_sent;
        uint32_t source_row = x.dst.address.row;
        bool local_read = !read;
        if (local_read && st.pool_stride) {
            const auto tap = n % x.requests_per_row, pixel = n / x.requests_per_row;
            const int y = int(pixel / st.pocols * st.pool_stride + tap / st.pool_size) - st.upad;
            const int col = int(pixel % st.pocols * st.pool_stride + tap % st.pool_size) - st.lpad;
            local_read = y >= 0 && col >= 0 && y < st.orows && col < st.ocols;
            if (local_read)
                source_row += y * st.ocols + col;
        } else if (local_read) {
            source_row += n / x.requests_per_row + (n % x.requests_per_row) * config_.dim;
        }
        const auto bank_rows = mem_.acc_rows() / config_.acc_banks;
        const int acc_bank = local_read && x.from_acc ? int(source_row / bank_rows) : -1;
        const int sp_bank = local_read && !x.from_acc ? int(source_row / config_.spad_bank_rows) : -1;
        // AccumulatorMem.scala:294-310,326-335: one unconsumed response
        // per bank, RMW owns the read port, and no forwarding from either
        // of the two pending write registers (GemminiConfigs.scala:48).
        const bool rmw = acc_bank >= 0 && std::any_of(acc_writes_.begin(), acc_writes_.end(),
            [&](const AccWrite &w) {
                return (w.accumulate && w.edge == now() && int(w.row / bank_rows) == acc_bank) ||
                       (w.row == source_row && w.edge < now() &&
                        now() <= w.edge + 2 * timing_.clock.period);
            });
        const bool store_ready = !read && store_.can_accept(acc_bank, sp_bank);
        const bool sending = x.row_state == RowState::Sending;
        if (sending)
            count(read ? 9 : 12);
        if (x.row_state == RowState::WaitFirst)
            count(read ? 8 : 11);
        if (x.requests_sent == x.requests_total) {
            x.row_state = RowState::Done;   /* single request: one sending_rows tail */
        } else if (read ? (!stream.owner || x.zero_fill) :
                          (!rmw && store_ready)) {
            const bool last_block = ++x.requests_sent % x.requests_per_row == 0;
            if (!read) {
                store_.enqueue(unit, now(), acc_bank, sp_bank, last_block);
            } else if (last_block && !x.zero_fill) {
                dma_.begin_read(unit);
            } else if (x.zero_fill) {
                // ZeroWriter.scala:52-64 emits one block per fire; no Get.
                reserve_local_writes(unit, edge_after_cycles(2), blocks_for(x.dst.cols, config_.dim),
                                     x.requests_sent - 1, 0);
            }
            x.row_state = sending && x.requests_sent == x.requests_total
                              ? RowState::Done : RowState::Sending;
        } else {
            count(read ? 10 : 14);
            if (!sending)
                x.row_state = RowState::WaitFirst;
        }
        if (x.row_state == RowState::Done) {
            port_free_[int(unit.queue)] = edge_after_cycles(1);
            try_issue();
        }
    }
    unit.pace_wait = x.row_state != RowState::Done || stream.owner == &unit;
    if (unit.pace_wait)
        unit.event = edge_after_cycles(1);
    finish_dma_if_ready(unit);
}

void GemminiDevice::reserve_local_writes(Slot &unit, Tick first, uint32_t blocks,
                                         uint32_t row, uint32_t first_block)
{
    auto &x = unit.cur;
    auto &free = local_free_[x.dst.address.is_acc];
    // VectorScalarMultiplier.scala:65-77,131-138,158-179 and
    // PixelRepeater.scala:44-54,74-85. Identity bypasses the four scale
    // units, but neither broadcast nor packed pixels bypasses SRAM writes.
    const uint32_t repeats = x.broadcast && !x.mvin_scale_bits ? x.dst.rows : 1;
    const uint64_t writes = uint64_t(blocks) * repeats;
    const Tick step = x.pixel_repeats * timing_.clock.period;
    Tick start = std::max(first, free);
    if (!x.dst.address.is_acc) {
        while (!sp_writes_.empty() && sp_writes_.front().edge < now())
            sp_writes_.pop_front();
        for (uint32_t b = 0; b < blocks; ++b)
            for (uint32_t i = 0; i < repeats; ++i) {
                const uint64_t addr = x.dst.address.row + uint64_t(first_block + b) *
                    x.block_stride + row + repeats - 1 - i;
                const uint64_t floor = addr < mem_.spad_rows() / 2 ? 0 : mem_.spad_rows() / 2;
                for (uint32_t j = 0; j < x.pixel_repeats; ++j) {
                    const uint32_t sub = x.pixel_repeats - 1 - j;
                    if (addr >= floor + sub)
                        sp_writes_.push_back({start + (b * repeats + i) * step +
                            j * timing_.clock.period, uint32_t((addr-sub) / config_.spad_bank_rows)});
                }
            }
    }
    if (x.dst.address.is_acc) {
        const Tick latency = 2 * timing_.clock.period; // GemminiConfigs.scala:48
        while (!acc_writes_.empty() && acc_writes_.front().edge + latency < now())
            acc_writes_.pop_front();
        for (uint32_t b = 0; b < blocks; ++b)
            for (uint32_t i = 0; i < repeats; ++i) {
                const auto addr = x.dst.address.row + (first_block + b) * x.block_stride +
                                  row + repeats - 1 - i;
                const Tick offset = (b * repeats + i) * step;
                if (x.dst.address.accumulate)
                    for (auto it = acc_writes_.rbegin(); it != acc_writes_.rend(); ++it) {
                        if (it->edge + latency < start + offset)
                            break;
                        if (it->row == addr) {
                            start = it->edge + latency + timing_.clock.period - offset;
                            break;
                        }
                    }
                acc_writes_.push_back({start + offset, uint32_t(addr), x.dst.address.accumulate});
            }
    }
    free = start + writes * step;
    x.local_done = free;
}

void GemminiDevice::finish_dma_if_ready(Slot &unit)
{
    if (unit.cur.row_state != RowState::Done || !unit.cur.to_submit.empty() ||
        !unit.cur.in_flight.empty() || unit.cur.pending_returns)
        return;
    if (unit.queue == Queue::Load) {
        const Entry &load = *rs_.find(unit.seq);
        for (const Entry &older : rs_) {
            if (older.seq == load.seq)
                break;
            if (older.queue == Queue::Load && older.opa.overlaps(load.opa))
                return;
        }
    }
    schedule_finish(unit, 0);
    unit.event = std::max(unit.event, unit.cur.local_done);
}

/* ---- CONFIG ----------------------------------------------------------------- */

void GemminiDevice::do_config(Slot &unit)
{
    const auto &cmd = unit.q.command;
    const auto ctx = footprint_context();
    switch (isa::decode_config_kind(cmd.rs1)) {
    case ConfigKind::Execute:
        execute_.configure(cmd, [&](const char *reason) { fault(unit, reason); });
        return;
    case ConfigKind::Load:
        if (const char *reason = load_.configure(cmd, ctx))
            fault(unit, reason);
        return;
    case ConfigKind::Store:
        store_.configure(cmd);
        return;
    case ConfigKind::Normalization:
        return fault(unit, "CONFIG_NORM: default Gemmini has no normalization unit");
    }
}

} /* namespace diollama::npu::gemmini */
