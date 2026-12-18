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
#include "npu/FloatFormat.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <iterator>
#include <stdexcept>

namespace diollama::npu::gemmini
{

using isa::ConfigKind;
using isa::DecodeStatus;
using isa::Funct;
using isa::MatrixOperand;

namespace
{

constexpr uint32_t FP32_ONE     = 0x3f800000u;
constexpr uint32_t SCALE_KEEP   = 0xffffffffu;   /* CONFIG_ST: keep previous scale */
constexpr uint8_t IGELU         = 3;

/* Configs.scala mvin_scale_args / acc_scale_args: convert to fp32, FMA
 * with +0, round to even, then saturate to the narrow port's width.
 * RecFNToIN also returns signed limits for infinities, and max for NaN. */
void scale_row(std::vector<int64_t> &elems, uint32_t scale_bits, uint32_t bits)
{
    float scale;
    std::memcpy(&scale, &scale_bits, sizeof scale);
    std::fenv_t env;
    std::feholdexcept(&env);
    std::fesetround(FE_TONEAREST);
    for (auto &v : elems) {
        const float product = std::fma(float(v), scale, 0.0f);
        if (std::isnan(product) || product >= float(signed_max(bits)))
            v = signed_max(bits);
        else if (product <= float(signed_min(bits)))
            v = signed_min(bits);
        else
            v = int64_t(std::nearbyint(product));
    }
    std::fesetenv(&env);
}

/* Trace identity of a command: the unit that runs it and its mnemonic. */
struct TraceId
{
    Unit        unit;
    const char *name;
};

TraceId trace_id(Funct funct)
{
    switch (funct) {
    case Funct::Mvin:              return {Unit::Load,    "MVIN"};
    case Funct::Mvin2:             return {Unit::Load,    "MVIN2"};
    case Funct::Mvin3:             return {Unit::Load,    "MVIN3"};
    case Funct::Mvout:             return {Unit::Store,   "MVOUT"};
    case Funct::Preload:           return {Unit::Execute, "PRELOAD"};
    case Funct::ComputePreloaded:  return {Unit::Execute, "COMPUTE_PRELOADED"};
    case Funct::ComputeAccumulate: return {Unit::Execute, "COMPUTE_ACCUMULATED"};
    case Funct::Config:            return {Unit::Config,  "CONFIG"};
    case Funct::Flush:             return {Unit::Config,  "FLUSH"};
    case Funct::LoopWs:            return {Unit::Config,  "LOOP_WS"};
    case Funct::Counter:           return {Unit::Config,  "COUNTER"};
    case Funct::LoopConvWs:        return {Unit::Config,  "LOOP_CONV_WS"};
    case Funct::LoopConvConfig1:
    case Funct::LoopConvConfig2:
    case Funct::LoopConvConfig3:
    case Funct::LoopConvConfig4:
    case Funct::LoopConvConfig5:
    case Funct::LoopConvConfig6:   return {Unit::Config,  "LOOP_CONV_CONFIG"};
    case Funct::LoopWsBounds:
    case Funct::LoopWsAddrsAB:
    case Funct::LoopWsAddrsDC:
    case Funct::LoopWsStridesAB:
    case Funct::LoopWsStridesDC:   return {Unit::Config,  "LOOP_WS_CONFIG"};
    default:                       return {Unit::Config,  "OTHER"};
    }
}

/* Chisel log2Up: bits needed to index @n entries (at least 1). */
uint32_t log2_up(uint64_t n)
{
    uint32_t bits = 1;
    while ((uint64_t{1} << bits) < n)
        ++bits;
    return bits;
}

/* CONFIG_LD block stride and CONFIG_EX A/C strides share this width
 * (GemminiConfigs.scala:166-169). */
uint16_t narrow_local_stride(uint16_t stride, const LocalMemory &mem)
{
    const uint32_t bits = std::min<uint32_t>(
        16, std::max(log2_up(mem.acc_rows()), log2_up(mem.spad_rows())));
    return uint16_t(stride & ((1u << bits) - 1));
}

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

uint32_t blocks_for(uint32_t cols, uint32_t dim)
{
    return (cols + dim - 1) / dim;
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
      mem_(config, AccumulatePolicy::Wrap)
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
            Unit u;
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
    if (q.funct != Funct::Counter && !generated_.empty()) {
        // The second context can be configured while the head is generating
        // commands. Do not pass raw commands or mix the two unrollers.
        const Funct head = loops_.at(generated_.front().parent).q.funct;
        const bool same = head == Funct::LoopWs ?
            (q.funct >= Funct::LoopWs && q.funct <= Funct::LoopWsStridesDC) :
            (q.funct == Funct::LoopConvWs ||
             (q.funct >= Funct::LoopConvConfig1 && q.funct <= Funct::LoopConvConfig6));
        if (!same || generated_.front().parent != generated_.back().parent)
            return Accept::Stall;
    }
    auto retire_now = [&] {
        trace_command(q, Stage::Accepted);
        trace_command(q, Stage::Issued);
        trace_command(q, Stage::Retired);
        return Accept::Accepted;
    };

    switch (q.funct) {
    case Funct::Counter:
        trace_command(q, Stage::Accepted);
        trace_command(q, Stage::Issued);
        do_counter(command);
        trace_command(q, Stage::Retired);
        return Accept::Accepted;
    case Funct::Flush:
        return retire_now();
    case Funct::LoopWsBounds:
        loop_.bounds = isa::decode_loop_ws_bounds(command.rs1, command.rs2);
        return retire_now();
    case Funct::LoopWsAddrsAB:
        loop_.a = command.rs1;
        loop_.b = command.rs2;
        return retire_now();
    case Funct::LoopWsAddrsDC:
        loop_.d = command.rs1;
        loop_.c = command.rs2;
        return retire_now();
    case Funct::LoopWsStridesAB:
        loop_.a_stride = command.rs1;
        loop_.b_stride = command.rs2;
        return retire_now();
    case Funct::LoopWsStridesDC:
        loop_.d_stride = command.rs1;
        loop_.c_stride = command.rs2;
        return retire_now();
    case Funct::LoopWs:
        trace_command(q, Stage::Accepted);
        trace_command(q, Stage::Issued);
        expand_loop_ws(q);
        start_loop();
        return Accept::Accepted;
    case Funct::LoopConvConfig1:
    case Funct::LoopConvConfig2:
    case Funct::LoopConvConfig3:
    case Funct::LoopConvConfig4:
    case Funct::LoopConvConfig5:
    case Funct::LoopConvConfig6: {
        const auto index = uint32_t(q.funct) - uint32_t(Funct::LoopConvConfig1);
        conv_.rs1[index] = command.rs1;
        conv_.rs2[index] = command.rs2;
        return retire_now();
    }
    case Funct::LoopConvWs:
        trace_command(q, Stage::Accepted);
        trace_command(q, Stage::Issued);
        expand_loop_conv(q);
        start_loop();
        return Accept::Accepted;
    default:
        break;
    }

    if (timing_.functional && rs_.empty() && generated_.empty() &&
        !store_pending() && write_acks_.empty()) {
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
    for (auto *stream : {&reader_, &writer_})
        stream->latency += uint32_t(cycles * stream->outstanding);
    if (!activity_followed_) {
        last_entry_ = now();
        return;
    }
    // One pass over the units: this runs at every entry point.
    bool ld = false, st = false, ex = false;
    for (const Unit &u : units_) {
        if (!u.busy || u.phase == Phase::Start)
            continue;
        ld |= u.queue == Queue::Load;
        st |= u.queue == Queue::Store;
        ex |= u.queue == Queue::Execute;
    }
    for (uint8_t e : {1, 2, 3, 4, 5, 6, 7, 13}) {
        Activity  &a  = activity_[e];
        const bool on = e == 13 ? store_.config.pool_stride != 0 : event_active(e, ld, st, ex);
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
        case 4: return reader_.bytes;
        case 5: return writer_.bytes;
        case 6: return timing_.functional ? 0 : reader_.latency;
        case 7: return timing_.functional ? 0 : writer_.latency;
        }
        if (timing_.functional || c.event < 1 || c.event > 3)
            return 0;
        const Queue queue = c.event == 1 ? Queue::Load :
                            c.event == 2 ? Queue::Store : Queue::Execute;
        return uint32_t(std::count_if(rs_.begin(), rs_.end(),
                                     [&](const Entry &e) { return e.queue == queue; }));
    };
    Counter &selected = counters_[f.index];
    const uint32_t value = counter_snapshot_ ? selected.snapshot :
                                              live(selected, selected.external);
    if (f.reset) {
        reader_.bytes = writer_.bytes = reader_.latency = writer_.latency = 0;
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
    Entry e = make_entry(q);
    const auto used = std::count_if(rs_.begin(), rs_.end(),
                                    [&](const Entry &o) { return o.queue == e.queue; });
    if (uint32_t(used) >= capacity(e.queue))
        return false;

    allocate_config(q);

    e.seq = next_seq_++;
    // Controller.scala:131,145,155,162; LoopConv:1212, LoopMatmul:808.
    // Raw commands traverse four registered queues before RS, generated
    // matmul commands only unrolled_cmd (conv also traverses LoopMatmul).
    // RS alloc -> issue and controller command FIFO are also registered.
    const unsigned ingress = !q.parent ? 4 :
        loops_.at(q.parent).q.funct == Funct::LoopConvWs ? 2 : 1;
    e.earliest = edge_after_cycles(ingress + 2);
    e.q.accepted = now();
    rs_.push_back(e);
    trace_command(q, Stage::Accepted);
    return true;
}

void GemminiDevice::allocate_config(const Queued &q)
{
    /* Later operand ranges see this CONFIG's strides (RTL: config regs). */
    if (q.funct == Funct::Config) {
        switch (isa::decode_config_kind(q.command.rs1)) {
        case ConfigKind::Execute: {
            const auto f = isa::decode_config_ex(q.command.rs1, q.command.rs2);
            alloc_a_stride_ = narrow_local_stride(f.a_stride, mem_);
            alloc_c_stride_ = narrow_local_stride(f.c_stride, mem_);
            if (!f.set_only_strides) {
                alloc_a_transpose_ = f.a_transpose;
                alloc_b_transpose_ = f.b_transpose;
                alloc_ws_ = configured_ws(f.weight_stationary);
            }
            break;
        }
        case ConfigKind::Load: {
            const auto f = isa::decode_config_ld(q.command.rs1, q.command.rs2);
            if (f.state_id <= 2) {
                alloc_block_stride_[f.state_id] = narrow_local_stride(f.block_stride, mem_);
                alloc_pixel_repeats_[f.state_id] = std::max<uint8_t>(1, f.pixel_repeats);
            }
            break;
        }
        case ConfigKind::Store: {
            const auto f = isa::decode_config_st(q.command.rs1, q.command.rs2);
            alloc_store_rows_ = f.pool_stride || f.pool_size ? f.orows * f.ocols : 0;
            break;
        }
        default:
            break;
        }
    }

}

void GemminiDevice::start_loop()
{
    if (timing_.functional && rs_.empty() && !store_pending() &&
        write_acks_.empty() && !loop_needs_timing())
        run_functional();
    else
        feed();
}

bool GemminiDevice::loop_needs_timing() const
{
    // OS fusion depends on which commands are visible to EX at writeback.
    // The RS also has no DRAM alias scoreboarding across LD and ST.
    LoadState loads[3] = {load_[0], load_[1], load_[2]};
    auto st = store_.config;
    using Span = std::pair<uint64_t, uint64_t>; // inclusive byte bounds
    std::vector<Span> reads, writes;
    for (const auto &q : generated_) {
        const auto &cmd = q.command;
        switch (q.funct) {
        case Funct::Preload: case Funct::ComputePreloaded: case Funct::ComputeAccumulate:
            if (!exec_.weight_stationary)
                return true;
            continue;
        case Funct::Config:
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
        const bool write = q.funct == Funct::Mvout;
        if (!write && !cmd.rs1)
            continue; // zero writer
        const auto m = isa::decode_matrix_operand(cmd.rs2, layout_);
        const auto &ld = loads[q.funct == Funct::Mvin ? 0 : q.funct == Funct::Mvin2 ? 1 : 2];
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
        active_ = &functional_unit_.emplace();
        active_->q = q;
        active_->q.accepted = now();
        functional_active_ = true;
        allocate_config(q);
        trace_command(q, Stage::Accepted);
        trace_command(q, Stage::Issued);
        const Work before = work_now();
        if (start_dma(q) && !cur().to_submit.empty()) {
            functional_work_ = work_now() - before;
            submit_functional_dma();
            return;
        }
        apply_command(q);
        retire_functional(q, work_now() - before);
    }
    functional_active_ = false;
    active_ = nullptr;
    unstall();
}

void GemminiDevice::submit_functional_dma()
{
    auto &x = cur();
    while (!x.to_submit.empty()) {
        const Chunk c = x.to_submit.front();
        const auto id = submit_packet(front(), x.op, c,
                                      x.op == MemoryOp::Write ? &x.rows[c.row] : nullptr);
        if (!id)
            break;
        x.in_flight.emplace(*id, c);
        x.to_submit.pop_front();
    }
}

void GemminiDevice::functional_memory_responded()
{
    auto &x = cur();
    while (auto response = memory_port().poll_response()) {
        const auto it = x.in_flight.find(response->id);
        if (it == x.in_flight.end())
            throw std::logic_error("GemminiDevice: response for unknown request");
        const Chunk c = it->second;
        x.in_flight.erase(it);
        if (x.op == MemoryOp::Read)
            finish_read_packet(c, *response);
        else
            finish_write_packet(front(), c, response->id, response->status == MemoryStatus::Ok);
    }
    if (!x.to_submit.empty())
        submit_functional_dma();
    if (!x.in_flight.empty())
        return;
    const Work before = work_now();
    apply_command(front());
    Work work = functional_work_;
    work += work_now() - before;
    functional_work_ = {};
    retire_functional(front(), work);
    run_functional();
}

/* Functional path: no RS entry; the work goes straight to the Retired
 * event, or into the loop of a generated command. */
void GemminiDevice::retire_functional(const Queued &q, const Work &work)
{
    credit(q, nullptr, work);
    trace_command(q, Stage::Retired, cur().faulted, q.parent ? Work{} : work);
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
                    if (older.funct == Funct::Config) {
                        if (isa::decode_config_kind(older.command.rs1) != ConfigKind::Store)
                            return true;
                        future_store_config = isa::decode_config_st(older.command.rs1,
                                                                    older.command.rs2);
                        return false;
                    }
                    auto o = make_entry(older);
                    if (future_store_config && older.funct == Funct::Mvout) {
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
                    return conflicts(e, o);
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
    const uint64_t blocks_in  = max_blocks(config_.input_bits);
    const uint64_t blocks_acc = max_blocks(config_.accumulator_bits);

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
    if (store_pending())
        next = store_edge_;
    if (!d_returns_.empty() && (!next || d_returns_.front().at < *next))
        next = d_returns_.front().at;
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
        const Unit &u = units_[i];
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
    if (!d_returns_.empty() && d_returns_.front().at == now()) {
        const auto d = d_returns_.front();
        d_returns_.pop_front();
        if (d.unit) {
            active_ = d.unit;
            --reader_.outstanding;
            --cur().pending_returns;
            finish_dma_if_ready();
        } else {
            const auto &[q, c] = write_acks_.at(d.id);
            finish_write_packet(q, c, d.id, d.ok);
            write_acks_.erase(d.id);
            --writer_.outstanding;
            if (timing_.serial)
                try_issue();
        }
        return;
    }
    if (store_pending() && store_edge_ == now()) {
        store_edge();
        return;
    }
    /* Device::advance asks next_event() right before this and only sets now() in between. */
    const size_t index = earliest_unit_ != NO_UNIT ? earliest_unit_ : earliest_unit();
    earliest_unit_ = NO_UNIT;
    Unit *next = &units_[index];

    if (next->phase == Phase::Start) {
        start_unit(*next);
    } else if (next->phase == Phase::Mesh) {
        active_ = next;
        mesh_edge();
    } else if (next->phase == Phase::Finish) {
        finish_unit(*next);
    } else {
        active_         = next;
        next->pace_wait = false;
        dma_edge();
    }
}

/*
 * Return the source ID to its stream. Only clock edges issue new rows;
 * a response can arrive between edges or out of command order.
 */
void GemminiDevice::memory_responded()
{
    if (functional_active_)
        return functional_memory_responded();
    track_activity();
    while (auto response = memory_port().poll_response()) {
        const auto ack = write_acks_.find(response->id);
        if (ack != write_acks_.end()) {
            // Scratchpad.scala:197-202: independent stream IDs but a
            // single D sink. A Put ack cannot pass a held Get beat.
            const Tick at = std::max(now(), last_d_beat_);
            d_returns_.push_back({at, nullptr, response->id,
                                  response->status == MemoryStatus::Ok});
            last_d_beat_ = at + timing_.clock.period;
            continue;
        }
        active_ = nullptr;
        for (Unit &u : units_)
            if (u.busy && u.cur.in_flight.count(response->id))
                active_ = &u;
        if (!active_)
            throw std::logic_error("GemminiDevice: response for unknown request");

        const auto it = cur().in_flight.find(response->id);
        const Chunk chunk = it->second;
        cur().in_flight.erase(it);
        // The host returns a whole packet, but StreamReader pops its ID
        // on the last D beat (DMA.scala:85-92). Serialize the returned
        // packets, not the Gets: up to 16 independent reads can be pending.
        const uint32_t beats = chunk.packet_bytes / (config_.dma_bus_bits / 8);
        const Tick first = std::max(now(), last_d_beat_);
        const Tick last = first + (beats - 1) * timing_.clock.period;
        last_d_beat_ = last + timing_.clock.period;
        ++cur().pending_returns;
        d_returns_.push_back({last, active_, 0, true});
        const auto row_bytes = packed_bytes(config_.dim, cur().elem_bits);
        const auto blocks = (chunk.offset + chunk.size - 1) / row_bytes - chunk.offset / row_bytes + 1;
        // BeatMerger output register, scaler input register; narrow identity
        // goes through the scale reorder entry and PixelRepeater as well.
        const bool wide = cur().wide_mvin;
        if (cur().mvin_scale_bits) {
            const Tick period = timing_.clock.period;
            const uint32_t repeats = cur().broadcast ? cur().dst.rows : 1;
            Tick input = timing_.clock.edge_at_or_after(last) + period;
            auto &fp = fp_scalers_[wide];
            Tick &input_free = config_.is_float() ? fp.input_free : scale_input_free_;
            for (uint32_t b = 0; b < blocks; ++b) {
                input = std::max(input, input_free);
                // BeatMerger can accept the first beat of the next packet
                // on the edge its last local block enters the scaler.
                last_d_beat_ = std::max(last_d_beat_, input);
                for (uint32_t i = 0; i < repeats; ++i) {
                    if (config_.is_float()) {
                        // ConfigsFP: num_scale_units = -1. Each input register
                        // feeds a full vector per edge, even for scale 1.
                        // Only the narrow path passes through PixelRepeater.
                        const unsigned stages = wide ? 4 : 5;
                        input += period;
                        if (fp.writes.size() == stages) {
                            input = std::max(input, fp.writes.front());
                            fp.writes.pop_front();
                        }
                        reserve_local_writes(input + stages * period, 1, chunk.row + repeats - 1 - i,
                                             chunk.offset / row_bytes + b);
                        fp.writes.push_back(cur().local_done - period);
                        input_free = input;
                        continue;
                    }
                    Tick tag = std::max(input + period, scale_tags_free_[scale_tail_]);
                    const Tick lanes = std::max(tag + period, scale_lanes_free_);
                    scale_lanes_free_ = lanes + ((config_.dim + 3) / 4) * period;
                    // Registered arbitration, four multiply stages, registered
                    // completion mask; one more edge through PixelRepeater.
                    const Tick out = scale_lanes_free_ + 5 * period;
                    reserve_local_writes(out + period, 1, chunk.row + repeats - 1 - i,
                                         chunk.offset / row_bytes + b);
                    scale_tags_free_[scale_tail_] = std::max(out + period, cur().local_done - period);
                    scale_tail_ = (scale_tail_ + 1) % 3;
                    input_free = tag;
                    input = tag;
                }
            }
        } else {
            reserve_local_writes(timing_.clock.edge_at_or_after(last) +
                                 (wide ? 2 : 4) * timing_.clock.period, blocks,
                                 chunk.row, chunk.offset / row_bytes);
        }
        finish_read_packet(chunk, *response);
        finish_dma_if_ready();
    }
}

void GemminiDevice::finish_read_packet(const Chunk &c, const MemoryResponse &response)
{
    trace(MemoryEvent{0, response.id, front().command.command_id,
                      MemoryOp::Read, c.address, c.size, true});
    if (response.status != MemoryStatus::Ok) {
        if (!cur().faulted)
            fault("DMA request failed");
        return;
    }
    /* DMA.scala:317/618 counts each Get D beat, but only one Put ack. */
    reader_.bytes += c.packet_bytes * (c.packet_bytes / (config_.dma_bus_bits / 8));
    std::copy(response.data.begin(), response.data.end(),
              cur().rows[c.row].begin() + c.offset);
}

void GemminiDevice::finish_write_packet(const Queued &q, const Chunk &c, uint64_t id, bool ok)
{
    trace(MemoryEvent{0, id, q.command.command_id, MemoryOp::Write, c.address, c.size, true});
    if (ok)
        writer_.bytes += c.packet_bytes;
    else
        raise_fault(q.parent ? q.parent : q.command.command_id, "DMA write failed");
}

/* ---- reservation station --------------------------------------------------- */

uint32_t GemminiDevice::capacity(Queue queue) const
{
    switch (queue) {
    case Queue::Load:    return timing_.rs_entries_load;
    case Queue::Execute: return timing_.rs_entries_execute;
    case Queue::Store:   return timing_.rs_entries_store;
    }
    return 0;
}

/*
 * Queue and local-memory operand ranges of a command (RTL
 * ReservationStation.scala: op1 / op2 / dst, then opa / opb):
 *
 *   MVINx    opa = dst rows: (blocks - 1) * block_stride + rows
 *   MVOUT    opa = source rows
 *   PRELOAD  opa = C rows * c_stride (dst), opb = B rows
 *   COMPUTE  opa = A rows * a_stride,       opb = D rows
 *   CONFIG   no operand; queue by kind (EX, LD, ST/NORM)
 *
 * A garbage operand has no range and never conflicts.
 */
GemminiDevice::Entry GemminiDevice::make_entry(const Queued &q)
{
    Entry e{0, q, Queue::Execute, {}, {}, false, false, false};
    const RawCommand &c = q.command;

    auto range = [&](uint64_t reg, uint64_t rows) {
        const auto m = isa::decode_matrix_operand(reg, layout_);
        Range r;
        r.valid = !m.address.garbage && rows > 0;
        r.acc   = m.address.is_acc;
        r.start = m.address.row;
        r.end   = m.address.row + rows;
        if (e.queue == Queue::Execute && r.end > (r.acc ? mem_.acc_rows() : mem_.spad_rows())) {
            r.start = 0;     /* one conservative interval for a wrapped tile */
            r.end = r.acc ? mem_.acc_rows() : mem_.spad_rows();
        }
        return r;
    };
    auto operand = [&](uint64_t reg) { return mesh_operand(reg); };

    switch (q.funct) {
    case Funct::Mvin:
    case Funct::Mvin2:
    case Funct::Mvin3: {
        const uint32_t id     = q.funct == Funct::Mvin ? 0 : q.funct == Funct::Mvin2 ? 1 : 2;
        const auto     m      = isa::decode_matrix_operand(c.rs2, layout_);
        const uint64_t blocks = blocks_for(m.cols, config_.dim);
        e.queue      = Queue::Load;
        e.opa        = range(c.rs2, (blocks ? blocks - 1 : 0) * alloc_block_stride_[id] + m.rows);
        if (!m.address.is_acc) {
            const uint64_t floor = m.address.row < mem_.spad_rows() / 2 ? 0 : mem_.spad_rows() / 2;
            e.opa.start -= std::min<uint64_t>(alloc_pixel_repeats_[id] - 1,
                                             e.opa.start - floor);
        }
        e.opa_is_dst = true;
        break;
    }
    case Funct::Mvout: {
        const auto     m      = isa::decode_matrix_operand(c.rs2, layout_);
        const uint64_t blocks = blocks_for(m.cols, config_.dim);
        e.queue = Queue::Store;
        e.opa   = range(c.rs2, alloc_store_rows_ ? alloc_store_rows_ :
                            (blocks ? blocks - 1 : 0) * config_.dim + m.rows);
        break;
    }
    case Funct::Preload:
        e.opa = range(c.rs2, uint64_t(operand(c.rs2).rows) * std::max<uint16_t>(1, alloc_c_stride_));
        if (!alloc_ws_ && e.opa.valid) {
            /* OS counts backwards: base + DIM-1 - counter*c_stride. */
            const uint64_t capacity = e.opa.acc ? mem_.acc_rows() : mem_.spad_rows();
            const uint64_t end = uint64_t(operand(c.rs2).address.row) + config_.dim;
            const uint64_t offset = uint64_t(config_.dim - 1) * alloc_c_stride_;
            const bool wraps = end <= offset || end > capacity;
            e.opa.start = wraps ? 0 : end - 1 - offset;
            e.opa.end = wraps ? capacity : end;
        }
        e.opb = range(c.rs1, alloc_ws_ && alloc_b_transpose_ ?
                              operand(c.rs1).cols : operand(c.rs1).rows);
        e.opa_is_dst = true;
        break;
    case Funct::ComputePreloaded:
    case Funct::ComputeAccumulate:
        e.opa = range(c.rs1, uint64_t(alloc_a_transpose_ ? operand(c.rs1).cols :
                                                        operand(c.rs1).rows) * std::max<uint16_t>(1, alloc_a_stride_));
        e.opb = range(c.rs2, !alloc_ws_ && alloc_b_transpose_ ?
                             operand(c.rs2).cols : operand(c.rs2).rows);
        break;
    case Funct::Config:
        switch (isa::decode_config_kind(c.rs1)) {
        case ConfigKind::Execute: e.queue = Queue::Execute; break;
        case ConfigKind::Load:    e.queue = Queue::Load;    break;
        default:                  e.queue = Queue::Store;   break;
        }
        break;
    default:
        break;                             /* faulted when started */
    }
    return e;
}

/*
 * Must @newer wait for @older (older in program order, not completed)?
 * Same queue: no; issue order alone serializes it. Across queues the RTL
 * hazards (RAW / WAR / WAW on local rows):
 *
 *   newer LD  vs EX: dst overlaps EX opa or opb    vs ST: dst overlaps ST src
 *   newer EX  vs LD: opa or opb overlaps LD dst    vs ST: EX dst overlaps ST src
 *   newer ST  vs LD: src overlaps LD dst           vs EX: src overlaps EX dst
 */
bool GemminiDevice::conflicts(const Entry &newer, const Entry &older) const
{
    if (timing_.serial)
        return true;
    if (newer.queue == older.queue)
        return false;

    switch (newer.queue) {
    case Queue::Load:
        return older.queue == Queue::Execute
                   ? newer.opa.overlaps(older.opa) || newer.opa.overlaps(older.opb)
                   : newer.opa.overlaps(older.opa);
    case Queue::Execute:
        return older.queue == Queue::Load
                   ? newer.opa.overlaps(older.opa) || newer.opb.overlaps(older.opa)
                   : newer.opa_is_dst && newer.opa.overlaps(older.opa);
    case Queue::Store:
        return older.queue == Queue::Load
                   ? newer.opa.overlaps(older.opa)
                   : older.opa_is_dst && newer.opa.overlaps(older.opa);
    }
    return false;
}

/*
 * An LD/ST controller issues one command at a time: a command still
 * starting, running its CONFIG, or with DMA requests left to send blocks
 * the next one (only waiting for responses may overlap, up to nCmds).
 */
bool GemminiDevice::issuing(Queue queue) const
{
    return std::any_of(units_.begin(), units_.end(), [&](const Unit &u) {
        return u.busy && u.queue == queue &&
               (u.phase == Phase::Start ||
                (u.phase == Phase::Finish && u.q.funct == Funct::Config) ||
                 (u.phase == Phase::Memory && u.cur.row_state != RowState::Done));
    });
}

/*
 * Give free slots the oldest unissued commands of their queue, in order,
 * while each is free of hazards. Same-queue dependence clears on issue,
 * not completion (ReservationStation.scala:312,319,334,417-431).
 */
void GemminiDevice::try_issue()
{
    if (timing_.serial && (store_pending() || !write_acks_.empty()))
        return;
    for (Queue queue : {Queue::Load, Queue::Execute, Queue::Store}) {
        for (auto it = rs_.begin(); it != rs_.end(); ++it) {
            if (it->queue != queue || it->issued)
                continue;

            if (queue != Queue::Execute && issuing(queue))
                break;
            if (queue == Queue::Execute &&
                std::count_if(units_.begin(), units_.end(), [&](const Unit &u) {
                    return u.busy && u.queue == queue &&
                           (u.q.funct == Funct::Preload) == (it->q.funct == Funct::Preload);
                }) >= timing_.ex_in_flight)
                break;
            auto slot = units_.end();
            for (auto u = units_.begin(); u != units_.end(); ++u)
                if (u->queue == queue && !u->busy && (slot == units_.end() || u->event < slot->event))
                    slot = u;
            if (slot == units_.end())
                break;

            const bool blocked = std::any_of(rs_.begin(), it, [&](const Entry &o) {
                /* CONFIG changes the writeback controls too; it may not
                 * overtake an older mesh result (ExecuteController:541). */
                if (queue == Queue::Execute && o.queue == queue &&
                    (o.q.funct == Funct::Config || (it->q.funct == Funct::Config &&
                                                    o.seq != pending_preload_ && o.seq != delayed_preload_)))
                    return true;
                return conflicts(*it, o);
            });
            if (blocked)
                break;                     /* only the oldest may issue */

            it->issued  = true;
            slot->busy  = true;
            slot->seq   = it->seq;
            slot->q     = it->q;
            slot->phase = Phase::Start;
            slot->event = std::max({slot->event, edge_after_cycles(0), port_free_[int(queue)], it->earliest});
        }
    }
}

GemminiDevice::Entry *GemminiDevice::find(uint64_t seq)
{
    for (Entry &e : rs_)
        if (e.seq == seq)
            return &e;
    throw std::logic_error("GemminiDevice: unknown RS entry");
}

/* Retire an entry: its hazards clear and its RS slot frees. */
void GemminiDevice::complete(uint64_t seq)
{
    const auto it = std::find_if(rs_.begin(), rs_.end(),
                                 [&](const Entry &e) { return e.seq == seq; });
    if (it == rs_.end())
        throw std::logic_error("GemminiDevice: unknown RS entry");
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
GemminiDevice::Work GemminiDevice::work_now() const noexcept
{
    const auto &a = mem_.accesses();
    return {macs_, a.spad_reads, a.spad_writes, a.acc_reads, a.acc_writes};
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
                       trace_id(q.funct).name, q.accepted, q.command.post_tick, reason, false});
    };
    for (const auto *rows : {&store_norm_, &store_scale_, &store_pipe_})
        for (const StoreRow &row : *rows)
            if (!row.packets.empty())
                add(row.q, "store_buffered");
    if (writer_row_ && !writer_row_->packets.empty())
        add(writer_row_->q, "store_buffered");
    for (const auto &[id, ack] : write_acks_)
        add(ack.q, "dma_outstanding");
    std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) {
        return a.accepted != b.accepted ? a.accepted < b.accepted : a.command_id < b.command_id;
    });
    return out;
}

/* ---- command lifecycle ----------------------------------------------------- */

void GemminiDevice::schedule_finish(uint64_t cycles)
{
    active_->phase = Phase::Finish;
    active_->event = edge_after_cycles(cycles);
}

void GemminiDevice::fault(const char *reason)
{
    cur().faulted = true;
    raise_fault(front().parent ? front().parent : front().command.command_id, reason);
}

/* Fault while starting a command: it retires at once with no effect. */
void GemminiDevice::reject(const char *reason)
{
    fault(reason);
    if (!functional_active_)
        schedule_finish(0);
}

bool GemminiDevice::start_dma(const Queued &q)
{
    switch (q.funct) {
    case Funct::Mvin:  start_mvin(q.command, load_[0]); return true;
    case Funct::Mvin2: start_mvin(q.command, load_[1]); return true;
    case Funct::Mvin3: start_mvin(q.command, load_[2]); return true;
    case Funct::Mvout: start_mvout(q.command);         return true;
    default:                                       return false;
    }
}

void GemminiDevice::start_unit(Unit &unit)
{
    /* The mesh may have been reserved after this command was issued (by an
     * older COMPUTE starting at the same tick): start when it is free. */
    const Tick port = port_free_[int(unit.queue)];
    if (port > now()) {
        unit.event = port;
        return;
    }

    active_  = &unit;
    unit.cur = Current{};
    const Queued &q = unit.q;
    trace_command(q, Stage::Issued);
    const Work before = work_now();
    if (start_dma(q)) {
        credit(q, find(unit.seq), work_now() - before);   /* MVOUT reads its rows now */
        return;
    }

    switch (q.funct) {
    case Funct::Config:
        if (unit.queue == Queue::Execute)
            port_free_[int(Queue::Execute)] = edge_after_cycles(timing_.config_cycles);
        schedule_finish(timing_.config_cycles);
        return;

    case Funct::Preload: {
        auto b = mesh_operand(q.command.rs1);
        // A PRELOAD not consumed by the preceding mul_pre needs a mesh
        // pass of its own (ExecuteController.scala:584-596,285-301).
        const bool short_pass = exec_.weight_stationary && b.address.garbage &&
                                !exec_.a_transpose && !exec_.b_transpose;
        const auto rows = covered_preload_ == unit.seq ? 0 :
                          short_pass ? std::min(timing_.ex_min_rows, config_.dim) : config_.dim;
        auto a = mesh_operand(UINT32_MAX), bt = a;
        const auto m = std::find_if(rs_.begin(), rs_.end(), [&](const Entry &e) {
            return e.queue == Queue::Execute && e.seq > unit.seq;
        });
        if (m != rs_.end() && (m->q.funct == Funct::ComputePreloaded ||
                               m->q.funct == Funct::ComputeAccumulate)) {
            if (exec_.weight_stationary ? exec_.a_transpose : !exec_.a_transpose)
                a = mesh_operand(m->q.command.rs1);
            if (!exec_.weight_stationary && exec_.b_transpose)
                bt = mesh_operand(m->q.command.rs2);
        }
        if (exec_.a_transpose) std::swap(a.rows, a.cols);
        if (exec_.b_transpose && exec_.weight_stationary) std::swap(b.rows, b.cols);
        if (exec_.b_transpose && !exec_.weight_stationary) std::swap(bt.rows, bt.cols);
        cur().mesh[0].tile = a;
        cur().mesh[1].tile = bt;
        cur().mesh[2].tile = b;
        cur().mesh_rows = rows;
        mesh_edge();
        return;
    }
    case Funct::ComputePreloaded:
    case Funct::ComputeAccumulate: {
        auto a = mesh_operand(q.command.rs1), b = mesh_operand(q.command.rs2);
        const Entry *next = nullptr;
        // Scan the controller's queue, not intervening LD/ST commands.
        // A command still behind an RS hazard is not visible to EX.
        const Entry *following = nullptr, *following_compute = nullptr;
        for (const Entry &e : rs_) {
            if (e.seq <= unit.seq || e.queue != Queue::Execute)
                continue;
            if (!e.issued)
                break;
            if (!following && e.q.funct == Funct::Preload) {
                following = &e;
                continue;
            }
            if (following && (e.q.funct == Funct::ComputePreloaded ||
                              e.q.funct == Funct::ComputeAccumulate)) {
                next = following;
                following_compute = &e;
            }
            break;
        }
        auto d = mesh_operand(next ? next->q.command.rs1 : UINT32_MAX);
        if (next) {
            // EX:220-228: don't fuse through a pending destination alias.
            for (const Entry &e : rs_) {
                if (e.seq >= unit.seq || e.q.funct != Funct::Preload)
                    continue;
                auto tag = mesh_operand(e.q.command.rs2).address;
                auto aliases = [&](const MatrixOperand &m) {
                    return !tag.garbage && !m.address.garbage && tag.is_acc == m.address.is_acc &&
                           tag.row == m.address.row;
                };
                if (aliases(d) || aliases(mesh_operand(following_compute->q.command.rs1)) ||
                    aliases(mesh_operand(following_compute->q.command.rs2))) {
                    next = nullptr;
                    d = mesh_operand(UINT32_MAX);
                    break;
                }
            }
        }
        covered_preload_ = next ? next->seq : 0;
        // ExecuteController.scala:123-132,599-620. The transposer input
        // belongs to the following multiply on mul_pre; on single_mul it
        // is disabled (the current tile is already in the transposer).
        if (exec_.weight_stationary ? exec_.a_transpose : !exec_.a_transpose)
            a = mesh_operand(next ? following_compute->q.command.rs1 : UINT32_MAX);
        if (!exec_.weight_stationary && exec_.b_transpose)
            b = mesh_operand(next ? following_compute->q.command.rs2 : UINT32_MAX);
        const uint32_t rows = !exec_.weight_stationary || !d.address.garbage ||
            exec_.a_transpose || exec_.b_transpose ? config_.dim :
            std::max({uint32_t(a.address.garbage ? 1 : a.rows),
                      uint32_t(b.address.garbage ? 1 : b.rows),
                      std::min(timing_.ex_min_rows, config_.dim)});
        if (exec_.a_transpose) std::swap(a.rows, a.cols);
        if (exec_.b_transpose && exec_.weight_stationary) std::swap(d.rows, d.cols);
        if (exec_.b_transpose && !exec_.weight_stationary) std::swap(b.rows, b.cols);
        cur().mesh[0].tile = a;
        cur().mesh[1].tile = b;
        cur().mesh[2].tile = d;
        cur().mesh_rows = rows;
        mesh_edge();
        return;
    }
    default:
        reject("command not modeled yet");
        return;
    }
}

void GemminiDevice::mesh_edge()
{
    auto &x = cur();
    if (!x.mesh_rows) { // PRELOAD consumed on preceding mul_pre
        schedule_finish(uint64_t(timing_.ex_latency_cycles + mesh_extra_cycles_));
        return;
    }
    while (!sp_writes_.empty() && sp_writes_.front().edge < now())
        sp_writes_.pop_front();
    // ExecuteController.scala:316-359,424-439: counters advance independently,
    // at most one ahead. Address arbitration includes padded rows, SRAM reads
    // do not. Configs.scala:44 and Scratchpad.scala:137-165 give writes priority.
    int bank[3];
    bool fire[3];
    for (unsigned i = 0; i < 3; ++i) {
        const auto &s = x.mesh[i];
        const auto row = i == 2 ? config_.dim - 1 - s.sent : s.sent;
        const auto &a = s.tile.address;
        // ExecuteController.same_bank serializes any two ACC operands.
        bank[i] = a.garbage ? -1 : a.is_acc ? int(config_.spad_banks) :
            int((a.row + uint64_t(row) * (i ? 1 : exec_.a_stride)) /
                config_.spad_bank_rows % config_.spad_banks);
        fire[i] = s.sent < x.mesh_rows &&
            (row >= s.tile.rows || sp_writes_.empty() || sp_writes_.front().edge != now() ||
             int(sp_writes_.front().bank) != bank[i]);
    }
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 3; ++j)
            if (x.mesh[i].sent > x.mesh[j].sent ||
                (j < i && bank[i] >= 0 && bank[i] == bank[j] && x.mesh[i].sent == x.mesh[j].sent))
                fire[i] = false;
    bool done = true;
    for (unsigned i = 0; i < 3; ++i) {
        x.mesh[i].sent += fire[i];
        done &= x.mesh[i].sent == x.mesh_rows;
    }
    port_free_[int(Queue::Execute)] = edge_after_cycles(1);
    if (done)
        schedule_finish(uint64_t(timing_.ex_latency_cycles + mesh_extra_cycles_ + 1));
    else {
        active_->phase = Phase::Mesh;
        active_->event = edge_after_cycles(1);
    }
}

void GemminiDevice::trace_command(const Queued &q, Stage stage, bool faulted,
                                  const Work &work) const
{
    const TraceId id = trace_id(q.funct);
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
    const TraceId id = trace_id(loop.q.funct);
    CommandEvent e{0, loop.q.command.command_id, loop.q.command.hart_id, id.name,
                   id.unit, Stage::Retired, faulted, loop.q.parent,
                   loop.q.command.post_tick};
    e.macs        = loop.work.macs;
    e.spad_reads  = loop.work.spad_reads;
    e.spad_writes = loop.work.spad_writes;
    e.acc_reads   = loop.work.acc_reads;
    e.acc_writes  = loop.work.acc_writes;
    e.conv        = loop.q.funct == Funct::LoopConvWs;
    if (loop.q.funct == Funct::LoopWs) {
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
void GemminiDevice::apply_command(const Queued &q)
{
    if (cur().faulted)
        return;
    switch (q.funct) {
    case Funct::Mvin: case Funct::Mvin2: case Funct::Mvin3:
        apply_mvin(); break;
    case Funct::Config:            do_config(q.command);         break;
    case Funct::Preload:           do_preload(q.command);        break;
    case Funct::ComputePreloaded:  do_compute(q.command, true);  break;
    case Funct::ComputeAccumulate: do_compute(q.command, false); break;
    case Funct::Mvout:             break;   /* effect already applied */
    default:                       fault("command not modeled yet"); break;
    }
    /* The dataflow in effect at execution, not at allocation. */
    if (q.parent && (q.funct == Funct::ComputePreloaded || q.funct == Funct::ComputeAccumulate))
        loops_.at(q.parent).dataflows |= exec_.weight_stationary ? 1 : 2;
}

void GemminiDevice::finish_unit(Unit &unit)
{
    active_ = &unit;
    const Queued   q   = unit.q;
    const uint64_t seq = unit.seq;
    const Work before = work_now();
    apply_command(q);
    const bool faulted = cur().faulted;
    find(seq)->faulted = faulted;
    credit(q, find(seq), work_now() - before);   /* the RS entry outlives this unit */
    const Queue queue = unit.queue;
    unit       = Unit{};
    unit.queue = queue;
    // DMACommandTracker.scala:67-80,89-94: alloc.ready observes the
    // registered valid bits, not a tag returned on this same edge.
    if (queue == Queue::Load && q.funct != Funct::Config)
        unit.event = edge_after_cycles(1);
    active_    = nullptr;

    const bool compute = q.funct == Funct::ComputePreloaded ||
                         q.funct == Funct::ComputeAccumulate;
    if (q.funct == Funct::Config && queue == Queue::Execute) {
        for (auto *id : {&pending_preload_, &delayed_preload_}) {
            if (*id)
                complete(**id);
            id->reset();
        }
    }
    if (delayed_preload_ && (compute || (q.funct == Funct::Preload && !os_delayed_))) {
        complete(*delayed_preload_);
        delayed_preload_.reset();
    }
    if (q.funct == Funct::Preload && !timing_.serial) {
        if (pending_preload_) {
            if (os_delayed_) {
                if (delayed_preload_)
                    complete(*delayed_preload_);
                delayed_preload_ = pending_preload_;
            } else
                complete(*pending_preload_);
        }
        pending_preload_.reset();
        if (!faulted)
            pending_preload_ = seq;
        else
            complete(seq);
    } else {
        if (compute && pending_preload_) {
            if (os_delayed_)
                delayed_preload_ = pending_preload_;
            else
                complete(*pending_preload_);
            pending_preload_.reset();
        }
        complete(seq);
    }
    // A later MVIN may have all its payloads before an overlapping older
    // MVIN. Publish staged rows in command order, without holding up Gets.
    if (queue == Queue::Load) {
        for (auto &u : units_) {
            if (u.queue == queue && u.phase == Phase::Memory) {
                active_ = &u;
                finish_dma_if_ready();
            }
        }
        active_ = nullptr;
    }
    feed();
}

/* ---- helpers ------------------------------------------------------------------ */

/* DIM-wide blocks one DMA move may carry (RTL: MAX_BLOCK_LEN, at least 1). */
uint32_t GemminiDevice::max_blocks(uint32_t elem_bits) const
{
    const auto block_bytes = packed_bytes(config_.dim, elem_bits);
    return std::max<uint32_t>(1, uint32_t(config_.dma_max_bytes / block_bytes));
}

/*
 * plan_transfer - split cur().rows into DMA requests.
 * Row r lives at @base + r * @stride; each request is at most dma_max_bytes.
 */
bool GemminiDevice::plan_transfer(MemoryOp op, uint64_t base, uint64_t stride,
                                  uint32_t tile_cols, uint32_t image_cols)
{
    cur().op = op;
    const uint32_t rows = cur().broadcast ? 1 : uint32_t(cur().rows.size());
    cur().requests_total = rows * cur().requests_per_row;
    for (uint32_t r = 0; !cur().zero_fill && r < rows; ++r) {
        const auto bytes = uint32_t(cur().rows[r].size());

        /* The whole row, last byte included, must sit below 2^64. */
        uint64_t row_base;
        const uint64_t pixel = tile_cols ? uint64_t(r / tile_cols) * image_cols + r % tile_cols : r;
        if (__builtin_mul_overflow(pixel, stride, &row_base) ||
            __builtin_add_overflow(row_base, base, &row_base) ||
            bytes - 1 > UINT64_MAX - row_base) {
            cur().to_submit.clear();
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
            cur().to_submit.push_back({row_base + off, r, off, size, packet});
            off += size;
        }
    }
    if (!functional_active_)
        dma_edge();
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
bool GemminiDevice::issue_packet()
{
    auto &x = cur();
    if (reader_.outstanding == timing_.xacts_per_stream ||
        now() < next_a_ || write_beat_)
        return false;
    const Chunk &c = x.to_submit.front();

    const auto id = submit_packet(front(), x.op, c);
    if (!id)
        return false;
    next_a_ = edge_after_cycles(1);
    prefer_get_ = false;
    ++reader_.outstanding;
    x.in_flight.emplace(*id, c);
    const auto row = c.row;
    x.to_submit.pop_front();
    return x.to_submit.empty() || x.to_submit.front().row != row;
}

// Local read responses and metadata are ordered. A TL Put occupies the A
// channel for one edge per beat (DMA.scala:550-584), then lives on in the
// independent source-ID scoreboard until D ack. Neither holds an RS slot.
void GemminiDevice::store_edge()
{
    store_edge_ = edge_after_cycles(1);
    // DMA.scala:550-604: on the final A beat the request register
    // can accept its successor, including a non-writing pooling tap.
    if (writer_row_)
        send_store_beat();
    if (!writer_row_ && !store_pipe_.empty() && store_pipe_.front().ready <= now()) {
        if (!store_pipe_.front().packets.empty())
            writer_row_ = std::move(store_pipe_.front());
        store_pipe_.pop_front();
    }
    // Scratchpad.scala:248-282,600-610,704-723. Only issue_q is
    // pipe=true. The two normalizer data entries travel with ACC tags.
    const bool scale_space = store_scale_.size() < uint64_t(timing_.sp_read_delay) + 2;
    const bool norm_space = std::count_if(store_scale_.begin(), store_scale_.end(),
        [](const StoreRow &row) { return row.acc_bank >= 0; }) < 2; // Normalizer.scala:621
    if (!store_scale_.empty() && store_pipe_.size() < uint64_t(timing_.sp_read_delay) + 1) {
        auto &row = store_scale_.front();
        if (row.acc_bank >= 0)
            row.ready = edge_after_cycles(timing_.acc_scale_latency);
        else
            row.ready = std::max(row.ready, edge_after_cycles(1));
        store_pipe_.push_back(std::move(row));
        store_scale_.pop_front();
    }
    if (!store_norm_.empty() && scale_space && (store_norm_.front().acc_bank < 0 || norm_space)) {
        store_scale_.push_back(std::move(store_norm_.front()));
        store_norm_.pop_front();
    }
}

void GemminiDevice::send_store_beat()
{
    auto &row = *writer_row_;
    if (!row.packets.empty()) {
        activity_[21].total += timing_.clock.period;
        const Chunk &c = row.packets.front();
        if (write_beat_ == 0 && writer_.outstanding == timing_.xacts_per_stream)
            return;
        // Scratchpad.scala:197-202, tilelink/Arbiter.scala:87-114:
        // one A grant, round-robin between messages, locked over Put beats.
        if (now() < next_a_ || (!write_beat_ && prefer_get_ &&
            reader_.owner && reader_.owner->event == now() &&
            reader_.outstanding < timing_.xacts_per_stream))
            return;
        if (write_beat_ + 1 < c.packet_bytes / (config_.dma_bus_bits / 8)) {
            if (write_beat_++ == 0)
                ++writer_.outstanding;
            next_a_ = edge_after_cycles(1);
            return;
        }
        const auto id = submit_packet(row.q, MemoryOp::Write, c, &row.data);
        if (!id)
            return;
        next_a_ = edge_after_cycles(1);
        prefer_get_ = true;
        if (!write_beat_)
            ++writer_.outstanding;
        write_beat_ = 0;
        write_acks_.emplace(*id, WriteAck{row.q, c});
        row.packets.pop_front();
    }
    if (row.packets.empty())
        writer_row_.reset();
}

void GemminiDevice::dma_edge()
{
    auto &x = cur();
    const bool read = x.op == MemoryOp::Read;
    auto &stream = read ? reader_ : writer_;
    auto count = [&](unsigned e) { activity_[e].total += timing_.clock.period; };
    if (stream.owner == active_) {
        count(read ? 18 : 21);
        if (issue_packet())
            stream.owner = nullptr;
    }

    if (x.row_state != RowState::Done) {
        // On this target the ACC is two-port, not two-sub-bank SRAM.
        // An accumulating write takes its bank's read port for that edge
        // (AccumulatorMem.scala:137-147,326-335). Ordinary writes do not.
        const auto &st = store_.config;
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
        bool bank_full = acc_bank >= 0 && std::any_of(store_norm_.begin(), store_norm_.end(),
            [&](const StoreRow &row) { return row.acc_bank == acc_bank; });
        if (sp_bank >= 0) {
            // Scratchpad.scala:138-166,463-466,496: one SRAM response
            // plus the configured read pipeline per bank.
            size_t held = 0;
            for (const auto *q : {&store_norm_, &store_scale_, &store_pipe_})
                held += std::count_if(q->begin(), q->end(),
                    [&](const StoreRow &row) { return row.sp_bank == sp_bank; });
            bank_full = held >= uint64_t(timing_.sp_read_delay) + 1;
        }
        const bool sending = x.row_state == RowState::Sending;
        if (sending)
            count(read ? 9 : 12);
        if (x.row_state == RowState::WaitFirst)
            count(read ? 8 : 11);
        if (x.requests_sent == x.requests_total) {
            x.row_state = RowState::Done;   /* single request: one sending_rows tail */
        } else if (read ? (!stream.owner || x.zero_fill) :
                          (!rmw && !bank_full && store_norm_.size() < uint64_t(timing_.sp_read_delay) + 2)) {
            const bool last_block = ++x.requests_sent % x.requests_per_row == 0;
            if (!read) {
                // SP data takes the parallel SRAM + Pipeline path
                // (Scratchpad.scala:159-166,496); padding has no data.
                const Tick ready = edge_after_cycles(x.from_acc ? 1 : uint64_t(timing_.sp_read_delay) + 1);
                if (!store_pending())
                    store_edge_ = edge_after_cycles(1);
                store_norm_.push_back({front(), ready, acc_bank, sp_bank, {}, {}});
                if (last_block) {
                    const auto row = x.requests_sent / x.requests_per_row - 1;
                    auto &out = store_norm_.back();
                    out.data = std::move(x.rows[row]);
                    while (!x.to_submit.empty() && x.to_submit.front().row == row) {
                        out.packets.push_back(x.to_submit.front());
                        x.to_submit.pop_front();
                    }
                }
            } else if (last_block && !x.zero_fill) {
                stream.owner = active_;
            } else if (x.zero_fill) {
                // ZeroWriter.scala:52-64 emits one block per fire; no Get.
                reserve_local_writes(edge_after_cycles(2), blocks_for(x.dst.cols, config_.dim),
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
            port_free_[int(active_->queue)] = edge_after_cycles(1);
            try_issue();
        }
    }
    active_->pace_wait = x.row_state != RowState::Done || stream.owner == active_;
    if (active_->pace_wait)
        active_->event = edge_after_cycles(1);
    finish_dma_if_ready();
}

void GemminiDevice::reserve_local_writes(Tick first, uint32_t blocks, uint32_t row, uint32_t first_block)
{
    auto &x = cur();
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

void GemminiDevice::finish_dma_if_ready()
{
    if (cur().row_state != RowState::Done || !cur().to_submit.empty() ||
        !cur().in_flight.empty() || cur().pending_returns)
        return;
    if (active_->queue == Queue::Load) {
        const Entry &load = *find(active_->seq);
        for (const Entry &older : rs_) {
            if (older.seq == load.seq)
                break;
            if (older.queue == Queue::Load && older.opa.overlaps(load.opa))
                return;
        }
    }
    schedule_finish(0);
    active_->event = std::max(active_->event, cur().local_done);
}

/* ---- MVIN / MVOUT ---------------------------------------------------------- */

/*
 * MVIN rs1 = DRAM address, rs2 = T(local, cols, rows).
 * DRAM row r (cols elements) is split into DIM-wide blocks; block b goes to
 * local row  base + b * block_stride + r.  DRAM address 0 means zero-fill.
 */
void GemminiDevice::start_mvin(const RawCommand &cmd, const LoadState &ld)
{
    const auto dst = isa::decode_matrix_operand(cmd.rs2, layout_);

    if (!ld.valid)
        return reject("MVIN before its CONFIG_LD");
    if (dst.address.garbage)
        return reject("MVIN to a garbage address");

    const bool     to_acc    = dst.address.is_acc;
    const uint32_t elem_bits = to_acc && !ld.shrink ? config_.accumulator_bits
                                                    : config_.input_bits;
    /* FP has no identity bypass, even for full ACC loads. Only the
     * zero writer skips the multiplier (including its +0 addend). */
    const bool scaled = cmd.rs1 != 0 && (config_.is_float() ||
        ((!to_acc || ld.shrink) && ld.scale_bits != FP32_ONE));
    if (!config_.is_float() && scaled && elem_bits != 8)
        return reject("MVIN scaling only modeled for INT8 inputs");
    const uint32_t blocks    = blocks_for(dst.cols, config_.dim);
    const uint64_t available = to_acc ? mem_.acc_rows() : mem_.spad_rows();

    if (dst.rows == 0 || dst.rows > config_.dim || dst.cols == 0)
        return reject("MVIN shape outside 1..DIM rows");
    if (blocks > max_blocks(elem_bits))
        return reject("MVIN wider than the DMA block limit");
    if (blocks > 1 && ld.block_stride < dst.rows)
        return reject("MVIN block stride smaller than rows");
    if (dst.address.row + uint64_t(blocks - 1) * ld.block_stride + dst.rows > available)
        return reject("MVIN past the end of local memory");
    const uint8_t pixel_repeats = cmd.rs1 != 0 && to_acc && !ld.shrink ? 1 : ld.pixel_repeats;
    if (pixel_repeats > 1 && (to_acc || uint64_t(dst.cols) * pixel_repeats > config_.dim))
        return reject("MVIN pixel packing outside SPAD row");

    cur().dst          = dst;
    cur().elem_bits    = elem_bits;
    cur().wide_mvin    = to_acc && (config_.is_float() ? !ld.shrink : elem_bits == config_.accumulator_bits);
    cur().block_stride = ld.block_stride;
    cur().pixel_repeats = pixel_repeats;
    if (scaled)
        cur().mvin_scale_bits = ld.scale_bits;
    cur().rows.assign(dst.rows, std::vector<uint8_t>(packed_bytes(dst.cols, elem_bits), 0));

    cur().zero_fill = cmd.rs1 == 0;
    cur().broadcast = !cur().zero_fill && ld.stride == 0;
    active_->phase = Phase::Memory;
    if (!plan_transfer(MemoryOp::Read, cmd.rs1, ld.stride))
        return reject("MVIN DRAM range wraps past 2^64");
}

/* Write the staged MVIN rows into SPAD/ACC, block by block. */
void GemminiDevice::apply_mvin()
{
    const MatrixOperand &dst  = cur().dst;
    const uint32_t       dim  = config_.dim;
    std::vector<int64_t> elems(dst.cols);

    for (uint32_t r = 0; r < dst.rows; ++r) {
        unpack_elements(cur().rows[cur().broadcast ? 0 : r].data(), elems.data(), dst.cols,
                        cur().elem_bits, !config_.is_float());
        if (cur().mvin_scale_bits && config_.is_float()) {
            const auto fmt = config_.precision;
            const auto scale_fmt = fmt == Precision::Fp16 ? fmt : Precision::Fp32;
            const auto bits = *cur().mvin_scale_bits;
            const auto src = cur().elem_bits == 32 ? Precision::Fp32 : fmt;
            for (auto &v : elems) {
                v = scale(src, v, scale_fmt, bits);
                if (dst.address.is_acc && src != Precision::Fp32)
                    v = to_format(Precision::Fp32, src, v);
            }
        } else if (cur().mvin_scale_bits)
            scale_row(elems, *cur().mvin_scale_bits, 8);

        for (uint32_t b = 0; b * dim < dst.cols; ++b) {
            const uint32_t count = std::min(dim, uint32_t(dst.cols) - b * dim);
            const uint64_t row   = dst.address.row + uint64_t(b) * cur().block_stride + r;
            const int64_t *src   = elems.data() + b * dim;

            if (dst.address.is_acc)
                mem_.write_acc(row, src, count, dst.address.accumulate);
            else {
                /* PixelRepeater.scala: shift each pixel into earlier rows,
                 * preserving unmasked columns; never cross a SPAD half. */
                const uint64_t floor = row < mem_.spad_rows() / 2 ? 0 : mem_.spad_rows() / 2;
                std::vector<int64_t> packed(dim);
                for (uint32_t p = cur().pixel_repeats; p-- > 0;) {
                    if (p > row - floor)
                        continue;
                    mem_.read_spad(row - p, packed.data(), false);   /* staging, not a port read */
                    std::copy_n(src, count, packed.data() + p * count);
                    mem_.write_spad(row - p, packed.data(), dim);
                }
            }
        }
    }
}

/* EX and ST have separate controls but share the small ACC read path. */
void GemminiDevice::narrow_fp_acc(std::vector<int64_t> &row, uint32_t activation,
                                  uint32_t scale_bits) const
{
    for (auto &v : row) {
        if (activation == 1)
            v = relu(Precision::Fp32, v);
        const auto scaled = scale(Precision::Fp32, v, Precision::Fp32, scale_bits);
        v = to_format(config_.precision, Precision::Fp32, scaled);
    }
}

/*
 * MVOUT rs1 = DRAM address, rs2 = T(local, cols, rows). cols may span
 * several DIM-wide blocks; block b of row r is local row
 * local + b * DIM + r (the RTL default store block stride).
 * From ACC: read_full writes accumulator-width values; otherwise each value
 * goes through the store activation/scale path and is clipped to the
 * input width. Done only when every write is acked.
 */
void GemminiDevice::start_mvout(const RawCommand &cmd)
{
    const auto src = isa::decode_matrix_operand(cmd.rs2, layout_);

    if (!store_.valid)
        return reject("MVOUT before CONFIG_ST");
    if (src.address.garbage)
        return reject("MVOUT from a garbage address");

    const bool     from_acc  = src.address.is_acc;
    const bool     full      = from_acc && src.address.read_full;
    const uint64_t available = from_acc ? mem_.acc_rows() : mem_.spad_rows();

    const uint32_t dim       = config_.dim;
    const uint32_t blocks    = blocks_for(src.cols, dim);
    const uint32_t elem_bits = full ? config_.accumulator_bits : config_.input_bits;
    const auto &st = store_.config;
    const bool pool = st.pool_stride != 0;
    const bool spatial = pool || st.pool_size != 0;  /* stride zero: RTL 1-D MVOUT */
    const uint32_t local_rows = spatial ? st.orows * st.ocols : src.rows;
    if (!local_rows || (!spatial && src.rows > dim) || !src.cols ||
        src.address.row + uint64_t(blocks - 1) * dim + local_rows > available)
        return reject("MVOUT shape or range outside local memory");
    if ((spatial || full) && blocks > 1)
        return reject("spatial/full-width MVOUT requires a single channel block");
    if (spatial && (config_.input_bits % 8 || (full && elem_bits < config_.input_bits)))
        return reject("spatial MVOUT requires byte lanes that fit the read port");
    if (spatial && !pool && local_rows > (1u << 12))
        return reject("1-D MVOUT exceeds the StoreController row counter");
    if (pool && (!st.pool_size || !st.porows || !st.pocols))
        return reject("empty MVOUT pool window or output tile");
    if (blocks > max_blocks(elem_bits))
        return reject("MVOUT wider than the DMA block limit");
    /* Baseline AccumulatorScale falls through to identity for activation
     * 2/3/4 (normalizations disabled). CONFIG_ST supplies only the low
     * two bits; CONFIG_NORM, which could set the high bit, still faults. */
    if (from_acc && !full && st.activation >= 2 && st.activation <= 4 && !front().parent)
        ++ignored_activation_commands_;      /* count ISA commands, not generated stores */

    /* Float acc_scale_t (gemmini_params.h ACC_SCALE): round half to even of
     * float(acc) * scale. A CONFIG_ST that never set a scale means 1.0. */
    const uint32_t scale_bits = store_.acc_scale_bits.value_or(FP32_ONE);
    std::vector<int64_t> block(dim), values(std::size_t(blocks) * dim);
    auto read_block = [&](uint64_t offset) {
        const uint64_t row = src.address.row + offset;
        if (!from_acc)
            mem_.read_spad(row, block.data());
        else {
            mem_.read_acc(row, block.data());
            if (!full && config_.is_float())
                narrow_fp_acc(block, st.activation, scale_bits);
            else if (!full) {
                for (auto &v : block)
                    if (st.activation == 1)
                        v = std::max<int64_t>(v, 0);
                if (scale_bits != FP32_ONE)
                    scale_row(block, scale_bits, config_.input_bits);
                else
                    for (auto &v : block)
                        v = saturate_signed(v, config_.input_bits);
            }
        }
    };
    const uint32_t rows = pool ? st.porows * st.pocols : local_rows;
    cur().rows.assign(rows, std::vector<uint8_t>(packed_bytes(src.cols, elem_bits)));
    std::vector<uint8_t> sample(pool && full ? packed_bytes(dim, elem_bits) : 0);
    for (uint32_t r = 0; r < rows; ++r) {
        auto &out = cur().rows[r];
        if (!pool) {
            for (uint32_t b = 0; b < blocks; ++b) {
                read_block(uint64_t(b) * dim + r);
                std::copy(block.begin(), block.end(), values.begin() + std::size_t(b) * dim);
            }
            pack_elements(out.data(), values.data(), src.cols, elem_bits);
            continue;
        }
        /* StreamWriter compares DIM input-width lanes, even on a
         * full ACC read. Higher bits retain the FIRST sample in the window;
         * the LAST request (possibly garbage) determines the write length. */
        for (int wy = 0; wy < st.pool_size; ++wy)
            for (int wx = 0; wx < st.pool_size; ++wx) {
                const int y = int(r / st.pocols) * st.pool_stride + wy - st.upad;
                const int x = int(r % st.pocols) * st.pool_stride + wx - st.lpad;
                const bool pad = y < 0 || y >= st.orows || x < 0 || x >= st.ocols;
                if (pad)
                    std::fill(block.begin(), block.end(), 0);
                else
                    read_block(y * st.ocols + x);
                if (full) {
                    pack_elements(sample.data(), block.data(), dim, elem_bits);
                    if (!wy && !wx)
                        std::copy_n(sample.begin(), out.size(), out.begin());
                    unpack_elements(sample.data(), block.data(), dim, config_.input_bits,
                                    !config_.is_float());
                    if (pad && wy + 1 == st.pool_size && wx + 1 == st.pool_size)
                        out.resize(packed_bytes(src.cols, config_.input_bits));
                }
                for (uint32_t i = 0; i < dim; ++i) {
                    if (config_.is_float()) {
                        if ((!wy && !wx) || greater(config_.precision, block[i], values[i]))
                            values[i] = block[i];
                    } else
                        values[i] = !wy && !wx ? block[i] : std::max(values[i], block[i]);
                }
            }
        const auto lanes = std::min<std::size_t>(dim, out.size() * 8 / config_.input_bits);
        pack_elements(out.data(), values.data(), lanes, config_.input_bits);
    }

    active_->phase = Phase::Memory;
    cur().requests_per_row = pool ? st.pool_size * st.pool_size : blocks;
    cur().from_acc = from_acc;
    cur().dst = src; // local address used by the store-side read arbiter
    if (!plan_transfer(MemoryOp::Write, cmd.rs1, st.dram_stride_bytes,
                       spatial ? (pool ? st.pocols : st.ocols) : 0, st.pool_out_dim))
        return reject("MVOUT DRAM range wraps past 2^64");
}

/* ---- CONFIG ----------------------------------------------------------------- */

bool GemminiDevice::configured_ws(bool requested) const noexcept
{
    switch (config_.dataflow) {
    case Dataflow::WeightStationary: return true;
    case Dataflow::OutputStationary: return false;
    case Dataflow::Both:             break;
    }
    return requested;
}

void GemminiDevice::do_config(const RawCommand &cmd)
{
    switch (isa::decode_config_kind(cmd.rs1)) {
    case ConfigKind::Execute: {
        const auto f = isa::decode_config_ex(cmd.rs1, cmd.rs2);
        if (!f.set_only_strides && f.b_transpose &&
            (f.weight_stationary ? f.a_transpose : !f.a_transpose))
            return fault(f.weight_stationary ? "WS has only one transposer" : "OS has only one transposer");
        /* CONFIG cannot carry a pending tag across a dataflow change.
         * With no intervening multiply its flush has no defined A/B tile. */
        if ((preload_ && !preload_->address.garbage) || (os_delayed_ && !os_delayed_->address.garbage))
            fault("CONFIG_EX draining a PRELOAD without defined multiply operands");
        preload_.reset();
        os_delayed_.reset();
        fused_preload_ = false;
        exec_.a_stride = narrow_local_stride(f.a_stride, mem_);
        exec_.c_stride = narrow_local_stride(f.c_stride, mem_);
        if (!f.set_only_strides) {
            exec_.weight_stationary = configured_ws(f.weight_stationary);
            if (exec_.weight_stationary != f.weight_stationary)
                ++ignored_dataflow_requests_;
            exec_.a_transpose = f.a_transpose;
            exec_.b_transpose = f.b_transpose;
            exec_.shift = f.in_shift & ((1u << log2_up(config_.accumulator_bits)) - 1);
            exec_.activation = f.activation;
            exec_.scale_bits = f.acc_scale_bits;
            if (exec_.weight_stationary)
                flush_flip_ = false;
        }
        exec_.valid = exec_.valid || !f.set_only_strides;
        return;
    }
    case ConfigKind::Load: {
        const auto f = isa::decode_config_ld(cmd.rs1, cmd.rs2);
        if (f.state_id > 2)
            return fault("CONFIG_LD state id 3 does not exist");
        load_[f.state_id] = {true, f.shrink, narrow_local_stride(f.block_stride, mem_),
                             f.dram_stride_bytes, std::max<uint8_t>(1, f.pixel_repeats),
                             f.scale_bits};
        return;
    }
    case ConfigKind::Store: {
        const auto f = isa::decode_config_st(cmd.rs1, cmd.rs2);
        store_.valid      = true;
        store_.config     = f;
        if (f.acc_scale_bits != SCALE_KEEP)
            store_.acc_scale_bits = f.acc_scale_bits;
        return;
    }
    case ConfigKind::Normalization:
        return fault("CONFIG_NORM: default Gemmini has no normalization unit");
    }
}

/* ---- PRELOAD / COMPUTE ----------------------------------------------------- */

MatrixOperand GemminiDevice::mesh_operand(uint64_t reg) const
{
    auto m = isa::decode_matrix_operand(reg, layout_);
    /* EX:154-168 slices log2Up(DIM+1) bits, not all 16 bits of each
     * software field. DIM is a power of two. */
    m.rows &= 2 * config_.dim - 1;
    m.cols &= 2 * config_.dim - 1;
    return m;
}

/* Command dimensions are logical. EX swaps the physical read dimensions
 * before zero-padding; the OS array consumes A down columns by default. */
bool GemminiDevice::read_tile(MatrixOperand m, bool transpose, uint16_t stride, Tile &tile)
{
    const uint32_t dim = config_.dim;
    tile.assign(std::size_t(dim) * dim, 0);
    if (m.address.garbage)
        return true;
    if (transpose)
        std::swap(m.rows, m.cols);
    if (m.rows > dim || m.cols > dim) {
        fault("mesh input larger than DIM");
        return false;
    }
    std::vector<int64_t> row(dim);
    for (uint32_t i = 0; i < m.rows; ++i) {
        const uint64_t address = m.address.row + uint64_t(i) * stride;
        if (m.address.is_acc) {
            /* EX always requests the small result, even with read_full set.
             * AccumulatorScale: activation, EX fp32 scale/RNE, input clip. */
            mem_.read_acc(address % mem_.acc_rows(), row.data());
            if (config_.is_float())
                narrow_fp_acc(row, exec_.activation, exec_.scale_bits);
            else {
                if (exec_.activation == 1)
                    for (auto &v : row)
                        v = std::max<int64_t>(0, v);
                scale_row(row, exec_.scale_bits, config_.input_bits);
            }
        } else {
            mem_.read_spad(address % mem_.spad_rows(), row.data());
        }
        for (uint32_t j = 0; j < m.cols; ++j)
            tile[transpose ? j * dim + i : i * dim + j] = row[j];
    }
    return true;
}

/* Arithmetic.scala:97-108: rounding bit && (sticky bits || retained LSB).
 * Magnitude arithmetic also handles INT64_MIN and negative ties. */
static int64_t rounded_shift(int64_t v, uint32_t shift)
{
    if (!shift)
        return v;
    const uint64_t mag = v < 0 ? -uint64_t(v) : uint64_t(v);
    const uint64_t half = uint64_t{1} << (shift - 1);
    const uint64_t rem = mag & (half * 2 - 1);
    const uint64_t q = mag >> shift;
    const int64_t result = int64_t(q + (rem > half || (rem == half && (q & 1))));
    return v < 0 ? -result : result;
}

void GemminiDevice::write_tile(const MatrixOperand &c, const Tile &tile, uint32_t rows,
                               uint32_t shift)
{
    if (c.address.garbage || !c.cols || !c.rows)
        return;
    if (tile.empty())
        return fault("mesh output depends on undefined PE contents");
    if (c.address.is_acc && c.address.accumulate && c.rows > 1 && rows > 1 &&
        exec_.c_stride % mem_.acc_rows() == 0)
        return fault("consecutive mesh rows accumulate to the same ACC address");
    std::vector<int64_t> row(c.cols);
    for (uint32_t counter = 0; counter < rows; ++counter) {
        const uint32_t i = exec_.weight_stationary ? counter : rows - 1 - counter;
        if (i >= c.rows)
            continue;
        const uint64_t offset = uint64_t(counter) * exec_.c_stride;
        const uint64_t addr = c.address.row + (exec_.weight_stationary ? offset : rows - 1 - offset);
        for (uint32_t j = 0; j < c.cols; ++j) {
            if (config_.is_float()) {
                const auto fmt = config_.precision;
                uint32_t bits = tile[i * config_.dim + j];
                // OS is FP32; Arithmetic.scala shifts by multiplying by 2^-shift.
                if (!exec_.weight_stationary)
                    bits = scale(fmt, bits, Precision::Fp32, (127u - shift) << 23);
                if (c.address.is_acc)
                    bits = to_format(Precision::Fp32, fmt, bits);
                else if (exec_.activation == 1)
                    bits = relu(fmt, bits);
                row[j] = bits;
                continue;
            }
            const auto v = rounded_shift(tile[i * config_.dim + j], shift);
            row[j] = saturate_signed(v, c.address.is_acc ? config_.array_output_bits : config_.input_bits);
            if (!c.address.is_acc && exec_.activation == 1)
                row[j] = std::max<int64_t>(0, row[j]);
        }
        if (c.address.is_acc)
            mem_.write_acc(addr % mem_.acc_rows(), row.data(), c.cols, c.address.accumulate);
        else
            mem_.write_spad(addr % mem_.spad_rows(), row.data(), c.cols);
    }
}

void GemminiDevice::do_preload(const RawCommand &cmd)
{
    if (!exec_.valid)
        return fault("PRELOAD before CONFIG_EX");
    const auto d = mesh_operand(cmd.rs1);
    const auto c = mesh_operand(cmd.rs2);
    const bool ws = exec_.weight_stationary;
    if (!c.address.garbage && (c.rows > config_.dim || c.cols > config_.dim))
        return fault("mesh output larger than DIM");
    Tile next;
    if (!read_tile(d, ws && exec_.b_transpose, 1, next))
        return;

    /* Back-to-back PRELOADs are two single-preload passes, not a queue
     * of weights. The earlier tag identifies the NEXT pass in WS and
     * the pass after that in OS (MeshWithDelays.scala:218-235). */
    if (preload_ && ws && !preload_->address.garbage) {
        if (exec_.a_transpose) {
            /* The transposer prefetched this command's rs1 as the A operand. */
            Tile a;
            if (!read_tile(d, true, exec_.a_stride, a))
                return;
            /* rows(A) x cols(A) x cols(B): A is rs1 read transposed. */
            if (!d.address.garbage && !held_.empty())
                macs_ += uint64_t(d.rows) * d.cols * held_cols_;
            if (preload_->cols && preload_->rows)
                write_tile(*preload_, mesh_product(a, held_, Tile(next.size(), 0), preload_->rows),
                           config_.dim, 0);
        } else {
            write_tile(*preload_, Tile(next.size(), 0), config_.dim, 0);
        }
    }
    if (!ws) {
        if (!fused_preload_) {
            if (flush_flip_) {
                held_.swap(incoming_);
                std::swap(held_cols_, incoming_cols_);
            }
            if (os_delayed_)
                write_tile(*os_delayed_, incoming_, config_.dim, flush_flip_ ? exec_.shift : 0);
            os_delayed_ = preload_;
        }
        fused_preload_ = false;
        flush_flip_ = !c.address.garbage;
    }
    incoming_ = std::move(next);
    incoming_cols_ = d.address.garbage ? 0 : d.cols;   /* logical B columns */
    preload_ = c;
}

/* EX can fuse COMPUTE / PRELOAD only with the following compute in view
 * and without a pending output alias (ExecuteController.scala:220-228,
 * 599-621). Otherwise use its single-multiply and flush path. */
const GemminiDevice::Entry *GemminiDevice::overlapping_preload(const MatrixOperand &tag) const
{
    auto p = std::find_if(rs_.begin(), rs_.end(), [&](const Entry &e) { return e.seq > active_->seq; });
    if (p == rs_.end() || p->q.funct != Funct::Preload)
        return nullptr;
    auto m = std::next(p);
    if (m == rs_.end() || (m->q.funct != Funct::ComputePreloaded && m->q.funct != Funct::ComputeAccumulate))
        return nullptr;
    auto aliases = [&](uint64_t reg) {
        const auto src = isa::decode_matrix_operand(reg, layout_).address;
        return !tag.address.garbage && src.is_acc == tag.address.is_acc && src.data == tag.address.data;
    };
    return aliases(p->q.command.rs1) || aliases(m->q.command.rs1) || aliases(m->q.command.rs2) ?
        nullptr : &*p;
}

GemminiDevice::Tile GemminiDevice::mesh_product(const Tile &a, const Tile &b, const Tile &d,
                                                uint32_t output_rows) const
{
    const uint32_t dim = config_.dim;
    if (d.empty())
        return {};   /* adding to an uninitialized PE does not initialize it */
    if (a.empty() || b.empty()) {
        const auto &other = a.empty() ? b : a;
        if (other.empty() || std::any_of(other.begin(), other.end(), [](int64_t x) { return x != 0; }))
            return {};
        return d;
    }
    Tile result(std::size_t(output_rows) * dim);
    for (uint32_t i = 0; i < output_rows; ++i)
        for (uint32_t j = 0; j < dim; ++j) {
            if (config_.is_float()) {
                // D enters the top PE. Each hop rounds before the next MAC.
                uint32_t p = d[i * dim + j];
                for (uint32_t k = 0; k < dim; ++k)
                    p = mac(config_.precision, p, a[i * dim + k], b[k * dim + j]);
                result[i * dim + j] = p;
                continue;
            }
            uint64_t sum = uint64_t(d[i * dim + j]);
            for (uint32_t k = 0; k < dim; ++k)
                sum += uint64_t(a[i * dim + k]) * uint64_t(b[k * dim + j]);
            /* MacUnit.out_d is outputType even for BOTH/OS. Modulo
             * addition lets us narrow once, including on a PE stay. */
            result[i * dim + j] = wrap_signed(int64_t(sum), config_.array_output_bits);
        }
    return result;
}

void GemminiDevice::do_compute(const RawCommand &cmd, bool flip)
{
    if (!exec_.valid)
        return fault("COMPUTE before CONFIG_EX");
    const auto a = mesh_operand(cmd.rs1);
    const auto b = mesh_operand(cmd.rs2);
    const bool ws = exec_.weight_stationary;
    const auto tag = preload_;
    preload_.reset();

    Tile av, bv;
    if (!read_tile(a, exec_.a_transpose, exec_.a_stride, av) ||
        !read_tile(b, !ws && exec_.b_transpose, 1, bv))
        return;
    /* A single multiply cannot feed an operand through the transposer
     * in the same pass. Without a preload the previous single multiply
     * fed zeros to that input (ExecuteController.scala:895-898). */
    if (!tag && (ws ? exec_.a_transpose : !exec_.a_transpose))
        std::fill(av.begin(), av.end(), 0);
    else if (a.address.garbage && a.rows && a.cols)
        av.clear();  /* dataA has no accumulate_zeros mux (EX:832-838) */
    const bool zero_b = !tag && !ws && exec_.b_transpose;
    if (zero_b)
        std::fill(bv.begin(), bv.end(), 0);
    /* Useful MACs: rows(A) x K x N, K = cols(A), N = the B operand's
     * columns (WS: the weight tile its PRELOAD loaded; OS: rs2). None
     * when an input is garbage or zero-filled; padding never counts. */
    const bool zero_a = !tag && (ws ? exec_.a_transpose : !exec_.a_transpose);

    if (flip) {
        held_.swap(incoming_);
        std::swap(held_cols_, incoming_cols_);
    }
    if (!a.address.garbage && !zero_a) {
        if (!ws && !b.address.garbage && !zero_b)
            macs_ += uint64_t(a.rows) * a.cols * b.cols;
        else if (ws && tag && !held_.empty())
            macs_ += uint64_t(a.rows) * a.cols * held_cols_;
    }
    if (os_delayed_) {
        write_tile(*os_delayed_, incoming_, config_.dim, flip ? exec_.shift : 0);
        os_delayed_.reset();
    }
    /* No D read in a standalone multiply. A following preload replaces
     * this bank; don't expose stale weights on an unpaired flip. */
    incoming_.clear();
    incoming_cols_ = 0;
    const uint32_t dim = config_.dim;
    const Entry *next = tag ? overlapping_preload(*tag) : nullptr;
    if (ws) {
        /* On a dataflow switch the selected register may contain an OS
         * sum. PE.scala:121,127 reinterprets its low inputType bits. */
        if (!config_.is_float())
            for (auto &w : held_)
                w = wrap_signed(w, config_.input_bits);
        const bool feeding_d = next && !isa::decode_matrix_operand(next->q.command.rs1, layout_).address.garbage;
        const uint32_t rows = feeding_d || exec_.a_transpose || exec_.b_transpose ? dim :
            std::min(dim, std::max<uint32_t>({a.address.garbage ? 1u : a.rows,
                                              b.address.garbage ? 1u : b.rows, 4u}));
        // WS drains only this prefix; padded A rows can still contribute D.
        // Keep the pass length for write_tile, and all PE rows for OS reuse.
        if (tag && !tag->address.garbage && tag->cols && tag->rows)
            write_tile(*tag, mesh_product(av, held_, bv, std::min<uint32_t>(rows, tag->rows)), rows, 0);
    } else {
        held_ = mesh_product(av, bv, held_, dim);
        held_cols_ = 0;                    /* an OS sum, not a weight tile */
        /* Garbage tag: no flush; keep the unshifted result for STAY.
         * A real tag drains with a propagate flip before its RS retires. */
        if (next) {
            fused_preload_ = true;
            os_delayed_ = tag;
        } else if (tag && !tag->address.garbage) {
            held_.swap(incoming_);
            held_cols_ = 0;
            write_tile(*tag, incoming_, dim, exec_.shift);
            incoming_.clear();
        }
    }
}

} /* namespace diollama::npu::gemmini */
