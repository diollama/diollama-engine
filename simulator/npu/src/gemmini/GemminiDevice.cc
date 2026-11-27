/*
 * GemminiDevice.cc - functional Gemmini WS model with serial timing.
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

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace socmulator::npu::gemmini
{

using isa::ConfigKind;
using isa::DecodeStatus;
using isa::Funct;
using isa::MatrixOperand;

namespace
{

constexpr uint32_t FP32_ONE     = 0x3f800000u;   /* 1.0f: the only scale modeled */
constexpr uint32_t SCALE_KEEP   = 0xffffffffu;   /* CONFIG_ST: keep previous scale */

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

/* RTL keeps block_stride_bits = min(16, max(log2Up ACC rows, log2Up SPAD
 * rows)) bits of CONFIG_LD's block stride (GemminiConfigs.scala:166). */
uint16_t narrow_block_stride(uint16_t stride, const LocalMemory &mem)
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

} /* anonymous namespace */

GemminiDevice::GemminiDevice(DeviceHost &host, const NpuConfig &config,
                             const GemminiTiming &timing)
    : Device(host, timing.clock, timing.dma_requests_in_flight),
      config_(config),
      timing_(timing),
      layout_(isa::LocalAddressLayout::from(config)),
      mem_(config, AccumulatePolicy::Wrap),
      weights_(std::size_t(config.dim) * config.dim, 0)
{
    if (config.architecture() != Architecture::Gemmini)
        throw std::invalid_argument("GemminiDevice needs a Gemmini configuration");
    if (timing.rs_entries_load == 0 || timing.rs_entries_execute == 0 ||
        timing.rs_entries_store == 0 || timing.dma_requests_in_flight == 0 ||
        timing.load_commands_in_flight == 0 || timing.store_commands_in_flight == 0 ||
        timing.ex_in_flight == 0)
        throw std::invalid_argument("GemminiTiming queue sizes must be positive");

    const std::pair<Queue, uint32_t> slots[] = {
        {Queue::Load,    timing.load_commands_in_flight},
        {Queue::Execute, timing.ex_in_flight},
        {Queue::Store,   timing.store_commands_in_flight},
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
    track_activity();
    const auto decoded = isa::decode_command(command, Architecture::Gemmini);
    if (decoded.status != DecodeStatus::Ok) {
        raise_fault(command.command_id, decode_reason(decoded.status));
        return Accept::Accepted;           /* dropped: no hardware reaction modeled */
    }

    const Queued q{command, decoded.funct};
    if (q.funct != Funct::Counter && !generated_.empty())
        return Accept::Stall;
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
        feed();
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
        feed();
        return Accept::Accepted;
    default:
        break;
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
/* Is internal counter @event counting right now (see counters_)? */
bool GemminiDevice::event_active(uint8_t event) const
{
    auto busy = [&](Queue q) {
        return std::any_of(units_.begin(), units_.end(),
                           [&](const Unit &u) { return u.busy && u.queue == q; });
    };
    const bool ld = busy(Queue::Load), st = busy(Queue::Store), ex = busy(Queue::Execute);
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
    if (event == 9)
        return sent_ticks_[int(Queue::Load)];
    if (event == 12)
        return sent_ticks_[int(Queue::Store)];
    if (event >= EVENTS)
        return 0;
    const Activity &a = activity_[event];
    return a.total + (a.on ? now() - a.since : 0);
}

/* At the start of an entry point: close the busy states that held since the last one. */
void GemminiDevice::track_activity()
{
    for (uint8_t e = 1; e <= 7; ++e) {
        Activity  &a  = activity_[e];
        const bool on = event_active(e);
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
        if (c.event < 1 || c.event > 3)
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

    /* Later operand ranges see this CONFIG's strides (RTL: config regs). */
    if (q.funct == Funct::Config) {
        switch (isa::decode_config_kind(q.command.rs1)) {
        case ConfigKind::Execute: {
            const auto f = isa::decode_config_ex(q.command.rs1, q.command.rs2);
            alloc_a_stride_ = f.a_stride;
            alloc_c_stride_ = f.c_stride;
            if (!f.set_only_strides) {
                alloc_a_transpose_ = f.a_transpose;
                alloc_b_transpose_ = f.b_transpose;
            }
            break;
        }
        case ConfigKind::Load: {
            const auto f = isa::decode_config_ld(q.command.rs1, q.command.rs2);
            if (f.state_id <= 2) {
                alloc_block_stride_[f.state_id] = narrow_block_stride(f.block_stride, mem_);
                alloc_pixel_repeats_[f.state_id] = std::max<uint8_t>(1, f.pixel_repeats);
            }
            break;
        }
        default:
            break;
        }
    }

    e.seq = next_seq_++;
    rs_.push_back(e);
    trace_command(q, Stage::Accepted);
    return true;
}

/* Move generated LOOP_WS commands into the RS, in order, while it has room. */
void GemminiDevice::feed()
{
    while (!generated_.empty() && enqueue(generated_.front()))
        generated_.pop_front();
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

    if ((f.a_transpose && f.b_transpose) || f.is_resadd || f.activation > 1) {
        raise_fault(loop_id, "LOOP_WS dual transpose/resadd/normalization unsupported");
        trace_command(q, Stage::Retired, true);
        return;
    }

    const uint64_t dim  = config_.dim;
    const uint64_t I = b.i, J = b.j, K = b.k;
    const uint64_t pad_i = b.pad_i, pad_j = b.pad_j, pad_k = b.pad_k;
    if (!I || !J || !K || pad_i >= dim || pad_j >= dim || pad_k >= dim) {
        raise_fault(loop_id, "LOOP_WS invalid bounds");
        trace_command(q, Stage::Retired, true);
        return;
    }

    const uint64_t half    = mem_.spad_rows() / 2;
    const uint64_t slot    = loops_started_++ % 2;
    const uint64_t a_start = f.a_spad_id == 0 ? slot * half : (f.a_spad_id - 1) * half;
    const uint64_t b_end   = f.b_spad_id == 0 ? (slot + 1) * half : f.b_spad_id * half;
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

    const uint64_t a_width = f.a_transpose ? I : K;
    const uint64_t b_width = f.b_transpose ? K : J;
    const uint64_t a_step = std::min(a_width, blocks_in);
    const uint64_t b_step = std::min(b_width, blocks_in);
    const uint64_t c_step = f.full_c ? 1 : std::min(J, blocks_in);
    std::vector<bool> a_loaded(I * K, false), b_loaded(K * J, false);

    auto load_a = [&](uint64_t i, uint64_t k) {
        const uint64_t row = f.a_transpose ? k : i;
        const uint64_t col = f.a_transpose ? i : k;
        const uint64_t cb = col - col % a_step;
        if (loop_.a == 0 || a_loaded[row * a_width + cb])
            return;
        a_loaded[row * a_width + cb] = true;
        const uint64_t n    = std::min(a_step, a_width - cb);
        const uint64_t cols = n * dim - (cb + n >= a_width ? (f.a_transpose ? pad_i : pad_k) : 0);
        emit(Funct::Mvin, dram(loop_.a, (row * loop_.a_stride + cb) * dim * in_bytes),
             T(local(a_start + (row * a_width + cb) * dim, false), cols,
               f.a_transpose ? rows_of(k, K, pad_k) : rows_of(i, I, pad_i)));
    };
    auto load_b = [&](uint64_t k, uint64_t j) {
        const uint64_t row = f.b_transpose ? j : k;
        const uint64_t col = f.b_transpose ? k : j;
        const uint64_t cb = col - col % b_step;
        if (loop_.b == 0 || b_loaded[row * b_width + cb])
            return;
        b_loaded[row * b_width + cb] = true;
        const uint64_t n    = std::min(b_step, b_width - cb);
        const uint64_t cols = n * dim - (cb + n >= b_width ? (f.b_transpose ? pad_k : pad_j) : 0);
        emit(Funct::Mvin2, dram(loop_.b, (row * loop_.b_stride + cb) * dim * in_bytes),
             T(local(b_start + (row * b_width + cb) * dim, false), cols, dim));
    };
    auto store_c = [&](uint64_t i, uint64_t jb) {
        const uint64_t n    = std::min(c_step, J - jb);
        const uint64_t cols = n * dim - (jb + n >= J ? pad_j : 0);
        emit(Funct::Mvout,
             dram(loop_.c, (i * loop_.c_stride + jb) * dim * (f.full_c ? acc_bytes : in_bytes)),
             T(local(c_start + (i * J + jb) * dim, true, false, f.full_c), cols, rows_of(i, I, pad_i)));
    };

    for (uint64_t k = 0; k < K; ++k)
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
        trace_command(q, Stage::Retired);
    else
        loops_[loop_id] = {q, count};
}

/* Earliest event of any slot: Start, Finish, or a DMA request held by the beat pace. */
std::optional<Tick> GemminiDevice::next_event() const
{
    std::optional<Tick> next;
    for (const Unit &u : units_)
        if (u.phase == Phase::Start || u.phase == Phase::Finish ||
            (u.phase == Phase::Memory && u.pace_wait))
            if (!next || u.event < *next)
                next = u.event;
    return next;
}

/*
 * Run the earliest event; equal ticks go in program order (RS seq), so an
 * EX pipeline retires in issue order even when two results land together.
 */
void GemminiDevice::process_event()
{
    track_activity();
    Unit *next = nullptr;
    for (Unit &u : units_) {
        const bool has_event = u.phase == Phase::Start || u.phase == Phase::Finish ||
                               (u.phase == Phase::Memory && u.pace_wait);
        if (has_event && (!next || u.event < next->event ||
                          (u.event == next->event && u.seq < next->seq)))
            next = &u;
    }

    if (next->phase == Phase::Start) {
        start_unit(*next);
    } else if (next->phase == Phase::Finish) {
        finish_unit(*next);
    } else {
        active_         = next;
        next->pace_wait = false;
        submit_chunks();
    }
}

/*
 * Route each DMA response to the unit that issued it. Then every unit
 * waiting on memory submits what the port now accepts, and a unit whose
 * last response is in moves on to Finish.
 */
void GemminiDevice::memory_responded()
{
    track_activity();
    while (auto response = memory_port().poll_response()) {
        active_ = nullptr;
        for (Unit &u : units_)
            if (u.busy && u.cur.in_flight.count(response->id))
                active_ = &u;
        if (!active_)
            throw std::logic_error("GemminiDevice: response for unknown request");

        const auto it = cur().in_flight.find(response->id);
        const Chunk chunk = it->second;
        cur().in_flight.erase(it);
        --cur().remaining;
        trace(MemoryEvent{0, response->id, front().command.command_id,
                          cur().op, chunk.address, chunk.size, true});

        if (response->status != MemoryStatus::Ok) {
            if (!cur().faulted)
                fault("DMA request failed");
            continue;
        }
        if (cur().op == MemoryOp::Read)
            std::copy(response->data.begin(), response->data.end(),
                      cur().rows[chunk.row].begin() + chunk.offset);
    }

    for (Unit &u : units_) {
        if (u.phase != Phase::Memory)
            continue;
        active_ = &u;
        submit_chunks();
        if (cur().remaining > 0)
            continue;
        if (!cur().faulted && cur().op == MemoryOp::Read)
            apply_mvin();
        schedule_finish(0);
    }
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
        return r;
    };
    auto operand = [&](uint64_t reg) { return isa::decode_matrix_operand(reg, layout_); };

    switch (q.funct) {
    case Funct::Mvin:
    case Funct::Mvin2:
    case Funct::Mvin3: {
        const uint32_t id     = q.funct == Funct::Mvin ? 0 : q.funct == Funct::Mvin2 ? 1 : 2;
        const auto     m      = operand(c.rs2);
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
        const auto     m      = operand(c.rs2);
        const uint64_t blocks = blocks_for(m.cols, config_.dim);
        e.queue = Queue::Store;
        e.opa   = range(c.rs2, (blocks ? blocks - 1 : 0) * config_.dim + m.rows);
        break;
    }
    case Funct::Preload:
        e.opa        = range(c.rs2, uint64_t(operand(c.rs2).rows) * alloc_c_stride_);
        e.opb        = range(c.rs1, alloc_b_transpose_ ? operand(c.rs1).cols : operand(c.rs1).rows);
        e.opa_is_dst = true;
        break;
    case Funct::ComputePreloaded:
    case Funct::ComputeAccumulate:
        e.opa = range(c.rs1, uint64_t(alloc_a_transpose_ ? operand(c.rs1).cols :
                                                        operand(c.rs1).rows) * alloc_a_stride_);
        e.opb = range(c.rs2, operand(c.rs2).rows);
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
                (u.phase == Phase::Memory && !u.cur.to_submit.empty()));
    });
}

/*
 * Give free slots the oldest unissued commands of their queue, in order,
 * while each is free of hazards. LD/ST also wait for an older command of
 * their own queue writing the same rows (WAW), since their transfers
 * overlap; EX results retire in issue order.
 */
void GemminiDevice::try_issue()
{
    for (Queue queue : {Queue::Load, Queue::Execute, Queue::Store}) {
        for (auto it = rs_.begin(); it != rs_.end(); ++it) {
            if (it->queue != queue || it->issued)
                continue;

            if (queue != Queue::Execute && issuing(queue))
                break;
            const auto slot = std::find_if(units_.begin(), units_.end(), [&](const Unit &u) {
                return u.queue == queue && !u.busy;
            });
            if (slot == units_.end())
                break;

            const bool blocked = std::any_of(rs_.begin(), it, [&](const Entry &o) {
                return conflicts(*it, o) ||
                       (queue != Queue::Execute && o.queue == queue && o.issued &&
                        it->opa.overlaps(o.opa));
            });
            if (blocked)
                break;                     /* only the oldest may issue */

            it->issued  = true;
            slot->busy  = true;
            slot->seq   = it->seq;
            slot->q     = it->q;
            slot->phase = Phase::Start;
            slot->event = std::max(edge_after_cycles(0), port_free_[int(queue)]);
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
    trace_command(it->q, Stage::Retired, it->faulted);
    const uint64_t parent = it->q.parent;
    rs_.erase(it);
    unstall();

    if (parent) {
        const auto loop = loops_.find(parent);
        if (--loop->second.left == 0) {
            trace_command(loop->second.q, Stage::Retired);
            loops_.erase(loop);
        }
    }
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
    schedule_finish(0);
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

    switch (q.funct) {
    case Funct::Mvin:  start_mvin(q.command, load_[0]); return;
    case Funct::Mvin2: start_mvin(q.command, load_[1]); return;
    case Funct::Mvin3: start_mvin(q.command, load_[2]); return;
    case Funct::Mvout: start_mvout(q.command);          return;

    case Funct::Config:
        if (unit.queue == Queue::Execute)
            port_free_[int(Queue::Execute)] = edge_after_cycles(timing_.config_cycles);
        schedule_finish(timing_.config_cycles);
        return;

    /* PRELOAD joins the next COMPUTE's mesh pass: it only records B's
     * rows and lands one latency later, before that COMPUTE. */
    case Funct::Preload: {
        const auto b = isa::decode_matrix_operand(q.command.rs1, layout_);
        ex_b_rows_   = b.address.garbage ? 0 : b.rows;
        schedule_finish(timing_.ex_latency_cycles);
        return;
    }
    case Funct::ComputePreloaded:
    case Funct::ComputeAccumulate: {
        const auto     a    = isa::decode_matrix_operand(q.command.rs1, layout_);
        const uint64_t rows = exec_.a_transpose || exec_.b_transpose ? config_.dim :
                             std::max<uint64_t>({a.rows, ex_b_rows_, timing_.ex_min_rows});
        ex_b_rows_ = 0;
        port_free_[int(Queue::Execute)] = edge_after_cycles(rows);
        schedule_finish(rows + timing_.ex_latency_cycles);
        return;
    }
    default:
        reject("command not modeled yet");
        return;
    }
}

void GemminiDevice::trace_command(const Queued &q, Stage stage, bool faulted) const
{
    const TraceId id = trace_id(q.funct);
    trace(CommandEvent{0, q.command.command_id, q.command.hart_id, id.name,
                       id.unit, stage, faulted, q.parent});
}

/*
 * Apply the command's effect, free the unit, retire. A PRELOAD stays in
 * the RS until the COMPUTE that consumes it finishes (outside serial
 * mode), because a MVOUT of C depends on the PRELOAD entry.
 */
void GemminiDevice::finish_unit(Unit &unit)
{
    active_ = &unit;
    const Queued   q   = unit.q;
    const uint64_t seq = unit.seq;

    if (!cur().faulted) {
        switch (q.funct) {
        case Funct::Config:            do_config(q.command);         break;
        case Funct::Preload:           do_preload(q.command);        break;
        case Funct::ComputePreloaded:  do_compute(q.command, true);  break;
        case Funct::ComputeAccumulate: do_compute(q.command, false); break;
        default:                       break;   /* effect already applied */
        }
    }
    find(seq)->faulted = cur().faulted;
    const Queue queue = unit.queue;
    unit       = Unit{};
    unit.queue = queue;
    active_    = nullptr;

    const bool compute = q.funct == Funct::ComputePreloaded ||
                         q.funct == Funct::ComputeAccumulate;
    if (q.funct == Funct::Preload && !timing_.serial) {
        if (pending_preload_)
            complete(*pending_preload_);
        pending_preload_ = seq;
    } else {
        if (compute && pending_preload_) {
            complete(*pending_preload_);
            pending_preload_.reset();
        }
        complete(seq);
    }
    feed();
}

/* ---- helpers ------------------------------------------------------------------ */

/* Rows m.row, m.row + step, ... (m.rows of them) all exist in the memory. */
bool GemminiDevice::fits(const MatrixOperand &m, uint64_t row_step,
                         uint64_t rows_available) const
{
    if (m.rows == 0 || m.rows > config_.dim || m.cols == 0)
        return false;
    return m.address.row + uint64_t(m.rows - 1) * row_step < rows_available;
}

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
bool GemminiDevice::plan_transfer(MemoryOp op, uint64_t base, uint64_t stride)
{
    cur().op = op;
    for (uint32_t r = 0; r < cur().rows.size(); ++r) {
        const auto bytes = uint32_t(cur().rows[r].size());

        /* The whole row, last byte included, must sit below 2^64. */
        uint64_t row_base;
        if (__builtin_mul_overflow(uint64_t(r), stride, &row_base) ||
            __builtin_add_overflow(row_base, base, &row_base) ||
            bytes - 1 > UINT64_MAX - row_base) {
            cur().to_submit.clear();
            return false;
        }

        for (uint32_t off = 0; off < bytes; off += config_.dma_max_bytes) {
            const uint32_t size = std::min(config_.dma_max_bytes, bytes - off);
            cur().to_submit.push_back({row_base + off, r, off, size});
        }
    }
    cur().remaining = cur().to_submit.size();
    submit_chunks();
    return true;
}

/*
 * Submit planned requests while the MemoryPort accepts them, one per
 * ceil(size / DMA beat) cycles per controller (dma_bus_bits wide, one
 * beat a cycle); when paced, wait at the slot's event. Once the last is
 * sent the controller may issue its next command.
 */
void GemminiDevice::submit_chunks()
{
    const int  q    = int(active_->queue);
    const auto beat = std::max<uint32_t>(1, config_.dma_bus_bits / 8);

    while (!cur().to_submit.empty()) {
        if (dma_free_[q] > now()) {
            active_->pace_wait = true;
            active_->event     = dma_free_[q];
            return;
        }
        const Chunk &c = cur().to_submit.front();

        MemoryRequest request{cur().op, c.address, c.size, {}};
        request.command_id = front().command.command_id;
        request.hart_id    = front().command.hart_id;
        if (cur().op == MemoryOp::Write) {
            const auto &row = cur().rows[c.row];
            request.data.assign(row.begin() + c.offset, row.begin() + c.offset + c.size);
        }

        const auto id = memory_port().try_submit(request);
        if (!id)
            return;                            /* port full: resume on a response */
        cur().in_flight.emplace(*id, c);
        trace(MemoryEvent{0, *id, request.command_id, cur().op, c.address, c.size, false});
        dma_free_[q] = edge_after_cycles((c.size + beat - 1) / beat);
        sent_ticks_[q] += uint64_t((c.size + beat - 1) / beat) * timing_.clock.period;
        cur().to_submit.pop_front();
    }
    active_->pace_wait = false;
    Unit *self = active_;
    try_issue();
    active_ = self;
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
    if (ld.pixel_repeats > 1 && (to_acc || uint64_t(dst.cols) * ld.pixel_repeats > config_.dim))
        return reject("MVIN pixel packing outside SPAD row");

    cur().dst          = dst;
    cur().elem_bits    = elem_bits;
    cur().block_stride = ld.block_stride;
    cur().pixel_repeats = ld.pixel_repeats;
    cur().rows.assign(dst.rows, std::vector<uint8_t>(packed_bytes(dst.cols, elem_bits), 0));

    if (cmd.rs1 == 0) {                        /* zero-fill: no memory access */
        apply_mvin();
        return schedule_finish(0);
    }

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
        unpack_elements(cur().rows[r].data(), elems.data(), dst.cols, cur().elem_bits);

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
                    mem_.read_spad(row - p, packed.data());
                    std::copy_n(src, count, packed.data() + p * count);
                    mem_.write_spad(row - p, packed.data(), dim);
                }
            }
        }
    }
}

/*
 * MVOUT rs1 = DRAM address, rs2 = T(local, cols, rows). cols may span
 * several DIM-wide blocks; block b of row r is local row
 * local + b * DIM + r (the RTL default store block stride).
 * From ACC: read_full writes accumulator-width values; otherwise each value
 * is scaled (1.0 only), passed through the activation and clipped to the
 * input width, as the store path does. Done only when every write is acked.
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
    if (src.rows == 0 || src.rows > dim || src.cols == 0 ||
        src.address.row + uint64_t(blocks - 1) * dim + src.rows > available)
        return reject("MVOUT shape or range outside local memory");
    if (blocks > max_blocks(elem_bits))
        return reject("MVOUT wider than the DMA block limit");
    if (from_acc && !full && store_.activation > 1)
        return reject("MVOUT activation other than none/ReLU not modeled");

    /* Float acc_scale_t (gemmini_params.h ACC_SCALE): round half to even of
     * float(acc) * scale. A CONFIG_ST that never set a scale means 1.0. */
    const uint32_t scale_bits = store_.acc_scale_bits.value_or(FP32_ONE);
    float scale;
    std::memcpy(&scale, &scale_bits, sizeof scale);

    std::vector<int64_t> block(dim), values(std::size_t(blocks) * dim);

    cur().rows.assign(src.rows, std::vector<uint8_t>(packed_bytes(src.cols, elem_bits), 0));
    for (uint32_t r = 0; r < src.rows; ++r) {
        for (uint32_t b = 0; b < blocks; ++b) {
            const uint64_t row = src.address.row + uint64_t(b) * dim + r;

            if (!from_acc) {
                mem_.read_spad(row, block.data());
            } else {
                mem_.read_acc(row, block.data());
                if (!full)
                    for (auto &v : block) {
                        if (scale_bits != FP32_ONE)
                            v = int64_t(std::nearbyint(float(v) * scale));
                        if (store_.activation == 1)
                            v = std::max<int64_t>(v, 0);
                        v = saturate_signed(v, config_.input_bits);
                    }
            }
            std::copy(block.begin(), block.end(), values.begin() + std::size_t(b) * dim);
        }
        pack_elements(cur().rows[r].data(), values.data(), src.cols, elem_bits);
    }

    active_->phase = Phase::Memory;
    if (!plan_transfer(MemoryOp::Write, cmd.rs1, store_.stride))
        return reject("MVOUT DRAM range wraps past 2^64");
}

/* ---- CONFIG ----------------------------------------------------------------- */

void GemminiDevice::do_config(const RawCommand &cmd)
{
    switch (isa::decode_config_kind(cmd.rs1)) {
    case ConfigKind::Execute: {
        const auto f = isa::decode_config_ex(cmd.rs1, cmd.rs2);
        if (!f.set_only_strides && f.weight_stationary && f.a_transpose && f.b_transpose)
            return fault("WS has only one transposer");
        exec_.a_stride = f.a_stride;
        exec_.c_stride = f.c_stride;
        if (!f.set_only_strides) {
            exec_.weight_stationary = f.weight_stationary;
            exec_.a_transpose = f.a_transpose;
            exec_.b_transpose = f.b_transpose;
        }
        exec_.valid = true;
        return;
    }
    case ConfigKind::Load: {
        const auto f = isa::decode_config_ld(cmd.rs1, cmd.rs2);
        if (f.state_id > 2)
            return fault("CONFIG_LD state id 3 does not exist");
        if (f.scale_bits != FP32_ONE)
            return fault("MVIN scale other than 1.0 not modeled yet");
        load_[f.state_id] = {true, f.shrink, narrow_block_stride(f.block_stride, mem_),
                             f.dram_stride_bytes, std::max<uint8_t>(1, f.pixel_repeats)};
        return;
    }
    case ConfigKind::Store: {
        const auto f = isa::decode_config_st(cmd.rs1, cmd.rs2);
        if (f.pool_stride || f.pool_size || f.upad || f.lpad || f.pool_out_dim ||
            f.porows || f.pocols || f.orows || f.ocols)
            return fault("pooling not modeled yet");
        store_.valid      = true;
        store_.activation = f.activation;
        store_.stride     = f.dram_stride_bytes;
        if (f.acc_scale_bits != SCALE_KEEP)
            store_.acc_scale_bits = f.acc_scale_bits;
        return;
    }
    case ConfigKind::Normalization:
        return fault("CONFIG_NORM: default Gemmini has no normalization unit");
    }
}

/* ---- PRELOAD / COMPUTE (weight stationary) ------------------------------------ */

/*
 * PRELOAD rs1 = T(B, cols = J, rows = K), rs2 = T(C, cols = J, rows = I).
 * Stages new weights (or "keep current" when B is garbage) and the output
 * target for the next COMPUTE. B is read now, in program order.
 */
void GemminiDevice::do_preload(const RawCommand &cmd)
{
    if (!exec_.valid)
        return fault("PRELOAD before CONFIG_EX");
    if (!exec_.weight_stationary)
        return fault("output-stationary dataflow not modeled yet");

    const auto b = isa::decode_matrix_operand(cmd.rs1, layout_);
    const auto c = isa::decode_matrix_operand(cmd.rs2, layout_);
    const uint32_t dim = config_.dim;

    Preloaded p;
    p.c               = c;
    p.weights_garbage = b.address.garbage;

    if (!b.address.garbage) {
        if (b.address.is_acc)
            return fault("PRELOAD weights from ACC not modeled");
        auto physical = b;
        if (exec_.b_transpose)
            std::swap(physical.rows, physical.cols);
        if (physical.cols > dim || !fits(physical, 1, mem_.spad_rows()))
            return fault("PRELOAD weights outside SPAD");

        p.weights.assign(std::size_t(dim) * dim, 0);   /* rows/cols past B stay 0 */
        std::vector<int64_t> row(dim);
        for (uint32_t k = 0; k < physical.rows; ++k) {
            mem_.read_spad(b.address.row + k, row.data());
            for (uint32_t j = 0; j < physical.cols; ++j)
                p.weights[exec_.b_transpose ? std::size_t(j) * dim + k :
                                             std::size_t(k) * dim + j] = row[j];
        }
    }

    if (!c.address.garbage) {
        if (!c.address.is_acc)
            return fault("COMPUTE output into SPAD not modeled yet");
        if (c.cols > dim || !fits(c, exec_.c_stride, mem_.acc_rows()))
            return fault("PRELOAD output outside ACC");
    }
    preload_ = std::move(p);
}

/*
 * COMPUTE rs1 = T(A, cols = K, rows = I), rs2 = T(D, ...) (D must be garbage).
 *   flip (COMPUTE_PRELOADED):  the preloaded weights enter the array
 *   stay (COMPUTE_ACCUMULATE): the array keeps its current weights
 * out[i][j] = sum_k A[i][k] * W[k][j], kept within array_output_bits, then
 * written (or added, per the C address) to ACC row c + i * c_stride.
 */
void GemminiDevice::do_compute(const RawCommand &cmd, bool flip)
{
    if (!preload_)
        return fault("COMPUTE without a PRELOAD");

    const Preloaded p = std::move(*preload_);
    preload_.reset();

    if (flip) {
        if (p.weights_garbage)
            std::fill(weights_.begin(), weights_.end(), 0);
        else
            weights_ = p.weights;
        have_weights_ = true;
    } else {
        if (!p.weights_garbage)
            return fault("new weights before COMPUTE_ACCUMULATE not modeled");
        if (!have_weights_)
            return fault("COMPUTE_ACCUMULATE with no weights loaded");
    }

    const auto a = isa::decode_matrix_operand(cmd.rs1, layout_);
    const auto d = isa::decode_matrix_operand(cmd.rs2, layout_);
    const uint32_t dim = config_.dim;

    if (!d.address.garbage &&
        (d.address.is_acc || d.cols > dim || !fits(d, 1, mem_.spad_rows())))
        return fault("COMPUTE bias D must be a SPAD tile");
    if (a.address.garbage || a.address.is_acc)
        return fault("COMPUTE A operand must be in SPAD");
    auto physical_a = a;
    if (exec_.a_transpose)
        std::swap(physical_a.rows, physical_a.cols);
    if (physical_a.cols > dim || !fits(physical_a, exec_.a_stride, mem_.spad_rows()))
        return fault("COMPUTE A operand outside SPAD");
    if (p.c.address.garbage)
        return;                                /* result discarded */

    /* Command sizes remain logical; EX swaps them for physical SPAD reads. */
    std::vector<int64_t> a_values(std::size_t(dim) * dim, 0), a_row(dim), d_row(dim), out(dim);
    for (uint32_t r = 0; r < physical_a.rows; ++r) {
        mem_.read_spad(a.address.row + uint64_t(r) * exec_.a_stride, a_row.data());
        for (uint32_t c = 0; c < physical_a.cols; ++c)
            a_values[exec_.a_transpose ? std::size_t(c) * dim + r :
                                        std::size_t(r) * dim + c] = a_row[c];
    }
    const uint32_t rows = std::min(a.rows, p.c.rows);

    for (uint32_t i = 0; i < rows; ++i) {

        /* WS bias: D row i enters the array with the partial sums; rows and
         * columns past the D tile contribute 0. */
        std::fill(d_row.begin(), d_row.end(), 0);
        if (!d.address.garbage && i < d.rows) {
            mem_.read_spad(d.address.row + i, d_row.data());
            std::fill(d_row.begin() + d.cols, d_row.end(), 0);
        }

        for (uint32_t j = 0; j < p.c.cols; ++j) {
            /* Modulo 2^64, exact before the array_output_bits (<= 64) wrap,
             * so wide inputs never overflow signed arithmetic. */
            uint64_t sum = uint64_t(d_row[j]);
            for (uint32_t k = 0; k < a.cols; ++k)
                sum += uint64_t(a_values[std::size_t(i) * dim + k]) *
                       uint64_t(weights_[std::size_t(k) * dim + j]);
            out[j] = wrap_signed(int64_t(sum), config_.array_output_bits);
        }
        mem_.write_acc(p.c.address.row + uint64_t(i) * exec_.c_stride,
                       out.data(), p.c.cols, p.c.address.accumulate);
    }
}

} /* namespace socmulator::npu::gemmini */
