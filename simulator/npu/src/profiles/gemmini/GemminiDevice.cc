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
#include "npu/profiles/gemmini/GemminiDevice.h"
#include "npu/profiles/gemmini/DatapathHelpers.h"
#include "npu/profiles/gemmini/Emitter.h"
#include "npu/profiles/gemmini/Commands.h"
#include "npu/profiles/gemmini/Isa.h"
#include "npu/runtime/EventSelect.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <stdexcept>

namespace diollama::npu::gemmini
{

using isa::ConfigKind;
using isa::DecodeStatus;

namespace
{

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

GemminiSetup::GemminiSetup(const NpuConfig &config, GemminiTiming timing,
                           std::shared_ptr<const GeneratedProfile> additions, std::set<std::string> pending)
    : config_(validated_config(config)), timing_(timing), additions_(std::move(additions)),
      pending_(std::move(pending))
{
    if (known("clock") && !timing.clock.period)
        throw std::invalid_argument("Device clock period must be positive");
    const auto capacity = [&](const char *key, uint32_t value) {
        if (known(key) && !value)
            throw std::invalid_argument(std::string(key) + " must be positive");
    };
    capacity("rs_entries_load", timing.rs_entries_load);
    capacity("rs_entries_execute", timing.rs_entries_execute);
    capacity("rs_entries_store", timing.rs_entries_store);
    capacity("dma_requests_in_flight", timing.dma_requests_in_flight);
    capacity("xacts_per_stream", timing.xacts_per_stream);
    capacity("ex_in_flight", timing.ex_in_flight);

    if (additions_)
        for (const auto *runs : {&additions_->spad_rows, &additions_->acc_rows})
            if (!runs->empty() && (runs->front().first || !std::is_sorted(runs->begin(), runs->end())))
                throw std::invalid_argument("the rows of a memory are in runs from its first on");
    if (additions_)
        for (const auto &[sizes, rows] : {std::pair{&additions_->spad_banks, config_.spad_rows()},
                                         std::pair{&additions_->acc_banks, uint64_t(config_.acc_rows)}}) {
            const auto uneven = [this](uint32_t size) { return !size || size % config_.dim; };
            if (!sizes->empty() && (std::any_of(sizes->begin(), sizes->end(), uneven) ||
                                    std::accumulate(sizes->begin(), sizes->end(), uint64_t{0}) != rows))
                throw std::invalid_argument("banks are of whole tiles, and have the rows of their memory between them");
        }
    const bool fp = config_.is_float();
    if (additions_ && additions_->memory && additions_->memory->dim != config_.dim)
        throw std::invalid_argument("a memory unit requires its compiled DIM");

    if (!fp || timing_.mesh_hop_cycles == 0)
        timing_.mesh_hop_cycles = fp ? 3 : 1;
    if (!fp || timing_.mesh_output_delay == UINT32_MAX)
        timing_.mesh_output_delay = fp ? 0 : 1;
    if (!fp) {
        pending_.erase("mesh_hop_cycles");
        pending_.erase("mesh_output_delay");
    }
    if (known("mesh_hop_cycles") && known("mesh_output_delay")) {
        extra_ = timing_.mesh_extra_cycles(config_.dim, fp);
        if (additions_ && additions_->pe) {
            extra_ += (2 * int64_t(config_.dim) - 1) * additions_->pe->hop_latency + additions_->pe->extra_cycles;
            if (pass_latency().value_or(0) < 0)
                throw std::invalid_argument(additions_->pe->unit + ": a pass cannot end before it starts");
        }
    }
    if (additions_ && additions_->pe && additions_->pe->in_flight)
        timing_.ex_in_flight = additions_->pe->in_flight;
    const auto commands = timing.xacts_per_stream / config_.dim + 1;
    auto slots = [&](const char *key, uint32_t &value) {
        if (known(key) && !value) {
            if (known("xacts_per_stream"))
                value = commands;
            else
                pending_.insert(key);
        }
    };
    slots("load_commands_in_flight", timing_.load_commands_in_flight);
    slots("store_commands_in_flight", timing_.store_commands_in_flight);
}

GemminiDevice::GemminiDevice(DeviceHost &host, const NpuConfig &config,
                             const GemminiTiming &timing,
                             std::shared_ptr<const GeneratedProfile> additions)
    : GemminiDevice(host, GemminiSetup(config, timing, std::move(additions)))
{}

GemminiDevice::GemminiDevice(DeviceHost &host, const GemminiSetup &setup)
    : Device(host, setup.timing_.clock, setup.timing_.dma_requests_in_flight),
      additions_(setup.additions_),
      config_(setup.config_),
      timing_(setup.timing_),
      pass_latency_(setup.pass_latency().value()),
      layout_(isa::LocalAddressLayout::from(config_)),
      mem_(config_, AccumulatePolicy::Wrap),
      load_(additions_ ? StageChain(additions_->dma_to_local, config_.dim) : StageChain(),
            additions_ && additions_->load_scale ? &*additions_->load_scale : nullptr),
      store_(timing_.clock, config_.dim, timing_.sp_read_delay + (additions_ ? additions_->spad_read_latency : 0),
             timing_.acc_scale_latency, timing_.acc_scale_units,
             additions_ ? StageChain(additions_->acc_to_store, config_.dim) : StageChain(),
             additions_ ? StageChain(additions_->store_to_dma, config_.dim) : StageChain(),
             additions_ && additions_->output_scale ? &*additions_->output_scale : nullptr,
             additions_ && additions_->pool ? &*additions_->pool : nullptr),
      rs_({timing_.rs_entries_load, timing_.rs_entries_execute, timing_.rs_entries_store,
           additions_ && additions_->memory ? additions_->memory->entries : 0}),
      execute_(config_, mem_, layout_, rs_, timing_.ex_min_rows, timing_.serial, additions_.get()),
      issue_(timing_.serial, timing_.ex_in_flight, additions_ && additions_->memory),
      dma_(timing_.clock, timing_.xacts_per_stream, config_.dma_bus_bits / 8),
      local_ports_(timing_.clock, config_,
                   additions_ && !additions_->spad_rows.empty() ? BankMap(additions_->spad_rows)
                   : additions_ && !additions_->spad_banks.empty() ? BankMap(additions_->spad_banks)
                   : BankMap(additions_ && additions_->spad_interleaved ? config_.dim : config_.spad_bank_rows, config_.spad_banks),
                   additions_ && !additions_->acc_rows.empty() ? BankMap(additions_->acc_rows)
                   : additions_ && !additions_->acc_banks.empty() ? BankMap(additions_->acc_banks)
                                                                  : BankMap(config_.acc_bank_rows(), config_.acc_banks),
                   additions_ ? additions_->spad_wires : std::vector<SpadWires>{}),
      loop_ws_(additions_ && additions_->loop_ws_apart)
{
    if (!setup.pending_.empty())
        throw std::invalid_argument("incomplete Gemmini host timing");
    if (additions_) {
        const auto path = [](const std::vector<BankStage> &stages, auto bank_of) -> LocalMemory::Path {
            if (stages.empty())
                return {};
            return [&stages, bank_of](uint64_t row, int64_t *values, uint32_t count, int user) {
                for (const auto &stage : stages)
                    if (stage.serves(bank_of(row), unsigned(user)))
                        if (const char *reason = stage.apply({values, nullptr, count, 0, false}))
                            throw std::logic_error(reason);
            };
        };
        const auto spad = [this](uint64_t row) { return local_ports_.spad_bank(row); };
        const auto acc = [this](uint64_t row) { return local_ports_.acc_banks().of(row); };
        LocalMemory::Keep keep;
        if (!additions_->acc_write.empty())
            keep = [&stages = additions_->acc_write, acc](uint64_t row, int64_t *values, const int64_t *stored,
                                                          uint32_t count, bool accumulate) {
                const auto found = std::find_if(stages.begin(), stages.end(),
                                                [bank = acc(row)](const auto &stage) { return stage.serves(bank, Writes); });
                if (found == stages.end())
                    return false;
                if (const char *reason = found->apply({values, stored, count, 0, false, accumulate}))
                    throw std::logic_error(reason);
                return true;
            };
        mem_.set_paths({path(additions_->spad_read, spad), path(additions_->spad_write, spad),
                        path(additions_->acc_read, acc), std::move(keep), additions_->accumulator_bits});
    }

    const std::pair<Queue, uint32_t> slots[] = {
        {Queue::Load,    timing_.load_commands_in_flight},
        // MeshWithDelays counts matmul tags, not the two command records
        // (COMPUTE and its PRELOAD) making up a mul_pre pass.
        {Queue::Execute, 2 * timing_.ex_in_flight},
        {Queue::Store,   timing_.store_commands_in_flight},
        {Queue::Memory,  additions_ && additions_->memory ? additions_->memory->slots : 0},
    };
    for (const auto &[queue, count] : slots)
        for (uint32_t n = 0; n < count; ++n) {
            Slot u;
            u.queue = queue;
            units_.push_back(u);
        }
    if (additions_) {
        for (const auto &encoded : additions_->encodings)
            for (const auto &part : encoded.parts)
                if (!encoded.copy)
                    encoded_[part.base] = -1;
        for (std::size_t n = 0; n < additions_->encodings.size(); ++n)
            encoded_[additions_->encodings[n].funct] = int(n) + 1;
    }
    for (unsigned port = 0; port < 3; ++port)
        staged_inputs_ |= !execute_.inputs(port).empty();
    if (!execute_.outputs().empty())
        writebacks_.resize(units_.size());
    if (additions_ && additions_->memory) {
        const auto &stage = *additions_->memory;
        const auto &name = additions_->descriptors.at(stage.funct).name;
        bad_operands_ = name + " invalid operands";
        not_finite_ = name + " non-finite scale";
        local_ports_.enable_memory_unit();
        pipes_.resize(stage.slots);
    }
}

/* ---- Device hooks -------------------------------------------------------- */

void GemminiDevice::declare_tracks(TraceSink &sink) const
{
    if (!additions_)
        return;
    uint32_t id = 0;
    for (const auto &name : additions_->units) {
        // Sorted profile names give stable IDs. Skip the whole 32-bit hart range.
        const uint64_t tid = id < 10 ? 6 + id : (uint64_t{1} << 33) + id;
        bool stage = std::any_of(additions_->edges.begin(), additions_->edges.end(),
                                 [&](const auto &edge) { return edge.second == name; });
        additions_->for_each_row_stage([&](const RowStage &s) { stage |= s.unit == name; });
        sink.track({id++, tid, name, stage});
    }
}

/*
 * A command enters the RS queue of its unit, or Stalls when that queue is
 * full. FLUSH (no TLB is modeled) and the LOOP_WS_CONFIG_* commands only
 * change state and retire at once. LOOP_WS expands into generated
 * commands that enter the RS as it has room; a later raw command waits
 * (Stall) until all of them are in, so program order holds.
 */
Accept GemminiDevice::accept(const RawCommand &command)
{
    if (!additions_ || additions_->encodings.empty())
        return accept_base(command);
    if (parts_of_ != command.command_id) {
        parts_.clear();
        next_part_ = 0;
        if (const char *reason = decode_design(command)) {
            track_activity();
            raise_fault(command.command_id, reason);
            return Accept::Accepted;
        }
        parts_of_ = command.command_id;
    }
    /* A command that stalls is offered again, and goes on with the part that did. */
    for (; next_part_ < parts_.size(); ++next_part_) {
        quiet_ = next_part_ + 1 < parts_.size();
        const Accept accepted = accept_base(parts_[next_part_]);
        quiet_ = false;
        if (accepted == Accept::Stall)
            return Accept::Stall;
    }
    parts_of_ = UINT64_MAX;
    return Accept::Accepted;
}

/* @command in the design's encoding, as base commands in parts_. */
const char *GemminiDevice::decode_design(const RawCommand &command)
{
    const int at = command.opcode() == isa::CUSTOM_OPCODE ? encoded_[command.funct7()] : 0;
    copy_ = at > 0 ? additions_->encodings[std::size_t(at - 1)].copy : 0;
    if (at < 0)
        return "no command of the design has this funct7";
    if (!at) {
        parts_.push_back(command);
        return nullptr;
    }
    const uint64_t from[] = {command.rs1, command.rs2};
    const auto mask = [](unsigned width) { return width < 64 ? (uint64_t{1} << width) - 1 : UINT64_MAX; };
    uint64_t named[2] = {};
    for (const auto &part : additions_->encodings[std::size_t(at - 1)].parts) {
        uint64_t to[2] = {}, held[2] = {};
        for (const auto &f : part.fields) {
            uint64_t value = f.fixed;
            if (f.width) {
                value = (from[f.reg - 1] >> f.low) & mask(f.width);
                held[f.reg - 1] |= mask(f.width) << f.low;
            }
            to[f.base_reg - 1] |= value << f.base_low;
        }
        if (part.config >= 0 && int(isa::decode_config_kind(to[0])) != part.config)
            continue;
        named[0] |= held[0];
        named[1] |= held[1];
        RawCommand base = command;
        base.instruction = (command.instruction & 0x01ffffffu) | uint32_t(part.base) << 25;
        base.rs1 = to[0];
        base.rs2 = to[1];
        parts_.push_back(base);
    }
    if (parts_.empty())
        return "CONFIG of a kind the design does not have";
    if ((from[0] & ~named[0]) || (from[1] & ~named[1])) {
        parts_.clear();
        return "operand bits outside the fields of the design's command";
    }
    return nullptr;
}

Accept GemminiDevice::accept_base(const RawCommand &command)
{
    if (functional_active_)
        return Accept::Stall;
    track_activity();
    auto decoded = gemmini::decode(command);
    if (decoded.status == DecodeStatus::UnknownFunct && additions_ && additions_->memory &&
        command.funct7() == additions_->memory->funct)
        decoded.status = isa::valid_registers(command) && !command.xd()
                             ? DecodeStatus::Ok : DecodeStatus::BadFraming;
    if (decoded.status != DecodeStatus::Ok) {
        raise_fault(command.command_id, decode_reason(decoded.status));
        return Accept::Accepted;           /* dropped: no hardware reaction modeled */
    }

    const Queued q{command, decoded.funct, 0, 0, copy_};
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
        if (quiet_)
            return Accept::Accepted;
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
        loop_ws_.configure(spec.ws_register, command);
        return retire_now();
    case CommandKind::LoopWs: {
        trace_command(q, Stage::Accepted);
        trace_command(q, Stage::Issued);
        const auto before = generated_.size();
        EmissionSink sink{generated_, next_internal_, command};
        const char *fault = loop_ws_.expand_loop_ws(sink, footprint_context(), ignored_activation_commands_);
        const auto count = generated_.size() - before;
        if (fault)
            raise_fault(command.command_id, fault);
        if (count == 0)
            trace_loop({q, 0, loop_ws_.config()}, fault != nullptr);
        else
            loops_[command.command_id] = {q, count, loop_ws_.config()};
        start_loop();
        return Accept::Accepted;
    }
    case CommandKind::LoopConvConfig:
        loop_conv_.configure(spec.conv_register, command);
        return retire_now();
    case CommandKind::LoopConvWs: {
        trace_command(q, Stage::Accepted);
        trace_command(q, Stage::Issued);
        const auto before = generated_.size();
        EmissionSink sink{generated_, next_internal_, command};
        if (const char *fault = loop_conv_.expand_loop_conv(sink, footprint_context(),
                                                            ignored_training_conv_commands_)) {
            raise_fault(command.command_id, fault);
            trace_command(q, Stage::Retired, true);
        } else {
            loops_[command.command_id] = {q, generated_.size() - before};
        }
        start_loop();
        return Accept::Accepted;
    }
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
        if (additions_ && additions_->memory && q.command.funct7() == additions_->memory->funct) {
            auto &pipe = functional_pipe_ = MemoryPipe{};
            if (begin_memory(unit, pipe)) {
                if (unit.cur.to_submit.empty())
                    while (!memory_step(unit, pipe)) {}
                if (!unit.cur.to_submit.empty()) {
                    functional_work_ = work_now() - before;
                    submit_functional_dma(unit);
                    return;
                }
            }
            pipe.started = false;
        } else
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
    if (!functional_pipe_.started)
        apply_command(unit);
    else if (x.op == MemoryOp::Read)
        while (!memory_step(unit, functional_pipe_)) {}
    functional_pipe_.started = false;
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
        // Only the hazard check below needs the operands of skipped commands.
        auto is_load = [](const Queued &q) {
            return command_queue(command_spec(q.funct), q.command) == Queue::Load;
        };
        if (!allocated && !timing_.serial && !is_load(*grant)) {
            auto ld = std::find_if(grant, generated_.end(), is_load);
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
                        const auto end = local_ports_.acc_banks().end(o.opa.start);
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

/* Device::advance sets now() and dispatches only this pick before rescanning. */
std::optional<Tick> GemminiDevice::next_event() const
{
    if (functional_active_)
        return std::nullopt;
    EventSelect<Priority> next;
    if (feed_event_)
        next.consider({*feed_event_, Priority::Feed, 0, 0});
    if (const auto d = dma_.next_return())
        next.consider({*d, Priority::DReturn, 0, 0});
    if (store_.pending())
        next.consider({store_.next_edge(), Priority::Store, 0, 0});

    /* Equal-tick EX results retire in program order (RS seq). */
    for (size_t i = 0; i < units_.size(); ++i) {
        const Slot &u = units_[i];
        const bool has_event = u.phase == Phase::Start || u.phase == Phase::Finish || u.phase == Phase::Mesh ||
                               (u.phase == Phase::Memory && u.pace_wait);
        if (has_event)
            next.consider({u.event, Priority::Unit, u.seq, i});
    }
    const auto &pick = next.best();
    if (!pick)
        return std::nullopt;
    selected_ = pick->priority;
    selected_unit_ = pick->source;
    return pick->tick;
}

void GemminiDevice::process_event()
{
    track_activity();
    if (selected_ == Priority::Feed) {
        feed();
        return;
    }
    if (selected_ == Priority::DReturn) {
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
    if (selected_ == Priority::Store) {
        store_.store_edge(now(), [this](const Queued &q, const Chunk &c, const std::vector<uint8_t> &data) {
            activity_[21].total += timing_.clock.period;
            if (!dma_.put_ready(now(), c))
                return false;
            const auto id = submit_packet(q, MemoryOp::Write, c, &data);
            if (!id)
                return false;
            dma_.accept_put(now(), q, c, *id);
            return true;
        }, [this](const StoreController::StageSpan &s) {
            trace(UnitSpan{s.stage.unit, s.begin, s.end, s.command_id, s.parent});
        });
        return;
    }
    Slot &unit = units_[selected_unit_];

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
        if (unit.queue == Queue::Memory) {
            finish_read_packet(unit, chunk, *response);
            auto &row = pipe_of(unit).arrivals[chunk.row];
            row.left -= chunk.size;
            row.ready = std::max(row.ready, timing_.clock.edge_at_or_after(last) + timing_.clock.period);
            wake_memory(unit, row.ready);
            continue;
        }
        load_.scale_return(unit, chunk, last, timing_.clock, config_, dma_,
            [&](Tick first, uint32_t blocks, uint32_t row, uint32_t first_block) {
                const auto reserve = [&](Tick at, uint32_t count, uint32_t block) {
                    return x.local_done = local_ports_.reserve_dma_writes(now(), {x, at, count, row, block});
                };
                if (!x.stages) {
                    reserve(first, blocks, first_block);
                    return;
                }
                for (uint32_t b = 0; b < blocks; ++b) {
                    const Tick arrival = first + b * timing_.clock.period;
                    const Tick in = load_.stages().pass(x.stages, arrival, timing_.clock.period,
                        [&](Tick at) { return reserve(at, 1, first_block + b); },
                        [&](const RowStage &stage, Tick begin, Tick end) {
                            trace(UnitSpan{stage.unit, begin, end, unit.q.command.command_id, unit.q.parent});
                        });
                    dma_.hold_d_until(last + (in - arrival));   /* a waiting row fills the BeatMerger */
                }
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
    if (additions_ && additions_->memory && q.command.funct7() == additions_->memory->funct) {
        const auto &m = *additions_->memory;
        const uint64_t rows = m.rows.of(q.command);
        const auto range = [&](const UnitPort &port, uint64_t count) {
            if (port.memory == UnitPort::Dram)
                return runtime::RowRange{};
            const uint64_t start = port.start.of(q.command);
            return runtime::RowRange{true, port.memory == UnitPort::Acc, start, start + count};
        };
        runtime::RowRange reads[2];
        for (unsigned i = 0; i < m.reads.size(); ++i)
            reads[i] = range(m.reads[i], m.reads[i].rows == UnitPort::Once ? 1 : rows);
        return {0, q, Queue::Memory, range(m.write, m.reduces ? 1 : rows), reads[0], true, reads[1]};
    }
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
    if (unit.queue == Queue::Memory) {
        schedule_finish(unit, 0);
        return;
    }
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
    const auto tail = uint64_t(pass_latency_);
    if (!x.mesh_rows) { // PRELOAD consumed on preceding mul_pre
        schedule_finish(unit, tail);
        if (staged_inputs_)
            unit.event = std::max(unit.event, next_input_ + tail * timing_.clock.period);
        return;
    }
    const uint32_t before[] = {x.mesh[0].sent, x.mesh[1].sent, x.mesh[2].sent};
    const bool done = execute_.mesh_edge(x, now(), local_ports_);
    port_free_[int(Queue::Execute)] = edge_after_cycles(1);
    if (staged_inputs_) {
        // SRAM arbitration stays upstream. Parallel streams join at skew;
        // bypass rows cannot overtake an older row, even across passes.
        Tick ready = now();
        bool advanced = false;
        for (unsigned i = 0; i < 3; ++i) {
            const auto &input = x.mesh[i];
            if (input.sent == before[i])
                continue;
            advanced = true;
            const auto row = i == 2 ? config_.dim - 1 - before[i] : before[i];
            if (row >= input.tile.rows)
                continue;
            const uint32_t index = i == 2 ? input.tile.rows - 1 - row : row;
            execute_.inputs(i).pass(execute_.input_stages(i, input.tile), now(), timing_.clock.period,
                [&](Tick at) { ready = std::max(ready, at); return at; },
                [&](const RowStage &stage, Tick begin, Tick end) {
                    trace(UnitSpan{stage.unit, begin, end, unit.q.command.command_id, unit.q.parent});
                    if (stage.queue)
                        execute_.queued(i, begin);
                },
                execute_.input_busy(i, input.tile, index));
        }
        if (advanced)
            next_input_ = std::max(ready, next_input_) + timing_.clock.period;
    }
    if (done) {
        schedule_finish(unit, tail + 1);
        if (staged_inputs_)
            unit.event = next_input_ + tail * timing_.clock.period;
        if (execute_.pe_active())
            trace(UnitSpan{additions_->pe->unit, now(), unit.event, unit.q.command.command_id, unit.q.parent});
    } else {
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
    if (additions_ && additions_->memory && q.command.funct7() == additions_->memory->funct)
        e.name = additions_->descriptors.at(q.command.funct7()).name.c_str();
    if (q.copy)
        for (const auto &encoded : additions_->encodings)
            if (encoded.copy == q.copy)
                e.name = encoded.name.c_str();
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
void GemminiDevice::apply_command(Slot &unit, ExecuteController::Writeback *out)
{
    const auto &q = unit.q;
    if (unit.cur.faulted)
        return;
    const auto &spec = command_spec(q.funct);
    auto report = [&](const char *reason) { fault(unit, reason); };
    switch (spec.kind) {
    case CommandKind::Load:
        if (const char *reason = load_.apply_mvin(unit, config_, mem_))
            fault(unit, reason);
        break;
    case CommandKind::Config:  do_config(unit); break;
    case CommandKind::Preload: execute_.do_preload(unit, report, out); break;
    case CommandKind::Compute:
        execute_.do_compute(unit, spec.flip, report, out);
        /* The dataflow in effect at execution, not at allocation. */
        if (q.parent)
            loops_.at(q.parent).dataflows |= execute_.weight_stationary() ? 1 : 2;
        break;
    case CommandKind::Store:   break;   /* effect already applied */
    default:                   fault(unit, "command not modeled yet"); break;
    }
}

bool GemminiDevice::finish_staged(Slot &unit, ExecuteController::Writeback &out, const Work &before)
{
    if (!out.pending) {
        apply_command(unit, &out);
        // Capture pass state before another in-flight pass changes the PE banks.
        out.os_delayed = execute_.os_delayed();
        Tick commit = last_commit_;
        if (!out.results.empty()) {
            const Tick period = timing_.clock.period;
            const uint32_t latency = execute_.outputs().latency(out.stages);
            /* A pass completes with its last row; the tile lands then, as without a stage.
             * An older pass with a longer way out still goes first. */
            commit = last_commit_ = std::max(last_commit_, edge_after_cycles(latency));
            const uint32_t rows = out.results.front().rows;
            for (uint32_t i = 0; i < rows; ++i) {
                Tick at = commit - (rows - 1 - i) * period - latency * period;
                execute_.outputs().each(out.stages, [&](const RowStage &stage, unsigned) {
                    const Tick end = at + stage.latency * period;
                    trace(UnitSpan{stage.unit, at, end, unit.q.command.command_id, unit.q.parent});
                    at = end;
                });
            }
        }
        // An output-free pass must not overtake an older PRELOAD tag.
        if (commit > now()) {
            credit(unit.q, &*rs_.find(unit.seq), work_now() - before);
            out.pending = true;
            unit.event = commit;
            return false;
        }
    }
    execute_.commit(out, [&](const char *reason) { fault(unit, reason); });
    return true;
}

GemminiDevice::MemoryPipe &GemminiDevice::pipe_of(const Slot &unit)
{
    return pipes_[size_t(&unit - units_.data()) - (units_.size() - pipes_.size())];
}

/* Check a unit's command and lay out its rows in main memory. False: it faulted. */
bool GemminiDevice::begin_memory(Slot &unit, MemoryPipe &pipe)
{
    const auto &stage = *additions_->memory;
    const auto &cmd = unit.q.command;
    const uint64_t rows = stage.rows.of(cmd), written = stage.reduces ? 1 : rows;
    const auto fits = [&](const UnitPort &port, uint64_t count) {
        if (port.memory == UnitPort::Dram)
            return port.start.of(cmd) <= UINT64_MAX - count * stage.dim * port.bytes();
        return port.start.of(cmd) + count <= (port.memory == UnitPort::Acc ? mem_.acc_rows() : mem_.spad_rows());
    };
    uint64_t named[2] = {};
    const auto names = [&](const CommandField &field) { named[field.reg - 1] |= field.mask(); };
    bool good = rows && fits(stage.write, written);
    for (const auto &port : stage.reads) {
        good &= fits(port, port.rows == UnitPort::Once ? 1 : rows);
        names(port.start);
    }
    for (const auto &field : stage.fields)
        names(field);
    names(stage.write.start);
    names(stage.rows);
    if (!good || (cmd.rs1 & ~named[0]) || (cmd.rs2 & ~named[1])) {
        fault(unit, bad_operands_.c_str());
        return false;
    }
    pipe.started = true;
    pipe.in.assign(stage.reads.size(), std::vector<int64_t>(stage.dim));
    pipe.held.assign(stage.reads.size(), false);
    pipe.state.assign(stage.state, 0);
    const auto place = [&](const UnitPort &port, uint64_t count) {
        const uint32_t bytes = stage.dim * port.bytes();
        unit.cur.rows.assign(count, std::vector<uint8_t>(bytes));
        split_rows(unit, port.start.of(cmd), bytes);
    };
    for (const auto &port : stage.reads)
        if (port.memory == UnitPort::Dram) {
            unit.cur.op = MemoryOp::Read;
            place(port, rows);
            pipe.arrivals.assign(rows, {stage.dim * port.bytes(), 0});
        }
    if (stage.write.memory == UnitPort::Dram) {
        unit.cur.op = MemoryOp::Write;
        place(stage.write, written);
        pipe.chunks.swap(unit.cur.to_submit);
    }
    return true;
}

/* After a fault, wait for what is on the way. True: nothing is. */
bool GemminiDevice::stop_memory(Slot &unit, MemoryPipe &pipe)
{
    pipe.pending.clear();
    unit.cur.to_submit.clear();
    dma_.drop_read(unit);
    if (!functional_active_)
        advance_memory_dma(unit, pipe);
    return pipe.puts.empty() && unit.cur.in_flight.empty() && !unit.cur.pending_returns;
}

/* One edge of a unit's requests: a row's Gets as MVIN sends them, or a beat of a Put. */
void GemminiDevice::advance_memory_dma(Slot &unit, MemoryPipe &pipe)
{
    if (dma_.reader().owner == &unit)
        issue_packet(unit);
    if (!unit.cur.to_submit.empty() && !dma_.reader().owner)
        dma_.begin_read(unit);
    if (pipe.puts.empty() || !dma_.put_ready(now(), pipe.puts.front(), &unit))
        return;
    const auto &c = pipe.puts.front();
    if (const auto id = submit_packet(unit.q, MemoryOp::Write, c, &unit.cur.rows[c.row])) {
        dma_.accept_put(now(), unit.q, c, *id);
        pipe.puts.pop_front();
    }
}

/* A unit on main memory has an event only while an edge can move it; a response wakes it. */
void GemminiDevice::pace_memory(Slot &unit, const MemoryPipe &pipe)
{
    const auto &stage = *additions_->memory;
    if (pipe.arrivals.empty() || !unit.cur.to_submit.empty())
        return;
    const Tick next = edge_after_cycles(1);
    std::optional<Tick> at;
    const auto consider = [&](Tick t) { at = std::min(at.value_or(std::max(next, t)), std::max(next, t)); };
    if (!unit.cur.faulted) {
        if (!pipe.pending.empty())
            consider(pipe.pending.front().ready);
        if (pipe.sent < pipe.arrivals.size()) {
            const auto &row = pipe.arrivals[pipe.sent];
            if (!row.left)
                consider(row.ready);
            for (unsigned i = 0; i < stage.reads.size(); ++i)
                if (stage.reads[i].memory != UnitPort::Dram && !pipe.held[i])
                    consider(next);
        }
    }
    if (at)
        unit.event = *at;
    else
        unit.phase = Phase::Memory;
}

void GemminiDevice::wake_memory(Slot &unit, Tick at)
{
    at = std::max(at, edge_after_cycles(0));
    if (unit.phase == Phase::Memory || at < unit.event) {
        unit.phase = Phase::Finish;
        unit.event = at;
    }
}

/* One step of a unit: the rows it keeps come first, one an edge; then a row of
 * each other port as the ports allow, and what is ready goes out. Backpressure
 * freezes the pipeline, including the last row's retirement tag. Functional mode
 * uses exactly the same reads, arithmetic, faults and writes without waits. */
bool GemminiDevice::memory_step(Slot &unit, MemoryPipe &pipe)
{
    const auto &stage = *additions_->memory;
    const auto &cmd = unit.q.command;
    const uint64_t rows = stage.rows.of(cmd);
    const bool timed = !functional_active_;
    if (timed)
        unit.event = edge_after_cycles(1);
    if (!pipe.started && !begin_memory(unit, pipe))
        return true;
    if (unit.cur.faulted)
        return stop_memory(unit, pipe);
    if (timed)
        advance_memory_dma(unit, pipe);
    const auto fetch = [&](unsigned i, uint64_t offset) {
        const auto &port = stage.reads[i];
        if (port.memory == UnitPort::Dram) {
            if (timed && (pipe.arrivals[offset].left || pipe.arrivals[offset].ready > now()))
                return;
            const auto *bytes = unit.cur.rows[offset].data();
            for (uint32_t j = 0; j < stage.dim; ++j) {
                uint32_t word = 0;
                std::memcpy(&word, bytes + j * port.bytes(), port.bytes());
                pipe.in[i][j] = port.element == UnitPort::I8 ? int64_t(int8_t(word)) :
                                port.element == UnitPort::I32 ? int64_t(int32_t(word)) : int64_t(word);
            }
            pipe.held[i] = true;
            return;
        }
        const uint64_t row = port.start.of(cmd) + offset;
        const bool acc = port.memory == UnitPort::Acc;
        if (timed && !(acc ? local_ports_.read_acc(now(), row) : local_ports_.read_spad(now(), row)))
            return;
        if (acc)
            mem_.read_acc(row, pipe.in[i].data());
        else
            mem_.read_spad(row, pipe.in[i].data());
        pipe.held[i] = true;
    };
    for (unsigned i = 0; i < stage.reads.size(); ++i) {
        if (stage.reads[i].rows != UnitPort::Once || pipe.held[i])
            continue;
        fetch(i, 0);
        if (pipe.held[i] && stage.reads[i].finite)
            for (auto &bits : pipe.in[i]) {
                bits = uint32_t(bits);
                if ((bits & 0x7f800000) == 0x7f800000) {
                    fault(unit, not_finite_.c_str());
                    return stop_memory(unit, pipe);
                }
            }
        return false;
    }
    if (!pipe.pending.empty() && pipe.pending.front().ready <= now()) {
        const auto &head = pipe.pending.front();
        const auto &row = head.row;
        const bool acc = stage.write.memory == UnitPort::Acc, dram = stage.write.memory == UnitPort::Dram;
        if (dram && timed && !pipe.puts.empty())
            return false;
        if (timed && !dram && !(acc ? local_ports_.write_acc(now(), row.destination, row.accumulate)
                           : local_ports_.write_spad(now(), row.destination)))
            return false;
        if (dram) {
            auto &bytes = unit.cur.rows[row.destination];
            for (uint32_t j = 0; j < stage.dim; ++j) {
                const uint32_t word = uint32_t(row.payload[j]);
                std::memcpy(bytes.data() + j * stage.write.bytes(), &word, stage.write.bytes());
            }
            while (timed && !pipe.chunks.empty() && pipe.chunks.front().row == row.destination) {
                pipe.puts.push_back(pipe.chunks.front());
                pipe.chunks.pop_front();
            }
        } else if (acc)
            mem_.write_acc(row.destination, row.payload.data(), stage.dim, row.accumulate);
        else
            mem_.write_spad(row.destination, row.payload.data(), stage.dim);
        if (timed)
            trace(UnitSpan{additions_->descriptors.at(stage.funct).unit, head.start, now(),
                           cmd.command_id, row.parent_id});
        const auto completion = row.completion_tag;
        pipe.pending.pop_front();
        if (completion) {
            if (dram && !timed)
                unit.cur.to_submit.swap(pipe.chunks);
            pipe.last_put = dram && timed;
            return !pipe.last_put;
        }
    }
    if (pipe.last_put && pipe.puts.empty())
        return true;
    if (pipe.sent == rows) {
        if (timed && !pipe.pending.empty())
            unit.event = std::max(unit.event, pipe.pending.front().ready);
        return false;
    }
    bool ready = true;
    for (unsigned i = 0; i < stage.reads.size(); ++i) {
        if (!pipe.held[i])
            fetch(i, pipe.sent);
        ready &= pipe.held[i];
    }
    if (!ready)
        return false;
    const int64_t *in[2] = {};
    for (unsigned i = 0; i < stage.reads.size(); ++i) {
        in[i] = pipe.in[i].data();
        pipe.held[i] = stage.reads[i].rows == UnitPort::Once;
    }
    std::vector<uint64_t> fields;
    for (const auto &field : stage.fields)
        fields.push_back(field.of(cmd));
    runtime::Transaction row;
    row.payload.assign(stage.dim, 0);
    const uint32_t index = pipe.sent++;
    row.last = pipe.sent == rows;
    if (const char *reason = stage.apply({in, row.payload.data(), pipe.state.data(), fields.data(), index, row.last})) {
        fault(unit, reason);
        return stop_memory(unit, pipe);
    }
    if (stage.reduces && !row.last)
        return false;
    row.lane_mask.assign(stage.dim, true);
    /* In main memory, the row's place in the command. */
    row.destination = (stage.write.memory == UnitPort::Dram ? 0 : stage.write.start.of(cmd)) + (stage.reduces ? 0 : index);
    row.accumulate = stage.write.accumulate;
    row.sequence = unit.seq;
    row.parent_id = unit.q.parent;
    if (row.last)
        row.completion_tag = unit.seq;
    pipe.pending.push_back({std::move(row), now(), timed ? edge_after_cycles(stage.latency) : now()});
    return false;
}

void GemminiDevice::finish_unit(Slot &unit)
{
    const Queued   q   = unit.q;
    const uint64_t seq = unit.seq;
    const Work before = work_now();
    auto *out = unit.queue == Queue::Execute && !writebacks_.empty() ? &writebacks_[selected_unit_] : nullptr;
    if (unit.queue == Queue::Memory) {
        auto &pipe = pipe_of(unit);
        if (!memory_step(unit, pipe)) {
            pace_memory(unit, pipe);
            credit(q, &*rs_.find(seq), work_now() - before);
            return;
        }
        pipe = MemoryPipe{};
    } else if (!out)
        apply_command(unit);
    else if (!finish_staged(unit, *out, before))
        return;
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

    if (queue == Queue::Execute) {
        execute_.finish(command_spec(q.funct).kind, seq, faulted,
                        out ? out->os_delayed : execute_.os_delayed(),
                        [this](uint64_t id) { complete(id); });
    } else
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
    if (!split_rows(unit, base, stride, tile_cols, image_cols))
        return false;
    if (!functional_active_)
        dma_edge(unit);
    return true;
}

bool GemminiDevice::split_rows(Slot &unit, uint64_t base, uint64_t stride, uint32_t tile_cols, uint32_t image_cols)
{
    const uint32_t rows = unit.cur.broadcast ? 1 : uint32_t(unit.cur.rows.size());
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
    const auto &reader = dma_.reader();
    auto count = [&](unsigned e) { activity_[e].total += timing_.clock.period; };
    if (read && reader.owner == &unit) {
        count(18);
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
        const int acc_bank = local_read && x.from_acc ? int(local_ports_.acc_banks().of(source_row)) : -1;
        const int sp_bank = local_read && !x.from_acc ? int(local_ports_.spad_bank(source_row)) : -1;
        const StoreRead request{acc_bank, sp_bank, source_row};
        const bool store_ready = !read &&
            !local_ports_.store_read_blocked(now(), request, store_.occupancy(request));
        const bool sending = x.row_state == RowState::Sending;
        if (sending)
            count(read ? 9 : 12);
        if (x.row_state == RowState::WaitFirst)
            count(read ? 8 : 11);
        if (x.requests_sent == x.requests_total) {
            x.row_state = RowState::Done;   /* single request: one sending_rows tail */
        } else if (read ? (!reader.owner || x.zero_fill) : store_ready) {
            const bool last_block = ++x.requests_sent % x.requests_per_row == 0;
            if (!read) {
                if (!pipes_.empty())
                    local_ports_.store_granted(now(), request);
                store_.enqueue(unit, now(), acc_bank, sp_bank, last_block);
            } else if (last_block && !x.zero_fill) {
                dma_.begin_read(unit);
            } else if (x.zero_fill) {
                // ZeroWriter.scala:52-64 emits one block per fire; no Get.
                x.local_done = local_ports_.reserve_dma_writes(now(),
                    {x, edge_after_cycles(2), blocks_for(x.dst.cols, config_.dim), x.requests_sent - 1, 0});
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
    unit.pace_wait = x.row_state != RowState::Done || (read && reader.owner == &unit);
    if (unit.pace_wait)
        unit.event = edge_after_cycles(1);
    finish_dma_if_ready(unit);
}

void GemminiDevice::finish_dma_if_ready(Slot &unit)
{
    if (unit.queue == Queue::Memory) {
        if (unit.cur.faulted)
            wake_memory(unit, edge_after_cycles(1));
        return;
    }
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
