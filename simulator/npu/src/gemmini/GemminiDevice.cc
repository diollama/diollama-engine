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
    if (timing.command_queue_depth == 0 || timing.dma_requests_in_flight == 0)
        throw std::invalid_argument("GemminiTiming queue sizes must be positive");
}

/* ---- Device hooks -------------------------------------------------------- */

Accept GemminiDevice::accept(const RawCommand &command)
{
    if (queue_.size() >= timing_.command_queue_depth)
        return Accept::Stall;

    const auto decoded = isa::decode_command(command, Architecture::Gemmini);
    if (decoded.status != DecodeStatus::Ok) {
        raise_fault(command.command_id, decode_reason(decoded.status));
        return Accept::Accepted;           /* dropped: no hardware reaction modeled */
    }

    queue_.push_back({command, decoded.funct});
    trace_command(queue_.back(), Stage::Accepted);
    if (phase_ == Phase::Idle) {
        phase_ = Phase::Start;
        event_ = edge_after_cycles(0);
    }
    return Accept::Accepted;
}

std::optional<Tick> GemminiDevice::next_event() const
{
    if (phase_ == Phase::Start || phase_ == Phase::Finish)
        return event_;
    return std::nullopt;                   /* Idle, or waiting for DMA */
}

void GemminiDevice::process_event()
{
    if (phase_ == Phase::Start)
        start_front();
    else
        finish_front();
}

/* Drain every DMA response; when the last one is in, finish the command. */
void GemminiDevice::memory_responded()
{
    while (auto response = memory_port().poll_response()) {
        const auto it = current_.in_flight.find(response->id);
        if (it == current_.in_flight.end())
            throw std::logic_error("GemminiDevice: response for unknown request");

        const Chunk chunk = it->second;
        current_.in_flight.erase(it);
        --current_.remaining;
        trace(MemoryEvent{0, response->id, queue_.front().command.command_id,
                          current_.op, chunk.address, chunk.size, true});

        if (response->status != MemoryStatus::Ok) {
            if (!current_.faulted)
                fault("DMA request failed");
            continue;
        }
        if (current_.op == MemoryOp::Read)
            std::copy(response->data.begin(), response->data.end(),
                      current_.rows[chunk.row].begin() + chunk.offset);
    }

    submit_chunks();
    if (current_.remaining > 0)
        return;

    if (!current_.faulted && current_.op == MemoryOp::Read)
        apply_mvin();
    schedule_finish(0);
}

/* ---- command lifecycle ----------------------------------------------------- */

void GemminiDevice::schedule_finish(uint64_t cycles)
{
    phase_ = Phase::Finish;
    event_ = edge_after_cycles(cycles);
}

void GemminiDevice::fault(const char *reason)
{
    current_.faulted = true;
    raise_fault(queue_.front().command.command_id, reason);
}

/* Fault while starting a command: it retires at once with no effect. */
void GemminiDevice::reject(const char *reason)
{
    fault(reason);
    schedule_finish(0);
}

void GemminiDevice::start_front()
{
    current_ = Current{};
    const Queued &q = queue_.front();
    trace_command(q, Stage::Issued);

    switch (q.funct) {
    case Funct::Mvin:  start_mvin(q.command, load_[0]); return;
    case Funct::Mvin2: start_mvin(q.command, load_[1]); return;
    case Funct::Mvin3: start_mvin(q.command, load_[2]); return;
    case Funct::Mvout: start_mvout(q.command);          return;

    case Funct::Config:
        schedule_finish(timing_.config_cycles);
        return;
    case Funct::Preload: {
        const auto b = isa::decode_matrix_operand(q.command.rs1, layout_);
        schedule_finish(uint64_t(timing_.preload_cycles_per_row) *
                        (b.address.garbage ? 0 : b.rows));
        return;
    }
    case Funct::ComputePreloaded:
    case Funct::ComputeAccumulate: {
        const auto a = isa::decode_matrix_operand(q.command.rs1, layout_);
        schedule_finish(timing_.compute_fixed_cycles +
                        uint64_t(timing_.compute_cycles_per_row) * a.rows);
        return;
    }
    case Funct::Flush:
        schedule_finish(0);
        return;
    default:
        reject("command not modeled yet");
        return;
    }
}

void GemminiDevice::trace_command(const Queued &q, Stage stage) const
{
    const TraceId id = trace_id(q.funct);
    trace(CommandEvent{0, q.command.command_id, q.command.hart_id, id.name,
                       id.unit, stage, stage == Stage::Retired && current_.faulted});
}

void GemminiDevice::finish_front()
{
    const Queued q = queue_.front();

    if (!current_.faulted) {
        switch (q.funct) {
        case Funct::Config:            do_config(q.command);         break;
        case Funct::Preload:           do_preload(q.command);        break;
        case Funct::ComputePreloaded:  do_compute(q.command, true);  break;
        case Funct::ComputeAccumulate: do_compute(q.command, false); break;
        default:                       break;   /* effect already applied */
        }
    }

    trace_command(q, Stage::Retired);
    queue_.pop_front();
    unstall();

    if (queue_.empty()) {
        phase_ = Phase::Idle;
        return;
    }
    phase_ = Phase::Start;
    event_ = edge_after_cycles(0);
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
 * plan_transfer - split current_.rows into DMA requests.
 * Row r lives at @base + r * @stride; each request is at most dma_max_bytes.
 */
bool GemminiDevice::plan_transfer(MemoryOp op, uint64_t base, uint64_t stride)
{
    current_.op = op;
    for (uint32_t r = 0; r < current_.rows.size(); ++r) {
        const auto bytes = uint32_t(current_.rows[r].size());

        /* The whole row, last byte included, must sit below 2^64. */
        uint64_t row_base;
        if (__builtin_mul_overflow(uint64_t(r), stride, &row_base) ||
            __builtin_add_overflow(row_base, base, &row_base) ||
            bytes - 1 > UINT64_MAX - row_base) {
            current_.to_submit.clear();
            return false;
        }

        for (uint32_t off = 0; off < bytes; off += config_.dma_max_bytes) {
            const uint32_t size = std::min(config_.dma_max_bytes, bytes - off);
            current_.to_submit.push_back({row_base + off, r, off, size});
        }
    }
    current_.remaining = current_.to_submit.size();
    submit_chunks();
    return true;
}

/* Submit as many planned requests as the MemoryPort accepts right now. */
void GemminiDevice::submit_chunks()
{
    while (!current_.to_submit.empty()) {
        const Chunk &c = current_.to_submit.front();

        MemoryRequest request{current_.op, c.address, c.size, {}};
        request.command_id = queue_.front().command.command_id;
        request.hart_id    = queue_.front().command.hart_id;
        if (current_.op == MemoryOp::Write) {
            const auto &row = current_.rows[c.row];
            request.data.assign(row.begin() + c.offset, row.begin() + c.offset + c.size);
        }

        const auto id = memory_port().try_submit(request);
        if (!id)
            return;                            /* port full: resume on a response */
        current_.in_flight.emplace(*id, c);
        trace(MemoryEvent{0, *id, request.command_id, current_.op, c.address, c.size, false});
        current_.to_submit.pop_front();
    }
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

    current_.dst          = dst;
    current_.elem_bits    = elem_bits;
    current_.block_stride = ld.block_stride;
    current_.rows.assign(dst.rows, std::vector<uint8_t>(packed_bytes(dst.cols, elem_bits), 0));

    if (cmd.rs1 == 0) {                        /* zero-fill: no memory access */
        apply_mvin();
        return schedule_finish(0);
    }

    if (!plan_transfer(MemoryOp::Read, cmd.rs1, ld.stride))
        return reject("MVIN DRAM range wraps past 2^64");
    phase_ = Phase::Memory;
}

/* Write the staged MVIN rows into SPAD/ACC, block by block. */
void GemminiDevice::apply_mvin()
{
    const MatrixOperand &dst  = current_.dst;
    const uint32_t       dim  = config_.dim;
    std::vector<int64_t> elems(dst.cols);

    for (uint32_t r = 0; r < dst.rows; ++r) {
        unpack_elements(current_.rows[r].data(), elems.data(), dst.cols, current_.elem_bits);

        for (uint32_t b = 0; b * dim < dst.cols; ++b) {
            const uint32_t count = std::min(dim, uint32_t(dst.cols) - b * dim);
            const uint64_t row   = dst.address.row + uint64_t(b) * current_.block_stride + r;
            const int64_t *src   = elems.data() + b * dim;

            if (dst.address.is_acc)
                mem_.write_acc(row, src, count, dst.address.accumulate);
            else
                mem_.write_spad(row, src, count);
        }
    }
}

/*
 * MVOUT rs1 = DRAM address, rs2 = T(local, cols, rows); one block (cols <= DIM).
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
    if (src.cols > config_.dim)
        return reject("multi-block MVOUT not modeled yet");

    const bool     from_acc  = src.address.is_acc;
    const bool     full      = from_acc && src.address.read_full;
    const uint64_t available = from_acc ? mem_.acc_rows() : mem_.spad_rows();

    if (!fits(src, 1, available))
        return reject("MVOUT shape or range outside local memory");
    if (from_acc && !full && store_.activation > 1)
        return reject("MVOUT activation other than none/ReLU not modeled");

    /* Float acc_scale_t (gemmini_params.h ACC_SCALE): round half to even of
     * float(acc) * scale. A CONFIG_ST that never set a scale means 1.0. */
    const uint32_t scale_bits = store_.acc_scale_bits.value_or(FP32_ONE);
    float scale;
    std::memcpy(&scale, &scale_bits, sizeof scale);

    const uint32_t elem_bits = full ? config_.accumulator_bits : config_.input_bits;
    std::vector<int64_t> values(config_.dim);

    current_.rows.assign(src.rows, std::vector<uint8_t>(packed_bytes(src.cols, elem_bits), 0));
    for (uint32_t r = 0; r < src.rows; ++r) {
        const uint64_t row = src.address.row + r;

        if (!from_acc) {
            mem_.read_spad(row, values.data());
        } else {
            mem_.read_acc(row, values.data());
            if (!full)
                for (auto &v : values) {
                    if (scale_bits != FP32_ONE)
                        v = int64_t(std::nearbyint(float(v) * scale));
                    if (store_.activation == 1)
                        v = std::max<int64_t>(v, 0);
                    v = saturate_signed(v, config_.input_bits);
                }
        }
        pack_elements(current_.rows[r].data(), values.data(), src.cols, elem_bits);
    }

    if (!plan_transfer(MemoryOp::Write, cmd.rs1, store_.stride))
        return reject("MVOUT DRAM range wraps past 2^64");
    phase_ = Phase::Memory;
}

/* ---- CONFIG ----------------------------------------------------------------- */

void GemminiDevice::do_config(const RawCommand &cmd)
{
    switch (isa::decode_config_kind(cmd.rs1)) {
    case ConfigKind::Execute: {
        const auto f = isa::decode_config_ex(cmd.rs1, cmd.rs2);
        if (f.a_transpose || f.b_transpose)
            return fault("transposed operands not modeled yet");
        exec_.a_stride = f.a_stride;
        exec_.c_stride = f.c_stride;
        if (!f.set_only_strides)
            exec_.weight_stationary = f.weight_stationary;
        exec_.valid = true;
        return;
    }
    case ConfigKind::Load: {
        const auto f = isa::decode_config_ld(cmd.rs1, cmd.rs2);
        if (f.state_id > 2)
            return fault("CONFIG_LD state id 3 does not exist");
        if (f.scale_bits != FP32_ONE)
            return fault("MVIN scale other than 1.0 not modeled yet");
        if (f.pixel_repeats > 1)
            return fault("pixel repeats need first-layer support");
        /* RTL keeps block_stride_bits = min(16, max(log2Up ACC rows,
         * log2Up SPAD rows)) bits (GemminiConfigs.scala:166); 14 on D16. */
        const uint32_t bits = std::min<uint32_t>(
            16, std::max(log2_up(mem_.acc_rows()), log2_up(mem_.spad_rows())));
        const auto block_stride = uint16_t(f.block_stride & ((1u << bits) - 1));
        load_[f.state_id] = {true, f.shrink, block_stride, f.dram_stride_bytes};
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
        if (b.cols > dim || !fits(b, 1, mem_.spad_rows()))
            return fault("PRELOAD weights outside SPAD");

        p.weights.assign(std::size_t(dim) * dim, 0);   /* rows/cols past B stay 0 */
        std::vector<int64_t> row(dim);
        for (uint32_t k = 0; k < b.rows; ++k) {
            mem_.read_spad(b.address.row + k, row.data());
            std::copy_n(row.begin(), b.cols, p.weights.begin() + std::size_t(k) * dim);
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
    if (a.cols > dim || !fits(a, exec_.a_stride, mem_.spad_rows()))
        return fault("COMPUTE A operand outside SPAD");
    if (p.c.address.garbage)
        return;                                /* result discarded */

    std::vector<int64_t> a_row(dim), d_row(dim), out(dim);
    const uint32_t rows = std::min(a.rows, p.c.rows);

    for (uint32_t i = 0; i < rows; ++i) {
        mem_.read_spad(a.address.row + uint64_t(i) * exec_.a_stride, a_row.data());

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
                sum += uint64_t(a_row[k]) * uint64_t(weights_[std::size_t(k) * dim + j]);
            out[j] = wrap_signed(int64_t(sum), config_.array_output_bits);
        }
        mem_.write_acc(p.c.address.row + uint64_t(i) * exec_.c_stride,
                       out.data(), p.c.cols, p.c.address.accumulate);
    }
}

} /* namespace socmulator::npu::gemmini */
