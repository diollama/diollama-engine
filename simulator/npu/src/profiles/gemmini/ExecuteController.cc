#include "npu/profiles/gemmini/ExecuteController.h"
#include "npu/FloatFormat.h"
#include "npu/profiles/gemmini/BitFields.h"
#include "npu/profiles/gemmini/DatapathHelpers.h"

#include <algorithm>
#include <iterator>
#include <utility>

namespace diollama::npu::gemmini
{

using isa::MatrixOperand;

void ExecuteController::start_preload(Slot &unit) const
{
    const auto &q = unit.q;
    const FootprintContext ctx{config_, mem_, layout_};
    auto b = ctx.mesh_operand(q.command.rs1);
    // A PRELOAD not consumed by the preceding mul_pre needs a mesh
    // pass of its own (ExecuteController.scala:584-596,285-301).
    const bool short_pass = exec_.weight_stationary && b.address.garbage &&
                            !exec_.a_transpose && !exec_.b_transpose;
    const auto rows = covered_preload_ == unit.seq ? 0 :
                      short_pass ? std::min(min_rows_, config_.dim) : config_.dim;
    auto a = ctx.mesh_operand(UINT32_MAX), bt = a;
    // At PRELOAD start even an unissued EX command is visible.
    const auto m = std::find_if(rs_.begin(), rs_.end(), [&](const Entry &e) {
        return e.queue == Queue::Execute && e.seq > unit.seq;
    });
    if (m != rs_.end() && command_spec(m->q.funct).kind == CommandKind::Compute) {
        if (exec_.weight_stationary ? exec_.a_transpose : !exec_.a_transpose)
            a = ctx.mesh_operand(m->q.command.rs1);
        if (!exec_.weight_stationary && exec_.b_transpose)
            bt = ctx.mesh_operand(m->q.command.rs2);
    }
    if (exec_.a_transpose) std::swap(a.rows, a.cols);
    if (exec_.b_transpose && exec_.weight_stationary) std::swap(b.rows, b.cols);
    if (exec_.b_transpose && !exec_.weight_stationary) std::swap(bt.rows, bt.cols);
    unit.cur.mesh[0].tile = a;
    unit.cur.mesh[1].tile = bt;
    unit.cur.mesh[2].tile = b;
    unit.cur.mesh_rows = rows;
}

void ExecuteController::start_compute(Slot &unit)
{
    const auto &q = unit.q;
    const FootprintContext ctx{config_, mem_, layout_};
    auto a = ctx.mesh_operand(q.command.rs1), b = ctx.mesh_operand(q.command.rs2);
    const Entry *next = nullptr;
    // Scan the controller's queue, not intervening LD/ST commands.
    // A command still behind an RS hazard is not visible to EX.
    const Entry *following = nullptr, *following_compute = nullptr;
    for (const Entry &e : rs_) {
        if (e.seq <= unit.seq || e.queue != Queue::Execute)
            continue;
        if (!e.issued)
            break;
        if (!following && command_spec(e.q.funct).kind == CommandKind::Preload) {
            following = &e;
            continue;
        }
        if (following && command_spec(e.q.funct).kind == CommandKind::Compute) {
            next = following;
            following_compute = &e;
        }
        break;
    }
    auto d = ctx.mesh_operand(next ? next->q.command.rs1 : UINT32_MAX);
    if (next) {
        // EX:220-228: don't fuse through a pending destination alias.
        for (const Entry &e : rs_) {
            if (e.seq >= unit.seq || command_spec(e.q.funct).kind != CommandKind::Preload)
                continue;
            auto tag = ctx.mesh_operand(e.q.command.rs2).address;
            auto aliases = [&](const MatrixOperand &m) {
                return !tag.garbage && !m.address.garbage && tag.is_acc == m.address.is_acc &&
                       tag.row == m.address.row;
            };
            if (aliases(d) || aliases(ctx.mesh_operand(following_compute->q.command.rs1)) ||
                aliases(ctx.mesh_operand(following_compute->q.command.rs2))) {
                next = nullptr;
                d = ctx.mesh_operand(UINT32_MAX);
                break;
            }
        }
    }
    covered_preload_ = next ? next->seq : 0;
    // ExecuteController.scala:123-132,599-620. The transposer input
    // belongs to the following multiply on mul_pre; on single_mul it
    // is disabled (the current tile is already in the transposer).
    if (exec_.weight_stationary ? exec_.a_transpose : !exec_.a_transpose)
        a = ctx.mesh_operand(next ? following_compute->q.command.rs1 : UINT32_MAX);
    if (!exec_.weight_stationary && exec_.b_transpose)
        b = ctx.mesh_operand(next ? following_compute->q.command.rs2 : UINT32_MAX);
    const uint32_t rows = !exec_.weight_stationary || !d.address.garbage ||
        exec_.a_transpose || exec_.b_transpose ? config_.dim :
        std::max({uint32_t(a.address.garbage ? 1 : a.rows),
                  uint32_t(b.address.garbage ? 1 : b.rows),
                  std::min(min_rows_, config_.dim)});
    if (exec_.a_transpose) std::swap(a.rows, a.cols);
    if (exec_.b_transpose && exec_.weight_stationary) std::swap(d.rows, d.cols);
    if (exec_.b_transpose && !exec_.weight_stationary) std::swap(b.rows, b.cols);
    unit.cur.mesh[0].tile = a;
    unit.cur.mesh[1].tile = b;
    unit.cur.mesh[2].tile = d;
    unit.cur.mesh_rows = rows;
}

bool ExecuteController::mesh_edge(Current &x, Tick now, LocalPorts &ports)
{
    std::array<bool, 3> held{};
    for (unsigned i = 0; i < 3; ++i) {
        while (!waiting_[i].empty() && waiting_[i].front() <= now)
            waiting_[i].pop_front();
        inputs_[i].each(input_stages(i, x.mesh[i].tile), [&](const RowStage &stage, unsigned) {
            held[i] = held[i] || (stage.queue && waiting_[i].size() >= stage.queue);
        });
    }
    const auto fire = ports.mesh_grants(now,
        {x.mesh, x.mesh_rows, config_.dim, config_.spad_banks, exec_.a_stride, held});
    bool done = true;
    for (unsigned i = 0; i < 3; ++i) {
        x.mesh[i].sent += fire[i];
        done &= x.mesh[i].sent == x.mesh_rows;
    }
    return done;
}

void ExecuteController::configure(const RawCommand &cmd, const Fault &fault)
{
    const FootprintContext ctx{config_, mem_, layout_};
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
    exec_.a_stride = ctx.narrow_local_stride(f.a_stride);
    exec_.c_stride = ctx.narrow_local_stride(f.c_stride);
    if (!f.set_only_strides) {
        exec_.weight_stationary = ctx.configured_ws(f.weight_stationary);
        if (exec_.weight_stationary != f.weight_stationary)
            ++ignored_dataflow_requests_;
        exec_.a_transpose = f.a_transpose;
        exec_.b_transpose = f.b_transpose;
        exec_.shift = f.in_shift & ((1u << log2_up(config_.accumulator_bits)) - 1);
        exec_.activation = f.activation;
        exec_.scale_bits = f.acc_scale_bits;
        exec_.pe_setting = pe_ ? isa::get<uint32_t>(cmd.rs1, isa::EX_SETTING) : 0;
        if (exec_.weight_stationary)
            flush_flip_ = false;
    }
    exec_.valid = exec_.valid || !f.set_only_strides;
}

/* ---- PRELOAD / COMPUTE ----------------------------------------------------- */

StageChain::Taken ExecuteController::input_stages(unsigned port, const MatrixOperand &tile) const
{
    if (tile.address.is_acc || tile.address.garbage || !tile.rows || !tile.cols)
        return 0;
    return inputs_[port].taken(0, false, exec_.weight_stationary);
}

std::vector<uint32_t> ExecuteController::input_busy(unsigned port, const MatrixOperand &tile, uint32_t index)
{
    const auto taken = input_stages(port, tile);
    if (!taken || !timed_[port].by_value())
        return {};
    std::vector<int64_t> row(config_.dim);
    const uint32_t i = port == 2 ? tile.rows - 1 - index : index;
    mem_.read_spad((tile.address.row + uint64_t(i) * (port ? 1 : exec_.a_stride)) % mem_.spad_rows(), row.data(), LocalMemory::Cells);
    std::vector<uint32_t> busy;
    timed_[port].apply(taken, {row.data(), tile.cols, false, 0, 0, index}, &busy);
    return busy;
}

/* Command dimensions are logical. EX swaps the physical read dimensions
 * before zero-padding; the OS array consumes A down columns by default. */
bool ExecuteController::read_tile(const Fault &fault, MatrixOperand m, bool transpose, uint16_t stride, Tile &tile,
                                  unsigned port, bool inserted)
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
    const auto stages = inserted ? 0 : input_stages(port, m);
    std::vector<int64_t> row(dim);
    const bool ws = exec_.weight_stationary;
    const bool turned = transposer_ && (port == 0 ? exec_.a_transpose == ws : port == 1 ? !ws && exec_.b_transpose
                                                                                       : ws && exec_.b_transpose);
    /* Padding is zeros in front of the transposer, and passes it. */
    const auto through = [&](uint32_t i) {
        const char *reason = transposer_->apply({row.data(), nullptr, dim, 0, false});
        for (uint32_t j = 0; !reason && j < dim; ++j)
            tile[transpose ? j * dim + i : i * dim + j] = row[j];
        if (reason)
            fault(reason);
        return !reason;
    };
    for (uint32_t index = 0; index < m.rows; ++index) {
        // D feeds bottom first. Transform physical SPAD rows after deciding
        // the transpose, before scattering into the zero-padded PE tile.
        const uint32_t i = stages && port == 2 ? m.rows - 1 - index : index;
        const uint64_t address = m.address.row + uint64_t(i) * stride;
        if (m.address.is_acc) {
            /* EX always requests the small result, even with read_full set.
             * AccumulatorScale: activation, EX fp32 scale/RNE, input clip. */
            mem_.read_acc(address % mem_.acc_rows(), row.data(), int(port));
            if (scale_) {
                if (const char *reason = scale_->apply({row.data(), nullptr, dim, exec_.scale_bits,
                                                        exec_.activation == 1})) {
                    fault(reason);
                    return false;
                }
            } else if (config_.is_float())
                narrow_fp_acc(row, config_, exec_.activation, exec_.scale_bits);
            else {
                if (exec_.activation == 1)
                    for (auto &v : row)
                        v = std::max<int64_t>(0, v);
                scale_row(row, exec_.scale_bits, config_.input_bits);
            }
        } else {
            mem_.read_spad(address % mem_.spad_rows(), row.data(), int(port));
            if (const char *reason = inputs_[port].apply(stages, {row.data(), m.cols, false, 0, 0, index})) {
                fault(reason);
                return false;
            }
        }
        if (turned) {
            std::fill(row.begin() + m.cols, row.end(), 0);
            if (!through(i))
                return false;
            continue;
        }
        for (uint32_t j = 0; j < m.cols; ++j)
            tile[transpose ? j * dim + i : i * dim + j] = row[j];
    }
    for (uint32_t i = m.rows; turned && i < dim; ++i) {
        std::fill(row.begin(), row.end(), 0);
        if (!through(i))
            return false;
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

static uint64_t output_row(const MatrixOperand &c, bool ws, uint32_t rows, uint32_t counter, uint16_t stride)
{
    const uint64_t offset = uint64_t(counter) * stride;
    return c.address.row + (ws ? offset : rows - 1 - offset);
}

static bool repeated_acc(const MatrixOperand &c, uint32_t rows, uint16_t stride, uint32_t capacity)
{
    return c.address.is_acc && c.address.accumulate && c.rows > 1 && rows > 1 && stride % capacity == 0;
}

void ExecuteController::write_tile(const Fault &fault, const MatrixOperand &c, const Tile &tile,
                                   uint32_t rows, uint32_t shift)
{
    if (c.address.garbage || !c.cols || !c.rows)
        return;
    if (tile.empty())
        return fault("mesh output depends on undefined PE contents");
    if (repeated_acc(c, rows, exec_.c_stride, mem_.acc_rows()))
        return fault("consecutive mesh rows accumulate to the same ACC address");
    std::vector<int64_t> row(c.cols);
    const auto own = !exec_.weight_stationary && pe_active() ? pe_->result : nullptr;
    for (uint32_t counter = 0; counter < rows; ++counter) {
        const uint32_t i = exec_.weight_stationary ? counter : rows - 1 - counter;
        if (i >= c.rows)
            continue;
        const uint64_t addr = output_row(c, exec_.weight_stationary, rows, counter, exec_.c_stride);
        if (own) {
            std::copy_n(tile.begin() + i * config_.dim, c.cols, row.begin());
            own(row.data(), c.cols, i, shift, exec_.pe_setting);
        }
        for (uint32_t j = 0; j < c.cols; ++j) {
            if (config_.is_float()) {
                const auto fmt = config_.output_type();
                uint32_t bits = tile[i * config_.dim + j];
                // OS has one type; Arithmetic.scala shifts by multiplying by 2^-shift.
                if (!exec_.weight_stationary)
                    bits = scale(fmt, bits, Precision::Fp32, (127u - shift) << 23);
                if (c.address.is_acc)
                    bits = to_format(config_.accumulator, fmt, bits);
                else {
                    bits = to_format(config_.precision, fmt, bits);
                    if (exec_.activation == 1)
                        bits = relu(config_.precision, bits);
                }
                row[j] = bits;
                continue;
            }
            const auto v = own ? row[j] : rounded_shift(tile[i * config_.dim + j], shift);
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

void ExecuteController::produce(const Fault &fault, Writeback *out,
                                const MatrixOperand &c, Tile &&tile, uint32_t rows, uint32_t shift)
{
    const auto stages = outputs_.taken(0, true, exec_.weight_stationary);
    if (!stages || !c.address.is_acc || c.address.garbage || !c.rows || !c.cols || tile.empty() ||
        repeated_acc(c, rows, exec_.c_stride, mem_.acc_rows()))
        return write_tile(fault, c, tile, rows, shift);

    for (uint32_t counter = 0, index = 0; counter < rows; ++counter) {
        const uint32_t i = exec_.weight_stationary ? counter : rows - 1 - counter;
        if (i >= c.rows)
            continue;   /* a masked row: it only takes its time */
        if (const char *reason = outputs_.apply(stages, {tile.data() + i * config_.dim, c.cols, true, 0, 0, index++}))
            return fault(reason);
    }
    if (out) {
        out->stages = stages;
        out->results.push_back({c, std::move(tile), rows, shift});
    } else // Functional execution has no timing queue.
        write_tile(fault, c, tile, rows, shift);
}

void ExecuteController::commit(Writeback &out, const Fault &fault)
{
    for (const auto &r : out.results)
        write_tile(fault, r.destination, r.tile, r.rows, r.shift);
    out.results.clear();
    out.pending = false;
}

void ExecuteController::do_preload(const Slot &unit, const Fault &fault, Writeback *out)
{
    const auto &cmd = unit.q.command;
    const FootprintContext ctx{config_, mem_, layout_};
    if (!exec_.valid)
        return fault("PRELOAD before CONFIG_EX");
    const auto d = ctx.mesh_operand(cmd.rs1);
    const auto c = ctx.mesh_operand(cmd.rs2);
    const bool ws = exec_.weight_stationary;
    if (!c.address.garbage && (c.rows > config_.dim || c.cols > config_.dim))
        return fault("mesh output larger than DIM");
    Tile next;
    if (!read_tile(fault, d, ws && exec_.b_transpose, 1, next, 2))
        return;

    /* Back-to-back PRELOADs are two single-preload passes, not a queue
     * of weights. The earlier tag identifies the NEXT pass in WS and
     * the pass after that in OS (MeshWithDelays.scala:218-235). */
    if (preload_ && ws && !preload_->address.garbage) {
        if (exec_.a_transpose) {
            /* The transposer prefetched this command's rs1 as the A operand. */
            Tile a;
            if (!read_tile(fault, d, true, exec_.a_stride, a, 0))
                return;
            /* rows(A) x cols(A) x cols(B): A is rs1 read transposed. */
            if (!d.address.garbage && !held_.empty())
                macs_ += uint64_t(d.rows) * d.cols * held_cols_;
            if (preload_->cols && preload_->rows)
                produce(fault, out, *preload_,
                        mesh_product(a, held_, Tile(next.size(), 0), preload_->rows), config_.dim, 0);
        } else {
            produce(fault, out, *preload_, Tile(next.size(), 0), config_.dim, 0);
        }
    }
    if (!ws) {
        if (!fused_preload_) {
            if (flush_flip_) {
                held_.swap(incoming_);
                std::swap(held_cols_, incoming_cols_);
            }
            if (os_delayed_)
                produce(fault, out, *os_delayed_, std::move(incoming_), config_.dim,
                        flush_flip_ ? exec_.shift : 0);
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
const Entry *ExecuteController::overlapping_preload(const Slot &unit, const MatrixOperand &tag) const
{
    // At writeback the pair must be adjacent in the full RS. Compare
    // encoded local data, not the physical row used at COMPUTE start.
    auto p = std::find_if(rs_.begin(), rs_.end(), [&](const Entry &e) { return e.seq > unit.seq; });
    if (p == rs_.end() || command_spec(p->q.funct).kind != CommandKind::Preload)
        return nullptr;
    auto m = std::next(p);
    if (m == rs_.end() || command_spec(m->q.funct).kind != CommandKind::Compute)
        return nullptr;
    auto aliases = [&](uint64_t reg) {
        const auto src = isa::decode_matrix_operand(reg, layout_).address;
        return !tag.address.garbage && src.is_acc == tag.address.is_acc && src.data == tag.address.data;
    };
    return aliases(p->q.command.rs1) || aliases(m->q.command.rs1) || aliases(m->q.command.rs2) ?
        nullptr : &*p;
}

ExecuteController::Tile ExecuteController::mesh_product(const Tile &given_a, const Tile &given_b, const Tile &given_d,
                                                uint32_t output_rows) const
{
    /* Arithmetic.scala mac: both factors come to the type of the sum first, and what the sums start from is of it. */
    const auto type = config_.output_type();
    Tile typed[3];
    const auto summed = [&](const Tile &from, Tile &to) -> const Tile & {
        if (type == config_.precision)
            return from;
        to.resize(from.size());
        std::transform(from.begin(), from.end(), to.begin(),
                       [&](int64_t v) { return to_format(type, config_.precision, uint32_t(v)); });
        return to;
    };
    const Tile &a = summed(given_a, typed[0]), &b = summed(given_b, typed[1]), &d = summed(given_d, typed[2]);
    const uint32_t dim = config_.dim;
    if (d.empty())
        return {};   /* adding to an uninitialized PE does not initialize it */
    if (pe_active()) {
        if (a.empty() || b.empty()) {
            /* Garbage in: defined only where the operation gives one result whatever it holds,
             * as the base's product with zeros does. Try the ends of the input type and zero. */
            Tile known;
            const int64_t most = (int64_t(1) << (config_.input_bits - 1)) - 1;
            for (const int64_t guess : {int64_t(0), -most - 1, most}) {
                const Tile any(std::size_t(dim) * dim, guess);
                Tile found = mesh_product(given_a.empty() ? any : given_a, given_b.empty() ? any : given_b, given_d, output_rows);
                if (!known.empty() && found != known)
                    return {};
                known = std::move(found);
            }
            return known;
        }
        Tile result(d.begin(), d.begin() + std::size_t(output_rows) * dim);
        const uint32_t chains = exec_.weight_stationary ? pe_->chains : 1;
        Tile others(std::size_t(chains - 1) * dim);
        for (uint32_t i = 0; i < output_rows; ++i) {
            int64_t *first = result.data() + i * dim;
            std::fill(others.begin(), others.end(), 0);
            for (uint32_t k = 0; k < dim; ++k) {
                int64_t *partial = k % chains ? others.data() + (k % chains - 1) * dim : first;
                pe_->apply({a[i * dim + k], b.data() + k * dim, partial, dim, exec_.pe_setting,
                            exec_.weight_stationary, exec_.weight_stationary ? k : i});   /* OS: the sum stays in its row */
                /* An FP operation gives the encoding the register behind it holds. */
                for (uint32_t j = 0; !config_.is_float() && j < dim; ++j)
                    partial[j] = wrap_signed(partial[j], config_.array_output_bits);
            }
            for (std::size_t at = 0; at < others.size(); ++at)
                first[at % dim] = wrap_signed(first[at % dim] + others[at], config_.array_output_bits);
        }
        return result;
    }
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
                    p = mac(type, p, a[i * dim + k], b[k * dim + j]);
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

void ExecuteController::do_compute(const Slot &unit, bool flip, const Fault &fault, Writeback *out)
{
    const auto &cmd = unit.q.command;
    const FootprintContext ctx{config_, mem_, layout_};
    if (!exec_.valid)
        return fault("COMPUTE before CONFIG_EX");
    const auto a = ctx.mesh_operand(cmd.rs1);
    const auto b = ctx.mesh_operand(cmd.rs2);
    const bool ws = exec_.weight_stationary;
    const auto tag = preload_;
    preload_.reset();

    Tile av, bv;
    const bool zero_a = !tag && (ws ? exec_.a_transpose : !exec_.a_transpose);
    const bool zero_b = !tag && !ws && exec_.b_transpose;
    if (!read_tile(fault, a, exec_.a_transpose, exec_.a_stride, av, 0, zero_a) ||
        !read_tile(fault, b, !ws && exec_.b_transpose, 1, bv, 1, zero_b))
        return;
    /* A single multiply cannot feed an operand through the transposer
     * in the same pass. Without a preload the previous single multiply
     * fed zeros to that input (ExecuteController.scala:895-898). */
    if (zero_a)
        std::fill(av.begin(), av.end(), 0);
    else if (a.address.garbage && a.rows && a.cols)
        av.clear();  /* dataA has no accumulate_zeros mux (EX:832-838) */
    if (zero_b)
        std::fill(bv.begin(), bv.end(), 0);
    /* Useful MACs: rows(A) x K x N, K = cols(A), N = the B operand's
     * columns (WS: the weight tile its PRELOAD loaded; OS: rs2). None
     * when an input is garbage or zero-filled; padding never counts. */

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
        produce(fault, out, *os_delayed_, std::move(incoming_), config_.dim, flip ? exec_.shift : 0);
        os_delayed_.reset();
    }
    /* No D read in a standalone multiply. A following preload replaces
     * this bank; don't expose stale weights on an unpaired flip. */
    incoming_.clear();
    incoming_cols_ = 0;
    const uint32_t dim = config_.dim;
    const Entry *next = tag ? overlapping_preload(unit, *tag) : nullptr;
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
            produce(fault, out, *tag,
                    mesh_product(av, held_, bv, std::min<uint32_t>(rows, tag->rows)), rows, 0);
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
            produce(fault, out, *tag, std::move(incoming_), dim, exec_.shift);
            incoming_.clear();
        }
    }
}

} /* namespace diollama::npu::gemmini */
