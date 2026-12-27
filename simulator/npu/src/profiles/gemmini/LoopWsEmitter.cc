#include "npu/profiles/gemmini/LoopWsEmitter.h"

#include <algorithm>
#include <vector>

namespace diollama::npu::gemmini
{

using isa::Funct;

void LoopWsEmitter::configure(WsRegister reg, const RawCommand &command)
{
    switch (reg) {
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
}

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
const char *LoopWsEmitter::expand_loop_ws(EmissionSink sink, const FootprintContext &ctx,
                                         uint64_t &ignored_activation_commands)
{
    constexpr uint8_t IGELU = 3;
    const auto f   = isa::decode_loop_ws(sink.parent.rs1, sink.parent.rs2);
    const auto &b  = loop_.bounds;

    /* Only LayerNorm/Softmax switch LoopMatmul from the ordinary store to
     * the normalization sequence. IGELU uses the ordinary store path. */
    if ((f.a_transpose && f.b_transpose) ||
        (f.activation > 1 && f.activation != IGELU))
        return "LOOP_WS dual transpose/normalization unsupported";

    const uint64_t dim  = ctx.config.dim;
    const uint64_t I = b.i, J = b.j, K = b.k;
    const uint64_t pad_i = b.pad_i, pad_j = b.pad_j, pad_k = b.pad_k;
    if (!I || !J || (!f.is_resadd && (!K || pad_k >= dim)) || pad_i >= dim || pad_j >= dim ||
        (f.is_resadd && I * J * dim > ctx.mem.acc_rows() / 2))
        return "LOOP_WS invalid bounds";
    if (f.activation == IGELU)
        ++ignored_activation_commands;

    const uint64_t half    = ctx.mem.spad_rows() / 2;
    const uint64_t slot    = loops_started_++ % 2;
    const uint64_t a_start = f.a_spad_id == 0 ? slot * half : (f.a_spad_id - 1) * half;
    const uint64_t b_half  = f.b_spad_id == 0 ? slot : f.b_spad_id - 1;
    const uint64_t b_end   = ((apart_ ? b_half ^ 1 : b_half) + 1) * half;
    if (!f.is_resadd &&
        (a_start >= ctx.mem.spad_rows() || b_end > ctx.mem.spad_rows() ||
         I * K * dim > half || K * J * dim > half ||
         (a_start + half == b_end && (I + J) * K * dim > half) ||
         I * J * dim > ctx.mem.acc_rows() / 2))
        return "LOOP_WS tile exceeds local memory";
    const uint64_t b_start = b_end - K * J * dim;
    const uint64_t c_start = c_partition_;
    if (loop_.c != 0)
        c_partition_ = (c_partition_ + ctx.mem.acc_rows() / 2) % ctx.mem.acc_rows();

    const uint64_t in_bytes  = ctx.config.input_bits / 8;
    const uint64_t acc_bytes = ctx.config.accumulator_bits / 8;
    const uint64_t blocks_in  = dma_max_blocks(ctx.config, ctx.config.input_bits);
    const uint64_t blocks_acc = dma_max_blocks(ctx.config, ctx.config.accumulator_bits);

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
    constexpr auto &ws = emission::loop_ws;
    auto rows_of = [&](uint64_t it, uint64_t max, uint64_t pad) {
        return dim - (it == max - 1 ? pad : 0);
    };

    /* LdD: j in blocks, i fastest. */
    if (loop_.d != 0) {
        const uint64_t step = std::min(J, f.low_d ? blocks_in : blocks_acc);
        for (uint64_t j = 0; j < J; j += step)
            for (uint64_t i = 0; i < I; ++i) {
                const uint64_t n    = std::min(step, J - j);
                const uint64_t cols = n * dim - (j + n >= J ? pad_j : 0);
                sink.emit(ws.site(Funct::Mvin3),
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
    const uint64_t resadd_base = slot * (ctx.mem.acc_rows() / 2);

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
        sink.emit(ws.site(Funct::Mvin), dram(loop_.a, (row * loop_.a_stride + cb) * dim * in_bytes),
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
        sink.emit(ws.site(Funct::Mvin2), dram(loop_.b, (row * loop_.b_stride + cb) * dim * in_bytes),
                  T(local(base + (row * b_width + cb) * dim, f.is_resadd, f.is_resadd), cols, dim));
    };
    auto store_c = [&](uint64_t i, uint64_t jb) {
        const uint64_t n    = std::min(c_step, J - jb);
        const uint64_t cols = n * dim - (jb + n >= J ? pad_j : 0);
        sink.emit(ws.site(Funct::Mvout),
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
                sink.emit(ws.site(Funct::Preload), T(b_addr, b_cols, b_rows),
                          T(local(c_start + (i * J + j) * dim, true, f.ex_accumulate || k != 0),
                            b_cols, a_rows));
                sink.emit(i == 0 ? ws.site(Funct::ComputePreloaded) : ws.site(Funct::ComputeAccumulate),
                          T(local(a_start + a_tile * dim, false), a_cols, a_rows),
                          T(GARBAGE, dim, dim));

                const bool block_done = (j + 1) % c_step == 0 || j == J - 1;
                if (k == K - 1 && loop_.c != 0 && block_done)
                    store_c(i, j - j % c_step);
            }

    return nullptr;
}

} /* namespace diollama::npu::gemmini */
