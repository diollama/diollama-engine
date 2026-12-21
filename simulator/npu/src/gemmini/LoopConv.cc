/*
 * LoopConv.cc - LoopConv.scala's ordinary NHWC / HWIO convolution stream.
 *
 * As with LoopMatmul, generators are serialized before the RS. Input padding
 * uses zero-fill MVINs, bias uses stride-zero MVIN3, and every partial product
 * travels through PRELOAD / COMPUTE. No host convolution or im2col bypass.
 * Software supplies CONFIG_EX (A stride = convolution stride, C stride = 1)
 * and CONFIG_ST (output byte stride, activation, scale), as gemmini.h does.
 */
#include "npu/gemmini/GemminiDevice.h"
#include "npu/profiles/gemmini/DatapathHelpers.h"
#include "npu/profiles/gemmini/Emitter.h"

#include <algorithm>

namespace diollama::npu::gemmini
{

void GemminiDevice::expand_loop_conv(const Queued &q)
{
    using isa::Funct;
    const ConvConfig c = conv_;
    auto field = [](uint64_t word, unsigned shift) { return (word >> shift) & 0xffff; };
    const uint64_t batch_size = field(c.rs1[0], 0), in_dim = field(c.rs1[0], 16);
    const uint64_t in_channels = field(c.rs1[0], 32), out_channels = field(c.rs1[0], 48);
    const uint64_t out_dim = field(c.rs2[0], 0), stride = field(c.rs2[0], 32);
    const uint64_t kernel_dim = field(c.rs1[1], 48);
    const uint64_t dilation = c.rs1[3] & 0x3ff;
    const uint64_t pool_dim = field(c.rs2[0], 16);
    const uint64_t pool_size = field(c.rs1[1], 32), pool_stride = field(c.rs1[1], 16);
    const uint64_t porows = field(c.rs2[1], 32), pocols = field(c.rs2[1], 16);
    const uint64_t plpad = field(c.rs2[2], 0), pupad = (c.rs1[3] >> 21) & 0x7ff;
    const uint64_t batches = field(c.rs2[1], 48), orows = field(c.rs1[3], 48);
    const uint64_t ocols = field(c.rs2[3], 0), ochs = field(c.rs2[1], 0);
    const uint64_t krows = field(c.rs1[2], 48), kcols = field(c.rs1[2], 32);
    const uint64_t kchs = field(c.rs1[2], 16), lpad = field(c.rs1[2], 0);
    const uint64_t rpad = field(c.rs2[2], 48), upad = field(c.rs2[2], 32);
    const uint64_t dpad = field(c.rs2[2], 16);
    const uint64_t in_stride = field(c.rs2[3], 48), weight_stride = field(c.rs2[3], 32);
    const uint64_t out_stride = field(c.rs2[3], 16);
    const uint64_t weights = c.rs1[4], output = c.rs2[4];
    const uint64_t bias = c.rs1[5], input = c.rs2[5];
    /* LoopConv.scala gates these six bits with has_training_convs. Kernel
     * dilation in CONFIG_4 is separate and remains active in baseline RTL. */
    constexpr uint64_t training_rs1 = 0x3e, training_rs2 = 1u << 2;
    if ((q.command.rs1 & training_rs1) || (q.command.rs2 & training_rs2))
        ++ignored_training_conv_commands_;
    const uint64_t rs1 = q.command.rs1 & ~training_rs1;
    const uint64_t rs2 = q.command.rs2 & ~training_rs2;
    const uint64_t pixels = std::max<uint64_t>(1, (rs1 >> 8) & 0xff);
    const uint64_t a_id = (rs1 >> 18) & 3, b_id = (rs1 >> 16) & 3;
    const bool no_bias = rs1 & 1;
    const bool dw = rs1 & 64, no_pool = rs2 & 1, downsample = rs2 & 2;
    auto reject = [&](const char *reason) {
        raise_fault(q.command.command_id, reason);
        trace_command(q, Stage::Retired, true);
    };

    if ((rs1 & ~uint64_t{0xfff41}) || (rs2 & ~uint64_t{0x1b}) ||
        ((rs2 >> 3) & 3) > 1 || a_id > 2 || b_id > 2) {
        reject("LOOP_CONV unsupported layout/flags");
        return;
    }
    if (!batch_size || !in_dim || !in_channels || !out_channels || !out_dim ||
        !stride || !kernel_dim || !dilation || !batches || !orows || !ocols || !ochs ||
        !krows || !kcols || !kchs || batches > batch_size ||
        krows > kernel_dim || kcols > kernel_dim || kchs > in_channels ||
        ochs > out_channels || orows > out_dim || ocols > out_dim ||
        in_stride < in_channels || (!dw && weight_stride < out_channels) || out_stride < out_channels) {
        reject("LOOP_CONV invalid dimensions or strides");
        return;
    }

    const uint64_t dim = config_.dim, in_bytes = config_.input_bits / 8;
    const uint64_t acc_bytes = config_.accumulator_bits / 8;
    if (pixels > 1 && pixels * kchs > dim) {
        reject("LOOP_CONV pixel packing exceeds mesh row");
        return;
    }
    /* RTL includes the unused trailing stride-1 input pixels in each tile. */
    const uint64_t irows = orows * stride + (krows - 1) * dilation;
    const uint64_t icols = ocols * stride + (kcols - 1) * dilation;
    if (upad + dpad >= irows || lpad + rpad >= icols ||
        irows - upad - dpad > in_dim || icols - lpad - rpad > in_dim) {
        reject("LOOP_CONV invalid input padding");
        return;
    }
    const uint64_t packed_cols = icols >> downsample;
    const uint64_t batch_rows = (irows >> downsample) * packed_cols;
    const uint64_t input_rows = batches * batch_rows;
    auto input_addr = [&](uint64_t b, uint64_t r, uint64_t col, uint64_t ch) {
        return ch / dim * input_rows + b * batch_rows +
               (r >> downsample) * packed_cols + (col >> downsample);
    };
    const uint64_t weight_rows = krows * kcols * kchs;
    const uint64_t output_rows = batches * orows * ocols;
    const uint64_t a_rows = ((kchs + dim - 1) / dim) * input_rows;
    const uint64_t b_rows = ((ochs + dim - 1) / dim) * weight_rows;
    const uint64_t c_rows = ((ochs + dim - 1) / dim) * output_rows;
    const uint64_t half = mem_.spad_rows() / 2;
    if (a_id > 2 || b_id > 2 || a_rows + b_rows > half || c_rows > mem_.acc_rows() / 2 ||
        input_rows > 65535 || weight_rows > 65535 || output_rows > 65535) {
        reject("LOOP_CONV tile exceeds local memory");
        return;
    }
    const uint64_t slot = conv_started_++ % 2;
    const uint64_t a_start = (a_id ? a_id - 1 : slot) * half;
    const uint64_t b_start = (b_id ? b_id : slot + 1) * half - b_rows;
    const uint64_t c_start = conv_c_partition_;
    if (output)
        conv_c_partition_ = (conv_c_partition_ + mem_.acc_rows() / 2) % mem_.acc_rows();

    auto T = [](uint64_t addr, uint64_t cols, uint64_t rows) {
        return rows << 48 | cols << 32 | addr;
    };
    auto dram = [](uint64_t base, uint64_t offset) { return base + (offset & 0xffffffffull); };
    const uint64_t acc = uint64_t{1} << 31;
    const uint64_t accumulate = acc | uint64_t{1} << 30;
    constexpr uint64_t garbage = 0xffffffffu;
    const std::size_t before = generated_.size();
    EmissionSink sink{generated_, next_internal_, q.command};
    constexpr auto &conv = emission::loop_conv;
    using Kind = EmissionKind;
    auto config_ld = [&](uint64_t state, uint64_t block_stride, uint64_t dram_stride,
                         uint64_t pixel_repeats = 1) {
        constexpr Kind kinds[] = {Kind::LoadInput, Kind::LoadWeight, Kind::LoadBias};
        sink.emit(conv.site(Funct::Config, kinds[state]),
                  0x3f800000ull << 32 | block_stride << 16 |
                  pixel_repeats << 8 | state << 3 | 1, dram_stride);
    };

    /* LdBias: broadcast each channel's bias to every output pixel. A zero
     * bias pointer skips initialization (partial convolution across loops). */
    if (bias) {
        config_ld(2, output_rows, 0);
        const uint64_t step = std::min(ochs, uint64_t(dma_max_blocks(config_, config_.accumulator_bits)) * dim);
        for (uint64_t b = 0; b < batches; ++b)
            for (uint64_t r = 0; r < orows; ++r)
                for (uint64_t col = 0; col < ocols; col += dim)
                    for (uint64_t ch = 0; ch < ochs; ch += step)
                        sink.emit(conv.site(Funct::Mvin3), no_bias ? 0 : dram(bias, ch * acc_bytes),
                                  T(acc | (c_start + ch / dim * output_rows + b * orows * ocols +
                                           r * ocols + col),
                                    std::min(step, ochs - ch), std::min(dim, ocols - col)));
    }
    /* LdInput: padded NHWC pixels, channel blocks separated by input_rows. */
    if (input) {
        config_ld(0, input_rows, (in_stride * in_bytes) << downsample, pixels);
        const uint64_t step = std::min(kchs, uint64_t(dma_max_blocks(config_, config_.input_bits)) * dim);
        for (uint64_t b = 0; b < batches; ++b)
            for (uint64_t r = 0; r < irows; r += 1u << downsample)
                for (uint64_t col = 0; col < icols;) {
                    const bool zero = r < upad || r >= irows - dpad ||
                                      col < lpad || col >= icols - rpad;
                    const uint64_t end = col < lpad ? lpad :
                                         col < icols - rpad ? icols - rpad : icols;
                    const bool col_padding = col < lpad || col >= icols - rpad;
                    const uint64_t span = std::min(col_padding ? dim : dim << downsample, end - col);
                    for (uint64_t ch = 0; ch < kchs; ch += step) {
                        const uint64_t offset = zero ? 0 :
                            ((b * in_dim * in_dim + (r - upad) * in_dim + col - lpad) *
                             in_stride + ch) * in_bytes;
                        sink.emit(conv.site(Funct::Mvin), zero ? 0 : dram(input, offset),
                                  T(a_start + input_addr(b, r, col, ch),
                                    std::min(step, kchs - ch), span >> downsample));
                    }
                    col += span;
                }
    }
    /* LdWeight: HWIO, with output-channel blocks separated by weight_rows. */
    if (weights) {
        config_ld(1, weight_rows, (dw ? 1 : weight_stride) * in_bytes);
        const uint64_t step = std::min(ochs, uint64_t(dma_max_blocks(config_, config_.input_bits)) * dim);
        for (uint64_t ch = 0; ch < ochs; ch += step)
            for (uint64_t kr = 0; kr < krows; ++kr)
                for (uint64_t kc = 0; kc < kcols; ++kc)
                    for (uint64_t k = 0; k < kchs; k += dim) {
                        /* For DW, software already selected this channel's
                         * contiguous KxK kernel. The mesh layout is unchanged. */
                        const uint64_t tap = kr * kernel_dim + kc;
                        const uint64_t offset = dw ? tap : (tap * in_channels + k) * weight_stride + ch;
                        sink.emit(conv.site(Funct::Mvin2),
                                  dram(weights, offset * in_bytes),
                                  T(b_start + ch / dim * weight_rows + (kr * kcols + kc) * kchs + k,
                                    std::min(step, ochs - ch), std::min(dim, kchs - k)));
                    }
    }
    /* Execute: reuse each weight tile over batches and output pixels. */
    for (uint64_t ch = 0; ch < ochs; ch += dim)
        for (uint64_t kr = 0; kr < krows; ++kr)
            for (uint64_t kc = 0; kc < kcols; kc += pixels)
                for (uint64_t k = 0; k < kchs; k += dim)
                    for (uint64_t b = 0; b < batches; ++b)
                        for (uint64_t r = 0; r < orows; ++r)
                            for (uint64_t col = 0; col < ocols; col += dim) {
                                const bool fresh = b == 0 && r == 0 && col == 0;
                                const uint64_t I = std::min(dim, ocols - col);
                                const uint64_t J = std::min(dim, ochs - ch);
                                const uint64_t K = std::min(pixels, kcols - kc) *
                                                   std::min(dim, kchs - k);
                                const uint64_t a = a_start + input_addr(b, r * stride + kr * dilation,
                                                                       col * stride + kc * dilation, k);
                                const uint64_t w = b_start + ch / dim * weight_rows +
                                                   (kr * kcols + kc) * kchs + k;
                                const uint64_t out = c_start + ch / dim * output_rows +
                                                     b * orows * ocols + r * ocols + col;
                                sink.emit(conv.site(Funct::Preload), T(fresh ? w : garbage, J, K),
                                          T(accumulate | out, J, I));
                                sink.emit(fresh ? conv.site(Funct::ComputePreloaded)
                                                : conv.site(Funct::ComputeAccumulate),
                                          T(a, K, I), T(garbage, J, I));
                            }
    /* St: pixel packing changes K only; ACC and MVOUT keep ordinary pixels. */
    if (output && !no_pool) {
        /* LoopConvSt: preserve scale in both CONFIG_STs. Hardware narrows
         * each field separately; right/bottom padding is implicit in orows/
         * ocols. Outer pool_padding is already in software's tile bounds. */
        const uint64_t st = 2 | ((rs2 >> 3) & 3) << 2;
        const uint64_t st2 = 0xffffffffull << 32 | out_stride * in_bytes;
        sink.emit(conv.site(Funct::Config, Kind::PoolSet),
                  st | (pool_stride & 3) << 4 | (pool_size & 3) << 6 |
                  (pupad & 3) << 8 | (plpad & 3) << 10 | (pool_dim & 255) << 24 |
                  (porows & 255) << 32 | (pocols & 255) << 40 |
                  (orows & 255) << 48 | (ocols & 255) << 56, st2);
        for (uint64_t b = 0; b < batches; ++b)
            for (uint64_t ch = 0; ch < ochs; ch += dim)
                sink.emit(conv.site(Funct::Mvout, Kind::Pooled),
                          output + (b * pool_dim * pool_dim * out_stride + ch) * in_bytes,
                          T(acc | (c_start + ch / dim * output_rows + b * orows * ocols),
                            std::min(dim, ochs - ch), 0));
        sink.emit(conv.site(Funct::Config, Kind::PoolRestore), st, st2);
    } else if (output)
        for (uint64_t b = 0; b < batches; ++b)
            for (uint64_t r = 0; r < orows; ++r)
                for (uint64_t col = 0; col < ocols; col += dim)
                    for (uint64_t ch = 0; ch < ochs; ch += dim)
                        sink.emit(conv.site(Funct::Mvout),
                                  dram(output, ((b * out_dim * out_dim + r * out_dim + col) * out_stride + ch) *
                                               in_bytes),
                                  T(acc | (c_start + ch / dim * output_rows + b * orows * ocols +
                                           r * ocols + col),
                                    std::min(dim, ochs - ch), std::min(dim, ocols - col)));
    loops_[q.command.command_id] = {q, generated_.size() - before};
}

} /* namespace diollama::npu::gemmini */
