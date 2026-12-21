#include "npu/profiles/gemmini/DatapathHelpers.h"
#include "npu/FloatFormat.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>

namespace diollama::npu::gemmini
{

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
uint16_t FootprintContext::narrow_local_stride(uint16_t stride) const
{
    const uint32_t bits = std::min<uint32_t>(
        16, std::max(log2_up(mem.acc_rows()), log2_up(mem.spad_rows())));
    return uint16_t(stride & ((1u << bits) - 1));
}

bool FootprintContext::configured_ws(bool requested) const noexcept
{
    switch (config.dataflow) {
    case Dataflow::WeightStationary: return true;
    case Dataflow::OutputStationary: return false;
    case Dataflow::Both:             break;
    }
    return requested;
}

isa::MatrixOperand FootprintContext::mesh_operand(uint64_t reg) const
{
    auto m = isa::decode_matrix_operand(reg, layout);
    /* EX:154-168 slices log2Up(DIM+1) bits, not all 16 bits of each
     * software field. DIM is a power of two. */
    m.rows &= 2 * config.dim - 1;
    m.cols &= 2 * config.dim - 1;
    return m;
}

/* DIM-wide blocks one DMA move may carry (RTL: MAX_BLOCK_LEN, at least 1). */
uint32_t dma_max_blocks(const NpuConfig &config, uint32_t elem_bits)
{
    const auto block_bytes = packed_bytes(config.dim, elem_bits);
    return std::max<uint32_t>(1, uint32_t(config.dma_max_bytes / block_bytes));
}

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

void narrow_fp_acc(std::vector<int64_t> &row, Precision precision, uint32_t activation,
                   uint32_t scale_bits)
{
    for (auto &v : row) {
        if (activation == 1)
            v = relu(Precision::Fp32, v);
        const auto scaled = scale(Precision::Fp32, v, Precision::Fp32, scale_bits);
        v = to_format(precision, Precision::Fp32, scaled);
    }
}

} /* namespace diollama::npu::gemmini */
