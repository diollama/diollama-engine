/*
 * Decoder.cc - bit layouts of the Gemmini/PoTAL base ISA.
 *
 * All bit positions live in the tables below, one line per field, in the
 * same order as isa-contract.md. To check this file against the RTL,
 * compare the tables with that document; the functions only copy fields.
 */
#include "npu/isa/Decoder.h"

#include <algorithm>

namespace socmulator::npu::isa
{
namespace
{

/*
 * BitField - a contiguous bit range inside a register value.
 *   low:   position of the least significant bit
 *   width: number of bits (1..32)
 *
 * Example: {16, 16} is bits [31:16].
 */
struct BitField
{
    unsigned low;
    unsigned width;
};

/* Return the bits of @value described by @f, converted to T. */
template <class T>
T get(uint64_t value, BitField f) noexcept
{
    const uint64_t mask = (uint64_t{1} << f.width) - 1;
    return static_cast<T>((value >> f.low) & mask);
}

/* ---- Local address word (32 bits) ---------------------------------------
 *  31      30          29         28..26    M          M-1..0
 *  is_acc  accumulate  read_full  norm_cmd  garbage    row data
 * M depends on geometry, so the garbage bit and data are handled in code.
 */
constexpr BitField LA_IS_ACC     = {31,  1};
constexpr BitField LA_ACCUMULATE = {30,  1};
constexpr BitField LA_READ_FULL  = {29,  1};
constexpr BitField LA_NORM_CMD   = {26,  3};

/* ---- T(address, cols, rows) operand ------------------------------------- */
constexpr BitField MAT_ADDRESS   = { 0, 32};
constexpr BitField MAT_COLS      = {32, 16};
constexpr BitField MAT_ROWS      = {48, 16};

/* ---- CONFIG (funct 0): rs1[1:0] selects the sub-mode -------------------- */
constexpr BitField CFG_KIND      = { 0,  2};

/* CONFIG_EX                                   rs1 */
constexpr BitField EX_DATAFLOW   = { 2,  1};
constexpr BitField EX_ACTIVATION = { 3,  2};
constexpr BitField EX_ONLY_STRD  = { 7,  1};
constexpr BitField EX_A_TRANS    = { 8,  1};
constexpr BitField EX_B_TRANS    = { 9,  1};
constexpr BitField EX_A_STRIDE   = {16, 16};
constexpr BitField EX_ACC_SCALE  = {32, 32};
/*                                             rs2 */
constexpr BitField EX_IN_SHIFT   = { 0, 32};
constexpr BitField EX_RELU6_SHFT = {32, 16};
constexpr BitField EX_C_STRIDE   = {48, 16};

/* CONFIG_LD                                   rs1 (rs2 = 64-bit DRAM stride) */
constexpr BitField LD_SHRINK     = { 2,  1};
constexpr BitField LD_STATE_ID   = { 3,  2};
constexpr BitField LD_PIXEL_REP  = { 8,  8};
constexpr BitField LD_BLK_STRIDE = {16, 16};
constexpr BitField LD_SCALE      = {32, 32};

/* CONFIG_ST                                   rs1 */
constexpr BitField ST_ACTIVATION = { 2,  2};
constexpr BitField ST_POOL_STRD  = { 4,  2};
constexpr BitField ST_POOL_SIZE  = { 6,  2};
constexpr BitField ST_UPAD       = { 8,  2};
constexpr BitField ST_LPAD       = {10,  2};
constexpr BitField ST_POOL_OUT   = {24,  8};
constexpr BitField ST_POROWS     = {32,  8};
constexpr BitField ST_POCOLS     = {40,  8};
constexpr BitField ST_OROWS      = {48,  8};
constexpr BitField ST_OCOLS      = {56,  8};
/*                                             rs2 */
constexpr BitField ST_DRAM_STRD  = { 0, 32};
constexpr BitField ST_ACC_SCALE  = {32, 32};

/* CONFIG_NORM                                 rs1 */
constexpr BitField NM_STATS_ID   = { 8,  8};
constexpr BitField NM_ACT_MSB    = {16,  1};
constexpr BitField NM_STATS_ONLY = {17,  1};
constexpr BitField NM_QCONST_TY  = {18,  1};
constexpr BitField NM_QCONST     = {32, 32};
/*                                             rs2 */
constexpr BitField NM_QB         = { 0, 32};
constexpr BitField NM_QC         = {32, 32};

/* ---- LOOP_WS_CONFIG_BOUNDS (funct 9) -------------------------------------
 * Same layout in both registers: rs1 holds the paddings, rs2 the tile counts.
 */
constexpr BitField BND_I         = { 0, 16};
constexpr BitField BND_J         = {16, 16};
constexpr BitField BND_K         = {32, 16};

/* ---- LOOP_WS (funct 8) ------------------------ rs1 */
constexpr BitField LW_EX_ACC     = { 0,  1};
constexpr BitField LW_FULL_C     = { 1,  1};
constexpr BitField LW_LOW_D      = { 2,  1};
constexpr BitField LW_ACTIVATION = { 8,  3};
constexpr BitField LW_B_SPAD_ID  = {16,  2};
constexpr BitField LW_A_SPAD_ID  = {18,  2};
/*                                             rs2 */
constexpr BitField LW_A_TRANS    = { 0,  1};
constexpr BitField LW_B_TRANS    = { 1,  1};
constexpr BitField LW_RESADD     = { 2,  1};

/* ---- COUNTER (funct 126) ---------------------- rs1 */
constexpr BitField CNT_RESET     = { 0,  1};
constexpr BitField CNT_SNAP_RST  = { 1,  1};
constexpr BitField CNT_SNAP_TAKE = { 2,  1};
constexpr BitField CNT_CONFIGURE = { 3,  1};
constexpr BitField CNT_INDEX     = { 4,  3};
constexpr BitField CNT_EVENT     = {12,  6};
constexpr BitField CNT_EXTERNAL  = {31,  1};

/* ---- FLUSH (funct 7) -------------------------- rs1 */
constexpr BitField FLUSH_SKIP    = { 0,  1};

/* log2 of a power of two (NpuConfig::validate() guarantees one). */
uint32_t log2_exact(uint64_t value) noexcept
{
    uint32_t bits = 0;

    while (value > 1) {
        value >>= 1;
        ++bits;
    }
    return bits;
}

/* Mask with the low @bits bits set, e.g. low_mask(4) == 0xf. */
uint32_t low_mask(uint32_t bits) noexcept
{
    return (uint32_t{1} << bits) - 1;
}

/*
 * canonical_framing - do xd/xs1/xs2/rd match the form software must use?
 *
 *   command                    xd   xs1  xs2  rd
 *   base 0..22 (not 8 on PoTAL) 0    1    1    x0
 *   COUNTER 126                1    1    1    any
 *   PoTAL extension 23..30     1    1    1    any
 *   PoTAL index queue 32..37   1    1    1    not x0
 *   PoTAL LOOP_WS 8            0/1  1    1    x0 when xd = 0
 *
 * xd = 1 means "write a result to rd"; with xd = 0, rd must be x0.
 * The index-queue check runs before the generic extension check because
 * is_potal_extension() is also true for 32..37.
 */
bool canonical_framing(const RawCommand &cmd, Funct funct,
                       Architecture arch) noexcept
{
    if (!cmd.xs1() || !cmd.xs2())
        return false;
    if (!cmd.xd() && cmd.rd() != 0)
        return false;

    if (funct == Funct::Counter)
        return cmd.xd();
    if (is_index_queue_funct(funct))
        return cmd.xd() && cmd.rd() != 0;
    if (is_potal_extension(funct))
        return cmd.xd();
    if (funct == Funct::LoopWs && arch == Architecture::PoTAL)
        return true;            /* xd=0 legacy run, xd=1 acknowledged run */

    return !cmd.xd();           /* every other base command: no response  */
}

} /* anonymous namespace */

LocalAddressLayout LocalAddressLayout::from(const NpuConfig &config)
{
    config.validate();

    LocalAddressLayout layout;
    layout.spad_row_bits  = log2_exact(config.spad_rows());
    layout.acc_row_bits   = log2_exact(config.acc_rows);
    layout.data_bits      = std::max(layout.spad_row_bits, layout.acc_row_bits);
    layout.spad_bank_rows = config.spad_bank_rows;
    layout.acc_bank_rows  = config.acc_bank_rows();
    return layout;
}

DecodedCommand decode_command(const RawCommand &cmd, Architecture arch) noexcept
{
    if (cmd.opcode() != CUSTOM_OPCODE)
        return {DecodeStatus::NotAccelerator, Funct::Config};

    const auto funct     = static_cast<Funct>(cmd.funct7());
    const bool extension = is_potal_extension(funct);

    if (!is_base_funct(funct) && !extension)
        return {DecodeStatus::UnknownFunct, funct};
    if (extension && arch != Architecture::PoTAL)
        return {DecodeStatus::NotInArchitecture, funct};
    if (!canonical_framing(cmd, funct, arch))
        return {DecodeStatus::BadFraming, funct};

    return {DecodeStatus::Ok, funct};
}

/*
 * Garbage predicate (LocalAddr.scala): all five must hold
 *   is_acc, accumulate, read_full, every data bit set, garbage bit (bit M).
 * Padding bits [25:M+1] and norm_cmd do not take part, so on D16 (M = 14)
 * both 0xffffffff and 0xe0007fff are garbage.
 */
LocalAddress decode_local_address(uint32_t word,
                                  const LocalAddressLayout &layout) noexcept
{
    const uint32_t data_mask   = low_mask(layout.data_bits);
    const bool     garbage_bit = get<bool>(word, {layout.data_bits, 1});

    LocalAddress a;
    a.raw        = word;
    a.is_acc     = get<bool>(word, LA_IS_ACC);
    a.accumulate = get<bool>(word, LA_ACCUMULATE);
    a.read_full  = get<bool>(word, LA_READ_FULL);
    a.norm_cmd   = get<uint8_t>(word, LA_NORM_CMD);
    a.data       = word & data_mask;
    a.garbage    = a.is_acc && a.accumulate && a.read_full &&
                   a.data == data_mask && garbage_bit;

    /* Physical location inside the selected memory (meaningless if garbage). */
    const uint32_t row_bits  = a.is_acc ? layout.acc_row_bits  : layout.spad_row_bits;
    const uint32_t bank_rows = a.is_acc ? layout.acc_bank_rows : layout.spad_bank_rows;

    a.row      = a.data & low_mask(row_bits);
    a.bank     = a.row / bank_rows;
    a.bank_row = a.row % bank_rows;
    return a;
}

MatrixOperand decode_matrix_operand(uint64_t operand,
                                    const LocalAddressLayout &layout) noexcept
{
    MatrixOperand m;
    m.rows    = get<uint16_t>(operand, MAT_ROWS);
    m.cols    = get<uint16_t>(operand, MAT_COLS);
    m.address = decode_local_address(get<uint32_t>(operand, MAT_ADDRESS), layout);
    return m;
}

ConfigKind decode_config_kind(uint64_t rs1) noexcept
{
    return get<ConfigKind>(rs1, CFG_KIND);
}

ConfigExFields decode_config_ex(uint64_t rs1, uint64_t rs2) noexcept
{
    ConfigExFields f;
    f.weight_stationary = get<bool>    (rs1, EX_DATAFLOW);
    f.activation        = get<uint8_t> (rs1, EX_ACTIVATION);
    f.set_only_strides  = get<bool>    (rs1, EX_ONLY_STRD);
    f.a_transpose       = get<bool>    (rs1, EX_A_TRANS);
    f.b_transpose       = get<bool>    (rs1, EX_B_TRANS);
    f.a_stride          = get<uint16_t>(rs1, EX_A_STRIDE);
    f.acc_scale_bits    = get<uint32_t>(rs1, EX_ACC_SCALE);
    f.in_shift          = get<uint32_t>(rs2, EX_IN_SHIFT);
    f.relu6_shift       = get<uint16_t>(rs2, EX_RELU6_SHFT);
    f.c_stride          = get<uint16_t>(rs2, EX_C_STRIDE);
    return f;
}

ConfigLdFields decode_config_ld(uint64_t rs1, uint64_t rs2) noexcept
{
    ConfigLdFields f;
    f.shrink            = get<bool>    (rs1, LD_SHRINK);
    f.state_id          = get<uint8_t> (rs1, LD_STATE_ID);
    f.pixel_repeats     = get<uint8_t> (rs1, LD_PIXEL_REP);
    f.block_stride      = get<uint16_t>(rs1, LD_BLK_STRIDE);
    f.scale_bits        = get<uint32_t>(rs1, LD_SCALE);
    f.dram_stride_bytes = rs2;
    return f;
}

ConfigStFields decode_config_st(uint64_t rs1, uint64_t rs2) noexcept
{
    ConfigStFields f;
    f.activation        = get<uint8_t> (rs1, ST_ACTIVATION);
    f.pool_stride       = get<uint8_t> (rs1, ST_POOL_STRD);
    f.pool_size         = get<uint8_t> (rs1, ST_POOL_SIZE);
    f.upad              = get<uint8_t> (rs1, ST_UPAD);
    f.lpad              = get<uint8_t> (rs1, ST_LPAD);
    f.pool_out_dim      = get<uint8_t> (rs1, ST_POOL_OUT);
    f.porows            = get<uint8_t> (rs1, ST_POROWS);
    f.pocols            = get<uint8_t> (rs1, ST_POCOLS);
    f.orows             = get<uint8_t> (rs1, ST_OROWS);
    f.ocols             = get<uint8_t> (rs1, ST_OCOLS);
    f.dram_stride_bytes = get<uint32_t>(rs2, ST_DRAM_STRD);
    f.acc_scale_bits    = get<uint32_t>(rs2, ST_ACC_SCALE);
    return f;
}

ConfigNormFields decode_config_norm(uint64_t rs1, uint64_t rs2) noexcept
{
    ConfigNormFields f;
    f.stats_id          = get<uint8_t> (rs1, NM_STATS_ID);
    f.act_msb           = get<bool>    (rs1, NM_ACT_MSB);
    f.set_stats_id_only = get<bool>    (rs1, NM_STATS_ONLY);
    f.q_const_type      = get<bool>    (rs1, NM_QCONST_TY);
    f.q_const_bits      = get<uint32_t>(rs1, NM_QCONST);
    f.qb_bits           = get<uint32_t>(rs2, NM_QB);
    f.qc_bits           = get<uint32_t>(rs2, NM_QC);
    return f;
}

LoopWsBounds decode_loop_ws_bounds(uint64_t rs1, uint64_t rs2) noexcept
{
    LoopWsBounds b;
    b.i     = get<uint16_t>(rs2, BND_I);
    b.j     = get<uint16_t>(rs2, BND_J);
    b.k     = get<uint16_t>(rs2, BND_K);
    b.pad_i = get<uint16_t>(rs1, BND_I);
    b.pad_j = get<uint16_t>(rs1, BND_J);
    b.pad_k = get<uint16_t>(rs1, BND_K);
    return b;
}

LoopWsFields decode_loop_ws(uint64_t rs1, uint64_t rs2) noexcept
{
    LoopWsFields f;
    f.ex_accumulate = get<bool>   (rs1, LW_EX_ACC);
    f.full_c        = get<bool>   (rs1, LW_FULL_C);
    f.low_d         = get<bool>   (rs1, LW_LOW_D);
    f.activation    = get<uint8_t>(rs1, LW_ACTIVATION);
    f.b_spad_id     = get<uint8_t>(rs1, LW_B_SPAD_ID);
    f.a_spad_id     = get<uint8_t>(rs1, LW_A_SPAD_ID);
    f.a_transpose   = get<bool>   (rs2, LW_A_TRANS);
    f.b_transpose   = get<bool>   (rs2, LW_B_TRANS);
    f.is_resadd     = get<bool>   (rs2, LW_RESADD);
    return f;
}

CounterFields decode_counter(uint64_t rs1) noexcept
{
    CounterFields f;
    f.reset          = get<bool>   (rs1, CNT_RESET);
    f.snapshot_reset = get<bool>   (rs1, CNT_SNAP_RST);
    f.snapshot_take  = get<bool>   (rs1, CNT_SNAP_TAKE);
    f.configure      = get<bool>   (rs1, CNT_CONFIGURE);
    f.index          = get<uint8_t>(rs1, CNT_INDEX);
    f.event          = get<uint8_t>(rs1, CNT_EVENT);
    f.external       = get<bool>   (rs1, CNT_EXTERNAL);
    return f;
}

bool decode_flush_skip(uint64_t rs1) noexcept
{
    return get<bool>(rs1, FLUSH_SKIP);
}

} /* namespace socmulator::npu::isa */
