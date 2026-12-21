/*
 * Isa.h - Gemmini commands and decoded operands.
 *
 * Operand structs are plain data filled in by the functions in Decoder.cc.
 * The comment after each member names the source register and bit range,
 * following isa-contract.md (Gemmini RTL 185293e).
 *
 * Values are copied out exactly as encoded. Narrowing that the RTL applies
 * afterwards (for example, a 14-bit block-stride register on D16, or
 * pixel_repeats == 0 meaning 1) is done by the Device, not here.
 */
#pragma once

#include <cstdint>

#include "npu/NpuConfig.h"
#include "npu/isa/Decode.h"

namespace diollama::npu::isa
{

enum class Funct : uint8_t
{
    // Common base ISA.
    Config               = 0,
    Mvin2                = 1,
    Mvin                 = 2,
    Mvout                = 3,
    ComputePreloaded     = 4,
    ComputeAccumulate    = 5,
    Preload              = 6,
    Flush                = 7,

    LoopWs               = 8,
    LoopWsBounds         = 9,
    LoopWsAddrsAB        = 10,
    LoopWsAddrsDC        = 11,
    LoopWsStridesAB      = 12,
    LoopWsStridesDC      = 13,

    Mvin3                = 14,

    LoopConvWs           = 15,
    LoopConvConfig1      = 16,
    LoopConvConfig2      = 17,
    LoopConvConfig3      = 18,
    LoopConvConfig4      = 19,
    LoopConvConfig5      = 20,
    LoopConvConfig6      = 21,

    ClockGateEnable      = 22,

    Counter              = 126
};

enum class ConfigKind : uint8_t
{
    Execute = 0,
    Load = 1,
    Store = 2,
    Normalization = 3
};

inline bool is_base_funct(Funct funct) noexcept
{
    const auto value = static_cast<uint8_t>(funct);

    return value <= 22 || value == 126;
}

using DecodedCommand = DecodeResult<Funct>;

/*
 * LocalAddressLayout - widths needed to split a 32-bit local address.
 *
 * Computed once per Device from a validated NpuConfig, so decoding a
 * command never has to re-validate the configuration.
 *
 * Example, Gemmini D16 (SPAD 4 banks x 4096 rows, ACC 2 banks x 512 rows):
 *   spad_row_bits = log2(4 * 4096) = 14
 *   acc_row_bits  = log2(1024)     = 10
 *   data_bits     = max(14, 10)    = 14   (called "M" in the RTL)
 */
struct LocalAddressLayout
{
    uint32_t data_bits      = 0; /* M: row-data width; garbage bit is bit M */
    uint32_t spad_row_bits  = 0; /* bits that index every SPAD row          */
    uint32_t acc_row_bits   = 0; /* bits that index every ACC row           */
    uint32_t spad_bank_rows = 0; /* rows in one SPAD bank                   */
    uint32_t acc_bank_rows  = 0; /* rows in one ACC bank                    */

    /* Validates @config, then derives the widths. Throws if invalid. */
    static LocalAddressLayout from(const NpuConfig &config);
};

/*
 * LocalAddress - one decoded 32-bit scratchpad/accumulator address.
 *
 *   bit   31      30          29         28..26    25..M+1   M        M-1..0
 *         is_acc  accumulate  read_full  norm_cmd  padding   garbage  data
 *
 * "Garbage" means "no local operand": e.g. PRELOAD of zeros, or a compute
 * whose output is discarded. When garbage is true, row/bank/bank_row do not
 * name a real location and must not be used to index storage.
 *
 * data keeps all M low bits; row masks them down to the selected memory.
 * They differ when an ACC address sets data bits above the ACC row count:
 * the RTL ignores those bits, so on D16 ACC data 0x405 aliases ACC row 5.
 */
struct LocalAddress
{
    uint32_t raw        = 0;     /* the original 32-bit word                */
    bool     is_acc     = false; /* [31]    1: accumulator, 0: scratchpad   */
    bool     accumulate = false; /* [30]    ACC write adds, not overwrites  */
    bool     read_full  = false; /* [29]    ACC read returns full width     */
    uint8_t  norm_cmd   = 0;     /* [28:26] normalization command           */
    bool     garbage    = false; /* true: no real local location            */
    uint32_t data       = 0;     /* [M-1:0] row-data field, unmasked        */
    uint32_t row        = 0;     /* data masked to SPAD or ACC row count    */
    uint32_t bank       = 0;     /* row / rows-per-bank                     */
    uint32_t bank_row   = 0;     /* row % rows-per-bank                     */
};

/*
 * MatrixOperand - T(address, cols, rows), the rs1/rs2 operand of
 * MVIN, MVOUT, PRELOAD and COMPUTE.
 *
 *   bit   63..48   47..32   31..0
 *         rows     cols     local address
 */
struct MatrixOperand
{
    uint16_t     rows = 0; /* [63:48] number of rows    */
    uint16_t     cols = 0; /* [47:32] number of columns */
    LocalAddress address;  /* [31:0]  local address     */
};

/* CONFIG_EX (funct 0, rs1[1:0] = 0): execute-pipeline state. */
struct ConfigExFields
{
    bool     weight_stationary = false; /* rs1[2]     dataflow: 0 OS, 1 WS       */
    uint8_t  activation        = 0;     /* rs1[4:3]   0 none 1 ReLU 2 LN 3 IGELU */
    bool     set_only_strides  = false; /* rs1[7]     1: update strides only     */
    bool     a_transpose       = false; /* rs1[8]     transpose A                */
    bool     b_transpose       = false; /* rs1[9]     transpose B                */
    uint16_t a_stride          = 0;     /* rs1[31:16] A local-row stride         */
    uint32_t acc_scale_bits    = 0;     /* rs1[63:32] ACC scale, fp32 bits       */
    uint32_t in_shift          = 0;     /* rs2[31:0]  OS output shift            */
    uint16_t relu6_shift       = 0;     /* rs2[47:32] declared, unused by EX     */
    uint16_t c_stride          = 0;     /* rs2[63:48] C local-row stride         */
};

/* CONFIG_LD (funct 0, rs1[1:0] = 1): state for one of the three MVINs. */
struct ConfigLdFields
{
    bool     shrink            = false; /* rs1[2]     ACC load at input width     */
    uint8_t  state_id          = 0;     /* rs1[4:3]   0 MVIN, 1 MVIN2, 2 MVIN3    */
    uint8_t  pixel_repeats     = 0;     /* rs1[15:8]  RTL treats 0 as 1           */
    uint16_t block_stride      = 0;     /* rs1[31:16] local rows between blocks   */
    uint32_t scale_bits        = 0;     /* rs1[63:32] load scale, fp32 bits       */
    uint64_t dram_stride_bytes = 0;     /* rs2[63:0]  DRAM bytes between rows     */
};

/* CONFIG_ST (funct 0, rs1[1:0] = 2): MVOUT state. */
struct ConfigStFields
{
    uint8_t  activation        = 0; /* rs1[3:2]   output activation          */
    uint8_t  pool_stride       = 0; /* rs1[5:4]                              */
    uint8_t  pool_size         = 0; /* rs1[7:6]                              */
    uint8_t  upad              = 0; /* rs1[9:8]   pooling upper padding      */
    uint8_t  lpad              = 0; /* rs1[11:10] pooling left padding       */
    uint8_t  pool_out_dim      = 0; /* rs1[31:24]                            */
    uint8_t  porows            = 0; /* rs1[39:32] pooled output rows         */
    uint8_t  pocols            = 0; /* rs1[47:40] pooled output columns      */
    uint8_t  orows             = 0; /* rs1[55:48] output rows                */
    uint8_t  ocols             = 0; /* rs1[63:56] output columns             */
    uint32_t dram_stride_bytes = 0; /* rs2[31:0]  DRAM bytes between rows    */
    uint32_t acc_scale_bits    = 0; /* rs2[63:32] fp32 bits; all ones = keep */
};

/*
 * CONFIG_NORM (funct 0, rs1[1:0] = 3): normalization state.
 * The default Gemmini config has has_normalizations=false and cannot run it.
 */
struct ConfigNormFields
{
    uint8_t  stats_id          = 0;     /* rs1[15:8]                         */
    bool     act_msb           = false; /* rs1[16]    activation bit 2       */
    bool     set_stats_id_only = false; /* rs1[17]                           */
    bool     q_const_type      = false; /* rs1[18]                           */
    uint32_t q_const_bits      = 0;     /* rs1[63:32]                        */
    uint32_t qb_bits           = 0;     /* rs2[31:0]  IGELU qb               */
    uint32_t qc_bits           = 0;     /* rs2[63:32] IGELU qc               */
};

/*
 * LOOP_WS_CONFIG_BOUNDS (funct 9).
 * i/j/k count DIM-sized tiles; pad_* count the elements missing from the
 * last tile in that dimension (e.g. I = 3 on DIM 16 gives i = 1, pad_i = 13).
 */
struct LoopWsBounds
{
    uint16_t i     = 0; /* rs2[15:0]  */
    uint16_t j     = 0; /* rs2[31:16] */
    uint16_t k     = 0; /* rs2[47:32] */
    uint16_t pad_i = 0; /* rs1[15:0]  */
    uint16_t pad_j = 0; /* rs1[31:16] */
    uint16_t pad_k = 0; /* rs1[47:32] */
};

/*
 * LOOP_WS (funct 8): base fields shared by Gemmini and PoTAL.
 * PoTAL extension bits (rs1[3], rs1[63:20], rs2[31:3]) are decoded by the
 * PoTAL module, not here.
 */
struct LoopWsFields
{
    bool    ex_accumulate = false; /* rs1[0]     accumulate onto existing C */
    bool    full_c        = false; /* rs1[1]     C stored at ACC width      */
    bool    low_d         = false; /* rs1[2]     D (bias) at input width    */
    uint8_t activation    = 0;     /* rs1[10:8]                             */
    uint8_t b_spad_id     = 0;     /* rs1[17:16] B scratchpad selector      */
    uint8_t a_spad_id     = 0;     /* rs1[19:18] A scratchpad selector      */
    bool    a_transpose   = false; /* rs2[0]                                */
    bool    b_transpose   = false; /* rs2[1]                                */
    bool    is_resadd     = false; /* rs2[2]     residual add               */
};

/* COUNTER (funct 126): performance-counter access; the value returns in rd. */
struct CounterFields
{
    bool    reset          = false; /* rs1[0]     reset all counters       */
    bool    snapshot_reset = false; /* rs1[1]     clear the snapshot       */
    bool    snapshot_take  = false; /* rs1[2]     capture a snapshot       */
    bool    configure      = false; /* rs1[3]     write the event selector */
    uint8_t index          = 0;     /* rs1[6:4]   counter slot 0..7        */
    uint8_t event          = 0;     /* rs1[17:12] event to count           */
    bool    external       = false; /* rs1[31]    external event source    */
};

/* Split a 32-bit local address word (see LocalAddress). */
LocalAddress decode_local_address(uint32_t word,
                                  const LocalAddressLayout &layout) noexcept;

/* Split a 64-bit T(address, cols, rows) operand (see MatrixOperand). */
MatrixOperand decode_matrix_operand(uint64_t operand,
                                    const LocalAddressLayout &layout) noexcept;

/*
 * Field extraction. The caller has already identified the command with
 * the profile decoder; for CONFIG it also picks the sub-mode with
 * decode_config_kind() before calling decode_config_ex/ld/st/norm().
 */
ConfigKind       decode_config_kind(uint64_t rs1) noexcept;
ConfigExFields   decode_config_ex(uint64_t rs1, uint64_t rs2) noexcept;
ConfigLdFields   decode_config_ld(uint64_t rs1, uint64_t rs2) noexcept;
ConfigStFields   decode_config_st(uint64_t rs1, uint64_t rs2) noexcept;
ConfigNormFields decode_config_norm(uint64_t rs1, uint64_t rs2) noexcept;
LoopWsBounds     decode_loop_ws_bounds(uint64_t rs1, uint64_t rs2) noexcept;
LoopWsFields     decode_loop_ws(uint64_t rs1, uint64_t rs2) noexcept;
CounterFields    decode_counter(uint64_t rs1) noexcept;
bool             decode_flush_skip(uint64_t rs1) noexcept; /* FLUSH rs1[0] */

} /* namespace diollama::npu::isa */

namespace diollama::npu::gemmini
{
isa::Decoder<isa::Funct> decode;
}
