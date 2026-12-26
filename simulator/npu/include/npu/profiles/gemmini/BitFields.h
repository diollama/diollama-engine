#pragma once

// Operand slices shared by the decoder and the offline catalog.
namespace diollama::npu::isa
{
struct BitField
{
    unsigned low;
    unsigned width;
};

/* T(address, cols, rows) operand */
inline constexpr BitField MAT_ADDRESS   = { 0, 32};
inline constexpr BitField MAT_COLS      = {32, 16};
inline constexpr BitField MAT_ROWS      = {48, 16};

/* CONFIG (funct 0): rs1[1:0] selects the sub-mode */
inline constexpr BitField CFG_KIND      = { 0,  2};

/* CONFIG_LD                                   rs1 (rs2 = 64-bit DRAM stride) */
inline constexpr BitField LD_SHRINK     = { 2,  1};
inline constexpr BitField LD_STATE_ID   = { 3,  2};
inline constexpr BitField LD_PIXEL_REP  = { 8,  8};
inline constexpr BitField LD_BLK_STRIDE = {16, 16};
inline constexpr BitField LD_SCALE      = {32, 32};

/* CONFIG_ST                                   rs1 */
inline constexpr BitField ST_ACTIVATION = { 2,  2};
inline constexpr BitField ST_POOL_STRD  = { 4,  2};
inline constexpr BitField ST_POOL_SIZE  = { 6,  2};
inline constexpr BitField ST_UPAD       = { 8,  2};
inline constexpr BitField ST_LPAD       = {10,  2};
inline constexpr BitField ST_POOL_OUT   = {24,  8};
inline constexpr BitField ST_POROWS     = {32,  8};
inline constexpr BitField ST_POCOLS     = {40,  8};
inline constexpr BitField ST_OROWS      = {48,  8};
inline constexpr BitField ST_OCOLS      = {56,  8};
/*                                             rs2 */
inline constexpr BitField ST_DRAM_STRD  = { 0, 32};
inline constexpr BitField ST_ACC_SCALE  = {32, 32};

/* CONFIG_EX                                   rs1 */
inline constexpr BitField EX_DATAFLOW   = { 2,  1};
inline constexpr BitField EX_ACTIVATION = { 3,  2};
inline constexpr BitField EX_ONLY_STRD  = { 7,  1};
inline constexpr BitField EX_A_TRANS    = { 8,  1};
inline constexpr BitField EX_B_TRANS    = { 9,  1};
inline constexpr BitField EX_A_STRIDE   = {16, 16};
inline constexpr BitField EX_ACC_SCALE  = {32, 32};
/*                                             rs2 */
inline constexpr BitField EX_IN_SHIFT   = { 0, 32};
inline constexpr BitField EX_RELU6_SHFT = {32, 16};
inline constexpr BitField EX_C_STRIDE   = {48, 16};

/* ---- LOOP_WS_CONFIG_BOUNDS (funct 9) -------------------------------------
 * Same layout in both registers: rs1 holds the paddings, rs2 the tile counts.
 */
inline constexpr BitField BND_I         = { 0, 16};
inline constexpr BitField BND_J         = {16, 16};
inline constexpr BitField BND_K         = {32, 16};

/* ---- LOOP_WS (funct 8) ------------------------ rs1 */
inline constexpr BitField LW_EX_ACC     = { 0,  1};
inline constexpr BitField LW_FULL_C     = { 1,  1};
inline constexpr BitField LW_LOW_D      = { 2,  1};
inline constexpr BitField LW_ACTIVATION = { 8,  3};
inline constexpr BitField LW_B_SPAD_ID  = {16,  2};
inline constexpr BitField LW_A_SPAD_ID  = {18,  2};
/*                                             rs2 */
inline constexpr BitField LW_A_TRANS    = { 0,  1};
inline constexpr BitField LW_B_TRANS    = { 1,  1};
inline constexpr BitField LW_RESADD     = { 2,  1};
} // namespace diollama::npu::isa
