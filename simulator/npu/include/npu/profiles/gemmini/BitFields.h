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
} // namespace diollama::npu::isa
