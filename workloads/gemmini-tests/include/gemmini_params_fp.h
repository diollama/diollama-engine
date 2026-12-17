#ifndef GEMMINI_PARAMS_H
#define GEMMINI_PARAMS_H

#include <float.h>
#include <math.h>
#include <stdint.h>

#define GEMMINI_PRECISION_fp32
#define XCUSTOM_ACC 3
#define DIM 16
#define ADDR_LEN 32
#define BANK_NUM 4
#define BANK_ROWS 4096
#define ACC_ROWS 1024
#define MAX_BYTES 64
#define MAX_BLOCK_LEN_ACC (MAX_BYTES/(DIM*4))

#define ELEM_T_IS_FLOAT
#define ACC_T_EXP_BITS 8
#define ACC_T_SIG_BITS 24
typedef float acc_t;
typedef uint32_t acc_t_bits;
typedef float full_t;

#ifdef GEMMINI_PRECISION_fp32
typedef float elem_t;
typedef uint32_t elem_t_bits;
#define ELEM_T_EXP_BITS 8
#define ELEM_T_SIG_BITS 24
#define MAX_BLOCK_LEN (MAX_BYTES/(DIM*4))
static const float elem_t_max = FLT_MAX, elem_t_min = -FLT_MAX;
static inline elem_t encode(float x) { return x; }
static inline float decode(elem_t x) { return x; }
static inline elem_t pe_mac(elem_t a, elem_t b, elem_t d) { return fmaf(a, b, d); }
#else
#include "softfloat.h"
#define ELEM_T_IS_LOWPREC_FLOAT
typedef uint16_t elem_t;
typedef uint16_t elem_t_bits;
#define MAX_BLOCK_LEN (MAX_BYTES/(DIM*2))
typedef union { float f; uint32_t u; } fp_word;
#ifdef GEMMINI_PRECISION_fp16
#define ELEM_T_EXP_BITS 5
#define ELEM_T_SIG_BITS 11
static const float elem_t_max = 65504.f, elem_t_min = -65504.f;
static inline elem_t encode(float x) {
    return f32_to_f16((float32_t){(fp_word){.f=x}.u}).v;
}
static inline float decode(elem_t x) {
    return (fp_word){.u=f16_to_f32((float16_t){x}).v}.f;
}
static inline elem_t pe_mac(elem_t a, elem_t b, elem_t d) {
    return f16_mulAdd((float16_t){a}, (float16_t){b}, (float16_t){d}).v;
}
#else
#define ELEM_T_EXP_BITS 8
#define ELEM_T_SIG_BITS 8
static const float elem_t_max = 0x1.fep127f, elem_t_min = -0x1.fep127f;
static inline elem_t bf16_rne(uint32_t x) {
    if ((x & 0x7fffffff) > 0x7f800000) return 0x7fc0;
    return (x + 0x7fff + ((x >> 16) & 1)) >> 16;
}
static inline elem_t encode(float x) { return bf16_rne((fp_word){.f=x}.u); }
static inline float decode(elem_t x) { return (fp_word){.u=(uint32_t)x << 16}.f; }
static inline elem_t pe_mac(elem_t a, elem_t b, elem_t d) {
    // Round-to-odd keeps a sticky bit across the intermediate FP32 FMA.
    uint_fast8_t saved = softfloat_roundingMode;
    softfloat_roundingMode = softfloat_round_odd;
    float32_t p = f32_mulAdd((float32_t){(uint32_t)a << 16},
                             (float32_t){(uint32_t)b << 16},
                             (float32_t){(uint32_t)d << 16});
    softfloat_roundingMode = saved;
    return bf16_rne(p.v);
}
#endif
#endif

#define HAS_MVIN_SCALE
#define HAS_MVIN_ACC_SCALE
// CONFIG_LD carries half bits for FP16, FP32 bits for FP32 and BF16.
// The BF16 scratchpad multiplier narrows that operand before multiplying.
#ifdef GEMMINI_PRECISION_fp16
typedef elem_t scale_t;
typedef uint16_t scale_t_bits;
#define MVIN_SCALE_IDENTITY 0x3c00
#define LOAD_SCALE(x) encode(x)
#define SCALE_VALUE(s) decode(s)
#else
typedef float scale_t;
typedef uint32_t scale_t_bits;
#define MVIN_SCALE_IDENTITY 1.0f
#define LOAD_SCALE(x) ((float)(x))
#define SCALE_VALUE(s) (s)
#endif
typedef scale_t scale_acc_t;
typedef scale_t_bits scale_acc_t_bits;
typedef float acc_scale_t;
typedef uint32_t acc_scale_t_bits;
#define ACC_SCALE_T_IS_FLOAT
#define ACC_SCALE_EXP_BITS 8
#define ACC_SCALE_SIG_BITS 24
#define ACC_SCALE_IDENTITY 1.0f
#define ACC_READ_SMALL_WIDTH
#define row_align(blocks) __attribute__((aligned(blocks*DIM*sizeof(elem_t))))
#define row_align_acc(blocks) __attribute__((aligned(blocks*DIM*sizeof(acc_t))))
#define ROUNDING_RIGHT_SHIFT(x, shift) ldexpf((x), -(shift))
#define ACC_SCALE(x, s) encode(fmaf((x), (s), 0.0f))
#define MVIN_SCALE(x, s) pe_mac((x), encode(SCALE_VALUE(s)), 0)
#define MVIN_SCALE_ACC(x, s) fmaf((x), SCALE_VALUE(s), 0.0f)
#endif
