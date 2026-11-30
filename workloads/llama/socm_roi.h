/*
 * Region-of-interest markers and core counters for programs measured on
 * SoCmulator (configs/soc/riscv_gemmini_se.py).
 *
 *   socm_roi_begin()  m5_work_begin + m5_reset_stats. The runner dumps the
 *                     pre-ROI stats block here and, with --switch-to,
 *                     switches from the fast-forward CPU to the timed one.
 *   socm_roi_mark()   m5_dump_reset_stats: closes one stats block.
 *   socm_roi_end()    m5_work_end.
 *   socm_cycle()      rdcycle   (simulated core cycles)
 *   socm_instret()    rdinstret (retired instructions)
 *
 * The m5 ops are RISC-V custom-3 words with funct3 = 0 (gem5
 * util/m5/src/abi/riscv/m5op.S), which Gemmini's RoCC commands never use.
 * Off RISC-V (host builds) every function is a no-op returning 0.
 */
#ifndef SOCM_ROI_H
#define SOCM_ROI_H

#include <stdint.h>

#if defined(__riscv)

#define SOCM_M5OP(func)                                                       \
    do {                                                                      \
        register uint64_t socm_a0 __asm__("a0") = 0;                          \
        register uint64_t socm_a1 __asm__("a1") = 0;                          \
        __asm__ volatile(".word 0x7b | (" #func " << 25)"                     \
                         : "+r"(socm_a0) : "r"(socm_a1) : "memory");          \
    } while (0)

static inline void socm_roi_begin(void) {
    SOCM_M5OP(0x5a); /* M5OP_WORK_BEGIN */
    SOCM_M5OP(0x40); /* M5OP_RESET_STATS */
}
static inline void socm_roi_mark(void) { SOCM_M5OP(0x42); } /* M5OP_DUMP_RESET_STATS */
static inline void socm_roi_end(void)  { SOCM_M5OP(0x5b); } /* M5OP_WORK_END */

static inline uint64_t socm_cycle(void) {
    uint64_t v;
    __asm__ volatile("rdcycle %0" : "=r"(v));
    return v;
}
static inline uint64_t socm_instret(void) {
    uint64_t v;
    __asm__ volatile("rdinstret %0" : "=r"(v));
    return v;
}

#else

static inline void socm_roi_begin(void) {}
static inline void socm_roi_mark(void) {}
static inline void socm_roi_end(void) {}
static inline uint64_t socm_cycle(void) { return 0; }
static inline uint64_t socm_instret(void) { return 0; }

#endif

#endif /* SOCM_ROI_H */
