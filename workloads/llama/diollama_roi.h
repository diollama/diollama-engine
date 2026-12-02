/*
 * Region-of-interest markers and core counters for programs measured on
 * DioLlama (configs/soc/riscv_gemmini_se.py).
 *
 *   diollama_roi_begin()  m5_work_begin + m5_reset_stats. The runner dumps the
 *                     pre-ROI stats block here and, with --switch-to,
 *                     switches from the fast-forward CPU to the timed one.
 *   diollama_roi_mark()   m5_dump_reset_stats: closes one stats block.
 *   diollama_roi_end()    m5_work_end.
 *   diollama_checkpoint() m5_checkpoint: the runner writes a checkpoint here.
 *   diollama_exit()       m5_exit: ends the simulation.
 *   diollama_init_param() m5_init_param: system.init_param, which a run restored
 *                     from a checkpoint sets (the memory still holds the
 *                     values of the run that wrote the checkpoint).
 *   diollama_cycle()      rdcycle   (simulated core cycles)
 *   diollama_instret()    rdinstret (retired instructions)
 *
 * The m5 ops are RISC-V custom-3 words with funct3 = 0 (gem5
 * util/m5/src/abi/riscv/m5op.S), which Gemmini's RoCC commands never use.
 * Off RISC-V (host builds) every function is a no-op returning 0.
 */
#ifndef DIOLLAMA_ROI_H
#define DIOLLAMA_ROI_H

#include <stdint.h>

#if defined(__riscv)

#define DIOLLAMA_M5OP(func)                                                       \
    do {                                                                      \
        register uint64_t diollama_a0 __asm__("a0") = 0;                          \
        register uint64_t diollama_a1 __asm__("a1") = 0;                          \
        __asm__ volatile(".word 0x7b | (" #func " << 25)"                     \
                         : "+r"(diollama_a0) : "r"(diollama_a1) : "memory");          \
    } while (0)

static inline void diollama_roi_begin(void) {
    DIOLLAMA_M5OP(0x5a); /* M5OP_WORK_BEGIN */
    DIOLLAMA_M5OP(0x40); /* M5OP_RESET_STATS */
}
static inline void diollama_roi_mark(void) { DIOLLAMA_M5OP(0x42); } /* M5OP_DUMP_RESET_STATS */
static inline void diollama_roi_end(void)  { DIOLLAMA_M5OP(0x5b); } /* M5OP_WORK_END */
static inline void diollama_checkpoint(void) { DIOLLAMA_M5OP(0x43); } /* M5OP_CHECKPOINT */
static inline void diollama_exit(void)       { DIOLLAMA_M5OP(0x21); } /* M5OP_EXIT */
static inline uint64_t diollama_init_param(void) {
    register uint64_t a0 __asm__("a0") = 0;
    register uint64_t a1 __asm__("a1") = 0;
    __asm__ volatile(".word 0x7b | (0x30 << 25)" : "+r"(a0) : "r"(a1) : "memory"); /* M5OP_INIT_PARAM */
    return a0;
}

static inline uint64_t diollama_cycle(void) {
    uint64_t v;
    __asm__ volatile("rdcycle %0" : "=r"(v));
    return v;
}
static inline uint64_t diollama_instret(void) {
    uint64_t v;
    __asm__ volatile("rdinstret %0" : "=r"(v));
    return v;
}

#else

static inline void diollama_roi_begin(void) {}
static inline void diollama_roi_mark(void) {}
static inline void diollama_roi_end(void) {}
static inline void diollama_checkpoint(void) {}
static inline void diollama_exit(void) {}
static inline uint64_t diollama_init_param(void) { return 0; }
static inline uint64_t diollama_cycle(void) { return 0; }
static inline uint64_t diollama_instret(void) { return 0; }

#endif

#endif /* DIOLLAMA_ROI_H */
