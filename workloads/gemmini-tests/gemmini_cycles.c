/* RISC-V-DynDNN-gemmini-include/gemmini.h declares this counter extern; the
 * application owns its definition. */
#include <stdint.h>

volatile uint64_t gemmini_tiled_matmul_cycles;
