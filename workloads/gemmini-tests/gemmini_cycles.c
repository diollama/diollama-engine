/* RISC-V-DynDNN-gemmini-include/gemmini.h declares this counter extern; the
 * application owns its definition. */
#include <stdint.h>

volatile uint64_t gemmini_tiled_matmul_cycles;

#ifdef __linux__
#include <sys/mman.h>

/* Gemmini DMA does not take page faults in this model, so every page must be
 * resident. Tests built with -DBAREMETAL (for their small sizes) skip their
 * own mlockall; lock everything before main for all Linux builds. */
__attribute__((constructor)) static void lock_all_pages(void)
{
    mlockall(MCL_CURRENT | MCL_FUTURE);
}
#endif
