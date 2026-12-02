/* Multi-core helpers for bare-metal tests linked with diollama_start.S. */
#ifndef DIOLLAMA_MC_H
#define DIOLLAMA_MC_H

#include <stdint.h>

#define DIOLLAMA_MAILBOX ((volatile uint64_t *)0x85000000)

/* Defined by a test that wants harts 1..N-1 to run; otherwise they park. */
void diollama_secondary(uint64_t hartid);

static inline void diollama_release_secondaries(void)
{
    __atomic_thread_fence(__ATOMIC_RELEASE);
    DIOLLAMA_MAILBOX[0] = 1;
}

#endif
