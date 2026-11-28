/* Multi-core helpers for bare-metal tests linked with socm_start.S. */
#ifndef SOCM_MC_H
#define SOCM_MC_H

#include <stdint.h>

#define SOCM_MAILBOX ((volatile uint64_t *)0x85000000)

/* Defined by a test that wants harts 1..N-1 to run; otherwise they park. */
void socm_secondary(uint64_t hartid);

static inline void socm_release_secondaries(void)
{
    __atomic_thread_fence(__ATOMIC_RELEASE);
    SOCM_MAILBOX[0] = 1;
}

#endif
