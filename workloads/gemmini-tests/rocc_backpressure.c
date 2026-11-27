/*
 * rocc_backpressure - issue RoCC commands faster than Gemmini drains them.
 *
 * 64 back-to-back MVOUTs of one 16x16 tile overflow the 4-entry store
 * queue, so the core must stall on RoCC backpressure (gem5 stat
 * system.gemmini.stalls > 0). Every copy is then checked byte for byte;
 * exit 0 means all landed.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#ifndef BAREMETAL
#include <sys/mman.h>
#endif

#include "include/gemmini_testutils.h"

#define COPIES 64

static elem_t In[DIM][DIM] row_align(1);
static elem_t Out[COPIES][DIM][DIM] row_align(1);

int main(void)
{
#ifndef BAREMETAL
    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
        perror("mlockall failed");
        exit(1);
    }
#endif

    for (size_t i = 0; i < DIM; ++i)
        for (size_t j = 0; j < DIM; ++j)
            In[i][j] = (elem_t)(i * DIM + j);

    gemmini_flush(0);
    gemmini_config_ld(DIM * sizeof(elem_t));
    gemmini_config_st(DIM * sizeof(elem_t));
    gemmini_mvin(In, 0);

    for (size_t n = 0; n < COPIES; ++n)
        gemmini_mvout(Out[n], 0);
    gemmini_fence();

    for (size_t n = 0; n < COPIES; ++n)
        if (!is_equal(In, Out[n])) {
            printf("copy %zu differs\n", n);
            exit(1);
        }
    exit(0);
}
