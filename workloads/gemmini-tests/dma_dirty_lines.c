/*
 * dma_dirty_lines - let Gemmini read lines that the L1 data caches hold dirty.
 *
 * Every MVIN row lies in its own cache line, so the DMA keeps as many cache
 * cleans in flight as it has read IDs, faster than an L1 can write the lines
 * back. Meanwhile hart 0 evicts dirty lines of its own and MVOUTs write.
 * No clean may be lost: each row is stored again and compared.
 * THREADS > 1 leaves the dirty lines in several L1s.
 */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>

#include "include/gemmini_testutils.h"

#ifndef THREADS
#define THREADS 1
#endif
#define LINE 64
#define BLOCKS 8
#define LINES (BLOCKS * DIM)
#define ROUNDS 8

static elem_t In[LINES][LINE] __attribute__((aligned(LINE)));
static elem_t Out[LINES][DIM] row_align(1);
static volatile uint8_t Evict[2 * 16384] __attribute__((aligned(LINE)));
static int round_no;

static elem_t value(size_t line, size_t j)
{
    return (elem_t)(line * 7 + j + round_no * 31);
}

static void *dirty(void *arg)
{
    const size_t first = (size_t)arg * LINES / THREADS;

    for (size_t i = first; i < first + LINES / THREADS; ++i)
        for (size_t j = 0; j < DIM; ++j)
            In[i][j] = value(i, j);
    return NULL;
}

int main(void)
{
    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
        perror("mlockall failed");
        return 1;
    }
    gemmini_flush(0);
    gemmini_config_ld(LINE);
    gemmini_config_st(DIM * sizeof(elem_t));

    for (round_no = 0; round_no < ROUNDS; ++round_no) {
        pthread_t thread[THREADS];

        for (size_t t = 1; t < THREADS; ++t)
            if (pthread_create(&thread[t], NULL, dirty, (void *)t) != 0)
                return 1;
        dirty(NULL);
        for (size_t t = 1; t < THREADS; ++t)
            pthread_join(thread[t], NULL);

        gemmini_fence();
        for (size_t b = 0; b < BLOCKS; ++b) {
            gemmini_mvin(In[b * DIM], b * DIM);
            gemmini_mvout(Out[b * DIM], b * DIM);
        }
        for (size_t i = 0; i < sizeof(Evict); i += LINE)
            Evict[i] = (uint8_t)round_no;
        gemmini_fence();

        for (size_t i = 0; i < LINES; ++i)
            for (size_t j = 0; j < DIM; ++j)
                if (Out[i][j] != value(i, j)) {
                    printf("round %d line %zu differs\n", round_no, i);
                    return 1;
                }
    }
    puts("dirty lines ok");
    return 0;
}
