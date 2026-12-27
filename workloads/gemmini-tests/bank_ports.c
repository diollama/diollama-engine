// Loads into a scratchpad bank while the array reads it, and into another one: what a second port of
// a bank (sp_singleported = false) is worth. "CALIB <name>_<n> <cycles>" as calib_micro prints them.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#ifndef BAREMETAL
#include <sys/mman.h>
#endif
#include "include/gemmini_testutils.h"

#define TILES 16
#define ACC ((uint32_t)1 << 31)

static elem_t A[TILES][DIM][DIM] row_align(1);
static uint32_t loads; // the bank the loads go to; A is in bank 0 and the weights in bank 1

static void passes(int n)
{
    for (int i = 0; i < n; i++) {
        gemmini_mvin(A[i % TILES], loads * BANK_ROWS + (TILES + i % TILES) * DIM);
        gemmini_preload(BANK_ROWS + (i % TILES) * DIM, ACC | ((i % 8) * DIM));
        gemmini_compute_preloaded((i % TILES) * DIM, GARBAGE_ADDR);
    }
}

static void measure(const char *name, uint32_t bank, int n)
{
    uint64_t cycles = 0;
    loads = bank;
    for (int rep = 0; rep < 2; rep++) {
        gemmini_fence();
        const uint64_t start = read_cycles();
        passes(n);
        gemmini_fence();
        cycles = read_cycles() - start;
    }
    printf("CALIB %s_%d %llu\n", name, n, (unsigned long long)cycles);
}

int main(void)
{
#ifndef BAREMETAL
    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
        perror("mlockall failed");
        exit(1);
    }
#endif
    for (int t = 0; t < TILES; t++)
        for (int i = 0; i < DIM; i++)
            for (int j = 0; j < DIM; j++)
                A[t][i][j] = (elem_t)((t + i * 3 + j) % 7 - 3);

    gemmini_flush(0);
    gemmini_config_ld(DIM * sizeof(elem_t));
    gemmini_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0);
    for (int t = 0; t < TILES; t++) {
        gemmini_mvin(A[t], t * DIM);
        gemmini_mvin(A[t], BANK_ROWS + t * DIM);
    }
    gemmini_fence();

    static const int sizes[] = {4, 16, 32};
    static const char *const names[] = {"load_a_bank", "load_w_bank", "load_other"};
    for (uint32_t bank = 0; bank < 3; bank++)
        for (int s = 0; s < 3; s++)
            measure(names[bank], bank, sizes[s]);
    printf("CALIB done 0\n");
    exit(0);
}
