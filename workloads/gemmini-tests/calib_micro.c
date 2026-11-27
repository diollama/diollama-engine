// Directed timing micro-benchmarks for calibrating the SoCmulator Gemmini
// model against RTL. Each pattern runs twice (the first warms the caches);
// the second run's cycles, from issue to the end of a fence, are printed as
// "CALIB <name> <cycles>".
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#ifndef BAREMETAL
#include <sys/mman.h>
#endif
#include "include/gemmini_testutils.h"

#define TILES 32

static elem_t A[TILES][DIM][DIM] row_align(1);
static elem_t C[TILES][DIM][DIM] row_align(1);
static acc_t Cacc[TILES][DIM][DIM] row_align_acc(1);

static void mvin_tiles(int n)
{
    for (int i = 0; i < n; i++)
        gemmini_mvin(A[i], i * DIM);
}

static void mvout_tiles(int n)
{
    for (int i = 0; i < n; i++)
        gemmini_mvout(C[i], i * DIM);
}

static void mvin_acc_tiles(int n)
{
    const uint32_t acc = (uint32_t)1 << 31;
    for (int i = 0; i < n; i++)
        gemmini_mvin(Cacc[i], acc | (i * DIM));
}

static void mvout_acc_tiles(int n)
{
    const uint32_t acc = (uint32_t)1 << 31;
    for (int i = 0; i < n; i++)
        gemmini_mvout(C[i], acc | (i * DIM));
}

// WS: one weight tile preloaded per compute, A from SPAD, C into ACC.
static void ws_compute(int n)
{
    const uint32_t acc = (uint32_t)1 << 31;
    for (int i = 0; i < n; i++) {
        gemmini_preload(TILES * DIM + (i % 4) * DIM, acc | ((i % 8) * DIM));
        gemmini_compute_preloaded(i % TILES * DIM, GARBAGE_ADDR);
    }
}

// WS: same weights, accumulate into one ACC tile (no new preload).
static void ws_accumulate(int n)
{
    const uint32_t acc = (uint32_t)1 << 31;
    gemmini_preload(TILES * DIM, acc);
    gemmini_compute_preloaded(0, GARBAGE_ADDR);
    for (int i = 1; i < n; i++) {
        gemmini_preload(GARBAGE_ADDR, acc | ((uint32_t)1 << 30));
        gemmini_compute_accumulated(i % TILES * DIM, GARBAGE_ADDR);
    }
}

static void configs(int n)
{
    for (int i = 0; i < n; i++)
        gemmini_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0);
}

typedef void (*pattern_fn)(int);

static void measure(const char *name, pattern_fn fn, int n)
{
    uint64_t cycles = 0;
    for (int rep = 0; rep < 2; rep++) {
        gemmini_fence();
        const uint64_t start = read_cycles();
        fn(n);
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
            for (int j = 0; j < DIM; j++) {
                A[t][i][j] = (elem_t)((t + i * 3 + j) % 7 - 3);
                Cacc[t][i][j] = (acc_t)(t + i - j);
            }

    gemmini_flush(0);
    gemmini_config_ld(DIM * sizeof(elem_t));
    gemmini_config_st(DIM * sizeof(elem_t));
    gemmini_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0);

    const int sizes[] = {1, 4, 16, 32};
    for (int s = 0; s < 4; s++)
        measure("mvin", mvin_tiles, sizes[s]);
    for (int s = 0; s < 4; s++)
        measure("mvout", mvout_tiles, sizes[s]);
    for (int s = 0; s < 4; s++)
        measure("configex", configs, sizes[s]);

    // Weights for the compute patterns sit right above the A tiles.
    for (int w = 0; w < 4; w++)
        gemmini_mvin(A[w], TILES * DIM + w * DIM);
    gemmini_fence();
    for (int s = 0; s < 4; s++)
        measure("ws_compute", ws_compute, sizes[s]);
    for (int s = 0; s < 4; s++)
        measure("ws_accumulate", ws_accumulate, sizes[s]);

    gemmini_config_ld(DIM * sizeof(acc_t));
    for (int s = 0; s < 3; s++)
        measure("mvin_acc", mvin_acc_tiles, sizes[s]);
    for (int s = 0; s < 3; s++)
        measure("mvout_acc", mvout_acc_tiles, sizes[s]);
    // Keep the original warm-up sequence; add the long-slope endpoints last.
    measure("mvin_acc", mvin_acc_tiles, TILES);
    measure("mvout_acc", mvout_acc_tiles, TILES);

    printf("CALIB done 0\n");
    exit(0);
}
