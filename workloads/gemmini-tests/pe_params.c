// What a parameter of GemminiArrayConfig changes in the array, for RTL built with it and for a
// DioLlama Studio design of the same parameter: "VALUE <name> <hash> <first> <last>" of the whole
// accumulator rows a pass leaves, and "CALIB <name>_<n> <cycles>" as calib_micro prints them.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#ifndef BAREMETAL
#include <sys/mman.h>
#endif
#include "include/gemmini_testutils.h"

#define TILES 8
#define ACC ((uint32_t)1 << 31)
#define FULL ((uint32_t)1 << 29)
#define ACCUMULATE ((uint32_t)1 << 30)

static elem_t A[TILES][DIM][DIM] row_align(1);
static elem_t W[TILES][DIM][DIM] row_align(1);
static acc_t Out[TILES][DIM][DIM] row_align_acc(1);

static void config_ex(int dataflow)
{
    gemmini_extended_config_ex(dataflow, NO_ACTIVATION, 0, 1, dataflow == OUTPUT_STATIONARY, 0);
}

// One weight tile, or under OS one start value, loaded for each pass.
static void passes(int n)
{
    for (int i = 0; i < n; i++) {
        gemmini_preload(TILES * DIM + (i % TILES) * DIM, ACC | ((i % TILES) * DIM));
        gemmini_compute_preloaded((i % TILES) * DIM, GARBAGE_ADDR);
    }
}

static void os_passes(int n)
{
    for (int i = 0; i < n; i++) {
        gemmini_preload_zeros(ACC | ((i % TILES) * DIM));
        gemmini_compute_preloaded((i % TILES) * DIM, TILES * DIM + (i % TILES) * DIM);
    }
}

// The same weights again: nothing is loaded into the array.
static void again(int n)
{
    gemmini_preload(TILES * DIM, ACC);
    gemmini_compute_preloaded(0, GARBAGE_ADDR);
    for (int i = 1; i < n; i++) {
        gemmini_preload(GARBAGE_ADDR, ACC | ACCUMULATE);
        gemmini_compute_accumulated((i % TILES) * DIM, GARBAGE_ADDR);
    }
}

typedef void (*pattern_fn)(int);

static void values(const char *name)
{
    gemmini_extended_config_st(DIM * sizeof(acc_t), NO_ACTIVATION, ACC_SCALE_IDENTITY);
    for (int t = 0; t < TILES; t++)
        gemmini_mvout(Out[t], ACC | FULL | (t * DIM));
    gemmini_fence();
    uint32_t hash = 2166136261u;
    for (int t = 0; t < TILES; t++)
        for (int i = 0; i < DIM; i++)
            for (int j = 0; j < DIM; j++)
                hash = (hash ^ (uint32_t)Out[t][i][j]) * 16777619u;
    printf("VALUE %s %lu %ld %ld\n", name, (unsigned long)hash, (long)Out[0][0][0],
           (long)Out[TILES - 1][DIM - 1][DIM - 1]);
}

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
    // The first tiles make the largest sums there are, the others use every bit of the inputs.
    uint32_t seed = 1;
    for (int t = 0; t < TILES; t++)
        for (int i = 0; i < DIM; i++)
            for (int j = 0; j < DIM; j++) {
                seed = seed * 1103515245u + 12345u;
                A[t][i][j] = t < 2 ? 127 : (elem_t)(seed >> 16);
                W[t][i][j] = t < 2 ? (t ? -128 : 127) : (elem_t)(seed >> 24);
            }

    gemmini_flush(0);
    gemmini_config_ld(DIM * sizeof(elem_t));
    config_ex(WEIGHT_STATIONARY);
    for (int t = 0; t < TILES; t++) {
        gemmini_mvin(A[t], t * DIM);
        gemmini_mvin(W[t], TILES * DIM + t * DIM);
    }
    gemmini_fence();

    static const int sizes[] = {1, 4, 8, 16, 32};
    for (int s = 0; s < 5; s++)
        measure("ws", passes, sizes[s]);
    values("ws");
    for (int s = 0; s < 5; s++)
        measure("ws_again", again, sizes[s]);
    values("ws_again");
    config_ex(OUTPUT_STATIONARY);
    for (int s = 0; s < 5; s++)
        measure("os", os_passes, sizes[s]);
    values("os");
#ifdef PE_BOUNDARIES
    // One nonzero product per dot. At four discarded bits, +/-8 tie
    // toward zero and +/-24 away. Only the latter cross the acc_t limits
    // after rounding. Keep this separate from the recorded passes above.
    static const int products[] = {8, -8, 24, -24};
    for (int i = 0; i < DIM; i++)
        for (int j = 0; j < DIM; j++) {
            A[0][i][j] = j == 0;
            W[0][i][j] = i == 0 ? products[j % 4] : 0;
            Out[0][i][j] = i == 0 ? 0 : (j % 2 ? INT32_MIN + 24 : INT32_MAX - 24);
        }
    config_ex(WEIGHT_STATIONARY);
    gemmini_config_ld(DIM * sizeof(elem_t));
    gemmini_mvin(A[0], 0);
    gemmini_mvin(W[0], TILES * DIM);
    gemmini_config_ld(DIM * sizeof(acc_t));
    gemmini_mvin(Out[0], ACC);
    gemmini_fence();
    const uint64_t start = read_cycles();
    gemmini_preload(TILES * DIM, ACC | ACCUMULATE);
    gemmini_compute_preloaded(0, GARBAGE_ADDR);
    gemmini_fence();
    printf("CALIB boundary_1 %llu\n", (unsigned long long)(read_cycles() - start));
    gemmini_mvout(Out[0], ACC | FULL);
    gemmini_fence();
    for (int i = 0; i < 2; i++)
        printf("VALUE %s %ld %ld %ld %ld\n", i ? "overflow" : "tie",
               (long)Out[0][i][0], (long)Out[0][i][1], (long)Out[0][i][2], (long)Out[0][i][3]);
#endif
    printf("CALIB done 0\n");
    exit(0);
}
