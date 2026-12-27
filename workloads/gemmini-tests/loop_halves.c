// LOOP_WS with A and B of a loop in the same half of the scratchpad, as the loops choose when a program
// names none, and in opposite halves, which a program can name (a_spad_id, b_spad_id).
// Tiles of J x K blocks: in the base a B larger than a bank reaches into A's, and a smaller one does not.
// "CALIB <name>_<n> <cycles>" as calib_micro prints them; VALUE is a hash of C.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#ifndef BAREMETAL
#include <sys/mman.h>
#endif
#include "include/gemmini_testutils.h"

#define I 1
#define MOST 448 /* blocks of B: 1 3/4 banks */

static elem_t A[I * DIM * 56 * DIM] row_align(1);
static elem_t B[MOST * DIM * DIM] row_align(1);
static acc_t C[I * DIM * 16 * DIM] row_align_acc(1);

static void fill(elem_t *to, unsigned bytes, uint64_t x)
{
    for (unsigned i = 0; i < bytes / 8; i++) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        ((uint64_t *)to)[i] = x;
    }
}

static void loops(int n, int apart, int J, int K)
{
    for (int i = 0; i < n; i++) {
        const int a = apart ? 1 + i % 2 : 0, b = apart ? 2 - i % 2 : 0;
        gemmini_loop_ws(I, J, K, 0, 0, 0, A, B, NULL, i == n - 1 ? (void *)C : NULL,
                        K * DIM, J * DIM, 0, J * DIM, false, false, true, false, i != 0, NO_ACTIVATION, a, b, false);
    }
}

static void measure(const char *name, int apart, int n, int J, int K)
{
    uint64_t cycles = 0;
    for (int rep = 0; rep < 2; rep++) {
        gemmini_fence();
        const uint64_t start = read_cycles();
        loops(n, apart, J, K);
        gemmini_fence();
        cycles = read_cycles() - start;
    }
    uint32_t hash = 2166136261u;
    for (int i = 0; i < I * DIM * J * DIM; i++)
        hash = (hash ^ (uint32_t)C[i]) * 16777619u;
    printf("CALIB %s_%dx%d_%d %llu\n", name, J, K, n, (unsigned long long)cycles);
    printf("VALUE %s_%dx%d_%d %u\n", name, J, K, n, (unsigned)hash);
}

int main(void)
{
#ifndef BAREMETAL
    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
        perror("mlockall failed");
        exit(1);
    }
#endif
    fill(A, sizeof A, 88172645463325252u);
    fill(B, sizeof B, 1181783497276652981u);

    gemmini_flush(0);
    gemmini_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0);
    static const int shapes[][2] = {{8, 56}, {4, 56}, {16, 28}};
    for (int s = 0; s < 3; s++) {
        const int J = shapes[s][0], K = shapes[s][1];
        gemmini_fence();
        gemmini_config_st(J * DIM * sizeof(acc_t));
        gemmini_extended3_config_ld(K * DIM * sizeof(elem_t), MVIN_SCALE_IDENTITY, false, 0);
        gemmini_extended3_config_ld(J * DIM * sizeof(elem_t), MVIN_SCALE_IDENTITY, false, 1);
        gemmini_extended3_config_ld(0, MVIN_SCALE_IDENTITY, false, 2);
        measure("same_half", 0, 4, J, K);
        measure("opposite", 1, 4, J, K);
    }
    printf("CALIB done 0\n");
    exit(0);
}
