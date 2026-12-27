// LOOP_WS with A and B of a loop in the same half of the scratchpad, as the loops choose when a program
// names none, and in opposite halves, which a program can name (a_spad_id, b_spad_id).
// The tile is that of a token of an LLM: B is larger than a bank, so in the base it reaches into A's.
// "CALIB <name>_<n> <cycles>" as calib_micro prints them; VALUE is a hash of C.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#ifndef BAREMETAL
#include <sys/mman.h>
#endif
#include "include/gemmini_testutils.h"

#define I 1
#define J 8
#define K 56

static elem_t A[I * DIM][K * DIM] row_align(1);
static elem_t B[K * DIM][J * DIM] row_align(1);
static acc_t C[I * DIM][J * DIM] row_align_acc(1);

static void fill(elem_t *to, unsigned bytes, uint64_t x)
{
    for (unsigned i = 0; i < bytes / 8; i++) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        ((uint64_t *)to)[i] = x;
    }
}

static void loops(int n, int apart)
{
    for (int i = 0; i < n; i++) {
        const int a = apart ? 1 + i % 2 : 0, b = apart ? 2 - i % 2 : 0;
        gemmini_loop_ws(I, J, K, 0, 0, 0, A, B, NULL, i == n - 1 ? (void *)C : NULL,
                        K * DIM, J * DIM, 0, J * DIM, false, false, true, false, i != 0, NO_ACTIVATION, a, b, false);
    }
}

static void measure(const char *name, int apart, int n)
{
    uint64_t cycles = 0;
    for (int rep = 0; rep < 2; rep++) {
        gemmini_fence();
        const uint64_t start = read_cycles();
        loops(n, apart);
        gemmini_fence();
        cycles = read_cycles() - start;
    }
    uint32_t hash = 2166136261u;
    for (int i = 0; i < I * DIM; i++)
        for (int j = 0; j < J * DIM; j++)
            hash = (hash ^ (uint32_t)C[i][j]) * 16777619u;
    printf("CALIB %s_%d %llu\n", name, n, (unsigned long long)cycles);
    printf("VALUE %s_%d %u\n", name, n, (unsigned)hash);
}

int main(void)
{
#ifndef BAREMETAL
    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
        perror("mlockall failed");
        exit(1);
    }
#endif
    fill(A[0], sizeof A, 88172645463325252u);
    fill(B[0], sizeof B, 1181783497276652981u);

    gemmini_flush(0);
    gemmini_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0);
    gemmini_config_st(J * DIM * sizeof(acc_t));
    gemmini_extended3_config_ld(K * DIM * sizeof(elem_t), MVIN_SCALE_IDENTITY, false, 0);
    gemmini_extended3_config_ld(J * DIM * sizeof(elem_t), MVIN_SCALE_IDENTITY, false, 1);
    gemmini_extended3_config_ld(0, MVIN_SCALE_IDENTITY, false, 2);

    for (int n = 1; n <= 4; n *= 2) {
        measure("same_half", 0, n);
        measure("opposite", 1, n);
    }
    printf("CALIB done 0\n");
    exit(0);
}
