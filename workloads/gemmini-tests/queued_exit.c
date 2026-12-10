/*
 * queued_exit - one LOOP_WS that is still queued in the RoCC frontend at a cut.
 *
 * Configures Gemmini and the LOOP_WS registers, waits until the accelerator
 * is idle, then posts one LOOP_WS (a DIM x DIM x DIM matmul). Run with
 * configs/soc/riscv_gemmini_se.py --bare-metal --trace trace.json
 * --dio-qa-stop-after-post LOOP_WS: gem5 exits right after the frontend
 * queues that post, so the trace marks exactly one unfinished command,
 * the LOOP_WS, as queued. Without the flag the matmul completes and is
 * checked; exit 0 means it matched.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#ifndef BAREMETAL
#include <sys/mman.h>
#endif

#include "include/gemmini_testutils.h"

static elem_t A[DIM][DIM] row_align(1);
static elem_t B[DIM][DIM] row_align(1);
static elem_t C[DIM][DIM] row_align(1);

int main(void)
{
#ifndef BAREMETAL
    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
        perror("mlockall failed");
        exit(1);
    }
#endif

    for (size_t i = 0; i < DIM; ++i)
        for (size_t j = 0; j < DIM; ++j) {
            A[i][j] = (elem_t)((i + j) % 3);
            B[i][j] = (elem_t)((i * 2 + j) % 3);
        }

    gemmini_flush(0);
    gemmini_extended_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0, 1, false, false);
    gemmini_extended_config_st(DIM * sizeof(elem_t), NO_ACTIVATION, ACC_SCALE_IDENTITY);
    gemmini_extended3_config_ld(DIM * sizeof(elem_t), MVIN_SCALE_IDENTITY, false, 0);
    gemmini_extended3_config_ld(DIM * sizeof(elem_t), MVIN_SCALE_IDENTITY, false, 1);
    gemmini_extended3_config_ld(0, MVIN_SCALE_IDENTITY, false, 2);

    /* The LOOP_WS configuration registers, as gemmini_loop_ws writes them. */
    ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, 0, ((uint64_t)1 << 32) | ((uint64_t)1 << 16) | 1,
                             k_LOOP_WS_CONFIG_BOUNDS)
    ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, A, B, k_LOOP_WS_CONFIG_ADDRS_AB)
    ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, NULL, C, k_LOOP_WS_CONFIG_ADDRS_DC)
    ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, DIM, DIM, k_LOOP_WS_CONFIG_STRIDES_AB)
    ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, DIM, DIM, k_LOOP_WS_CONFIG_STRIDES_DC)

    /* Drain the frontend queue so the LOOP_WS is the only queued command. */
    gemmini_fence();

    /* ex_accumulate (bit 0): no bias, as sp_tiled_matmul_ws passes with D == NULL. */
    ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, 1, 0, k_LOOP_WS)
    gemmini_fence();

    for (size_t i = 0; i < DIM; ++i)
        for (size_t j = 0; j < DIM; ++j) {
            int32_t sum = 0;
            for (size_t k = 0; k < DIM; ++k)
                sum += A[i][k] * B[k][j];
            const elem_t want = sum > elem_t_max ? elem_t_max : (elem_t)sum;
            if (C[i][j] != want) {
                printf("C[%zu][%zu] = %d, expected %d\n", i, j, C[i][j], want);
                exit(1);
            }
        }
    exit(0);
}
