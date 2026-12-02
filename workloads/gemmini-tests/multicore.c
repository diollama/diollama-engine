// Multi-core bare-metal check (gem5 --bare-metal --num-cores N, N >= 2).
// Hart 0 runs a tiled WS matmul on Gemmini while harts 1..N-1 compute
// private sums. Hart 1 also issues a Gemmini command, which must trap as
// an illegal instruction: the RoCC port is wired to core 0 only.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "include/gemmini_testutils.h"
#include "diollama_mc.h"

#define MAT (2 * DIM)
#define SUM_TERMS 4000
#define MAX_HARTS 64
#define ILLEGAL_INSTRUCTION 2

static elem_t A[MAT][MAT] row_align(1);
static elem_t B[MAT][MAT] row_align(1);
static elem_t C[MAT][MAT] row_align(1);
static elem_t gold[MAT][MAT];

static volatile uint64_t arrived, finished;
static volatile int64_t sums[MAX_HARTS];
volatile uint64_t diollama_trap_save[2];

// Records mcause in diollama_trap_save[1] and resumes after the faulting
// 4-byte instruction. t0 is kept in mscratch and t1 in diollama_trap_save[0].
__asm__(".text\n.align 4\n.globl diollama_trap\ndiollama_trap:\n"
        "  csrw mscratch, t0\n  la t0, diollama_trap_save\n  sd t1, 0(t0)\n"
        "  csrr t1, mcause\n  sd t1, 8(t0)\n  csrr t1, mepc\n"
        "  addi t1, t1, 4\n  csrw mepc, t1\n  ld t1, 0(t0)\n"
        "  csrr t0, mscratch\n  mret\n");
void diollama_trap(void);

static int64_t private_sum(uint64_t hart)
{
    int64_t s = 0;
    for (int64_t i = 0; i < SUM_TERMS; i++)
        s += (i * (int64_t)hart) ^ i;
    return s;
}

void diollama_secondary(uint64_t hart)
{
    __atomic_fetch_add(&arrived, 1, __ATOMIC_ACQ_REL);
    if (hart == 1) {
        __asm__ volatile("csrw mtvec, %0" ::"r"(diollama_trap));
        gemmini_flush(0);
    }
    if (hart < MAX_HARTS)
        sums[hart] = private_sum(hart);
    __atomic_fetch_add(&finished, 1, __ATOMIC_ACQ_REL);
    for (;;)
        __asm__ volatile("wfi");
}

int main(void)
{
    diollama_release_secondaries();

    for (int i = 0; i < MAT; i++)
        for (int j = 0; j < MAT; j++) {
            A[i][j] = (elem_t)((i * 3 + j) % 7 - 3);
            B[i][j] = (elem_t)((i + j * 5) % 9 - 4);
        }
    for (int i = 0; i < MAT; i++)
        for (int j = 0; j < MAT; j++) {
            acc_t s = 0;
            for (int k = 0; k < MAT; k++)
                s += (acc_t)A[i][k] * B[k][j];
            gold[i][j] = s > elem_t_max ? elem_t_max :
                         s < elem_t_min ? elem_t_min : (elem_t)s;
        }

    gemmini_flush(0);
    tiled_matmul_auto(MAT, MAT, MAT, (elem_t *)A, (elem_t *)B, NULL,
                      (elem_t *)C, MAT, MAT, MAT, MAT,
                      MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                      MVIN_SCALE_IDENTITY, NO_ACTIVATION, ACC_SCALE_IDENTITY,
                      0, false, false, false, false, false, 0, WS);
    gemmini_fence();

    int ok = 1;
    for (int i = 0; i < MAT; i++)
        for (int j = 0; j < MAT; j++)
            if (C[i][j] != gold[i][j])
                ok = 0;
    if (!ok)
        printf("DIOLLAMA_MC matmul mismatch\n");

    // Every released hart counts itself in before it finishes, so once
    // the counts agree and stay put no hart is still on its way.
    uint64_t seen;
    do {
        seen = arrived;
        for (volatile int spin = 0; spin < 20000; spin++)
            ;
    } while (seen == 0 || finished != seen || arrived != seen);

    for (uint64_t hart = 1; hart <= seen && hart < MAX_HARTS; hart++)
        if (sums[hart] != private_sum(hart)) {
            printf("DIOLLAMA_MC hart %lu sum mismatch\n", (unsigned long)hart);
            ok = 0;
        }
    const uint64_t cause = diollama_trap_save[1];
    if (cause != ILLEGAL_INSTRUCTION) {
        printf("DIOLLAMA_MC hart 1 RoCC mcause=%lu, want %d\n",
               (unsigned long)cause, ILLEGAL_INSTRUCTION);
        ok = 0;
    }
    printf("DIOLLAMA_MC harts=%lu rocc_trap_mcause=%lu %s\n",
           (unsigned long)(seen + 1), (unsigned long)cause,
           ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
