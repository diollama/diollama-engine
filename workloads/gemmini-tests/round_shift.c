/* make TESTS= LOCAL_TESTS=round_shift CC='riscv64-linux-gnu-gcc -U__linux__'
 * (add -DS2_OS for the bypass case). Avoid the Linux mlockall constructor
 * unsupported by fast-forward; touch each DMA buffer before submitting it. */
#include <stdint.h>
#include <stdio.h>

#include "include/gemmini.h"

static elem_t a[DIM][DIM] row_align(1) = {
    {-128, -127, -9, -7, -5, -3, -1, 0, 1, 2, 3, 5, 7, 9, 126, 127}
};
static elem_t identity[DIM][DIM] row_align(1);
static acc_t out[DIM] __attribute__((aligned(64)));

int main(void)
{
    for (int i = 0; i < DIM; ++i) {
        identity[i][i] = 1;
        ((volatile acc_t *)out)[i] = -1;
    }
    (void)*(volatile elem_t *)a[0];
    gemmini_config_ld(DIM);
    gemmini_mvin(a, 0);
    gemmini_mvin(identity, DIM);
    gemmini_config_st(sizeof(out));
#ifdef S2_OS
    gemmini_config_ex(OUTPUT_STATIONARY, 0, 0);
    gemmini_extended_preload(GARBAGE_ADDR, 0x80000000u, 0, 0, DIM, 1);
    gemmini_extended_compute_preloaded(0, DIM, DIM, 1, DIM, DIM);
#else
    gemmini_config_ex(WEIGHT_STATIONARY, 0, 0);
    gemmini_extended_preload(DIM, 0x80000000u, DIM, DIM, DIM, 1);
    gemmini_extended_compute_preloaded(0, GARBAGE_ADDR, DIM, 1, 0, 0);
#endif
    gemmini_extended_mvout(out, 0xa0000000u, DIM, 1);
    gemmini_fence();
    printf("ACC ");
    for (unsigned i = 0; i < sizeof(out); ++i)
        printf("%02x", ((unsigned char *)out)[i]);
    printf("\n");
    return 0;
}
