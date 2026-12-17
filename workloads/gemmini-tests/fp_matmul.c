// One full mesh tile. The guest CPU models each PE, including the first
// hop's D input. An FP32 dot product rounded only at the end is not equivalent.
#include "include/gemmini.h"

static elem_t a[DIM][DIM] row_align(1);
static elem_t b[DIM][DIM] row_align(1);
static elem_t d[DIM][DIM] row_align(1);
static elem_t out[DIM][DIM] row_align(1);
static acc_t full[DIM][DIM] row_align_acc(1);

int main(void)
{
    const uint32_t acc = 1u << 31;
    const float half_ulp = ldexpf(1.f, -ELEM_T_SIG_BITS);
    const scale_t factor = LOAD_SCALE(1.5f);
    for (int i = 0; i < DIM; ++i)
        for (int j = 0; j < DIM; ++j) {
            // Row zero lands exactly halfway between representable values,
            // with both even and odd retained significands.
            a[i][j] = encode(i ? (i - j) / 7.f : (j == 0 ? half_ulp : 0.f));
            b[i][j] = encode(i ? (j - 2*i) / 13.f : 1.f);
            d[i][j] = encode(i ? (j - i) / 3.f : 1.f + (j & 1)*2*half_ulp);
        }

    gemmini_flush(0);
    gemmini_config_ld(sizeof a[0]);
    gemmini_mvin(a, 0);
    gemmini_mvin(d, 2*DIM);
    gemmini_extended_config_ld(sizeof b[0], factor);
    gemmini_mvin(b, DIM);
    // Keep row zero at unit scale for the tie cases.
    gemmini_config_ld(sizeof b[0]);
    gemmini_extended_mvin(b, DIM, DIM, 1);
#ifdef FP_OS
    gemmini_config_ex(OUTPUT_STATIONARY, NO_ACTIVATION, 0);
    gemmini_preload(2*DIM, acc);
    gemmini_compute_preloaded(0, DIM);
#else
    gemmini_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0);
    gemmini_preload(DIM, acc);
    gemmini_compute_preloaded(0, 2*DIM);
#endif
    gemmini_config_st(sizeof full[0]);
    gemmini_mvout(full, acc | (1u << 29));
    gemmini_extended_config_st(sizeof out[0], RELU, -1.25f);
    gemmini_mvout(out, acc);
    gemmini_fence();

    for (int i = 0; i < DIM; ++i)
        for (int j = 0; j < DIM; ++j) {
            elem_t p = d[i][j];
            for (int k = 0; k < DIM; ++k) {
                elem_t weight = k ? MVIN_SCALE(b[k][j], factor) : b[k][j];
                p = pe_mac(a[i][k], weight, p);
            }
            float value = decode(p);
            elem_t expected = ACC_SCALE(value < 0 ? 0.f : value, -1.25f);
            if (acc_t_to_acc_t_bits(full[i][j]) != acc_t_to_acc_t_bits(value) ||
                elem_t_to_elem_t_bits(out[i][j]) != elem_t_to_elem_t_bits(expected)) {
                printf("fp_matmul[%d,%d] acc=%08x expected=%08x out=%x expected=%x\n",
                       i, j, acc_t_to_acc_t_bits(full[i][j]), acc_t_to_acc_t_bits(value),
                       elem_t_to_elem_t_bits(out[i][j]), elem_t_to_elem_t_bits(expected));
                return 1;
            }
        }
    return 0;
}
