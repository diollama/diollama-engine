/* One scalar object per operation. The enclosing harness owns both counters. */
#include <fenv.h>
#include "scalar.inc"

enum operation {
    QUANT, DOT, SOFTMAX, COPY, DEQUANT, RMS, ROPE, SILU, TO_FLOAT, TO_HALF
};
_Static_assert(CAL_KERNEL >= QUANT && CAL_KERNEL <= TO_HALF, "unknown kernel");

struct kernel_ctx {
    void *x, *y, *out, *scratch;
    uint64_t length;
};

union buffer {
    float f[2048];
    ggml_fp16_t h[2048];
    block_q8_0 q[2048 / QK8_0];
    double sum;
};

static _Alignas(64) union buffer x, y, out, scratch;
static _Alignas(64) struct kernel_ctx ctx;

__attribute__((noinline)) void kernel(void *opaque)
{
    const struct kernel_ctx *c = opaque;
    const int n = (int)c->length;

    switch (CAL_KERNEL) {
    case QUANT:
        quantize_row_q8_0_ref(c->x, c->out, n);
        break;
    case DOT:
        ggml_vec_dot_q8_0_q8_0_generic(n, c->out, 0, c->x, 0, c->y, 0, 1);
        break;
    case SOFTMAX:
        /* The fixed input contains every residue, so max is 63/32. */
        *(double *)c->scratch = ggml_vec_soft_max_f32(n, c->out, c->x, 63.0f/32);
        break;
    case COPY:
        memcpy(c->out, c->x, n * sizeof(float));
        break;
    case DEQUANT:
        dequantize_row_q8_0(c->x, c->out, n);
        break;
    case RMS:
        rms(n, c->x, c->out, 1e-5f);
        break;
    case ROPE:
        rope(n, c->x, c->out, c->scratch, 10000.0f);
        break;
    case SILU:
        ggml_vec_silu_f32(n, c->out, c->x);
        break;
    case TO_FLOAT:
        ggml_fp16_to_fp32_row(c->x, c->out, n);
        break;
    case TO_HALF:
        ggml_fp32_to_fp16_row(c->x, c->out, n);
        break;
    }
}

static void restore(int n)
{
    memset(&x, 0, sizeof(x));
    memset(&y, 0, sizeof(y));
    memset(&out, 0, sizeof(out));
    for (int i = 0; i < n; ++i)
        scratch.f[i] = ((17*i + 3) % 127 - 63) / 32.0f;
    if (CAL_KERNEL == DOT || CAL_KERNEL == DEQUANT)
        quantize_row_q8_0_ref(scratch.f, x.q, n);
    else if (CAL_KERNEL == TO_FLOAT)
        ggml_fp32_to_fp16_row(scratch.f, x.h, n);
    else
        memcpy(x.f, scratch.f, n * sizeof(float));

    const float first = scratch.f[0];
    memmove(scratch.f, scratch.f + 1, (n - 1) * sizeof(float));
    scratch.f[n - 1] = first;
    if (CAL_KERNEL == DOT)
        quantize_row_q8_0_ref(scratch.f, y.q, n);
    else
        memcpy(y.f, scratch.f, n * sizeof(float));
    memset(&scratch, 0, sizeof(scratch));
}

/* Call once outside the ROI, then measure exactly one kernel(return_value). */
void *kernel_prepare(uint64_t length)
{
    if ((length != 896 && length != 2048) || fesetround(FE_TONEAREST))
        return NULL;
    if (CAL_KERNEL == DOT)
        for (int i = 0; i < (1 << 16); ++i)
            ggml_table_f32_f16[i] = GGML_COMPUTE_FP16_TO_FP32(i);
    ctx = (struct kernel_ctx){ &x, &y, &out, &scratch, length };
    restore((int)length);
    kernel(&ctx);
    restore((int)length);
    if (feclearexcept(FE_ALL_EXCEPT))
        return NULL;
    return &ctx;
}
