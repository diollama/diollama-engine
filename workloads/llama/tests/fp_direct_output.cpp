#include "matmul.hpp"
#include <cstdio>
#include <sys/mman.h>

int main() {
    constexpr int I = 16, J = 128, K = 16;
    float weights[J*K], input[I*K];
    for (int n = 0; n < J*K; ++n) weights[n] = 1 + n % 11;
    for (int n = 0; n < I*K; ++n) input[n] = 1 + n % 7;

    auto * ctx = ggml_init({3 * ggml_tensor_overhead(), nullptr, true});
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, J);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, I);
    w->data = weights;
    x->data = input;
    auto * op = ggml_mul_mat(ctx, w, x);
    if (op->type != GGML_TYPE_F32 || op->nb[1] != J*sizeof(float)) return 1;

    // SDK 7.4: only the backend may fault in these two pages before direct DMA.
    const size_t bytes = ggml_nbytes(op);
    op->data = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (op->data == MAP_FAILED || !ggml::gemmini::mul_mat(op)) return 2;

    // Small integral products and sums are exact in FP32.
    const auto * out = static_cast<const float *>(op->data);
    for (int i = 0; i < I; ++i) {
        for (int j = 0; j < J; ++j) {
            float expected = 0;
            for (int k = 0; k < K; ++k) expected += input[i*K+k] * weights[j*K+k];
            if (out[i*J+j] != expected) {
                std::fprintf(stderr, "C[%d,%d]: got %g, expected %g\n", i, j, out[i*J+j], expected);
                return 3;
            }
        }
    }
    munmap(op->data, bytes);
    ggml_free(ctx);
}
