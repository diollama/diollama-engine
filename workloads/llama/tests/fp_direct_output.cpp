#include "matmul.hpp"
#include "gemmini.h"
#include <cstdio>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {
// Holds `bytes` at the end of a mapping whose next page is unmapped.
void * tail_mapping(size_t bytes) {
    const size_t page = sysconf(_SC_PAGESIZE);
    const size_t span = (bytes + page - 1) / page * page;
    auto * base = static_cast<char *>(mmap(nullptr, span + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (base == MAP_FAILED || munmap(base + span, page) != 0) return nullptr;
    return base + span - bytes;
}

int check(const char * name, int I, int J, int K, bool tail_weights) {
    std::vector<float> input(size_t(I)*K);
    for (size_t n = 0; n < input.size(); ++n) input[n] = 1 + n % 7;
    std::vector<float> own(tail_weights ? 0 : size_t(J)*K);
    auto * weights = tail_weights ? static_cast<float *>(tail_mapping(size_t(J)*K*sizeof(float))) : own.data();
    if (!weights) return 5;
    for (size_t n = 0; n < size_t(J)*K; ++n) weights[n] = 1 + n % 11;

    auto * ctx = ggml_init({3 * ggml_tensor_overhead(), nullptr, true});
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, J);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, I);
    w->data = weights;
    x->data = input.data();
    auto * op = ggml_mul_mat(ctx, w, x);
    ggml_set_name(op, name);
    if (op->type != GGML_TYPE_F32 || op->nb[1] != J*sizeof(float)) return 1;

    // SDK 7.4: only the backend may fault in these pages before direct DMA.
    const size_t bytes = ggml_nbytes(op);
    op->data = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (op->data == MAP_FAILED || !ggml::gemmini::mul_mat(op)) return 2;

    // Small integral products and sums are exact in FP32.
    const auto * out = static_cast<const float *>(op->data);
    for (int i = 0; i < I; ++i) {
        for (int j = 0; j < J; ++j) {
            float expected = 0;
            for (int k = 0; k < K; ++k) expected += input[size_t(i)*K+k] * weights[size_t(j)*K+k];
            if (out[size_t(i)*J+j] != expected) {
                std::fprintf(stderr, "%s C[%d,%d]: got %g, expected %g\n", name, i, j, out[size_t(i)*J+j], expected);
                return 3;
            }
        }
    }
    munmap(op->data, bytes);
    ggml_free(ctx);
    return 0;
}
} // namespace

int main() {
    if (gemmini_hw_config_check(gemmini_hw_config_build()) != GEMMINI_OK) return 4;
    const uint32_t widths[][3] = {{16, 4, 4}, {32, 2, 4}, {12, 2, 4}, {32, 4, 2}, {8, 0x20000001u, 4}};
    for (const auto & w : widths) {
        gemmini_hw_config_t bad = *gemmini_hw_config_build();
        bad.input_bits = w[0]; bad.input_bytes = w[1]; bad.acc_bytes = w[2];
        if (gemmini_hw_config_check(&bad) != GEMMINI_ERR_INVALID_ARGUMENT) return 6;
    }
    if (int rc = check("mm", 16, 128, 16, false)) return rc;
    // B row counts not divisible by DIM. The packed (kq-) B is staged by the backend; at this size malloc maps it alone.
    if (int rc = check("kq-rows", 1, 4096, 17, false)) return 10 + rc;
    if (int rc = check("mm-rows", 1, 17, 1024, true)) return rc;
    return 0;
}
