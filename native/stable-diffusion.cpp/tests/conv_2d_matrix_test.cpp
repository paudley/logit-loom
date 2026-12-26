// Model-free check of the direct-convolution decision (wan-direct-conv-v25).
// The backend is a fake that only answers which operations it supports, so no
// device is opened and nothing is computed or allocated.

#include "core/conv_2d_matrix.h"

#include "ggml-backend-impl.h"

#include <cstdint>
#include <cstdio>

namespace {

struct Limits {
    size_t largest_buffer;
    bool direct_convolution;
};

bool supports_op(ggml_backend_dev_t device, const ggml_tensor* op) {
    const auto* limits = static_cast<const Limits*>(device->context);
    if (op->op == GGML_OP_CONV_2D && !limits->direct_convolution) {
        return false;
    }
    return ggml_nbytes(op) <= limits->largest_buffer;
}

bool exceeds(Limits limits, int64_t side, int64_t input_channels, int64_t output_channels, ggml_type weight_type) {
    ggml_backend_device device{};
    device.iface.supports_op = supports_op;
    device.context           = &limits;
    ggml_backend backend{};
    backend.device = &device;

    ggml_init_params params{};
    params.mem_size   = 4 * ggml_tensor_overhead();
    params.no_alloc   = true;
    ggml_context* ctx = ggml_init(params);
    // The layer pads its input by one on each side before the convolution.
    ggml_tensor* x   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, side + 2, side + 2, input_channels, 1);
    ggml_tensor* w   = ggml_new_tensor_4d(ctx, weight_type, 3, 3, input_channels, output_channels);
    const bool answer = sd_conv_2d_exceeds_matrix(&backend, x, w, 1, 1, 0, 0, 1, 1);
    ggml_free(ctx);
    return answer;
}

int failures = 0;

void expect(bool observed, bool expected, const char* what) {
    if (observed != expected) {
        std::fprintf(stderr, "FAIL: %s: expected %d, observed %d\n", what, expected, observed);
        ++failures;
    }
}

}  // namespace

int main() {
    // 3 * 3 * 288 * 1024 * 1024 two-byte elements.
    constexpr size_t matrix = 5435817984;
    const Limits radv{0xFFFFFFFC, true};
    expect(exceeds(radv, 1024, 288, 288, GGML_TYPE_F16), true, "a matrix over the largest buffer");
    expect(exceeds(radv, 1024, 144, 144, GGML_TYPE_F16), false, "a matrix under the largest buffer");
    expect(exceeds({matrix, true}, 1024, 288, 288, GGML_TYPE_F16), false, "a matrix of exactly the largest buffer");
    expect(exceeds({matrix - 1, true}, 1024, 288, 288, GGML_TYPE_F16), true, "a matrix one byte over the largest buffer");
    // ggml_conv_2d writes a four-byte matrix for BF16 weights.
    expect(exceeds({matrix, true}, 1024, 288, 288, GGML_TYPE_BF16), true, "the matrix of BF16 weights");
    expect(exceeds({0xFFFFFFFC, false}, 1024, 288, 288, GGML_TYPE_F16), false, "a backend without the direct form");

    ggml_init_params params{};
    params.mem_size   = 4 * ggml_tensor_overhead();
    params.no_alloc   = true;
    ggml_context* ctx = ggml_init(params);
    ggml_tensor* x    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1026, 1026, 288, 1);
    ggml_tensor* w    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 288, 288);
    expect(sd_conv_2d_exceeds_matrix(nullptr, x, w, 1, 1, 0, 0, 1, 1), false, "no backend");
    ggml_free(ctx);

    if (failures == 0) {
        std::puts("conv_2d_matrix: ok");
    }
    return failures == 0 ? 0 : 1;
}
