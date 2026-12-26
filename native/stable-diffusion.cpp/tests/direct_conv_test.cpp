// Model-free check of direct-conv-v25: builds graphs of the shipped layers and
// reads which form each convolution took. The backend is a fake that only
// answers which operations it supports, so no device is opened and nothing is
// allocated or computed.

#include "model/vae/wan_vae.hpp"

#include "ggml-backend-impl.h"

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>

namespace {

// The largest buffer RADV allows.
constexpr size_t RADV_LARGEST = 0xFFFFFFFC;

struct Limits {
    size_t matrix    = RADV_LARGEST;  // the im2col result
    size_t other     = RADV_LARGEST;  // every other tensor
    bool direct_form = true;
};

bool supports_op(ggml_backend_dev_t device, const ggml_tensor* op) {
    const auto* limits = static_cast<const Limits*>(device->context);
    if (op->op == GGML_OP_CONV_2D && !limits->direct_form) {
        return false;
    }
    const size_t limit = op->op == GGML_OP_IM2COL ? limits->matrix : limits->other;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (op->src[i] != nullptr && ggml_nbytes(op->src[i]) > limit) {
            return false;
        }
    }
    return ggml_nbytes(op) <= limit;
}

struct FakeBackend {
    explicit FakeBackend(Limits limits)
        : limits(limits) {
        device.iface.supports_op = supports_op;
        device.context           = &this->limits;
        backend.device           = &device;
    }
    FakeBackend(const FakeBackend&)            = delete;
    FakeBackend& operator=(const FakeBackend&) = delete;

    Limits limits;
    ggml_backend_device device{};
    ggml_backend backend{};
};

// Metadata only: no tensor data is allocated.
struct Context {
    Context() {
        ggml_init_params params{};
        params.mem_size = 48u << 20;
        params.no_alloc = true;
        ctx             = ggml_init(params);
    }
    ~Context() { ggml_free(ctx); }
    Context(const Context&)            = delete;
    Context& operator=(const Context&) = delete;
    ggml_context* ctx;
};

struct Forms {
    int direct   = 0;
    int matrices = 0;
    int refused  = 0;
};

Forms read_forms(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* output) {
    ggml_cgraph* graph = ggml_new_graph_custom(ctx, 8192, false);
    ggml_build_forward_expand(graph, output);
    Forms forms;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor* node = ggml_graph_node(graph, i);
        forms.direct += node->op == GGML_OP_CONV_2D;
        forms.matrices += node->op == GGML_OP_IM2COL || node->op == GGML_OP_IM2COL_3D;
        forms.refused += !supports_op(backend->device, node);
    }
    return forms;
}

// The image decoder with a width of 144 and one-frame kernels.
Forms decoder(int64_t latent_side, Limits limits) {
    FakeBackend fake(limits);
    Context parameters;
    // The first instance names the parameters; the second reads their shapes as
    // an image VAE file states them.
    WAN::WanVAE names(true, VERSION_QWEN_IMAGE_2_1, false);
    names.init(parameters.ctx, {}, "");
    std::map<std::string, ggml_tensor*> tensors;
    names.get_param_tensors(tensors, "");
    String2TensorStorage file;
    for (auto& [name, tensor] : tensors) {
        TensorStorage stored(name, tensor->type, tensor->ne, ggml_n_dims(tensor), 0, 0);
        if (ggml_n_dims(tensor) == 4 && tensor->ne[0] == 3 && tensor->ne[2] == 3) {
            stored.ne[2] = 1;
        }
        file[name] = stored;
    }
    WAN::WanVAE vae(true, VERSION_QWEN_IMAGE_2_1, false);
    vae.init(parameters.ctx, file, "");

    Context graph;
    GGMLRunnerContext runner;
    runner.ggml_ctx     = graph.ctx;
    runner.backend      = &fake.backend;
    ggml_tensor* latent = ggml_new_tensor_4d(graph.ctx, GGML_TYPE_F32, latent_side, latent_side, 1, 64);
    return read_forms(graph.ctx, &fake.backend, vae.decode(&runner, latent));
}

// Records the form a layer asks its weight adapter for.
struct RecordingAdapter : WeightAdapter {
    ggml_tensor* patch_weight(ggml_context*, ggml_backend_t, ggml_tensor* weight, const std::string&) override {
        return weight;
    }
    ggml_tensor* forward_with_lora(ggml_context*, ggml_backend_t, ggml_tensor* x, ggml_tensor*, ggml_tensor*, const std::string&, ForwardParams params) override {
        direct = params.conv2d.direct;
        return x;
    }
    ggml_tensor* add_lora_to_output(ggml_context*, ggml_backend_t, ggml_tensor*, ggml_tensor*, ggml_tensor* output, const std::string&, ForwardParams) override {
        return output;
    }
    size_t get_extra_graph_size() override { return 0; }

    bool direct = false;
};

bool adapter_asks_for_direct(int64_t side) {
    FakeBackend fake{Limits{}};
    Context context;
    Conv2d layer(288, 288, {3, 3}, {1, 1}, {1, 1});
    layer.init(context.ctx, {}, "");
    auto adapter = std::make_shared<RecordingAdapter>();
    GGMLRunnerContext runner;
    runner.ggml_ctx       = context.ctx;
    runner.backend        = &fake.backend;
    runner.weight_adapter = adapter;
    layer.forward(&runner, ggml_new_tensor_4d(context.ctx, GGML_TYPE_F32, side, side, 288, 1));
    return adapter->direct;
}

bool exceeds(Limits limits) {
    FakeBackend fake(limits);
    Context context;
    ggml_tensor* x = ggml_new_tensor_4d(context.ctx, GGML_TYPE_F32, 1024, 1024, 288, 1);
    ggml_tensor* w = ggml_new_tensor_4d(context.ctx, GGML_TYPE_F16, 3, 3, 288, 288);
    return sd_conv_2d_exceeds_matrix(&fake.backend, x, w, 1, 1, 1, 1, 1, 1);
}

int failures = 0;

void expect(int observed, int expected, const char* what) {
    if (observed != expected) {
        std::fprintf(stderr, "FAIL: %s: expected %d, observed %d\n", what, expected, observed);
        ++failures;
    }
}

}  // namespace

int main() {
    // 1024x1024: two convolutions of 288 input channels need 5,435,817,984 bytes.
    const Forms large = decoder(64, Limits{});
    expect(large.direct, 2, "direct convolutions at 1024x1024");
    expect(large.refused, 0, "steps the device refuses at 1024x1024");
    // 768x768: every matrix fits, so no convolution changes its form.
    const Forms small = decoder(48, Limits{});
    expect(small.direct, 0, "direct convolutions at 768x768");
    expect(small.matrices, large.matrices + 2, "matrix convolutions at 768x768");
    // A device without the direct form keeps the matrix form.
    expect(decoder(64, Limits{RADV_LARGEST, RADV_LARGEST, false}).direct, 0, "direct convolutions on a device without them");

    expect(adapter_asks_for_direct(1024), true, "the form asked of a weight adapter over the limit");
    expect(adapter_asks_for_direct(768), false, "the form asked of a weight adapter under the limit");

    constexpr size_t matrix = 5435817984;
    expect(exceeds({matrix, matrix, true}), false, "a matrix of exactly the limit");
    expect(exceeds({matrix - 1, matrix, true}), true, "a matrix one byte over the limit");
    // Vulkan can write a matrix that its multiplication cannot read.
    expect(exceeds({matrix, matrix - 1, true}), true, "a multiplication that cannot read its matrix");

    if (failures == 0) {
        std::puts("direct_conv: ok");
    }
    return failures == 0 ? 0 : 1;
}
