#include "ggml-backend-impl.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
// Observe the inner CPU backend in this test process. Keep the real CPU kernels.
decltype(ggml_backend_device_i::init_backend) cpu_init;
decltype(ggml_backend_i::graph_compute) cpu_compute;
int submissions = 0;
bool external_pool = false;
std::vector<ggml_op> submitted;

ggml_backend_t observe_cpu(ggml_backend_dev_t dev, const char * params) {
    auto backend = cpu_init(dev, params);
    cpu_compute = backend->iface.graph_compute;
    backend->iface.graph_compute = [](ggml_backend_t cpu, ggml_cgraph * graph) {
        ++submissions;
        submitted.clear();
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            submitted.push_back(ggml_graph_node(graph, i)->op);
        }
        return cpu_compute(cpu, graph);
    };
    return backend;
}

// A plugin team enters the CPU worker directly. Calling the regular backend
// here would silently give the entire graph back to the GGML thread pool.
void check_submission() {
    GGML_ASSERT(submissions == (external_pool ? 0 : 1));
}

void check_matmul(ggml_backend_t backend) {
    ggml_context_ptr ctx(ggml_init({262144, nullptr, false}));
    auto * graph = ggml_new_graph_custom(ctx.get(), 16, false);
    auto * a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 64, 128);
    auto * b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 64, 16);
    for (int i = 0; i < 64 * 16; ++i) ggml_get_data_f32(b)[i] = float(i / 64 + 1);
    auto * y = ggml_scale(ctx.get(), ggml_mul_mat(ctx.get(), a, b), 0.5f);
    auto * indices = ggml_argmax(ctx.get(), y);
    ggml_build_forward_expand(graph, indices);
    for (int run = 0; run < 2; ++run) {
        // Reverse the row order to catch stale values on a reused team.
        for (int i = 0; i < 64 * 128; ++i) {
            ggml_get_data_f32(a)[i] = float(run ? 128 - i / 64 : i / 64 + 1);
        }
        submissions = 0;
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        check_submission();
        for (int i = 0; i < 128 * 16; ++i) {
            const int row = run ? 128 - i % 128 : i % 128 + 1;
            GGML_ASSERT(ggml_get_data_f32(y)[i] == float(32 * row * (i / 128 + 1)));
        }
        for (int i = 0; i < 16; ++i) {
            GGML_ASSERT(static_cast<int32_t *>(indices->data)[i] == (run ? 0 : 127));
        }
    }
}

void check_failure(ggml_backend_t backend) {
    ggml_context_ptr ctx(ggml_init({65536, nullptr, false}));
    auto graph = ggml_new_graph_custom(ctx.get(), 16, false);
    auto input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
    auto fail = ggml_set_name(ggml_sqr(ctx.get(), input), "fail");
    auto output = ggml_scale(ctx.get(), fail, 2.f);
    ggml_build_forward_expand(graph, output);
    ggml_get_data_f32(fail)[0] = 1.f;
    ggml_get_data_f32(output)[0] = -99.f;
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_FAILED);
    GGML_ASSERT(ggml_get_data_f32(output)[0] == -99.f);
    GGML_ASSERT(fail->op == GGML_OP_SQR);
}

void check_workspace_reuse(ggml_backend_t backend) {
    // The graph owns its tensors. Only the plugin workspace uses the CPU allocator.
    auto * buft = ggml_backend_cpu_buffer_type();
    static auto alloc = buft->iface.alloc_buffer;
    static ggml_backend_buffer_t scratch;
    scratch = nullptr;
    buft->iface.alloc_buffer = [](ggml_backend_buffer_type_t type, size_t bytes) {
        GGML_ASSERT(!scratch);
        scratch = alloc(type, bytes);
        return scratch;
    };
    auto run = [backend](int length) {
        ggml_context_ptr ctx(ggml_init({65536, nullptr, false}));
        auto * graph = ggml_new_graph_custom(ctx.get(), 16, false);
        auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, length, 1);
        auto * k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 1, 1, 1);
        ggml_get_data_f32(k)[0] = 2.f;
        for (int i = 0; i < length; ++i) ggml_get_data_f32(x)[i] = float(i + 1);
        auto * y = ggml_conv_transpose_1d(ctx.get(), k, x, 1, 0, 1);
        ggml_build_forward_expand(graph, y);
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        if (!external_pool) GGML_ASSERT(submitted.size() == 1 && submitted[0] == GGML_OP_CUSTOM);
        for (int i = 0; i < length; ++i) GGML_ASSERT(ggml_get_data_f32(y)[i] == 2.f * (i + 1));
    };
    run(1024);
    GGML_ASSERT(scratch && ggml_backend_buffer_get_size(scratch) >= 4096);
    auto * data = static_cast<unsigned char *>(ggml_backend_buffer_get_base(scratch));
    // This byte belongs to the large graph only. The small graph must not clear it.
    data[4095] = 0xa5;
    run(8);
    GGML_ASSERT(data[4095] == 0xa5);
    run(1024);
    buft->iface.alloc_buffer = alloc;
    scratch = nullptr;
}

void check_fusion_plugin(ggml_backend_t backend, ggml_backend_set_abort_callback_t set_abort,
                         const char * mode, const char * tag) {
    const bool chain = std::strcmp(mode, "fusion-chain") == 0;
    const bool veto = std::strcmp(tag, "veto") == 0;
    const bool output = std::strcmp(tag, "output") == 0;
    const bool shared = std::strcmp(tag, "shared") == 0;
    const bool hit = std::strcmp(mode, "fusion-off") != 0 && std::strcmp(tag, "accept") == 0;
    ggml_context_ptr ctx(ggml_init({65536, nullptr, false}));
    auto * graph = ggml_new_graph_custom(ctx.get(), 16, false);
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 8);
    auto * w = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
    for (int i = 0; i < 32; ++i) ggml_get_data_f32(x)[i] = 1.f;
    for (int i = 0; i < 4; ++i) ggml_get_data_f32(w)[i] = 3.f;
    auto * input = chain ? ggml_sqr(ctx.get(), x) : x;
    if (veto) ggml_set_name(input, "fail");
    auto * norm = ggml_rms_norm(ctx.get(), input, 1e-5f);
    auto * mul = ggml_set_name(ggml_mul(ctx.get(), norm, w), tag);
    auto * y = ggml_scale(ctx.get(), mul, 2.f);
    if (output) ggml_set_output(norm);
    ggml_build_forward_expand(graph, y);
    if (shared) ggml_build_forward_expand(graph, ggml_scale(ctx.get(), norm, 3.f));
    ggml_get_data_f32(y)[0] = -99.f;
    int steps = 0;
    set_abort(backend, [](void * p) { ++*static_cast<int *>(p); return false; }, &steps);
    submissions = 0;
    auto status = ggml_backend_graph_compute(backend, graph);
    set_abort(backend, nullptr, nullptr);
    check_submission();
    GGML_ASSERT(ggml_graph_node(graph, chain ? 1 : 0) == norm && norm->op == GGML_OP_RMS_NORM);
    GGML_ASSERT(mul->op == GGML_OP_MUL && mul->src[0] == norm && y->src[0] == mul);
    if (veto) {
        GGML_ASSERT(status == GGML_STATUS_FAILED && ggml_get_data_f32(y)[0] == -99.f);
        return;
    }
    GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    if (hit) {
        GGML_ASSERT(steps == 2);
        const int length = chain ? 3 : 2;
        if (!external_pool) {
            for (int j = 0; j < length - 1; ++j) GGML_ASSERT(submitted[j] == GGML_OP_NONE);
            GGML_ASSERT(submitted[length - 1] == GGML_OP_CUSTOM);
        }
        for (int j = 0; j < 32; ++j) {
            GGML_ASSERT(ggml_get_data_f32(y)[j] == 2.f * (100 * length + j % 4));
        }
    } else {
        // Declines must retain native fusion when legal, or execute separate nodes.
        GGML_ASSERT(steps == ggml_graph_n_nodes(graph) - int(!shared && !output));
        GGML_ASSERT(std::fabs(ggml_get_data_f32(y)[0] - 6.f / std::sqrt(1.f + 1e-5f)) < 1e-5f);
    }
}

enum class norm_case { regular, intermediate_output, shared, scalar_weight };

void check_fusion(ggml_backend_t backend, ggml_backend_set_abort_callback_t set_abort,
                  bool enabled, norm_case kind, int rows) {
    ggml_context_ptr ctx(ggml_init({65536, nullptr, false}));
    auto * graph = ggml_new_graph_custom(ctx.get(), 16, false);
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, rows);
    const int width = kind == norm_case::scalar_weight ? 1 : 4;
    auto * weight = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width);
    auto * norm = ggml_rms_norm(ctx.get(), x, 1e-5f);
    auto * mul = ggml_mul(ctx.get(), norm, weight);
    auto * indices = ggml_argmax(ctx.get(), mul);
    if (kind == norm_case::intermediate_output) ggml_set_output(norm);
    ggml_build_forward_expand(graph, indices);
    if (kind == norm_case::shared) ggml_build_forward_expand(graph, ggml_scale(ctx.get(), norm, 2.f));
    for (int i = 0; i < rows * 4; ++i) ggml_get_data_f32(x)[i] = 1.f + i % 4;
    for (int i = 0; i < width; ++i) ggml_get_data_f32(weight)[i] = 2.f + i;

    // Worker zero checks for abort once per executed step, including a fused pair.
    int steps = 0;
    set_abort(backend, [](void * p) { ++*static_cast<int *>(p); return false; }, &steps);
    submissions = 0;
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    set_abort(backend, nullptr, nullptr);
    const bool fused = enabled && kind == norm_case::regular;
    check_submission();
    GGML_ASSERT(steps == ggml_graph_n_nodes(graph) - int(fused));
    if (!external_pool) {
        GGML_ASSERT(submitted[0] == (fused ? GGML_OP_RMS_NORM : GGML_OP_CUSTOM));
        GGML_ASSERT(submitted[1] == GGML_OP_MUL);
        GGML_ASSERT(submitted[2] == GGML_OP_CUSTOM);
    }
    GGML_ASSERT(ggml_graph_node(graph, 0) == norm && norm->op == GGML_OP_RMS_NORM);
    GGML_ASSERT(ggml_graph_node(graph, 1) == mul && mul->op == GGML_OP_MUL);
    for (int i = 0; i < rows * 4; ++i) {
        const float y = (1.f + i % 4) / std::sqrt(7.5f + 1e-5f);
        GGML_ASSERT(std::fabs(ggml_get_data_f32(mul)[i] - y * (2.f + i % width)) < 1e-5f);
        if (!fused) GGML_ASSERT(std::fabs(ggml_get_data_f32(norm)[i] - y) < 1e-5f);
    }
    for (int i = 0; i < rows; ++i) GGML_ASSERT(static_cast<int32_t *>(indices->data)[i] == 3);
}
} // namespace

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 4);
    external_pool = std::strcmp(argv[3], "plugin") == 0;
    const bool mixed = std::strcmp(argv[2], "native") != 0;
    const bool fusion = std::strcmp(argv[2], "mixed") == 0;
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_ptr custom(ggml_backend_init_by_name("CustomCPU", nullptr));
    GGML_ASSERT(cpu && custom);
    const auto dev = ggml_backend_get_device(cpu.get());
    cpu_init = dev->iface.init_backend;
    dev->iface.init_backend = observe_cpu;

    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(custom.get()));
    auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
    auto set_abort = reinterpret_cast<ggml_backend_set_abort_callback_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback"));
    GGML_ASSERT(set_threads && set_abort);
    set_threads(custom.get(), 4);
    if (std::strncmp(argv[2], "fusion-", 7) == 0) {
        for (auto tag : {"accept", "decline", "no-plan", "bad-align", "output", "shared"}) {
            check_fusion_plugin(custom.get(), set_abort, argv[2], tag);
        }
        if (std::strcmp(argv[2], "fusion-chain") == 0) {
            check_fusion_plugin(custom.get(), set_abort, argv[2], "veto");
        }
        dev->iface.init_backend = cpu_init;
        return 0;
    }
    if (std::strcmp(argv[2], "workspace") == 0) {
        check_workspace_reuse(custom.get());
        dev->iface.init_backend = cpu_init;
        return 0;
    }
    check_matmul(custom.get());
    if (std::strcmp(argv[2], "hybrid") == 0) {
        dev->iface.init_backend = cpu_init;
        return 0;
    }
    if (mixed) {
        check_failure(custom.get());
        for (int rows : {1, 8, 32}) check_fusion(custom.get(), set_abort, fusion, norm_case::regular, rows);
        for (auto kind : {norm_case::intermediate_output, norm_case::shared, norm_case::scalar_weight}) {
            check_fusion(custom.get(), set_abort, fusion, kind, 8);
        }
    }

    ggml_context_ptr ctx(ggml_init({65536, nullptr, true}));
    auto graph = ggml_new_graph_custom(ctx.get(), 16, false);
    auto input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 3);
    ggml_set_input(input);
    auto sqr = ggml_sqr(ctx.get(), input);
    auto norm = ggml_rms_norm(ctx.get(), sqr, 1e-5f);
    auto scaled = ggml_scale(ctx.get(), norm, 2.f);
    ggml_set_output(scaled);
    auto indices = ggml_argmax(ctx.get(), scaled);
    ggml_build_forward_expand(graph, indices);
    auto unsupported = *norm;
    unsupported.type = GGML_TYPE_F16;
    GGML_ASSERT(!ggml_backend_supports_op(custom.get(), &unsupported));

    ggml_backend_t backends[] = {custom.get(), cpu.get()};
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, 16, false, true));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
    GGML_ASSERT(ggml_backend_sched_get_n_splits(sched.get()) == 1);
    for (auto * t : {sqr, norm, scaled, indices}) {
        GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched.get(), t) == custom.get());
    }
    const std::vector<ggml_op> expected = {
        GGML_OP_SQR, mixed ? GGML_OP_CUSTOM : GGML_OP_RMS_NORM,
        GGML_OP_SCALE, mixed ? GGML_OP_CUSTOM : GGML_OP_ARGMAX,
    };
    for (int threads : {4, 4, 1, 2}) {
        set_threads(custom.get(), threads);
        float x[12];
        for (int i = 0; i < 12; ++i) x[i] = float(1 + (i + i / 4 + threads) % 4);
        ggml_backend_tensor_set(input, x, 0, sizeof(x));
        submissions = 0;
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS);
        check_submission();
        if (!external_pool) GGML_ASSERT(submitted == expected);
        GGML_ASSERT(ggml_graph_node(graph, 1) == norm && norm->op == GGML_OP_RMS_NORM);
        GGML_ASSERT(ggml_graph_node(graph, 3) == indices && indices->op == GGML_OP_ARGMAX);
        const float * y = ggml_get_data_f32(scaled);
        const auto * argmax = static_cast<const int32_t *>(indices->data);
        for (int i = 0; i < 12; ++i) {
            const float value = 2.f * x[i] * x[i] / std::sqrt(354.f / 4 + 1e-5f);
            GGML_ASSERT(std::fabs(y[i] - value) < 1e-5f);
            if (x[i] == 4.f) GGML_ASSERT(argmax[i / 4] == i % 4);
        }
        std::printf("%s threads=%d splits=1 CPU submissions=%d\n", argv[2], threads, submissions);
    }
    set_abort(custom.get(), [](void *) { return true; }, nullptr);
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_ABORTED);
    dev->iface.init_backend = cpu_init;
}
