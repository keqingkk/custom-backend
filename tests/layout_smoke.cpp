#include "ggml-backend-impl.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>

// Isolated interleave deployment. Require direct consumption in strict mode.
int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2);
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_ptr cpu(ggml_backend_init_by_name("CustomCPU", nullptr));
    auto * dev = ggml_backend_dev_by_name("CustomCPULayout_interleave");
    GGML_ASSERT(cpu && dev);
    auto * type = ggml_backend_dev_buffer_type(dev);
    GGML_ASSERT(!ggml_backend_buft_is_host(type));
    GGML_ASSERT(ggml_backend_supports_buft(cpu.get(), type));
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu.get()));
    auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
    GGML_ASSERT(set_threads);
    set_threads(cpu.get(), 4);

    ggml_context_ptr weights(ggml_init({65536, nullptr, true}));
    auto * w = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 8);
    ggml_set_name(w, "demo.weight");
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(weights.get(), type));
    GGML_ASSERT(buffer);
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const float values[] = {1,2,3,4,5,6,7,8};
    const float packed[] = {1,5,2,6,3,7,4,8};
    auto * bytes = reinterpret_cast<const char *>(values);
    ggml_backend_tensor_set(w, bytes, 0, 7);
    ggml_backend_tensor_set(w, bytes + 7, 7, sizeof(values) - 7);
    GGML_ASSERT(!std::memcmp(w->data, packed, sizeof(packed)));
    float restored[8];
    ggml_backend_tensor_get(w, restored, 0, 13);
    ggml_backend_tensor_get(w, reinterpret_cast<char *>(restored) + 13, 13, sizeof(restored) - 13);
    GGML_ASSERT(!std::memcmp(values, restored, sizeof(values)));
    std::puts("logical=1,2,3,4,5,6,7,8 physical=1,5,2,6,3,7,4,8 partial_write=7 partial_read=13 roundtrip=exact");

    for (bool fused : {false, true}) {
        ggml_context_ptr ctx(ggml_init({131072, nullptr, false}));
        auto * g = ggml_new_graph_custom(ctx.get(), 16, false);
        auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 4);
        for (int i = 0; i < 32; ++i) ggml_get_data_f32(x)[i] = float(i + 1);
        auto * y = ggml_mul(ctx.get(), fused ? ggml_rms_norm(ctx.get(), x, 1e-5f) : x, w);
        ggml_build_forward_expand(g, y);
        GGML_ASSERT(ggml_backend_graph_compute(cpu.get(), g) == GGML_STATUS_SUCCESS);
        double max_error = 0;
        for (int row = 0; row < 4; ++row) {
            double ss = 0;
            for (int j = 0; j < 8; ++j) ss += std::pow(8 * row + j + 1, 2);
            for (int j = 0; j < 8; ++j) {
                int i = row * 8 + j;
                double expected = (i + 1) * values[j] / (fused ? std::sqrt(ss / 8 + 1e-5) : 1.);
                double error = std::abs(ggml_get_data_f32(y)[i] - expected);
                GGML_ASSERT(error < 0.00001);
                if (error > max_error) max_error = error;
            }
        }
        std::printf("%s 32 elements max_abs_error=%.9g PASS\n", fused ? "RMS_NORM+MUL" : "MUL", max_error);
    }
}
