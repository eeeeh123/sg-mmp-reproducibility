// Compile against the registered llama.cpp checkout, with the same shared libraries.
#include "ggml-backend.h"
#include "llama.h"
#include <chrono>
#include <cstdio>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    ggml_backend_load_all();
    llama_backend_init();
    if (!llama_supports_gpu_offload()) {
        std::fprintf(stderr, "GPU offload unavailable\n");
        return 3;
    }
    auto params = llama_model_default_params();
    params.n_gpu_layers = -1;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    params.lazy_mode = LLAMA_LAZY_MODE_OFF;
    const auto start = std::chrono::steady_clock::now();
    llama_model *model = llama_model_load_from_file(argv[1], params);
    const auto end = std::chrono::steady_clock::now();
    if (!model) return 4;
    const double seconds = std::chrono::duration<double>(end-start).count();
    std::printf("MODEL_LOAD_SECONDS=%.9f\n", seconds);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
