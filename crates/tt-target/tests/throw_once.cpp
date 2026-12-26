// Throws one error out of a compute call of the engine, as the driver of a graphics card would.
#include <atomic>
#include <cstdlib>
#include <dlfcn.h>
#include <stdexcept>

// ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_sched_compute_splits calls it for every split of a list
extern "C" int ggml_backend_graph_compute_async(void *backend, void *graph) {
    static auto next = (int (*)(void *, void *)) dlsym(RTLD_NEXT, "ggml_backend_graph_compute_async");
    static std::atomic<int> calls{0};
    static const int at = atoi(getenv("THROW_AT"));
    if (++calls == at)
        throw std::runtime_error("thrown for a test");
    return next(backend, graph);
}
