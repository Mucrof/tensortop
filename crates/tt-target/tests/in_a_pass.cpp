// Preloaded into the engine. Throws an exception or reads a file in the middle of a compute call, which
// real engines rarely do, or makes every call take as long as with a large model.
#include <atomic>
#include <cstdlib>
#include <dlfcn.h>
#include <fcntl.h>
#include <stdexcept>
#include <unistd.h>

// Reads the whole file from disk and evicts it from RAM again.
static void read_file(const char *path) {
    static char into[1 << 16];
    int file = open(path, O_RDONLY);
    if (file < 0)
        return;
    while (read(file, into, sizeof(into)) > 0)
        ;
    posix_fadvise(file, 0, 0, POSIX_FADV_DONTNEED);
    close(file);
}

// ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_sched_compute_splits calls this for every split of a graph
extern "C" int ggml_backend_graph_compute_async(void *backend, void *graph) {
    static auto next = (int (*)(void *, void *)) dlsym(RTLD_NEXT, "ggml_backend_graph_compute_async");
    static std::atomic<int> calls{0};
    static const char *at = getenv("THROW_AT"), *file = getenv("READ_FILE"), *delay = getenv("DELAY_MS");
    ++calls;
    // Like a GPU driver would.
    if (at && calls == atoi(at))
        throw std::runtime_error("exception for a test");
    if (file)
        read_file(file);
    if (delay)
        usleep(1000 * atoi(delay));
    return next(backend, graph);
}
