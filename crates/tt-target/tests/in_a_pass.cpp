// Does something in the middle of a compute call that an engine does by itself only now and then.
#include <atomic>
#include <cstdlib>
#include <dlfcn.h>
#include <fcntl.h>
#include <stdexcept>
#include <unistd.h>

// Reads all of this file from the disk, and lets it leave RAM again.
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

// ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_sched_compute_splits calls it for every split of a list
extern "C" int ggml_backend_graph_compute_async(void *backend, void *graph) {
    static auto next = (int (*)(void *, void *)) dlsym(RTLD_NEXT, "ggml_backend_graph_compute_async");
    static std::atomic<int> calls{0};
    static const char *at = getenv("THROW_AT"), *file = getenv("READ_FILE");
    ++calls;
    // As the driver of a graphics card would.
    if (at && calls == atoi(at))
        throw std::runtime_error("thrown for a test");
    if (file)
        read_file(file);
    return next(backend, graph);
}
