// Preloaded into the engine. Throws an exception or reads a file in the middle of a compute call, which
// real engines rarely do, or makes every call take as long as with a large model.
#include <atomic>
#include <cstdlib>
#include <dlfcn.h>
#include <fcntl.h>
#include <stdexcept>
#include <unistd.h>

// Reads the file from disk, except for its first page, and evicts it from RAM again. tensortop reads the
// first page to check whether a file that the engine has opened is a model.
static void read_file(const char *path) {
    static char into[1 << 16];
    int file = open(path, O_RDONLY);
    if (file < 0)
        return;
    lseek(file, sysconf(_SC_PAGESIZE), SEEK_SET);
    while (read(file, into, sizeof(into)) > 0)
        ;
    posix_fadvise(file, 0, 0, POSIX_FADV_DONTNEED);
    close(file);
}

// Called before every split of a graph is computed.
static void before_split() {
    static std::atomic<int> splits{0};
    static const char *at = getenv("THROW_AT"), *file = getenv("READ_FILE"), *delay = getenv("DELAY_MS");
    ++splits;
    // Like a GPU driver would.
    if (at && splits == atoi(at))
        throw std::runtime_error("exception for a test");
    if (file)
        read_file(file);
    if (delay)
        usleep(1000 * atoi(delay));
}

static std::atomic<bool> is_called_by_scheduler{false};

// ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_sched_compute_splits calls this for every split of a graph
extern "C" int ggml_backend_graph_compute_async(void *backend, void *graph) {
    static auto next = (int (*)(void *, void *)) dlsym(RTLD_NEXT, "ggml_backend_graph_compute_async");
    is_called_by_scheduler = true;
    before_split();
    return next(backend, graph);
}

// The original returns a struct that doesn't fit into registers, so its caller passes the address for it.
// Because this type can't be copied, the original gets the same address, and the real size doesn't matter.
struct Plan {
    Plan(const Plan &) = delete;
};

// clang inlines the original of the function above, so the scheduler never calls our version. The CPU
// backend also calls this one for every split, and always through the PLT.
// ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/ggml-cpu.cpp ggml_backend_cpu_graph_compute
extern "C" Plan ggml_graph_plan(const void *graph, int threads, void *pool) {
    // RTLD_NEXT doesn't find it in a release, because ggml loads the CPU library with RTLD_LOCAL. The
    // caller is in the same library as the original.
    static auto next = [](void *caller) {
        Dl_info library;
        dladdr(caller, &library);
        void *handle = dlopen(library.dli_fname, RTLD_NOW | RTLD_NOLOAD);
        return (Plan (*)(const void *, int, void *)) dlsym(handle, "ggml_graph_plan");
    }(__builtin_return_address(0));
    if (!is_called_by_scheduler)
        before_split();
    return next(graph, threads, pool);
}
