// Host-only test of the pinned slot reuse and error paths in staging.hpp.
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

static constexpr uint64_t g_stream_selected_stage_bytes = 8192;
static constexpr uint64_t g_model_direct_align = 4096;
static constexpr uint64_t g_model_file_size = 65536;
static constexpr int g_model_direct_fd = 9, g_model_fd = 10;
static char slots[4][g_stream_selected_stage_bytes];
static void *g_stream_selected_stage[] = {slots[0], slots[1], slots[2], slots[3]};
static int g_stream_selected_stage_event[] = {0,1,2,3};
static int waited = -1;
static bool fail_wait, cached;
static unsigned submitted, joined;
static int cudaEventSynchronize(int slot) {
    waited = slot;
    return fail_wait ? 1 : 0;
}
static bool cuda_ok(int status, const char *) { return !status; }
static bool ds4_cache_contains(uint64_t, uint64_t) { return cached; }
#include "staging.hpp"

extern "C" void *rihno_stage_read(unsigned lane, int fd, void *ptr, size_t n, uint64_t off) {
    assert(lane < 3 && fd == 9 && n == 4096 && off % 4096 == 0);
    std::memset(ptr, 0x2a, n);
    ++submitted;
    return ptr;
}
extern "C" int rihno_stage_join(void *ptr) {
    assert(ptr != nullptr);
    ++joined;
    return ptr != slots[1]; // Inject a failed read.
}

int main() {
    {
        RihnoStaging window;
        for (unsigned i=0; i<3; ++i) assert(window.schedule(i, i*4096+16, 2048));
        assert(submitted == 3 && waited == -1);
        assert(window.take(0) == slots[0]+16);
        assert(window.take(1) == nullptr);
        assert(window.take(1) == nullptr && joined == 2);
        cached = true;
        assert(window.schedule(3, 0, 64) && window.take(3) == nullptr);
        cached = false;
        assert(window.schedule(4, 32, 1024) && waited == 0);
        assert(window.take(0) == slots[0]+32);
        fail_wait = true;
        assert(!window.schedule(5, 0, 1024) && waited == 1);
        assert(submitted == 4 && joined == 3);
    }
    assert(submitted == joined); // The destructor drained slot 2.
    return 0;
}
