// The decode owner schedules only confirmed misses. No GPU calls are issued
// from Rust threads. An event protects each pinned slot before its next write.
extern "C" void *rihno_stage_read(unsigned, int, void *, size_t, uint64_t);
extern "C" int rihno_stage_join(void *);
namespace {
struct RihnoStaging {
    struct Read {
        void *ticket;
        uint64_t delta;
    } reads[4]{};
    ~RihnoStaging() {
        for (auto &r : reads) if (r.ticket) rihno_stage_join(r.ticket);
    }
    bool schedule(size_t i, uint64_t off, uint64_t bytes) {
        const unsigned slot = i % 4;
        if (i >= 4 && !cuda_ok(cudaEventSynchronize(g_stream_selected_stage_event[slot]),
                              "pinned read window reuse")) return false;
        if (ds4_cache_contains(off, bytes)) return true;
        const bool direct = g_model_direct_fd >= 0 && g_model_direct_align > 1;
        const uint64_t align = direct ? g_model_direct_align : 1;
        const uint64_t start = off - off % align;
        const uint64_t delta = off - start;
        const uint64_t needed = ((bytes + delta + align - 1) / align) * align;
        if (start > g_model_file_size || needed > g_model_file_size - start ||
            needed > g_stream_selected_stage_bytes - (align - 1)) return true;
        reads[slot] = {rihno_stage_read(i % 3, direct ? g_model_direct_fd : g_model_fd,
                    g_stream_selected_stage[slot], needed, start), delta};
        return true;
    }
    const char *take(unsigned slot) {
        auto &r = reads[slot];
        if (!r.ticket) return nullptr;
        int ok = rihno_stage_join(r.ticket);
        r.ticket = nullptr;
        if (!ok) return nullptr;
        static thread_local unsigned long long completed;
        if (++completed == 1 || completed % 8192 == 0)
            fprintf(stderr, "rihno: pinned SSD range completions=%llu\n", completed);
        return static_cast<const char *>(g_stream_selected_stage[slot]) + r.delta;
    }
};
}
