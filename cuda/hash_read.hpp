// One synchronous layer-slice owner, one reader. Only the owner inspects
// CUDA slots and publishes weights. Reader bytes are never mapped to CUDA.
#include <condition_variable>
#include <mutex>
namespace {
struct HashRead {
    static constexpr uint64_t stride = DS4_HOST_PART + 8192;
    static constexpr unsigned cap = 3*6*3;
    struct Part { uint64_t offset; const char *data; };
    Part parts[cap];
    const void *model = nullptr;
    unsigned count = 0, ready = 0, consumed = 0;
    int fd = -1, direct = -1;
    uint64_t align = 1, length = 0;
    char *storage = nullptr;
    pthread_t thread;
    std::mutex lock;
    std::condition_variable done;
    ~HashRead() { free(storage); }
};
static thread_local HashRead *active_hash = nullptr;
static void *hash_worker(void *arg) {
    auto &q = *static_cast<HashRead *>(arg);
    for (unsigned i = 0; i < q.count; ++i) {
        const char *payload = nullptr;
        bool ok = cuda_model_stage_read_from(q.fd, &q.direct, q.align, q.length,
            q.storage + i*HashRead::stride, HashRead::stride, q.parts[i].offset,
            DS4_HOST_PART, &payload);
        {
            std::lock_guard<std::mutex> guard(q.lock);
            q.parts[i].data = ok ? payload : nullptr;
            q.ready = i+1;
        }
        q.done.notify_one();
    }
    if (q.direct >= 0) close(q.direct);
    return nullptr;
}
static bool hash_take(const void *model, uint64_t off, uint64_t bytes, void *dst) {
    auto *q = active_hash;
    if (!q || q->model != model || !bytes || bytes % DS4_HOST_PART ||
        bytes > q->count*DS4_HOST_PART) return false;
    const unsigned n = bytes / DS4_HOST_PART;
    for (unsigned i=0; i+n<=q->count; ++i) {
        if (q->parts[i].offset != off) continue;
        for (unsigned j=1; j<n; ++j)
            if (q->parts[i+j].offset != off+j*DS4_HOST_PART) return false;
        std::unique_lock<std::mutex> guard(q->lock);
        q->done.wait(guard, [=]{return q->ready >= i+n;});
        guard.unlock();
        for (unsigned j=0; j<n; ++j) if (!q->parts[i+j].data) return false;
        for (unsigned j=0; j<n; ++j)
            memcpy((char*)dst+j*DS4_HOST_PART, q->parts[i+j].data, DS4_HOST_PART);
        q->consumed += n;
        return true;
    }
    return false;
}
}

extern "C" void rihno_hash_start(const ds4_gpu_stream_expert_table *tables, const int *ids) {
    if (active_hash || g_model_fd < 0 || g_model_direct_align > 8192 ||
        !g_model_fd_host_base || g_stream_expert_slots.empty()) return;
    static thread_local HashRead q;
    q.model = g_model_fd_host_base;
    q.count = q.ready = q.consumed = 0;
    for (unsigned l=0;l<3;++l) {
        const auto &t=tables[l];
        if (t.model_map!=q.model || t.layer!=l || t.n_total_expert!=256 ||
            t.gate_expert_bytes!=DS4_HOST_PART || t.down_expert_bytes!=DS4_HOST_PART) return;
        const unsigned first=q.count;
        uint64_t base[3]={t.gate_offset,t.up_offset,t.down_offset};
        for (uint64_t offset : base)
            if (offset>t.model_size || t.model_size-offset<256*DS4_HOST_PART) return;
        for (unsigned j=0;j<6;++j) {
            unsigned id=ids[l*6+j];
            if (id>=256) return;
            uint64_t delta=DS4_HOST_PART*id;
            if (g_stream_expert_by_gate.count(base[0]+delta)) continue;
            for (uint64_t offset : base)
                if (!ds4_cache_contains(offset+delta, DS4_HOST_PART))
                    q.parts[q.count++]={offset+delta,nullptr};
        }
        std::sort(q.parts+first, q.parts+q.count,
            [](const HashRead::Part &a,const HashRead::Part &b){return a.offset<b.offset;});
    }
    if (!q.count) return;
    if (!q.storage) {
        void *p=nullptr;
        if (posix_memalign(&p,8192,HashRead::stride*HashRead::cap)) return;
        q.storage=(char*)p;
    }
    q.fd=g_model_fd;
    q.direct=g_model_direct_fd>=0 ? dup(g_model_direct_fd) : -1;
    q.align=g_model_direct_align;
    q.length=g_model_file_size;
    if (pthread_create(&q.thread,nullptr,hash_worker,&q)) {
        if (q.direct>=0) close(q.direct);
        return;
    }
    active_hash=&q;
}
extern "C" void rihno_hash_finish(void) {
    if (!active_hash) return;
    auto &q=*active_hash;
    pthread_join(q.thread,nullptr);
    active_hash=nullptr;
    static thread_local unsigned n=0;
    if (++n==1 || !(n%32))
        fprintf(stderr,"rihno: hash read token=%u parts=%u consumed=%u\n",n,q.count,q.consumed);
}
