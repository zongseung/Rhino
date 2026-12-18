// Compiled only into the separate Q4 adaptive build. One CUDA device/session per process.
extern "C" uint32_t ds4_repartition(uint64_t, uint64_t, uint32_t, uint32_t, uint32_t);
extern "C" ds4_gpu_tensor *q4_bank_alloc(uint32_t);
extern "C" bool q4_bank_resize(ds4_gpu_tensor *,uint32_t);
extern "C" void q4_bank_free(ds4_gpu_tensor *);
static ds4_gpu_tensor *banks[3];
static uint32_t slot_limit, link_rate;
static void adaptive_free() {
    if (!slot_limit) return;
    for (auto &b : banks) {
        if (b) q4_bank_free(b);
        b=nullptr;
    }
    auto &c=g_stream_selected_cache;
    c.gate_ptr=c.up_ptr=c.down_ptr=nullptr;
    slot_limit=link_rate=0;
}
static bool resize_banks(uint32_t slots) {
    for (auto *b : banks) if (!q4_bank_resize(b,slots)) return false;
    return true;
}
static void publish_banks(uint32_t slots) {
    auto &c=g_stream_selected_cache;
    c.gate_ptr=(char*)banks[0]->ptr;
    c.up_ptr=(char*)banks[1]->ptr;
    c.down_ptr=(char*)banks[2]->ptr;
    c.gate_capacity=c.up_capacity=c.down_capacity=slots*DS4_HOST_PART;
}
static bool adaptive_init(uint64_t free_bytes,uint64_t &capacity,uint32_t bw) {
    if (capacity < 24 || capacity > 4096 || !bw) return false;
    slot_limit=(uint32_t)capacity/4*4;
    link_rate=bw;
    uint32_t target=ds4_repartition(free_bytes,0,0,slot_limit,bw);
    if (!target) {adaptive_free();return false;}
    for (auto &b:banks) {
        b=q4_bank_alloc(slot_limit);
        if (!b) {adaptive_free();return false;}
    }
    if (!resize_banks(target)) {adaptive_free();return false;}
    publish_banks(target);
    capacity=target;
    return true;
}
// Called at a layer-slice boundary before KV growth, never during a kernel launch.
extern "C" int q4_rebalance(uint64_t pending, uint64_t pos) {
    if (!slot_limit) return 1;
    size_t free_b,total;
    if (cudaMemGetInfo(&free_b,&total)!=cudaSuccess) return 0;
    const uint32_t old=(uint32_t)g_stream_expert_slots.size();
    const uint32_t next=ds4_repartition(free_b,pending,old,slot_limit,link_rate);
    if (!next) return 0;
    if (old==next) return 1;
    ds4_gpu_stream_expert_cache_prefetch_finish(true);
    if (cudaDeviceSynchronize()!=cudaSuccess) return 0;
    if (!resize_banks(next)) {
        if (next>old && resize_banks(old)) return 1;
        // A partially unmapped tail must not be used on the next request.
        cuda_stream_selected_cache_release();
        return 0;
    }
    for (uint32_t i=next;i<old;i++) {
        auto it=g_stream_expert_by_gate.find(g_stream_expert_slots[i].gate);
        if (it!=g_stream_expert_by_gate.end() && it->second==i)
            g_stream_expert_by_gate.erase(it);
    }
    g_stream_expert_slots.resize(next);
    g_stream_prefill_ids.clear();
    g_stream_prefill_slots.clear();
    g_stream_selected_cache.valid=0;
    publish_banks(next);
    fprintf(stderr,"q4-adaptive pos=%llu link_mib_s=%u slots=%u->%u pending_kv=%llu\n",
            (unsigned long long)pos,link_rate,old,next,(unsigned long long)pending);
    return 1;
}
