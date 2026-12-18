// CUDA microbenchmark: real GPU memory and copies, simulated changing KV demand.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cassert>
#include <chrono>
#include <algorithm>
#include <unordered_map>
#include <vector>
#include <random>
#include "ds4_gpu_mgpu.h"
constexpr uint64_t DS4_HOST_PART=4718592, MiB=1<<20;
struct Cache {
    char *gate_ptr,*up_ptr,*down_ptr;
    uint64_t gate_capacity,up_capacity,down_capacity;
    int valid;
} g_stream_selected_cache;
struct Slot {uint64_t gate,used;};
static std::vector<Slot> g_stream_expert_slots;
static std::vector<int> g_stream_prefill_ids,g_stream_prefill_slots;
static std::unordered_map<uint64_t,uint32_t> g_stream_expert_by_gate;
static void ds4_gpu_stream_expert_cache_prefetch_finish(bool) {}
static void cuda_stream_selected_cache_release(){abort();}
static size_t sample_free;
static cudaError_t sample_memory(size_t *f,size_t *t){*f=sample_free;*t=16384*MiB;return cudaSuccess;}
#define cudaMemGetInfo sample_memory
#include "adaptive.cuh"
#undef cudaMemGetInfo
static void ok(cudaError_t s) {assert(s==cudaSuccess);}
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point t) {return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
static void trial(bool dynamic,uint32_t bw,int seed, char *host) {
    auto &slots=g_stream_expert_slots;
    auto &map=g_stream_expert_by_gate;
    auto &cache=g_stream_selected_cache;
    uint64_t count=32;
    const uint64_t pool=5552*MiB;
    if (dynamic) {
        assert(adaptive_init(pool,count,bw) && count==32);
    } else {
        count=28;
        ok(cudaMalloc(&cache.gate_ptr,count*DS4_HOST_PART));
        ok(cudaMalloc(&cache.up_ptr,count*DS4_HOST_PART));
        ok(cudaMalloc(&cache.down_ptr,count*DS4_HOST_PART));
    }
    slots.resize(count);
    std::mt19937 rng(seed);
    unsigned hits=0,miss=0; double resize=0;
    auto start=Clock::now();
    int peak=0;
    for (unsigned pending:{0u,108u,1004u,0u}) {
        if (dynamic) {
            sample_free=pool-slots.size()*DS4_HOST_PART*3;
            auto t=Clock::now();
            assert(q4_rebalance(pending*MiB,0));
            resize+=ms(t);
        }
        peak=std::max(peak,(int)slots.size());
        for(int j=0;j<48;j++) {
            const uint64_t key=1+rng()%40;
            uint32_t slot;
            auto it=map.find(key);
            if (it!=map.end()) {
                slot=it->second; hits++;
                assert(slot<slots.size() && slots[slot].gate==key);
                for(char *part:{cache.gate_ptr,cache.up_ptr,cache.down_ptr}) {
                    unsigned char val;
                    ok(cudaMemcpy(&val,part+slot*DS4_HOST_PART,1,cudaMemcpyDeviceToHost));
                    assert(val==key);
                }
            } else {
                miss++;
                slot=std::min_element(slots.begin(),slots.end(),[](Slot a,Slot b){return a.used<b.used;})-slots.begin();
                if(slots[slot].used) map.erase(slots[slot].gate);
                map[key]=slot;
                host[0]=key;
                for(char *part:{cache.gate_ptr,cache.up_ptr,cache.down_ptr})
                    ok(cudaMemcpy(part+slot*DS4_HOST_PART,host,DS4_HOST_PART,cudaMemcpyHostToDevice));
            }
            slots[slot]={key,hits+miss};
        }
    }
    printf("%u,%d,%s,%u,%u,%d,%.3f,%.3f\n",bw,seed,dynamic?"adaptive":"fixed",hits,miss,peak,ms(start),resize);
    if(dynamic) adaptive_free();
    else for(char *p:{cache.gate_ptr,cache.up_ptr,cache.down_ptr}) ok(cudaFree(p));
    slots.clear();map.clear();cache={};
}
int main(int argc,char**argv) {
    assert(argc==2);
    ok(cudaSetDevice(0));
    size_t f,t;
    ok(cudaMemGetInfo(&f,&t));
    if(f<5500*MiB) return 3;
    char *host;
    ok(cudaMallocHost(&host,DS4_HOST_PART));
    memset(host,55,DS4_HOST_PART);
    for(int seed=1;seed<=4;seed++) {
        trial(seed%2==0,atoi(argv[1]),seed,host);
        trial(seed%2!=0,atoi(argv[1]),seed,host);
    }
    ok(cudaFreeHost(host));
}
