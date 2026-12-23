#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <pthread.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include <atomic>
static std::atomic<unsigned> reads{0};
static constexpr uint64_t DS4_HOST_PART=8192;
struct ds4_gpu_stream_expert_table {
    const void *model_map;
    uint64_t model_size;
    uint32_t layer,n_total_expert;
    uint64_t gate_offset,up_offset,down_offset,gate_expert_bytes,down_expert_bytes;
};
static std::vector<int> g_stream_expert_slots{1};
static std::unordered_map<uint64_t,int> g_stream_expert_by_gate;
static int g_model_fd=0,g_model_direct_fd=-1;
static char model;
static const void *g_model_fd_host_base=&model;
static uint64_t g_model_direct_align=4096,g_model_file_size=256*9*DS4_HOST_PART;
static bool ds4_cache_contains(uint64_t off,uint64_t){return off==3*DS4_HOST_PART;}
static int cuda_model_stage_read_from(int,int*,uint64_t,uint64_t,void *dst,uint64_t,uint64_t off,uint64_t bytes,const char **payload) {
    ++reads;
    assert(bytes==DS4_HOST_PART);
    if (off==4*DS4_HOST_PART) return 0;
    *payload=(char*)dst+32;
    memset((char*)dst+32,int(off/DS4_HOST_PART),bytes);
    return 1;
}
#include "hash_read.hpp"
int main(){
    ds4_gpu_stream_expert_table t[3]{};
    int ids[18];
    for (int i=0;i<18;++i) ids[i]=i%6;
    for(uint32_t l=0;l<3;++l){
        auto base=DS4_HOST_PART*256*3*l;
        t[l]={&model,g_model_file_size,l,256,base,base+256*DS4_HOST_PART,base+512*DS4_HOST_PART,DS4_HOST_PART,DS4_HOST_PART};
    }
    g_stream_expert_by_gate[0]=1;
    char dst[DS4_HOST_PART*2]{};
    rihno_hash_start(t,ids);
    assert(active_hash && active_hash->count==50);
    assert(!hash_take(&model,0,DS4_HOST_PART,dst));
    assert(!hash_take(&t,DS4_HOST_PART,DS4_HOST_PART,dst));
    assert(hash_take(&model,DS4_HOST_PART,DS4_HOST_PART*2,dst));
    for(uint64_t i=0;i<sizeof(dst);++i) assert(dst[i]==1+i/DS4_HOST_PART);
    assert(!hash_take(&model,3*DS4_HOST_PART,DS4_HOST_PART,dst));
    assert(!hash_take(&model,4*DS4_HOST_PART,DS4_HOST_PART,dst));
    assert(hash_take(&model,t[2].down_offset+5*DS4_HOST_PART,DS4_HOST_PART,dst));
    assert(dst[0]==5);
    rihno_hash_finish();
    assert(!active_hash);
    assert(reads==50);
    for(int i=0;i<25;++i) {
        rihno_hash_start(t,ids);
        assert(active_hash);
        rihno_hash_finish();
    }
    ids[5]=999;
    rihno_hash_start(t,ids);
    assert(!active_hash);
    ids[5]=5;
    t[2].down_offset+=1;
    rihno_hash_start(t,ids);
    assert(!active_hash);
    puts("hash read checks passed");
}
