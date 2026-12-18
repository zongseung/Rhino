// Single visible CUDA device per process. The GPU MMU translates compressed
// row addresses for existing DS4 kernels. Raw SWA and small tensors stay native.
#include <cuda.h>
#include <cuda_runtime_api.h>
typedef struct {
    ds4_gpu_tensor view;
    CUdeviceptr base, table;
    CUmemAllocationProp prop;
    size_t page, reserved, mapped;
} q4_pages;
#define Q4_VIRTUAL_OWNER (-431)
static bool q4_driver(CUresult rc, const char *where) {
    if (rc == CUDA_SUCCESS) return true;
    const char *reason = NULL;
    cuGetErrorString(rc, &reason);
    fprintf(stderr,"q4-pages %s: %d %s\n",where,(int)rc,reason?reason:"unknown");
    return false;
}
static bool q4_commit(ds4_gpu_tensor *t, uint64_t bytes) {
    if (!t || t->owner != Q4_VIRTUAL_OWNER) return true;
    q4_pages *p = (q4_pages *)t;
    if (bytes > t->bytes) return false;
    while (p->mapped < bytes) {
        CUmemGenericAllocationHandle h;
        CUdeviceptr va = p->base + p->mapped;
        CUmemAccessDesc access = {.location=p->prop.location,.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
        if (!q4_driver(cuMemCreate(&h,p->page,&p->prop,0),"create")) return false;
        CUresult rc=cuMemMap(va,p->page,0,h,0);
        cuMemRelease(h); // mapping holds its own reference
        if (!q4_driver(rc,"map")) return false;
        if (!q4_driver(cuMemSetAccess(va,p->page,&access,1),"access")) {
            cuMemUnmap(va,p->page);
            return false;
        }
        if (p->table && !q4_driver(cuMemcpyHtoD(p->table+(p->mapped/p->page)*sizeof(va),&va,sizeof(va)),"block entry")) {
            cuMemUnmap(va,p->page); return false;
        }
        p->mapped += p->page;
    }
    return true;
}
static bool q4_trim(ds4_gpu_tensor *t, size_t keep) {
    if (!t || t->owner != Q4_VIRTUAL_OWNER) return true;
    q4_pages *p=(q4_pages *)t;
    while (p->mapped > keep*p->page) {
        if (!q4_driver(cuMemUnmap(p->base+p->mapped-p->page,p->page),"unmap")) return false;
        p->mapped-=p->page;
    }
    return true;
}
static void q4_release(ds4_gpu_tensor *t) {
    if (!t || t->owner != Q4_VIRTUAL_OWNER) {ds4_gpu_tensor_free(t);return;}
    q4_pages *p=(q4_pages *)t;
    cudaSetDevice(0);
    cuCtxSynchronize();
    q4_trim(t,0);
    if (p->table) cuMemFree(p->table);
    q4_driver(cuMemAddressFree(p->base,p->reserved),"free");
    free(p);
}
static ds4_gpu_tensor *q4_tensor_pages(uint64_t bytes, size_t unit) {
    q4_pages *p=calloc(1,sizeof(*p));
    if (!p) return NULL;
    p->prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
    p->prop.location.type=CU_MEM_LOCATION_TYPE_DEVICE;
    if (!q4_driver(cuCtxGetDevice(&p->prop.location.id),"device") ||
        !q4_driver(cuMemGetAllocationGranularity(&p->page,&p->prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM),"granularity")) {
        free(p);return NULL;
    }
    if (unit) {
        if (unit%p->page) {free(p);return NULL;}
        p->page=unit;
    }
    p->reserved=((bytes+p->page-1)/p->page)*p->page;
    if (!q4_driver(cuMemAddressReserve(&p->base,p->reserved,0,0,0),"reserve")) {free(p);return NULL;}
    p->view=(ds4_gpu_tensor){.ptr=(void *)(uintptr_t)p->base,.bytes=bytes,.owner=Q4_VIRTUAL_OWNER,.device_id=0};
    if (p->page==(2ull<<20) && !q4_driver(cuMemAlloc(&p->table,(p->reserved/p->page)*sizeof(CUdeviceptr)),"block table")) {
        q4_release(&p->view);return NULL;
    }
    if (!q4_commit(&p->view,1)) {q4_release(&p->view);return NULL;}
    fprintf(stderr,"q4-pages reserved=%zu initial=%zu\n",p->reserved,p->mapped);
    return &p->view;
}
static ds4_gpu_tensor *q4_virtual_tensor(uint64_t bytes) {
    return q4_tensor_pages(bytes,0);
}
#ifdef Q4_ADAPTIVE
#define Q4_PART_BYTES 4718592ull
ds4_gpu_tensor *q4_bank_alloc(uint32_t count) {
    return q4_tensor_pages(count*Q4_PART_BYTES,4*Q4_PART_BYTES);
}
bool q4_bank_resize(ds4_gpu_tensor *t,uint32_t count) {
    return t && count && !(count%4) && q4_trim(t,count/4) && q4_commit(t,count*Q4_PART_BYTES);
}
void q4_bank_free(ds4_gpu_tensor *t) {q4_release(t);}
extern int q4_rebalance(uint64_t,uint64_t);
#endif
const float *q4_device_pages(const ds4_gpu_tensor *t) {
    if (t->owner==Q4_VIRTUAL_OWNER) {
        const q4_pages *p=(const q4_pages*)t;
        if (p->table) {
            static __thread unsigned reported;
            if (!reported++) fprintf(stderr,"q4-pages indexed CSA block lookup active\n");
            return (const float *)(uintptr_t)(p->table+1);
        }
    }
    return (const float *)t->ptr;
}
#ifndef Q4_PAGE_TEST
static ds4_gpu_tensor *q4_cache(bool managed,int tier,uint64_t bytes) {
    if (getenv("DS4_Q4_VMM") && bytes >= (4ull<<20) && g_n_gpus==1 && tier==0 &&
        DS4_MODEL_VARIANT==DS4_VARIANT_FLASH && DS4_N_HEAD_DIM==512 && DS4_N_INDEXER_HEAD_DIM==128)
        return q4_virtual_tensor(bytes);
    return metal_graph_alloc_kv_cache_tensor_on(managed,tier,bytes);
}
static bool q4_frontier(ds4_gpu_graph *g,uint64_t end,bool reset) {
    if (!getenv("DS4_Q4_VMM")) return true;
    // Server request threads do not inherit the startup thread's current context.
    // Both workers are launched with exactly one visible CUDA device.
    if (cudaSetDevice(0) != cudaSuccess) return false;
    if (reset && !q4_driver(cuCtxSynchronize(),"reset fence")) return false;
#ifdef Q4_ADAPTIVE
    uint64_t pending=0;
    for (unsigned i=0;i<DS4_N_LAYER;i++) {
        unsigned r=ds4_layer_compress_ratio(i);
        if (!r || !g->layer_comp_cap[i]) continue;
        ds4_gpu_tensor *parts[]={g->layer_attn_comp_cache[i],g->layer_index_comp_cache[i]};
        for (unsigned k=0;k<2;k++) {
            if (!parts[k] || parts[k]->owner!=Q4_VIRTUAL_OWNER) continue;
            q4_pages *p=(q4_pages*)parts[k];
            if (reset && !q4_trim(parts[k],1)) return false;
            uint64_t bytes=(end/r+2)*(k?512:2048);
            if (bytes>p->view.bytes) return false;
            uint64_t target=((bytes+p->page-1)/p->page)*p->page;
            if (target>p->mapped) pending+=target-p->mapped;
        }
    }
    if ((pending || reset || end%4096==0) && !q4_rebalance(pending,end)) return false;
#endif
    uint64_t mapped=0;
    for (unsigned i=0;i<DS4_N_LAYER;i++) {
        unsigned r=ds4_layer_compress_ratio(i);
        if (!r || !g->layer_comp_cap[i]) continue;
        uint64_t rows=end/r+2;
        ds4_gpu_tensor *a=g->layer_attn_comp_cache[i],*b=g->layer_index_comp_cache[i];
#ifndef Q4_ADAPTIVE
        if (reset && (!q4_trim(a,1) || !q4_trim(b,1))) return false;
#endif
        if (!q4_commit(a,rows*512*4) || !q4_commit(b,rows*128*4)) return false;
        if (a && a->owner==Q4_VIRTUAL_OWNER) mapped+=((q4_pages*)a)->mapped;
        if (b && b->owner==Q4_VIRTUAL_OWNER) mapped+=((q4_pages*)b)->mapped;
    }
    if (reset || end%4096==0) fprintf(stderr,"q4-pages end=%llu mapped=%llu\n",(unsigned long long)end,(unsigned long long)mapped);
    return true;
}
#endif
