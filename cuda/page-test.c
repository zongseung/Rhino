#include <assert.h>
#include <stdio.h>
#include <stdbool.h>
#include <stdlib.h>
#include "ds4_gpu_mgpu.h"
#define Q4_PAGE_TEST
static void native_free(ds4_gpu_tensor *t){assert(!t);}
#define ds4_gpu_tensor_free native_free
#include "q4-pages.h"
int main(void) {
    CUcontext ctx;
    assert(!cuInit(0) && !cuDevicePrimaryCtxRetain(&ctx,0) && !cuCtxSetCurrent(ctx));
    ds4_gpu_tensor *t=q4_virtual_tensor(256ull<<20);
    assert(t);
    q4_pages *p=(q4_pages*)t;
    assert(p->mapped==p->page && p->page*3<=t->bytes);
    assert(q4_commit(t,2*p->page+1) && p->mapped==3*p->page);
    unsigned data[2]={101,203},back[2]={0};
    assert(!cuMemcpyHtoD(p->base+p->page-4,data,8));
    assert(!cuMemcpyDtoH(back,p->base+p->page-4,8) && back[0]==101 && back[1]==203);
    assert(q4_trim(t,1) && p->mapped==p->page && !q4_commit(t,t->bytes+1));
    assert(q4_commit(t,t->bytes) && !cuMemcpyDtoH(back,p->base+p->page-4,4) && back[0]==101);
    q4_release(t);
    puts("page boundary, release, regrowth passed");
}
