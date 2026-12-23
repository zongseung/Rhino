// Compile against an isolated, prepared ds4 tree with dead code elimination.
#include "ds4_distributed.c"
#include <assert.h>

int main(void) {
    ds4_dist_kv_layout a = {.ctx=500000,.prefill_cap=2,.raw_cap=256,
        .raw_window=128,.comp_cap=125002,.token_count=128,.n_layers=43,
        .head_dim=512,.indexer_head_dim=128,.raw_live=128};
    ds4_dist_kv_layout b=a;
    unsetenv("RIHNO_MIXED_ROWS");
    assert(dist_kv_layout_matches(&a,&b,true));
    b.prefill_cap=4;
    assert(!dist_kv_layout_matches(&a,&b,true));
    setenv("RIHNO_MIXED_ROWS","1",1);
    assert(!dist_kv_layout_matches(&a,&b,false));
    assert(dist_kv_layout_matches(&a,&b,true));
    b.prefill_cap=8;
    assert(dist_kv_layout_matches(&b,&a,true));
    b.prefill_cap=16;
    assert(!dist_kv_layout_matches(&a,&b,true));
    b.prefill_cap=4;
#define MISMATCH(field) do { b.field++; assert(!dist_kv_layout_matches(&a,&b,true)); b.field--; } while (0)
    MISMATCH(ctx);
    MISMATCH(raw_cap);
    MISMATCH(raw_window);
    MISMATCH(comp_cap);
    MISMATCH(token_count);
    MISMATCH(n_layers);
    MISMATCH(head_dim);
    MISMATCH(indexer_head_dim);
    MISMATCH(raw_live);
    puts("Mixed stage KV guards OK");
}
