/* Exercise the same rollback code with byte-addressed host tensors. */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
enum {
    DS4_MAX_LAYER = 3, DS4_N_VOCAB = 4, DS4_N_HEAD_DIM = 1,
    DS4_MODEL_FAMILY = 1, DS4_MODEL_FAMILY_DEEPSEEK4 = 1,
    DS4_MODEL_VARIANT = 2, DS4_VARIANT_FLASH = 2,
    RIHNO_TRY = 16, RIHNO_REPLAY = 32, DS4_DIST_WORK_F_RESET_SESSION = 4,
    DS4_DIST_WORK_F_ACK_ONLY = 8, DS4_DIST_WORK_F_OUTPUT_LOGITS = 2
};
typedef struct { uint64_t size; unsigned char data[256]; } ds4_gpu_tensor;
typedef struct {
    ds4_gpu_tensor *dst;
    uint64_t dst_offset;
    const ds4_gpu_tensor *src;
    uint64_t src_offset, bytes;
} ds4_gpu_copy_span;
typedef struct {
    unsigned cuda_tp_attn_cache_dup, dspark_cache_cap, raw_cap;
    unsigned layer_n_comp[3], layer_n_index_comp[3];
    ds4_gpu_tensor *layer_raw_cache[3], *layer_attn_state_kv[3], *layer_attn_state_score[3];
    ds4_gpu_tensor *layer_index_state_kv[3], *layer_index_state_score[3];
} ds4_gpu_graph;
typedef struct {
    void *rihno_shadow, *engine;
    ds4_gpu_graph graph;
    struct { int len; } checkpoint;
    int ctx_size;
    bool checkpoint_valid, mtp_draft_valid;
    float *logits;
} ds4_session;
static ds4_gpu_tensor *ds4_gpu_tensor_alloc(uint64_t n) {
    ds4_gpu_tensor *t = calloc(1, sizeof *t);
    assert(t && n <= sizeof t->data);
    t->size = n;
    return t;
}
static bool spec_frontier_copy(const ds4_gpu_copy_span *p, unsigned n) {
    for (; n; --n, ++p) {
        assert(p->src_offset + p->bytes <= p->src->size);
        assert(p->dst_offset + p->bytes <= p->dst->size);
        memcpy(p->dst->data + p->dst_offset, p->src->data + p->src_offset, p->bytes);
    }
    return true;
}
#define ds4_gpu_tensor_free free
#define ds4_gpu_tensor_bytes(t) ((t)->size)
#define ds4_session_is_cpu(s) false
#define ds4_gpu_begin_commands() 1
#define ds4_gpu_end_commands() 1
#define ds4_gpu_synchronize() 1
#define ds4_model_normal_layer_count() 3
#define ds4_layer_compress_ratio(i) ((i)==0 ? 0 : (i)==1 ? 4 : 128)
#define ds4_session_pos(s) ((s)->checkpoint.len)
#include "round.h"
typedef struct {
    ds4_session *session;
    uint64_t undo_request, undo_hash, token_hash;
    unsigned undo_pos, undo_count;
    bool token_hash_valid;
} ds4_dist_worker_session;
typedef struct { unsigned flags, pos0, n_tokens, layer_start, layer_end; } ds4_dist_work_fixed;
#include "worker.h"
int main(void) {
    ds4_gpu_tensor data[9] = {0}, original[9];
    float logits[4] = {1,2,3,4};
    ds4_session s = {.engine = data, .checkpoint_valid = true, .logits = logits,
        .ctx_size = 500000, .checkpoint = {127}, .graph = {
            .raw_cap = 4, .layer_raw_cache = {data,data+1,data+2},
            .layer_attn_state_kv = {NULL,data+3,data+4},
            .layer_attn_state_score = {NULL,data+5,data+6},
            .layer_index_state_kv = {NULL,data+7}, .layer_index_state_score = {NULL,data+8}
        }};
    for (unsigned i=0; i<9; ++i) {
        data[i].size = 16;
        for (unsigned j=0; j<16; ++j) data[i].data[j] = 16*i+j;
    }
    memcpy(original, data, sizeof data);
    ds4_dist_worker_session w = {.session = &s};
    ds4_dist_work_fixed work = {RIHNO_TRY,127,3,0,2};
    assert(!rihno_worker_transition(&w,&work,40,123));
    s.checkpoint.len += 3;
    s.graph.layer_n_comp[2]++;
    s.graph.layer_n_index_comp[1]++;
    logits[0] = 99;
    for (unsigned i=0; i<9; ++i) {
        memset(data[i].data,0,i<3 ? 8 : 16);
        memset(data[i].data+12,0,4);
    }
    work.flags = RIHNO_REPLAY;
    assert(rihno_worker_transition(&w,&work,41,123)); /* no discarded suffix */
    work.n_tokens = 2;
    assert(rihno_worker_transition(&w,&work,42,123));
    assert(rihno_worker_transition(&w,&work,41,124));
    assert(!rihno_worker_transition(&w,&work,41,123));
    assert(!memcmp(data,original,sizeof data));
    assert(s.checkpoint.len==127 && s.checkpoint_valid && logits[0]==1);
    assert(w.token_hash_valid && w.token_hash==123);
    assert(!s.graph.layer_n_comp[2] && !s.graph.layer_n_index_comp[1]);
    assert(rihno_worker_transition(&w,&work,41,123)); /* duplicate */
    work.flags = RIHNO_TRY;
    assert(!rihno_worker_transition(&w,&work,42,123));
    work.flags = 0;
    assert(!rihno_worker_transition(&w,&work,43,123) && !w.undo_count);
    rihno_clear(&s);
    assert(!s.rihno_shadow);
    return 0;
}
