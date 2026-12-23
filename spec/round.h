/* Include inside ds4.c. One speculative round per session. The layer interval
 * is inclusive. Only append to the checkpoint until restore or acceptance.
 * A new save implicitly accepts the previous round and reuses its buffers. */
#ifndef DS4_NO_GPU
typedef struct {
    ds4_gpu_tensor *backup;
    uint64_t capacity;
    ds4_gpu_copy_span spans[6 * DS4_MAX_LAYER];
    uint32_t n, first, last, count;
    uint32_t comp[DS4_MAX_LAYER], index_comp[DS4_MAX_LAYER];
    int pos;
    bool active, valid, draft_valid;
    float logits[];
} rihno_round;

void rihno_clear(ds4_session *s) {
    rihno_round *r = s ? s->rihno_shadow : NULL;
    if (!r) return;
    if (r->backup) ds4_gpu_tensor_free(r->backup);
    free(r);
    s->rihno_shadow = NULL;
}

static bool rihno_round_copy(rihno_round *r) {
    bool ok = ds4_gpu_begin_commands() && spec_frontier_copy(r->spans, r->n);
    if (ok) ok = ds4_gpu_end_commands() != 0;
    if (!ok) (void)ds4_gpu_synchronize();
    return ok;
}

/* Keep the restore plan in the session. Compressed rows are append-only,
 * but the raw ring can wrap and compressor state changes even between emits. */
static bool rihno_span(rihno_round *r, ds4_gpu_tensor *t, uint64_t off,
                       uint64_t bytes, uint64_t *used) {
    if (!t || !bytes || r->n >= 6 * DS4_MAX_LAYER || bytes > UINT64_MAX - *used)
        return false;
    uint64_t size = ds4_gpu_tensor_bytes(t);
    if (off > size || bytes > size - off) return false;
    r->spans[r->n++] = (ds4_gpu_copy_span){NULL, *used, t, off, bytes};
    *used += bytes;
    return true;
}

int rihno_save(ds4_session *s, unsigned first, unsigned last, unsigned count) {
    if (!s || !s->engine) return 1;
    rihno_round *r = s->rihno_shadow;
    if (r) r->active = false;
    ds4_gpu_graph *g = &s->graph;
    if (ds4_session_is_cpu(s) || DS4_MODEL_FAMILY != DS4_MODEL_FAMILY_DEEPSEEK4 ||
        DS4_MODEL_VARIANT != DS4_VARIANT_FLASH || g->cuda_tp_attn_cache_dup ||
        g->dspark_cache_cap || first > last || last >= DS4_MAX_LAYER ||
        last >= ds4_model_normal_layer_count() || !count || count > g->raw_cap ||
        s->checkpoint.len < 0 || s->checkpoint.len > s->ctx_size ||
        count > (unsigned)(s->ctx_size - s->checkpoint.len) ||
        (!s->checkpoint_valid && s->checkpoint.len)) return 1;

    const size_t logits_bytes = (size_t)DS4_N_VOCAB * sizeof(float);
    if (!r) {
        r = calloc(1, sizeof(*r) + logits_bytes);
        if (!r) return 1;
        s->rihno_shadow = r;
    }
    r->n = 0;
    r->first = first;
    r->last = last;
    r->count = count;
    r->pos = s->checkpoint.len;
    r->valid = s->checkpoint_valid;
    r->draft_valid = s->mtp_draft_valid;
    const uint64_t row = (uint64_t)DS4_N_HEAD_DIM * sizeof(float);
    const uint32_t start = (uint32_t)r->pos % g->raw_cap;
    const uint32_t tail = count < g->raw_cap - start ? count : g->raw_cap - start;
    uint64_t used = 0;
    for (unsigned i = first; i <= last; i++) {
        r->comp[i] = g->layer_n_comp[i];
        r->index_comp[i] = g->layer_n_index_comp[i];
        ds4_gpu_tensor *raw = g->layer_raw_cache[i];
        if (!rihno_span(r, raw, start * row, tail * row, &used)) return 1;
        if (tail < count && !rihno_span(r, raw, 0, (count - tail) * row, &used)) return 1;
        const uint32_t ratio = ds4_layer_compress_ratio(i);
        if (!ratio) continue;
        ds4_gpu_tensor *state[] = {g->layer_attn_state_kv[i], g->layer_attn_state_score[i],
                                   g->layer_index_state_kv[i], g->layer_index_state_score[i]};
        for (unsigned j = 0; j < (ratio == 4 ? 4u : 2u); j++) {
            if (!state[j] || !rihno_span(r, state[j], 0, ds4_gpu_tensor_bytes(state[j]), &used))
                return 1;
        }
    }
    if (used > r->capacity) {
        if (r->backup) ds4_gpu_tensor_free(r->backup);
        r->capacity = 0;
        r->backup = ds4_gpu_tensor_alloc(used);
        if (!r->backup) return 1;
        r->capacity = used;
    }
    for (uint32_t i = 0; i < r->n; i++) r->spans[i].dst = r->backup;
    if (!rihno_round_copy(r)) return 1;
    if (s->logits) memcpy(r->logits, s->logits, logits_bytes);
    r->active = true;
    return 0;
}

int rihno_restore(ds4_session *s) {
    rihno_round *r = s ? s->rihno_shadow : NULL;
    if (!r || !r->active) return 1;
    r->active = false;
    s->checkpoint_valid = false;
    if (s->checkpoint.len < r->pos || (unsigned)(s->checkpoint.len - r->pos) > r->count)
        return 1;
    for (uint32_t i = 0; i < r->n; i++) {
        ds4_gpu_copy_span p = r->spans[i];
        r->spans[i] = (ds4_gpu_copy_span){(ds4_gpu_tensor *)p.src, p.src_offset,
                                          p.dst, p.dst_offset, p.bytes};
    }
    if (!rihno_round_copy(r)) return 1;
    for (unsigned i = r->first; i <= r->last; i++) {
        s->graph.layer_n_comp[i] = r->comp[i];
        s->graph.layer_n_index_comp[i] = r->index_comp[i];
    }
    if (s->logits) memcpy(s->logits, r->logits, (size_t)DS4_N_VOCAB * sizeof(float));
    s->checkpoint.len = r->pos;
    s->checkpoint_valid = r->valid;
    s->mtp_draft_valid = r->draft_valid;
    return 0;
}
#else
void rihno_clear(ds4_session *s) { (void)s; }
int rihno_save(ds4_session *s, unsigned first, unsigned last, unsigned count) {
    (void)s; (void)first; (void)last; (void)count;
    return 1;
}
int rihno_restore(ds4_session *s) { (void)s; return 1; }
#endif
