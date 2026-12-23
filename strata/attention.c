// CPU attention, hyper-connections and rolling KV state from the pinned ds4 tree.
// We bind only one block at a time. Model storage belongs to the Strata reader.
#define DS4_NO_GPU
#ifdef RIHNO_PRECISION
static int rihno_probe_mode = -1;
static double rihno_probe_err, rihno_probe_norm;
void flash_precision_begin(int mode) {
    rihno_probe_mode = mode;
    rihno_probe_err = rihno_probe_norm = 0;
}
double flash_precision_error(void) {
    return rihno_probe_norm > 0 ? rihno_probe_err / rihno_probe_norm : -1;
}
#endif
#include "ds4.c"
#include "attention.h"
// Only the rolling window and compressor workspaces are mutable. ds4 appends
// compressed rows past the live counts, so speculative rows can use that tail.
typedef struct {
    uint64_t round;
    unsigned count;
    float *snapshots;
    uint32_t raw[4], attn[4], index[4];
} flash_trial;
struct flash_state {
    flash_trial trials[43];
    ds4_kv_cache kv;
    ds4_layer_weights w;
    ds4_weights end;
    ds4_model model;
    ds4_tensor fields[48];
    unsigned next[43], capacity;
    float post[4],comb[16];
};

flash_state *flash_create(unsigned capacity) {
    if (!capacity || capacity>4096) return NULL;
    flash_state *s=calloc(1,sizeof(*s));
    if (!s) return NULL;
    s->capacity=capacity;
    for(unsigned i=0;i<43;i++) g_ds4_compress_ratios[i]=ds4_expected_layer_compress_ratio(i);
    kv_cache_init(&s->kv,capacity,128);
    return s;
}
void flash_free(flash_state *s) {
    if (s) {
        for (unsigned l=0;l<43;l++) free(s->trials[l].snapshots);
        kv_cache_free(&s->kv);
        free(s);
    }
}
void flash_bind(flash_state *s, const uint8_t *data, uint64_t bytes, const flash_field *fields,unsigned count) {
    if (count>48) abort();
    s->model.map=data;
    s->model.size=bytes;
    memset(&s->w,0,sizeof(s->w));
    memset(&s->end,0,sizeof(s->end));
    for (unsigned i=0;i<count;i++) {
        const flash_field *f=&fields[i];
        ds4_tensor *t=&s->fields[i];
        *t=(ds4_tensor){.ndim=f->y?2:1,.dim={f->x,f->y},.type=f->type,.abs_offset=f->offset,
                        .bytes=f->bytes,.elements=f->x*(f->y?f->y:1)};
#define BIND(name) if(!strcmp(f->key,#name)) {s->w.name=t; continue;}
        BIND(hc_attn_fn) BIND(hc_attn_scale) BIND(hc_attn_base) BIND(attn_norm)
        BIND(attn_q_a) BIND(attn_q_a_norm) BIND(attn_q_b) BIND(attn_kv) BIND(attn_kv_a_norm)
        BIND(attn_sinks) BIND(attn_output_a) BIND(attn_output_b)
        BIND(attn_compressor_ape) BIND(attn_compressor_kv) BIND(attn_compressor_gate) BIND(attn_compressor_norm)
        BIND(indexer_attn_q_b) BIND(indexer_proj) BIND(indexer_compressor_ape) BIND(indexer_compressor_kv)
        BIND(indexer_compressor_gate) BIND(indexer_compressor_norm)
        BIND(hc_ffn_fn) BIND(hc_ffn_scale) BIND(hc_ffn_base) BIND(ffn_norm)
#undef BIND
#define BIND(name) if(!strcmp(f->key,#name)) {s->end.name=t; continue;}
        BIND(output_hc_fn) BIND(output_hc_scale) BIND(output_hc_base) BIND(output_norm)
#undef BIND
        abort();
    }
}
int flash_attention(flash_state *s,unsigned l,unsigned pos,const float *in,float *out,unsigned n,int batch) {
    if (l>=43 || s->trials[l].count || !n || pos!=s->next[l] || n>s->capacity-pos) return 0;
    ds4_layer_cache *c=&s->kv.layer[l];
    if (batch) {
        layer_attention_raw_swa_batch(out,&s->model,&s->w,c,in,n,l,pos,NULL,0);
        if (c->compress_ratio) {
            compressor_finish_prefill_state_cpu(c->attn_state_kv,c->attn_state_score,512,c->compress_ratio,pos+n);
            if (c->compress_ratio==4)
                compressor_finish_prefill_state_cpu(c->index_state_kv,c->index_state_score,128,4,pos+n);
        }
    } else {
        for (unsigned i=0;i<n;i++)
            layer_attention_raw_swa_one(out+16384*i,&s->model,&s->w,c,in+16384*i,l,pos+i,NULL,0);
    }
    s->next[l]+=n;
    return 1;
}
void flash_stats(flash_state *s,unsigned layer,unsigned *out) {
    ds4_layer_cache *c=&s->kv.layer[layer];
    out[0]=c->n_raw; out[1]=c->n_comp; out[2]=c->n_index_comp;
}
void flash_ffn_in(flash_state *s,const float *input,float *norm) {
    float cur[4096];
    hc_pre_from_state_one(&s->model,s->w.hc_ffn_fn,s->w.hc_ffn_scale,s->w.hc_ffn_base,input,cur,s->post,s->comb);
    rms_norm_weight(norm,cur,tensor_data(&s->model,s->w.ffn_norm),4096,DS4_RMS_EPS);
}
void flash_ffn_out(flash_state *s,const float *input,const float *update,float *output) {
    hc_post_one(output,update,input,s->post,s->comb,4096,4);
}
void flash_head(flash_state *s,const float *input,float *output) {
    float emb[4096];
    output_hc_head_one(emb,&s->model,&s->end,input);
    rms_norm_weight(output,emb,tensor_data(&s->model,s->end.output_norm),4096,DS4_RMS_EPS);
}

// Keep this layout paired with kv_cache_init in the pinned ds4 revision.
static size_t flash_transfer(ds4_layer_cache *c, float *buf, bool restore) {
    unsigned r=c->compress_ratio;
    size_t rows=r==4 ? 4*r : r;
    size_t idx=r==4 ? rows*DS4_N_INDEXER_HEAD_DIM : 0;
    float *parts[]={c->raw_kv,c->attn_state_kv,c->attn_state_score,c->index_state_kv,c->index_state_score};
    size_t sizes[]={c->cap_raw*DS4_N_HEAD_DIM,rows*DS4_N_HEAD_DIM,rows*DS4_N_HEAD_DIM,idx,idx};
    size_t off=0;
    for (unsigned i=0;i<5;i++) {
        if (buf && sizes[i]) {
            if (restore) memcpy(parts[i],buf+off,sizes[i]*sizeof(float));
            else memcpy(buf+off,parts[i],sizes[i]*sizeof(float));
        }
        off+=sizes[i];
    }
    return off;
}

int flash_try(flash_state *s,unsigned l,unsigned pos,uint64_t round,
              const float *in,float *out,unsigned count) {
    if (!s || l>=43 || !in || !out || !count || count>4 ||
        pos!=s->next[l] || count>s->capacity-pos) return 0;
    flash_trial *t=&s->trials[l];
    if (t->count || round<=t->round) return 0;
    ds4_layer_cache temp=s->kv.layer[l];
    size_t stride=flash_transfer(&temp,NULL,false);
    // Copy the mutable state into private storage before executing a branch.
    float *buf=malloc(count*stride*sizeof(float));
    if (!buf) return 0;
    flash_transfer(&temp,buf,false);
    for (unsigned i=0;i<count;i++) {
        float *base=buf+i*stride;
        if (i) memcpy(base,base-stride,stride*sizeof(float));
        temp.raw_kv=base;
        if (temp.compress_ratio) {
            size_t rows=temp.compress_ratio==4 ? 16 : temp.compress_ratio;
            temp.attn_state_kv=base+temp.cap_raw*DS4_N_HEAD_DIM;
            temp.attn_state_score=temp.attn_state_kv+rows*DS4_N_HEAD_DIM;
            if (temp.compress_ratio==4) {
                temp.index_state_kv=temp.attn_state_score+rows*DS4_N_HEAD_DIM;
                temp.index_state_score=temp.index_state_kv+rows*DS4_N_INDEXER_HEAD_DIM;
            }
        }
        layer_attention_raw_swa_one(out+16384*i,&s->model,&s->w,&temp,
                                    in+16384*i,l,pos+i,NULL,0);
        t->raw[i]=temp.n_raw;
        t->attn[i]=temp.n_comp;
        t->index[i]=temp.n_index_comp;
    }
    t->snapshots=buf;
    t->round=round;
    t->count=count;
    return 1;
}

int flash_resolve(flash_state *s,unsigned l,uint64_t round,unsigned keep) {
    if (!s || l>=43) return 0;
    flash_trial *t=&s->trials[l];
    if (!t->count || round!=t->round || keep>t->count) return 0;
    if (keep) {
        ds4_layer_cache *c=&s->kv.layer[l];
        unsigned i=keep-1;
        size_t stride=flash_transfer(c,NULL,false);
        flash_transfer(c,t->snapshots+i*stride,true);
        c->n_raw=t->raw[i];
        c->n_comp=t->attn[i];
        c->n_index_comp=t->index[i];
        s->next[l]+=keep;
    }
    free(t->snapshots);
    t->snapshots=NULL;
    t->count=0;
    return 1;
}
