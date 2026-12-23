// Called only by the synchronous greedy server path. The current token
// has already been sampled and is always the first row of the batch.
#if defined(__linux__) && !defined(DS4_NO_GPU) && !defined(DS4_ROCM_BUILD)
extern int rihno_draft(const int *,int,int,int *,int,int);
int rihno_dist_verify(ds4_dist_session *,ds4_session *,const int *,unsigned,unsigned,
                      float *,char *,size_t);
int rihno_greedy_step(ds4_session *s,int first,int room,ds4_think_mode mode,
                      int *out,char *err,size_t errlen) {
    if (!s || !s->distributed || !s->checkpoint_valid || room<2 ||
        DS4_MODEL_FAMILY!=DS4_MODEL_FAMILY_DEEPSEEK4 || DS4_MODEL_VARIANT!=DS4_VARIANT_FLASH ||
        !s->graph.ssd_streaming || s->prefill_cap<2) return 0;
    const char *option=getenv("RIHNO_VERIFY");
    if (!option || strcmp(option,"1")) return 0;
    int max=room>=3 ? 2 : 1;
    if (getenv("RIHNO_PAIR_ONLY")) max=1;
    out[0]=first;
    int n=rihno_draft(s->checkpoint.v,s->checkpoint.len,first,out+1,max,s->ctx_size);
    if (n<=0 || n>max) return 0;
    for (int i=1;i<=n;i++) {
        if (out[i]<0 || (uint32_t)out[i]>=DS4_N_VOCAB ||
            ds4_token_is_stop_for_think_mode(s->engine,out[i],mode)) {
            n=i-1;
            break;
        }
    }
    if (!n) return 0;
    return rihno_dist_verify(s->distributed,s,out,n+1,s->checkpoint.len,s->logits,err,errlen);
}
#endif
int rihno_top(const float *logits) {
    return sample_argmax(logits,DS4_N_VOCAB);
}
