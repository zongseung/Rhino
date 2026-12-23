// The normal, synchronous request/response path is the barrier. Every worker
// saves a single undo point. A rejected suffix triggers a tagged replay from
// the same position. The next normal request retires an unused undo point.
int rihno_dist_verify(ds4_dist_session *d,ds4_session *owner,const int *tokens,
        unsigned n,unsigned pos,float *logits,char *err,size_t errlen) {
    if (dist_session_ensure_route(d,err,errlen)) return -1;
    if (n<2 || n>3 || !d->plan.count || !d->state.local_can_output_head ||
        (d->plan.entry[d->plan.count-1].flags & DS4_DIST_ROUTE_F_OUTPUT_LOGITS)) return 0;
    const unsigned vocab=ds4_engine_vocab_size(d->state.engine);
    const size_t stride=(size_t)vocab*sizeof(float);
    float *rows=malloc(n*stride);
    if (!rows) return 0;
    double start=dist_now_sec();
    if (rihno_save(owner,d->state.local_start,d->state.local_end,n)) {
        rihno_clear(owner);
        free(rows);
        return 0;
    }
    rihno_flags=RIHNO_TRY;
    int rc=dist_coordinator_eval_span(&d->state,owner,&d->plan,tokens,n,pos,
                                     d->session_id,d->request_id++,false,rows,err,errlen);
    rihno_flags=0;
    unsigned keep=1;
    if (!rc) {
        while (keep<n && rihno_top(rows+(keep-1)*vocab)==tokens[keep]) ++keep;
        if (keep==n) {
            memcpy(logits,rows+(keep-1)*vocab,stride);
        } else {
            rc=rihno_restore(owner);
            if (!rc) {
                rihno_flags=RIHNO_REPLAY;
                rc=dist_coordinator_eval_span(&d->state,owner,&d->plan,tokens,keep,pos,
                                             d->session_id,d->request_id++,false,logits,err,errlen);
                rihno_flags=0;
            }
        }
    }
    free(rows);
    fprintf(stderr,"rihno: verify pos=%u rows=%u keep=%u replay=%d ms=%.2f rc=%d\n",
            pos,n,keep,(int)(keep<n),(dist_now_sec()-start)*1000,rc);
    if (rc) {
        d->plan_ready=false;
        d->plan_generation=0;
        ds4_session_invalidate(owner);
        if (errlen && !err[0]) snprintf(err,errlen,"distributed verification failed");
        return -1;
    }
    return (int)keep;
}
