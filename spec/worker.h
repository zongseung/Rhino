// Called with state->mu held, after wire validation and before prefix checks.
static int rihno_worker_transition(ds4_dist_worker_session *w, const ds4_dist_work_fixed *work,
                                    uint64_t id, uint64_t prefix) {
    unsigned flags=work->flags & (RIHNO_TRY | RIHNO_REPLAY);
    if (flags && (work->flags & (DS4_DIST_WORK_F_RESET_SESSION|DS4_DIST_WORK_F_ACK_ONLY|
                                 DS4_DIST_WORK_F_OUTPUT_LOGITS))) return 1;
    if (flags==RIHNO_REPLAY) {
        if (!w->undo_count || id!=w->undo_request+1 || work->pos0!=w->undo_pos ||
            prefix!=w->undo_hash || !work->n_tokens || work->n_tokens>=w->undo_count ||
            rihno_restore(w->session)) return 1;
        w->token_hash=w->undo_hash;
        w->token_hash_valid=true;
        w->undo_count=0;
    } else if (flags==RIHNO_TRY) {
        if (work->n_tokens<2 || work->n_tokens>3 ||
            (unsigned)ds4_session_pos(w->session)!=work->pos0 ||
            rihno_save(w->session,work->layer_start,work->layer_end,work->n_tokens)) return 1;
        w->undo_request=id;
        w->undo_pos=work->pos0;
        w->undo_hash=prefix;
        w->undo_count=work->n_tokens;
    } else if (flags) return 1;
    else w->undo_count=0;
    return 0;
}
