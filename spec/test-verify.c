/* Deterministic coordinator harness. Each row predicts the next token. */
#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { RIHNO_TRY = 16, RIHNO_REPLAY = 32, DS4_DIST_ROUTE_F_OUTPUT_LOGITS = 1 };
static unsigned rihno_flags;
typedef struct { unsigned pos; bool invalid; } ds4_session;
typedef struct {
    struct { unsigned count; struct { unsigned flags; } entry[1]; } plan;
    struct { unsigned local_start, local_end, engine; bool local_can_output_head; } state;
    unsigned session_id, request_id, plan_generation;
    bool plan_ready;
} ds4_dist_session;

static unsigned saved, fail;
static int rihno_save(ds4_session *s, unsigned first, unsigned last, unsigned n) {
    assert(first == 0 && last == 19 && n == 3);
    saved = s->pos;
    return fail == 1;
}
static void rihno_clear(ds4_session *s) { assert(s->pos == saved); }
static int rihno_restore(ds4_session *s) {
    assert(s->pos == saved + 3);
    s->pos = saved;
    return fail == 2;
}
static int rihno_top(const float *scores) { return scores[1] > scores[0]; }
#define ds4_session_invalidate(s) ((s)->invalid = true)
#define ds4_engine_vocab_size(e) 2u
#define dist_now_sec() 0.0
#define dist_session_ensure_route(d,e,n) 0
static int dist_coordinator_eval_span(void *state, ds4_session *owner, void *plan,
        const int *tokens, unsigned n, unsigned pos, unsigned id, unsigned request,
        bool reset, float *out, char *err, size_t errlen) {
    assert(state && plan && tokens && err && errlen && !reset && id == 1);
    assert(pos == saved && pos == owner->pos);
    assert(rihno_flags == RIHNO_TRY || rihno_flags == RIHNO_REPLAY);
    const bool replay = rihno_flags == RIHNO_REPLAY;
    assert(request == (replay ? 12 : 11));
    assert(replay ? n < 3 : n == 3);
    if (fail == 3 && replay) return 1;
    for (unsigned i = 0; i < n; ++i) {
        unsigned k = replay ? 0 : 2*i;
        out[k] = i;
        out[k+1] = 1;
    }
    owner->pos += n;
    return 0;
}
#include "dist.h"

static void check(int second, int third, int expected) {
    ds4_dist_session d = {.plan.count=1, .state.local_can_output_head=true,
        .state.local_end=19, .session_id=1, .request_id=11, .plan_ready=true,
        .plan_generation=1};
    ds4_session s = {.pos=127};
    const int inputs[] = {0,second,third};
    char err[64] = {0};
    float logits[2] = {-1,-1};
    assert(rihno_dist_verify(&d,&s,inputs,3,127,logits,err,sizeof err) == expected);
    assert(!rihno_flags);
    if (expected < 0) {
        assert(s.invalid && !d.plan_ready && !d.plan_generation && err[0]);
    } else {
        assert(!s.invalid && s.pos == 127u + expected);
        assert(logits[0] == expected-1);
        assert(d.request_id == (expected == 0 ? 11 : expected == 3 ? 12 : 13));
    }
}
int main(void) {
    check(1,0,3);
    check(0,0,1); /* no later matches after the first rejection */
    check(1,1,2);
    fail=1; check(1,1,0);  /* save failure before any work */
    fail=2; check(1,1,-1); /* restore failure */
    fail=3; check(1,1,-1); /* replay failure */
    return 0;
}
