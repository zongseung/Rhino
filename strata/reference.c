// Link the pinned ds4 CPU kernels only in the parity test executable.
#define DS4_NO_GPU
#include "ds4.c"

float reference_dot(unsigned type, const uint8_t *row, const float *x, int n) {
    if (type == 12) return ds4_vec_dot_q4_K_f32(n, (const block_q4_K *)row, x);
    if (type == 8) return dot_q8_0_row_f32_ref(row, x, n, n/32);
    if (type == 1) return dot_f16_row((const uint16_t *)row, x, n);
    abort();
}
void reference_mid(float *out, const float *gate, const float *up, float clamp) {
    swiglu(out, gate, up, 2048, clamp);
}
void reference_route(const float *logits, const float *bias, int *ids, float *weights) {
    float probs[256], scores[256];
    for (int i=0;i<256;i++) {
        probs[i]=sqrtf(softplus_stable(logits[i]));
        scores[i]=probs[i]+(bias ? bias[i] : 0);
    }
    if (bias) topk_desc(scores,256,6,ids);
    float sum=0;
    for (int i=0;i<6;i++) sum+=probs[ids[i]];
    for (int i=0;i<6;i++) weights[i]=probs[ids[i]]/fmaxf(sum,0x1p-14f)*1.5f;
}
