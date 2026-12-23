#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct flash_state flash_state;
typedef struct {
    const char *key;
    uint64_t offset, bytes, x, y;
    uint32_t type;
} flash_field;
flash_state *flash_create(unsigned capacity);
void flash_free(flash_state *);
void flash_bind(flash_state *, const uint8_t *, uint64_t, const flash_field *, unsigned);
int flash_attention(flash_state *, unsigned layer, unsigned pos, const float *input, float *output, unsigned count, int batch);
// Single-path verification. A round must be newer than the previous round
// on this layer. Resolve with zero to abort or with a verified prefix length.
int flash_try(flash_state *, unsigned layer, unsigned pos, uint64_t round,
              const float *input, float *output, unsigned count);
int flash_resolve(flash_state *, unsigned layer, uint64_t round, unsigned keep);
void flash_ffn_in(flash_state *, const float *input, float *norm);
void flash_ffn_out(flash_state *, const float *input, const float *update, float *output);
void flash_head(flash_state *, const float *input, float *output);
void flash_stats(flash_state *, unsigned layer, unsigned *out);
#ifdef RIHNO_PRECISION
void flash_precision_begin(int mode);
double flash_precision_error(void);
#endif
#ifdef __cplusplus
}
#endif
