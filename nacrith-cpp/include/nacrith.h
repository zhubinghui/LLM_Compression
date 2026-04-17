/**
 * nacrith.h - Neural Arithmetic Compression Library
 *
 * C/C++ rewrite of Nacrith-GPU's core compression pipeline:
 *   - Arithmetic encoder/decoder (32-bit precision)
 *   - N-gram model (order 1-4, interpolated backoff)
 *   - Adaptive head (online bias correction)
 *   - Context mixer (exponential weights)
 *   - CDF conversion (2^24 precision)
 *   - LLM integration via llama.cpp
 *
 * All operations are deterministic for lossless codec symmetry.
 */

#ifndef NACRITH_H
#define NACRITH_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ================================================================
 * Configuration
 * ================================================================ */

#define NACRITH_VOCAB_SIZE       49152
#define NACRITH_CDF_TOTAL        (1 << 24)
#define NACRITH_CDF_MIN_PROB     1
#define NACRITH_MAX_CONTEXT      2048
#define NACRITH_SLIDE_CHUNK      512

/* Feature flags (stored in file header) */
#define NACRITH_FLAG_NGRAM       0x01
#define NACRITH_FLAG_ADAPTIVE    0x04
#define NACRITH_FLAG_SKIP        0x08

/* Default hyperparameters */
#define NACRITH_DEFAULT_NGRAM_ORDER    4
#define NACRITH_DEFAULT_MIXER_LR       0.5
#define NACRITH_DEFAULT_ADAPTIVE_LR    0.001
#define NACRITH_DEFAULT_SKIP_THRESHOLD 1.5
#define NACRITH_DEFAULT_WARMUP         100
#define NACRITH_DEFAULT_TEMPERATURE    1.0

/* N-gram table limits */
#define NACRITH_NGRAM_MAX_TABLE   500000
#define NACRITH_NGRAM_MAX_INNER   64
#define NACRITH_NGRAM_ESCAPE      5

/* ================================================================
 * Arithmetic Coder
 * ================================================================ */

typedef struct {
    uint32_t low;
    uint32_t high;
    int      pending_bits;
    uint8_t *buf;
    size_t   buf_cap;
    size_t   buf_len;
    uint8_t  cur_byte;
    int      bits_in_cur;
    int64_t  total_bits;
} nacrith_encoder_t;

typedef struct {
    const uint8_t *data;
    size_t         data_len;
    size_t         byte_pos;
    uint8_t        bit_buf;
    int            bits_left;
    uint32_t       low;
    uint32_t       high;
    uint32_t       value;
} nacrith_decoder_t;

void nacrith_encoder_init(nacrith_encoder_t *enc);
void nacrith_encoder_encode(nacrith_encoder_t *enc, const int64_t *cdf, int symbol);
int  nacrith_encoder_finish(nacrith_encoder_t *enc, uint8_t **out, size_t *out_len);
void nacrith_encoder_free(nacrith_encoder_t *enc);

void nacrith_decoder_init(nacrith_decoder_t *dec, const uint8_t *data, size_t len);
int  nacrith_decoder_decode(nacrith_decoder_t *dec, const int64_t *cdf, int num_symbols);

/* ================================================================
 * N-gram Model
 * ================================================================ */

typedef struct {
    uint64_t *keys;
    int32_t  *values;
    int       capacity;
    int       count;
    uint64_t *fifo_keys;
    int       fifo_head;
    int       fifo_count;
} nacrith_slot_map_t;

typedef struct {
    int      max_order;
    int      vocab_size;
    double  *unigram_counts;   /* [vocab_size] */
    int64_t  total_unigram;

    /* Per-order slot maps: open-addressing hash tables */
    nacrith_slot_map_t slot_maps[5]; /* orders 1..4 (index 0 unused) */

    int32_t *inner_ids;        /* [MAX_TABLE * MAX_INNER] per order */
    int32_t *inner_counts;
    int16_t *inner_sizes;      /* [MAX_TABLE] per order */
    int32_t *ctx_totals;
    int      next_slot[5];
} nacrith_ngram_t;

void nacrith_ngram_init(nacrith_ngram_t *ng, int max_order, int vocab_size);
void nacrith_ngram_reset(nacrith_ngram_t *ng);
void nacrith_ngram_predict(nacrith_ngram_t *ng, const int *ctx, int ctx_len, double *out);
void nacrith_ngram_update(nacrith_ngram_t *ng, const int *ctx, int ctx_len, int token);
void nacrith_ngram_free(nacrith_ngram_t *ng);

/* ================================================================
 * Adaptive Head
 * ================================================================ */

typedef struct {
    int     vocab_size;
    double  lr;
    double *bias;       /* [vocab_size] */
    double *log_buf;    /* [vocab_size] */
    double *grad_buf;   /* [vocab_size] */
} nacrith_adaptive_t;

void nacrith_adaptive_init(nacrith_adaptive_t *ah, int vocab_size, double lr);
void nacrith_adaptive_reset(nacrith_adaptive_t *ah);
void nacrith_adaptive_adjust(nacrith_adaptive_t *ah, const double *probs, double *out);
void nacrith_adaptive_update(nacrith_adaptive_t *ah, int token, const double *adjusted);
void nacrith_adaptive_free(nacrith_adaptive_t *ah);

/* ================================================================
 * Context Mixer
 * ================================================================ */

typedef struct {
    int     num_models;
    double  lr;
    double  weights[4];
    double  log_weights[4];
    double  initial_weights[4];
} nacrith_mixer_t;

void nacrith_mixer_init(nacrith_mixer_t *mx, int num_models, double lr);
void nacrith_mixer_reset(nacrith_mixer_t *mx);
void nacrith_mixer_mix(nacrith_mixer_t *mx, const double **probs_list, int vocab_size, double *out);
void nacrith_mixer_update(nacrith_mixer_t *mx, int token, const double **probs_list);

/* ================================================================
 * CDF Conversion
 * ================================================================ */

typedef struct {
    int      vocab_size;
    double  *float_buf;
    int64_t *counts;
    int64_t *cdf;       /* [vocab_size + 1] */
} nacrith_cdf_t;

void nacrith_cdf_init(nacrith_cdf_t *c, int vocab_size);
void nacrith_cdf_convert(nacrith_cdf_t *c, const double *probs, int64_t total);
void nacrith_cdf_free(nacrith_cdf_t *c);

/* ================================================================
 * High-level Compressor (integrates llama.cpp)
 * ================================================================ */

typedef struct nacrith_compressor nacrith_compressor_t;

typedef struct {
    const char *model_path;    /* path to GGUF model file */
    int         vocab_size;
    int         max_context;
    int         ngram_order;
    double      mixer_lr;
    double      adaptive_lr;
    double      skip_threshold;
    int         warmup;
    double      temperature;
    bool        use_ngram;
    bool        use_adaptive;
    bool        use_skip;
} nacrith_config_t;

/* Fill config with defaults */
void nacrith_config_default(nacrith_config_t *cfg);

/* Create/destroy compressor */
nacrith_compressor_t *nacrith_create(const nacrith_config_t *cfg);
void nacrith_destroy(nacrith_compressor_t *comp);

/* Compress text: returns 0 on success */
int nacrith_compress(nacrith_compressor_t *comp,
                     const int *token_ids, int num_tokens,
                     uint8_t **out_data, size_t *out_len,
                     int *out_bits);

/* Decompress: returns 0 on success */
int nacrith_decompress(nacrith_compressor_t *comp,
                       const uint8_t *data, size_t data_len,
                       int num_tokens,
                       int **out_token_ids);

#ifdef __cplusplus
}
#endif

#endif /* NACRITH_H */
