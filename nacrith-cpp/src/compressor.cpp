/**
 * compressor.cpp - High-level compressor integrating llama.cpp
 *
 * Combines all components into the nacrith_compressor_t:
 *   - llama.cpp for LLM inference
 *   - N-gram model for fast local prediction
 *   - Adaptive head for online bias correction
 *   - Context mixer for ensemble blending
 *   - Arithmetic coder for entropy coding
 *
 * This is the only C++ file (for llama.h compatibility).
 */

#include "nacrith.h"
#include "llama.h"
#include "ggml.h"

#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdio>

/* ================================================================
 * Internal compressor state
 * ================================================================ */

struct nacrith_compressor {
    nacrith_config_t   cfg;

    /* llama.cpp state */
    llama_model       *model;
    llama_context     *ctx;
    const llama_vocab *vocab;
    int                n_vocab;
    int                n_tokens;  /* tokens in KV cache */

    /* Ensemble components */
    nacrith_ngram_t    ngram;
    nacrith_adaptive_t adaptive;
    nacrith_mixer_t    mixer;
    nacrith_cdf_t      cdf_conv;

    /* Working buffers */
    double *llm_probs;     /* [vocab_size] */
    double *ngram_probs;   /* [vocab_size] */
    double *adjusted;      /* [vocab_size] */
    double *mixed;         /* [vocab_size] */
    double *entropy_buf;   /* [vocab_size] */
};

/* ================================================================
 * Softmax
 * ================================================================ */

static void softmax(const float *logits, int n, double *out) {
    float max_val = logits[0];
    for (int i = 1; i < n; i++) {
        if (logits[i] > max_val) max_val = logits[i];
    }
    double sum = 0;
    for (int i = 0; i < n; i++) {
        out[i] = exp((double)(logits[i] - max_val));
        sum += out[i];
    }
    double inv = 1.0 / sum;
    for (int i = 0; i < n; i++) {
        out[i] *= inv;
    }
}

/* ================================================================
 * Shannon entropy in bits
 * ================================================================ */

static double entropy(const double *probs, int n) {
    double h = 0;
    for (int i = 0; i < n; i++) {
        if (probs[i] > 1e-10) {
            h -= probs[i] * log2(probs[i]);
        }
    }
    return h;
}

/* ================================================================
 * Temperature scaling
 * ================================================================ */

static void apply_temperature(const double *probs, int n, double temp, double *out) {
    if (temp == 1.0) {
        memcpy(out, probs, n * sizeof(double));
        return;
    }
    double max_val = -1e30;
    for (int i = 0; i < n; i++) {
        out[i] = log(probs[i] + 1e-10) / temp;
        if (out[i] > max_val) max_val = out[i];
    }
    double sum = 0;
    for (int i = 0; i < n; i++) {
        out[i] = exp(out[i] - max_val);
        sum += out[i];
    }
    double inv = 1.0 / sum;
    for (int i = 0; i < n; i++) {
        out[i] *= inv;
    }
}

/* ================================================================
 * Config defaults
 * ================================================================ */

void nacrith_config_default(nacrith_config_t *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->model_path     = NULL;
    cfg->vocab_size     = NACRITH_VOCAB_SIZE;
    cfg->max_context    = NACRITH_MAX_CONTEXT;
    cfg->ngram_order    = NACRITH_DEFAULT_NGRAM_ORDER;
    cfg->mixer_lr       = NACRITH_DEFAULT_MIXER_LR;
    cfg->adaptive_lr    = NACRITH_DEFAULT_ADAPTIVE_LR;
    cfg->skip_threshold = NACRITH_DEFAULT_SKIP_THRESHOLD;
    cfg->warmup         = NACRITH_DEFAULT_WARMUP;
    cfg->temperature    = NACRITH_DEFAULT_TEMPERATURE;
    cfg->use_ngram      = true;
    cfg->use_adaptive   = true;
    cfg->use_skip       = true;
}

/* ================================================================
 * Create / Destroy
 * ================================================================ */

nacrith_compressor_t *nacrith_create(const nacrith_config_t *cfg) {
    auto *comp = (nacrith_compressor_t *)calloc(1, sizeof(nacrith_compressor_t));
    comp->cfg = *cfg;
    int vs = cfg->vocab_size;

    /* Initialize llama.cpp */
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99; /* offload all to GPU/Metal if available */

    comp->model = llama_model_load_from_file(cfg->model_path, mparams);
    if (!comp->model) {
        fprintf(stderr, "nacrith: failed to load model: %s\n", cfg->model_path);
        free(comp);
        return NULL;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = cfg->max_context;
    cparams.n_batch = cfg->max_context;

    comp->ctx = llama_init_from_model(comp->model, cparams);
    if (!comp->ctx) {
        fprintf(stderr, "nacrith: failed to create context\n");
        llama_model_free(comp->model);
        free(comp);
        return NULL;
    }

    comp->vocab   = llama_model_get_vocab(comp->model);
    comp->n_vocab = llama_vocab_n_tokens(comp->vocab);
    comp->n_tokens = 0;

    /* Override vocab_size from actual model */
    if (comp->n_vocab != vs) {
        fprintf(stderr, "nacrith: model vocab=%d, config vocab=%d, using model vocab\n",
                comp->n_vocab, vs);
        vs = comp->n_vocab;
        comp->cfg.vocab_size = vs;
    }

    /* Initialize ensemble components */
    if (cfg->use_ngram) {
        nacrith_ngram_init(&comp->ngram, cfg->ngram_order, vs);
    }
    if (cfg->use_adaptive) {
        nacrith_adaptive_init(&comp->adaptive, vs, cfg->adaptive_lr);
    }

    int num_models = 1;
    if (cfg->use_ngram) num_models++;
    nacrith_mixer_init(&comp->mixer, num_models, cfg->mixer_lr);

    nacrith_cdf_init(&comp->cdf_conv, vs);

    /* Allocate buffers */
    comp->llm_probs   = (double *)malloc(vs * sizeof(double));
    comp->ngram_probs  = (double *)malloc(vs * sizeof(double));
    comp->adjusted     = (double *)malloc(vs * sizeof(double));
    comp->mixed        = (double *)malloc(vs * sizeof(double));
    comp->entropy_buf  = (double *)malloc(vs * sizeof(double));

    return comp;
}

void nacrith_destroy(nacrith_compressor_t *comp) {
    if (!comp) return;

    if (comp->cfg.use_ngram) nacrith_ngram_free(&comp->ngram);
    if (comp->cfg.use_adaptive) nacrith_adaptive_free(&comp->adaptive);
    nacrith_cdf_free(&comp->cdf_conv);

    free(comp->llm_probs);
    free(comp->ngram_probs);
    free(comp->adjusted);
    free(comp->mixed);
    free(comp->entropy_buf);

    if (comp->ctx) llama_free(comp->ctx);
    if (comp->model) llama_model_free(comp->model);

    free(comp);
}

/* ================================================================
 * LLM forward pass with KV cache
 * ================================================================ */

static void llm_eval_token(nacrith_compressor_t *comp, int token_id) {
    llama_batch batch = llama_batch_get_one(&token_id, 1);
    llama_decode(comp->ctx, batch);
    comp->n_tokens++;
}

static void llm_eval_tokens(nacrith_compressor_t *comp, const int *ids, int n) {
    llama_batch batch = llama_batch_get_one(const_cast<int *>(ids), n);
    llama_decode(comp->ctx, batch);
    comp->n_tokens = n;
}

static void llm_get_probs(nacrith_compressor_t *comp, double *out) {
    const float *logits = llama_get_logits_ith(comp->ctx, -1);
    softmax(logits, comp->n_vocab, out);
}

static void llm_slide_cache(nacrith_compressor_t *comp, int keep) {
    int drop = comp->n_tokens - keep;
    if (drop <= 0) return;

    llama_memory_t mem = llama_get_memory(comp->ctx);
    llama_memory_seq_rm(mem, 0, 0, drop);
    llama_memory_seq_add(mem, 0, drop, -1, -drop);
    comp->n_tokens = keep;
}

static void llm_reset(nacrith_compressor_t *comp) {
    llama_memory_t mem = llama_get_memory(comp->ctx);
    llama_memory_clear(mem, true);
    comp->n_tokens = 0;
}

/**
 * Ensure LLM has processed context and get probabilities.
 * ctx/ctx_len is the context BEFORE the token we want to predict.
 */
static void llm_forward(nacrith_compressor_t *comp,
                         const int *ctx, int ctx_len, double *out) {
    if (ctx_len == 0) {
        if (comp->n_tokens == 0) {
            int bos = 0;
            llm_eval_tokens(comp, &bos, 1);
        }
    } else if (comp->n_tokens > 0 && ctx_len == comp->n_tokens) {
        /* Already up to date */
    } else if (comp->n_tokens > 0 && ctx_len == comp->n_tokens + 1) {
        llm_eval_token(comp, ctx[ctx_len - 1]);
    } else {
        llm_reset(comp);
        if (ctx_len > 0) {
            llm_eval_tokens(comp, ctx, ctx_len);
        } else {
            int bos = 0;
            llm_eval_tokens(comp, &bos, 1);
        }
    }
    llm_get_probs(comp, out);
}

/* ================================================================
 * Core compression/decompression loop
 * ================================================================ */

/**
 * Get blended probability distribution for next token.
 * Returns true if LLM was skipped.
 */
static bool get_probs(nacrith_compressor_t *comp,
                      const int *ctx, int ctx_len,
                      int token_index, double *final_probs,
                      const double **model_probs_out, int *n_models_out) {
    int vs = comp->cfg.vocab_size;
    bool in_warmup = (token_index < comp->cfg.warmup);

    /* N-gram prediction (always, for learning) */
    double *ng_probs = NULL;
    if (comp->cfg.use_ngram) {
        nacrith_ngram_predict(&comp->ngram, ctx, ctx_len, comp->ngram_probs);
        ng_probs = comp->ngram_probs;
    }

    /* During warmup: LLM only */
    if (in_warmup) {
        llm_forward(comp, ctx, ctx_len, comp->llm_probs);

        if (comp->cfg.temperature != 1.0) {
            apply_temperature(comp->llm_probs, vs, comp->cfg.temperature, final_probs);
        } else {
            memcpy(final_probs, comp->llm_probs, vs * sizeof(double));
        }
        *n_models_out = 0;
        return false;
    }

    /* Confidence-based LLM skip */
    bool skip_llm = false;
    if (comp->cfg.use_skip && ng_probs) {
        double ent = entropy(ng_probs, vs);
        skip_llm = (ent < comp->cfg.skip_threshold);
    }

    if (skip_llm) {
        /* Still need to keep LLM in sync: eval the token even if skipped */
        llm_forward(comp, ctx, ctx_len, comp->llm_probs);
        memcpy(final_probs, ng_probs, vs * sizeof(double));
        *n_models_out = 0;
        return true;
    }

    llm_forward(comp, ctx, ctx_len, comp->llm_probs);

    double *llm_out = comp->llm_probs;
    if (comp->cfg.temperature != 1.0) {
        apply_temperature(comp->llm_probs, vs, comp->cfg.temperature, comp->adjusted);
        llm_out = comp->adjusted;
    }

    /* Adaptive head */
    if (comp->cfg.use_adaptive) {
        nacrith_adaptive_adjust(&comp->adaptive, llm_out, comp->adjusted);
        llm_out = comp->adjusted;
    }

    /* Mixing */
    if (comp->mixer.num_models > 1 && ng_probs) {
        const double *prob_list[4];
        prob_list[0] = llm_out;
        int nm = 1;
        prob_list[nm++] = ng_probs;

        nacrith_mixer_mix(&comp->mixer, prob_list, vs, comp->mixed);
        memcpy(final_probs, comp->mixed, vs * sizeof(double));

        /* Store for mixer update */
        if (model_probs_out) {
            model_probs_out[0] = llm_out;
            model_probs_out[1] = ng_probs;
            *n_models_out = nm;
        }
    } else {
        memcpy(final_probs, llm_out, vs * sizeof(double));
        if (model_probs_out) {
            model_probs_out[0] = llm_out;
            *n_models_out = 1;
        }
    }

    return false;
}

static void update_models(nacrith_compressor_t *comp,
                          const int *ctx, int ctx_len,
                          int token, bool skipped,
                          const double **model_probs, int n_models,
                          const double *llm_adjusted) {
    if (comp->cfg.use_ngram) {
        nacrith_ngram_update(&comp->ngram, ctx, ctx_len, token);
    }
    if (!skipped) {
        if (comp->mixer.num_models > 1 && n_models > 1) {
            nacrith_mixer_update(&comp->mixer, token, model_probs);
        }
        if (comp->cfg.use_adaptive && llm_adjusted) {
            nacrith_adaptive_update(&comp->adaptive, token, llm_adjusted);
        }
    }
}

/* ================================================================
 * Public API: Compress
 * ================================================================ */

int nacrith_compress(nacrith_compressor_t *comp,
                     const int *token_ids, int num_tokens,
                     uint8_t **out_data, size_t *out_len,
                     int *out_bits) {
    int vs = comp->cfg.vocab_size;
    int max_ctx = comp->cfg.max_context;
    int keep = max_ctx - NACRITH_SLIDE_CHUNK;

    /* Reset state */
    llm_reset(comp);
    if (comp->cfg.use_ngram)    nacrith_ngram_reset(&comp->ngram);
    if (comp->cfg.use_adaptive) nacrith_adaptive_reset(&comp->adaptive);
    nacrith_mixer_reset(&comp->mixer);

    nacrith_encoder_t enc;
    nacrith_encoder_init(&enc);

    /* Context window (ring buffer of token IDs) */
    int *ctx = (int *)malloc(max_ctx * sizeof(int));
    int ctx_len = 0;

    double *final_probs = (double *)malloc(vs * sizeof(double));
    const double *model_probs[4] = {NULL};
    int n_models = 0;

    for (int i = 0; i < num_tokens; i++) {
        int token = token_ids[i];

        bool skipped = get_probs(comp, ctx, ctx_len, i,
                                 final_probs, model_probs, &n_models);

        /* Identify LLM adjusted probs for adaptive head update */
        const double *llm_adj = NULL;
        if (!skipped && n_models > 0) {
            llm_adj = model_probs[0];
        } else if (!skipped && comp->cfg.use_adaptive) {
            llm_adj = final_probs;
        }

        /* Encode */
        nacrith_cdf_convert(&comp->cdf_conv, final_probs, NACRITH_CDF_TOTAL);
        nacrith_encoder_encode(&enc, comp->cdf_conv.cdf, token);

        /* Update models */
        update_models(comp, ctx, ctx_len, token, skipped,
                      model_probs, n_models, llm_adj);

        /* Maintain context window */
        if (ctx_len < max_ctx) {
            ctx[ctx_len++] = token;
        } else {
            /* Slide: keep last 'keep' tokens */
            memmove(ctx, ctx + (ctx_len - keep), keep * sizeof(int));
            ctx_len = keep;
            ctx[ctx_len++] = token;
            llm_slide_cache(comp, keep);
        }

        if ((i + 1) % 100 == 0 || i == num_tokens - 1) {
            fprintf(stderr, "\rCompressing: %d/%d (%.1f%%)",
                    i + 1, num_tokens, 100.0 * (i + 1) / num_tokens);
        }
    }
    fprintf(stderr, "\n");

    if (out_bits) *out_bits = (int)enc.total_bits;
    nacrith_encoder_finish(&enc, out_data, out_len);

    free(ctx);
    free(final_probs);
    return 0;
}

/* ================================================================
 * Public API: Decompress
 * ================================================================ */

int nacrith_decompress(nacrith_compressor_t *comp,
                       const uint8_t *data, size_t data_len,
                       int num_tokens,
                       int **out_token_ids) {
    int vs = comp->cfg.vocab_size;
    int max_ctx = comp->cfg.max_context;
    int keep = max_ctx - NACRITH_SLIDE_CHUNK;

    /* Reset state */
    llm_reset(comp);
    if (comp->cfg.use_ngram)    nacrith_ngram_reset(&comp->ngram);
    if (comp->cfg.use_adaptive) nacrith_adaptive_reset(&comp->adaptive);
    nacrith_mixer_reset(&comp->mixer);

    nacrith_decoder_t dec;
    nacrith_decoder_init(&dec, data, data_len);

    int *ctx = (int *)malloc(max_ctx * sizeof(int));
    int ctx_len = 0;

    int *tokens = (int *)malloc(num_tokens * sizeof(int));
    double *final_probs = (double *)malloc(vs * sizeof(double));
    const double *model_probs[4] = {NULL};
    int n_models = 0;

    for (int i = 0; i < num_tokens; i++) {
        bool skipped = get_probs(comp, ctx, ctx_len, i,
                                 final_probs, model_probs, &n_models);

        const double *llm_adj = NULL;
        if (!skipped && n_models > 0) {
            llm_adj = model_probs[0];
        } else if (!skipped && comp->cfg.use_adaptive) {
            llm_adj = final_probs;
        }

        /* Decode */
        nacrith_cdf_convert(&comp->cdf_conv, final_probs, NACRITH_CDF_TOTAL);
        int token = nacrith_decoder_decode(&dec, comp->cdf_conv.cdf, vs);
        tokens[i] = token;

        /* Update models */
        update_models(comp, ctx, ctx_len, token, skipped,
                      model_probs, n_models, llm_adj);

        /* Maintain context */
        if (ctx_len < max_ctx) {
            ctx[ctx_len++] = token;
        } else {
            memmove(ctx, ctx + (ctx_len - keep), keep * sizeof(int));
            ctx_len = keep;
            ctx[ctx_len++] = token;
            llm_slide_cache(comp, keep);
        }

        if ((i + 1) % 100 == 0 || i == num_tokens - 1) {
            fprintf(stderr, "\rDecompressing: %d/%d (%.1f%%)",
                    i + 1, num_tokens, 100.0 * (i + 1) / num_tokens);
        }
    }
    fprintf(stderr, "\n");

    *out_token_ids = tokens;
    free(ctx);
    free(final_probs);
    return 0;
}
