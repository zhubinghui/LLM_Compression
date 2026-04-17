/**
 * ngram_model.c - Token-level N-gram model with interpolated backoff
 *
 * C rewrite of Nacrith's ngram_model.py. Uses open-addressing hash tables
 * instead of Python dicts, flat arrays for inner storage.
 */

#include "nacrith.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* Hash table load factor threshold for resizing */
#define HASH_LOAD_FACTOR 0.7
/* Initial hash table capacity */
#define HASH_INIT_CAP    (1 << 20)  /* ~1M entries */
/* Sentinel for empty hash slots */
#define HASH_EMPTY       0xFFFFFFFFFFFFFFFFULL

/* ---- Context hash (matches Python _context_hash exactly) ---- */

static uint64_t context_hash(const int *tokens, int len, int order) {
    uint64_t h = 0;
    int start = len - order;
    for (int i = start; i < len; i++) {
        h = (h * 49157 + (uint64_t)tokens[i]) & 0xFFFFFFFFFFFFFFFFULL;
    }
    return h;
}

/* ---- Slot map: open-addressing hash table (uint64_t -> int32_t) ---- */

typedef nacrith_slot_map_t slot_map_t;

static void slot_map_init(slot_map_t *sm, int cap) {
    sm->capacity = cap;
    sm->count = 0;
    sm->keys = (uint64_t *)malloc(cap * sizeof(uint64_t));
    sm->values = (int32_t *)malloc(cap * sizeof(int32_t));
    memset(sm->keys, 0xFF, cap * sizeof(uint64_t)); /* all HASH_EMPTY */

    sm->fifo_keys = (uint64_t *)malloc(NACRITH_NGRAM_MAX_TABLE * sizeof(uint64_t));
    sm->fifo_head = 0;
    sm->fifo_count = 0;
}

static void slot_map_free(slot_map_t *sm) {
    free(sm->keys);
    free(sm->values);
    free(sm->fifo_keys);
}

static void slot_map_reset(slot_map_t *sm) {
    memset(sm->keys, 0xFF, sm->capacity * sizeof(uint64_t));
    sm->count = 0;
    sm->fifo_head = 0;
    sm->fifo_count = 0;
}

static int slot_map_find(const slot_map_t *sm, uint64_t key) {
    uint32_t idx = (uint32_t)(key % (uint64_t)sm->capacity);
    for (;;) {
        if (sm->keys[idx] == HASH_EMPTY) return -1;
        if (sm->keys[idx] == key) return sm->values[idx];
        idx = (idx + 1) % sm->capacity;
    }
}

static void slot_map_insert(slot_map_t *sm, uint64_t key, int32_t value) {
    uint32_t idx = (uint32_t)(key % (uint64_t)sm->capacity);
    for (;;) {
        if (sm->keys[idx] == HASH_EMPTY) {
            sm->keys[idx] = key;
            sm->values[idx] = value;
            sm->count++;
            /* Add to FIFO */
            int fi = (sm->fifo_head + sm->fifo_count) % NACRITH_NGRAM_MAX_TABLE;
            sm->fifo_keys[fi] = key;
            sm->fifo_count++;
            return;
        }
        if (sm->keys[idx] == key) {
            sm->values[idx] = value;
            return;
        }
        idx = (idx + 1) % sm->capacity;
    }
}

static void slot_map_remove(slot_map_t *sm, uint64_t key) {
    uint32_t idx = (uint32_t)(key % (uint64_t)sm->capacity);
    for (;;) {
        if (sm->keys[idx] == HASH_EMPTY) return;
        if (sm->keys[idx] == key) {
            /* Robin Hood deletion: shift subsequent entries */
            sm->keys[idx] = HASH_EMPTY;
            sm->count--;
            uint32_t next = (idx + 1) % sm->capacity;
            while (sm->keys[next] != HASH_EMPTY) {
                uint32_t natural = (uint32_t)(sm->keys[next] % (uint64_t)sm->capacity);
                /* Check if 'next' is displaced past 'idx' */
                bool displaced;
                if (next >= idx) {
                    displaced = (natural <= idx || natural > next);
                } else {
                    displaced = (natural <= idx && natural > next);
                }
                if (displaced) {
                    sm->keys[idx] = sm->keys[next];
                    sm->values[idx] = sm->values[next];
                    sm->keys[next] = HASH_EMPTY;
                    idx = next;
                }
                next = (next + 1) % sm->capacity;
            }
            return;
        }
        idx = (idx + 1) % sm->capacity;
    }
}

static int32_t slot_map_evict_oldest(slot_map_t *sm) {
    /* Pop from FIFO head, find and remove from hash table */
    while (sm->fifo_count > 0) {
        uint64_t key = sm->fifo_keys[sm->fifo_head];
        sm->fifo_head = (sm->fifo_head + 1) % NACRITH_NGRAM_MAX_TABLE;
        sm->fifo_count--;
        int32_t val = slot_map_find(sm, key);
        if (val >= 0) {
            slot_map_remove(sm, key);
            return val;
        }
    }
    return -1;
}

/* ---- N-gram model ---- */

/* Per-order data offset macro */
#define ORDER_OFFSET(order) (((order) - 1) * NACRITH_NGRAM_MAX_TABLE)

void nacrith_ngram_init(nacrith_ngram_t *ng, int max_order, int vocab_size) {
    ng->max_order = max_order;
    ng->vocab_size = vocab_size;

    ng->unigram_counts = (double *)calloc(vocab_size, sizeof(double));
    ng->total_unigram = 0;

    /* Allocate slot maps */
    for (int o = 1; o <= max_order; o++) {
        slot_map_init((slot_map_t *)&ng->slot_maps[o], HASH_INIT_CAP);
    }

    /* Allocate flat arrays for all orders combined */
    size_t total_slots = (size_t)max_order * NACRITH_NGRAM_MAX_TABLE;
    ng->inner_ids    = (int32_t *)malloc(total_slots * NACRITH_NGRAM_MAX_INNER * sizeof(int32_t));
    ng->inner_counts = (int32_t *)malloc(total_slots * NACRITH_NGRAM_MAX_INNER * sizeof(int32_t));
    ng->inner_sizes  = (int16_t *)calloc(total_slots, sizeof(int16_t));
    ng->ctx_totals   = (int32_t *)calloc(total_slots, sizeof(int32_t));

    memset(ng->next_slot, 0, sizeof(ng->next_slot));
}

void nacrith_ngram_reset(nacrith_ngram_t *ng) {
    memset(ng->unigram_counts, 0, ng->vocab_size * sizeof(double));
    ng->total_unigram = 0;
    for (int o = 1; o <= ng->max_order; o++) {
        slot_map_reset((slot_map_t *)&ng->slot_maps[o]);
        ng->next_slot[o] = 0;
    }
    size_t total_slots = (size_t)ng->max_order * NACRITH_NGRAM_MAX_TABLE;
    memset(ng->inner_sizes, 0, total_slots * sizeof(int16_t));
    memset(ng->ctx_totals, 0, total_slots * sizeof(int32_t));
}

void nacrith_ngram_predict(nacrith_ngram_t *ng, const int *ctx, int ctx_len, double *out) {
    int vs = ng->vocab_size;

    /* Start with Laplace-smoothed unigram */
    double denom = 1.0 / (ng->total_unigram + vs);
    for (int i = 0; i < vs; i++) {
        out[i] = (ng->unigram_counts[i] + 1.0) * denom;
    }

    for (int order = 1; order <= ng->max_order; order++) {
        if (ctx_len < order) break;

        uint64_t h = context_hash(ctx, ctx_len, order);
        int32_t slot = slot_map_find((slot_map_t *)&ng->slot_maps[order], h);
        if (slot < 0) continue;

        size_t base = (size_t)ORDER_OFFSET(order) + (size_t)slot;
        int total = ng->ctx_totals[base];
        if (total == 0) continue;

        double lam = (double)total / (total + NACRITH_NGRAM_ESCAPE);
        double inv_lam = 1.0 - lam;

        int size = ng->inner_sizes[base];
        int32_t *ids = ng->inner_ids + (size_t)base * NACRITH_NGRAM_MAX_INNER;
        int32_t *cts = ng->inner_counts + (size_t)base * NACRITH_NGRAM_MAX_INNER;

        /* Compute sum of counts */
        double sum = 0;
        for (int j = 0; j < size; j++) sum += cts[j];
        if (sum <= 0) continue;
        double inv_sum = 1.0 / sum;

        /* Blend: out = inv_lam * out + lam * order_dist */
        for (int i = 0; i < vs; i++) {
            out[i] *= inv_lam;
        }
        for (int j = 0; j < size; j++) {
            out[ids[j]] += lam * cts[j] * inv_sum;
        }
    }
}

void nacrith_ngram_update(nacrith_ngram_t *ng, const int *ctx, int ctx_len, int token) {
    ng->unigram_counts[token] += 1.0;
    ng->total_unigram++;

    for (int order = 1; order <= ng->max_order; order++) {
        if (ctx_len < order) break;

        uint64_t h = context_hash(ctx, ctx_len, order);
        slot_map_t *sm = (slot_map_t *)&ng->slot_maps[order];
        int32_t slot = slot_map_find(sm, h);

        if (slot < 0) {
            /* New context: evict if full */
            if (sm->count >= NACRITH_NGRAM_MAX_TABLE) {
                int32_t evicted = slot_map_evict_oldest(sm);
                if (evicted >= 0) {
                    /* Recycle slot */
                    slot = evicted;
                } else {
                    slot = ng->next_slot[order]++;
                }
            } else {
                slot = ng->next_slot[order]++;
            }
            slot_map_insert(sm, h, slot);

            size_t base = (size_t)ORDER_OFFSET(order) + (size_t)slot;
            int32_t *ids = ng->inner_ids + (size_t)base * NACRITH_NGRAM_MAX_INNER;
            int32_t *cts = ng->inner_counts + (size_t)base * NACRITH_NGRAM_MAX_INNER;
            ids[0] = token;
            cts[0] = 1;
            ng->inner_sizes[base] = 1;
            ng->ctx_totals[base] = 1;
            continue;
        }

        size_t base = (size_t)ORDER_OFFSET(order) + (size_t)slot;
        int size = ng->inner_sizes[base];
        int32_t *ids = ng->inner_ids + (size_t)base * NACRITH_NGRAM_MAX_INNER;
        int32_t *cts = ng->inner_counts + (size_t)base * NACRITH_NGRAM_MAX_INNER;

        /* Search for token */
        int found = -1;
        for (int j = 0; j < size; j++) {
            if (ids[j] == token) { found = j; break; }
        }

        if (found >= 0) {
            cts[found]++;
            ng->ctx_totals[base]++;
        } else if (size < NACRITH_NGRAM_MAX_INNER) {
            ids[size] = token;
            cts[size] = 1;
            ng->inner_sizes[base] = size + 1;
            ng->ctx_totals[base]++;
        } else {
            /* Full: evict min-count entry */
            int min_count = cts[0], min_idx = 0;
            for (int j = 1; j < size; j++) {
                if (cts[j] < min_count) { min_count = cts[j]; min_idx = j; }
            }
            if (min_count == 1) {
                /* Shift and replace */
                for (int j = min_idx; j < size - 1; j++) {
                    ids[j] = ids[j + 1];
                    cts[j] = cts[j + 1];
                }
                ids[size - 1] = token;
                cts[size - 1] = 1;
            }
        }
    }
}

void nacrith_ngram_free(nacrith_ngram_t *ng) {
    free(ng->unigram_counts);
    for (int o = 1; o <= ng->max_order; o++) {
        slot_map_free((slot_map_t *)&ng->slot_maps[o]);
    }
    free(ng->inner_ids);
    free(ng->inner_counts);
    free(ng->inner_sizes);
    free(ng->ctx_totals);
}
