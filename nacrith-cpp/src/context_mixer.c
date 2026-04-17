/**
 * context_mixer.c - Adaptive linear context mixer with exponential weights
 *
 * C rewrite of Nacrith's context_mixer.py.
 * Linear mixing: mixed[i] = sum(w_j * p_j[i])
 * Weight update: w_j *= P(actual | model_j)^lr, then renormalize.
 */

#include "nacrith.h"
#include <math.h>
#include <string.h>

#define PROB_FLOOR 1e-8

void nacrith_mixer_init(nacrith_mixer_t *mx, int num_models, double lr) {
    mx->num_models = num_models;
    mx->lr = lr;

    if (num_models == 1) {
        mx->weights[0] = 1.0;
        mx->log_weights[0] = 0.0;
        mx->initial_weights[0] = 1.0;
    } else {
        /* LLM-dominant: first model gets 0.85, rest share 0.15 */
        double secondary = 0.15 / (num_models - 1);
        mx->weights[0] = 0.85;
        mx->log_weights[0] = log(0.85);
        mx->initial_weights[0] = 0.85;
        for (int i = 1; i < num_models; i++) {
            mx->weights[i] = secondary;
            mx->log_weights[i] = log(secondary);
            mx->initial_weights[i] = secondary;
        }
    }
}

void nacrith_mixer_reset(nacrith_mixer_t *mx) {
    double total = 0;
    for (int i = 0; i < mx->num_models; i++) {
        total += mx->initial_weights[i];
    }
    for (int i = 0; i < mx->num_models; i++) {
        mx->weights[i] = mx->initial_weights[i] / total;
        mx->log_weights[i] = log(mx->weights[i] + 1e-30);
    }
}

void nacrith_mixer_mix(nacrith_mixer_t *mx, const double **probs_list,
                       int vocab_size, double *out) {
    if (mx->num_models == 1) {
        memcpy(out, probs_list[0], vocab_size * sizeof(double));
        return;
    }

    memset(out, 0, vocab_size * sizeof(double));
    for (int m = 0; m < mx->num_models; m++) {
        double w = mx->weights[m];
        const double *p = probs_list[m];
        for (int i = 0; i < vocab_size; i++) {
            out[i] += w * p[i];
        }
    }
}

void nacrith_mixer_update(nacrith_mixer_t *mx, int token, const double **probs_list) {
    if (mx->num_models <= 1) return;

    for (int m = 0; m < mx->num_models; m++) {
        double p = probs_list[m][token];
        if (p < PROB_FLOOR) p = PROB_FLOOR;
        mx->log_weights[m] += mx->lr * log(p);
    }

    /* Normalize: subtract max for numerical stability */
    double max_lw = mx->log_weights[0];
    for (int i = 1; i < mx->num_models; i++) {
        if (mx->log_weights[i] > max_lw) max_lw = mx->log_weights[i];
    }

    double total = 0;
    for (int i = 0; i < mx->num_models; i++) {
        mx->weights[i] = exp(mx->log_weights[i] - max_lw);
        total += mx->weights[i];
    }
    for (int i = 0; i < mx->num_models; i++) {
        mx->weights[i] /= total;
    }
}
