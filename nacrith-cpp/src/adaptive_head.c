/**
 * adaptive_head.c - Online adaptive bias correction in log-probability space
 *
 * C rewrite of Nacrith's adaptive_head.py.
 * adjusted[i] = softmax(log(probs[i]) + bias[i])
 * Gradient: dL/d(bias[i]) = adjusted[i] - 1_{i == actual_token}
 */

#include "nacrith.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

void nacrith_adaptive_init(nacrith_adaptive_t *ah, int vocab_size, double lr) {
    ah->vocab_size = vocab_size;
    ah->lr = lr;
    ah->bias     = (double *)calloc(vocab_size, sizeof(double));
    ah->log_buf  = (double *)malloc(vocab_size * sizeof(double));
    ah->grad_buf = (double *)malloc(vocab_size * sizeof(double));
}

void nacrith_adaptive_reset(nacrith_adaptive_t *ah) {
    memset(ah->bias, 0, ah->vocab_size * sizeof(double));
}

void nacrith_adaptive_adjust(nacrith_adaptive_t *ah, const double *probs, double *out) {
    int n = ah->vocab_size;
    double *buf = ah->log_buf;

    /* log(probs + 1e-10) + bias */
    for (int i = 0; i < n; i++) {
        buf[i] = log(probs[i] + 1e-10) + ah->bias[i];
    }

    /* Numerically stable softmax */
    double max_val = buf[0];
    for (int i = 1; i < n; i++) {
        if (buf[i] > max_val) max_val = buf[i];
    }

    double sum = 0;
    for (int i = 0; i < n; i++) {
        buf[i] = exp(buf[i] - max_val);
        sum += buf[i];
    }

    double inv_sum = 1.0 / sum;
    for (int i = 0; i < n; i++) {
        out[i] = buf[i] * inv_sum;
    }
}

void nacrith_adaptive_update(nacrith_adaptive_t *ah, int token, const double *adjusted) {
    int n = ah->vocab_size;
    double lr = ah->lr;

    /* grad = adjusted - one_hot(token) */
    /* bias -= lr * grad */
    for (int i = 0; i < n; i++) {
        ah->bias[i] -= lr * adjusted[i];
    }
    ah->bias[token] += lr; /* -= lr * (adjusted[token] - 1) */
}

void nacrith_adaptive_free(nacrith_adaptive_t *ah) {
    free(ah->bias);
    free(ah->log_buf);
    free(ah->grad_buf);
}
