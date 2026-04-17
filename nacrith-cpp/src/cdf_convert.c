/**
 * cdf_convert.c - Probability to CDF conversion for arithmetic coding
 *
 * C rewrite of Nacrith's utils.py CdfConverter.
 * Ensures every symbol gets at least MIN_PROB to avoid zero-width intervals.
 */

#include "nacrith.h"
#include <stdlib.h>
#include <string.h>

void nacrith_cdf_init(nacrith_cdf_t *c, int vocab_size) {
    c->vocab_size = vocab_size;
    c->float_buf = (double *)malloc(vocab_size * sizeof(double));
    c->counts    = (int64_t *)malloc(vocab_size * sizeof(int64_t));
    c->cdf       = (int64_t *)malloc((vocab_size + 1) * sizeof(int64_t));
}

void nacrith_cdf_convert(nacrith_cdf_t *c, const double *probs, int64_t total) {
    int n = c->vocab_size;
    int64_t scale = total - (int64_t)n * NACRITH_CDF_MIN_PROB;
    int64_t sum = 0;
    int64_t max_count = 0;
    int max_idx = 0;

    for (int i = 0; i < n; i++) {
        int64_t cnt = (int64_t)(probs[i] * scale);
        if (cnt < 0) cnt = 0;
        cnt += NACRITH_CDF_MIN_PROB;
        c->counts[i] = cnt;
        sum += cnt;
        if (cnt > max_count) {
            max_count = cnt;
            max_idx = i;
        }
    }

    /* Adjust to hit exact total */
    int64_t diff = total - sum;
    if (diff != 0) {
        c->counts[max_idx] += diff;
    }

    /* Build CDF via cumulative sum */
    c->cdf[0] = 0;
    for (int i = 0; i < n; i++) {
        c->cdf[i + 1] = c->cdf[i] + c->counts[i];
    }
}

void nacrith_cdf_free(nacrith_cdf_t *c) {
    free(c->float_buf);
    free(c->counts);
    free(c->cdf);
}
