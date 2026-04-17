/**
 * arithmetic_coder.c - 32-bit arithmetic encoder/decoder
 *
 * Faithful C rewrite of Nacrith's arithmetic_coder.py.
 * Uses integer-only arithmetic with proper renormalization and underflow handling.
 */

#include "nacrith.h"
#include <stdlib.h>
#include <string.h>

#define PRECISION   32
#define FULL        ((uint64_t)1 << PRECISION)
#define HALF        ((uint64_t)1 << (PRECISION - 1))
#define QUARTER     ((uint64_t)1 << (PRECISION - 2))
#define MAX_RANGE   (FULL - 1)

/* Initial buffer size for encoder output */
#define INIT_BUF_SIZE 4096

/* ================================================================
 * Encoder
 * ================================================================ */

void nacrith_encoder_init(nacrith_encoder_t *enc) {
    enc->low = 0;
    enc->high = (uint32_t)MAX_RANGE;
    enc->pending_bits = 0;
    enc->buf = (uint8_t *)malloc(INIT_BUF_SIZE);
    enc->buf_cap = INIT_BUF_SIZE;
    enc->buf_len = 0;
    enc->cur_byte = 0;
    enc->bits_in_cur = 0;
    enc->total_bits = 0;
}

static void encoder_write_bit(nacrith_encoder_t *enc, int bit) {
    enc->cur_byte = (enc->cur_byte << 1) | (bit & 1);
    enc->bits_in_cur++;
    enc->total_bits++;
    if (enc->bits_in_cur == 8) {
        if (enc->buf_len >= enc->buf_cap) {
            enc->buf_cap *= 2;
            enc->buf = (uint8_t *)realloc(enc->buf, enc->buf_cap);
        }
        enc->buf[enc->buf_len++] = enc->cur_byte;
        enc->cur_byte = 0;
        enc->bits_in_cur = 0;
    }
}

static void encoder_output_bit(nacrith_encoder_t *enc, int bit) {
    encoder_write_bit(enc, bit);
    for (int i = 0; i < enc->pending_bits; i++) {
        encoder_write_bit(enc, 1 - bit);
    }
    enc->pending_bits = 0;
}

void nacrith_encoder_encode(nacrith_encoder_t *enc, const int64_t *cdf, int symbol) {
    int64_t total = cdf[NACRITH_VOCAB_SIZE]; /* cdf[-1] */
    uint64_t rng = (uint64_t)enc->high - enc->low + 1;

    int64_t sym_lo = cdf[symbol];
    int64_t sym_hi = cdf[symbol + 1];

    /* Narrow interval */
    enc->high = (uint32_t)(enc->low + (rng * (uint64_t)sym_hi) / (uint64_t)total - 1);
    enc->low  = (uint32_t)(enc->low + (rng * (uint64_t)sym_lo) / (uint64_t)total);

    /* Renormalize */
    for (;;) {
        if (enc->high < (uint32_t)HALF) {
            encoder_output_bit(enc, 0);
            enc->low  = enc->low << 1;
            enc->high = (enc->high << 1) | 1;
        } else if (enc->low >= (uint32_t)HALF) {
            encoder_output_bit(enc, 1);
            enc->low  = (enc->low - (uint32_t)HALF) << 1;
            enc->high = ((enc->high - (uint32_t)HALF) << 1) | 1;
        } else if (enc->low >= (uint32_t)QUARTER && enc->high < 3 * (uint32_t)QUARTER) {
            enc->pending_bits++;
            enc->low  = (enc->low - (uint32_t)QUARTER) << 1;
            enc->high = ((enc->high - (uint32_t)QUARTER) << 1) | 1;
        } else {
            break;
        }
    }

    enc->low  &= (uint32_t)MAX_RANGE;
    enc->high &= (uint32_t)MAX_RANGE;
}

int nacrith_encoder_finish(nacrith_encoder_t *enc, uint8_t **out, size_t *out_len) {
    enc->pending_bits++;
    if (enc->low < (uint32_t)QUARTER) {
        encoder_output_bit(enc, 0);
    } else {
        encoder_output_bit(enc, 1);
    }

    /* Pad to byte boundary */
    while (enc->bits_in_cur != 0) {
        encoder_write_bit(enc, 0);
    }

    *out = enc->buf;
    *out_len = enc->buf_len;
    return 0;
}

void nacrith_encoder_free(nacrith_encoder_t *enc) {
    if (enc->buf) {
        free(enc->buf);
        enc->buf = NULL;
    }
}

/* ================================================================
 * Decoder
 * ================================================================ */

void nacrith_decoder_init(nacrith_decoder_t *dec, const uint8_t *data, size_t len) {
    dec->data = data;
    dec->data_len = len;
    dec->byte_pos = 0;
    dec->bit_buf = 0;
    dec->bits_left = 0;
    dec->low = 0;
    dec->high = (uint32_t)MAX_RANGE;

    dec->value = 0;
    for (int i = 0; i < PRECISION; i++) {
        int bit = 0;
        if (dec->bits_left == 0) {
            if (dec->byte_pos < dec->data_len) {
                dec->bit_buf = dec->data[dec->byte_pos++];
                dec->bits_left = 8;
            }
        }
        if (dec->bits_left > 0) {
            dec->bits_left--;
            bit = (dec->bit_buf >> dec->bits_left) & 1;
        }
        dec->value = (dec->value << 1) | bit;
    }
}

static int decoder_read_bit(nacrith_decoder_t *dec) {
    if (dec->bits_left == 0) {
        if (dec->byte_pos < dec->data_len) {
            dec->bit_buf = dec->data[dec->byte_pos++];
            dec->bits_left = 8;
        } else {
            return 0;
        }
    }
    dec->bits_left--;
    return (dec->bit_buf >> dec->bits_left) & 1;
}

int nacrith_decoder_decode(nacrith_decoder_t *dec, const int64_t *cdf, int num_symbols) {
    int64_t total = cdf[num_symbols];
    uint64_t rng = (uint64_t)dec->high - dec->low + 1;

    int64_t scaled_value = (int64_t)(((uint64_t)(dec->value - dec->low + 1) * (uint64_t)total - 1) / rng);

    /* Binary search */
    int lo = 0, hi = num_symbols - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (cdf[mid + 1] <= scaled_value) {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    int symbol = lo;

    int64_t sym_lo = cdf[symbol];
    int64_t sym_hi = cdf[symbol + 1];

    dec->high = (uint32_t)(dec->low + (rng * (uint64_t)sym_hi) / (uint64_t)total - 1);
    dec->low  = (uint32_t)(dec->low + (rng * (uint64_t)sym_lo) / (uint64_t)total);

    for (;;) {
        if (dec->high < (uint32_t)HALF) {
            dec->low   = dec->low << 1;
            dec->high  = (dec->high << 1) | 1;
            dec->value = (dec->value << 1) | decoder_read_bit(dec);
        } else if (dec->low >= (uint32_t)HALF) {
            dec->low   = (dec->low - (uint32_t)HALF) << 1;
            dec->high  = ((dec->high - (uint32_t)HALF) << 1) | 1;
            dec->value = ((dec->value - (uint32_t)HALF) << 1) | decoder_read_bit(dec);
        } else if (dec->low >= (uint32_t)QUARTER && dec->high < 3 * (uint32_t)QUARTER) {
            dec->low   = (dec->low - (uint32_t)QUARTER) << 1;
            dec->high  = ((dec->high - (uint32_t)QUARTER) << 1) | 1;
            dec->value = ((dec->value - (uint32_t)QUARTER) << 1) | decoder_read_bit(dec);
        } else {
            break;
        }
    }

    dec->low   &= (uint32_t)MAX_RANGE;
    dec->high  &= (uint32_t)MAX_RANGE;
    dec->value &= (uint32_t)MAX_RANGE;

    return symbol;
}
