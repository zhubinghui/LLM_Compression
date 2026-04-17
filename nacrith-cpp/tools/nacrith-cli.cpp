/**
 * nacrith-cli.cpp - Command-line tool for nacrith-cpp compression
 *
 * Usage:
 *   nacrith-cli compress   -m model.gguf  input.txt  output.nc
 *   nacrith-cli decompress -m model.gguf  output.nc  restored.txt
 *   nacrith-cli benchmark  -m model.gguf  input.txt
 */

#include "nacrith.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
#include <string>
#include <unistd.h>
#include <iconv.h>
#include <errno.h>

/* Forward declaration */
static const char *format_size(size_t bytes);

/* ================================================================
 * File I/O helpers
 * ================================================================ */

static std::string read_file_raw(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Error: cannot open '%s'\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::string buf(size, '\0');
    fread(&buf[0], 1, size, f);
    fclose(f);
    return buf;
}

/* Check if a string is valid UTF-8 */
static bool is_valid_utf8(const std::string &s) {
    const unsigned char *p = (const unsigned char *)s.data();
    const unsigned char *end = p + s.size();
    while (p < end) {
        if (*p < 0x80) { p++; }
        else if ((*p & 0xE0) == 0xC0) {
            if (p + 1 >= end || (p[1] & 0xC0) != 0x80) return false;
            p += 2;
        } else if ((*p & 0xF0) == 0xE0) {
            if (p + 2 >= end || (p[1] & 0xC0) != 0x80 || (p[2] & 0xC0) != 0x80) return false;
            p += 3;
        } else if ((*p & 0xF8) == 0xF0) {
            if (p + 3 >= end || (p[1] & 0xC0) != 0x80 || (p[2] & 0xC0) != 0x80 || (p[3] & 0xC0) != 0x80) return false;
            p += 4;
        } else {
            return false;
        }
    }
    return true;
}

/* Try converting from a given encoding to UTF-8 using iconv */
static std::string try_iconv(const std::string &input, const char *from_enc) {
    iconv_t cd = iconv_open("UTF-8", from_enc);
    if (cd == (iconv_t)-1) return "";

    size_t in_left = input.size();
    size_t out_size = in_left * 4; /* UTF-8 can be up to 4x */
    std::string output(out_size, '\0');
    size_t out_left = out_size;

    char *in_ptr = const_cast<char *>(input.data());
    char *out_ptr = &output[0];

    size_t ret = iconv(cd, &in_ptr, &in_left, &out_ptr, &out_left);
    iconv_close(cd);

    if (ret == (size_t)-1) return "";
    output.resize(out_size - out_left);
    return output;
}

/* Read a text file, auto-detect encoding and convert to UTF-8 */
static std::string read_file(const char *path) {
    std::string raw = read_file_raw(path);

    if (is_valid_utf8(raw)) {
        return raw;
    }

    fprintf(stderr, "Input is not UTF-8, trying encoding conversion...\n");

    /* Try common CJK encodings */
    const char *encodings[] = {"GBK", "GB18030", "GB2312", "BIG5", "EUC-JP", "SHIFT_JIS", "EUC-KR", NULL};
    for (int i = 0; encodings[i]; i++) {
        std::string converted = try_iconv(raw, encodings[i]);
        if (!converted.empty() && is_valid_utf8(converted)) {
            fprintf(stderr, "Converted from %s to UTF-8 (%s -> %s)\n",
                    encodings[i], format_size(raw.size()), format_size(converted.size()));
            return converted;
        }
    }

    fprintf(stderr, "Error: cannot detect file encoding. Please convert to UTF-8 first:\n");
    fprintf(stderr, "  iconv -f GBK -t UTF-8 '%s' > output_utf8.txt\n", path);
    exit(1);
}

static void write_file(const char *path, const void *data, size_t len) {
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "Error: cannot open '%s' for writing\n", path); exit(1); }
    fwrite(data, 1, len, f);
    fclose(f);
}

/* ================================================================
 * NC05-like file format (simplified)
 *
 * Header:
 *   4 bytes: magic "NC07"
 *   1 byte:  flags
 *   4 bytes: num_tokens (uint32 LE)
 *   4 bytes: stream_length (uint32 LE)
 * Body:
 *   stream_length bytes: arithmetic-coded bitstream
 * ================================================================ */

#define NC_MAGIC "NC07"

struct nc_header {
    char     magic[4];
    uint8_t  flags;
    uint32_t num_tokens;
    uint32_t stream_len;
};

static void write_nc_file(const char *path, uint8_t flags,
                           uint32_t num_tokens,
                           const uint8_t *stream, uint32_t stream_len) {
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "Error: cannot open '%s' for writing\n", path); exit(1); }
    fwrite(NC_MAGIC, 1, 4, f);
    fwrite(&flags, 1, 1, f);
    fwrite(&num_tokens, sizeof(uint32_t), 1, f);
    fwrite(&stream_len, sizeof(uint32_t), 1, f);
    fwrite(stream, 1, stream_len, f);
    fclose(f);
}

static bool read_nc_file(const char *path, uint8_t *flags,
                          uint32_t *num_tokens,
                          std::vector<uint8_t> &stream) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Error: cannot open '%s'\n", path); return false; }

    char magic[4];
    fread(magic, 1, 4, f);
    if (memcmp(magic, NC_MAGIC, 4) != 0) {
        fprintf(stderr, "Error: invalid file format (expected %s)\n", NC_MAGIC);
        fclose(f);
        return false;
    }
    fread(flags, 1, 1, f);
    fread(num_tokens, sizeof(uint32_t), 1, f);
    uint32_t slen;
    fread(&slen, sizeof(uint32_t), 1, f);
    stream.resize(slen);
    fread(stream.data(), 1, slen, f);
    fclose(f);
    return true;
}

/* ================================================================
 * Tokenizer helpers (via llama.cpp)
 * ================================================================ */

struct tokenizer_ctx {
    llama_model       *model;
    const llama_vocab *vocab;
    int                n_vocab;
};

static tokenizer_ctx load_tokenizer(const char *model_path) {
    tokenizer_ctx tok = {};

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0; /* CPU only for tokenizer */

    tok.model = llama_model_load_from_file(model_path, mparams);
    if (!tok.model) {
        fprintf(stderr, "Error: cannot load model for tokenizer: %s\n", model_path);
        exit(1);
    }
    tok.vocab = llama_model_get_vocab(tok.model);
    tok.n_vocab = llama_vocab_n_tokens(tok.vocab);
    return tok;
}

static std::vector<int> tokenize(const tokenizer_ctx &tok, const std::string &text) {
    /* First call to get required size */
    int n = llama_tokenize(tok.vocab, text.c_str(), text.size(), NULL, 0, false, false);
    if (n < 0) n = -n;
    std::vector<int> tokens(n);
    int actual = llama_tokenize(tok.vocab, text.c_str(), text.size(),
                                tokens.data(), tokens.size(), false, false);
    if (actual < 0) {
        fprintf(stderr, "Error: tokenization failed\n");
        exit(1);
    }
    tokens.resize(actual);
    return tokens;
}

static std::string detokenize(const tokenizer_ctx &tok, const int *ids, int n) {
    /* Generous buffer */
    std::vector<char> buf(n * 16 + 1024);
    int len = llama_detokenize(tok.vocab, ids, n, buf.data(), buf.size(),
                                false, false);
    if (len < 0) {
        buf.resize(-len + 1);
        len = llama_detokenize(tok.vocab, ids, n, buf.data(), buf.size(),
                                false, false);
    }
    return std::string(buf.data(), len);
}

static void free_tokenizer(tokenizer_ctx &tok) {
    if (tok.model) llama_model_free(tok.model);
}

/* ================================================================
 * Format helpers
 * ================================================================ */

static const char *format_size(size_t bytes) {
    static char buf[64];
    if (bytes < 1024)
        snprintf(buf, sizeof(buf), "%zu B", bytes);
    else if (bytes < 1024 * 1024)
        snprintf(buf, sizeof(buf), "%.1f KB", bytes / 1024.0);
    else
        snprintf(buf, sizeof(buf), "%.2f MB", bytes / (1024.0 * 1024.0));
    return buf;
}

/* ================================================================
 * Commands
 * ================================================================ */

static void cmd_compress(const char *model_path, const char *input_path,
                          const char *output_path) {
    fprintf(stderr, "Loading tokenizer...\n");
    tokenizer_ctx tok = load_tokenizer(model_path);

    fprintf(stderr, "Reading input: %s\n", input_path);
    std::string text = read_file(input_path);
    size_t original_size = text.size();

    fprintf(stderr, "Tokenizing (%s)...\n", format_size(original_size));
    std::vector<int> tokens = tokenize(tok, text);
    fprintf(stderr, "Tokens: %zu\n", tokens.size());
    free_tokenizer(tok);

    fprintf(stderr, "Initializing compressor...\n");
    nacrith_config_t cfg;
    nacrith_config_default(&cfg);
    cfg.model_path = model_path;

    nacrith_compressor_t *comp = nacrith_create(&cfg);
    if (!comp) {
        fprintf(stderr, "Error: failed to create compressor\n");
        exit(1);
    }

    uint8_t *compressed = NULL;
    size_t compressed_len = 0;
    int bits = 0;

    clock_t start = clock();
    int ret = nacrith_compress(comp, tokens.data(), tokens.size(),
                                &compressed, &compressed_len, &bits);
    clock_t end = clock();
    double elapsed = (double)(end - start) / CLOCKS_PER_SEC;

    if (ret != 0) {
        fprintf(stderr, "Error: compression failed\n");
        nacrith_destroy(comp);
        exit(1);
    }

    /* Build flags */
    uint8_t flags = 0;
    if (cfg.use_ngram)    flags |= NACRITH_FLAG_NGRAM;
    if (cfg.use_adaptive) flags |= NACRITH_FLAG_ADAPTIVE;
    if (cfg.use_skip)     flags |= NACRITH_FLAG_SKIP;

    /* Write NC file: header + stream */
    write_nc_file(output_path, flags, tokens.size(), compressed, compressed_len);

    /* Total file size = header (13 bytes) + stream */
    size_t total_size = 13 + compressed_len;
    double ratio = 100.0 * total_size / original_size;
    double bpb = 8.0 * total_size / original_size;
    double tok_per_sec = tokens.size() / elapsed;

    fprintf(stderr, "\n");
    fprintf(stderr, "Original:   %s\n", format_size(original_size));
    fprintf(stderr, "Compressed: %s (%.1f%%)\n", format_size(total_size), ratio);
    fprintf(stderr, "Ratio:      %.3f (%.2f bits/byte)\n", ratio / 100.0, bpb);
    fprintf(stderr, "Tokens:     %zu (%.1f tok/s)\n", tokens.size(), tok_per_sec);
    fprintf(stderr, "Time:       %.1fs\n", elapsed);
    fprintf(stderr, "Output:     %s\n", output_path);

    free(compressed);
    nacrith_destroy(comp);
}

static void cmd_decompress(const char *model_path, const char *input_path,
                            const char *output_path) {
    fprintf(stderr, "Reading compressed file: %s\n", input_path);
    uint8_t flags;
    uint32_t num_tokens;
    std::vector<uint8_t> stream;

    if (!read_nc_file(input_path, &flags, &num_tokens, stream)) {
        exit(1);
    }

    fprintf(stderr, "Tokens to decode: %u\n", num_tokens);
    fprintf(stderr, "Stream size: %s\n", format_size(stream.size()));

    fprintf(stderr, "Initializing compressor...\n");
    nacrith_config_t cfg;
    nacrith_config_default(&cfg);
    cfg.model_path   = model_path;
    cfg.use_ngram    = (flags & NACRITH_FLAG_NGRAM) != 0;
    cfg.use_adaptive = (flags & NACRITH_FLAG_ADAPTIVE) != 0;
    cfg.use_skip     = (flags & NACRITH_FLAG_SKIP) != 0;

    nacrith_compressor_t *comp = nacrith_create(&cfg);
    if (!comp) {
        fprintf(stderr, "Error: failed to create compressor\n");
        exit(1);
    }

    int *decoded_tokens = NULL;
    clock_t start = clock();
    int ret = nacrith_decompress(comp, stream.data(), stream.size(),
                                  num_tokens, &decoded_tokens);
    clock_t end = clock();
    double elapsed = (double)(end - start) / CLOCKS_PER_SEC;

    if (ret != 0) {
        fprintf(stderr, "Error: decompression failed\n");
        nacrith_destroy(comp);
        exit(1);
    }

    fprintf(stderr, "\nDetokenizing...\n");
    tokenizer_ctx tok = load_tokenizer(model_path);
    std::string text = detokenize(tok, decoded_tokens, num_tokens);
    free_tokenizer(tok);

    write_file(output_path, text.data(), text.size());

    fprintf(stderr, "Decompressed: %s\n", format_size(text.size()));
    fprintf(stderr, "Tokens:       %u (%.1f tok/s)\n", num_tokens, num_tokens / elapsed);
    fprintf(stderr, "Time:         %.1fs\n", elapsed);
    fprintf(stderr, "Output:       %s\n", output_path);

    free(decoded_tokens);
    nacrith_destroy(comp);
}

static void cmd_benchmark(const char *model_path, const char *input_path) {
    fprintf(stderr, "Loading tokenizer...\n");
    tokenizer_ctx tok = load_tokenizer(model_path);

    std::string text = read_file(input_path);
    size_t original_size = text.size();

    std::vector<int> tokens = tokenize(tok, text);
    free_tokenizer(tok);

    fprintf(stderr, "Initializing compressor...\n");
    nacrith_config_t cfg;
    nacrith_config_default(&cfg);
    cfg.model_path = model_path;

    nacrith_compressor_t *comp = nacrith_create(&cfg);
    if (!comp) { fprintf(stderr, "Error: failed to create compressor\n"); exit(1); }

    uint8_t *compressed = NULL;
    size_t compressed_len = 0;
    int bits = 0;

    clock_t start = clock();
    nacrith_compress(comp, tokens.data(), tokens.size(),
                      &compressed, &compressed_len, &bits);
    clock_t end = clock();
    double elapsed = (double)(end - start) / CLOCKS_PER_SEC;

    size_t nc_size = 13 + compressed_len;
    double bpb_nc = 8.0 * nc_size / original_size;

    /* gzip comparison */
    char tmp_gz[256];
    snprintf(tmp_gz, sizeof(tmp_gz), "/tmp/nacrith_bench_%d.gz", (int)getpid());
    char cmd[512];
    snprintf(cmd, sizeof(cmd), "gzip -9 -c '%s' > '%s' 2>/dev/null", input_path, tmp_gz);
    system(cmd);

    FILE *fgz = fopen(tmp_gz, "rb");
    size_t gz_size = 0;
    if (fgz) {
        fseek(fgz, 0, SEEK_END);
        gz_size = ftell(fgz);
        fclose(fgz);
    }
    remove(tmp_gz);

    fprintf(stderr, "\n");
    fprintf(stderr, "=== Benchmark: %s ===\n", input_path);
    fprintf(stderr, "Original:    %s\n", format_size(original_size));
    fprintf(stderr, "\n");
    if (gz_size > 0) {
        fprintf(stderr, "gzip -9:     %s  (%.1f%%,  %.2f bpb)\n",
                format_size(gz_size), 100.0 * gz_size / original_size,
                8.0 * gz_size / original_size);
    }
    fprintf(stderr, "nacrith:     %s  (%.1f%%,  %.2f bpb)  [%.1fs, %.0f tok/s]\n",
            format_size(nc_size), 100.0 * nc_size / original_size, bpb_nc,
            elapsed, tokens.size() / elapsed);

    if (gz_size > 0 && nc_size < gz_size) {
        fprintf(stderr, "\nnacrith is %.1f%% smaller than gzip\n",
                100.0 * (1.0 - (double)nc_size / gz_size));
    }

    free(compressed);
    nacrith_destroy(comp);
}

/* ================================================================
 * Usage / Main
 * ================================================================ */

static void usage(const char *prog) {
    fprintf(stderr,
        "nacrith-cli - Neural Arithmetic Text Compression\n"
        "\n"
        "Usage:\n"
        "  %s compress   -m MODEL  INPUT  OUTPUT\n"
        "  %s decompress -m MODEL  INPUT  OUTPUT\n"
        "  %s benchmark  -m MODEL  INPUT\n"
        "\n"
        "Arguments:\n"
        "  -m MODEL    Path to GGUF model file (e.g. smollm2-135m-f32.gguf)\n"
        "  INPUT       Input file (text for compress, .nc for decompress)\n"
        "  OUTPUT      Output file (.nc for compress, text for decompress)\n"
        "\n"
        "Examples:\n"
        "  %s compress   -m model.gguf  book.txt  book.nc\n"
        "  %s decompress -m model.gguf  book.nc   restored.txt\n"
        "  %s benchmark  -m model.gguf  book.txt\n"
        "\n"
        "Notes:\n"
        "  - Optimized for text files (English, Chinese, source code, etc.)\n"
        "  - Binary files will not compress well\n"
        "  - The same model must be used for compression and decompression\n"
        "  - Compression speed: ~100-200 tokens/sec on Apple M1 Max\n",
        prog, prog, prog, prog, prog, prog);
}

int main(int argc, char **argv) {
    if (argc < 2) { usage(argv[0]); return 1; }

    const char *command = argv[1];
    const char *model_path = NULL;

    /* Parse -m flag */
    int arg_start = 2;
    for (int i = 2; i < argc - 1; i++) {
        if (strcmp(argv[i], "-m") == 0) {
            model_path = argv[i + 1];
            arg_start = i + 2;
            break;
        }
    }

    if (!model_path) {
        fprintf(stderr, "Error: -m MODEL is required\n\n");
        usage(argv[0]);
        return 1;
    }

    if (strcmp(command, "compress") == 0) {
        if (argc - arg_start < 2) {
            fprintf(stderr, "Error: compress requires INPUT and OUTPUT\n");
            return 1;
        }
        cmd_compress(model_path, argv[arg_start], argv[arg_start + 1]);

    } else if (strcmp(command, "decompress") == 0) {
        if (argc - arg_start < 2) {
            fprintf(stderr, "Error: decompress requires INPUT and OUTPUT\n");
            return 1;
        }
        cmd_decompress(model_path, argv[arg_start], argv[arg_start + 1]);

    } else if (strcmp(command, "benchmark") == 0) {
        if (argc - arg_start < 1) {
            fprintf(stderr, "Error: benchmark requires INPUT\n");
            return 1;
        }
        cmd_benchmark(model_path, argv[arg_start]);

    } else {
        fprintf(stderr, "Error: unknown command '%s'\n\n", command);
        usage(argv[0]);
        return 1;
    }

    return 0;
}
