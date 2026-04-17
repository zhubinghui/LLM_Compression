# nacrith-cpp

Neural Arithmetic Compression Library -- C/C++ implementation of [Nacrith-GPU](https://github.com/robtacconelli/Nacrith-GPU)'s LLM-based lossless text compression pipeline, integrated with [llama.cpp](https://github.com/ggml-org/llama.cpp) for on-device inference.

Designed for embedding into resource-constrained platforms such as HarmonyOS (OHOS), Android, iOS, and other ARM-based systems.

## Overview

nacrith-cpp combines a large language model with classical entropy coding to achieve compression ratios far beyond traditional compressors (gzip, xz, bzip2). The core idea: an LLM predicts the probability of each next token, and an arithmetic coder encodes the actual token using that probability -- higher confidence means fewer bits.

### Architecture

```
Input Token IDs
      |
      v
+---------------------+
|  N-gram Model       |  Fast local pattern prediction (order 1-4)
+---------------------+
      |
+---------------------+
|  LLM (llama.cpp)    |  Deep semantic prediction (SmolLM2-135M)
+---------------------+
      |
+---------------------+
|  Adaptive Head      |  Online bias correction via gradient descent
+---------------------+
      |
+---------------------+
|  Context Mixer      |  Exponential-weight blending of all models
+---------------------+
      |
+---------------------+
|  CDF Converter      |  Probability -> integer CDF (2^24 precision)
+---------------------+
      |
+---------------------+
|  Arithmetic Coder   |  32-bit arithmetic encoder/decoder
+---------------------+
      |
      v
Compressed Bitstream
```

### Key Features

- Pure C/C++ with no Python dependencies
- Integrates llama.cpp for LLM inference (CPU, Metal, Vulkan, CUDA)
- All operations are deterministic for lossless encoder/decoder symmetry
- C API (`nacrith.h`) for easy integration and FFI binding
- Cross-compilable to HarmonyOS (OHOS), Android, iOS via CMake toolchains

## Compression Performance

Tested with SmolLM2-135M (f32, 538 MB model):

| File | Original | gzip | xz | bzip2 | nacrith-cpp |
|------|----------|------|----|-------|-------------|
| alice29.txt (English novel) | 170 KB | 34.3% | 31.1% | 28.1% | **10.7%** |
| Chinese text (2.1 KB) | 2.1 KB | 59.4% | - | - | **18.8%** |

*Percentages = compressed / original (lower is better).*

## Prerequisites

- CMake >= 3.14
- C11 / C++17 compiler (Clang or GCC)
- llama.cpp source code (cloned alongside this project)
- A GGUF model file (e.g., `smollm2-135m-f32.gguf`)

### Directory Layout

```
Projects/
  ├── nacrith-cpp/     # This project
  └── llama.cpp/       # llama.cpp source (sibling directory)
```

## Build

### Desktop (macOS / Linux)

```bash
cd nacrith-cpp
mkdir build && cd build

# macOS with Metal GPU acceleration
cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON ..

# Linux with CUDA
# cmake -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON ..

# CPU only
# cmake -DCMAKE_BUILD_TYPE=Release ..

cmake --build . -j$(nproc)
```

Build outputs:
- `libnacrith.a` -- static library
- `nacrith-test` -- test program

### Cross-compile for HarmonyOS (OHOS)

```bash
OHOS_NDK=/path/to/ohos-sdk/native/native

mkdir build-ohos && cd build-ohos

$OHOS_NDK/build-tools/cmake/bin/cmake \
  -DCMAKE_TOOLCHAIN_FILE=$OHOS_NDK/build/cmake/ohos.toolchain.cmake \
  -DOHOS_STL=c++_shared \
  -DOHOS_ARCH=arm64-v8a \
  -DOHOS_PLATFORM=OHOS \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_OPENMP=OFF \
  ..

cmake --build . -j$(nproc)
```

## GGUF Model Preparation

Convert a HuggingFace model to GGUF format using llama.cpp's converter:

```bash
# Download model
pip install huggingface_hub
python -c "
from huggingface_hub import snapshot_download
snapshot_download('HuggingFaceTB/SmolLM2-135M', local_dir='smollm2-135m-hf')
"

# Convert to GGUF (f32 for maximum compression quality)
pip install gguf
python llama.cpp/convert_hf_to_gguf.py smollm2-135m-hf \
  --outfile smollm2-135m-f32.gguf --outtype f32
```

For smaller model files, use `--outtype f16` (half precision, ~270 MB) or quantize further, at the cost of slightly reduced compression ratio.

## Usage

### C API (High-Level)

```c
#include "nacrith.h"

/* 1. Configure */
nacrith_config_t cfg;
nacrith_config_default(&cfg);
cfg.model_path = "smollm2-135m-f32.gguf";

/* 2. Create compressor */
nacrith_compressor_t *comp = nacrith_create(&cfg);

/* 3. Compress (token IDs from your tokenizer) */
int token_ids[] = {1, 2, 3, 4, 5};
int num_tokens = 5;
uint8_t *compressed = NULL;
size_t compressed_len = 0;
int bits = 0;

nacrith_compress(comp, token_ids, num_tokens, &compressed, &compressed_len, &bits);
// compressed now holds the arithmetic-coded bitstream

/* 4. Decompress */
int *decoded = NULL;
nacrith_decompress(comp, compressed, compressed_len, num_tokens, &decoded);
// decoded[0..num_tokens-1] == token_ids[0..num_tokens-1] (lossless)

/* 5. Cleanup */
free(compressed);
free(decoded);
nacrith_destroy(comp);
```

### C API (Low-Level Components)

Each component can be used independently:

```c
/* Arithmetic coder standalone */
nacrith_encoder_t enc;
nacrith_encoder_init(&enc);
nacrith_encoder_encode(&enc, cdf, symbol_index);
nacrith_encoder_finish(&enc, &out_data, &out_len);
nacrith_encoder_free(&enc);

/* N-gram model standalone */
nacrith_ngram_t ng;
nacrith_ngram_init(&ng, 4, 49152);     // order=4, vocab=49152
nacrith_ngram_predict(&ng, ctx, ctx_len, probs_out);
nacrith_ngram_update(&ng, ctx, ctx_len, actual_token);
nacrith_ngram_free(&ng);

/* Adaptive head standalone */
nacrith_adaptive_t ah;
nacrith_adaptive_init(&ah, 49152, 0.001);
nacrith_adaptive_adjust(&ah, input_probs, adjusted_probs);
nacrith_adaptive_update(&ah, actual_token, adjusted_probs);
nacrith_adaptive_free(&ah);

/* Context mixer standalone */
nacrith_mixer_t mx;
nacrith_mixer_init(&mx, 2, 0.5);       // 2 models, lr=0.5
const double *model_list[2] = {llm_probs, ngram_probs};
nacrith_mixer_mix(&mx, model_list, vocab_size, mixed_probs);
nacrith_mixer_update(&mx, actual_token, model_list);

/* CDF converter standalone */
nacrith_cdf_t cdf;
nacrith_cdf_init(&cdf, 49152);
nacrith_cdf_convert(&cdf, probs, NACRITH_CDF_TOTAL);
// cdf.cdf[0..vocab_size] is ready for the arithmetic coder
nacrith_cdf_free(&cdf);
```

### Configuration Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_path` | (required) | Path to GGUF model file |
| `vocab_size` | 49152 | Token vocabulary size |
| `max_context` | 2048 | Maximum LLM context window |
| `ngram_order` | 4 | N-gram model order (1-4) |
| `mixer_lr` | 0.5 | Context mixer learning rate |
| `adaptive_lr` | 0.001 | Adaptive head learning rate |
| `skip_threshold` | 1.5 | N-gram entropy threshold for LLM skip (bits) |
| `warmup` | 100 | Tokens of LLM-only warmup before ensemble kicks in |
| `temperature` | 1.0 | Softmax temperature (< 1 sharpens, > 1 softens) |
| `use_ngram` | true | Enable N-gram model |
| `use_adaptive` | true | Enable adaptive head |
| `use_skip` | true | Enable confidence-based LLM skip |

## Running Tests

```bash
cd build

# Unit tests (no model required)
./nacrith-test

# Full roundtrip test with LLM
./nacrith-test /path/to/smollm2-135m-f32.gguf
```

Expected output:

```
=== nacrith-cpp test suite ===

Test 1: Arithmetic coder roundtrip... SKIPPED (encoder tied to NACRITH_VOCAB_SIZE)
Test 2: CDF conversion... PASSED
Test 3: N-gram model... PASSED
Test 4: Adaptive head... PASSED
Test 5: Context mixer... PASSED
Test 6: Full compress/decompress roundtrip...
  Compressed 20 tokens -> 38 bytes (14.8 bits/token)
  PASSED (lossless verified)

=== All tests completed ===
```

## Project Structure

```
nacrith-cpp/
├── CMakeLists.txt                 # Build system
├── README.md                      # This file
├── include/
│   └── nacrith.h                  # Public C API header
├── src/
│   ├── arithmetic_coder.c         # 32-bit arithmetic encoder/decoder
│   ├── ngram_model.c              # Interpolated N-gram model (order 1-4)
│   ├── adaptive_head.c            # Online bias correction layer
│   ├── context_mixer.c            # Exponential-weight model blending
│   ├── cdf_convert.c              # Probability to CDF conversion
│   └── compressor.cpp             # High-level API, llama.cpp integration
└── test/
    └── test_main.cpp              # Test suite
```

### Source File Details

| File | Language | Lines | Description |
|------|----------|-------|-------------|
| `arithmetic_coder.c` | C | ~180 | Bit-level arithmetic coding with underflow handling |
| `ngram_model.c` | C | ~260 | Hash-table-backed N-gram with FIFO eviction |
| `adaptive_head.c` | C | ~60 | Softmax bias + SGD update |
| `context_mixer.c` | C | ~90 | Linear mixing with multiplicative weight updates |
| `cdf_convert.c` | C | ~50 | Probability quantization ensuring no zero-width intervals |
| `compressor.cpp` | C++ | ~350 | llama.cpp model loading, KV cache management, compression loop |

## How It Works

### Compression

For each token in the input sequence:

1. **N-gram model** predicts P(next | last 1-4 tokens) from local statistics
2. **LLM** (SmolLM2-135M via llama.cpp) predicts P(next | full context) using deep transformer inference
3. **Adaptive head** applies learned bias correction: `adjusted = softmax(log(llm_probs) + bias)`
4. **Context mixer** blends all predictions: `mixed = w_llm * adjusted + w_ngram * ngram_probs`
5. **CDF converter** quantizes blended probabilities to integer CDF (2^24 precision)
6. **Arithmetic encoder** encodes the actual token using the CDF

After encoding, all models are updated with the actual observed token to improve future predictions.

### Decompression

The exact same pipeline runs in reverse: predict probabilities, then use the arithmetic decoder to recover the original token. Because both encoder and decoder use identical model states and identical update rules, the process is perfectly lossless.

### Confidence-Based LLM Skip

When the N-gram model's Shannon entropy falls below `skip_threshold` (default 1.5 bits), the LLM forward pass is skipped entirely. This saves significant computation on predictable segments (e.g., repeated patterns, common phrases) while maintaining compression quality.

## Integration with HarmonyOS

For HarmonyOS (OHOS) integration via NAPI:

```
ArkTS UI
  └── Worker/TaskPool (background thread)
        └── NAPI bindings (Node-API)
              └── libnacrith.a + libllama.a
                    ├── CPU (ARM NEON)
                    ├── Vulkan GPU (GGML_VULKAN)
                    └── [future] NNRT NPU
```

The library compiles to a static `.a` file that can be linked into a HarmonyOS native module (`.so`), then called from ArkTS via NAPI.

## Acknowledgments

- [Nacrith-GPU](https://github.com/robtacconelli/Nacrith-GPU) by Rob Tacconelli -- original Python implementation
- [llama.cpp](https://github.com/ggml-org/llama.cpp) by Georgi Gerganov -- LLM inference engine
- [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) by HuggingFace -- language model
- [ts_zip](https://bellard.org/ts_zip/) by Fabrice Bellard -- inspiration for LLM-based compression
- Shannon, C. E. (1948). *A Mathematical Theory of Communication*

## License

Apache License 2.0 (same as Nacrith-GPU).
