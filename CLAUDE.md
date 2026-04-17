# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

LLM_Compression is a neural lossless compression research project. It uses a small transformer model (SmolLM2-135M, ~538 MB GGUF) combined with classical entropy coding to achieve state-of-the-art compression ratios (~0.9 bits/byte on English text).

Two implementations exist:
- **Nacrith-GPU** — Python reference implementation
- **nacrith-cpp** — C/C++ performance port integrated with llama.cpp

Supporting directories:
- **llama.cpp** — upstream LLM inference engine (used as dependency)
- **ohos-sdk** — HarmonyOS NDK for cross-compilation

## Architecture

The compression pipeline combines five models in an ensemble:

1. **LLM inference** (SmolLM2-135M via llama.cpp) — primary predictor
2. **N-gram model** (order 1–4, hash table, interpolated backoff) — fast statistical fallback
3. **LZP model** — long-range exact pattern matching
4. **Adaptive head** — online bias correction via gradient descent
5. **Context mixer** — exponential-weight ensemble combining all models

Output is encoded via a **32-bit arithmetic coder** with CDF precision 2^24.

File formats: **NC05** (parallel text compression, split into N worker chunks), **NC06** (hybrid binary/text with lzma/gzip fallback), **NC07** (nacrith-cpp single-stream text).

## Build & Run Commands

### Nacrith-GPU (Python)

```bash
# Install dependencies
pip install -r Nacrith-GPU/requirements.txt
# For GPU: CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --force-reinstall

# Compress / decompress
python Nacrith-GPU/cli.py compress input.txt output.nc
python Nacrith-GPU/cli.py decompress output.nc restored.txt
python Nacrith-GPU/cli.py benchmark input.txt

# Tests (fast, no model needed)
python -m pytest Nacrith-GPU/tests/test_arithmetic.py Nacrith-GPU/tests/test_chunking.py -v

# Tests (slow, requires model)
python -m pytest Nacrith-GPU/tests/ -v -m slow
```

### nacrith-cpp (C/C++)

```bash
# Build (macOS with Metal)
cd nacrith-cpp && mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON ..
cmake --build . -j$(sysctl -n hw.ncpu)

# Build with CUDA
cmake -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON ..

# Compress / decompress
MODEL=~/Projects/LLM_Compression/Nacrith-GPU/smollm2-135m-f32.gguf
./nacrith-cli compress -m $MODEL input.txt output.nc
./nacrith-cli decompress -m $MODEL output.nc restored.txt

# Unit tests
./nacrith-test              # no model needed
./nacrith-test $MODEL       # full roundtrip with LLM

# HarmonyOS cross-compile
OHOS_NDK=~/Projects/ohos-sdk/native/native
$OHOS_NDK/build-tools/cmake/bin/cmake \
  -DCMAKE_TOOLCHAIN_FILE=$OHOS_NDK/build/cmake/ohos.toolchain.cmake \
  -DOHOS_STL=c++_shared -DOHOS_ARCH=arm64-v8a -DOHOS_PLATFORM=OHOS \
  -DGGML_OPENMP=OFF -DCMAKE_BUILD_TYPE=Release ..
```

## Key Implementation Details

- **Dual tokenizer**: llama.cpp tokenizer for inference + HuggingFace tokenizer for proper detokenization
- **KV cache sliding window**: 37x faster than context reset
- **Confidence-based skip**: bypasses LLM when n-gram entropy is low
- **Parallel workers**: auto-detects GPU VRAM, up to 8 workers for NC05 format
- **Encoding detection**: nacrith-cpp CLI auto-detects GBK/GB18030/BIG5/EUC-JP/Shift_JIS via iconv; Nacrith-GPU uses latin-1 fallback (CJK auto-detection not yet implemented)
- **nacrith-cpp C API**: `nacrith.h` → `arithmetic_coder.c` + `ngram_model.c` + `adaptive_head.c` + `context_mixer.c` + `cdf_convert.c` + `compressor.cpp`
- **LZP model**: only implemented in Nacrith-GPU (Python), not yet ported to nacrith-cpp

## Testing

- pytest with `slow` marker separates model-dependent tests from fast unit tests
- Key test files: `test_arithmetic.py` (codec correctness), `test_chunking.py` (parallel splitting), `test_model.py` and `test_parallel.py` (require model, marked slow)
- nacrith-cpp: `nacrith-test` binary runs C/C++ unit tests; pass model path for integration tests
