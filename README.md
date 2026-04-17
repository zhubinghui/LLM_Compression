# LLM_Compression

Neural lossless compression using a small language model (SmolLM2-135M) combined with classical entropy coding. Achieves **~0.9 bits/byte** on English text — **3x better than gzip** and surpasses all compared neural compressors including CMIX, ts_zip, and FineZip.

## How It Works

A transformer LLM predicts the probability of each next token. An arithmetic coder encodes the actual token using that probability — high-confidence predictions cost almost zero bits. The better the model predicts, the fewer bits are needed. This is the core insight from Shannon's information theory: **compression is equivalent to prediction**.

Five models form an ensemble:

| Component | Role |
|-----------|------|
| **LLM** (SmolLM2-135M via llama.cpp) | Deep semantic prediction from full context |
| **N-gram model** (order 1–4) | Fast local pattern prediction with interpolated backoff |
| **LZP model** | Long-range exact pattern matching |
| **Adaptive head** | Online bias correction via gradient descent |
| **Context mixer** | Exponential-weight blending of all models |

The blended probabilities are quantized to a CDF (2^24 precision) and fed into a **32-bit arithmetic coder**.

Both compressor and decompressor run the **exact same model**, producing identical predictions — guaranteeing **perfect lossless reconstruction**.

## Two Implementations

| | **Nacrith-GPU** (Python) | **nacrith-cpp** (C/C++) |
|---|---|---|
| Language | Python 3.10+ | C11 / C++17 |
| Backend | llama-cpp-python | llama.cpp (native) |
| Parallel | Up to 8 GPU workers (NC05/NC06) | Single-threaded (NC07) |
| Binary files | NC06 hybrid format (lzma/gzip fallback) | Text only |
| Encoding | UTF-8 only (latin-1 fallback) | Auto-detect GBK/GB18030/BIG5/EUC-JP/Shift_JIS |
| Platform | Any (CPU/CUDA/Metal) | macOS (Metal), Linux (CUDA), HarmonyOS (ARM) |
| Use case | Research, benchmarking | Embedding, on-device deployment |

## Benchmark Results

Tested on standard benchmarks with SmolLM2-135M (135M parameters, 538 MB GGUF).

### Compression Ratio (% of original — lower is better)

| File | Original | gzip | xz | zip | **Nacrith** |
|------|----------|------|----|-----|-------------|
| small (3 KB) | 3.0 KB | 49.3% | 52.1% | 54.0% | **8.6%** |
| medium (50 KB) | 50.0 KB | 37.8% | 35.3% | 38.1% | **7.9%** |
| large (100 KB) | 100.5 KB | 38.8% | 35.3% | 39.0% | **9.5%** |
| alice29.txt | 148.5 KB | 35.6% | 31.9% | 35.7% | **11.5%** |
| asyoulik.txt | 122.2 KB | 39.9% | 37.1% | 40.1% | **16.3%** |
| **enwik8** | **95.4 MB** | **36.5%** | **27.7%** | **36.4%** | **11.7%** |

### Bits Per Byte Comparison (lower is better)

| System | Model | alice29.txt | enwik8 |
|--------|-------|-------------|--------|
| gzip -9 | — | 2.851 | 2.916 |
| CMIX v21 | LSTM + 2,000+ models | 1.635 | 1.17 |
| NNCP v3 | Transformer-XL | 3.96 | ~1.19 |
| PAQ8px -8L | Context mixing | 1.728 | ~1.27 |
| ts_zip | RWKV-169M | ~1.142 | ~1.11 |
| FineZip | LLaMA-3-8B (fine-tuned) | — | 1.024 |
| **Nacrith** | **SmolLM2-135M** | **0.918** | **0.9389** |

Nacrith achieves the best results among all compared systems, using a **60x smaller model** than FineZip and **no fine-tuning**.

### Beyond Shannon Entropy

On the 100 KB benchmark file, Nacrith achieves **0.76 bits/byte** — 84% below the 0th-order Shannon limit, 78% below the 1st-order limit, and 72% below even the 2nd-order (trigram) limit.

## Quick Start

### Nacrith-GPU (Python)

```bash
cd Nacrith-GPU

# Install dependencies
pip install -r requirements.txt
# For CUDA GPU acceleration:
# CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --force-reinstall

# Download GGUF model (place in project root)
# SmolLM2-135M f32: ~538 MB

# Compress
python cli.py compress input.txt output.nc

# Decompress
python cli.py decompress output.nc restored.txt

# Benchmark vs gzip
python cli.py benchmark input.txt
```

### nacrith-cpp (C/C++)

```bash
cd nacrith-cpp && mkdir -p build && cd build

# macOS with Metal
cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON ..
cmake --build . -j$(sysctl -n hw.ncpu)

# Linux with CUDA
# cmake -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON ..

# Compress / decompress
./nacrith-cli compress -m /path/to/smollm2-135m-f32.gguf input.txt output.nc
./nacrith-cli decompress -m /path/to/smollm2-135m-f32.gguf output.nc restored.txt

# Benchmark
./nacrith-cli benchmark -m /path/to/smollm2-135m-f32.gguf input.txt
```

### GGUF Model Preparation

```bash
# Download from HuggingFace
pip install huggingface_hub gguf
python -c "
from huggingface_hub import snapshot_download
snapshot_download('HuggingFaceTB/SmolLM2-135M', local_dir='smollm2-135m-hf')
"

# Convert to GGUF (f32 for maximum compression quality)
python llama.cpp/convert_hf_to_gguf.py smollm2-135m-hf \
  --outfile smollm2-135m-f32.gguf --outtype f32
```

## Architecture

### Compression Pipeline

```
Input text
  |
  v
Tokenize (llama.cpp tokenizer)
  |
  v
For each token:
  +-- N-gram model -----> P_ngram(next)
  +-- LLM inference ----> P_llm(next)     [skip if ngram entropy < threshold]
  +-- LZP model --------> P_lzp(next)
  |
  +-- Adaptive head ----> bias correction on P_llm
  +-- Context mixer ----> blend all P into P_final
  +-- CDF converter ----> integer CDF (2^24 precision)
  +-- Arithmetic coder -> encode actual token
  |
  v
Compressed bitstream (.nc file)
```

Decompression runs the exact same pipeline — predict, then decode.

### Key Optimizations

- **KV cache sliding window**: 37x faster than context reset when the 2048-token window fills
- **Confidence-based skip**: bypasses the LLM forward pass when n-gram entropy is low
- **Parallel workers** (Nacrith-GPU): auto-detects GPU VRAM, up to 8 workers
- **Integer context hashing**: 64-bit rolling hash eliminates tuple allocations in n-gram model
- **CDF precision 2^24**: reduces per-token overhead from ~2 bits to ~0.004 bits

### File Formats

| Format | Implementation | Description |
|--------|---------------|-------------|
| **NC05** | Nacrith-GPU | Parallel text compression, split into N worker chunks |
| **NC06** | Nacrith-GPU | Hybrid binary/text, binary chunks use lzma/gzip fallback |
| **NC07** | nacrith-cpp | Single-stream text compression |

## Testing

### Python (Nacrith-GPU)

```bash
# Fast tests — no model needed
python -m pytest Nacrith-GPU/tests/test_arithmetic.py Nacrith-GPU/tests/test_chunking.py -v

# Full tests — requires GGUF model
python -m pytest Nacrith-GPU/tests/ -v -m slow
```

### C/C++ (nacrith-cpp)

```bash
cd nacrith-cpp/build

# Unit tests (no model)
./nacrith-test

# Full roundtrip with LLM
./nacrith-test /path/to/smollm2-135m-f32.gguf
```

## Cross-Compilation (HarmonyOS)

nacrith-cpp supports cross-compilation to HarmonyOS (OHOS) for on-device deployment:

```bash
OHOS_NDK=/path/to/ohos-sdk/native/native
cd nacrith-cpp && mkdir build-ohos && cd build-ohos

$OHOS_NDK/build-tools/cmake/bin/cmake \
  -DCMAKE_TOOLCHAIN_FILE=$OHOS_NDK/build/cmake/ohos.toolchain.cmake \
  -DOHOS_STL=c++_shared -DOHOS_ARCH=arm64-v8a -DOHOS_PLATFORM=OHOS \
  -DGGML_OPENMP=OFF -DCMAKE_BUILD_TYPE=Release ..

cmake --build . -j$(nproc)
```

The resulting `libnacrith.a` can be linked into a HarmonyOS native module and called from ArkTS via NAPI.

## Project Structure

```
LLM_Compression/
├── Nacrith-GPU/              # Python reference implementation
│   ├── cli.py                #   CLI interface
│   ├── compressor.py         #   Core compression engine
│   ├── arithmetic_coder.py   #   32-bit arithmetic coder
│   ├── model_wrapper.py      #   LLM inference wrapper
│   ├── ngram_model.py        #   N-gram model
│   ├── lzp_model.py          #   LZP model
│   ├── context_mixer.py      #   Ensemble mixer
│   ├── adaptive_head.py      #   Online bias correction
│   ├── parallel/             #   Parallel compression (NC05/NC06)
│   ├── benchmark/            #   Benchmark test files
│   ├── assets/               #   Charts and images
│   └── tests/                #   pytest test suite
├── nacrith-cpp/              # C/C++ performance port
│   ├── include/nacrith.h     #   Public C API
│   ├── src/                  #   Implementation files
│   ├── tools/nacrith-cli.cpp #   CLI tool
│   └── test/                 #   C++ test suite
├── llama.cpp/                # LLM inference engine (git submodule)
└── CLAUDE.md                 # Development instructions
```

## Requirements

- **Nacrith-GPU**: Python 3.10+, llama-cpp-python, tokenizers, numpy
- **nacrith-cpp**: CMake >= 3.14, C11/C++17 compiler (Clang or GCC)
- **Model**: SmolLM2-135M GGUF (~538 MB for f32)
- **GPU** (optional): NVIDIA CUDA or Apple Metal — falls back to CPU

## Theory

This project implements the fundamental connection between prediction and compression (Shannon, 1948). The theoretical lower bound for lossless compression is the entropy:

```
H(X) = -Sigma P(x) log2 P(x)
```

Arithmetic coding achieves rates within a fraction of a bit of entropy. By using a neural LM that assigns high probability to likely tokens, the cross-entropy (and thus compressed size) is far lower than what byte-level pattern matching can achieve.

### References

- Shannon, C. E. (1948). *A Mathematical Theory of Communication*
- [Language Modeling Is Compression](https://arxiv.org/abs/2309.10668) (DeepMind, ICLR 2024)
- [LLMZip: Lossless Text Compression using Large Language Models](https://arxiv.org/abs/2306.04050)
- [Nacrith-GPU](https://github.com/robtacconelli/Nacrith-GPU) by Rob Tacconelli

## License

Apache License 2.0
