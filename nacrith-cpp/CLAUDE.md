# nacrith-cpp

C/C++ rewrite of Nacrith-GPU's LLM-based lossless compression, integrated with llama.cpp.

## Quick Start

```bash
cd build
MODEL=~/Projects/Nacrith-GPU/smollm2-135m-f32.gguf

# Build (macOS with Metal)
cmake -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON .. && cmake --build . -j$(sysctl -n hw.ncpu)

# Compress
./nacrith-cli compress -m $MODEL input.txt output.nc

# Decompress
./nacrith-cli decompress -m $MODEL output.nc restored.txt

# Benchmark vs gzip
./nacrith-cli benchmark -m $MODEL input.txt

# Unit tests
./nacrith-test
./nacrith-test $MODEL   # full roundtrip with LLM
```

## Cross-compile for HarmonyOS (OHOS)

```bash
OHOS_NDK=~/Projects/ohos-sdk/native/native
mkdir build-ohos && cd build-ohos
$OHOS_NDK/build-tools/cmake/bin/cmake \
  -DCMAKE_TOOLCHAIN_FILE=$OHOS_NDK/build/cmake/ohos.toolchain.cmake \
  -DOHOS_STL=c++_shared -DOHOS_ARCH=arm64-v8a -DOHOS_PLATFORM=OHOS \
  -DGGML_OPENMP=OFF -DCMAKE_BUILD_TYPE=Release ..
cmake --build . -j$(nproc)
```

## Key Dependencies

- llama.cpp: `~/Projects/llama.cpp/` (sibling directory, used as CMake subdirectory)
- Model: `~/Projects/Nacrith-GPU/smollm2-135m-f32.gguf` (SmolLM2-135M, f32, 538 MB)
- OHOS NDK: `~/Projects/ohos-sdk/native/native/` (v6.0.0.47)

## Architecture

```
nacrith.h (C API) -> arithmetic_coder.c + ngram_model.c + adaptive_head.c
                     + context_mixer.c + cdf_convert.c + compressor.cpp (llama.cpp)
```

## Notes

- CLI auto-detects GBK/GB18030/BIG5 encoding and converts to UTF-8
- Compression uses Metal GPU by default on macOS (all layers offloaded)
- Chinese compression is ~30% ratio (vs gzip ~36%), English ~10.7% (vs gzip ~34%)
- Speed: ~500 tok/s on M1 Max with Metal
