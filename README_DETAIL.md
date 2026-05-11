# LLM_Compression — Detailed Architecture & Code Walkthrough

This document is a deep technical companion to `README.md`. It walks through the **entire code framework**, **annotates the core algorithms file-by-file**, and explains **what this project changes** relative to (a) the original Nacrith reference and (b) Fabrice Bellard's `ts_zip`.

---

## Table of Contents

1. [Why this project exists](#1-why-this-project-exists)
2. [Top-level repository layout](#2-top-level-repository-layout)
3. [Pipeline overview — the prediction-as-compression loop](#3-pipeline-overview)
4. [Python reference (`Nacrith-GPU/`) — module-by-module](#4-python-reference-nacrith-gpu--module-by-module)
5. [C/C++ port (`nacrith-cpp/`) — module-by-module](#5-cc-port-nacrith-cpp--module-by-module)
6. [File formats: NC05, NC06, NC07](#6-file-formats-nc05-nc06-nc07)
7. [Optimizations over the original Nacrith](#7-optimizations-over-the-original-nacrith)
8. [Differences and advantages over Fabrice Bellard's `ts_zip`](#8-differences-and-advantages-over-fabrice-bellards-ts_zip)
9. [Bit-exactness contract (why it never desynchronizes)](#9-bit-exactness-contract)
10. [Benchmark methodology](#10-benchmark-methodology)

---

## 1. Why this project exists

Shannon (1948) proved that **lossless compression is equivalent to prediction**: if a model assigns the actual next symbol a probability `p`, an *ideal* coder writes `-log2(p)` bits for it. The compressed size is therefore the model's cross-entropy on the data. The better the predictor, the smaller the file.

A modern small transformer (SmolLM2-135M, 538 MB f32 GGUF) is a far better predictor of natural language than any byte-level pattern matcher. Combining its next-token distribution with a **32-bit arithmetic coder** produces ratios that classical tools cannot reach:

| File | gzip -9 | xz | Nacrith |
|------|---------|-----|---------|
| alice29.txt | 35.6% | 31.9% | **11.5%** |
| enwik8 (95 MB) | 36.5% | 27.7% | **11.7%** |

The challenge is **not** the math — it's making the model deterministic, fast, memory-bounded, and reproducible across machines. That is what almost all of the code in this repo is about.

---

## 2. Top-level repository layout

```
LLM_Compression/
├── Nacrith-GPU/              Python reference implementation
│   ├── arithmetic_coder.py   32-bit AC with bit-packed buffer
│   ├── compressor.py         NeuralCompressor: per-token encode/decode loop
│   ├── model_wrapper.py      llama.cpp adapter + sliding KV cache
│   ├── ngram_model.py        Order-1..N flat-array n-gram
│   ├── lzp_model.py          Long-range exact pattern match
│   ├── context_mixer.py      Linear ensemble w/ exponential weights
│   ├── adaptive_head.py      Online log-prob bias correction
│   ├── utils.py              CdfConverter (zero-alloc)
│   ├── parallel/compressor.py  ParallelNeuralCompressor: NC05/NC06
│   ├── cli.py                Argparse front-end
│   ├── tests/                pytest suite
│   ├── tokenizer/            HF fast tokenizer (BPE)
│   └── benchmark/            Standard corpus files
├── nacrith-cpp/              C/C++ performance port
│   ├── include/nacrith.h     Public C API
│   ├── src/
│   │   ├── arithmetic_coder.c  Bit-exact mirror of the Python coder
│   │   ├── ngram_model.c       Open-address hash + FIFO eviction
│   │   ├── adaptive_head.c     SIMD-friendly bias update
│   │   ├── context_mixer.c     Exponential weights
│   │   ├── cdf_convert.c       Probabilities → integer CDF
│   │   └── compressor.cpp      llama.cpp glue + main loop
│   ├── tools/nacrith-cli.cpp   CLI with iconv auto-encoding
│   └── test/test_main.cpp      Unit + integration tests
├── llama.cpp/                Vendored inference engine
└── ohos-sdk/                 HarmonyOS NDK for arm64 cross-build
```

The two implementations are **independent rewrites** that share the same wire format only for shared file types — they validate each other by producing byte-identical streams on the same input.

---

## 3. Pipeline overview

For every token position, **compressor and decompressor execute the same code in lockstep**:

```
                    ┌──────────────────────────────────────┐
                    │  ctx = previous tokens (≤ 2048)      │
                    └──────────────┬───────────────────────┘
                                   │
            ┌──────────────┬───────┴────────┬─────────────┐
            ▼              ▼                ▼             ▼
       N-gram        LLM (SmolLM2,    LZP (Python    Adaptive
       predict       llama.cpp,        only)         head bias
                     KV cache)
            │              │                │             │
            │   ┌──────────▼──────────┐     │             │
            │   │ Confidence skip:    │     │             │
            │   │ if H(ngram) < 1.5   │     │             │
            │   │ bits → skip LLM     │     │             │
            │   └──────────┬──────────┘     │             │
            │              │                │             │
            └──────┬───────┴────────────────┴─────────────┘
                   ▼
             Context mixer (linear, exponential weights)
                   │
                   ▼
             CDF conversion (2²⁴ precision, 1-count floor)
                   │
                   ▼
             Arithmetic encode / decode
                   │
                   ▼
             Token observed → update n-gram, LZP,
                              mixer weights, bias vector
```

**Symmetry rule** (the whole project depends on this): every probability that the encoder uses to write a bit must be reproducible by the decoder before it reads the bit. So *all* updates happen on the **observed** token, never on the predicted distribution.

---

## 4. Python reference (`Nacrith-GPU/`) — module-by-module

### 4.1 `arithmetic_coder.py` — the bit pump

`ArithmeticEncoder` and `ArithmeticDecoder` implement a textbook 32-bit binary arithmetic coder with E1/E2/E3 underflow handling.

Key state machine for each token:
```python
# Narrow [low, high) by the symbol's CDF slice
rng       = high - low + 1
high_new  = low + rng * cdf[symbol+1] // total - 1
low_new   = low + rng * cdf[symbol]   // total

# Renormalize: emit MSB whenever low,high agree on it; track
# underflow (low∈[¼,½), high∈[½,¾)) as pending_bits flushed later.
```

Two non-trivial implementation details:

- **`bytearray` output buffer** (lines 29-49): bits are packed 8-at-a-time into a Python `bytes` buffer instead of a Python `list[int]`. With 28 bytes per Python int, this is a ~30× memory reduction on large files.
- **Indexable CDF**: `encode_symbol` accepts anything subscriptable — list, numpy array, or torch tensor — so the upstream `CdfConverter` (numpy) can hand the buffer in directly without a copy.

The decoder is the structural mirror, with one extra step: a **binary search** through the CDF (lines 168-177) to recover the symbol from the current `value` window.

### 4.2 `model_wrapper.py` — the LLM front-end

`ModelWrapper` wraps `llama_cpp.Llama` and exposes a single hot method:

```python
def get_probs(token_ids: list[int]) -> np.ndarray:    # shape = (vocab_size,)
```

The clever part is `_forward_llama_cpp` (lines 202-244). It distinguishes **three cases**:

| Case | Condition | Action |
|------|-----------|--------|
| Append | `len(ctx) == n_tokens + 1` | `llm.eval([ctx[-1]])` — single token, full KV reuse |
| Backtrack | `len(ctx) ≤ n_tokens` | `kv_cache_seq_rm` + `kv_cache_seq_shift`, then eval the new last token |
| Cold start | Otherwise | Reuse KV up to the last full `n_batch` boundary, eval the rest |

The "cold start with partial reuse" optimization (lines 224-241) is subtle: KV entries produced by **full `n_batch`-sized** eval calls are bit-identical across cold starts because causal attention never modifies past entries and the batch alignment is identical. We track `_cold_batch_end` and resume from there instead of reprocessing the entire context.

The **sliding window** (`_slide_kv_cache`, lines 151-167) drops the oldest 512 tokens via `kv_cache_seq_rm(0, 0, drop)` and shifts positions with `kv_cache_seq_shift`. The cost is roughly one extra single-token eval; reprocessing 1536 tokens would cost orders of magnitude more — this is the **37× speedup** cited in README.md.

**Dual tokenizer**: llama.cpp's tokenizer is used for inference (matches the model's training), but a separate HuggingFace `tokenizers.Tokenizer` from `tokenizer/tokenizer.json` is used for detokenization. This sidesteps a known 47-token detokenize bug in llama.cpp.

### 4.3 `ngram_model.py` — flat-array interpolated n-gram

A naïve order-4 token n-gram on a 49152-vocab BPE is a memory bomb: nested `dict[int, dict[int, int]]` measured at **3.6 GB per worker** during early development. This module rewrites it as flat numpy arrays:

```python
# For each order o ∈ {1..max_order}:
#   slot_map[o]: dict[context_hash → slot_index]   (preserves insertion order
#                                                   for FIFO eviction)
#   inner_ids   [slot, 0..63]   int32   continuations seen in this context
#   inner_counts[slot, 0..63]   int32   their counts
#   inner_sizes [slot]          int16   how many continuations
#   ctx_totals  [slot]          int32   sum of counts (denominator)
```

The context key is a 64-bit rolling hash (`_context_hash`, lines 18-28) instead of `tuple(ctx[-order:])` — eliminates millions of tuple allocations per file.

The hot path in `predict` (lines 109-157) is the **C-level scatter**:
```python
buf[ids] = cts          # numpy fancy index = single C loop, GIL released
buf /= buf.sum()
probs *= (1.0 - lam)
buf  *= lam
probs += buf
```
This replaces a Python `for token, count in inner_dict.items()` loop with one BLAS-grade numpy call — under 8-thread NC05 mode, this is the difference between threads scaling and threads contending on the GIL.

`update` (lines 167-238) does FIFO eviction at the table cap (500K contexts) and within-context eviction at 64 continuations. The argmin-based eviction reproduces the exact tie-breaking of the original dict-based version, so the model state matches bit-for-bit.

### 4.4 `lzp_model.py` — long-range exact match

A classical LZP table: for each context hash at orders min..max (default 4..8), remember **only the most recent token that followed it**. On predict, search highest order down; if any matches, emit a **peaked distribution**:

```python
buf[:] = (1.0 - 0.85) / (vocab_size - 1)   # residual everywhere
buf[predicted] = 0.85                       # peak on the matched token
```

This complements the n-gram (which gives a *smoothed* distribution from small contexts) — LZP captures **exact long-range copies** like quoted strings, license headers, repeated function names. Code and CSV benefit the most.

### 4.5 `context_mixer.py` — linear ensemble with exponential weights

Why linear, not geometric? With a peaked LLM (0.90 on the right token) and a near-uniform secondary model (1/49152 ≈ 2·10⁻⁵), **geometric mixing** (product-of-experts) flattens the LLM's confidence catastrophically. **Linear mixing** preserves it:

```python
mixed[i] = sum(w_j * p_j[i])
```

Weights start LLM-dominant — `[0.85, 0.15/n, ...]` — to prevent untrained secondary models from diluting the LLM in the first few hundred tokens. After warmup, the **exponential weights algorithm** updates them per token:

```python
log_weights[j] += lr * log(p_j[actual_token])
weights = softmax(log_weights)
```

Models that predict the realized token well gain weight automatically. The update is deterministic (no random tie-breaking, log floor at 1e-8), so encoder and decoder weights stay identical.

### 4.6 `adaptive_head.py` — online per-document bias

Conceptually a 1-layer logistic regression on top of the LLM logits. State: a single `bias[vocab_size]` vector starting at zero.

```python
adjusted[i] = softmax(log(probs[i]) + bias[i])
# After observing the token:
grad         = adjusted - one_hot(actual_token)
bias         -= lr * grad
```

This is **gradient descent on the per-token cross-entropy loss**. Over a long file, the head learns document-specific corrections — e.g. that a particular text overuses "the" or has an unusual proper noun frequency the base LLM doesn't capture. Cost: O(vocab) per token, negligible vs. a forward pass.

### 4.7 `utils.py` — `CdfConverter`

Converts a `float64` probability vector to an `int64` CDF that sums **exactly** to `total = 2²⁴`:

```python
counts = (probs * (total - n*MIN_PROB)).astype(int64).clip(min=0) + MIN_PROB
diff = total - counts.sum()
counts[counts.argmax()] += diff             # absorb rounding into the peak
cdf = cumsum(counts)
```

The `MIN_PROB = 1` floor guarantees no zero-width interval (which would make the arithmetic coder unable to encode that token). The choice of **2²⁴ total** instead of the original 2¹⁶ is the single biggest CDF-side optimization — see §7.

The `CdfConverter` class adds **pre-allocated buffers** so the per-token conversion does zero new allocations. On a 100 KB file with 2 KB tokens, that's ~1.9 MB × tokens of malloc/free pressure removed.

### 4.8 `compressor.py` — the main loop

`NeuralCompressor._compress_text_to_stream` (lines 425-520) is the hot loop. Per token:

1. `_get_probs(context, i)` — produce the blended distribution. Returns `(final_probs, skipped_llm, model_probs_for_mixer_update)`.
2. `CdfConverter.convert(probs, 2²⁴)` — quantize.
3. `encoder.encode_symbol(cdf, token_id)` — write bits.
4. `_update_models(...)` — feed the observed token to n-gram, LZP, mixer, and bias.
5. Slide the context window if past 2048 tokens.

Important behavioral details:

- **Warmup** (line 359): first 100 tokens use the LLM alone. Mixer/n-gram/LZP/bias all *learn* during warmup but don't *contribute* — they don't have enough data yet to predict well.
- **Confidence skip** (lines 366-381): post-warmup, if the n-gram's Shannon entropy is below `skip_threshold` (default 1.5 bits), the LLM forward is skipped entirely. The compressed file still tracks this token (the n-gram distribution is still used) but spends no FLOPs on it. Decoder applies the same skip — bit-exact.
- **`gc.disable()` in the loop** (line 452): the n-gram tables create millions of small `int → int` dict entries that are never cyclic, but Python's GC scans them anyway, causing growing pauses. Disabling cyclic GC during the loop cuts tail latency dramatically. Re-enabled in `finally` via `gc.enable()` (line 494).

`NeuralCompressor` *also* handles binary/text segmentation (`_segment_chunks`, lines 87-206) used by NC06 — see §6.

### 4.9 `parallel/compressor.py` — multi-worker text compression

`ParallelNeuralCompressor` spawns N worker threads, each owning its own `ModelWrapper` + `NeuralCompressor`. Threading works because `llama-cpp-python` releases the GIL during C-level inference, so multiple workers can run concurrently on the GPU.

**Auto worker count** (`_auto_worker_count`, lines 71-93):

```
free_VRAM - 512 MB reserve
first instance: 1169 MB (weights + KV cache + compute)
each extra:      660 MB (KV + compute, weights shared)
cap at 8 (GPU contention dominates beyond this)
```

**Splitting** (`_split_text`, lines 96-127): chunks at newline boundaries near the target offset so workers process semantically coherent text. Each worker resets its KV cache and learns its own n-gram/LZP/bias from scratch — chunks are independent.

**NC06 hybrid format** (lines 431-606): treats binary runs (long stretches of non-ASCII bytes) separately. Each binary blob is gzip-or-lzma-compressed (whichever is smaller, raw if neither helps). Text chunks are NC05-style parallel. This single-file format handles arbitrary binary content (PDFs, images, mixed archives) without falling apart on the LLM tokenizer.

### 4.10 `cli.py`

Three subcommands: `compress`, `decompress`, `benchmark`. Auto-detects text vs binary by attempting UTF-8 decode; on `UnicodeDecodeError` it switches to NC06 hybrid mode. All ensemble features can be toggled via flags (`--no-ngram`, `--no-adaptive`, `--temperature`, etc.) — config flags are stored in the file header so the decoder reconstructs the same pipeline.

---

## 5. C/C++ port (`nacrith-cpp/`) — module-by-module

### 5.0 Why this port exists — and why it's not GPU-tied

The Python implementation in `Nacrith-GPU/` is excellent for research and for workstations with a CUDA or Metal GPU, but it has two structural limitations that block real deployment:

1. **It carries a Python runtime.** The model, tokenizer (HuggingFace `tokenizers`), numpy, `llama-cpp-python`, plus Python itself. Several hundred MB before you write a line of compression code. Embedded targets (HarmonyOS, automotive infotainment, secure enclaves, set-top boxes) cannot afford this, or simply forbid interpreted runtimes.
2. **The "GPU" in the name is read as a hard requirement.** People assume Nacrith-GPU *needs* a GPU. The Python code does technically fall back to CPU via `llama-cpp-python`, but the parallel multi-worker design assumes VRAM detection via `nvidia-smi`, the optimizations are tuned for GPU throughput, and the practical user expectation is "I need a GPU to run this."

`nacrith-cpp/` exists to fix both: **a self-contained, static-linkable C/C++ library that runs on whatever the device has**, with no Python and no GPU assumption. Same compression algorithm, same wire-level math, packaged as `libnacrith.a` (or a CLI binary) you can drop into an Android/HarmonyOS NDK module, a Linux daemon, or a macOS app.

**It is not "CPU only" — it is "backend-agnostic."** The same source compiles to four execution paths, selected at CMake time:

| Build flag | Backend | Typical target |
|------------|---------|----------------|
| `-DGGML_METAL=ON` | Apple Metal GPU | macOS, iOS |
| `-DGGML_CUDA=ON` | NVIDIA CUDA | Linux workstation, server |
| `-DGGML_VULKAN=ON` | Vulkan GPU | Cross-vendor GPU (Android, Linux) |
| *(no flag)* | CPU only (SIMD: AVX2, NEON) | HarmonyOS arm64, embedded, ARM SBCs |

The code's `mparams.n_gpu_layers = 99` (in `src/compressor.cpp`) asks llama.cpp to offload all layers to GPU **if** the backend is built in; on a CPU-only build, the flag is a silent no-op and inference runs on the CPU SIMD path. **No code changes are needed to switch targets — only CMake flags.**

This is the design contract:

- **CPU is a first-class target, not a fallback.** The HarmonyOS arm64 cross-compile path (`-DOHOS_ARCH=arm64-v8a -DGGML_OPENMP=OFF`) is the canonical embedded build — it produces a working `libnacrith.a` that runs SmolLM2-135M entirely on ARM NEON at ~10-50 tok/s on a phone-class SoC.
- **No Python anywhere.** Tokenization uses llama.cpp's `llama_tokenize` / `llama_detokenize` directly. Encoding detection uses libc `iconv`. No `tokenizers` library, no `numpy`.
- **Single static library.** `libnacrith.a` is the deliverable. Link it into a HarmonyOS NAPI native module, expose `nacrith_compress` / `nacrith_decompress` to ArkTS, ship.
- **Stable C ABI.** `include/nacrith.h` is plain C (extern "C" guarded), so the library is callable from any language with FFI — C, C++, Rust, Swift, Java/Kotlin (JNI), ArkTS (NAPI), Go (cgo), Python (`ctypes` if anyone really wants to).

So when someone asks "is nacrith-cpp the CPU version?", the precise answer is: **it's the version that can run on CPU, but doesn't have to.** On a Mac with Metal it will use Metal; on a HarmonyOS phone it will use NEON; on a Linux box with `GGML_CUDA=ON` it will use CUDA. The point of the port is *portability* — both in the architectural sense (any backend) and the deployment sense (no runtime).

The rest of this section is a structural mirror of the Python code, file by file. The wire format produced is **NC07** (single-stream text).

### 5.1 `include/nacrith.h` — Public C API

Single header. Five components, each with `init/reset/free` plus their hot methods:

```c
nacrith_encoder_t / nacrith_decoder_t     // arithmetic coder
nacrith_ngram_t                            // open-address hash table
nacrith_adaptive_t                         // bias vector
nacrith_mixer_t                            // linear mixer
nacrith_cdf_t                              // CDF converter

nacrith_compressor_t                       // opaque type, integrates llama.cpp
nacrith_config_t                           // config struct
```

The compressor is opaque (`struct nacrith_compressor` defined in `compressor.cpp`) so the C ABI is stable.

### 5.2 `src/arithmetic_coder.c`

Direct mirror of the Python coder. `uint32_t` ranges, `uint64_t` for the `rng * sym_hi` product to avoid overflow when `total = 2²⁴` and `rng` is near `2³²`. The output buffer is a `realloc`-grown `uint8_t*`. **Byte-for-byte identical** output to the Python coder for the same CDF sequence.

### 5.3 `src/ngram_model.c`

Replaces Python's `dict[context_hash → slot]` with an **open-addressing hash table** (`slot_map_t`):
- 1M initial capacity, linear probing
- Robin-Hood deletion for backward-shift on remove
- **FIFO ring buffer** alongside the hash table for eviction order — matches Python's `dict` insertion-order eviction exactly

Flat arrays per order use the same layout as Python's numpy arrays:
```c
ng->inner_ids[order_offset + slot * MAX_INNER + j]
ng->inner_counts[order_offset + slot * MAX_INNER + j]
ng->inner_sizes[order_offset + slot]
ng->ctx_totals[order_offset + slot]
```

The `context_hash` function uses the **same multiplier 49157** as Python — critical for codec symmetry if files were to be ported between the two implementations.

### 5.4 `src/cdf_convert.c`

50 lines. Same math as Python's `CdfConverter`: scale, floor at 1, absorb rounding into the argmax, cumsum.

### 5.5 `src/context_mixer.c`

90 lines. Same exponential-weights update. Static buffer of 4 weights (hardcoded max num_models = 4 — LLM + ngram + adaptive + reserved). Same `log/exp` softmax with max-subtract for numerical stability.

### 5.6 `src/adaptive_head.c`

70 lines. The bias update is even simpler in C:
```c
for (int i = 0; i < n; i++) ah->bias[i] -= lr * adjusted[i];
ah->bias[token] += lr;     // == bias[token] -= lr * (adjusted[token] - 1)
```
Vectorizable by the compiler (`-O3 -march=native`), no allocations.

### 5.7 `src/compressor.cpp` — llama.cpp glue

The only C++ file (because `llama.h` requires C++ linkage in some configs).

Three integration points with llama.cpp:

1. **`llm_eval_token` / `llm_eval_tokens`**: `llama_batch_get_one` + `llama_decode`.
2. **`llm_get_probs`**: `llama_get_logits_ith(ctx, -1)` → softmax in float64.
3. **`llm_slide_cache`**: `llama_memory_seq_rm` + `llama_memory_seq_add` — the same KV trick as Python.

`llm_forward` (lines 252-274) handles the three cases (already up-to-date, append-one, cold-start). Note one **lossless-critical** detail in `get_probs`: even when the LLM is *skipped* by confidence (line 320), the LLM still must be evaluated (`llm_forward` is called) so its **KV state stays in sync** with what the decoder will compute. The LLM probabilities are then discarded; only the n-gram distribution drives the CDF.

### 5.8 `tools/nacrith-cli.cpp` — CLI

- **`is_valid_utf8`**: scans 1/2/3/4-byte UTF-8 sequences.
- **`try_iconv`**: attempts conversion against GBK, GB18030, GB2312, BIG5, EUC-JP, SHIFT_JIS, EUC-KR — auto-detects CJK encodings. This is something the Python implementation doesn't yet do (Python falls back to latin-1).
- Uses llama.cpp's tokenizer (`llama_tokenize` / `llama_detokenize`) directly — no separate HuggingFace tokenizer in the C/C++ port.

### 5.9 NC07 file format

Simpler than NC05/NC06 (single-stream, no parallelism):

```
Offset  Size  Content
0       4     "NC07"  magic
4       1     flags (NGRAM | ADAPTIVE | SKIP)
5       4     num_tokens (uint32 LE)
9       4     stream_length (uint32 LE)
13      *     arithmetic-coded bitstream
```

A C/C++ tool focused on embedded deployment doesn't need parallel sub-streams.

---

## 6. File formats: NC05, NC06, NC07

| Format | Magic | Producer | Content | Use case |
|--------|-------|----------|---------|----------|
| **NC05** | `b"NC05"` | Python parallel | Parallel text only | Standard text compression, multi-GPU |
| **NC06** | `b"NC06"` | Python parallel | Hybrid: text + binary blob (lzma/gzip) | Mixed-content files (PDF, archives) |
| **NC07** | `b"NC07"` | nacrith-cpp | Single-stream text | On-device, embedded, mobile |

All three formats encode the **same feature flags** (n-gram, adaptive, skip, etc.) so a file's pipeline is fully reconstructable from its header — no out-of-band metadata.

---

## 7. Optimizations over the original Nacrith

The original Nacrith reference (Rob Tacconelli's `Nacrith-GPU`) is a clean Python prototype. This fork preserves the **idea** (LLM + arithmetic coding + n-gram backoff) but tightens nearly every layer. Concretely:

### 7.1 CDF precision: 2¹⁶ → 2²⁴ (~2 bits/token saved)

Original: `CDF_TOTAL = 1 << 16`. With `MIN_PROB = 1` floor across 49152 symbols, **75% of the CDF range is consumed by the floor**, adding ~2 bits/token of overhead. We use `1 << 24`, where the floor wastes 0.3% — overhead drops to ~0.004 bits/token. The 32-bit arithmetic coder has plenty of headroom (min symbol width remains 64 even with `rng` near `2³²`).

This single change accounts for **roughly 0.4 bpb of the gap** between Nacrith-GPU and a textbook reference.

### 7.2 N-gram: nested dicts → flat numpy arrays (3.6 GB → 1 GB)

Original used `dict[ctx_tuple → dict[token_id → count]]`. Per-token Python overhead was overwhelming. Rewrite:
- 64-bit rolling hash replaces tuple keys (zero tuple allocations).
- Inner storage is a `(500_000, 64)` int32 numpy array — a contiguous block, no GC pressure.
- `predict()` does **C-level scatter** via `buf[ids] = counts` instead of a Python loop over dict items.

Memory: **~3.6 GB → ~1 GB per worker.** Speed: enables 8-worker parallelism without GIL contention.

### 7.3 Confidence-based LLM skip

If the n-gram's Shannon entropy on the current context is below 1.5 bits (i.e. the n-gram is already extremely confident), the LLM forward pass is **skipped entirely** — the n-gram drives the CDF alone. On English prose this fires on 10–30% of tokens; on code/CSV/repeated text it fires far more often. **Free speed-up with negligible ratio cost**, because tokens with sub-1.5-bit conditional entropy are tokens the LLM was going to predict ~identically anyway.

### 7.4 KV cache sliding window (37×)

Beyond 2048-token context, original would `reset()` and re-eval the whole kept context. We use `kv_cache_seq_rm` + `kv_cache_seq_shift` to drop the oldest 512 entries and shift positions in-place. **One single-token eval** replaces a full 1536-token reprocess.

### 7.5 Partial cold-start KV reuse

When a cold start is unavoidable (e.g. after a worker chunk boundary), KV entries produced by *full `n_batch`-sized batches* are bit-identical across cold starts (causal attention, deterministic kernel). We track `_cold_batch_end` and re-eval only past it. Saves another large fraction of the warmup cost on multi-chunk files.

### 7.6 Linear mixing + LLM-dominant initialization

Original used geometric (product-of-experts) mixing with equal initial weights. With one strongly-peaked model (LLM) and one near-uniform model (untrained n-gram), geometric mixing **flattens the LLM** in the first few hundred tokens, wasting the LLM's confidence entirely. We use linear mixing with `[0.85, 0.15/n, ...]` defaults so the LLM dominates until the secondary models earn weight via the exponential-weights update.

### 7.7 Adaptive bias head

A 1-vector online learner on top of LLM logits (`bias[vocab_size]`, gradient descent on cross-entropy). The LLM doesn't see the specific document — the adaptive head does. Typically saves 0.02–0.05 bpb on long files.

### 7.8 Multi-worker parallelism (NC05/NC06)

Up to 8 GPU workers, each with independent KV cache and ensemble state. Auto-detects VRAM via `nvidia-smi` to pick the worker count. Text is split at newline boundaries so chunks remain semantically clean.

### 7.9 NC06 hybrid binary handling

Original was text-only. NC06 segments input into text/binary runs, compresses binary with lzma (>4 KB) or gzip (≤4 KB) with raw-passthrough fallback, and arithmetic-codes the text runs in parallel. A single file format handles mixed-content payloads (PDFs, archives, mixed dumps) without losing the neural ratio on the text portions.

### 7.10 Zero-alloc hot path

Every per-token buffer is pre-allocated and reused:
- `CdfConverter` (1.9 MB/token saved)
- `ContextMixer._mix_buf` + `_scale_buf` (384 KB/model/token saved)
- `AdaptiveHead._log_buf` + `_grad_buf` (768 KB/token saved)
- `NeuralCompressor._entropy_buf` + `_temp_buf` (768 KB/call saved)
- `NgramModel._probs` + `_buf` (768 KB/call saved)

These add up to ~5 MB of `malloc`/`free` traffic eliminated per token. With 8 workers, this is the difference between "the GC is the bottleneck" and "the GPU is the bottleneck."

### 7.11 GC disable in the encode loop

`gc.disable()` around the per-token loop. The n-gram dict entries are `int → int` mappings (never cyclic), but Python's cyclic GC scans them anyway — causing growing pauses as the dict fills. Disabling GC removes those pauses entirely.

### 7.12 C/C++ port (nacrith-cpp)

Original was Python-only. We added a full C/C++ port targeting embedded use (HarmonyOS arm64, Linux CUDA, macOS Metal) with a stable C API. Same bit-exact arithmetic coder, same n-gram math (multiplier 49157, ESCAPE=5, MAX_INNER=64), iconv-based CJK encoding auto-detection.

### 7.13 Bit-exact symmetry contract

We added explicit invariants throughout:
- All model updates use the **observed** token, never the predicted distribution.
- All randomness is removed (e.g. `np.argmax` ties broken by first index, not random).
- All `float64` accumulation in mixing/adaptive — `float32` had bitwise-divergent rounding on some logits.
- `gc.disable()` doesn't affect determinism, only timing.

The Python tests' `test_arithmetic.py` and `test_chunking.py` validate this property: encode → decode → equal.

---

## 8. Differences and advantages over Fabrice Bellard's `ts_zip`

[`ts_zip`](https://bellard.org/ts_zip/) by Fabrice Bellard is the project that put LLM-based compression on the map. It uses RWKV-169M (a linear-attention recurrent transformer) and a custom arithmetic coder. We cite it as the **inspiration** in `nacrith-cpp/README.md`. Here's what we do differently and why.

### 8.1 Architecture: Transformer (SmolLM2) vs RWKV

| | ts_zip | Nacrith |
|---|--------|---------|
| Base model | RWKV-169M (linear attention) | SmolLM2-135M (standard transformer) |
| Inference engine | Custom (closed) | llama.cpp (open, vendored) |
| Backends | CPU only (binary) | CPU, CUDA, Metal, OpenCL |
| GPU acceleration | No | Yes (all backends llama.cpp supports) |
| Cross-platform | x86-64 Linux | Linux, macOS, Windows, HarmonyOS arm64 |

ts_zip's RWKV is shipped as a private binary blob; the weights and tokenizer are not redistributable in a research context. SmolLM2 is openly licensed (Apache 2.0), and llama.cpp gives us a first-class transformer runtime with all major hardware backends.

### 8.2 Compression ratio: smaller model, better result

| System | Model | Params | enwik8 (bpb) | alice29 (bpb) |
|--------|-------|--------|--------------|---------------|
| ts_zip | RWKV | 169 M | ~1.11 | ~1.142 |
| **Nacrith** | **SmolLM2** | **135 M** | **0.9389** | **0.918** |
| Improvement | | **−20%** | **−15.5%** | **−19.6%** |

We beat ts_zip with a **smaller** model. The gain comes from three places:

1. **Ensemble** — ts_zip is pure LLM; we run LLM + n-gram + LZP + adaptive head + mixer in lockstep, which adds ~0.05–0.15 bpb on most text.
2. **CDF precision 2²⁴** — ts_zip uses a coarser CDF (its binary suggests 2¹⁶-ish overhead). The 2²⁴ choice saves ~0.4 bpb directly.
3. **Adaptive head** — online per-document bias correction. On a 100 KB file this contributes ~0.02–0.05 bpb. ts_zip has no equivalent.

### 8.3 Open source vs closed binary

ts_zip's source is not released; only an x86-64 Linux binary is distributed. Nacrith is fully open-source (Apache 2.0), with:
- Reference implementation in Python (~2200 LOC)
- Production implementation in C/C++ (~1900 LOC)
- Pytest + C++ unit test suites
- Reproducible benchmark scripts
- Vendored llama.cpp

You can audit any byte the compressor writes.

### 8.4 Parallelism

ts_zip is single-threaded. We support up to 8 GPU workers (NC05/NC06) with automatic VRAM-based worker count. On a workstation with sufficient VRAM, this is a **~6–7× wall-clock speedup** on large files at no ratio cost (chunks are independent but the LLM still dominates within each).

### 8.5 File-format flexibility

ts_zip handles text-only. Nacrith supports:
- **NC05** — parallel text
- **NC06** — hybrid binary/text with lzma/gzip fallback for binary blobs
- **NC07** — single-stream text (for the C/C++ port)

NC06 means a mixed-content file (e.g. an EPUB, a PDF dump, a tarball) gets the neural ratio on its text portions without falling apart on the binary portions.

### 8.6 Multilingual encoding handling

`nacrith-cpp/tools/nacrith-cli.cpp` auto-detects GBK, GB18030, GB2312, BIG5, EUC-JP, SHIFT_JIS, and EUC-KR via `iconv`, then converts to UTF-8 before tokenization. ts_zip assumes UTF-8 input — non-UTF-8 CJK files have to be pre-converted by the user.

### 8.7 Confidence-based LLM skip

We skip the LLM forward pass entirely when the n-gram is already confident (entropy < 1.5 bits). On English prose this fires 10–30% of the time; on code or repeated content it fires far more. ts_zip has no equivalent — every token pays the full LLM cost.

### 8.8 Embedded deployment

The C/C++ port cross-compiles for **HarmonyOS arm64** (`libnacrith.a`, linkable into native NAPI modules called from ArkTS). With `GGML_METAL=ON` on macOS or `GGML_CUDA=ON` on Linux, the same source compiles to GPU-accelerated binaries. ts_zip ships only x86-64 Linux.

### Summary: where each wins

| Criterion | ts_zip | Nacrith |
|-----------|--------|---------|
| Single text file, x86-64 Linux | ✓ (works) | ✓ (better ratio) |
| Compression ratio | ~1.1 bpb | **~0.94 bpb** |
| Speed (single thread) | ✓ comparable | ✓ comparable |
| Speed (multi-GPU) | — | ✓ 6–7× |
| GPU acceleration | — | ✓ CUDA/Metal |
| Mobile / embedded | — | ✓ HarmonyOS arm64 |
| Open source | — | ✓ Apache 2.0 |
| Binary file handling | — | ✓ NC06 hybrid |
| Multi-encoding CJK | — | ✓ iconv auto-detect |

---

## 9. Bit-exactness contract

A lossless neural codec is only correct if the decoder produces **byte-identical** output from the encoder's bitstream. This requires every probability driving the arithmetic coder to be **reproducible across encoder and decoder**, on the same hardware *and across runs*. The non-obvious invariants we maintain:

| Invariant | Why it matters |
|-----------|----------------|
| All model updates use the **observed** token, never the predicted distribution | The decoder doesn't know the next token until it decodes it; updates must come *after* the symbol is fixed |
| `float64` throughout in mixing/adaptive | Some `float32` softmax kernels round inconsistently across CPU/GPU; `float64` is stable |
| `np.argmax` for tie-breaking | First-index-wins is deterministic; any randomized tie-break would diverge |
| Deterministic FIFO eviction in n-gram and LZP | Python `dict` insertion-order; C `slot_map_t` mirrors with a ring buffer |
| Same 64-bit rolling hash (multiplier 49157) in both implementations | If you ever port a file between Python and C, the n-gram state must match |
| `MIN_PROB = 1` floor on every CDF | Prevents zero-width intervals (decoder couldn't recover the symbol) |
| `gc.disable()` is *timing*, not state | Disabling GC doesn't change which objects exist, only when they get collected |
| LLM is **always** evaluated in `get_probs`, even when skipped | KV cache must stay in sync with what the decoder will compute |

The pytest suite (`tests/test_arithmetic.py`, `tests/test_model.py`) round-trips random inputs to verify these properties. The C/C++ port runs `nacrith-test` with the same idea: compress → decompress → `memcmp(original, restored)`.

---

## 10. Benchmark methodology

All numbers in `README.md` are produced by `cli.py benchmark <file>` (Python) or `nacrith-cli benchmark -m $MODEL <file>` (C/C++), which:

1. Reads the file as UTF-8 (or auto-detects via iconv for the C/C++ CLI).
2. Compresses with gzip -9 as the baseline.
3. Compresses with Nacrith using default flags (n-gram, adaptive, skip, no LZP unless `--lzp`).
4. Reports both sizes and the ratio of Nacrith / gzip.

The bits-per-byte numbers in the cross-system comparison table are computed as `8 * compressed_bytes / original_bytes`. For ts_zip and CMIX we cite published numbers on the same standard corpora (Canterbury for alice29, ASCII enwik8 for the 100 MB Wikipedia number).

The standard files used:
- `Nacrith-GPU/benchmark/sample_3k.txt`, `sample_50k.txt`, `sample_100k.txt` — natural English snippets
- `Nacrith-GPU/benchmark/alice29.txt`, `asyoulik.txt` — Canterbury Corpus
- `Nacrith-GPU/benchmark/English_Indices_of_Deprivation_2025_Technical_Report_plain_text.txt` — long-form technical English
- `nacrith-cpp/testfile/哈利波特1-7英文原版.txt` — long-form English novel
- `nacrith-cpp/testfile/明朝那些事儿.txt` — Chinese (validates iconv path)

Hardware reported: M1 Max (Metal) for nacrith-cpp; CUDA workstation for parallel Nacrith-GPU.

---

## Appendix: where to look first

| If you want to... | Start at |
|-------------------|----------|
| Understand the arithmetic coder | `Nacrith-GPU/arithmetic_coder.py` |
| Add a new secondary model | `Nacrith-GPU/compressor.py` — `_get_probs` and `_update_models` |
| Tune compression for a new domain | `Nacrith-GPU/cli.py` flags — start with `--skip-threshold`, `--temperature`, `--warmup` |
| Port to a new platform | `nacrith-cpp/CMakeLists.txt`, then `tools/nacrith-cli.cpp` |
| Verify bit-exactness | `Nacrith-GPU/tests/test_arithmetic.py`; `nacrith-cpp/test/test_main.cpp` |
| Reproduce the enwik8 number | `python Nacrith-GPU/cli.py benchmark enwik8` (download separately; not in this repo) |
