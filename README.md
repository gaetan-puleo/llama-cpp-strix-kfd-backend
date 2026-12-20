# ggml-kfd — Direct `/dev/kfd` GGML Backend for AMD Strix Halo (`gfx1151`)

`ggml-kfd` is a standalone, out-of-tree GGML dynamic backend (`GGML_BACKEND_API_VERSION` 3) for AMD Strix Halo (RDNA 3.5 / Radeon 8060S / `gfx1151`) that submits PM4 compute packets directly through `/dev/kfd` and `/dev/dri/renderD*` with **zero HIP, ROCm, or HSA runtime dependencies**.

All GPU kernels (838 kernels total) are generated as freestanding C by `kernels/generate.py` and compiled at build time with `clang -target amdgcn-amd-amdhsa -mcpu=gfx1151 -nostdlib` into a single ELF64 HSACO (`build/kfd_kernels.hsaco`) verified to have **0 VGPR spills** and **`private_segment_fixed_size == 0`** across every kernel.

## Highlights

- **Direct `/dev/kfd` PM4 runtime (`src/kfd_runtime.{h,cpp}`):** topology discovery, GTT/VRAM allocation, PM4 compute queue with cached shadow registers, `sfence`-ordered WC ring/doorbell submission, 128-byte cache-line-aligned kernel argument buffer, `_mm_pause()` low-latency fence wait, mid-graph ring flush, and zero-stall hardware GPU timestamping (`PKT3_RELEASE_MEM` `EV_BOTTOM_OF_PIPE_TS`).
- **Full GGML inference & training coverage (`src/ggml_kfd.cpp`, `kernels/generate.py`):** every inference and training op supported by `llama.cpp`'s CPU backend executes on the GPU with zero CPU compute fallback (only `MAP_CUSTOM1/2/3` and arbitrary host-callback `GGML_OP_CUSTOM` are rejected by `supports_op`).
- **Complete GGUF quantization matrix:** `F32`, `F16`, `BF16`, `F8_E4M3`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, `Q1_0`, `Q2_0`, `TQ1_0`, `TQ2_0`, `PTQ1_0`, plus GPU quantizers for quantized `CPY` and `SET_ROWS` (quantized KV caches).
- **Hazard-tracked barrier elision & 23 graph fusions:** fine-grained tensor-range read/write hazard tracking eliminates redundant compute barriers between independent ops; 23 multi-op graph fusions (`f1`–`f23`) collapse RMSNorm+Mul, SiLU/Sigmoid+Mul, MV+Add, dense/MoE Gate+Up+SwiGLU, MoE Down+Weighted-Sum, MoE Router Top-K, HyperConnection Pre/Down/Post+RMSNorm mega-fusions, Gated Delta Net, and Conv-State+SSM+SiLU into single launches.
- **RDNA 3.5 decode & prefill kernels:**
  - Single-token decode matvecs (`BF16`/`F16`/`Q8_0`/`Q4_K`/`F32`, 2-lanes/block `u32x4_u`, split-K, and MoE `r2` fused projections) reaching **237–246 GB/s** on large projections (~98–101% of LPDDR5X wire bandwidth).
  - Low-VGPR `br=4` GQA decode FlashAttention (`k_fa_decode256_g4_f16`, 98 VGPRs, 0 SGPR spills, `kv_rows` sparse attention & mask support) plus 2D parallel `k_fa_reduce`.
  - 4-pass 8-bit LDS radix select for `TOP_K` (`k_topk_radix_f32`, 9 VGPRs).
  - RDNA 3.5 `wmma_f32_16x16x16_{f16,bf16}_w32` GEMM, expert-grouped MoE GEMM, and FlashAttention prefill kernels with LRU-cached padded B packing.

## Verified Performance (AMD Strix Halo `gfx1151`, 128 GB LPDDR5X)

Measured with `llama-bench -ngl 99 -fa 1 -r 3` using `GGML_BACKEND_PATH=build/libggml-kfd.so`:

| Model | Size | `pp512` (t/s) | `pp2048` (t/s) | `tg128` (t/s) | `tg128 @ d8192` (t/s) | Wire Ceiling (`tg128`, 242 GB/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen4-35B-A3B-UD-Q8_K_XL` (hybrid GDN + sparse attn + 256-expert MoE + HyperConnections) | 58.00 GiB | 1,491.54 ± 4.32 | 1,464.56 ± 6.03 | **41.02 ± 0.00** | **39.75 ± 0.00** | 46.3 t/s (5.22 GB/tok, **88.6%** wire) |
| `Qwen3.5-0.8B-UD-Q8_K_XL` (hybrid GDN + dense attn) | 1.09 GiB | 13,375.39 ± 41.99 | 12,745.08 ± 57.16 | **171.51 ± 0.06** | **159.26 ± 0.13** | 206 t/s (1.17 GB/tok, **83.3%** wire) |

## Requirements

- Linux with `/dev/kfd` and an AMD Strix Halo (`gfx1151`) GPU;
- CMake >= 3.20, a C++17 compiler, Python 3, and an AMDGPU-capable `clang` + `lld` (`/opt/rocm/llvm/bin/clang` is detected automatically, or any `clang` supporting `amdgcn-amd-amdhsa` `gfx1151`);
- `llama.cpp` source tree matching `GGML_BACKEND_API_VERSION` of the plugin; optionally built `libggml*.so` libraries for the GGML integration tests.

## Build

Kernels are generated and compiled automatically during the CMake build (`build/kfd_kernels.c` → `build/kfd_kernels.hsaco`):

```bash
cmake -S . -B build \
  -DGGML_SOURCE_DIR="$HOME/llama.cpp"
cmake --build build -j
```

To also build the GGML integration tests against an existing `llama.cpp` build:

```bash
cmake -S . -B build \
  -DGGML_SOURCE_DIR="$HOME/llama.cpp" \
  -DGGML_LIBRARY_DIR="$HOME/llama.cpp/build/bin"
cmake --build build -j
```

`build/libggml-kfd.so` loads `kfd_kernels.hsaco` from the same directory as the shared library (or from `GGML_KFD_HSACO` if set).

## Usage with `llama.cpp`

```bash
# Benchmarks
GGML_BACKEND_PATH="$PWD/build/libggml-kfd.so" \
  llama-bench -m model.gguf -ngl 99 -fa 1 -p 512 -n 128

# Text generation
GGML_BACKEND_PATH="$PWD/build/libggml-kfd.so" \
  llama-completion -m model.gguf -dev KFD0 -ngl 99 -fa on -p "Hello"
```

The plugin exports `ggml_backend_init` and `ggml_backend_score` and registers device `KFD0` (`GGML_BACKEND_DEVICE_TYPE_IGPU`).

## Verification

```bash
# KFD runtime & custom kernel smoke tests
./build/kfd-runtime-test build/kfd_kernels.hsaco
./build/kfd-custom-test build/kfd_kernels.hsaco

# GGML backend & op-level tests (requires GGML_LIBRARY_DIR)
./build/test_ggml_kfd "$PWD/build/libggml-kfd.so"
./build/test_kfd_ops "$PWD/build/libggml-kfd.so"

# Full llama.cpp backend op verification suite
GGML_BACKEND_PATH="$PWD/build/libggml-kfd.so" \
  test-backend-ops support -b KFD0
GGML_BACKEND_PATH="$PWD/build/libggml-kfd.so" \
  test-backend-ops test -b KFD0
```

Validation status:
- **HSACO audit:** 838 kernels, 0 VGPR spills, `private_segment_fixed_size == 0`, LDS <= 64 KiB across all kernels.
- **`test-backend-ops test -b KFD0`:** **28,666 / 28,666 tests passed (100%)**, including all quant types, strided/permuted/broadcast views, `MUL_MAT_FUSION`, `FLASH_ATTN_EXT` (6,406/6,406), `CPY` (561/561), `SET_ROWS` (701/701), `CONV_2D`, `TOP_K`/`ARGSORT`, recurrent/SSM ops, and optimizer ops.
- **End-to-end greedy inference:** coherent greedy completions verified on `KFD0` for both `Qwen4-35B-A3B-UD-Q8_K_XL` (~41.0 t/s) and `Qwen3.5-0.8B-UD-Q8_K_XL` (~172.1 t/s).

## Memory Model

Strix Halo provides a large unified-memory GTT pool alongside a small dedicated VRAM carveout. `KfdRuntime::alloc()` allocates cached GTT by default (`uncached = false`); queue ring, fence, and pointer pages use uncached coherent GTT (`uncached = true`).

The KFD buffer type reports `is_host = true` because GTT buffers use standard GGML layouts and are directly host-accessible for weight loading and input staging. This is purely a memory-mapping capability, not a CPU compute fallback: every claimed graph node runs on the GPU compute queue. `open_stream()` invalidates read caches (`ACQUIRE_MEM`) at graph entry, intra-graph barriers emit `EV_CS_PARTIAL_FLUSH` + GL0/GL1/GLK invalidation (`AM_BARRIER_INV`), and `finish()` flushes/invalidates all GPU caches (`EV_CACHE_FLUSH_AND_INV_TS | RM_GCR_ALL`) before signaling the host fence.

## Supported GGML Operations

- **Metadata/no-op:** `NONE`, `RESHAPE`, `VIEW`, `PERMUTE`, `TRANSPOSE`
- **Copy/cast:** `DUP`, `CPY`, `CONT` (arbitrary strides/permutations, float/int/F8/quantized conversions, quantized destinations)
- **Elementwise & binary:** `ADD`, `SUB`, `MUL`, `DIV`, `SCALE`, `FILL`, `CLAMP`, `LEAKY_RELU`, `SQR`, `SQRT`, `LOG`, `SIN`, `COS`, all `UNARY` ops (including `XIELU`), all `GLU` ops (split & combined)
- **Normalization & positional encoding:** `RMS_NORM`, `NORM`, `GROUP_NORM`, `L2_NORM`, `RMS_NORM_BACK`, `ROPE` (NORMAL/NEOX/MRoPE/IMRoPE/VISION + YaRN), `ROPE_BACK`, `SOFT_MAX`, `SOFT_MAX_BACK`
- **Attention:** `FLASH_ATTN_EXT` (all KV cache types, GQA/MQA, MLA, masks, ALiBi, softcap, sinks, `kv_rows` sparse attention, indexed bias, WMMA prefill + low-VGPR `br=4` decode + 2D split-K reduce), `FLASH_ATTN_BACK`, `LIGHTNING_INDEXER`
- **Matrix multiply & MoE:** `MUL_MAT` (all 30 weight types, `F32`/`F16`/`BF16` activations, `scale_a`, Hadamard FWHT, WMMA prefill & bandwidth-saturated decode matvecs), `MUL_MAT_ID` (grouped WMMA prefill & fused decode), `ADD_ID`, `GET_ROWS`, `GET_ROWS_BACK`, `SET_ROWS`, `TOP_K`, `TOP_K_MASK`, `ARGSORT`, `ARGMAX`, `SUM`, `SUM_ROWS`, `MEAN`, `CUMSUM`, `COUNT_EQUAL`
- **Convolutions & pooling:** `CONV_2D`, `CONV_2D_DW`, `CONV_3D`, `CONV_TRANSPOSE_1D/2D`, `IM2COL`, `IM2COL_3D`, `IM2COL_BACK`, `COL2IM_1D`, `POOL_1D`, `POOL_2D`, `POOL_2D_BACK`
- **Recurrent, SSM & HyperConnections:** `SSM_CONV`, `SSM_SCAN`, `RWKV_WKV6`, `RWKV_WKV7`, `GATED_LINEAR_ATTN`, `GATED_DELTA_NET`, `DSV4_HC_COMB`, `DSV4_HC_PRE`, `DSV4_HC_POST`
- **Misc, training & internal custom ops:** `CONCAT`, `REPEAT`, `REPEAT_BACK`, `SILU_BACK`, `SIGMOID_BACK`, `DIAG`, `OUT_PROD`, `ACC`, `SET`, `TRI`, `SOLVE_TRI`, `PAD`, `PAD_REFLECT_1D`, `ROLL`, `ARANGE`, `TIMESTEP_EMBEDDING`, `UPSCALE`, `WIN_PART`, `WIN_UNPART`, `GET_REL_POS`, `ADD_REL_POS`, `SLEEP`, `CROSS_ENTROPY_LOSS`, `CROSS_ENTROPY_LOSS_BACK`, `OPT_STEP_ADAMW`, `OPT_STEP_SGD`, `ggml_internal_saxpy`, `ggml_internal_top_k_rows`

## Environment Variables & Profiling

| Variable | Effect |
| --- | --- |
| `GGML_KFD_HSACO=<path>` | Override path to `kfd_kernels.hsaco` |
| `GGML_KFD_CONFIG=<path>` | Load `key=value` tuning config (`elem`, `matmul`, `bench_warmup`, `bench_iters`) |
| `GGML_KFD_ELEM=auto\|scalar\|v4` | Select elementwise kernel variant |
| `GGML_KFD_MATMUL=auto\|lane0\|wave32` | Select legacy `k_mul_mat_f32` benchmark variant |
| `GGML_KFD_TS=<graph_idx>` | Record zero-stall 100 MHz GPU hardware timestamps (`EV_BOTTOM_OF_PIPE_TS`) for graph `<graph_idx>` and print per-kernel breakdown |
| `GGML_KFD_TIMING=1` | Print per-graph wall-clock timing & barrier/fusion statistics |
| `GGML_KFD_TRACE=1` | Trace each KFD-assigned graph node |
| `GGML_KFD_STRICT_BARRIER=1` | Force a compute barrier before every kernel launch (debug) |
| `GGML_KFD_NO_WMMA=1` | Disable WMMA GEMM / MoE / FA prefill paths (debug/A-B) |

## Current Limitations

- `GGML_OP_MAP_CUSTOM1/2/3` and `GGML_OP_CUSTOM` with arbitrary host function pointers cannot run on the GPU and are rejected by `supports_op`.
- PM4 commands are emitted to the ring per graph compute (no persistent indirect-buffer graph caching yet).
- No host-pinned buffer type, host-pointer import, or cross-stream events/async copies.
