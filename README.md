# ggml-kfd — Direct `/dev/kfd` GGML Backend for AMD Strix Halo (`gfx1151`)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

`ggml-kfd` is a standalone, out-of-tree GGML dynamic backend (`GGML_BACKEND_API_VERSION` 3) for AMD Strix Halo (RDNA 3.5 / Radeon 8060S / `gfx1151`, 40 CUs, 32 MiB MALL Infinity Cache, 242 GB/s LPDDR5X) that submits PM4 compute packets directly through `/dev/kfd` and `/dev/dri/renderD*` with **zero HIP, ROCm, or HSA runtime dependencies**.

All GPU kernels (**219 unique kernels**, down from ~2,000) are generated as freestanding C by `kernels/generate.py` and compiled at build time with `clang -target amdgcn-amd-amdhsa -mcpu=gfx1151 -nostdlib` into a single ELF64 HSACO (`build/kfd_kernels.hsaco`, ~5.1 MB) verified to have **0 VGPR spills**, **0 VGPR occupancy cliffs**, and **`private_segment_fixed_size == 0`** across every kernel.

## Highlights

- **Direct `/dev/kfd` PM4 runtime (`src/kfd_runtime.{h,cpp}`):** topology discovery, GTT/VRAM allocation, PM4 compute queue with cached shadow registers, parameterized indirect-buffer graph replay (`kfd_graph.cpp`), `sfence`-ordered WC ring/doorbell submission, 128-byte cache-line-aligned kernel argument buffer, `_mm_pause()` low-latency fence wait, and zero-stall hardware GPU timestamping (`PKT3_RELEASE_MEM` `EV_BOTTOM_OF_PIPE_TS`).
- **6-module parallel C++ host architecture (`src/`):** `kfd_internal.h`, `ggml_kfd.cpp`, `kfd_gemm.cpp`, `kfd_moe.cpp`, `kfd_fa.cpp`, `kfd_elem.cpp`, `kfd_graph.cpp` (`~2s` incremental rebuild, `-Wall -Wextra -Werror` clean, 0 UBSan traps).
- **100% GGUF quantization matrix (~30 quant types):** `F32`, `F16`, `BF16`, `F8_E4M3`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, `Q1_0`, `Q2_0`, `TQ1_0`, `TQ2_0`, `PTQ1_0`, plus GPU quantizers for quantized `CPY` and `SET_ROWS` (quantized KV caches).
- **Zero-extra-RAM hybrid AoSoA layouts:** in-place iso-size `R=16` (`Panel16`) AoSoA for `Q4_K/Q5_K/Q6_K/Q5_1/Q8_0/Q4_0` (wave-uniform SGPR tile bases in `k_wmma_128x256_*`), `R=4` AoSoA for `MXFP4`, and AoS for Dense `Q8_0`.
- **3-Tier 32 MiB MALL Infinity Cache planner:** caps total pinned working set at `26 MiB / 32 MiB` (Tier 1 GDN recurrent states, Tier 2 per-layer KV slices, Tier 3 hot weights on non-GDN models) with `slc=1` streaming bypass on large weights so they never evict hot KV/GDN/activations.
- **Two-Stage 2-bit `lm_head` + 40-CU Parallel Exact Radix Top-K (enabled by default):** `R=4` rows/warp 2-bit screen (`k_lmhead_2bit_screen`, `211 GB/s`) → 40-CU parallel exact radix Top-512 (`k_topk_40cu_{hist,emit,finish}`) → exact `BF16/Q8_0/Q6_K/Q4_K` rescore (`k_lmhead_exact_rescore`). Verified **100% bit-for-bit `EXACT_MATCH`** across 124/124 non-greedy runs (`15,872/15,872` tokens) and opt-out via `GGML_KFD_LM_HEAD_2STAGE=0`.
- **Multimodal Vision (`--mmproj`) & Speculative Decoding (`draft-mtp`, `draft-dflash2`):** Full GPU support for `CONV_2D`, `IM2COL`, `POOL_2D`, `UPSCALE`, `NORM`, `M-ROPE`/`VISION-ROPE`, and bidirectional FlashAttention (`--mmproj` verified on `Qwen4-35B-A3B` with single/multi-image & arbitrary aspect ratios). Batched `M = 2..16` speculative decode hits **`90.2 t/s`** (`draft-mtp` prose) and **`118.4–129.2 t/s`** (`DFlash2 Q8_0` math) on `Qwen4-35B-A3B-UD-Q4_K_XL`.
- **RDNA 3.5 decode, prefill, attention & sparse-indexer kernels:** `v_fma_mix_f32` `MXFP4`, SWAR `IQ3_S`/`IQ2`, zero-`ds_bpermute` DPP+`v_permlanex16` warp reductions, 0-bank-conflict XOR-swizzled WMMA & FlashAttention (`GQA` shared-KV + CU-aligned split-KV), `k_mm_smallk_f32` for HyperConnections, and native `F16` `k_lightning_indexer`.

## Verified Performance (AMD Strix Halo `gfx1151`, 128 GB LPDDR5X)

Measured with `llama-bench -ngl 99 -fa 1 -r 3` using `GGML_BACKEND_PATH=build/libggml-kfd.so` (default settings, no extra env vars):

| Model | Size | `pp512` (`d=0`) | `tg128` (`d=0`) | `tg128` (`d=4096`) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **`GPT-OSS 20B MXFP4`** | 11.6 GiB | `3,925.3 t/s` | **`96.43 t/s`** | **`91.99 t/s`** | `BF16` 201k vocab (`+17.8%` vs exact `lm_head`) |
| **`Gemma4-26B-A4B-UD-Q4_K_XL`** | 17.0 GiB | `3,328.1 t/s` | **`72.13 t/s`** | **`66.91 t/s`** | `Q8_0` 262k vocab (`+16.2%` vs exact `lm_head`) |
| **`Qwen4-35B-A3B-UD-Q4_K_XL`** | 22.0 GiB | `2,415.6 t/s` | **`69.02 t/s`** | **`64.92 t/s`** | Hybrid GDN + 256E MoE (`+8.8%`) |
| **`Qwen4-35B-A3B-UD-Q8_K_XL`** | 39.0 GiB | `2,286.0 t/s` | **`47.81 t/s`** | **`46.14 t/s`** | Hybrid GDN + 256E MoE (`+7.6%`) |
| **`NemoChonk-Nano-95B-A7B-UD-Q4_K_XL`** | 50.0 GiB | `1,091.5 t/s` *(pp2048: `1,320`)* | **`43.33 t/s`** | **`41.28 t/s`** | 95B GDP + HC + MQA sparse indexer (`pp512@d4096: 1,058.4`) |
| **`LFM2.5-8B-A1B-UD-IQ3_S`** | 3.8 GiB | `7,294.2 t/s` | **`230.48 t/s`** | **`222.18 t/s`** | ShortConv + `IQ3_S` MoE (`+11.2%`) |
| **`Mamba2-2.7B-Q8_0`** | 2.8 GiB | `3,656.6 t/s` | **`70.25 t/s`** | **`70.28 t/s`** | Pure SSM with non-temporal state writeback |

Speculative decoding (`Qwen4-35B-A3B-UD-Q4_K_XL`, `-fa on -c 4096`): **`draft-mtp`** Prose **`90.2 t/s`** (`70.7 t/s` at 8k context), **`DFlash2 Q8_0`** Math **`118.4–129.2 t/s`**. Real-world `llama-cli` smoke: **`GPT-OSS 20B`** `91.9 t/s`, **`LFM2.5 8B`** `209.5 t/s`, and **`Qwen4-35B + mmproj-F16`** vision verified end-to-end on `KFD0`.

## Requirements

- Linux with `/dev/kfd` and an AMD Strix Halo (`gfx1151`) GPU (user must be in the `render` / `video` group with read/write access to `/dev/kfd` and `/dev/dri/renderD*`);
- CMake >= 3.20, a C++17 compiler, Python 3, and an AMDGPU-capable `clang` + `lld` (`/opt/rocm/llvm/bin/clang` is detected automatically, or any system `clang` supporting `amdgcn-amd-amdhsa` `gfx1151`);
- A `llama.cpp` source tree built with dynamic backend loading enabled (`-DGGML_BACKEND_DL=ON`).

## Step 1: Build `llama.cpp` with Dynamic Backend Support

`llama.cpp` does **not** need ROCm, HIP, or Vulkan enabled — only dynamic backend loading (`GGML_BACKEND_DL=ON`) so it can load `libggml-kfd.so` at runtime:

```bash
cd "$HOME/llama.cpp"
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_BACKEND_DL=ON \
  -DGGML_CPU_ALL_VARIANTS=OFF
cmake --build build -j --target llama-server llama-cli llama-completion llama-bench
```

*(Optional, for running the full 28,666-test backend verification suite:)*

```bash
cmake --build build -j --target test-backend-ops
```

## Step 2: Build `ggml-kfd`

Kernels are generated and compiled automatically in parallel shards during the CMake build (`kernels/generate.py` → `build/kfd_kernels.hsaco` + `build/libggml-kfd.so`):

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_SOURCE_DIR="$HOME/llama.cpp"
cmake --build build -j
```

To also build the GGML integration unit tests (`test_ggml_kfd`, `test_kfd_ops`):

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_SOURCE_DIR="$HOME/llama.cpp" \
  -DGGML_LIBRARY_DIR="$HOME/llama.cpp/build/bin"
cmake --build build -j
```

> **Important:** `libggml-kfd.so` loads `kfd_kernels.hsaco` from the **same directory** as `libggml-kfd.so` by default (or from `GGML_KFD_HSACO` if explicitly set). Always keep both files together if you copy or install them.

## Step 3: Using `ggml-kfd` with `llama.cpp`

`libggml-kfd.so` exports `ggml_backend_init` and `ggml_backend_score` and registers device **`KFD0`** (`GGML_BACKEND_DEVICE_TYPE_IGPU`). There are two ways to load it into `llama.cpp`:

### Option A — Point `GGML_BACKEND_PATH` directly to `build/libggml-kfd.so` (recommended for dev)

```bash
export GGML_BACKEND_PATH="/path/to/kfd-backend/build/libggml-kfd.so"

# 1. Verify KFD0 is discovered
"$HOME/llama.cpp/build/bin/llama-cli" --list-devices
# Expected output includes:
#   KFD0: AMD Radeon 8060S Graphics (gfx1151) (...)

# 2. Run llama-server (OpenAI-compatible API)
"$HOME/llama.cpp/build/bin/llama-server" \
  -m /path/to/model.gguf \
  -dev KFD0 -ngl 99 -fa on -c 32768 \
  -b 2048 -ub 2048 \
  --host 0.0.0.0 --port 8080

# 3. Run llama-completion
"$HOME/llama.cpp/build/bin/llama-completion" \
  -m /path/to/model.gguf \
  -dev KFD0 -ngl 99 -fa on -c 4096 \
  -p "Explain how GPU caches work." -n 256

# 4. Run llama-bench
"$HOME/llama.cpp/build/bin/llama-bench" \
  -m /path/to/model.gguf \
  -ngl 99 -fa 1 -p 512 -n 128 -r 3
```

### Option B — Drop-in Install (zero env vars needed)

Copy **both** `libggml-kfd.so` and `kfd_kernels.hsaco` into `llama.cpp`'s binary directory so `llama-server` / `llama-cli` / `llama-bench` auto-discover `KFD0` automatically:

```bash
cp build/libggml-kfd.so build/kfd_kernels.hsaco "$HOME/llama.cpp/build/bin/"
```

Then run `llama-server -m model.gguf -dev KFD0 -ngl 99 -fa on ...` with no `GGML_BACKEND_PATH` needed.

### Recommended `llama.cpp` Flags for Strix Halo (`gfx1151`)

- **`-dev KFD0 -ngl 99`**: offloads all layers to `KFD0` (ensuring `llama.cpp` does not pick another backend if Vulkan/ROCm is also installed).
- **`-fa on`** (`-fa 1` in `llama-bench`): enables our 0-bank-conflict WMMA & GQA Shared-KV FlashAttention kernels.
- **`-b 2048 -ub 2048`**: recommended for large MoE models (e.g., `NemoChonk-Nano-95B`, `Qwen4-35B`) during long prompt prefill so routed expert weights are amortized across 2,048 tokens instead of 512.
- **Linux kernel tuning (optional, system-level):** booting with `amd_iommu=off transparent_hugepage=madvise` reduces UMA page-walk and `khugepaged` overhead on Strix Halo.

## Verification

```bash
# KFD runtime & custom kernel smoke tests
./build/kfd-runtime-test build/kfd_kernels.hsaco
./build/kfd-custom-test build/kfd_kernels.hsaco

# GGML backend & op-level tests (requires GGML_LIBRARY_DIR)
./build/test_ggml_kfd "$PWD/build/libggml-kfd.so"
./build/test_kfd_ops "$PWD/build/libggml-kfd.so"

# Full llama.cpp backend op verification suite (28,666 tests)
GGML_BACKEND_PATH="$PWD/build/libggml-kfd.so" \
  "$HOME/llama.cpp/build/bin/test-backend-ops" support -b KFD0
GGML_BACKEND_PATH="$PWD/build/libggml-kfd.so" \
  "$HOME/llama.cpp/build/bin/test-backend-ops" test -b KFD0
```

Validation status:
- **HSACO audit:** 219 unique kernels, 0 VGPR spills, 0 occupancy cliffs, `private_segment_fixed_size == 0`, LDS <= 64 KiB across all kernels.
- **`test-backend-ops test -b KFD0`:** **28,666 / 28,666** under `GGML_KFD_DETERMINISTIC=1` (all `104/104` `GATED_DELTA_NET` cases exact; default mode uses fast FP16-WMMA chunked `c64` GDN on `nt >= 128`), and **0 UBSan traps** across all 28,666 tests (`-fsanitize=undefined -fsanitize-trap=undefined`, `25,231` `ud2` traps), including `MUL_MAT` (3,188/3,188), `MUL_MAT_ID` (1,758/1,758), `FLASH_ATTN_EXT` (6,406/6,406), `CONV_2D` (2,077/2,077), `ROPE` (734/734), `RMS_NORM_MUL_ROPE` (448/448), `TOP_K` (534/534), `CPY`, `SET_ROWS`, `POOL_2D`, `UPSCALE`, recurrent/SSM ops, and optimizer ops.
- **VRAM / GTT lifecycle:** `+0.0 MiB` VRAM leak across 25-request concurrent multi-turn/tool/vision soak and refcounted `std::shared_ptr<KfdRegistry>` teardown on `dlclose`/exit.

## Memory Model

Strix Halo provides a large unified-memory GTT pool alongside a small dedicated VRAM carveout. `KfdRuntime::alloc()` allocates cached GTT by default (`uncached = false`); queue ring, fence, and pointer pages use uncached coherent GTT (`uncached = true`).

The KFD buffer type reports `is_host = true` because GTT buffers use standard GGML layouts and are directly host-accessible for weight loading and input staging. This is purely a memory-mapping capability, not a CPU compute fallback: every claimed graph node runs on the GPU compute queue. `open_stream()` invalidates read caches (`ACQUIRE_MEM`) at graph entry, intra-graph barriers emit `EV_CS_PARTIAL_FLUSH` + GL0/GL1/GLK invalidation (`AM_BARRIER_INV`), and `finish()` flushes/invalidates all GPU caches (`EV_CACHE_FLUSH_AND_INV_TS | RM_GCR_ALL`) before signaling the host fence.

## Environment Variables & Tuning

| Variable | Default | Effect |
| --- | --- | --- |
| `GGML_BACKEND_PATH=<path>` | *(unset)* | Path to `libggml-kfd.so` (used by `llama.cpp` dynamic loader) |
| `GGML_KFD_HSACO=<path>` | *sibling of `.so`* | Override path to `kfd_kernels.hsaco` |
| `GGML_KFD_LM_HEAD_2STAGE=0\|off` | **enabled (`1`)** | Disable Two-Stage 2-bit `lm_head` + 40-CU Top-K (use full exact `lm_head`) |
| `GGML_KFD_LM_HEAD_TOPK=<n>` | `512` | Candidate shortlist size for Two-Stage `lm_head` (`64`–`1536`) |
| `GGML_KFD_DETERMINISTIC=1` | `0` | Disable atomic-fadd MoE down WMMA prefill & FP16-WMMA chunked GDN (`104/104` exact `GATED_DELTA_NET`) for bit-exact determinism |
| `GGML_KFD_NO_PARAM_REPLAY=1` | `0` | Disable parameterized PM4 graph replay (debug/A-B) |
| `GGML_KFD_NO_WMMA=1` | `0` | Disable WMMA GEMM / MoE / FA prefill paths (debug/A-B) |
| `GGML_KFD_NO_NT=1` | `0` | Disable `slc=1` MALL streaming bypass hints |
| `GGML_KFD_MALL_BUDGET_MB=<n>` | `20` | MALL pinning budget in MiB (`0`–`32`) |
| `GGML_KFD_TS=<graph_idx>` | *(unset)* | Record zero-stall 100 MHz GPU hardware timestamps (`EV_BOTTOM_OF_PIPE_TS`) for graph `<graph_idx>` |
| `GGML_KFD_TIMING=1` | `0` | Print per-graph wall-clock timing & barrier/fusion statistics |
| `GGML_KFD_STRICT_BARRIER=1` | `0` | Force a compute barrier before every kernel launch (debug) |
| `GGML_KFD_AUTOTUNE=1\|0` | *read-only load* | `1`: live GPU hardware-timestamp probing on cache misses + save; `0`: bypass cache |
| `GGML_KFD_AUTOTUNE_CACHE=<path>` | `~/.cache/ggml-kfd/autotune.json` | Override persistent runtime GPU autotune cache path |

## Runtime GPU Autotuning

`ggml-kfd` includes a zero-overhead persistent GPU hardware-timestamp autotuner (`src/kfd_autotune.h`) and an optional end-to-end model tuner CLI (`tools/kfd_autotune.py`):

```bash
# 1. Populate ~/.cache/ggml-kfd/autotune.json for a model's exact shapes (one-time warmup)
GGML_KFD_AUTOTUNE=1 ./build/bin/llama-bench -m model.gguf -ngl 99 -fa 1 -p 16,512 -n 32 -r 1

# 2. Normal inference automatically loads ~/.cache/ggml-kfd/autotune.json (<1 ms, 0% overhead)
./build/bin/llama-bench -m model.gguf -ngl 99 -fa 1

# 3. Full automated sweep (runtime autotune warmup + -ub + KFD toggles + optional speculative depth)
python3 tools/kfd_autotune.py --model model.gguf --llama-bench ./build/bin/llama-bench
```

Set `GGML_KFD_AUTOTUNE=0` or `GGML_KFD_DETERMINISTIC=1` to bypass the cache and use built-in defaults.

## Current Limitations

- `GGML_OP_MAP_CUSTOM1/2/3` and `GGML_OP_CUSTOM` with arbitrary host function pointers cannot run on the GPU and are rejected by `supports_op`.
- No host-pinned buffer type, host-pointer import, or cross-stream events/async copies.

## License

This project is licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`, `LicenseRef-MITNC-1.0`)** — see [LICENSE](LICENSE) for full terms.
