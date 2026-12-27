# ggml-kfd

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Direct `/dev/kfd` GGML backend for **AMD Strix Halo (`gfx1151`)** — no HIP, ROCm, or HSA runtime dependencies.

Compiles freestanding GPU kernels into `build/kfd_kernels.hsaco` (`0` VGPR spills, `0` UBSan traps) and exposes device **`KFD0`** to `llama.cpp` via dynamic backend loading.

## Quick Start

### Requirements

- Linux with `/dev/kfd` access (`render` / `video` group) on AMD Strix Halo (`gfx1151`)
- CMake >= 3.20, C++17 compiler, Python 3, AMDGPU `clang` + `lld` (`/opt/rocm/llvm/bin` or `PATH`)

### 1. Build `llama.cpp` (dynamic backend loading)

```bash
cd "$HOME/llama.cpp"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=OFF
cmake --build build -j --target llama-server llama-cli llama-bench
```

### 2. Build `ggml-kfd`

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_SOURCE_DIR="$HOME/llama.cpp"
cmake --build build -j
```

Produces `build/libggml-kfd.so` and `build/kfd_kernels.hsaco` (keep them in the same directory).

### 3. Run

```bash
export GGML_BACKEND_PATH="$PWD/build/libggml-kfd.so"

# Server
"$HOME/llama.cpp/build/bin/llama-server" \
  -m model.gguf -dev KFD0 -ngl 99 -fa on -c 32768 -b 2048 -ub 2048

# CLI / Bench
"$HOME/llama.cpp/build/bin/llama-cli" -m model.gguf -dev KFD0 -ngl 99 -fa on -p "Hello"
"$HOME/llama.cpp/build/bin/llama-bench" -m model.gguf -ngl 99 -fa 1 -p 512 -n 128 -r 3
```

Copying `build/libggml-kfd.so` and `build/kfd_kernels.hsaco` into `$HOME/llama.cpp/build/bin/` enables auto-discovery without setting `GGML_BACKEND_PATH`.

## Features

- **All GGUF quant types:** `F32`, `F16`, `BF16`, `F8_E4M3`, `Q4_0`–`Q8_0`, `Q2_K`–`Q6_K`, `IQ1`–`IQ4`, `MXFP4`, `NVFP4`, `Q1_0`, `Q2_0`, `TQ1_0`, `TQ2_0`, `PTQ1_0`, including quantized KV caches.
- **`kfd-v2` dynamic specialization (this branch):** model-agnostic templates covering 30/30 decoders (`gemv`, `gemv_swiglu`, `moe_fused`, `gemm_wmma`), typed cache roles (`MALL_PIN` `aux=2`, `STREAM_DLC` `aux=4`, `STREAM_COLD` `aux=6`), offline GPU shape scanner (`kernels/scanner.py` + `kfd_scan_runner`), and an in-process 2-phase PM4-replay autotuner.
- **Vision & speculative decoding:** GPU `--mmproj`, batched `draft-mtp`, and `draft-dflash`.
- **Verified on `strix-02` (`gfx1151`, `EXACT MATCH` SHA-256, no manual flags):**
  - `Qwen4-35B-A3B-UD-IQ4_XS`: `pp512 = 2,582.95 t/s` (`1.87x` HIP, `1.65x` Vulkan), `tg128 = 84.17 t/s` (`1.64x` HIP, `1.38x` Vulkan, `1.19x` legacy)
  - `Qwen4-35B-A3B-UD-Q4_K_XL`: `pp512 = 2,519.4 t/s` (`1.83x` HIP, `1.66x` Vulkan), `tg128 = 75.10 t/s` (`1.60x` HIP, `1.35x` Vulkan, `1.15x` legacy)
  - `Qwen4-35B-A3B-UD-Q8_K_XL`: `tg128 = 56.30 t/s` (`1.25x` legacy; `~232 GB/s` DRAM, `~286 GB/s` logical with `zip3c`)
  - `Qwen3.5-0.8B` (`10/10` swept with `STREAM_DLC`): `Q1_0` `536.39`, `TQ2_0` `503.24`, `Q2_0` `478.14`, `Q4_0` `390.48`, `IQ4_NL` `378.82`, `IQ4_XS` `378.78`, `Q4_K_M` `367.54`, `Q5_K_M` `340.13`, `Q6_K` `315.37`, `Q8_0` `268.62 t/s`

## Documentation

- [docs/kfd-v2-architecture.md](docs/kfd-v2-architecture.md) — module layout, memory contract, autotuner pipeline, benchmarks, and reverted experiments.
- [docs/strix-halo-memory-map.md](docs/strix-halo-memory-map.md) — measured `gfx1151` + Zen 5 memory hierarchy, DRAM ceiling, and 4 KB stride aliasing.

## Key Environment Variables

| Variable | Default | Effect |
| --- | --- | --- |
| `GGML_BACKEND_PATH` | *(unset)* | Path to `libggml-kfd.so` |
| `GGML_KFD_HSACO` | *sibling of `.so`* | Override path to `kfd_kernels.hsaco` |
| `GGML_KFD_V2_DISPATCH` | `0` | `1`: enable `kfd-v2` GEMV/SwiGLU/MoE dispatch |
| `GGML_KFD_V2_WINNERS` | *(unset)* | Path to scanned `winners_*.tsv` overlay manifest |
| `GGML_KFD_V2_AUTOTUNE` | `0` | `1`: in-process 2-phase PM4-replay autotuner (cached in `.best_cfg`) |
| `GGML_KFD_V2_ELEM` | `0` | `1`: enable `kfd-v2` 1-pass `RMSNorm+Mul` overlay |
| `GGML_KFD_V2_PROF` | `0` | `1`: hardware timestamp profiler per `k2s_*` launch |
| `GGML_KFD_V2_DUMP_SPEC` | *(unset)* | Dump real `(N, n_used, calls, total_bytes)` spec JSON |
| `GGML_KFD_AUTOTUNE` | *read-only load* | `1`: legacy probe & save `~/.cache/ggml-kfd/autotune.json`; `0`: bypass |
| `GGML_KFD_DETERMINISTIC` | `0` | `1`: bit-exact deterministic paths |
| `GGML_KFD_LM_HEAD_2STAGE` | `0` | `1`: 2-stage `lm_head` screening |
| `GGML_KFD_TIMING` | `0` | `1`: print per-graph timing stats |

## Tests

```bash
python3 tests/test_v2_compiler.py
./build/kfd-runtime-test build/kfd_kernels.hsaco
./build/kfd-custom-test build/kfd_kernels.hsaco
GGML_BACKEND_PATH="$PWD/build/libggml-kfd.so" \
  "$HOME/llama.cpp/build/bin/test-backend-ops" test -b KFD0
```

## License

Licensed under the **MIT License** (`SPDX: MIT`) — see [LICENSE](LICENSE).
