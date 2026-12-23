# ggml-kfd

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

Direct `/dev/kfd` GGML backend for **AMD Strix Halo (`gfx1151`)** — zero HIP, ROCm, or HSA runtime dependencies.

Compiles **219 freestanding GPU kernels** into `build/kfd_kernels.hsaco` (`0` VGPR spills, `0` UBSan traps) and exposes device **`KFD0`** to `llama.cpp` via dynamic backend loading.

## Quick Start

### Requirements

- Linux with `/dev/kfd` access (`render` / `video` group) on AMD Strix Halo (`gfx1151`)
- CMake >= 3.20, C++17 compiler, Python 3, AMDGPU `clang` + `lld` (`/opt/rocm/llvm/bin` or `PATH`)

### 1. Build `llama.cpp` (dynamic backend loading only)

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

This produces `build/libggml-kfd.so` and `build/kfd_kernels.hsaco` (keep them in the same directory).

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

Or copy both `build/libggml-kfd.so` and `build/kfd_kernels.hsaco` into `$HOME/llama.cpp/build/bin/` to auto-discover `KFD0` without setting `GGML_BACKEND_PATH`.

## Features

- **All GGUF quant types** (`F32`, `F16`, `BF16`, `F8_E4M3`, `Q4_0`–`Q8_0`, `Q2_K`–`Q6_K`, `IQ1`–`IQ4`, `MXFP4`, `NVFP4`, `Q1_0`, `Q2_0`, `TQ1_0`, `TQ2_0`, `PTQ1_0`), including quantized KV caches.
- **Vision & speculative decoding:** full GPU `--mmproj` support, plus batched `draft-mtp` and `draft-dflash2`.
- **Strix Halo optimizations:** 32 MiB MALL cache pinning, parameterized PM4 graph replay, exact 2-stage `lm_head` + 40-CU Top-K, and zero-overhead persistent autotuning (`tools/kfd_autotune.py`).
- **Verified:** `28,666/28,666` `test-backend-ops` (`GGML_KFD_DETERMINISTIC=1`), `0` UBSan traps, `0` ASan/LSan leaks, `36/36` `llama-quantize` formats tested on `KFD0`, `60k` needle recall `3/3`.

## Key Environment Variables

| Variable | Default | Effect |
| --- | --- | --- |
| `GGML_BACKEND_PATH` | *(unset)* | Path to `libggml-kfd.so` |
| `GGML_KFD_HSACO` | *sibling of `.so`* | Override path to `kfd_kernels.hsaco` |
| `GGML_KFD_AUTOTUNE` | *read-only load* | `1`: probe & save `~/.cache/ggml-kfd/autotune.json`; `0`: bypass |
| `GGML_KFD_DETERMINISTIC` | `0` | `1`: bit-exact deterministic paths (`104/104` `GATED_DELTA_NET`) |
| `GGML_KFD_LM_HEAD_2STAGE` | `1` | `0`: disable 2-stage `lm_head` screening |
| `GGML_KFD_TIMING` | `0` | `1`: print per-graph timing stats |

## Tests

```bash
./build/kfd-runtime-test build/kfd_kernels.hsaco
./build/kfd-custom-test build/kfd_kernels.hsaco
GGML_BACKEND_PATH="$PWD/build/libggml-kfd.so" \
  "$HOME/llama.cpp/build/bin/test-backend-ops" test -b KFD0
```

## License

Licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`, `LicenseRef-MITNC-1.0`)** — see [LICENSE](LICENSE).
