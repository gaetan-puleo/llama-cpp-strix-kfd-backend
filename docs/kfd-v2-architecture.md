# `kfd-v2` Architecture (`gfx1151` / Strix Halo)

`kfd-v2` is a model-agnostic, direct `/dev/kfd` kernel specialization layer for AMD Strix Halo (`gfx1151`). Source templates carry no `if fmt ==` branches, no model-specific logic, and no hardcoded per-shape recipes. Specialization is driven by hardware profiling, offline shape scanning, and an in-process whole-graph autotuner.

No `llama.cpp` source patches are required. Integration uses `ggml_backend`'s `graph_optimize` hook and minimal dispatch points in `src/`.

---

## Core Modules

| Path | Responsibility |
| --- | --- |
| `src/kfd_hw_profile.h` | Measured `gfx1151` capacities, bandwidths, latencies, 4 KB / 8 KB stride-aliasing detector, `safe_row_stride`, and FNV-1a `fingerprint()` for cache invalidation. |
| `kernels/mem_contract.h` | Typed memory roles (`NORMAL`, `MALL_PIN`, `STREAM_DLC`, `STREAM_COLD`, `L0V_RO`, `LDS_COOP`) with `_Static_assert` guards forbidding DLC bits (`aux=4/6`) on `MALL_PIN`, `L0V > 32 KiB/CU`, and `LDS > 64 KiB/CU`. |
| `src/kfd_planner.{h,cpp}` | Graph-level `ResidencyPlanner` (knapsack within the 30 MiB MALL / 24 MiB KV budgets; assigns `PAD_STRIDE` for aliased weights). |
| `src/kfd_layout.{h,cpp}` | Optional `KFD_REPACK` row-stride padding (`pack_rows_padded` / `unpack_rows_padded`) and layout registry. |
| `src/kfd_model_spec.{h,cpp}` | Deduplicated per-model kernel specification (`KfdKernelSpec`), deterministic `model_key`, and JSON export. |
| `src/kfd_autotune_v2.h` | Persistent autotuner helper (median-of-N, 2% hysteresis, invalidation on `hw_fingerprint` or `model_key` mismatch). |
| `src/kfd_probe.{h,cpp}` | Live GPU auto-probe with DPM clock warmup (`MALL aux=2 vs aux=6`, DRAM ceiling, `4096 B vs 4352 B` stride aliasing). |
| `kernels/compiler.py` | Static source contract audit, AMDGPU `clang` compilation, `llvm-readelf` safety gate (`vsp=0, priv=0, ssp=0, lds<=64 KiB`), atomic SHA-256 disk cache. |
| `kernels/quant_decoders.py` | 30 GGUF decoders (`f32`, `f16`, `bf16`, `f8_e4m3`, `q8_0`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `iq4_nl`, `mxfp4`, `q4_k`, `q5_k`, `q6_k`, `iq4_xs`, `q2_k`, `q3_k`, `tq2_0`, `tq1_0`, `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq3_xxs`, `iq3_s`, `iq1_s`, `iq1_m`, `nvfp4`, `q1_0`, `q2_0`, `ptq1_0`) instantiated at compile time for `aux0/aux2/aux4/aux6`. |
| `kernels/templates/gemv.py` | Single-loop `M=1` GEMV template parameterized by `(quant_fmt, mem_role, K, row_stride_b, tile, unroll, rpw, coop)` with fused `add_p` residual epilogue, DPP wave reduction, and zero-LDS sub-wave packing (`rpw` in `{2, 4}`). |
| `kernels/templates/gemv_swiglu.py` | Fused `gate + up + SiLU` `M=1` template (zero-LDS 4 rows/WG for `w=1`). |
| `kernels/templates/moe_fused.py` | Fused MoE `M=1` templates (`moe_glu_m1`, single-reduce `moe_down_wsum_m1`) compatible with all 30 decoders. |
| `kernels/templates/moe_gemv.py` | General `MUL_MAT_ID` template covering all 30 decoders. |
| `kernels/templates/gemm_wmma.py` | `emit_gemm_multi_m` (`M` in `{2, 4, 8}` batched GEMV for speculative verification, single weight read per row) and `emit_wmma_f16_tile` (16x16x16 `gfx1151` WMMA tile). |
| `kernels/templates/decode_ops.py` | 1-pass register-cached `RMSNorm+Mul` (`k2_rms_norm_mul_1024`, `k2_rms_norm_mul_w8`). |
| `kernels/templates/{fa,elem,moe_bf16}.py` | Parametric FlashAttention, elementwise, and BF16 MoE templates. |
| `kernels/scanner.py` | Compiles candidate grids across `waves={1,2,4,8}`, `unroll/rpw/coop`, and `role={MALL_PIN, STREAM_DLC, STREAM_COLD}` on `>= 128 MiB` DRAM-sized probes. |
| `src/kfd_scan_runner.cpp` | Live GPU scanner with DPM warmup, parity check, and TSV winner export. |
| `src/kfd_v2_bridge.{h,cpp}` | `graph_optimize` integration, zero-alloc O(1) dispatch (`KernelHandle` keyed by `(fmt_id, K, S)`), `GGML_KFD_V2_PROF=1` timestamp profiler, `GGML_KFD_V2_DUMP_SPEC`, and in-process 2-phase PM4-replay autotuner. |

---

## Memory Contract (`gfx1151`)

Confirmed with `llvm-objdump` on `gfx1151`:

| `aux` | ISA Modifier | Role Macro | Observed Behavior |
| ---: | --- | --- | --- |
| `0` | *(none)* | `KFD_ROLE_NORMAL` | Default GL1 + GL2 + MALL policy. |
| `2` | `slc` | `KFD_ROLE_MALL_PIN` | Best for reused working sets `<= 30 MiB` (`1,142.9 GB/s` at 15 MiB). |
| `4` | `dlc` | `KFD_ROLE_STREAM_DLC` | Bypasses GL1 while keeping `slc=0` for GL2/MALL coalescing. Fastest on `>> 32 MiB` streaming weights and 35B MoE graphs. |
| `6` | `slc dlc` | `KFD_ROLE_STREAM_COLD` | Bypasses both GL1 and MALL. |

`KFD_ASSERT_MALL_AUX_SAFE` forbids `aux=4` and `aux=6` on `KFD_ROLE_MALL_PIN` (`-4.6x` to `-5.2x` on 15 MiB MALL microbenchmarks).

Because cache behavior is coupled to the full decode graph (e.g., GDN state reuse, quant header coalescing, and MoE working sets), `aux` selection is never hardcoded per format. The scanner compiles candidates for all three roles (`MALL_PIN`, `STREAM_DLC`, `STREAM_COLD`) and the in-process autotuner chooses the winner on live decode graphs.

---

## Specialization & Autotune Pipeline

1. **Graph inspection (`GGML_KFD_V2_DUMP_SPEC` or `model_compiler.py`):** collects deduplicated `(op, quant_fmt, K, row_stride_b)` specs and runs `ResidencyPlanner`.
2. **Offline GPU scan (`kernels/scanner.py` + `kfd_scan_runner`):** compiles one `.hsaco` overlay containing only candidates that pass `vsp=0, priv=0, ssp=0, lds<=64 KiB`, benchmarks them on `>= 128 MiB` probes (with 10-pass DPM warmup and parity verification), and emits `winners_*.tsv`.
3. **In-process 2-phase autotuner (`GGML_KFD_V2_AUTOTUNE=1`):**
   - Runs directly on live `M=1` decode graphs (works with `llama-bench`, `llama-cli`, `llama-server`).
   - Keeps PM4 replay enabled during probing, invalidating `replay_cache` on each mode switch via `bridge_autotune_gen()` so measurements reflect bubble-free GPU token time rather than CPU graph-build overhead.
   - **Phase 1:** sweeps `{base, mall_pin, stream_dlc, stream_cold} x {swiglu, moe}` (median of 8 replays after 2 capture/warmup tokens).
   - **Phase 2:** sorts active GEMV shapes by live bytes descending and tests per-shape role flips across `{mall_pin, stream_dlc, stream_cold}` (keep threshold `0.015 ms`).
   - Persists the result to `<winners.tsv>.best_cfg` keyed by `(hw_fingerprint, model_key, hsaco)`.

---

## Verified Benchmarks (`strix-02`, `gfx1151`)

Measured on the same machine and weights with clean backend environments (`GGML_BACKEND_PATH` unset for ROCm/HIP and Vulkan). All `kfd-v2` runs used `GGML_KFD_V2_AUTOTUNE=1 GGML_KFD_V2_DISPATCH=1 GGML_KFD_V2_ELEM=1` with no manual tuning flags and matched reference `llama-completion` output (`-p "The capital of France is" -n 24 --temp 0 --seed 42 --no-display-prompt -no-cnv`) byte-for-byte via SHA-256.

### `Qwen4-35B-A3B` vs Stock Backends (`-ngl 99 -fa 1 -r 5`)

| Model | Metric | ROCm/HIP | Vulkan (RADV) | KFD Legacy | `kfd-v2` | Auto Config | vs HIP | vs Vulkan | vs Legacy |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `UD-IQ4_XS` | `pp512` | `1,383.5` | `1,564.5` | `2,569.5` | `2,582.95 ± 21.54` | — | `1.87x` | `1.65x` | `1.01x` |
| `UD-IQ4_XS` | `pp2048` | `1,388.4` | `1,559.8` | — | `2,558.6` | — | `1.84x` | `1.64x` | — |
| `UD-IQ4_XS` | `tg128` | `51.40` | `60.92` | `70.82` | `84.17 ± 0.09` | `stream_dlc+swiglu` | `1.64x` | `1.38x` | `1.19x` |
| `UD-Q4_K_XL` | `pp512` | `1,374.5` | `1,518.6` | — | `2,519.4` | — | `1.83x` | `1.66x` | — |
| `UD-Q4_K_XL` | `tg128` | `47.04` | `55.70` | `65.50` | `75.10 ± 0.10` | `stream_dlc+sw+moe` | `1.60x` | `1.35x` | `1.15x` |
| `UD-Q8_K_XL` | `tg128` | — | — | `45.03` | `56.30` *(peak `56.81`, P2 `57.17`)* | `stream_dlc+sw+moe` | — | — | `1.25x` |

SHA-256 parity: `IQ4_XS` `34d1cd342a8e8f989921bd5a97cb2bfa446ae86d0bae9874f554a134831206e6`, `Q4_K_XL` `14bf0b9046d1cb580e2e533fc108c1e8347e3d555080bdc82a0ecb59d7bf8a84`, `Q8_K_XL` `141d8ba3a16f7d5cfe9a68e71c17a83982999189e0cd7d7fb2fe367cbb32399c`.

### `Qwen4-35B-A3B-UD-Q8_K_XL` Per-Token Traffic Breakdown

At `56.03–56.30 t/s` (`~17.8 ms/tok`, measured GPU-only DRAM ceiling `232.6 GB/s`):

| Component | Uncompressed / tok | Actual DRAM / tok | Source |
| --- | ---: | ---: | --- |
| Dense `BF16` (`232` tensors, `zip3c`) | `2,873.54 MB` | `2,066.47 MB` (`71.91%`) | Exact (`GGML_KFD_ZIP_LOG=1`) |
| MoE `Q8_0` active (`40` layers x `8` experts) | `1,069.55 MB` | `1,069.55 MB` | Exact (`GGML_KFD_V2_DUMP_SPEC`) |
| Dense `Q8_0` (`k2s_*`, `113` calls) | `730.02 MB` | `730.02 MB` | Exact (`DUMP_SPEC` + `V2_PROF`) |
| Dense `BF16` uncompressed (`k2s_*`, `10` calls) | `5.23 MB` | `5.23 MB` | Exact (`V2_PROF`) |
| `hc_pre` `BF16` (`80` calls, zipped) | `335.54 MB` | `~241 MB` (est. @ `72%`) | Raw exact; zip ratio not logged |
| Router `F32` (`k_mega_moe_router_zip3_40cu`) | `84.21 MB` | `~31 MB` (est. @ `37%`) | Raw exact; zip ratio not logged |
| **Total per token** | **`5.10 GB`** | **`~4.14 GB`** *(est.; `4.29 GB` upper bound)* | |

- Logical effective bandwidth (uncompressed active weights / tok time): **`~286 GB/s`**
- Actual DRAM bandwidth (post-`zip3c` / tok time): **`~232 GB/s`** (dense `k2s_*` HW timestamps: `227.3 GB/s` avg, `236.9 GB/s` on `q8_0 K=2048`).
- `Q8_K_XL` (58 GiB) ramps `sclk` to `2780 MHz` and draws up to `106 W` during sustained decode (`mclk` fixed at `1000 MHz`, `fclk` at `2000 MHz`), causing occasional power-limited dip reps around `45–50 t/s` across all configs.

### `aux` Role Ablation (`-n 128 -r 5`, `EXACT MATCH`)

Controlled single-variable test on `kfd-v2` GEMV/SwiGLU kernels (uniform `aux` across all winning shapes):

| Model | `aux=0` (normal) | `aux=2` (`slc`) | `aux=4` (`dlc`) | `aux=6` (`slc\|dlc`) |
| --- | ---: | ---: | ---: | ---: |
| `IQ4_XS` | `80.97` | `81.15` | **`84.05`** | `83.08` |
| `Q4_K_XL` | `73.11` | `73.16` | **`75.50`** | `75.10` |
| `Q8_K_XL` | `56.30` | `56.30` | **`56.50`** | `56.32` |

The same ordering held when patching the 92 `raw_buffer_load_b*` sites in `kernels/gen/*.py` (`aux=4` outperformed `aux=2` by `+1.4` to `+4.9 t/s` and `aux=6` by `+2.0` to `+8.6 t/s` across all three 35B models).

### `Qwen3.5-0.8B` `STREAM_DLC` Sweep (`-n 128 -r 5`, `10/10 EXACT MATCH`)

| Quant | Legacy KFD | `kfd-v2` (auto) | P2 Peak | Ratio |
| --- | ---: | ---: | ---: | ---: |
| `Q1_0` | `153.23` | `536.39 ± 0.79` | `553.29` | `3.50x` |
| `TQ2_0` | `490.21` | `503.24 ± 0.77` | `514.25` | `1.03x` |
| `Q2_0` | `133.96` | `478.14 ± 0.90` | `488.41` | `3.57x` |
| `Q4_0` | `330.85` | `390.48 ± 0.71` | `396.34` | `1.18x` |
| `IQ4_NL` | `150.64` | `378.82 ± 0.88` | `385.04` | `2.51x` |
| `IQ4_XS` | `133.90` | `378.78 ± 0.56` | `385.00` | `2.83x` |
| `Q4_K_M` | `337.48` | `367.54 ± 0.79` | `372.90` | `1.09x` |
| `Q5_K_M` | `325.77` | `340.13 ± 0.38` | `344.59` | `1.04x` |
| `Q6_K` | `307.84` | `315.37 ± 0.39` | `318.73` | `1.02x` |
| `Q8_0` | `257.68` | `268.62 ± 0.16` | `271.52` | `1.04x` |

Previously validated across 40 `.gguf` models (36 `Qwen3.5-0.8B` quants + `UD-Q8_K_XL` + 3 `Qwen4-35B-A3B` MoE models), all at `>= 100.1%` of legacy with exact parity, plus non-Qwen architectures (`Llama-3.2-3B`, `gemma-3-4b`, `gemma-3n-E2B`, `phi-2`, `Phi-4-mini`, `OLMoE-1B-7B`, `granite-3.1`/`4.0`, `Falcon-H1-1.5B`, `mamba2-2.7b`, `rwkv7-1.5b`, `bitnet-b1.58-2B`, `MiniCPM3-4B`, `LFM2`/`LFM2.5`, `gpt-oss-20b`, `medgemma-2-26B`).

---

## Key Optimizations & Reverted Experiments

**Kept:**
- **Zero-overfetch `sb8` decoders (`q4_k`, `q5_k`, `q6_k`)** + `b128` vector loads across 32-element quants + packed 4-lane `v_perm_b32` LUT (`kfd_iq4nl_u8x4`).
- **Pure-geometry sub-wave packing** (0 LDS, 0 barrier, partial DPP 16/8-lane reduction) when `lanes_per_row * rpw == 32`.
- **Retained `w=8 coop=1`** in the scan space; acts as a CU row throttle (fewer concurrent rows/CU) on large streaming layers.
- **Router `zip3` (`kernels/gen/moe.py`):** replaced `8x ds_bpermute`/tile with `2x v_perm_b32` and hoisted tile/metadata/palette DRAM loads before the `lds_b` barrier.
- **Opened `k_mv_sk2_bx64_zip3c_bf16_slc`** to `k >= 2048 && n >= 2048 && n <= 16384` in `src/kfd_gemm.cpp` (avoids `sk4` fallback on `BF16 4096x2048`; `+0.03` to `+0.17 t/s` across the three 35B models).
- **Single-reduce `moe_down_wsum_m1`** (moves wave reduction outside the slot loop).
- **Fused `add_p` residual epilogue** inside `gemv.py` (removes fallback to `k_mv1_allquant`).
- **1-pass register-cached `RMSNorm+Mul`** (`GGML_KFD_V2_ELEM=1`, `bx=256`, `f32x4` cached in VGPRs across reduction).

**Tested & Reverted / Rejected:**
- **`zip3c` on `Q8_0` weights:** `qs` int8 payload entropy on `Q8_K_XL` is `7.59–7.67 bits/byte` (`top16=14.4%`, `top64=48.5%`, Shannon limit `93.3%`, `zlib=95.9%`). Palette+escape expands to `~125%`.
- **Bypassing `zip3c` on `BF16` (`GGML_KFD_V2_BF16_RAW=1`):** `+0.17 t/s` on `IQ4_XS` but `-4.83 t/s` on `Q8_K_XL`. Kept OFF by default.
- **`GGML_KFD_NO_MALL_PIN=1`:** slightly worse across all three 35B models (`IQ4_XS` `82.47` vs `82.54`, `Q4_K_XL` `74.30` vs `74.43`, `Q8_K_XL` `54.23` vs `55.89`). Note: earlier references to `GGML_KFD_MALL_PIN=0` were invalid (that env var is not read; the real flag is `GGML_KFD_NO_MALL_PIN`).
- **`q8_0` `^ 0x80808080 + dot4_u8`:** regressed `0.8B-Q8_0` (`271.0 -> 250.4`) and `35B-Q8_K_XL` (`52.2 -> 44.3`). Reverted.
- **`GDN` state store `aux=4 -> aux=0`:** regressed `IQ4_XS` (`-1.13`), `Q4_K_XL` (`-1.07`), `Q8_K_XL` (`-0.39`). Reverted (`aux=4` kept).
- **Router `esc_row` `b8 dlc`:** within noise (`+0.03 / +0.09 / -0.02 t/s`). Not kept.
- **`NO_SOA=1` + `kfd-v2` MoE on `Q8_K_XL`:** regressed `54.53 -> 48.66 t/s`. SoA path stays enabled.
- **Clamping `w=8 coop=1`:** regressed `IQ4_XS` by `-1.37 t/s`. Restored.
- **Single-shape cold-burst scanning (`N` from model):** biased toward `MALL_PIN` / `w1 r2` due to slice reuse in cache. Replaced with `>= 128 MiB` DRAM probes + live 2-phase autotuner.

---

## Verification

- `tests/test_v2_core.cpp`, `tests/test_v2_j2_core.cpp`: PASS (`-Wall -Wextra -Werror`).
- `tests/test_v2_compiler.py`: PASS (static reject of bare `aux=4` and `MALL_PIN` with DLC, compile-time contract asserts, ISA check, cache hit and fingerprint invalidation).
- `tests/test_v2_gpu_e2e.cpp`: PASS (live `/dev/kfd` overlay, `max_err = 0.000e+00` on `q8_0`, `q4_0` repacked, and dual-residency FA).
- `kernels/templates/gemm_wmma.py`: 30/30 decoders (`emit_gemm_multi_m`) + `emit_wmma_f16_tile` pass compile gate (`vsp=0, priv=0, ssp=0, lds<=64 KiB`).

---

## Remaining Work

1. **Non-GEMV decode kernels:** remaining legacy kernels on `IQ4_XS` (`GGML_KFD_TS=6` at `83.96 t/s`): `k_moe_glu_m1_iq4_xs` (`0.887 ms`), `k_mega_moe_router_zip3_40cu_k2048_slc` (`0.669 ms`), `k_moe_down_wsum_m1_q4_k` (`0.575 ms`), `k_mega_gdn_s128_w4_ovl_nt` (`0.368 ms`), `k_fa_dec_wmma256_f16` (`0.103 ms`).
2. **Prefill & speculative verification (`M > 1`):** wire `kernels/templates/gemm_wmma.py` into `src/kfd_gemm.cpp` and add a separate prefill autotune role.
3. **MTP / DFlash speculative decoding:** `llama.cpp` (`f35cbcac1`) already supports `--spec-type draft-mtp` and `--spec-type draft-dflash`; draft/MTP models are present under `models/mtp/` on `strix-02`. Requires enabling `llama-cli` / `llama-server` / `llama-speculative` in the `llama.cpp` build (`LLAMA_BUILD_SERVER=OFF` currently).
4. **Exact zip logging for `hc_pre` and router:** `GGML_KFD_ZIP_LOG=1` currently prints `[kfd-zip3c]` only.
