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
| `src/kfd_autotune.h` | Persistent autotuner helper (median-of-N, hysteresis, invalidation on `hw_fingerprint` or `model_key` mismatch; replaced deleted `kfd_autotune_v2.h`). |
| `src/kfd_probe.{h,cpp}` | Live GPU auto-probe with DPM clock warmup (`MALL aux=2 vs aux=6`, DRAM ceiling, `4096 B vs 4352 B` stride aliasing). |
| `kernels/compiler.py` | Static source contract audit, AMDGPU `clang` compilation, `llvm-readelf` safety gate (`vsp=0, priv=0, ssp=0, lds<=64 KiB`), atomic SHA-256 disk cache. |
| `kernels/quant_decoders.py` | 30 GGUF decoders (`f32`, `f16`, `bf16`, `f8_e4m3`, `q8_0`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `iq4_nl`, `mxfp4`, `q4_k`, `q5_k`, `q6_k`, `iq4_xs`, `q2_k`, `q3_k`, `tq2_0`, `tq1_0`, `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq3_xxs`, `iq3_s`, `iq1_s`, `iq1_m`, `nvfp4`, `q1_0`, `q2_0`, `ptq1_0`) instantiated at compile time for `aux0/aux2/aux4/aux6`. |
| `kernels/templates/gemv.py` | Single-loop `M=1` GEMV template parameterized by `(quant_fmt, mem_role, K, row_stride_b, tile, unroll, rpw, coop)` with fused `add_p` residual epilogue, DPP wave reduction, and zero-LDS sub-wave packing (`rpw` in `{2, 4}`). |
| `kernels/templates/gemv_swiglu.py` | Fused `gate + up + SiLU` `M=1` template (zero-LDS 4 rows/WG for `w=1`). |
| `kernels/templates/moe_fused.py` | Fused MoE `M=1` templates (`moe_glu_m1`, single-reduce `moe_down_wsum_m1`) compatible with all 30 decoders. |
| `kernels/templates/moe_gemv.py` | General `MUL_MAT_ID` template covering all 30 decoders. |
| `kernels/templates/gemm_wmma.py` | `emit_gemm_multi_m` (`M` in `{2, 4, 8}` batched GEMV for speculative verification, single weight read per row) and `emit_wmma_f16_tile` (16x16x16 `gfx1151` WMMA tile). |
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

## Verified Benchmarks (`strix-02`, `gfx1151`, Certified `483`-ABI Wave 37+38 Scoreboard)

- **Wave 36–38 Universal Quantized & Dynamic-Dim KV-Cache FA (`TOTAL=483`, `+17` ABIs, `BAD_HARD_COUNT=0`, `SSP_POS_COUNT=0`, `BUILD_WARNINGS=0` across all 483 ABIs):**
  - Wave 36 (`+12`): Tier 1 `k_fa_dec_wmma512_{q8_0,q4_0}`; Tier 2 `k_fa_dec_wmma128_{q8_0,q4_0}`, `k_fa_wmma64_{q8_0,q4_0}`, `k_fa_sp256_{q8_0,q4_0}`, `k_fa_sp256_bc16_{q8_0,q4_0}` + Phase 1.5D `TOP_K_MASK + FA` fusion (`src/kfd_graph_fuse_passes.cpp:536`); Tier 3 `k_fa_dec_anykv_{d256,d512}` (10 fast vectorized decoders + 30-type `flash_dq_type_` fallback, mixed `K != V`). Bonus `0`-ABI fix: `k_set_rows_generic` `mode == 9u` (`IQ4_NL`, `100,014/100,014` host bit-exact).
  - Wave 37 (`+3`): `k_fa_wmma_anykv_{128,256,512}` (`vgpr=191/239/239, sgpr=94/87/72, vsp=0, ssp=0, priv=0`), FP16-WMMA prefill across all 10 `llama.cpp` KV types (`100` mixed `K != V` pairs, `swappc=0`; `GGML_PREC_F32` on `F32` KV stays exact-FP32).
  - Wave 38 (`+2`): `k_fa_dec_anykv_dyn` (`vgpr=72, sgpr=102, lds=20544`, `br_eff=(dv<=640)?2:1`, all 30 `QTYPE_META` types, mixed `K != V`, scratch fallback `dv in (1280,2048]`) + `k_fa_wmma_anykv_dyn` (`vgpr=164, sgpr=98, lds=25040`, persistent `80`-WG MALL `O_buf`, `10` KV types / `100` mixed pairs, cooperative `64`-thread epilogue). Cap lifted to `dk, dv <= 2048` (`src/ggml_kfd.cpp:732`).
  - Harness: `tests/test_fa_kv.cpp` (`kfd-fa-kv-test`, `--tier all` `409` + `--tier dyn` `103` = **`512/512 PASS`**, `cos=1.0000000`). Opt-outs: `GGML_KFD_NO_FA_DEC_WMMA128_QKV`, `GGML_KFD_NO_FA_ANYKV`, `GGML_KFD_NO_FA_WMMA_ANYKV`.
  - **`strix-02` KV perf:** `d=512 gqa8 q1 kv2048` `q8_0` `100.01×` / `q4_0` `98.28×`, Tier 3 `w36b` `gqa4 q1 kv1025 d=256` `q5_1` `128.65×` / mixed `q8_0/q4_0` `108.1×` / `q5_0` `104.5×` / `q4_1` `102.7×` / `bf16` `100.6×`, `sp256` `q4_0` `2.44×/1.91×` & `q8_0` `1.45×/1.19×`, `Hy4.1-flash 576×512 kv1025`: `dec_anykv_dyn` vs `k_flash_attn_generic` **`18.83×–31.89×`** (`bf16 6.634→0.208 ms`), `wmma_anykv_dyn` vs `dec_anykv_dyn` (`q64`) **`3.59×–4.14×`** (`f16 2.278→0.550 ms`, `bf16 3.97×`, `q4_1 3.78×`, `q8_0/q4_0 3.59×`); `AUTOTUNE=0 DET=1 EXACT` (`q4`/`nemo`/`med`).
- **Wave 35 P0 `NaN` fix (`probs_alias` on `moe_up_fuse`, `0` ABI / `0` kernel edits):** `fuse_passes.cpp:2722-2771` forbids `d_probs_alias` on non-`grp4` `moe_up_fuse`; `kfd_moe.cpp:317` & `dispatch.cpp:2632` reserve `+ probs_sz` on `out_sorted_f16`/`b_is_unique` producers; `dispatch.cpp:3260-3266` fails loud on `unit.moe_f16_bridge && !unit.moe_grp4 && !ids_hit`. Verified `bad=0/12` (`pp=502..2050`), `strix-02` `0/45 NaN`, and full `pi` suite (French, KV, vision `mmproj`, tool calls).

- **Unified whole-graph autotuner (Wave 34c, `-205` net lines / `-386` deleted micro-probe lines):** `GGML_KFD_AUTOTUNE` `unset`/`1`/`on`/`true`/`whole` → `Whole` (`KfdWholeGraphTuner`, PM4 replay ON via `kfd_whole_autotune_gen()`, `W=2/S=7` decode `0.8%`, `W=1/S=3` prefill adaptive hysteresis `best_ms >= 250 ms ? 0.5% : 1.0%`, `15 µs` floor, `EARLY_REJECT 1.005`, `>=2/3` strictly faster anti-noise confirm), bucketized `sig_tok` (`kfd_tune_m_bucket`: `1,4,8,16,24,64,256,512,2048,4096,8192` + `m>=32` fallback lookup), `whole_model_fp` (FNV-1a over 2D `MUL_MAT`/`MUL_MAT_ID` `(type, ne0, ne1)`) folded into `sig_id` (`5/5` distinct cross-rig: `0.8B 7f836572534487a5`, `Q4 94bef9cb4c9f5e07`, `Q8 f1f6cb9c17218d2d`, `NemoChonk-95B 82492e0a4cae1091`, `NemoChonk-Q4_K_M 8d1b5c3b8eb42077`). Writes `schema: 2` JSON (`gfx_arch + cu_count + so_id`) with persistent `"done_sigs"` (`<1 ms` silent hits) and cross-process `"progress"` resume (cleared on `DONE`). Modes: `readonly`/`cache`, `0`/`off`/`false` (or `GGML_KFD_DETERMINISTIC=1`), `GGML_KFD_AUTOTUNE_APPROX=1` (`RaBitQ`). New `0`-ABI knobs: **`TUNE_PACK_B_PAD = 20u`**, **`TUNE_Q8_DC = 22u`**, **`TUNE_MOE_UP_REGW = 23u`** (`21u MOE_GRP_N` reserved/pruned after `20u` beat `{10,16,24,32}` by `+2.0–8.7%`; `Q4_K can_bn128_up` reverted to `64u`). Legacy cold-flush micro-probe branches removed from `src/{kfd_gemm,kfd_graph_dispatch,kfd_fa,kfd_elem}.cpp` (`kfd_autotune_probe_*` retained in `kfd_autotune.h` solely for `kfd_v2_bridge.cpp`). Dead Stage-B controller removed; `tools/kfd_autotune.py --whole-graph` uses `-r 160` + `readonly` verify.
- **Exact-key session isolation & `[KV_DRIFT]` cancellation (`src/kfd_graph.cpp`, `src/kfd_autotune.h`):** active session `sig_id` uses unbucketed `tok_est` plus a consecutive-graph `(op, dtype, m, n, k)` fingerprint lock to prevent cross-chunk collisions in `llama-server` (`0` collisions on `strix-01` `Qwen4-Q4_K_XL` `29.3K` marathon). When live `kv_est` drifts on same-shape graphs, paired `B0 → T0 → B1 → T1...` linearly interpolates the baseline (`0` extra `BASE` graphs on fixed-KV `llama-bench`: `KV_DRIFT_LINES=0` on `strix-02` `0.8B` `20,714.86 pp / 182.47 tg`; `strix-01` `medgemma-26b -ub 256` `14,042`-tok prefill tracked `117.150 → 159.609 ms` within `-0.90%..+0.79%`, `0` `EARLY_REJECT`, `0` bogus `KEEP`s, `483` ABIs `0` spills `DET=1 EXACT`).
- **Wave 34c certified `strix-02` sweeps:** `0.8B` `9.64s` (`ER 19/28`, `n_kept=0`, `-p 1537` `0` lines), `Q8_K_XL` `78.47s` (`ER 27/36`, `AT0 3,364.64 / 53.23`), `DET=1 4/4 EXACT`.
- **Promoted empty-cache / 0-flag defaults:** `MOE_BN=128` when `avg_t >= 56u` (`MXFP4` `GLU` + `DOWN`), `Q8_0 k=3072 RaBitQ psteps=24`, and `Q8_0 m>=2048 k>=2560 dbA64=1` (`!mm_conv_kq`).
- **Wave 35 `AUTOTUNE=0` (`TOTAL=466`, `BAD_HARD_COUNT=0`, `SSP_POS_COUNT=0`, `0` warnings `-Werror`, `-b 4096 -ub 4096 -p 2048,4096 -n 128 -r 3`, `DET=1 EXACT`; `strix-01` kept strictly separate — see [README.md](../README.md)):**

| Model | `pp2048` | `pp4096` | `tg128` | `GREEDY DET=1` | Note |
| --- | ---: | ---: | ---: | --- | --- |
| `Qwen4-35B-A3B-UD-Q4_K_XL` | **`3,601.08`** *(REC `3.6k+`)* | **`3,527.89`** | **`71.59`** | `d470e3229754` | `PPL 3.8222` |
| `Qwen4-35B-A3B-UD-IQ4_XS` (`W32c`) | **`3,418.29`** | **`3,395.87`** | **`77.75`** | `0dd7f6ac5393` | — |
| `Qwen4-35B-A3B-UD-Q8_K_XL` (`C11+DLC`) | **`3,354.26`** | **`3,354.67`** | **`53.23`** | `bb81fdfac10f` | `PPL 3.9460` |
| `NemoChonk-Nano-95B-A7B` (`Q4_K_XL`) | **`2,556.93`** | **`2,588.83`** | **`50.14`** | `137b21989588` | `PPL 4.8400`, `BRIDGE_ERR=0` |
| `medgemma-2-26B-A4B` | **`3,755.14`** | **`3,422.91`** | **`74.60`** | `6b397fce7411` | `q8_0` KV fixed in W36 (`strix-01`: `68.50 t/s`) |
| `gpt-oss-20b-MXFP4` (`W32c`) | **`4,733.07`** | **`4,519.56`** | **`98.21`** | `7b89f82b2f8d` | — |
| `gpt-oss-120b-MXFP4` (`W32c`) | **`2,819.61`** | **`2,858.26`** | **`66.01`** | `daf3d00a863d` | — |
| `Qwen3.5-0.8B-UD-Q8_K_XL` (`W32c`) | **`20,651.05`** | **`19,864.99`** | **`182.94`** | `59a0779c5956` | — |

- **Wave 31d MALL fixes kept (`0` ABI / `0` `src/*` edits):** `wmma.py` (`k_pack_b_pad` `use_slc` `8→30 MiB` F32 & `use_nt` `16→30 MiB` F16; `k_wmma_128x256_dbA64_fp16_mallb{,_conv}` reused `A` `aux=0→2`), `ssm_gdn.py` (dropped NT `off slc` store on `O` in `c64`/`bt16_s128`; kept `aux=4` on `V`), `norm_rope.py` (`w12p_hc_ld_slc_f32x4_` `aux=6→4` + `k_hc_post_p1bar` gated `kfd_slc` + `30 MiB`), `zip_mall.py` (`w12_mall_ld_rt_*` gated on `kfd_slc & 1u`), `moe.py` (`k_moe_wmma_{64,128}_down_regw_*` reusable `b_sorted_f16` `aux=0→2` via `moe_ld_mall_b128_ptr_` `gl_b128_slc`). Reverted in W31b–31d after GPU A/B: `fa.py w9b_ld_c_* aux=2`, `mv.py _w14d_m1_slc_gate`, `moe.py glu* b_f16 aux=2` (bypassed L0V/GL1), `mxfp4_cm`/`down_wsum_*` NT store drops.
- **Separate rig `strix-01` W37+W38 (`483`-ABI, `0` warnings / `0` spills, `512/512 PASS`):** `medgemma-26b + mmproj-F16` (`2,047`-tok French prompt, r2 steady, `0` errors / `0` NaN): `q8_0/q8_0` `68.50 tg / 2,879.81 pp` *(ex-`16.66`)*, `q4_0/q4_0` `70.86 tg / 2,933.56 pp`, `q8_0/q4_0` mixed **`2,900.34 pp / 66.90 tg`**, `q4_1/q4_1` **`2,892.83 pp / 66.53 tg`**, `q5_0/q5_0` **`2,884.95 pp / 66.18 tg`**, `iq4_nl/iq4_nl` **`2,837.62 pp / 66.52 tg`** (`2.5×–3.4×` vs W36 prefill, ex-`38.02` decode). W35/W34c: `Q4_K_XL` **`3,614.82 / 3,566.16 / 71.00`** (`EXACT` W38), `NemoChonk-Q4_K_M` `2,122.39 / 2,145.04 /` **`59.57`** (`0` NaN `pp=502..2050`), `Q8_K_XL` **`3,319.95 / 3,381.67 / 53.15`**, `0.8B UD-Q8_K_XL` **`20,935.68 / 19,870.24 / 183.69`**.

### Historical `kfd-v2` Overlay Ablation (`Qwen4-35B-A3B-UD-Q8_K_XL` Traffic Breakdown)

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

### `Qwen3.5-0.8B` 0-Flag Sweep (`strix-02`, `466` ABIs, Wave 30, `27/27 RC=0 & DET=1 EXACT`, `-b 4096 -ub 4096 -r 3`)

| Quant | Size | `pp2048` (Δ vs `452`) | `pp4096` | `tg128` | `DET=1` |
| --- | ---: | ---: | ---: | ---: | --- |
| `UD-Q8_K_XL` | `1.09 GiB` | **`20,446.06`** (`+2,673.55`) | **`19,773.59`** | `183.26 ± 0.54` | `59a0779c5956` |
| `Q8_0` | `784.5 MiB` | **`20,788.17`** (`-68.9`) | `19,818.23` | `257.06 ± 0.09` | `61d396f54c1e` |
| `Q4_0` | `479.4 MiB` | **`19,950.13`** (`+1,258.66`) | `18,715.52` | `352.62 ± 0.31` | `bad4d6ea8db8` |
| `Q2_0` | `339.8 MiB` | **`19,827.53`** (`+1,409.10`) | `18,647.59` | `463.97 ± 0.24` | `67bb3f8d3d21` |
| `Q4_1` | `509.6 MiB` | **`19,827.00`** (`+1,194.75`) | `18,562.50` | `347.30 ± 0.09` | `76fc518284e6` |
| `Q1_0` | `270.3 MiB` | **`19,611.44`** (`+967.07`) | `18,667.19` | `546.18 ± 1.06` | `c6718b075dfb` |
| `Q4_K_M` | `511.5 MiB` | `19,597.25` (`-281.5`) | `18,413.81` | `335.89 ± 0.35` | `45dcbfde8ab7` |
| `IQ3_M` | `436.0 MiB` | `19,423.82` | `18,156.64` | `378.75` | `8f0ff6ced397` |
| `IQ3_S` | `432.7 MiB` | `19,396.45` | `18,198.33` | `378.79` | `a28f1f98e341` |
| `IQ1_S` | — | **`19,359.47`** (`+246.7`) | — | `466.33` | `4e4de6bd2033` |
| `Q5_K_M` | `557.4 MiB` | `19,358.92` | `18,234.22` | `323.99` | `04e298999cde` |
| `Q6_K` | `606.1 MiB` | `19,270.35` | `18,045.43` | `306.67` | `03b2031e9f66` |
| `Q2_K` | `407.8 MiB` | `19,252.31` | `18,302.92` | `415.22` | `348a08d4df93` |
| `IQ4_NL` | `497.2 MiB` | `19,228.01` | `18,040.70` | `349.18` | `79ac1264cc95` |
| `TQ1_0` | `305.1 MiB` | **`19,156.49`** (`+1,031.52`) | `17,283.23` | `390.05 ± 0.54` | `7907ad2f3f8a` |
| `IQ4_XS` | `486.4 MiB` | `19,114.01` | `17,896.44` | `342.12` | `1e6f0c4dde0b` |
| `IQ1_M` | — | **`19,111.72`** (`+306.8`) | — | `441.03` | `596c404165b5` |
| `Q3_K_M` | `448.7 MiB` | `19,051.86` (`-138.4`) | `17,854.81` | `385.23 ± 0.69` | `80aa2c8aeebc` |
| `Q3_K_L` | — | `18,963.42` | — | `367.83` | `e9ceb9d8b8b5` |
| `Q5_1` | `571.4 MiB` | **`18,882.47`** (`+923.9`) | `17,847.71` | `309.94` | `c7b2813660e2` |
| `Q5_0` | `541.2 MiB` | **`18,786.11`** (`+1,019.6`) | `17,716.43` | `328.83` | `a4ac62ebb4d5` |
| `IQ2_S` | — | `18,743.88` | — | `431.27` | `431b8af44e4d` |
| `Q3_K_S` | — | **`18,667.80`** (`+1,126.88`) | `17,185.60` | `406.17 ± 0.09` | `1badb83e2d61` |
| `IQ2_XXS` | — | **`18,646.17`** (`+541.7`) | — | `441.22` | `42dfbf7e4810` |
| `TQ2_0` | `328.2 MiB` | `18,594.87` | `17,543.94` | `486.95 ± 0.17` | `7907ad2f3f8a` |
| `IQ2_XS` | — | `18,587.34` | — | `435.70` | `e5a173d1eae5` |
| `PTQ1_0` | `308.9 MiB` | **`17,924.27`** (`+403.56`) | `17,016.11` | `403.13 ± 0.45` | `cd337bd06327` |

*(Separate rig `strix-01` `UD-Q8_K_XL`: `pp2048 = 20,738.80 [+2,908.35]`, `pp4096 = 19,784.65 [+2,371.38]`, `tg128 = 183.63`, `1c730195b285`.)*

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

- `tests/test_v2_compiler.py`: PASS (`11/11`, static reject of bare `aux=4` and `MALL_PIN` with DLC, compile-time contract asserts, ISA check, cache hit and fingerprint invalidation).
- `kfd-runtime-test`, `kfd-custom-test`: PASS (`0` warnings `-Werror`).
- `kernels/templates/gemm_wmma.py`: 30/30 decoders (`emit_gemm_multi_m`) + `emit_wmma_f16_tile` pass compile gate (`vsp=0, priv=0, ssp=0, lds<=64 KiB`).

---

## Remaining Work

1. **Non-GEMV decode kernels:** `NemoChonk` AR (`GdpMegaKernel<1>`, `smallk` fusion).
2. **Exact zip logging for `hc_pre` and router:** `GGML_KFD_ZIP_LOG=1` currently prints `[kfd-zip3c]` only.
3. **Standalone speculative decoding:** shipped in `tools/kfd-spec` (`--ddtree`, `--dfork`, `--dfork-lambda`, `--vocab-trim`, `--sam`, `--cacheback`, `--mtp-dev`, `TreeWY`) with zero `llama.cpp` patches.
