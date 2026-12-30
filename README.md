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
- **Vision & speculative decoding:** GPU `--mmproj`, batched `draft-mtp`, `draft-dflash`, and standalone `tools/kfd-spec` (`--ddtree`, `--dfork`, `--dfork-lambda`, `--vocab-trim`, `--sam`, `--cacheback`, `--mtp-dev`, `TreeWY` — zero `llama.cpp` patches).
- **Verified on `strix-02` (`gfx1151`, certified `483`-ABI Wave 37+38 build, `TOTAL=483`, `BAD_HARD_COUNT=0`, `SSP_POS_COUNT=0`, `BUILD_WARNINGS=0`):** default-ON whole-graph autotuner (`KfdWholeGraphTuner`, `schema: 2` JSON + persistent `done_sigs`); Wave 35 P0 `probs_alias` `NaN` fix (`0/45 NaN`, `bad=0/12`); Wave 36–38 universal quantized/dyn KV-cache FA (**`512/512 PASS`**, `medgemma-26b` `q8_0/q8_0` `16.66 → 68.50 t/s`, `q8_0/q4_0` prefill `2,900.34 pp`, `Hy4.1-flash 576×512` `wmma_anykv_dyn` `3.59×–4.14×` vs `dec_anykv_dyn`); see the certified scoreboard below.
  - **`Qwen3.5-0.8B` 0-flag sweep (`27/27 RC=0`, `strix-02`, `466` ABIs; W31d 4-quant peaks: `UD-Q8_K_XL` **`20,701.15 / 19,767.81 / 182.92`**, `Q4_0` **`20,041.33 / 18,752.22 / 352.86`**, `Q1_0` **`19,838.84 / 18,655.83 / 546.54`**, `TQ1_0` **`19,219.77 / 17,181.82 / 391.59`**):** W30 full `27/27` (`pp4096`/`DET=1` hashes) in [docs/kfd-v2-architecture.md](docs/kfd-v2-architecture.md)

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
| `GGML_KFD_AUTOTUNE` | *`whole` (ON)* | `unset`/`1`/`on`/`true`/`whole`: unified coordinate-descent whole-graph autotuner (`KfdWholeGraphTuner`, PM4 replay ON, bucketized `sig_tok` + `whole_model_fp`, `schema: 2` JSON validated by `gfx_arch + cu_count + so_id`, persistent `done_sigs` + cross-process `progress` resume); `readonly`/`cache`: cache only; `0`/`off`/`false` (or `GGML_KFD_DETERMINISTIC=1`): bypass |
| `GGML_KFD_AUTOTUNE_APPROX` | `0` | `1`: include `TUNE_LMHEAD_RABITQ` inside whole-graph autotuning |
| `GGML_KFD_AUTOTUNE_CACHE` | `~/.cache/ggml-kfd/autotune.json` | Override persistent `schema: 2` JSON cache path |
| `GGML_KFD_LMHEAD_RABITQ` | *auto (ON)* | `lm_head` `1→2 bit` RaBitQ screening (`TUNE_LMHEAD_RABITQ = 19`, `Q8_0` `K ∈ [1536, 3072]` with `k % 32 == 0` padded to `512`, `Q6_K` `K ∈ {2048, 3072}`, `M=1` and `M=2..8`); `0` (or `GGML_KFD_NO_LMHEAD_RABITQ=1`): force dense logits (recommended for `llama-perplexity -b 1` or full-vocab sampling); `1`: force ON |
| `GGML_KFD_LMHEAD_RABITQ_PREFIX` | *auto (`k/128`)* | Force RaBitQ prefix steps (`8`, `12`, `16`, or `24`) |
| `GGML_KFD_LMHEAD_RABITQ_STATS` | `0` | `1`: print `left`/`rest` candidate counts for the first 16 calls |
| `GGML_KFD_LMHEAD_Q4_EXACT` | `0` | `1`: opt-in `Q4` Cauchy-Schwarz `lm_head` screening (takes priority over auto RaBitQ) |
| `GGML_KFD_C11` / `GGML_KFD_NO_C11` | *auto* | Override autotuned `c11` BF16 entropy GEMV (`TUNE_MV_BF16_C11 = 18`, `k ∈ {2048, 4096}`, `~10.9 bpw`) |
| `GGML_KFD_C11_SLC` | `1` (`dlc`) | Cache policy for `c11` BF16 loads (`0=ca`, `1=dlc` default, `2=slc`, `3=slc|dlc`) |
| `GGML_KFD_NO_MOE_FUSED_Q8` | `0` | `1`: disable persistent 16-block `k_moe_fused_q8_m1` decode kernel |
| `GGML_KFD_NO_HC_F16_ELIDE` | `0` | `1`: disable `norm_dst` FP32→FP16 direct `pad_row` elision in `hc_pre` |
| `GGML_KFD_NO_MX4_K2` | `0` | `1`: disable `MXFP4 K2-CM` exact zero-skip decode/prefill kernels |
| `GGML_KFD_NO_Q8_KMAJ` | `0` | `1`: disable `Q8_0` `K`-major exact zero-skip decode kernels |
| `GGML_KFD_SIDE_PREFETCH` | `0` | `1`: opt-in secondary KFD queue prefetch (`25/25 rc=0`, `7/7 EXACT`) |
| `GGML_KFD_NO_FA_DEC_WMMA128_QKV` | `0` | `1`: disable Wave 36 `Q8_0`/`Q4_0` `k_fa_dec_wmma128_{q8_0,q4_0}` decode kernels |
| `GGML_KFD_NO_FA_ANYKV` | `0` | `1`: disable Wave 36 generic `k_fa_dec_anykv_{d256,d512}` (30 quant types + mixed `K != V`) |
| `GGML_KFD_NO_FA_WMMA_ANYKV` | `0` | `1`: disable Wave 37/38 FP16-WMMA `k_fa_wmma_anykv_{128,256,512,dyn}` prefill kernels |
| `GGML_KFD_DETERMINISTIC` | `0` | `1`: bit-exact deterministic paths |
| `GGML_KFD_LM_HEAD_2STAGE` | `0` | `1`: 2-stage `lm_head` screening |
| `GGML_KFD_TIMING` | `0` | `1`: print per-graph timing stats |

### Default Whole-Graph Autotuning (`KfdWholeGraphTuner`, `TUNE_PACK_B_PAD`, `lm_head` RaBitQ & `c11`)

- **Unified whole-graph autotuner (`GGML_KFD_AUTOTUNE` `unset`/`1`/`on`/`true`/`whole`, Wave 34c `-205` net lines / `-386` deleted micro-probe lines, `tools/kfd_autotune.py --whole-graph` uses `-r 160` + `readonly` verify):** runs coordinate descent over live graphs with PM4 replay ON (`kfd_whole_autotune_gen()`), `W=2/S=7` decode (`0.8%` / `15 µs`), `W=1/S=3` prefill with adaptive hysteresis (`best_ms >= 250 ms ? 0.5% : 1.0%`, `15 µs` floor, `EARLY_REJECT 1.005`, `>=2/3` strictly faster anti-noise confirm), bucketized `sig_tok` (`kfd_tune_m_bucket`: `1,4,8,16,24,64,256,512,2048,4096,8192` + `m>=32` fallback lookup), and `whole_model_fp` (FNV-1a over 2D `MUL_MAT`/`MUL_MAT_ID` `(type, ne0, ne1)`) folded into `sig_id` (`5/5` distinct cross-rig: `0.8B 7f836572534487a5`, `Q4 94bef9cb4c9f5e07`, `Q8 f1f6cb9c17218d2d`, `NemoChonk-95B 82492e0a4cae1091`, `NemoChonk-Q4_K_M 8d1b5c3b8eb42077`). Writes `schema: 2` JSON validated by `gfx_arch + cu_count + so_id` with persistent `"done_sigs"` (`<1 ms` silent hits) and cross-process `"progress"` resume (cleared on `DONE`). Added `0`-ABI knobs: **`TUNE_PACK_B_PAD = 20u`**, **`TUNE_Q8_DC = 22u`**, **`TUNE_MOE_UP_REGW = 23u`** (`21u MOE_GRP_N` reserved/pruned after `20u` beat `{10,16,24,32}` by `+2.0–8.7%`; `Q4_K can_bn128_up` reverted to `64u`). Legacy cold-flush micro-probe branches removed from `src/{kfd_gemm,kfd_graph_dispatch,kfd_fa,kfd_elem}.cpp` (`kfd_autotune_probe_*` kept in `kfd_autotune.h` solely for `kfd_v2_bridge.cpp`). Dead Stage-B controller removed.
- **Exact-key session isolation & `[KV_DRIFT]` cancellation (`src/kfd_graph.cpp`, `src/kfd_autotune.h`):** active session `sig_id` uses unbucketed `tok_est` plus a consecutive-graph `(op, dtype, m, n, k)` fingerprint lock to prevent cross-chunk collisions in `llama-server` (`0` collisions on `strix-01` `Qwen4-Q4_K_XL` `29.3K` marathon). When live `kv_est` drifts on same-shape graphs, paired `B0 → T0 → B1 → T1...` linearly interpolates the baseline (`0` extra `BASE` graphs on fixed-KV `llama-bench`: `KV_DRIFT_LINES=0` on `strix-02` `0.8B` `20,714.86 pp / 182.47 tg`; `strix-01` `medgemma-26b -ub 256` `14,042`-tok prefill tracked `117.150 → 159.609 ms` within `-0.90%..+0.79%`, `0` `EARLY_REJECT`, `0` bogus `KEEP`s, `483` ABIs `0` spills `DET=1 EXACT`).
- **Wave 34c certified autotune sweeps (`strix-02`):** `0.8B` `9.64s` (`ER 19/28`, `n_kept=0`, `-p 1537` `0` lines), `Q8_K_XL` `78.47s` (`ER 27/36`, `AT0 3,364.64 / 53.23`), `DET=1 4/4 EXACT`.
- **Promoted empty-cache / 0-flag defaults:** `MOE_BN=128` when `avg_t >= 56u` (`MXFP4` `GLU` + `DOWN`), `Q8_0 k=3072 RaBitQ psteps=24`, and `Q8_0 m>=2048 k>=2560 dbA64=1` (`!mm_conv_kq`).
- **`TUNE_LMHEAD_RABITQ = 19`** (default **ON** for `Q8_0` `K ∈ [1536, 3072]` with `k % 32 == 0`, zero-padded to `k_pad = (k + 511) & ~511`, and `Q6_K` `K ∈ {2048, 3072}`, `V >= 65536`; supports `M=1` and batched `M=2..8`): leaves GGUF weights untouched, uses model-agnostic diagonal preconditioning (`col[i]` cached in `~/.cache/ggml-kfd/lmhrq_col_<hex>.bin`), `kMeanScale=0.3f`, and `NT` double-buffered screening before exact logits on surviving rows (`-1e30f` for pruned rows). Opt in via `GGML_KFD_AUTOTUNE_APPROX=1` for whole-graph tuning. Pass `GGML_KFD_LMHEAD_RABITQ=0` (or `GGML_KFD_NO_LMHEAD_RABITQ=1`) when exact full-vocabulary logits are needed (`llama-perplexity -b 1`, full-vocab temperature/top-p sampling).
- **`TUNE_MV_BF16_C11 = 18`** (per `(n, k)` shape in `autotune.json`, **`C11+DLC`** default via `GGML_KFD_C11_SLC=1`): encodes `~10.9 bpw` entropy-coded BF16 weights (`k ∈ {2048, 4096}`, `n >= 2048`) only for winning shapes. On `gfx1151`, `8192×2048` benefits from being kept on `zip3c` (`"18:30:1:8192:2048": 0`) to avoid an end-to-end `k_mv_sk_2l_q8_0` side effect.
- **Certified `483`-ABI Wave 37+38 (Universal Quantized & Dynamic-Dim KV-Cache FA) — `strix-02` (`TOTAL=483`, `BAD_HARD_COUNT=0`, `SSP_POS_COUNT=0`, `BUILD_WARNINGS=0` across all 483 ABIs):**
  - **Wave 36–38 KV-cache FA kernels (`+17` ABIs total, `kernels/gen/fa.py`, `src/kfd_fa.cpp`, `src/ggml_kfd.cpp:732`, `src/kfd_graph_fuse_passes.cpp:536`):**
    - Wave 36 (`+12`): Tier 1 `k_fa_dec_wmma512_{q8_0,q4_0}`; Tier 2 `k_fa_dec_wmma128_{q8_0,q4_0}`, `k_fa_wmma64_{q8_0,q4_0}`, `k_fa_sp256_{q8_0,q4_0}`, `k_fa_sp256_bc16_{q8_0,q4_0}` (+ Phase 1.5D `TOP_K_MASK + FA` fusion); Tier 3 `k_fa_dec_anykv_{d256,d512}` (10 fast vectorized decoders + 30-type `flash_dq_type_` fallback, mixed `K != V`). Bonus `0`-ABI fix: `k_set_rows_generic` `mode == 9u` (`IQ4_NL`, `100,014/100,014` host bit-exact).
    - Wave 37 (`+3`): `k_fa_wmma_anykv_{128,256,512}` (`vgpr=191/239/239, sgpr=94/87/72, vsp=0, ssp=0, priv=0`), FP16-WMMA prefill across all 10 `llama.cpp` KV types (`100` mixed `K != V` pairs, `swappc=0`; `GGML_PREC_F32` on `F32` KV stays exact-FP32).
    - Wave 38 (`+2`): `k_fa_dec_anykv_dyn` (`vgpr=72, sgpr=102, lds=20544`, `br_eff=(dv<=640)?2:1`, all 30 `QTYPE_META` types, mixed `K != V`, scratch fallback `dv in (1280,2048]`) + `k_fa_wmma_anykv_dyn` (`vgpr=164, sgpr=98, lds=25040`, persistent `80`-WG MALL `O_buf`, `10` KV types / `100` mixed pairs, cooperative `64`-thread epilogue). Lifted `src/ggml_kfd.cpp:732` cap to `dk, dv <= 2048`.
  - **`strix-02` Wave 36–38 KV verification:** `kfd-fa-kv-test` `--tier all` (`409`) + `--tier dyn` (`103`) = **`512/512 PASS`** (`cos=1.0000000`); `d=512 gqa8 q1 kv2048` `q8_0` `100.01×` / `q4_0` `98.28×`; Tier 3 `w36b` `gqa4 q1 kv1025 d=256` `q5_1` `128.65×` / `q8_0/q4_0` `108.1×` / `q5_0` `104.5×` / `q4_1` `102.7×` / `bf16` `100.6×`; `sp256` `q4_0` `2.44×/1.91×` & `q8_0` `1.45×/1.19×`; `Hy4.1-flash 576×512 kv1025`: `dec_anykv_dyn` vs `k_flash_attn_generic` **`18.83×–31.89×`** (`bf16 6.634→0.208 ms`), `wmma_anykv_dyn` vs `dec_anykv_dyn` (`q64`) **`3.59×–4.14×`** (`f16 2.278→0.550 ms`, `bf16 3.97×`, `q4_1 3.78×`, `q8_0/q4_0 3.59×`). `AUTOTUNE=0 DET=1 EXACT`: `q4=d470e3229754`, `nemo=137b21989588`, `med=6b397fce7411`.
  - **P0 `NaN` fix (`probs_alias` on `moe_up_fuse`, W35):** `fuse_passes.cpp:2722-2771` forbids `d_probs_alias` on non-`grp4` `moe_up_fuse`; `kfd_moe.cpp:317` & `dispatch.cpp:2632` reserve `+ probs_sz` on `out_sorted_f16`/`b_is_unique` producers; `dispatch.cpp:3260-3266` fails loud on `unit.moe_f16_bridge && !unit.moe_grp4 && !ids_hit`. Verified `bad=0/12` (`pp=502..2050`), `strix-02` `0/45 NaN`, full `pi` suite (French, KV, vision `mmproj`, tool calls).
  - **AR baseline (`strix-02`, W35 `AUTOTUNE=0`, `-b 4096 -ub 4096 -p 2048,4096 -n 128 -r 3`, `DET=1 EXACT`):**
  - `Qwen4-35B-A3B-UD-Q4_K_XL`: `pp2048` **`3,601.08`** *(RECORD `3.6k+`!)* | `pp4096` **`3,527.89`** | `tg128` **`71.59 t/s`** (`d470e3229754`, `PPL 3.8222`)
  - `Qwen4-35B-A3B-UD-IQ4_XS` (`W32c`): `pp2048` **`3,418.29`** | `pp4096` **`3,395.87`** | `tg128` **`77.75 t/s`** (`0dd7f6ac5393`)
  - `Qwen4-35B-A3B-UD-Q8_K_XL` (`C11+DLC` default): `pp2048` **`3,354.26`** | `pp4096` **`3,354.67`** | `tg128` **`53.23 t/s`** (`bb81fdfac10f`, `PPL 3.9460`)
  - `NemoChonk-Nano-95B-A7B` (`Q4_K_XL`): `pp2048` **`2,556.93`** | `pp4096` **`2,588.83`** | `tg128` **`50.14 t/s`** (`137b21989588`, `PPL 4.8400`)
  - `medgemma-2-26B-A4B`: `pp2048` **`3,755.14`** | `pp4096` **`3,422.91`** | `tg128` **`74.60 t/s`** (`6b397fce7411`)
  - `gpt-oss-20b-MXFP4` (`W32c`): `pp2048` **`4,733.07`** | `pp4096` **`4,519.56`** | `tg128` **`98.21 t/s`** (`7b89f82b2f8d`)
  - `gpt-oss-120b-MXFP4` (`W32c`): `pp2048` **`2,819.61`** | `pp4096` **`2,858.26`** | `tg128` **`66.01 t/s`** (`daf3d00a863d`)
  - `Qwen3.5-0.8B-UD-Q8_K_XL` (`W32c`): `pp2048` **`20,651.05`** | `pp4096` **`19,864.99`** | `tg128` **`182.94 t/s`** (`59a0779c5956`)
- **`strix-01` (kept separate — never mix rigs, Wave 37+38 `483`-ABI, `0` warnings / `0` spills):**
  - `medgemma-26b + mmproj-F16` quantized KV (`2,047`-tok French prompt, `0` errors / `0` NaN; W37 r2 steady prefill `2.5×–3.4×` vs W36!): `q8_0/q8_0` `68.50 tg / 2,879.81 pp` *(ex-`16.66`)*, `q4_0/q4_0` `70.86 tg / 2,933.56 pp`, `q8_0/q4_0` mixed **`2,900.34 pp / 66.90 tg`**, `q4_1/q4_1` **`2,892.83 pp / 66.53 tg`**, `q5_0/q5_0` **`2,884.95 pp / 66.18 tg`**, `iq4_nl/iq4_nl` **`2,837.62 pp / 66.52 tg`** *(W36 decode `38.02 → 66.37`)*; `kfd-fa-kv-test` **`512/512 PASS`** (`409` core + `103` dyn).
  - `Qwen4-35B-A3B-UD-Q4_K_XL`: `pp2048` **`3,614.82`** *(W34c `3,617.64`)* | `pp4096` **`3,566.16`** | `tg128` `71.00 t/s` (`09d6cb41ac74`, `EXACT` in W38)
  - `Qwen4-35B-A3B-UD-Q8_K_XL` (`W34c`): `pp2048` **`3,319.95`** | `pp4096` **`3,381.67`** | `tg128` `53.15 t/s` (`c60a348117a0`)
  - `NemoChonk-Q4_K_M` (`W35`): `pp2048` `2,122.39` | `pp4096` `2,145.04` | `tg128` **`59.57 t/s`** (`e20c3315d6c1`, `0` NaN on `pp=502..2050`)
  - `Qwen3.5-0.8B-UD-Q8_K_XL` (`W34c`): `pp2048` **`20,935.68`** *(W32d `21,044.93`)* | `pp4096` `19,870.24` | `tg128` `183.69 t/s` (`1c730195b285`; `10.74s` sweep, `n_kept=0`, `-p 1537` `0` lines)
- **`tools/kfd-spec` (`0` `llama.cpp` patches, NO `llama-speculative-simple`, `DET=1`):**
  - `Q4+dflash` (`vt16k`, `CODE_PROMPT`, `-n 256`, `strix-02`, W32c): `B=0` `80.61` | `B=4` `84.02` | `B=6` `72.77` | `B=8` `68.32` | `B=16` `49.70` | `B=24` `46.26` *(W31d `46.47`)* | `B=32` `36.44`
  - `Q8+dflash` (`vt16k`, `0` flags, `mfq8_m2..m8` bypassed by default, `strix-02`, W32c): `B=0` `43.06` | `B=4` **`58.92`** | `B=6` `52.46` | `B=8` `46.67` | `B=16` `25.09` *(W31d `25.20`)* | `B=24` `24.71`
  - `IQ4+dflash` (`vt16k`, `strix-02`): **`B=0` `89.74`** | `B=4` `87.29` | `B=6` `82.75` (**`+DFork l1.0`: `86.81`**) | `B=16` `46.33` | `B=24` `42.37`
  - `DForkTree` (`arXiv:2611.12356`, opt-in `--dfork 0|1`): `Q4 B=6 +1.29`, `Q8 B=6 +2.58`, `IQ4 B=6 +4.31..+4.50`, `SPSC` 1041-tok repetitive `Q4 B=4 +3.69 (+5.8%)`, **`Q4 B=6 +8.37 (+15.9%)`**
  - `Q4+mtp_q8` (`vt16k`, `--mtp-dev 1 --n-draft 3`, `strix-02`): `80.53 t/s` (`1ed3f1d2670e36fb EXACT`)
  - `Q4/Q8 SPSC` (`--sam 1 --cacheback 1`, `strix-01`): `Q4` **`187.87 t/s`** (`220/220 = 100.00%`, `612906450466d5b6`), `Q8 (NO_C11=1)` **`48.80 t/s`** (`cc55aef7121d761e`)
  - Unit & compiler tests (`strix-01`): `kfd-runtime-test PASS`, `kfd-custom-test PASS`, `tests/test_v2_compiler.py 11/11 PASS`
  - `TreeWY` silicon parity: **`10/10 PASS`** (worst `4.47e-8 / 5.96e-7`), `B=16` `2.83 µs/tok` / `B=32` `2.79 µs/tok` (`772 KiB`)
  - `SIDE_PREFETCH=1` (`"=&v"` fix): **`25/25 rc=0`**, `7/7 EXACT`, opt-in (`OFF` by default)

## Tests

```bash
python3 tests/test_v2_compiler.py
./build/kfd-runtime-test build/kfd_kernels.hsaco
./build/kfd-custom-test build/kfd_kernels.hsaco
./build/kfd-fa-kv-test --backend build/libggml-kfd.so --tier all --strict --iters 2
./build/kfd-fa-kv-test --backend build/libggml-kfd.so --tier dyn --strict --iters 2
GGML_BACKEND_PATH="$PWD/build/libggml-kfd.so" \
  "$HOME/llama.cpp/build/bin/test-backend-ops" test -b KFD0
```

## License

Licensed under the **MIT License** (`SPDX: MIT`) — see [LICENSE](LICENSE).
