# Strix Halo (`gfx1151`) Memory Hierarchy Map

Empirical hardware measurements taken on **`strix-01`** and **`strix-02`** (AMD Ryzen AI Max+ 395 / Strix Halo, Linux `7.3.6-200.fc44.x86_64`, standalone `/dev/kfd` microbenchmarks — no HIP/ROCm runtime).

---

## Hardware Topology

Confirmed via `/sys/class/kfd/kfd/topology/nodes/{0,1}`, `lscpu -C`, `/proc/meminfo`, and `/sys/class/drm/card0/device/`:

| Component | Configuration |
| --- | --- |
| **GPU (`gfx1151`, node 1)** | 40 CUs · 20 WGPs · 4 Shader Arrays (10 CUs/SA) · 80 SIMDs · wave32 · max 16 waves/SIMD · max `sclk = 2900 MHz` |
| **CPU (Zen 5, node 0)** | 16 cores / 32 threads · 2 CCDs · max boost `5187 MHz` |
| **Unified DRAM** | LPDDR5X-8000, 256-bit bus (**`256.0 GB/s`** raw pin rate) · max `mclk = 1000 MHz`, `fclk = 2000 MHz`, `socclk = 1472 MHz` |
| **Addressable Pools** | `MemTotal = 124.4 GiB` (`130,482,500 KiB`) · **GTT = `124.0 GiB`** (`133,143,986,176 B`) · **VRAM carveout = `1.0 GiB`** (`1,073,741,824 B`) |

```mermaid
flowchart TD
    subgraph GPU["GPU gfx1151 (40 CUs / 20 WGPs / 4 SAs)"]
        LDS["LDS: 64 KiB/CU (2.5 MiB total) | 7.65 / 8.53 TB/s | 17.9 ns"]
        L0S["L0S scalar: 16 KiB/WGP (320 KiB total) | 408 GB/s"]
        L0V["L0V vector: 32 KiB/CU (1.25 MiB total) | 14.74 TB/s (99.3%) | 45.5 ns"]
        GL1["GL1: 256 KiB/SA (1.0 MiB total) | 1.02-2.03 TB/s | 56-73 ns"]
        GL2["GL2 unified: 2.0 MiB | 92-115 ns"]
        MALL["MALL / Infinity Cache (L3): 32.0 MiB | 1.14 TB/s (aux=2) | 195-244 ns"]
        L0V --> GL1 --> GL2 --> MALL
    end

    subgraph CPU["CPU Zen 5 (16 cores / 32 threads)"]
        CL1["L1d: 48 KiB/core (768 KiB) | 521-570 GB/s (1c) | 0.78 ns"]
        CL2["L2: 1 MiB/core (16 MiB) | 199-311 GB/s (1c), 2.96 TB/s (16c) | 2.7-4.7 ns"]
        CL3["L3: 32 MiB/CCD (64 MiB) | 1.59-2.47 TB/s (16c) | 8.2-12.2 ns"]
        CL1 --> CL2 --> CL3
    end

    DRAM["Shared LPDDR5X-8000 (256-bit, 256.0 GB/s raw pin rate)<br/>GPU-only: 232.6 GB/s | CPU-only: 98.4 GB/s | Combined: 239.85 GB/s (93.7%)"]
    MALL --> DRAM
    CL3 --> DRAM
```

---

## 1. GPU Memory Hierarchy (`strix-02`, hot clocks)

Clocks observed during sustained load: `sclk = 2862–2900 MHz`, `mclk = 1000 MHz`, `fclk = 2000 MHz`, `socclk = 1472 MHz`.

| Tier | Capacity (KFD sysfs) | Line | Bandwidth (measured) | Latency (ptr-chase, 128 B stride) |
| --- | ---: | ---: | ---: | ---: |
| **LDS** (shared / CU) | `64 KiB/CU` (`2.5 MiB` total) | — | **7.65 TB/s** read · **8.54 TB/s** write *(unchanged w/ zero waitcnt)* | **17.88 ns** (`~51.8 cycles @ 2.9 GHz`) |
| **L0S** (scalar data) | `16 KiB/WGP` (`320 KiB` total) | 64 B | **408.0 GB/s** (`80 waves, s_load_b128`; `223.4` @40, `111.7` @20) | — |
| **L0I** (instruction) | `32 KiB/WGP` (`640 KiB` total) | 128 B | — | — |
| **L0V** (vector data) | `32 KiB/CU` (`1.25 MiB` total) | 128 B | **14.69 TB/s** (`gx=40`) · **14.74 TB/s** (`gx=80`, **99.3%** of `14.85 TB/s`) | **45.5 ns** (`~132 cycles`, `4–32 KiB`) |
| **GL1** (per Shader Array) | `256 KiB/SA` (`1.0 MiB` total) | 128 B | **2.03 TB/s** (`128 KiB × 16`, 4/SA) · **1.02–1.05 TB/s** (`64 KiB × 4` or `192 KiB × 16`) | **56.1–73.2 ns** (`~163–212 cycles`, `48–256 KiB`) |
| **GL2** (unified GPU L2) | `2.0 MiB` (`2,048 KiB`) | 128 B | *(see note below)* | **92.4–114.8 ns** (`~268–333 cycles`, `512 KiB–2 MiB`) |
| **MALL / L3** (`4–32 MiB`) | `32.0 MiB` (`32,768 KiB`) | 64 B | **1.14 TB/s** read (`aux=2`, `1,142.9 GB/s`) · **1.02 TB/s** (`aux=0`) · **0.92 TB/s** write · **0.89–1.02 TB/s** copy | **194.9–218.4 ns** *(rev.)* / **231.9–244.0 ns** *(fwd.)* |
| **DRAM — GTT** (`512 MiB`) | `124.0 GiB` | — | **227.5–229.9 GB/s** linear read · **232.6 GB/s** best strided · **217.8–223.1 GB/s** write · **194.9–213.0 GB/s** copy | **168.3 ns** *(rev.)* / **196.1 ns** *(fwd.)* |
| **DRAM — VRAM carveout** (`512 MiB`) | `1.0 GiB` | — | **227.7 GB/s** read · **217.2 GB/s** write | **196.7 ns** *(identical to GTT)* |

### GPU Measurement Notes

- **Unstalled L0V vs LDS peaks (`kfd_peak_tiers`):**
  - **L0V (`16 KiB/WG`, zero waitcnt in inner loop):** **`14.69 TB/s`** (`gx=40`) and **`14.74 TB/s`** (`gx=80`) — **99.3%** of the theoretical `40 CUs × 128 B/cycle × 2.9 GHz = 14.85 TB/s` ceiling.
  - **LDS (`16 KiB/WG`, both pipelined and zero-waitcnt):** **`7.64–7.65 TB/s`** read and **`8.53–8.54 TB/s`** write (`~66 / 74 B/cycle/CU`). Removing `s_waitcnt` did *not* raise BW — LDS is **`1.93×` lower bandwidth** than L0V on `gfx1151`, while offering **`2.5×` lower latency** (`17.9 ns` vs `45.5 ns`).
- **MALL `aux` cache-hint cliff (`15.0 MiB` effective working set, `kfd_peak_tiers`):**
  | Kernel (`raw_buffer_load_b128`) | `aux` | `gx=160` | `gx=320` | Effect |
  | --- | ---: | ---: | ---: | --- |
  | `k_mall_aux0` | `0` (normal) | `814.0 GB/s` | `1,016.1 GB/s` | Hits MALL |
  | **`k_mall_aux2`** | **`2` (`SLC`)** | **`1,120.2 GB/s`** | **`1,142.9 GB/s`** | **Best MALL hit (`+12.5%` vs `aux=0`)** |
  | **`k_mall_aux4`** | **`4` (`DLC`)** | **`216.6 GB/s`** | **`220.2 GB/s`** | **Bypasses MALL (`-5.2×`)** |
  | **`k_mall_aux6`** | **`6` (`SLC\|DLC`)** | **`237.6 GB/s`** | **`249.7 GB/s`** | **Bypasses MALL (`-4.58×`)** |
- **GL2 (`1–2 MiB`) raw loop caveat:** in tight repeated-read/write loops with `buf ≤ 2 MiB`, the working set fits inside aggregate `L0V`/`GL1` or register/cache reuse produces inflated apparent BW numbers; those rows are excluded above. At `4–32 MiB` (`kfd_mem_map_fix`, exact `4*stride` multiple byte count), MALL bandwidth stabilizes cleanly at **`1,006–1,027 GB/s` read**, **`915–932 GB/s` write**, and **`889–1,022 GB/s` copy**.
- **L0V overflow cliff:** `16 KiB/WG × 160` (`2.5 MiB` private working set across 40 CUs, `2×` the `1.25 MiB` aggregate L0V) collapses from **`12.86 TB/s`** (`× 80`) to **`844.5 GB/s`** (`× 160`).
- **MALL vs DRAM pointer-chase latency:** in **both** forward (`4 KiB → 256 MiB`) and reverse (`256 MiB → 4 KiB`) Sattolo single-cycle sweeps, `4–32 MiB` measured *higher* latency than `256 MiB`:
  - Forward: `4–32 MiB = 231.9–244.0 ns`, `48 MiB = 229.7 ns`, `64 MiB = 220.5 ns`, `128 MiB = 205.3 ns`, `256 MiB = 196.1 ns` (VRAM `256 MiB = 196.7 ns`).
  - Reverse (hot clocks): `4–32 MiB = 194.9–218.4 ns`, `64 MiB = 185.0 ns`, `256 MiB = 168.3 ns`.
  - Exact cache-size knees still match KFD sysfs precisely: **`32 KiB`** (L0V → GL1: `45.5 → 73.2 ns`), **`256 KiB`** (GL1 → GL2: `56.1 → 106.7 ns`), **`2 MiB`** (GL2 → MALL: `97.9–114.8 → 218.4–231.9 ns`).

---

## 2. CPU Memory Hierarchy (Zen 5, `strix-02`, AVX-512)

| Tier | Capacity | 1-Core Read BW | 16-Core BW | 1-Core Latency (64 B stride) |
| --- | ---: | ---: | ---: | ---: |
| **L1d** | `48 KiB/core` (`768 KiB`, 12-way) | **520.7–570.0 GB/s** (`32–48 KiB`) | — | **0.78 ns** (`16–48 KiB`) |
| **L2** | `1 MiB/core` (`16 MiB`, 16-way) | **199.4–311.0 GB/s** (`256 KiB–1 MiB`) | **2,964.8 GB/s** read (`512 KiB`) | **2.73–3.08 ns** (`64–512 KiB`) · `4.65 ns` @1 MiB |
| **L3** | `32 MiB/CCD` (`64 MiB`, 16-way) | **91.7–107.4 GB/s** (`16–32 MiB`) | **2,471.0 GB/s** (`8 MiB`) · **1,593.0 GB/s** (`32 MiB`) | **8.16–12.21 ns** (`2–16 MiB`) · `41.25 ns` @32 MiB |
| **DRAM** | `124.4 GiB` *(shared pool)* | **41.2 GB/s** (`512 MiB`) | **98.4 GB/s** read · **97.1 GB/s** norm write · **114.0 GB/s** NT write · **147.2 GB/s** NT copy | **150.73 ns** (`256 MiB`) |

---

## 3. Bare-Metal DRAM Ceiling & `CPU + GPU` Combined

`512 MiB` buffers (`16×` MALL size), hardware GPU timestamps, median of 10 runs (`kfd_stream_bw`):

| Pattern (`512 MiB`) | `strix-02` | `strix-01` |
| --- | ---: | ---: |
| `read_stride_4352 B` (`4096 + 256`, MoE BF16) | **232.14 GB/s** | **232.59 GB/s** |
| `read_stride_2176 B` (`q8_0` exact row) | 231.59 GB/s | 232.06 GB/s |
| `read_global_b128` (`gx=1280`) | 229.40–229.91 GB/s | 230.77 GB/s |
| `read_aux6` (`slc+dlc`, `gx=1280/2048`) | 226.68 GB/s | 229.17 GB/s |
| `alloc_vram` (`aux=6`, `gx=1024`) | 225.88 GB/s | 226.04 GB/s |
| `write_norm` (`512 MiB`) | 221.58–221.94 GB/s | **223.06 GB/s** |
| `write_slc` (`512 MiB`, non-temporal) | 217.91 GB/s | 218.54 GB/s |
| `copy_norm` (`R+W = 1 GiB`) | 211.05–211.42 GB/s | **213.02 GB/s** |

### Combined CPU + GPU Concurrent DRAM Read (`2 × 512 MiB` separate buffers, `strix-02`)

| Scenario | Measured BW | % of `256.0 GB/s` Raw Pin Rate |
| --- | ---: | ---: |
| GPU alone (read) | `227.5–232.6 GB/s` | `88.9–90.9%` |
| CPU 16c alone (read) | `98.4 GB/s` | `38.4%` |
| **GPU + CPU simultaneous (read)** | `184.61 + 55.24 =` **`239.85 GB/s`** | **`93.7%`** |

The GPU-only `~232.6 GB/s` ceiling is **not** a hard DRAM pin ceiling: the memory controller delivers **`239.85 GB/s`** when CPU and GPU stream concurrently.

---

## 4. LPDDR5X 4 KB Stride Aliasing

Two different `aux=6` strided-read patterns on `512 MiB`:

### Pattern A — Multi-row same-column (`kfd_stream_bw`, mimics MoE BF16)

1 wave reads **4 rows** separated by `row_stride_bytes` at the **same** 128 B column step:

| `row_stride_bytes` | `strix-02` | `strix-01` | vs `4352 B` |
| --- | ---: | ---: | ---: |
| `2176 B` (`q8_0`) | `231.59 GB/s` | `232.06 GB/s` | `~0%` |
| `3968 B` (`4096 - 128`) | `225.83 GB/s` | `227.12 GB/s` | `-2.4%` |
| **`4096 B` (exact 4 KB)** | **`99.15–101.75 GB/s`** | **`101.82 GB/s`** | **`-56% to -57%`** |
| **`4160 B` (`4096 + 64`)** | **`153.82 GB/s`** | **`154.83 GB/s`** | **`-34%`** |
| `4224 B` (`4096 + 128`) | `227.46 GB/s` | `228.26 GB/s` | `-1.9%` |
| **`4352 B` (`4096 + 256`)** | **`232.14 GB/s`** | **`232.59 GB/s`** | **peak** |
| **`8192 B` (exact 8 KB)** | **`102.82 GB/s`** | **`100.32 GB/s`** | **`-56% to -57%`** |

### Pattern B — Single-row contiguous sweep (`kfd_mem_map`, `strix-02`)

1 wave sweeps `32 × 16 B = 512 B` along a single row before advancing to the next row:
- `2176 B`: `225.57 GB/s` · `3968 B`: `195.68 GB/s` · `4096 B`: `192.43 GB/s` · `4160 B`: `192.62 GB/s` · `4224 B`: `199.04 GB/s` · `8192 B`: `193.04 GB/s`.
- Still `-15%` at power-of-two/large strides compared to `2176 B`, confirming that the catastrophic `-57%` collapse specifically occurs when **multiple active rows in flight hit the same `+4096 B` / `+8192 B` column offset simultaneously**.

---

## 5. Power, Thermal & DPM Verification (Why It Is *Not* Throttling)

Both hosts run `/etc/systemd/system/ds41-power.service` at boot:

```bash
/usr/local/bin/ryzenadj --stapm-limit=120000 --fast-limit=160000 --slow-limit=140000 --tctl-temp=85
```

Live SMU PM table (`/sys/kernel/ryzen_smu_drv/pm_table`, version `0c026400`, read on `strix-02` during streaming DRAM load) confirms **none** of the limits are reached:

| Field (`pm_table` offset) | Active Limit | During DRAM Stream | Headroom |
| --- | ---: | ---: | ---: |
| STAPM (`0x000 / 0x004`) | `120.0 W` | `9.8 W` | 92% free |
| PPT Fast (`0x008 / 0x00c`) | `160.0 W` | `72.3 W` | 55% free |
| PPT Slow (`0x010 / 0x014`) | `140.0 W` | `13.0 W` | 91% free |
| Limit `0x018 / 0x01c` | `70.0` | `0.0` | 100% free |
| Limit `0x030 / 0x034` | `160.0` | `35.9` | 78% free |
| Limit `0x038 / 0x03c` | `80.0` | `5.4` | 93% free |
| Limit `0x040 / 0x044` | `40.0` | `11.5` | 71% free |
| Temps (`0x048..0x064`) | `85.0 °C` | `43.9–53.9 °C` | **31 °C below cap** |

Back-to-back 4-run check on `strix-02` (`45–59 °C`, `15–73 W`): `read_stride_4352 B` stayed flat from cold Run 1 (`231.93 GB/s`) through full-clock Run 3 (`232.07 GB/s`) and Run 4 (`232.00 GB/s`).

**DPM ramp caveat:** `power_dpm_force_performance_level` is set to `auto` on both hosts. From idle, `mclk` takes **~1 s** to step `400 → 800 → 1000 MHz`, and `fclk` takes **~2–3 s** to step `1000 → 1700 → 2000 MHz` (`socclk` `600 → 1472 MHz`). Short microbenchmarks without GPU warmup can observe slightly lower clocks.

---

## Key Design Takeaways for `ggml-kfd`

1. **Keep hot working sets under `30 MiB` (`MALL`) and NEVER set `DLC` (`aux=4/6`) on reusable data:** `aux=2 (SLC)` hits **`1,142.9 GB/s`** (`~4.9×` DRAM), while `aux=4/6` collapses MALL reads to **`220–250 GB/s` (`-4.58×`)**.
2. **Use `STREAM_DLC (aux=4)` on large cold streaming weights (`>> 32 MiB`):** confirmed via `llvm-objdump` (`aux=0` normal, `aux=2` `slc`, `aux=4` `dlc`, `aux=6` `slc|dlc`) and end-to-end sweeps on `strix-02`. On `>> 32 MiB` streaming graphs, `aux=4` bypasses GL1 while keeping `slc=0` for GL2/MALL header coalescing, outperforming `aux=0`, `aux=2`, and `aux=6` across `Qwen4-35B-A3B` and `Qwen3.5-0.8B` (see [kfd-v2-architecture.md](kfd-v2-architecture.md)). Let the in-process tuner pick among `aux=2`, `aux=4`, and `aux=6` per model and per shape.
3. **Use `L0V` for pure read-bandwidth, `LDS` for low latency & cross-thread sharing:** `L0V` hits **`14.74 TB/s`** (`99.3%`), nearly `2×` faster than `LDS` (`7.65 / 8.54 TB/s`), whereas `LDS` is `2.5×` lower latency (`17.9 vs 45.5 ns`) and supports arbitrary sharing across a WG.
4. **Avoid `4096 B` / `8192 B` multi-row same-column strides:** staggering/padding row stride by `+128 B` or `+256 B` (or keeping waves sweeping along a single row) recovers **`~100 → 228–232 GB/s`**.
5. **Do not bother with `alloc_vram`:** the `1 GiB` carveout is physically identical to `GTT` (`227.7 vs 227.5 GB/s`, `196.7 vs 196.1 ns`).
6. **Target `232.6 GB/s` as the GPU-only DRAM roofline** (`90.9%` of raw `256.0 GB/s`), not `250 GB/s`, and always warm up GPU clocks before short microbenchmarks while DPM is `auto`.
7. **Prefer normal stores over non-temporal stores on pure DRAM writes:** `write_norm` (`221.6–223.1 GB/s`) beats `write_slc` (`217.9–218.5 GB/s`). On `GDN` state stores (`35B` models), `aux=4` (`dlc`) still beats `aux=0` (`+0.39` to `+1.13 t/s`) by avoiding GL1 thrashing across consecutive layers.
8. **Avoid overflowing per-CU `L0V` (`32 KiB/CU`):** crossing `1.25 MiB` total private working set drops read BW by **`~15×`** (`12.86 TB/s → 844.5 GB/s`).
