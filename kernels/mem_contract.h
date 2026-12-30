#pragma once
/*
 * kfd-v2 typed memory contract for gfx1151 (Strix Halo).
 *
 * Replaces scattered magic aux constants (0/2/4/6) and blind LDS staging with
 * compile-time checked memory roles backed by measured silicon behavior:
 *   - MALL (32 MiB): aux=2 (slc) = 1,142.9 GB/s vs aux=4/6 (dlc) = 220-250 GB/s (-4.6x!)
 *   - L0V  (32 KiB/CU): 14.74 TB/s (99.3% peak), 1.93x faster than LDS for read-only
 *   - LDS  (64 KiB/CU): 7.65/8.54 TB/s @ 17.9 ns (2.5x lower latency, cross-thread sharing)
 *   - DRAM write: normal store (223.1 GB/s) beats non-temporal write_slc (218.5 GB/s)
 */

#ifndef __AMDGCN__
#define KFD_MEM_HOST_ONLY 1
#endif

typedef unsigned int  kfd_u32;
typedef unsigned long kfd_u64;
typedef int           kfd_i32x4 __attribute__((ext_vector_type(4)));
typedef kfd_u32       kfd_u32x4 __attribute__((ext_vector_type(4)));

/* Hardware capacities (bytes per CU) verified from KFD sysfs node 1. */
#define KFD_HW_L0V_BYTES_PER_CU  (32u * 1024u)
#define KFD_HW_LDS_BYTES_PER_CU  (64u * 1024u)
#define KFD_HW_MALL_BYTES        (32u * 1024u * 1024u)
#define KFD_HW_MALL_BUDGET_BYTES (30u * 1024u * 1024u)

/* Memory residency roles assigned by ResidencyPlanner / autotuner (never guessed per-kernel!). */
#define KFD_ROLE_NORMAL       0
#define KFD_ROLE_MALL_PIN     1
#define KFD_ROLE_STREAM_COLD  2
#define KFD_ROLE_L0V_RO       3
#define KFD_ROLE_LDS_COOP     4
#define KFD_ROLE_STREAM_DLC   5

/* Verified gfx1151 raw_buffer_load `aux` modifier encoding (confirmed via llvm-objdump).
 *   - aux=0: normal (GL1+GL2+MALL default)
 *   - aux=2 (slc): MALL_PIN -> 1,142.9 GB/s on 15 MiB MALL
 *   - aux=4 (dlc): STREAM_DLC -> measured #1 on >>32 MiB streaming (beats 0/2/6 by +0.2..+8.6 t/s!)
 *   - aux=6 (slc|dlc): STREAM_COLD -> bypasses both GL1 and MALL
 * DLC (aux=4/6) remains forbidden on KFD_ROLE_MALL_PIN (-4.6x MALL cliff!). */
#define KFD_AUX_NORMAL  0u   /* no modifier */
#define KFD_AUX_MALL    2u   /* slc         -> 1,142.9 GB/s on 15 MiB MALL */
#define KFD_AUX_DLC     4u   /* dlc         -> streaming GL1-bypass, preserves GL2/MALL coalescing */
#define KFD_AUX_STREAM  6u   /* slc dlc     -> cold streaming >> 32 MiB */

#define KFD_AUX_FOR_ROLE(ROLE) \
    (((ROLE) == KFD_ROLE_MALL_PIN) ? KFD_AUX_MALL : \
     (((ROLE) == KFD_ROLE_STREAM_DLC) ? KFD_AUX_DLC : \
      (((ROLE) == KFD_ROLE_STREAM_COLD) ? KFD_AUX_STREAM : KFD_AUX_NORMAL)))

/* Compile-time assertions enforcing the measured hardware contract. */
#define KFD_ASSERT_MALL_AUX_SAFE(ROLE, AUX) \
    _Static_assert(!((ROLE) == KFD_ROLE_MALL_PIN && (((AUX) & 4u) != 0u)), \
        "kfd-v2 contract violation: DLC bit (aux=4/6) bypasses MALL (-4.6x) on KFD_ROLE_MALL_PIN!")

#define KFD_ASSERT_NO_BARE_DLC(AUX) \
    _Static_assert((AUX) == 0u || (AUX) == 2u || (AUX) == 4u || (AUX) == 6u, \
        "kfd-v2 contract violation: unsupported aux modifier!")

#define KFD_ASSERT_L0V_BUDGET(BYTES) \
    _Static_assert((unsigned)(BYTES) <= KFD_HW_L0V_BYTES_PER_CU, \
        "kfd-v2 contract violation: L0V_RO working set exceeds 32 KiB/CU (15x cliff!)")

#define KFD_ASSERT_LDS_BUDGET(BYTES) \
    _Static_assert((unsigned)(BYTES) <= KFD_HW_LDS_BYTES_PER_CU, \
        "kfd-v2 contract violation: LDS_COOP working set exceeds 64 KiB/CU!")

#ifndef KFD_MEM_HOST_ONLY

static inline __amdgpu_buffer_rsrc_t kfd_mk_rsrc(const void * ptr, kfd_u32 size_bytes) {
    kfd_u64 addr = (kfd_u64)ptr;
    return __builtin_amdgcn_make_buffer_rsrc((void *)addr, 0, size_bytes, 0x31004000u);
}

/* 1. MALL-pinned load (aux=2, slc). Use for reused tensors <= 30 MiB. */
static inline kfd_u32x4 kfd_load_mall_b128(__amdgpu_buffer_rsrc_t r, kfd_u32 voff, kfd_u32 soff) {
    KFD_ASSERT_MALL_AUX_SAFE(KFD_ROLE_MALL_PIN, KFD_AUX_MALL);
    return (kfd_u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)voff, (int)soff, KFD_AUX_MALL);
}

/* 2. Cold streaming load (aux=6, slc|dlc). Use ONLY for single-use / >> 32 MiB tensors. */
static inline kfd_u32x4 kfd_load_cold_b128(__amdgpu_buffer_rsrc_t r, kfd_u32 voff, kfd_u32 soff) {
    return (kfd_u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)voff, (int)soff, KFD_AUX_STREAM);
}

/* 3. Role-generic load: specialized at compile time, zero runtime branch. */
#define kfd_load_role_b128(ROLE, R, VOFF, SOFF) \
    ((kfd_u32x4)__builtin_amdgcn_raw_buffer_load_b128((R), (int)(VOFF), (int)(SOFF), KFD_AUX_FOR_ROLE(ROLE)))

/* 4. Read-only L0V broadcast/reuse load (14.74 TB/s, no LDS staging!). */
static inline kfd_u32x4 kfd_load_l0v_b128(const kfd_u32x4 * ptr) {
    return *ptr;
}

/* 5. Streaming DRAM write: normal store (223.1 GB/s) beats write_slc (218.5 GB/s). */
static inline void kfd_store_stream_b128(kfd_u32x4 * dst, kfd_u32x4 val) {
    *dst = val;
}

/* 6. Workgroup LDS barrier on gfx1151 (RDNA3): wait for this wave's LDS stores
 *    to commit BEFORE s_barrier so other waves cannot read stale s_part/tile data. */
#define KFD_LDS_BARRIER() __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory")

#endif /* KFD_MEM_HOST_ONLY */
