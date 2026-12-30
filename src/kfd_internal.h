#pragma once

#include "kfd_runtime.h"
#include "kfd_config.h"
#include "kfd_sidecar_registry.h"
#include "kfd_tuning.h"
#include "kfd_autotune.h"
#include "kfd_c11.h"
#include "kfd_pack.h"
#include "kfd_tree_ctx.h"
#include "kfd_v2_bridge.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <map>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#if defined(__x86_64__)
#include <immintrin.h>
#endif


static inline void nt_memcpy_to_gtt(void* dst_p, const void* src_p, size_t n) {
#if defined(__x86_64__) && defined(__AVX2__)
    if (n >= 256u) {
        uint8_t* d = static_cast<uint8_t*>(dst_p);
        const uint8_t* s = static_cast<const uint8_t*>(src_p);
        size_t head = (32u - (reinterpret_cast<uintptr_t>(d) & 31u)) & 31u;
        if (head) { std::memcpy(d, s, head); d += head; s += head; n -= head; }
        size_t n128 = n & ~127u;
        for (size_t i = 0; i < n128; i += 128) {
            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i));
            __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 32));
            __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 64));
            __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 96));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i), v0);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i + 32), v1);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i + 64), v2);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i + 96), v3);
        }
        d += n128; s += n128; n -= n128;
        if (n) std::memcpy(d, s, n);
        _mm_sfence();
        return;
    }
#endif
    std::memcpy(dst_p, src_p, n);
}

static inline void nt_flush_edges(uint8_t* p, size_t n) {
#if defined(__x86_64__) && defined(__AVX2__)
    if (!p || n == 0u) return;
    if (n < 256u) {
        for (size_t off_c = 0; off_c < n; off_c += 64u) _mm_clflush(p + off_c);
        _mm_clflush(p + n - 1u);
        return;
    }
    _mm_clflush(p);
    const size_t tail_lo = (n > 160u ? (n - 160u) : 0u) & ~size_t(63u);
    for (size_t off_c = tail_lo; off_c < n; off_c += 64u) _mm_clflush(p + off_c);
    _mm_clflush(p + n - 1u);
#else
    (void)p; (void)n;
#endif
}


extern "C" ggml_backend_reg_t ggml_backend_init(void);

namespace kfd_backend {

constexpr size_t KFD_BUFFER_ALIGNMENT = 4096;
constexpr float KFD_PI = 3.14159265358979323846f;

// Authoritative index of all universal graph fusion kinds (0..59)
enum FuseKind : int {
    FK_NONE                  = 0,
    FK_RMS_NORM_MUL          = 1,  // RMS_NORM + MUL(w) [+ direct B-pack]
    FK_SILU_MUL              = 2,  // SILU(x) * y
    FK_MM_ADD                = 3,  // MUL_MAT(M<=8) + ADD(res/bias1d)
    FK_SIGMOID_MUL           = 4,  // SIGMOID(x) * y
    FK_SCALE_UNARY           = 5,  // SCALE + UNARY
    FK_UNARY_SCALE           = 6,  // UNARY + SCALE
    FK_ADD_RMS_NORM          = 7,  // ADD + RMS_NORM (legacy)
    FK_MM_SWIGLU             = 8,  // Dense Gate+Up+SwiGLU (M=1, incl. BF16 zip3c & W14D quants)
    FK_MOE_SWIGLU_M1         = 9,  // MoE Gate+Up+SwiGLU (M=1, legacy Q8/Q4_K/BF16/F16)
    FK_MOE_SWIGLU_WMMA       = 10, // MoE Gate+Up+SwiGLU (Prefill WMMA)
    FK_GDN_NORM              = 11, // GDN + RMS_NORM + MUL
    FK_MM_QKV_M1             = 12, // Shared-input 3-way Q/K/V MUL_MAT (M=1)
    FK_MM_DUAL_M1            = 13, // Shared-input 2-way MUL_MAT (M=1)
    FK_MOE_DOWN_WSUM_M1      = 14, // MoE Down + MUL(probs) + ADD-chain (M=1)
    FK_MOE_DOWN_WSUM_M2_8    = 15, // MoE Down + MUL(probs) + ADD-chain (M=2..8)
    FK_ROUTER_SOFTMAX_TOPK   = 16, // MoE Router SOFT_MAX + ARGSORT + GET_ROWS + NORM
    FK_MM_ADD_M2_8_BF16      = 17, // Prefill BF16 MUL_MAT + direct B-pack
    FK_ROPE_SET_ROWS         = 18, // ROPE + SET_ROWS (KV cache write)
    FK_HC_PRE_MM             = 19, // DSV4_HC_PRE + MUL_MAT
    FK_CONV_STATE_SILU_ADJ   = 20, // Adjacent CONCAT + CPY(state) + SSM_CONV + SILU
    FK_MM_BIAS_RES           = 21, // MUL_MAT + ADD + ADD
    FK_HC_POST_RMS           = 22, // DSV4_HC_POST + RMS_NORM + MUL
    FK_HC_POST_SHEXP         = 23, // Shared-expert + DSV4_HC_POST + RMS_NORM + MUL
    FK_RMS_ROPE_SET_ROWS     = 24, // RMS_NORM + MUL + ROPE + SET_ROWS
    FK_RMS_SIGMOID           = 25, // RMS_NORM + MUL + SIGMOID
    FK_ADD_ADD               = 26, // 3-input ADD + ADD
    FK_MM_GDN_BETA_ALPHA     = 27, // MUL_MAT + GDN alpha/beta post-act
    FK_RMS_MUL_PACK          = 28, // RMS_NORM + MUL + direct B-pack (BF16)
    FK_MOE_DOWN_WSUM_WMMA    = 29, // MoE Down + Probs + WSum (Prefill WMMA)
    FK_CONV_2D_WMMA          = 30, // IM2COL + MUL_MAT + PERMUTE + CONT -> Direct Conv2D WMMA
    FK_CONV_3D_WMMA          = 31, // IM2COL_3D + MUL_MAT + PERMUTE + CONT -> Direct Conv3D WMMA
    FK_FA_GATE_MUL           = 32, // FLASH_ATTN_EXT + SIGMOID/SILU(gate) + MUL
    FK_HC_POST_ONLY          = 33, // DSV4_HC_POST standalone fused chain
    FK_MEGA_MOE_ROUTER       = 34, // Mega-MoE Router (F32 MM + Softmax + TopK + Norm)
    FK_MEGA_GDN              = 36, // Mega-GDN persistent state fusion
    FK_CONV_PF_NONADJ        = 37, // Non-adjacent Prefill CONCAT + CPY + SSM_CONV + SILU
    FK_HC_POST_SIG_RMS       = 38, // SIGMOID + SCALE + DSV4_HC_POST + RMS_NORM + MUL
    FK_SHEXP_HC_POST_DOWN    = 39, // Merged Shared-Expert + HC_POST + Down
    FK_GDN_BETA_ALPHA_POST   = 40, // Standalone GDN alpha/beta 4-in-1 post-act
    FK_HC_POST_DOWN          = 41, // Merged HC_POST + Down
    FK_MOE_GLU               = 42, // Universal MoE Gate+Up+(Bias)+ALL-7 GLU (ALL 20 quants: M=1..8 & WMMA)
    FK_MOE_DOWN              = 44, // Universal MoE Down+(Bias)+(Scale)+Probs+WSum (ALL 20 quants: M=1..8 & WMMA)
    FK_W13C_MXFP4_DOWN_WMMA  = 46, // W13C MXFP4 MoE Down+(Bias)+Probs+WSum (BN=16..128 WMMA)
    FK_W13A_SMALL_F32_MM_ADD = 47, // W13A Small F32 MUL_MAT(K,N<=16) + ADD
    FK_W13A_DUAL_F32_MM_ADD  = 48, // W13A Non-adjacent Dual F32 MUL_MAT(K,N<=4) + ADD
    FK_W13F_RMS_MUL_ADD      = 49, // W13F RMS_NORM + MUL(w) + ADD(res)
    FK_W13F_ADD_RMS_MUL      = 50, // W13F ADD(a,b) + RMS_NORM + MUL(w) (dual-output)
    FK_W13F_ELEM_CHAIN       = 51, // W13F 2..6-op F32 elementwise chain
    FK_W14A_NORM_MUL_ADD     = 52, // W14A LayerNorm NORM + MUL(w) [+ ADD(b)] [+ direct B-pack]
    FK_W14A_MM_BIAS_ACT      = 53, // W14A MUL_MAT(M=1..4) [+ ADD(bias)] + GELU/GELU_QUICK/SILU
    FK_W14A_ADD_BIAS_ACT_RES = 54, // W14A ADD(x,bias1d) + UNARY(act) [+ B-pack] OR + ADD(res)
    FK_W14A_CONV_BIAS_SILU   = 55, // W14A CONCAT + CPY(state) + SSM_CONV [+ ADD(bias1d)] [+ SILU]
    FK_SSM_SCAN_CPY          = 56, // SSM_SCAN(K=1) + immediate state CPY (writes final_state directly to state_dst!)
};

static inline uint32_t kfd_w13c_tile_bn(uint32_t avg_tok, uint32_t n) {
    if (avg_tok <= 80u || n < 128u) return 64u;
    return 128u;
}
struct W14dTypeInfo {
    const char* sfx;
    uint32_t k_mask;
    uint32_t k_shift;
    uint32_t step_shift;
    uint32_t blk_bytes;
    uint32_t m1_rows;
    uint32_t m4_rows;
    bool has_m1;
    bool has_swiglu;
};
static inline W14dTypeInfo w14d_type_info(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_1:    return {"q4_1",     31u, 5u, 4u,  20u, 2u, 4u, true,  true};
        case GGML_TYPE_Q5_0:    return {"q5_0",     31u, 5u, 4u,  22u, 2u, 4u, true,  true};
        case GGML_TYPE_Q5_1:    return {"q5_1",     31u, 5u, 4u,  24u, 2u, 4u, false, false};
        case GGML_TYPE_IQ4_NL:  return {"iq4_nl",   31u, 5u, 4u,  18u, 2u, 4u, true,  true};
        case GGML_TYPE_TQ2_0:   return {"tq2_0",   255u, 8u, 2u,  66u, 2u, 4u, true,  true};
        case GGML_TYPE_TQ1_0:   return {"tq1_0",   255u, 8u, 2u,  54u, 2u, 2u, true,  true};
        case GGML_TYPE_Q2_K:    return {"q2_k",    255u, 8u, 2u,  84u, 2u, 4u, true,  true};
        case GGML_TYPE_Q3_K:    return {"q3_k",    255u, 8u, 2u, 110u, 2u, 4u, true,  true};
        case GGML_TYPE_IQ4_XS:  return {"iq4_xs",  255u, 8u, 2u, 136u, 4u, 4u, true,  true};
        case GGML_TYPE_Q4_K:    return {"q4_k",    255u, 8u, 2u, 144u, 2u, 2u, false, false};
        case GGML_TYPE_Q5_K:    return {"q5_k",    255u, 8u, 2u, 176u, 2u, 2u, false, false};
        case GGML_TYPE_Q6_K:    return {"q6_k",    255u, 8u, 2u, 210u, 2u, 2u, false, false};
        case GGML_TYPE_IQ2_XXS: return {"iq2_xxs", 255u, 8u, 2u,  66u, 1u, 4u, true,  false};
        case GGML_TYPE_IQ2_XS:  return {"iq2_xs",  255u, 8u, 2u,  74u, 2u, 4u, true,  true};
        case GGML_TYPE_IQ2_S:   return {"iq2_s",   255u, 8u, 2u,  82u, 2u, 2u, true,  false};
        case GGML_TYPE_IQ3_XXS: return {"iq3_xxs", 255u, 8u, 2u,  98u, 1u, 4u, true,  true};
        case GGML_TYPE_IQ3_S:   return {"iq3_s",   255u, 8u, 2u, 110u, 1u, 4u, true,  false};
        case GGML_TYPE_IQ1_S:   return {"iq1_s",   255u, 8u, 2u,  50u, 2u, 2u, true,  false};
        case GGML_TYPE_IQ1_M:   return {"iq1_m",   255u, 8u, 2u,  56u, 2u, 2u, true,  false};
        case GGML_TYPE_Q1_0:    return {"q1_0",    127u, 7u, 3u,  18u, 2u, 2u, true,  true};
        case GGML_TYPE_Q2_0:    return {"q2_0",     63u, 6u, 4u,  18u, 2u, 2u, true,  true};
        case GGML_TYPE_PTQ1_0:  return {"ptq1_0",  127u, 7u, 3u,  28u, 2u, 2u, true,  true};
        default:                return {nullptr,     0u, 0u, 0u,   0u, 0u, 0u, false, false};
    }
}
static inline bool w14d_wmma_sfx_ok(const char* sfx) {
    if (!sfx) return false;
    return std::strcmp(sfx, "q2_k") == 0 || std::strcmp(sfx, "tq2_0") == 0 ||
           std::strcmp(sfx, "iq2_xxs") == 0 || std::strcmp(sfx, "iq2_xs") == 0 ||
           std::strcmp(sfx, "iq2_s") == 0 || std::strcmp(sfx, "iq3_xxs") == 0 ||
           std::strcmp(sfx, "iq3_s") == 0 || std::strcmp(sfx, "iq1_s") == 0 ||
           std::strcmp(sfx, "iq1_m") == 0;
}
static inline bool w14d_type_ok(ggml_type t, uint32_t k, bool need_m1, bool need_swiglu) {
    const W14dTypeInfo ti = w14d_type_info(t);
    if (!ti.sfx || k == 0u || (k & ti.k_mask) != 0u) return false;
    if (need_swiglu) {
        if (!ti.has_m1 || !ti.has_swiglu) return false;
    } else if (!need_m1) {
        if (t != GGML_TYPE_Q4_K && t != GGML_TYPE_Q5_K && t != GGML_TYPE_Q6_K &&
            t != GGML_TYPE_Q5_1 && t != GGML_TYPE_TQ2_0 && t != GGML_TYPE_IQ3_S) return false;
    } else {
        if (!ti.has_m1) return false;
    }
    return static_cast<uint64_t>(k >> ti.k_shift) * ti.blk_bytes <= 0x7fffffffULL;
}
static inline bool w14d_prec_ok(const ggml_tensor* mm) {
    if (!mm) return false;
    int32_t v = 0;
    std::memcpy(&v, mm->op_params, sizeof(v));
    return v != GGML_PREC_F32;
}
static inline bool kfd_moe_wmma_kquant(ggml_type t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K;
}
static inline bool moe_has_ded_glu_m1_wmma(ggml_type t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K ||
           t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q5_1 ||
           t == GGML_TYPE_MXFP4 || t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ3_S;
}
static inline bool moe_has_ded_dn_m1_wmma(ggml_type t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K ||
           t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q5_1 ||
           t == GGML_TYPE_MXFP4 || t == GGML_TYPE_IQ4_XS;
}
static inline bool moe_has_ded_glu_m4(ggml_type t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q8_0 ||
           t == GGML_TYPE_MXFP4 || t == GGML_TYPE_IQ2_S;
}
static inline bool moe_has_ded_dn_m4(ggml_type t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q8_0 ||
           t == GGML_TYPE_Q5_1 || t == GGML_TYPE_MXFP4 ||
           t == GGML_TYPE_IQ4_XS;
}
static inline bool moe_core5_quant_ok(ggml_type t, uint32_t k, uint64_t addr_stride_or) {
    if (k == 0u) return false;
    switch (t) {
        case GGML_TYPE_Q4_K:  return (k & 255u) == 0u && (addr_stride_or & 1u) == 0u &&
                                     static_cast<uint64_t>(k >> 8) * 144u <= 0x7fffffffULL;
        case GGML_TYPE_Q5_1:  return (k & 31u)  == 0u && (addr_stride_or & 1u) == 0u &&
                                     static_cast<uint64_t>(k >> 5) * 24u <= 0x7fffffffULL;
        case GGML_TYPE_Q8_0:  return (k & 31u)  == 0u && (addr_stride_or & 1u) == 0u &&
                                     static_cast<uint64_t>(k >> 5) * 34u <= 0x7fffffffULL;
        case GGML_TYPE_Q4_0:  return (k & 31u)  == 0u && (addr_stride_or & 1u) == 0u &&
                                     static_cast<uint64_t>(k >> 5) * 18u <= 0x7fffffffULL;
        case GGML_TYPE_MXFP4: return (k & 31u)  == 0u &&
                                     static_cast<uint64_t>(k >> 5) * 17u <= 0x7fffffffULL;
        default: return false;
    }
}
static inline bool moe_ext15_quant_ok(ggml_type t, uint32_t k) {
    if (k == 0u) return false;
    switch (t) {
        case GGML_TYPE_Q4_1:    return (k & 31u)  == 0u && static_cast<uint64_t>(k >> 5) * 20u  <= 0x7fffffffULL;
        case GGML_TYPE_Q5_0:    return (k & 31u)  == 0u && static_cast<uint64_t>(k >> 5) * 22u  <= 0x7fffffffULL;
        case GGML_TYPE_IQ4_NL:  return (k & 31u)  == 0u && static_cast<uint64_t>(k >> 5) * 18u  <= 0x7fffffffULL;
        case GGML_TYPE_Q2_K:    return (k & 255u) == 0u && static_cast<uint64_t>(k >> 8) * 84u  <= 0x7fffffffULL;
        case GGML_TYPE_Q3_K:    return (k & 255u) == 0u && static_cast<uint64_t>(k >> 8) * 110u <= 0x7fffffffULL;
        case GGML_TYPE_IQ4_XS:  return (k & 255u) == 0u && static_cast<uint64_t>(k >> 8) * 136u <= 0x7fffffffULL;
        case GGML_TYPE_IQ1_S:   return (k & 255u) == 0u && static_cast<uint64_t>(k >> 8) * 50u  <= 0x7fffffffULL;
        case GGML_TYPE_IQ1_M:   return (k & 255u) == 0u && static_cast<uint64_t>(k >> 8) * 56u  <= 0x7fffffffULL;
        case GGML_TYPE_IQ2_XXS: return (k & 255u) == 0u && static_cast<uint64_t>(k >> 8) * 66u  <= 0x7fffffffULL;
        case GGML_TYPE_IQ2_XS:  return (k & 255u) == 0u && static_cast<uint64_t>(k >> 8) * 74u  <= 0x7fffffffULL;
        case GGML_TYPE_IQ2_S:   return (k & 255u) == 0u && static_cast<uint64_t>(k >> 8) * 82u  <= 0x7fffffffULL;
        case GGML_TYPE_IQ3_XXS: return (k & 255u) == 0u && static_cast<uint64_t>(k >> 8) * 98u  <= 0x7fffffffULL;
        case GGML_TYPE_IQ3_S:   return (k & 255u) == 0u && static_cast<uint64_t>(k >> 8) * 110u <= 0x7fffffffULL;
        case GGML_TYPE_Q5_K:    return (k & 255u) == 0u && static_cast<uint64_t>(k >> 8) * 176u <= 0x7fffffffULL;
        case GGML_TYPE_Q6_K:    return (k & 255u) == 0u && static_cast<uint64_t>(k >> 8) * 210u <= 0x7fffffffULL;
        default: return false;
    }
}
static inline bool moe_is_ext15_type(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_1:    case GGML_TYPE_Q5_0:    case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q2_K:    case GGML_TYPE_Q3_K:    case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ1_S:   case GGML_TYPE_IQ1_M:   case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:  case GGML_TYPE_IQ2_S:   case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:   case GGML_TYPE_Q5_K:    case GGML_TYPE_Q6_K:
            return true;
        default: return false;
    }
}
static inline bool moe_std_m1_ok(ggml_type t, uint32_t k) {
    if (moe_ext15_quant_ok(t, k)) return true;
    if (k == 0u) return false;
    switch (t) {
        case GGML_TYPE_Q5_1:  return (k & 31u)  == 0u && static_cast<uint64_t>(k >> 5) * 24u  <= 0x7fffffffULL;
        case GGML_TYPE_Q8_0:  return (k & 31u)  == 0u && static_cast<uint64_t>(k >> 5) * 34u  <= 0x7fffffffULL;
        case GGML_TYPE_Q4_0:  return (k & 31u)  == 0u && static_cast<uint64_t>(k >> 5) * 18u  <= 0x7fffffffULL;
        case GGML_TYPE_Q4_K:  return (k & 255u) == 0u && static_cast<uint64_t>(k >> 8) * 144u <= 0x7fffffffULL;
        case GGML_TYPE_MXFP4: return (k & 31u)  == 0u && static_cast<uint64_t>(k >> 5) * 17u  <= 0x7fffffffULL;
        default: return false;
    }
}
static inline bool moe_std_m4_ok(ggml_type t, uint32_t k) {
    return moe_std_m1_ok(t, k);
}
static inline bool moe_span_ok(ggml_type t, uint32_t k, uint64_t nb1, uint32_t nrows) {
    const uint64_t rbytes = static_cast<uint64_t>(k / ggml_blck_size(t)) * ggml_type_size(t);
    return nb1 * (nrows > 0u ? (nrows - 1u) : 0u) + rbytes <= 0x7fffffffULL;
}
static inline bool moe_glu_m4_u32_ok(const ggml_tensor* b, const ggml_tensor* out,
                                     const ggml_tensor* bg, const ggml_tensor* bu) {
    return out->nb[0] == 4u && out->nb[1] <= 0xffffffffULL && out->nb[2] <= 0xffffffffULL &&
           b->nb[1] <= 0xffffffffULL && b->nb[2] <= 0xffffffffULL &&
           (!bg || bg->nb[1] <= 0xffffffffULL) && (!bu || bu->nb[1] <= 0xffffffffULL);
}
static inline bool moe_dn_m4_u32_ok(const ggml_tensor* b, const ggml_tensor* probs, const ggml_tensor* out,
                                    const ggml_tensor* bd, const ggml_tensor* sa) {
    return out->nb[0] == 4u && out->nb[1] <= 0xffffffffULL &&
           b->nb[1] <= 0xffffffffULL && b->nb[2] <= 0xffffffffULL &&
           probs->nb[1] <= 0xffffffffULL && probs->nb[2] <= 0xffffffffULL &&
           static_cast<uint64_t>(b->ne[1]) <= 0xffffffULL &&
           (!bd || bd->nb[1] <= 0xffffffffULL) &&
           (!sa || (sa->nb[0] <= 0xffffffffULL && sa->nb[1] <= 0xffffffffULL));
}
struct KfdFastDiv32 {
    uint32_t mul;
    uint32_t sh;
};
static inline KfdFastDiv32 kfd_make_fast_div32(uint32_t d) {
    if (d <= 1u) return {0u, 0u};
    const uint32_t l = 32u - static_cast<uint32_t>(__builtin_clz(d - 1u));
    uint32_t mul = 0u;
    if ((d & (d - 1u)) != 0u) {
        const uint64_t rem = (1ULL << l) - d;
        mul = static_cast<uint32_t>(((rem << 32) / d) + 1ULL);
    }
    return {mul, l - 1u};
}

struct KfdRegistry;
void kfd_vtrim_detach_registry(KfdRegistry* reg) noexcept;

struct KfdBuffer {
    std::shared_ptr<KfdRegistry> registry_ref;
    KfdRegistry* registry = nullptr;
    KfdAllocation allocation{};
    size_t size = 0;
};

struct KfdBackend {
    ggml_backend backend{};
    ggml_guid guid{};
    std::shared_ptr<KfdRegistry> registry_ref;
    KfdRegistry* registry = nullptr;
};

struct KfdRegistry : std::enable_shared_from_this<KfdRegistry> {
    ggml_backend_reg reg{};
    ggml_backend_device dev{};
    ggml_backend_buffer_type buft{};

    KfdRuntime runtime;
    KfdTuning tuning;
    std::mutex mutex;
    bool ready_attempted = false;
    bool ready = false;
    std::string error;
    KfdAllocation scratch{};
    size_t scratch_bytes = 0;
    std::vector<KfdAllocation> retired_scratch;
    KfdAllocation mega_sync_buf{};
    static constexpr size_t kMegaSyncMaxSlots = 128;
    static constexpr size_t kMegaSyncStrideBytes = 1024; // 256 u32 counters/slot, self-cleaned to 0 before kernel exit
    void* ensure_mega_sync_slot(size_t slot_idx) {
        if (slot_idx >= kMegaSyncMaxSlots) return nullptr;
        if (!mega_sync_buf.va) {
            mega_sync_buf = runtime.alloc_vram(kMegaSyncMaxSlots * kMegaSyncStrideBytes);
            if (!mega_sync_buf.va) return nullptr;
            std::memset(runtime.address(mega_sync_buf), 0, mega_sync_buf.size);
            runtime.mark_host_written();
        }
        return static_cast<uint8_t*>(runtime.address(mega_sync_buf)) + (slot_idx % kMegaSyncMaxSlots) * kMegaSyncStrideBytes;
    }

    KfdAllocation mega_moe_sync_buf{};
    static constexpr size_t kMegaMoeMaxSlots = 256;
    static constexpr size_t kMegaMoeSyncStride = 64; // 16 x u32 (sync[0..14] + finish_cnt[15])
    void* ensure_mega_moe_sync_slot(size_t slot_idx, bool* created_out = nullptr) {
        if (slot_idx >= kMegaMoeMaxSlots) return nullptr;
        if (!mega_moe_sync_buf.va) {
            mega_moe_sync_buf = runtime.alloc(kMegaMoeMaxSlots * kMegaMoeSyncStride);
            if (!mega_moe_sync_buf.va) return nullptr;
            uint8_t* sp_ = static_cast<uint8_t*>(runtime.address(mega_moe_sync_buf));
            std::memset(sp_, 0, mega_moe_sync_buf.size);
#if defined(__x86_64__)
            for (size_t off_c = 0; off_c < mega_moe_sync_buf.size; off_c += 64u) _mm_clflush(sp_ + off_c);
            _mm_sfence();
#endif
            if (created_out) *created_out = true;
            else runtime.mark_host_written();
        }
        return static_cast<uint8_t*>(runtime.address(mega_moe_sync_buf)) + slot_idx * kMegaMoeSyncStride;
    }

    bool ensure_ready();
    bool patch_no_realloc = false;
    KfdAllocation conv_raw_buf{};
    size_t conv_raw_bytes = 0;
    void* ensure_conv_raw(size_t bytes) {
        if (bytes == 0) return nullptr;
        if (bytes > conv_raw_bytes) {
            if (patch_no_realloc) return nullptr;
            const size_t aligned = (bytes + 4095u) & ~size_t(4095u);
            KfdAllocation next = runtime.alloc_vram(aligned);
            if (!next.va) return nullptr;
            if (conv_raw_buf.va) retired_scratch.push_back(conv_raw_buf);
            conv_raw_buf = next;
            conv_raw_bytes = next.size;
            zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
        }
        return runtime.address(conv_raw_buf);
    }
    KfdAllocation hc_tmp_buf[2]{};
    size_t hc_tmp_bytes[2]{};
    void* ensure_hc_tmp(size_t bytes, size_t slot = 0u) {
        if (bytes == 0 || slot >= 2u) return nullptr;
        if (bytes > hc_tmp_bytes[slot]) {
            if (patch_no_realloc) return nullptr;
            const size_t aligned = (bytes + 4095u) & ~size_t(4095u);
            KfdAllocation next = runtime.alloc_vram(aligned);
            if (!next.va) return nullptr;
            if (hc_tmp_buf[slot].va) retired_scratch.push_back(hc_tmp_buf[slot]);
            hc_tmp_buf[slot] = next;
            hc_tmp_bytes[slot] = next.size;
            zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
        }
        return runtime.address(hc_tmp_buf[slot]);
    }
    void* hc_tmp_ptr(size_t slot) const {
        return (slot < 2u && hc_tmp_buf[slot].va) ? runtime.address(hc_tmp_buf[slot]) : nullptr;
    }
    KfdAllocation gr_tmp_buf{};
    size_t gr_tmp_bytes = 0;
    void* ensure_gr_tmp(size_t bytes) {
        if (bytes == 0) return nullptr;
        if (bytes > gr_tmp_bytes) {
            if (patch_no_realloc) return nullptr;
            const size_t aligned = (bytes + 4095u) & ~size_t(4095u);
            KfdAllocation next = runtime.alloc_vram(aligned);
            if (!next.va) return nullptr;
            if (gr_tmp_buf.va) retired_scratch.push_back(gr_tmp_buf);
            gr_tmp_buf = next;
            gr_tmp_bytes = next.size;
            zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
        }
        return runtime.address(gr_tmp_buf);
    }
    KfdAllocation moe_grp_buf{};
    size_t moe_grp_bytes = 0;
    void* ensure_moe_grp(size_t bytes) {
        if (bytes == 0) return nullptr;
        if (bytes > moe_grp_bytes) {
            if (patch_no_realloc) return nullptr;
            const size_t aligned = (bytes + 4095u) & ~size_t(4095u);
            KfdAllocation next = runtime.alloc_vram(aligned);
            if (!next.va) return nullptr;
            std::memset(runtime.address(next), 0, 4096u);
            runtime.mark_host_written();
            if (moe_grp_buf.va) retired_scratch.push_back(moe_grp_buf);
            moe_grp_buf = next;
            moe_grp_bytes = next.size;
            zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
        }
        return runtime.address(moe_grp_buf);
    }
    KfdAllocation gdn_state_mid_buf{};
    size_t gdn_state_mid_bytes = 0;
    void* ensure_gdn_state_mid(size_t bytes) {
        if (bytes == 0) return nullptr;
        if (bytes > gdn_state_mid_bytes) {
            if (patch_no_realloc) return nullptr;
            const size_t aligned = (bytes + 4095u) & ~size_t(4095u);
            KfdAllocation next = runtime.alloc_vram(aligned);
            if (!next.va) return nullptr;
            if (gdn_state_mid_buf.va) retired_scratch.push_back(gdn_state_mid_buf);
            gdn_state_mid_buf = next;
            gdn_state_mid_bytes = next.size;
            zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
        }
        return runtime.address(gdn_state_mid_buf);
    }
    static constexpr uint32_t kMoeGrpParamsSlots = 256u;
    static constexpr size_t   kMoeGrpParamsStride = 128u;
    KfdAllocation moe_grp_params_buf{};
    uint32_t moe_grp_params_slot = 0u;
    uint32_t moe_grp_params_in_flight = 0u;
    void* next_moe_grp_params_slot() {
        if (!moe_grp_params_buf.va) {
            if (patch_no_realloc) return nullptr;
            const size_t bytes = static_cast<size_t>(kMoeGrpParamsSlots) * kMoeGrpParamsStride;
            KfdAllocation next = runtime.alloc(bytes, /*uncached=*/true);
            if (!next.va) return nullptr;
            moe_grp_params_buf = next;
        }
        if (moe_grp_params_in_flight >= kMoeGrpParamsSlots) {
            if (!runtime.mark_host_written()) return nullptr;
            moe_grp_params_in_flight = 0u;
        }
        const uint32_t slot = moe_grp_params_slot;
        moe_grp_params_slot = (slot + 1u) & (kMoeGrpParamsSlots - 1u);
        ++moe_grp_params_in_flight;
        uint8_t* base = static_cast<uint8_t*>(runtime.address(moe_grp_params_buf));
        return base + static_cast<size_t>(slot) * kMoeGrpParamsStride;
    }

    void* ensure_scratch(size_t bytes) {
        if (bytes == 0) return nullptr;
        if (bytes > scratch_bytes) {
            if (patch_no_realloc) return nullptr;
            const size_t aligned = (bytes + 4095u) & ~size_t(4095u);
            KfdAllocation next = runtime.alloc_vram(aligned);
            if (!next.va) return nullptr;
            if (scratch.va) retired_scratch.push_back(scratch);
            scratch = next;
            scratch_bytes = next.size;
        }
        return runtime.address(scratch);
    }

    static constexpr int kPackSlots = 16;
    struct PackedBCache {
        bool valid = false;
        bool is_bf16 = false;
        const void* src_ptr = nullptr;
        uintptr_t src_lo = 0, src_hi = 0;
        uint32_t m = 0, k = 0, k_pad = 0, batch2 = 0, batch3 = 0;
        uint64_t s_nb1 = 0, s_nb2 = 0, s_nb3 = 0;
        uint64_t d_nb1 = 0, d_nb2 = 0, d_nb3 = 0;
        void* dst_ptr = nullptr;
        uint64_t lru = 0;
        int src_type = -1;
        bool batch_contig = false;
    };
    struct PackSlot {
        KfdAllocation buf{};
        size_t bytes = 0;
        bool in_use = false;
        uint32_t pin_uses = 0;
        PackedBCache cache{};
    } pack_slots[kPackSlots];
    uint64_t pack_lru_clock = 0;

    KfdAllocation moe_buf{};
    size_t moe_buf_bytes = 0;
    bool moe_buf_in_use = false;
    KfdAllocation moe_fused_q8_buf{};
    void* ensure_moe_fused_q8_buf() {
        if (!moe_fused_q8_buf.va) {
            if (patch_no_realloc) return nullptr;
            moe_fused_q8_buf = runtime.alloc_vram(1179648u); // 1.125 MiB (supports k_moe_fused_q8_m1..m16)
            if (!moe_fused_q8_buf.va) return nullptr;
            std::memset(runtime.address(moe_fused_q8_buf), 0, moe_fused_q8_buf.size);
            runtime.mark_host_written();
        }
        return runtime.address(moe_fused_q8_buf);
    }
    KfdAllocation c11_claims_buf{};
    void* ensure_c11_claims_buf() {
        if (!c11_claims_buf.va) {
            if (patch_no_realloc) return nullptr;
            c11_claims_buf = runtime.alloc_vram(65536u); // 1024 x 64B cache-line slots (isolated per matrix & M=1/M>1)
            if (!c11_claims_buf.va) return nullptr;
            std::memset(runtime.address(c11_claims_buf), 0, c11_claims_buf.size);
            runtime.mark_host_written();
        }
        return runtime.address(c11_claims_buf);
    }
    KfdAllocation fa_sc_sync_buf{};
    void* ensure_fa_sc_sync_buf() {
        if (!fa_sc_sync_buf.va) {
            if (patch_no_realloc) return nullptr;
            fa_sc_sync_buf = runtime.alloc_vram(4096u); // persistent zeroed 128 B (16 x 2 u32) split-combine sync
            if (!fa_sc_sync_buf.va) return nullptr;
            std::memset(runtime.address(fa_sc_sync_buf), 0, fa_sc_sync_buf.size);
            runtime.mark_host_written();
        }
        return runtime.address(fa_sc_sync_buf);
    }
    KfdAllocation zero_f32_buf{};
    void* ensure_zero_f32_buf() {
        if (!zero_f32_buf.va) {
            if (patch_no_realloc) return nullptr;
            zero_f32_buf = runtime.alloc_vram(256u); // read-only zeroed FP32 constant buffer
            if (!zero_f32_buf.va) return nullptr;
            std::memset(runtime.address(zero_f32_buf), 0, zero_f32_buf.size);
            runtime.mark_host_written();
        }
        return runtime.address(zero_f32_buf);
    }
    KfdAllocation vocab_trim_buf{};
    const void* vocab_trim_w_ptr = nullptr;
    uint64_t vocab_trim_gen = 0u;
    uint32_t vocab_trim_n   = 0u;
    struct TreeGdnPoolSlot { KfdAllocation u{}, kn{}, g{}; };
    struct TreeGdnLayerRec {
        const void* state_in = nullptr;
        void* state_out = nullptr;
        const void* tail_lo = nullptr;
        const void* tail_hi = nullptr;
        uint8_t* state_base = nullptr;
        uint64_t state_row_stride = 0u;
        uint64_t st_stride_f = 0u;
        uint32_t H = 0u, B = 0u, ns = 0u, nek1 = 0u, pool_idx = 0u;
    };
    struct TreeConvPoolSlot { KfdAllocation pre_state{}, x_tokens{}, gather{}; };
    struct TreeConvLayerRec {
        const void* state_in = nullptr;
        void* state_out = nullptr;
        const void* conv_input_ptr = nullptr;
        uint64_t si_nb1 = 0u, si_nb2 = 0u, sd_nb2 = 0u;
        uint32_t nr = 0u, ns = 0u, B = 0u, pool_idx = 0u;
    };
    struct TreeConvSlotRec {
        uint8_t* base = nullptr;
        uint64_t slot_stride = 0u;
        uint32_t nr = 0u;
        uint32_t max_rows = 0u;
        const void* conv_input_ptr = nullptr;
        bool is_tape = false; // true: [nr, 3+B] ring/tape (write rows path_len+{0,1,2}); false: [3, K, nr] slot
    };
    struct TreeKvLayerRec {
        void* kv_data = nullptr;
        uint64_t kv_nb1 = 0u;
        uint64_t max_rows = 0u;
        uint32_t row_bytes = 0u;
        const void* idxs_ptr = nullptr;
        uint32_t idxs_slot = 0u;
        uint32_t idxs_i64 = 0u;
        uint64_t idxs_nb0 = 0u;
        uint32_t B = 0u;
    };
    KfdAllocation tree_meta_buf{}; // [0..127]=parent[32], [256..511]=anc_mask[32], [512..639]=path_ids[32], [768..895]=rope_pos1d[32], [1024..1535]=rope_pos4d[128]
    KfdAllocation tree_mask_scratch{};
    KfdAllocation tree_kv_idxs_buf{}; // GPU-ordered I64[32] slot snapshots (prevents gallocr reuse corruption)
    const void* tree_last_mask_src = nullptr;
    size_t tree_last_mask_bytes = 0u;
    std::vector<uint8_t> tree_last_mask_raw;
    uint64_t tree_synced_gen = 0u;
    uint64_t tree_mask_gen = 0u;
    std::vector<TreeGdnPoolSlot> tree_gdn_pool;
    std::vector<TreeConvPoolSlot> tree_conv_pool;
    std::vector<TreeGdnLayerRec> tree_gdn_recs;
    std::vector<TreeConvLayerRec> tree_conv_recs;
    std::vector<TreeConvSlotRec> tree_conv_slot_recs;
    std::vector<TreeKvLayerRec> tree_kv_recs;
    void reset_tree_round() {
        tree_gdn_recs.clear();
        tree_conv_recs.clear();
        tree_conv_slot_recs.clear();
        tree_kv_recs.clear();
        tree_last_mask_src = nullptr;
        tree_last_mask_bytes = 0u;
        tree_last_mask_raw.clear();
        tree_mask_gen = 0u;
    }
    void release_tree_allocs() {
        if (tree_meta_buf.va) { runtime.release(tree_meta_buf); tree_meta_buf = {}; }
        if (tree_mask_scratch.va) { runtime.release(tree_mask_scratch); tree_mask_scratch = {}; }
        if (tree_kv_idxs_buf.va) { runtime.release(tree_kv_idxs_buf); tree_kv_idxs_buf = {}; }
        for (auto& s : tree_gdn_pool) {
            if (s.u.va) runtime.release(s.u);
            if (s.kn.va) runtime.release(s.kn);
            if (s.g.va) runtime.release(s.g);
        }
        tree_gdn_pool.clear();
        for (auto& s : tree_conv_pool) {
            if (s.pre_state.va) runtime.release(s.pre_state);
            if (s.x_tokens.va) runtime.release(s.x_tokens);
            if (s.gather.va) runtime.release(s.gather);
        }
        tree_conv_pool.clear();
        reset_tree_round();
        tree_synced_gen = 0u;
    }
    bool ensure_tree_meta_synced(const kfd_tree_ctx::KfdTreeState& ts, uint64_t gen) {
        if (!ts.active || gen == 0u) return false;
        if (!tree_meta_buf.va) {
            tree_meta_buf = runtime.alloc(4096u, false);
            if (!tree_meta_buf.va) return false;
        }
        if (tree_synced_gen != gen) {
            uint8_t* base = static_cast<uint8_t*>(runtime.address(tree_meta_buf));
            std::memset(base, 0, 2048u);
            std::memcpy(base + 0u, ts.parent, static_cast<size_t>(ts.B) * sizeof(int32_t));
            std::memcpy(base + 256u, ts.anc_mask, static_cast<size_t>(ts.B) * sizeof(uint64_t));
            std::memcpy(base + 768u, ts.rope_pos, static_cast<size_t>(ts.B) * sizeof(int32_t));
            int32_t* p4 = reinterpret_cast<int32_t*>(base + 1024u);
            for (uint32_t s = 0u; s < 3u; ++s) {
                std::memcpy(p4 + static_cast<size_t>(s) * ts.B, ts.rope_pos, static_cast<size_t>(ts.B) * sizeof(int32_t));
            }
            int32_t* cs_gpu = reinterpret_cast<int32_t*>(base + 1536u);
            for (uint32_t u = 0u; u < ts.B; ++u) {
                cs_gpu[u * 4u + 0u] = ts.conv_src[u][0];
                cs_gpu[u * 4u + 1u] = ts.conv_src[u][1];
                cs_gpu[u * 4u + 2u] = ts.conv_src[u][2];
                cs_gpu[u * 4u + 3u] = static_cast<int32_t>(u);
            }
#if defined(__x86_64__)
            for (size_t off = 0u; off < 2048u; off += 64u) _mm_clflush(base + off);
            _mm_sfence();
#endif
            runtime.mark_host_written();
            tree_synced_gen = gen;
        }
        return true;
    }
    TreeGdnPoolSlot* ensure_tree_gdn_slot(uint32_t idx, uint32_t B, uint32_t H, uint32_t ns, uint32_t nek1) {
        if (tree_gdn_pool.size() <= idx) tree_gdn_pool.resize(static_cast<size_t>(idx) + 1u);
        auto& sl = tree_gdn_pool[idx];
        const size_t u_need  = (static_cast<size_t>(B) * H * 128u * sizeof(float) + 4095u) & ~size_t(4095u);
        const size_t kn_need = (static_cast<size_t>(B) * nek1 * 128u * sizeof(float) + 4095u) & ~size_t(4095u);
        const size_t g_need  = (static_cast<size_t>(B) * H * sizeof(float) + 4095u) & ~size_t(4095u);
        const size_t u_tot = u_need * ns, kn_tot = kn_need * ns, g_tot = g_need * ns;
        if (sl.u.size < u_tot) { KfdAllocation n = runtime.alloc(u_tot, false); if (!n.va) return nullptr; if (sl.u.va) retired_scratch.push_back(sl.u); sl.u = n; }
        if (sl.kn.size < kn_tot) { KfdAllocation n = runtime.alloc(kn_tot, false); if (!n.va) return nullptr; if (sl.kn.va) retired_scratch.push_back(sl.kn); sl.kn = n; }
        if (sl.g.size < g_tot) { KfdAllocation n = runtime.alloc(g_tot, false); if (!n.va) return nullptr; if (sl.g.va) retired_scratch.push_back(sl.g); sl.g = n; }
        return &sl;
    }
    TreeConvPoolSlot* ensure_tree_conv_slot(uint32_t idx, uint32_t B, uint32_t nr, uint32_t ns) {
        if (tree_conv_pool.size() <= idx) tree_conv_pool.resize(static_cast<size_t>(idx) + 1u);
        auto& sl = tree_conv_pool[idx];
        const size_t pre_need = (static_cast<size_t>(3u) * nr * ns * sizeof(float) + 4095u) & ~size_t(4095u);
        const size_t x_need   = (static_cast<size_t>(B) * nr * ns * sizeof(float) + 4095u) & ~size_t(4095u);
        const size_t gat_need = (static_cast<size_t>(4u) * B * nr * ns * sizeof(float) + 4095u) & ~size_t(4095u);
        if (sl.pre_state.size < pre_need) { KfdAllocation n = runtime.alloc(pre_need, false); if (!n.va) return nullptr; if (sl.pre_state.va) retired_scratch.push_back(sl.pre_state); sl.pre_state = n; }
        if (sl.x_tokens.size < x_need) { KfdAllocation n = runtime.alloc(x_need, false); if (!n.va) return nullptr; if (sl.x_tokens.va) retired_scratch.push_back(sl.x_tokens); sl.x_tokens = n; }
        if (sl.gather.size < gat_need) { KfdAllocation n = runtime.alloc(gat_need, false); if (!n.va) return nullptr; if (sl.gather.va) retired_scratch.push_back(sl.gather); sl.gather = n; }
        return &sl;
    }
    void* ensure_tree_mask_scratch(size_t bytes) {
        const size_t need = (bytes + 4095u) & ~size_t(4095u);
        if (tree_mask_scratch.size < need) {
            KfdAllocation n = runtime.alloc(need, false);
            if (!n.va) return nullptr;
            if (tree_mask_scratch.va) retired_scratch.push_back(tree_mask_scratch);
            tree_mask_scratch = n;
        }
        return runtime.address(tree_mask_scratch);
    }
    int64_t* ensure_tree_kv_idxs_slot(uint32_t idx) {
        const size_t slot_bytes = kfd_tree_ctx::kMaxTreeBatch * sizeof(int64_t); // 256 B
        const size_t need = (static_cast<size_t>(idx) + 1u) * slot_bytes;
        if (tree_kv_idxs_buf.size < need) {
            const size_t alloc_sz = ((std::max<size_t>(need, 65536u)) + 4095u) & ~size_t(4095u);
            KfdAllocation n = runtime.alloc(alloc_sz, false);
            if (!n.va) return nullptr;
            if (tree_kv_idxs_buf.va) {
                if (!runtime.finish()) {
                    runtime.release(n);
                    return nullptr;
                }
                std::memcpy(runtime.address(n), runtime.address(tree_kv_idxs_buf), tree_kv_idxs_buf.size);
                retired_scratch.push_back(tree_kv_idxs_buf);
            }
            tree_kv_idxs_buf = n;
        }
        return reinterpret_cast<int64_t*>(static_cast<uint8_t*>(runtime.address(tree_kv_idxs_buf)) +
                                         static_cast<size_t>(idx) * slot_bytes);
    }
    bool record_tree_conv_slots(const ggml_tensor* sr, uint32_t B) {
        (void)B;
        if (!sr || sr->op != GGML_OP_SET_ROWS || !sr->src[1] || !sr->src[2]) return false;
        const ggml_tensor* idxs = sr->src[1];
        const ggml_tensor* dst  = sr->src[2];
        if (!dst->data || dst->ne[0] != 3 || dst->ne[2] <= 1 || dst->ne[3] != 1) return false;
        if (dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) ||
            dst->nb[2] != 3u * sizeof(float)) return false;
        if (dst->ne[1] > 1 && dst->nb[1] < static_cast<size_t>(dst->ne[2]) * 3u * sizeof(float)) return false;
        if ((idxs->type != GGML_TYPE_I32 && idxs->type != GGML_TYPE_I64) ||
            idxs->ne[0] < 1 || idxs->ne[0] > 64 || idxs->ne[1] != 1) return false;
        if (B > 0u && idxs->ne[0] != static_cast<int64_t>(B)) return false;
        const ggml_tensor* ci_src = sr->src[0];
        while (ci_src && ci_src->view_src) ci_src = ci_src->view_src;
        tree_conv_slot_recs.push_back({static_cast<uint8_t*>(dst->data), dst->nb[1],
                                       static_cast<uint32_t>(dst->ne[2]),
                                       static_cast<uint32_t>(dst->ne[1]), ci_src, false});
        return true;
    }
    KfdAllocation lmhead_cand_buf{};
    KfdAllocation lmhead_topk_ws{};
    KfdAllocation autotune_ts_buf{};
    KfdAllocation autotune_flush_buf{}; // lazily allocated 64 MiB MALL-eviction scratch (Probe mode only)
    KfdAllocation hw_ts_buf{};
    void* ensure_lmhead_cand_buf() {
        if (!lmhead_cand_buf.va) {
            if (patch_no_realloc) return nullptr;
            lmhead_cand_buf = runtime.alloc_vram(131072u); // up to 16 tokens x 2048 i32 candidate indices
        }
        return lmhead_cand_buf.va ? runtime.address(lmhead_cand_buf) : nullptr;
    }
    void* ensure_lmhead_topk_ws() {
        if (!lmhead_topk_ws.va) {
            if (patch_no_realloc) return nullptr;
            // 16 token slots x 40,960 u32s = 2,621,440 B (4096 ghist + 4 meta + 16384 tie_k + 16384 tie_i per slot)
            lmhead_topk_ws = runtime.alloc_vram(16u * 163840u);
            if (!lmhead_topk_ws.va) return nullptr;
            std::memset(runtime.address(lmhead_topk_ws), 0, lmhead_topk_ws.size);
            runtime.mark_host_written();
        }
        return runtime.address(lmhead_topk_ws);
    }
    struct MoEGroupCache {
        bool valid = false;
        bool is_bf16 = false;
        const void* ids_ptr = nullptr;
        uintptr_t ids_lo = 0, ids_hi = 0;
        const void* b_ptr = nullptr;
        uintptr_t b_lo = 0, b_hi = 0;
        int b_type = 0;
        uint32_t n_experts = 0, n_slots = 0, n_tokens = 0, tile_bn = 0, k = 0, b_ne1 = 0;
        uint64_t ids_nb0 = 0, ids_nb1 = 0, b_nb1 = 0, b_nb2 = 0;
        uint8_t* p_meta = nullptr;
        uint8_t* p_pairs = nullptr;
        uint8_t* p_desc = nullptr;
        uint8_t* p_bpad = nullptr;
        uint8_t* p_tokpos = nullptr;
        bool has_w12_meta = false;
        bool panel64 = false;
    } moe_cache;
    struct W9aMoeCache {
        bool valid = false;
        const void* ids_ptr = nullptr;
        uintptr_t ids_lo = 0, ids_hi = 0;
        uint32_t n_slots = 0, n_tokens = 0;
        uint64_t ids_nb0 = 0, ids_nb1 = 0;
        void* p_tasks = nullptr;
    } w9a_moe_cache;

    void clear_in_use() {
        for (int s = 0; s < kPackSlots; ++s) pack_slots[s].in_use = false;
        moe_buf_in_use = false;
    }
    void clear_pack_pins() {
        for (int s = 0; s < kPackSlots; ++s) pack_slots[s].pin_uses = 0;
    }
    void invalidate_caches() {
        for (int s = 0; s < kPackSlots; ++s) { pack_slots[s].cache.valid = false; pack_slots[s].in_use = false; pack_slots[s].pin_uses = 0; }
        moe_cache.valid = false;
        w9a_moe_cache.valid = false;
        moe_buf_in_use = false;
        moe_grp_params_in_flight = 0u;
    }

    void* ensure_moe_buf(size_t bytes) {
        if (bytes == 0) return nullptr;
        if (bytes > moe_buf_bytes) {
            if (patch_no_realloc) return nullptr;
            const size_t aligned = (bytes + 4095u) & ~size_t(4095u);
            KfdAllocation next = runtime.alloc_vram(aligned);
            if (!next.va) return nullptr;
            if (moe_buf.va) retired_scratch.push_back(moe_buf);
            moe_buf = next;
            moe_buf_bytes = next.size;
            moe_cache.valid = false;
            w9a_moe_cache.valid = false;
            moe_buf_in_use = false;
        }
        return runtime.address(moe_buf);
    }

    void* ensure_pack_slot(int slot_idx, size_t bytes) {
        if (bytes == 0) return nullptr;
        auto& sl = pack_slots[slot_idx];
        if (bytes > sl.bytes) {
            if (patch_no_realloc) return nullptr;
            const size_t aligned = (bytes + 4095u) & ~size_t(4095u);
            KfdAllocation next = runtime.alloc_vram(aligned);
            if (!next.va) return nullptr;
            if (sl.buf.va) retired_scratch.push_back(sl.buf);
            sl.buf = next;
            sl.bytes = next.size;
            sl.cache.valid = false;
            sl.in_use = false;
        }
        return runtime.address(sl.buf);
    }

    // --- Lossless Bit-Exact ZipWeightCache ---
    struct ZipEntry {
        const void* src_ptr = nullptr;
        uintptr_t src_lo = 0, src_hi = 0;
        uint32_t n = 0, k = 0;
        uint32_t ne2 = 1;
        uint64_t nb1 = 0;
        uint64_t nb2 = 0;
        int type = 0;
        int fmt = 0; // 0=incomp; BF16 2D:1..3; BF16 3D:13; F16:4..5; F32:2..3,6..8; FP8:9..10
        KfdAllocation alloc{};
        void* ptr = nullptr;
        uint64_t row_stride = 0;
        uint64_t esc_off_byte = 0;
        uint64_t esc_dat_byte = 0;
        size_t orig_bytes = 0;
        size_t zip_bytes = 0;
    };
    KfdSidecarRegistry layout_reg{runtime};
    std::mutex zip_mutex;
    std::vector<ZipEntry> zip_entries;
    std::unordered_map<const void*, size_t> zip_by_ptr;
    uintptr_t zip_min_lo = UINTPTR_MAX;
    uintptr_t zip_max_hi = 0;
    std::atomic<uintptr_t> zip_min_lo_a{UINTPTR_MAX};
    std::atomic<uintptr_t> zip_max_hi_a{0};
    std::atomic<uint64_t> zip_epoch{1};
    size_t zip_total_bytes = 0;

    // --- WAVE-7B: Lossless Bit-Exact 4-Row Interleaved HC_UP Pack Cache ---
    struct HcPackEntry {
        const void* src_ptr = nullptr;
        uintptr_t src_lo = 0, src_hi = 0;
        uint32_t n = 0, k = 0;
        uint64_t nb1 = 0;
        int type = 0;
        int fmt = 0; // 0 = skip, 1 = zip4_interleaved_bf16 (1536B/grp), 2 = interleaved_q8_0 (1088B/grp)
        KfdAllocation alloc{};
        void* ptr = nullptr;
        uint64_t esc_off_byte = 0;
        uint64_t esc_dat_byte = 0;
        size_t pack_bytes = 0;
    };
    std::mutex hc_mutex;
    std::vector<HcPackEntry> hc_entries;
    std::unordered_map<const void*, size_t> hc_by_ptr;
    uintptr_t hc_min_lo = UINTPTR_MAX;
    uintptr_t hc_max_hi = 0;
    std::atomic<uintptr_t> hc_min_lo_a{UINTPTR_MAX};
    std::atomic<uintptr_t> hc_max_hi_a{0};
    size_t hc_total_bytes = 0;

    struct Q8KmajEntry {
        const void* src_ptr = nullptr;
        uintptr_t src_lo = 0;
        uintptr_t src_hi = 0;
        uint32_t n = 0;
        uint32_t k = 0;
        uint64_t nb1 = 0;
        KfdAllocation alloc{};
        void* ptr = nullptr;
        uint64_t d_off = 0;
        size_t alloc_bytes = 0;
    };
    std::mutex q8_kmaj_mutex;
    std::vector<Q8KmajEntry> q8_kmaj_entries;
    std::unordered_map<const void*, size_t> q8_kmaj_by_ptr;
    uintptr_t q8_kmaj_min_lo = UINTPTR_MAX;
    uintptr_t q8_kmaj_max_hi = 0;
    std::atomic<uintptr_t> q8_kmaj_min_lo_a{UINTPTR_MAX};
    std::atomic<uintptr_t> q8_kmaj_max_hi_a{0};
    size_t q8_kmaj_total_bytes = 0;

    struct Q8DcEntry {
        const void* src_ptr = nullptr;
        uintptr_t src_lo = 0;
        uintptr_t src_hi = 0;
        uint32_t n = 0;
        uint32_t k = 0;
        uint64_t nb1 = 0;
        KfdAllocation alloc{};
        void* ptr = nullptr;
        uint64_t dc_off = 0;
        size_t alloc_bytes = 0;
    };
    std::mutex q8_dc_mutex;
    std::vector<Q8DcEntry> q8_dc_entries;
    std::unordered_map<const void*, size_t> q8_dc_by_ptr;
    uintptr_t q8_dc_min_lo = UINTPTR_MAX;
    uintptr_t q8_dc_max_hi = 0;
    std::atomic<uintptr_t> q8_dc_min_lo_a{UINTPTR_MAX};
    std::atomic<uintptr_t> q8_dc_max_hi_a{0};
    size_t q8_dc_total_bytes = 0;

    struct LmheadQ4Entry {
        const void* src_ptr = nullptr;
        uintptr_t src_lo = 0;
        uintptr_t src_hi = 0;
        uint32_t n = 0;
        uint32_t k = 0;
        uint64_t nb1 = 0;
        KfdAllocation alloc{};
        void* ptr = nullptr;
        uint64_t d_off = 0;
        uint64_t c_off = 0;
        uint64_t ub_off = 0;
        uint64_t cand_off = 0;
        uint64_t meta_off = 0;
        uint64_t thresh_off = 0;
        size_t alloc_bytes = 0;
    };
    std::mutex lmh_q4_mutex;
    std::vector<LmheadQ4Entry> lmh_q4_entries;

    struct LmheadRqEntry {
        const void* src_ptr = nullptr;
        uintptr_t src_lo = 0;
        uintptr_t src_hi = 0;
        uint32_t n = 0;
        uint32_t k = 0;
        uint32_t psteps = 0;
        uint32_t wtype = 0;
        uint64_t nb1 = 0;
        KfdAllocation alloc{};
        void* ptr = nullptr;
        uint64_t prefix_off = 0;
        uint64_t pcoef_off = 0;
        uint64_t rest_b1_off = 0;
        uint64_t second_b2_off = 0;
        uint64_t rcoef_off = 0;
        uint64_t third_b3_off = 0;
        uint64_t tcoef_off = 0;
        uint64_t b3coef_off = 0;
        bool use_b3 = false;
        uint64_t bounds_off = 0;
        uint64_t left_off = 0;
        uint64_t rest_list_off = 0;
        uint64_t scratch_off = 0;
        uint64_t col_off = 0;
        uint64_t col_inv_off = 0;
        uint64_t ema_x2_off = 0;
        uint64_t mean_off = 0;
        uint64_t rms_w_off = 0;
        size_t alloc_bytes = 0;
        uint64_t col_sig = 0;
        uint32_t sample_cnt = 0;
        uint64_t left_sum = 0;
        bool adapted = false;
        bool adapting_armed = false;
        KfdAllocation batch_alloc{};
        void* batch_ptr = nullptr;
        uint64_t batch_bounds_off = 0;
        uint64_t batch_sc_off = 0;
        size_t batch_bytes = 0;
        bool valid = false;
    };
    std::mutex lmh_rq_mutex;
    std::vector<LmheadRqEntry> lmh_rq_entries;
    std::atomic<uint32_t> lmh_rq_adapting_cnt{0u};

    struct C11Entry {
        const void* src_ptr = nullptr;
        uintptr_t src_lo = 0;
        uintptr_t src_hi = 0;
        uint32_t n = 0;
        uint32_t k = 0;
        uint64_t nb1 = 0;
        uint32_t units = 0;
        uint32_t min_length = 0;
        uint32_t claims_slot = 0;
        KfdAllocation alloc{};
        void* data_ptr = nullptr;
        void* hdr_ptr = nullptr;
        void* tbl_ptr = nullptr;
        size_t alloc_bytes = 0;
    };
    static constexpr uint32_t kMaxC11ClaimSlots = 512u;
    std::mutex c11_mutex;
    std::vector<C11Entry> c11_entries;
    std::unordered_map<const void*, size_t> c11_by_ptr;
    size_t c11_total_bytes = 0;
    uint32_t c11_count = 0;
    uint32_t c11_next_claim_slot = 0;
    std::vector<uint32_t> c11_free_claim_slots;

    void drain_retired_scratch() {
        for (auto& a : retired_scratch) {
            if (a.va) runtime.release(a);
        }
        retired_scratch.clear();
    }

    ~KfdRegistry() {
        kfd_vtrim_detach_registry(this);
        kfd_v2::bridge_clear_shadows(&runtime);
        drain_retired_scratch();
        if (scratch.va) runtime.release(scratch);
        if (moe_buf.va) runtime.release(moe_buf);
        if (moe_fused_q8_buf.va) runtime.release(moe_fused_q8_buf);
        if (moe_grp_buf.va) runtime.release(moe_grp_buf);
        if (gdn_state_mid_buf.va) runtime.release(gdn_state_mid_buf);
        if (moe_grp_params_buf.va) runtime.release(moe_grp_params_buf);
        if (c11_claims_buf.va) runtime.release(c11_claims_buf);
        if (fa_sc_sync_buf.va) runtime.release(fa_sc_sync_buf);
        if (zero_f32_buf.va) runtime.release(zero_f32_buf);
        if (mega_sync_buf.va) runtime.release(mega_sync_buf);
        if (mega_moe_sync_buf.va) runtime.release(mega_moe_sync_buf);
        for (int s = 0; s < kPackSlots; ++s) {
            if (pack_slots[s].buf.va) runtime.release(pack_slots[s].buf);
        }
        if (lmhead_cand_buf.va) runtime.release(lmhead_cand_buf);
        if (lmhead_topk_ws.va) runtime.release(lmhead_topk_ws);
        if (vocab_trim_buf.va) runtime.release(vocab_trim_buf);
        release_tree_allocs();
        if (autotune_ts_buf.va) { runtime.release(autotune_ts_buf); autotune_ts_buf = {}; }
        if (autotune_flush_buf.va) { runtime.release(autotune_flush_buf); autotune_flush_buf = {}; }
        if (hw_ts_buf.va) { runtime.release(hw_ts_buf); hw_ts_buf = {}; }
        layout_reg.release_all();
        zip_entries.clear();
        zip_by_ptr.clear();
        hc_entries.clear();
        hc_by_ptr.clear();
        q8_kmaj_entries.clear();
        q8_kmaj_by_ptr.clear();
        q8_dc_entries.clear();
        q8_dc_by_ptr.clear();
        lmh_q4_entries.clear();
        lmh_rq_entries.clear();
        c11_entries.clear();
        c11_by_ptr.clear();
    }

    void rebuild_zip_index_locked() {
        zip_by_ptr.clear();
        zip_min_lo = UINTPTR_MAX;
        zip_max_hi = 0;
        for (size_t i = 0; i < zip_entries.size(); ++i) {
            const auto& e = zip_entries[i];
            zip_by_ptr[e.src_ptr] = i;
            if (e.src_lo < zip_min_lo) zip_min_lo = e.src_lo;
            if (e.src_hi > zip_max_hi) zip_max_hi = e.src_hi;
        }
        zip_min_lo_a.store(zip_min_lo, std::memory_order_release);
        zip_max_hi_a.store(zip_max_hi, std::memory_order_release);
    }

    void invalidate_zip_range(uintptr_t lo, uintptr_t hi) {
        if (lo >= hi) return;
        const uintptr_t zlo = zip_min_lo_a.load(std::memory_order_acquire);
        const uintptr_t zhi = zip_max_hi_a.load(std::memory_order_acquire);
        if (__builtin_expect(hi > zlo && lo < zhi, 0)) {
            {
                std::lock_guard<std::mutex> lk(zip_mutex);
                if (!zip_entries.empty() && hi > zip_min_lo && lo < zip_max_hi) {
                    bool changed = false;
                    size_t w = 0;
                    for (size_t i = 0; i < zip_entries.size(); ++i) {
                        auto& e = zip_entries[i];
                        if (lo < e.src_hi && e.src_lo < hi) {
                            if (e.alloc.va) {
                                if (zip_total_bytes >= e.zip_bytes) zip_total_bytes -= e.zip_bytes;
                                else zip_total_bytes = 0;
                            }
                            changed = true;
                        } else {
                            if (w != i) zip_entries[w] = e;
                            ++w;
                        }
                    }
                    if (changed) {
                        zip_entries.resize(w);
                        rebuild_zip_index_locked();
                        zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
                    }
                }
            }
        }
        invalidate_hc_range(lo, hi);
        invalidate_q8_kmaj_range(lo, hi);
        invalidate_q8_dc_range(lo, hi);
        invalidate_lmh_q4_range(lo, hi);
        invalidate_lmh_rq_range(lo, hi);
        invalidate_c11_range(lo, hi);
        const bool inv_layout = layout_reg.invalidate_range(lo, hi);
        if (inv_layout) {
            zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
        }
        (void)kfd_v2::bridge_invalidate_shadow_range(&runtime, lo, hi, &zip_epoch);
    }

    void invalidate_c11_range(uintptr_t lo, uintptr_t hi) {
        if (lo >= hi) return;
        std::lock_guard<std::mutex> lk(c11_mutex);
        if (c11_entries.empty()) return;
        bool changed = false;
        std::vector<C11Entry> kept;
        kept.reserve(c11_entries.size());
        c11_by_ptr.clear();
        c11_total_bytes = 0;
        for (const auto& e : c11_entries) {
            if (!(lo < e.src_hi && e.src_lo < hi)) {
                c11_by_ptr[e.src_ptr] = kept.size();
                c11_total_bytes += e.alloc_bytes;
                kept.push_back(e);
            } else {
                if (e.claims_slot < kMaxC11ClaimSlots) {
                    c11_free_claim_slots.push_back(e.claims_slot);
                }
                changed = true;
            }
        }
        c11_entries.swap(kept);
        if (changed) zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
    }

    std::optional<C11Entry> find_c11(const ggml_tensor* a) {
        if (!a || !a->data || a->ne[2] != 1 || a->ne[3] != 1) return std::nullopt;
        std::lock_guard<std::mutex> lk(c11_mutex);
        auto it = c11_by_ptr.find(a->data);
        if (it == c11_by_ptr.end()) return std::nullopt;
        const C11Entry& e = c11_entries[it->second];
        if (e.n != static_cast<uint32_t>(a->ne[1]) ||
            e.k != static_cast<uint32_t>(a->ne[0]) ||
            e.nb1 != a->nb[1]) return std::nullopt;
        return e;
    }

    bool ensure_c11_bf16(const ggml_tensor* a, bool& created_any, uint32_t m_hint = 1u) {
        const int c11_env = kfd_config().c11_mode;
        if (c11_env == 0 || !a || !a->data || a->type != GGML_TYPE_BF16) return false;
        if (a->ne[2] != 1 || a->ne[3] != 1) return false;
        const uint32_t k = static_cast<uint32_t>(a->ne[0]);
        const uint32_t n = static_cast<uint32_t>(a->ne[1]);
        if ((k != 2048u && k != 4096u) || n < kfd_c11::kMinRows || a->nb[0] != 2u) return false;
        if (a->nb[1] < static_cast<size_t>(k) * 2u || (a->nb[1] & 1u) != 0u ||
            (reinterpret_cast<uintptr_t>(a->data) & 1u) != 0u) return false;
        const uint32_t chunks = n * (k / 2048u);
        if ((chunks & 1u) != 0u) return false;
        if (c11_env < 0 && !kfd_autotune_probing() && !kfd_autotune_whole()) {
            int knob = 0;
            bool ok_knob = false;
            if (m_hint >= 2u && m_hint <= 8u) {
                const KfdTuneKey ckey_m{TUNE_MV_BF16_C11, static_cast<uint32_t>(a->type), m_hint, n, k};
                if (KfdAutotuneCache::instance().lookup(ckey_m, knob)) ok_knob = (knob == 1);
                else {
                    const KfdTuneKey ckey1{TUNE_MV_BF16_C11, static_cast<uint32_t>(a->type), 1u, n, k};
                    if (KfdAutotuneCache::instance().lookup(ckey1, knob)) ok_knob = (knob == 1);
                }
            } else {
                const KfdTuneKey ckey{TUNE_MV_BF16_C11, static_cast<uint32_t>(a->type), 1u, n, k};
                if (KfdAutotuneCache::instance().lookup(ckey, knob)) ok_knob = (knob == 1);
                else ok_knob = (n >= 2048u);
            }
            if (!ok_knob) return false;
        }
        uint32_t claim_slot = 0u;
        bool reused_claim_slot = false;
        {
            std::lock_guard<std::mutex> lk(c11_mutex);
            if (c11_by_ptr.find(a->data) != c11_by_ptr.end()) return true;
            if (!c11_free_claim_slots.empty()) {
                claim_slot = c11_free_claim_slots.back();
                c11_free_claim_slots.pop_back();
                reused_claim_slot = true;
            } else if (c11_next_claim_slot < kMaxC11ClaimSlots) {
                claim_slot = c11_next_claim_slot++;
            } else {
                return false;
            }
        }
        auto release_claim_slot = [&]() {
            std::lock_guard<std::mutex> lk(c11_mutex);
            c11_free_claim_slots.push_back(claim_slot);
        };
        kfd_c11::HostData hd;
        if (!kfd_c11::encode_bf16(static_cast<const uint8_t*>(a->data), n, k, a->nb[1], &hd)) {
            release_claim_slot();
            return false;
        }
        const size_t data_bytes = hd.data_words * sizeof(uint32_t);
        const size_t hdr_off = (data_bytes + 255u) & ~size_t(255u);
        const size_t tbl_off = (hdr_off + hd.header_bytes + 255u) & ~size_t(255u);
        const size_t alloc_sz = (tbl_off + hd.table.size() * sizeof(uint32_t) + 4095u) & ~size_t(4095u);
        KfdAllocation alloc = runtime.alloc(alloc_sz, false);
        if (!alloc.va) {
            release_claim_slot();
            return false;
        }
        if (reused_claim_slot && c11_claims_buf.va) {
            if (!runtime.finish()) {
                runtime.release(alloc);
                release_claim_slot();
                return false;
            }
            uint8_t* cp = static_cast<uint8_t*>(runtime.address(c11_claims_buf)) +
                          static_cast<size_t>(claim_slot) * 2u * 64u;
            std::memset(cp, 0, 128u);
#if defined(__x86_64__)
            _mm_clflush(cp);
            _mm_clflush(cp + 64u);
            _mm_sfence();
#endif
            if (!runtime.mark_host_written()) {
                runtime.release(alloc);
                release_claim_slot();
                return false;
            }
        }
        uint8_t* bp = static_cast<uint8_t*>(runtime.address(alloc));
        nt_memcpy_to_gtt(bp, hd.data.data(), data_bytes);
        nt_memcpy_to_gtt(bp + hdr_off, hd.headers.data(), hd.header_bytes);
        nt_memcpy_to_gtt(bp + tbl_off, hd.table.data(), hd.table.size() * sizeof(uint32_t));
#if defined(__x86_64__) && defined(__AVX2__)
        nt_flush_edges(bp, data_bytes);
        nt_flush_edges(bp + hdr_off, hd.header_bytes);
        nt_flush_edges(bp + tbl_off, hd.table.size() * sizeof(uint32_t));
        _mm_sfence();
#endif
        bool release_dup = false;
        {
            std::lock_guard<std::mutex> lk(c11_mutex);
            if (c11_by_ptr.find(a->data) != c11_by_ptr.end()) {
                c11_free_claim_slots.push_back(claim_slot);
                release_dup = true;
            } else {
                C11Entry e{};
                e.src_ptr = a->data;
                e.src_lo = reinterpret_cast<uintptr_t>(a->data);
                e.src_hi = e.src_lo + static_cast<size_t>(n - 1u) * a->nb[1] + static_cast<size_t>(k) * 2u;
                e.n = n; e.k = k; e.nb1 = a->nb[1];
                e.units = chunks / 2u;
                e.min_length = hd.min_length;
                e.claims_slot = claim_slot;
                e.alloc = alloc;
                e.data_ptr = bp;
                e.hdr_ptr = bp + hdr_off;
                e.tbl_ptr = bp + tbl_off;
                e.alloc_bytes = alloc_sz;
                c11_by_ptr[a->data] = c11_entries.size();
                c11_entries.push_back(e);
                layout_reg.register_entry(KfdSidecarKind::C11Bf16, e.src_ptr, e.src_lo, e.src_hi, e.alloc, e.alloc_bytes);
                c11_total_bytes += alloc_sz;
                ++c11_count;
            }
        }
        if (release_dup) {
            runtime.release(alloc);
            return true;
        }
        const bool c11_log = kfd_config().c11_log;
        if (c11_log) {
            const double orig_b = double(n) * double(k) * 2.0;
            std::fprintf(stderr, "[kfd-c11] BF16 %ux%u: %.2f MB -> %.2f MB (%.2f bpw, min_len=%u)\n",
                         k, n, orig_b / 1e6, double(alloc_sz) / 1e6,
                         8.0 * double(alloc_sz) / (double(n) * double(k)), hd.min_length);
        }
        created_any = true;
        return true;
    }

    void invalidate_lmh_rq_range(uintptr_t lo, uintptr_t hi) {
        if (lo >= hi) return;
        std::lock_guard<std::mutex> lk(lmh_rq_mutex);
        if (lmh_rq_entries.empty()) return;
        size_t w = 0;
        for (size_t i = 0; i < lmh_rq_entries.size(); ++i) {
            auto& e = lmh_rq_entries[i];
            if (lo < e.src_hi && e.src_lo < hi) {
                if (e.adapting_armed) {
                    e.adapting_armed = false;
                    lmh_rq_adapting_cnt.fetch_sub(1u, std::memory_order_relaxed);
                }
            } else {
                if (w != i) lmh_rq_entries[w] = e;
                ++w;
            }
        }
        if (w != lmh_rq_entries.size()) {
            lmh_rq_entries.resize(w);
            zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
        }
    }

    void* ensure_lmh_rq_batch_ws(LmheadRqEntry& entry, uint64_t* out_bounds_off, uint64_t* out_sc_off) {
        std::lock_guard<std::mutex> lk(lmh_rq_mutex);
        for (auto& e : lmh_rq_entries) {
            if (e.src_ptr == entry.src_ptr && e.n == entry.n && e.k == entry.k &&
                e.psteps == entry.psteps && e.nb1 == entry.nb1) {
                if (!e.batch_alloc.va) {
                    if (patch_no_realloc) return nullptr;
                    const uint64_t padded = (static_cast<uint64_t>(e.n) + 255ULL) & ~255ULL;
                    const uint64_t bounds_bytes = 8ULL * padded * 4ULL;
                    const uint64_t sc_off = (bounds_bytes + 255ULL) & ~255ULL;
                    const size_t alloc_sz = static_cast<size_t>((sc_off + 45056ULL + 4095ULL) & ~4095ULL);
                    KfdAllocation alloc = runtime.alloc(alloc_sz, false);
                    if (!alloc.va) return nullptr;
                    void* ptr = runtime.address(alloc);
                    std::memset(static_cast<uint8_t*>(ptr) + sc_off, 0, 45056u);
                    runtime.mark_host_written();
                    e.batch_alloc = alloc;
                    e.batch_ptr = ptr;
                    e.batch_bounds_off = 0ULL;
                    e.batch_sc_off = sc_off;
                    e.batch_bytes = alloc_sz;
                    layout_reg.set_aux_alloc(KfdSidecarKind::LmheadRq, e.src_ptr, e.src_lo, e.src_hi, alloc, alloc_sz);
                }
                if (out_bounds_off) *out_bounds_off = e.batch_bounds_off;
                if (out_sc_off) *out_sc_off = e.batch_sc_off;
                return e.batch_ptr;
            }
        }
        return nullptr;
    }

    std::optional<LmheadRqEntry> find_lmh_rq(const ggml_tensor* a, uint32_t n, uint32_t k, uint32_t psteps) {
        if (!a || !a->data) return std::nullopt;
        std::lock_guard<std::mutex> lk(lmh_rq_mutex);
        for (const auto& e : lmh_rq_entries) {
            if (e.src_ptr == a->data && e.n == n && e.k == k && e.psteps == psteps && e.nb1 == a->nb[1]) {
                return e;
            }
        }
        return std::nullopt;
    }

    void invalidate_lmh_q4_range(uintptr_t lo, uintptr_t hi) {
        if (lo >= hi) return;
        std::lock_guard<std::mutex> lk(lmh_q4_mutex);
        if (lmh_q4_entries.empty()) return;
        size_t w = 0;
        for (size_t i = 0; i < lmh_q4_entries.size(); ++i) {
            auto& e = lmh_q4_entries[i];
            if (!(lo < e.src_hi && e.src_lo < hi)) {
                if (w != i) lmh_q4_entries[w] = e;
                ++w;
            }
        }
        if (w != lmh_q4_entries.size()) {
            lmh_q4_entries.resize(w);
            zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
        }
    }

    std::optional<LmheadQ4Entry> find_lmh_q4(const ggml_tensor* a, uint32_t n, uint32_t k) {
        if (!a || !a->data) return std::nullopt;
        std::lock_guard<std::mutex> lk(lmh_q4_mutex);
        for (const auto& e : lmh_q4_entries) {
            if (e.src_ptr == a->data && e.n == n && e.k == k && e.nb1 == a->nb[1]) return e;
        }
        return std::nullopt;
    }

    void rebuild_q8_kmaj_index_locked() {
        q8_kmaj_by_ptr.clear();
        q8_kmaj_min_lo = UINTPTR_MAX;
        q8_kmaj_max_hi = 0;
        for (size_t i = 0; i < q8_kmaj_entries.size(); ++i) {
            const auto& e = q8_kmaj_entries[i];
            q8_kmaj_by_ptr[e.src_ptr] = i;
            if (e.src_lo < q8_kmaj_min_lo) q8_kmaj_min_lo = e.src_lo;
            if (e.src_hi > q8_kmaj_max_hi) q8_kmaj_max_hi = e.src_hi;
        }
        q8_kmaj_min_lo_a.store(q8_kmaj_min_lo, std::memory_order_release);
        q8_kmaj_max_hi_a.store(q8_kmaj_max_hi, std::memory_order_release);
    }

    void invalidate_q8_kmaj_range(uintptr_t lo, uintptr_t hi) {
        if (lo >= hi) return;
        const uintptr_t qlo = q8_kmaj_min_lo_a.load(std::memory_order_acquire);
        const uintptr_t qhi = q8_kmaj_max_hi_a.load(std::memory_order_acquire);
        if (__builtin_expect(hi <= qlo || lo >= qhi, 1)) return;
        std::lock_guard<std::mutex> lk(q8_kmaj_mutex);
        if (q8_kmaj_entries.empty() || hi <= q8_kmaj_min_lo || lo >= q8_kmaj_max_hi) return;
        bool changed = false;
        size_t w = 0;
        for (size_t i = 0; i < q8_kmaj_entries.size(); ++i) {
            auto& e = q8_kmaj_entries[i];
            if (lo < e.src_hi && e.src_lo < hi) {
                if (e.alloc.va) {
                    if (q8_kmaj_total_bytes >= e.alloc_bytes) q8_kmaj_total_bytes -= e.alloc_bytes;
                    else q8_kmaj_total_bytes = 0;
                }
                changed = true;
            } else {
                if (w != i) q8_kmaj_entries[w] = e;
                ++w;
            }
        }
        if (changed) {
            q8_kmaj_entries.resize(w);
            rebuild_q8_kmaj_index_locked();
            ++zip_epoch;
        }
    }

    std::optional<Q8KmajEntry> find_q8_kmaj(const ggml_tensor* a, uint32_t n, uint32_t k) {
        if (!a || !a->data) return std::nullopt;
        std::lock_guard<std::mutex> lk(q8_kmaj_mutex);
        auto it = q8_kmaj_by_ptr.find(a->data);
        if (it == q8_kmaj_by_ptr.end()) return std::nullopt;
        const auto& e = q8_kmaj_entries[it->second];
        if (!e.ptr || e.n != n || e.k != k || e.nb1 != a->nb[1]) return std::nullopt;
        return e;
    }

    void rebuild_q8_dc_index_locked() {
        q8_dc_by_ptr.clear();
        q8_dc_min_lo = UINTPTR_MAX;
        q8_dc_max_hi = 0;
        for (size_t i = 0; i < q8_dc_entries.size(); ++i) {
            const auto& e = q8_dc_entries[i];
            q8_dc_by_ptr[e.src_ptr] = i;
            if (e.src_lo < q8_dc_min_lo) q8_dc_min_lo = e.src_lo;
            if (e.src_hi > q8_dc_max_hi) q8_dc_max_hi = e.src_hi;
        }
        q8_dc_min_lo_a.store(q8_dc_min_lo, std::memory_order_release);
        q8_dc_max_hi_a.store(q8_dc_max_hi, std::memory_order_release);
    }

    void invalidate_q8_dc_range(uintptr_t lo, uintptr_t hi) {
        if (lo >= hi) return;
        const uintptr_t qlo = q8_dc_min_lo_a.load(std::memory_order_acquire);
        const uintptr_t qhi = q8_dc_max_hi_a.load(std::memory_order_acquire);
        if (__builtin_expect(hi <= qlo || lo >= qhi, 1)) return;
        std::lock_guard<std::mutex> lk(q8_dc_mutex);
        if (q8_dc_entries.empty() || hi <= q8_dc_min_lo || lo >= q8_dc_max_hi) return;
        bool changed = false;
        size_t w = 0;
        for (size_t i = 0; i < q8_dc_entries.size(); ++i) {
            auto& e = q8_dc_entries[i];
            if (lo < e.src_hi && e.src_lo < hi) {
                if (e.alloc.va) {
                    if (q8_dc_total_bytes >= e.alloc_bytes) q8_dc_total_bytes -= e.alloc_bytes;
                    else q8_dc_total_bytes = 0;
                }
                changed = true;
            } else {
                if (w != i) q8_dc_entries[w] = e;
                ++w;
            }
        }
        if (changed) {
            q8_dc_entries.resize(w);
            rebuild_q8_dc_index_locked();
            ++zip_epoch;
        }
    }

    std::optional<Q8DcEntry> find_q8_dc(const ggml_tensor* a, uint32_t n, uint32_t k) {
        if (!a || !a->data) return std::nullopt;
        std::lock_guard<std::mutex> lk(q8_dc_mutex);
        auto it = q8_dc_by_ptr.find(a->data);
        if (it == q8_dc_by_ptr.end()) return std::nullopt;
        const auto& e = q8_dc_entries[it->second];
        if (!e.ptr || e.n != n || e.k != k || e.nb1 != a->nb[1]) return std::nullopt;
        return e;
    }

    void rebuild_hc_index_locked() {
        hc_by_ptr.clear();
        hc_min_lo = UINTPTR_MAX;
        hc_max_hi = 0;
        for (size_t i = 0; i < hc_entries.size(); ++i) {
            const auto& e = hc_entries[i];
            hc_by_ptr[e.src_ptr] = i;
            if (e.src_lo < hc_min_lo) hc_min_lo = e.src_lo;
            if (e.src_hi > hc_max_hi) hc_max_hi = e.src_hi;
        }
        hc_min_lo_a.store(hc_min_lo, std::memory_order_release);
        hc_max_hi_a.store(hc_max_hi, std::memory_order_release);
    }

    void invalidate_hc_range(uintptr_t lo, uintptr_t hi) {
        if (lo >= hi) return;
        const uintptr_t hlo = hc_min_lo_a.load(std::memory_order_acquire);
        const uintptr_t hhi = hc_max_hi_a.load(std::memory_order_acquire);
        if (__builtin_expect(hi <= hlo || lo >= hhi, 1)) return;
        std::lock_guard<std::mutex> lk(hc_mutex);
        if (hc_entries.empty() || hi <= hc_min_lo || lo >= hc_max_hi) return;
        bool changed = false;
        size_t w = 0;
        for (size_t i = 0; i < hc_entries.size(); ++i) {
            auto& e = hc_entries[i];
            if (lo < e.src_hi && e.src_lo < hi) {
                if (e.alloc.va) {
                    if (hc_total_bytes >= e.pack_bytes) hc_total_bytes -= e.pack_bytes;
                    else hc_total_bytes = 0;
                }
                changed = true;
            } else {
                if (w != i) hc_entries[w] = e;
                ++w;
            }
        }
        if (changed) {
            hc_entries.resize(w);
            rebuild_hc_index_locked();
            ++zip_epoch;
        }
    }

    std::optional<HcPackEntry> find_hc_pack(const ggml_tensor* a) {
        if (!a || !a->data) return std::nullopt;
        std::lock_guard<std::mutex> lk(hc_mutex);
        auto it = hc_by_ptr.find(a->data);
        if (it == hc_by_ptr.end()) return std::nullopt;
        const HcPackEntry& e = hc_entries[it->second];
        if (e.fmt == 0) return std::nullopt;
        if (e.n != static_cast<uint32_t>(a->ne[1]) ||
            e.k != static_cast<uint32_t>(a->ne[0]) ||
            e.nb1 != a->nb[1] ||
            e.type != static_cast<int>(a->type)) return std::nullopt;
        return e;
    }

    bool ensure_hc_pack(const ggml_tensor* a, bool& created_any) {
        if (!a || !a->data) return false;
        if (a->type != GGML_TYPE_BF16 && a->type != GGML_TYPE_Q8_0) return false;
        const uint32_t k = static_cast<uint32_t>(a->ne[0]);
        const uint32_t n = static_cast<uint32_t>(a->ne[1]);
        if (k != 256u || n < 4u || (n & 3u) != 0u) return false;
        const uint32_t n_embd = n >> 2;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(a->data);
        const uint64_t nb1 = a->nb[1];
        if (a->type == GGML_TYPE_BF16) {
            if (a->nb[0] != 2u || (nb1 & 15u) != 0u || (lo & 15u) != 0u) return false;
        } else {
            if (nb1 < 272u || ((lo | nb1) & 1u) != 0u) return false;
        }
        const size_t row_bytes = (a->type == GGML_TYPE_BF16) ? 512u : 272u;
        const uintptr_t hi = lo + static_cast<size_t>(n - 1u) * nb1 + row_bytes;

        {
            std::lock_guard<std::mutex> lk(hc_mutex);
            auto it = hc_by_ptr.find(a->data);
            if (it != hc_by_ptr.end()) {
                const auto& e = hc_entries[it->second];
                if (e.n == n && e.k == k && e.nb1 == nb1 && e.type == static_cast<int>(a->type)) {
                    return e.fmt != 0;
                }
                return false;
            }
            if (hc_total_bytes + static_cast<size_t>(n) * 512u > (2048ULL << 20)) return false;
        }

        const uint8_t* src_base = static_cast<const uint8_t*>(a->data);

        if (a->type == GGML_TYPE_Q8_0) {
            const size_t data_bytes = static_cast<size_t>(n_embd) * 1088u;
            const size_t alloc_sz = (data_bytes + 4095u) & ~size_t(4095u);
            KfdAllocation alloc = runtime.alloc(alloc_sz, false);
            if (!alloc.va) return false;
            std::vector<uint8_t> tmp(data_bytes);
            for (uint32_t i0 = 0; i0 < n_embd; ++i0) {
                uint8_t* grp = tmp.data() + static_cast<size_t>(i0) * 1088u;
                for (uint32_t r = 0; r < 4u; ++r) {
                    const uint8_t* rp = src_base + static_cast<size_t>(i0 + r * n_embd) * nb1;
                    const uint32_t half_base = (r >= 2u) ? 544u : 0u;
                    const uint32_t sub_off   = (r & 1u) ? 8u : 0u;
                    uint16_t* sc_out = reinterpret_cast<uint16_t*>(grp + half_base + 512u + (r & 1u) * 16u);
                    for (uint32_t bi = 0; bi < 8u; ++bi) {
                        const uint8_t* blk = rp + static_cast<size_t>(bi) * 34u;
                        uint16_t d = 0;
                        std::memcpy(&d, blk, 2u);
                        sc_out[bi] = d;
                        for (uint32_t g = 0; g < 4u; ++g) {
                            const uint32_t lane = bi * 4u + g;
                            std::memcpy(grp + half_base + lane * 16u + sub_off, blk + 2u + g * 8u, 8u);
                        }
                    }
                }
            }
            uint8_t* dst_base = static_cast<uint8_t*>(runtime.address(alloc));
            nt_memcpy_to_gtt(dst_base, tmp.data(), data_bytes);
#if defined(__x86_64__) && defined(__AVX2__)
            for (size_t off_c = data_bytes & ~size_t(127u); off_c < data_bytes; off_c += 64u) {
                _mm_clflush(dst_base + off_c);
            }
            _mm_clflush(dst_base);
            _mm_clflush(dst_base + data_bytes - 1u);
            _mm_sfence();
#endif
            bool release_dup = false;
            {
                std::lock_guard<std::mutex> lk(hc_mutex);
                if (hc_by_ptr.find(a->data) != hc_by_ptr.end()) {
                    release_dup = true;
                } else {
                    HcPackEntry e{};
                    e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
                    e.n = n; e.k = k; e.nb1 = nb1; e.type = static_cast<int>(a->type);
                    e.fmt = 2;
                    e.alloc = alloc;
                    e.ptr = dst_base;
                    e.pack_bytes = data_bytes;
                hc_total_bytes += data_bytes;
                hc_entries.push_back(e);
                layout_reg.register_entry(KfdSidecarKind::HcPack, e.src_ptr, e.src_lo, e.src_hi, e.alloc, e.pack_bytes);
                rebuild_hc_index_locked();
                ++zip_epoch;
            }
        }
        if (release_dup) { runtime.release(alloc); return false; }
        if (kfd_config().zip_log) {
            std::fprintf(stderr, "[kfd-hc-pack] BF16 %ux%u: %.2f MB -> %.2f MB (100.00%%, fmt=2)\n",
                         k, n, double(n) * double(k) * 2.0 / 1e6, double(data_bytes) / 1e6);
        }
        created_any = true;
        return true;
        }

        // BF16 -> 4-row per-lane interleaved ZipBF16-4 (1536B/group, 3 x 512B b128!)
        uint64_t hist[256] = {};
        for (uint32_t r = 0; r < n; ++r) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(src_base + static_cast<size_t>(r) * nb1);
            for (uint32_t c = 0; c < 256u; ++c) ++hist[(row[c] >> 7) & 0xffu];
        }
        uint32_t order[256];
        for (uint32_t i = 0; i < 256u; ++i) order[i] = i;
        std::partial_sort(order, order + 15, order + 256,
                          [&](uint32_t x, uint32_t y) { return hist[x] > hist[y]; });
        uint8_t exp2code[256];
        std::memset(exp2code, 15, sizeof(exp2code));
        uint32_t pal_bits[16] = {};
        for (uint32_t i = 0; i < 15u; ++i) {
            exp2code[order[i]] = static_cast<uint8_t>(i);
            pal_bits[i] = order[i] << 23;
        }
        pal_bits[15] = 0u;

        struct EscItemHc { uint32_t col; uint32_t f32_bits; };
        const size_t data_bytes = static_cast<size_t>(n_embd) * 1536u;
        std::vector<uint8_t> payload(256u + data_bytes, 0u);
        std::memcpy(payload.data(), pal_bits, sizeof(pal_bits));
        std::vector<uint32_t> row_esc_cnt(n, 0u);
        std::vector<EscItemHc> all_escs;
        all_escs.reserve(static_cast<size_t>(n));

        for (uint32_t i0 = 0; i0 < n_embd; ++i0) {
            uint8_t* grp = payload.data() + 256u + static_cast<size_t>(i0) * 1536u;
            const uint16_t* rows[4];
            for (uint32_t r = 0; r < 4u; ++r) {
                rows[r] = reinterpret_cast<const uint16_t*>(src_base + static_cast<size_t>(i0 + r * n_embd) * nb1);
            }
            for (uint32_t r = 0; r < 4u; ++r) {
                const uint32_t half_base = (r >= 2u) ? 768u : 0u;
                const uint32_t sub_sm    = (r & 1u) ? 8u : 0u;
                const uint32_t sub_ex    = (r & 1u) ? 4u : 0u;
                const uint16_t* rp = rows[r];
                uint32_t rcnt = 0u;
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    uint8_t* sm_out = grp + half_base + lane * 16u + sub_sm;
                    uint8_t* ex_out = grp + half_base + 512u + lane * 8u + sub_ex;
                    const uint32_t c0 = lane * 8u;
                    for (uint32_t j = 0; j < 8u; j += 2u) {
                        const uint16_t w0 = rp[c0 + j];
                        const uint16_t w1 = rp[c0 + j + 1u];
                        const uint8_t k0 = exp2code[(w0 >> 7) & 0xffu];
                        const uint8_t k1 = exp2code[(w1 >> 7) & 0xffu];
                        ex_out[j >> 1] = static_cast<uint8_t>(k0 | (k1 << 4));
                        if (__builtin_expect(k0 != 15u, 1)) {
                            sm_out[j] = static_cast<uint8_t>((w0 & 0x7fu) | ((w0 >> 8) & 0x80u));
                        } else {
                            sm_out[j] = 0u;
                            all_escs.push_back({c0 + j, static_cast<uint32_t>(w0) << 16});
                            ++rcnt;
                        }
                        if (__builtin_expect(k1 != 15u, 1)) {
                            sm_out[j + 1u] = static_cast<uint8_t>((w1 & 0x7fu) | ((w1 >> 8) & 0x80u));
                        } else {
                            sm_out[j + 1u] = 0u;
                            all_escs.push_back({c0 + j + 1u, static_cast<uint32_t>(w1) << 16});
                            ++rcnt;
                        }
                    }
                }
                row_esc_cnt[i0 * 4u + r] = rcnt;
            }
        }

        const size_t orig_bytes = static_cast<size_t>(n) * 512u;
        uint64_t esc_off_byte = 0;
        uint64_t esc_dat_byte = 0;
        size_t final_bytes = 256u + data_bytes;
        if (!all_escs.empty()) {
            esc_off_byte = (256u + data_bytes + 63u) & ~size_t(63u);
            esc_dat_byte = (esc_off_byte + static_cast<size_t>(n + 1u) * 4u + 63u) & ~size_t(63u);
            final_bytes = esc_dat_byte + all_escs.size() * sizeof(EscItemHc);
        }
        if (final_bytes > (orig_bytes * 90ULL) / 100ULL) {
            std::lock_guard<std::mutex> lk(hc_mutex);
            if (hc_by_ptr.find(a->data) == hc_by_ptr.end()) {
                HcPackEntry e{};
                e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
                e.n = n; e.k = k; e.nb1 = nb1; e.type = static_cast<int>(a->type);
                e.fmt = 0;
                hc_entries.push_back(e);
                rebuild_hc_index_locked();
            }
            return false;
        }
        const size_t alloc_sz = (final_bytes + 4095u) & ~size_t(4095u);
        KfdAllocation alloc = runtime.alloc(alloc_sz, false);
        if (!alloc.va) return false;
        uint8_t* dst_base = static_cast<uint8_t*>(runtime.address(alloc));
        nt_memcpy_to_gtt(dst_base, payload.data(), 256u + data_bytes);
#if defined(__x86_64__) && defined(__AVX2__)
        for (size_t off_c = (256u + data_bytes) & ~size_t(127u); off_c < 256u + data_bytes; off_c += 64u) {
            _mm_clflush(dst_base + off_c);
        }
        for (size_t off_c = 0; off_c < 256u; off_c += 64u) _mm_clflush(dst_base + off_c);
#endif
        if (!all_escs.empty()) {
            uint32_t* eoff = reinterpret_cast<uint32_t*>(dst_base + esc_off_byte);
            uint32_t acc = 0;
            for (uint32_t r = 0; r < n; ++r) { eoff[r] = acc; acc += row_esc_cnt[r]; }
            eoff[n] = acc;
            nt_memcpy_to_gtt(dst_base + esc_dat_byte, all_escs.data(), all_escs.size() * sizeof(EscItemHc));
#if defined(__x86_64__) && defined(__AVX2__)
            for (size_t off_c = 0; off_c < static_cast<size_t>(n + 1u) * 4u; off_c += 64u) {
                _mm_clflush(dst_base + esc_off_byte + off_c);
            }
            nt_flush_edges(dst_base + esc_dat_byte, all_escs.size() * sizeof(EscItemHc));
#endif
        }
#if defined(__x86_64__) && defined(__AVX2__)
        _mm_sfence();
#endif
        bool release_dup = false;
        {
            std::lock_guard<std::mutex> lk(hc_mutex);
            if (hc_by_ptr.find(a->data) != hc_by_ptr.end()) {
                release_dup = true;
            } else {
                HcPackEntry e{};
                e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
                e.n = n; e.k = k; e.nb1 = nb1; e.type = static_cast<int>(a->type);
                e.fmt = 1;
                e.alloc = alloc;
                e.ptr = dst_base;
                e.esc_off_byte = esc_off_byte;
                e.esc_dat_byte = esc_dat_byte;
                e.pack_bytes = final_bytes;
                hc_total_bytes += final_bytes;
                hc_entries.push_back(e);
                layout_reg.register_entry(KfdSidecarKind::HcPack, e.src_ptr, e.src_lo, e.src_hi, e.alloc, e.pack_bytes);
                rebuild_hc_index_locked();
                ++zip_epoch;
            }
        }
        if (release_dup) { runtime.release(alloc); return false; }
        if (kfd_config().zip_log) {
            const double orig_b = double(n) * double(k) * 2.0;
            std::fprintf(stderr, "[kfd-hc-zip1] BF16 %ux%u: %.2f MB -> %.2f MB (%.2f%%, fmt=1)\n",
                         k, n, orig_b / 1e6, double(final_bytes) / 1e6,
                         orig_b > 0.0 ? 100.0 * double(final_bytes) / orig_b : 100.0);
        }
        created_any = true;
        return true;
    }

    static inline float lmhead_f16_to_f32(uint16_t h) {
        const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
        uint32_t e = (h >> 10) & 0x1fu;
        uint32_t m = h & 0x3ffu;
        uint32_t f;
        if (e == 0u) {
            if (m == 0u) {
                f = s;
            } else {
                e = 127u - 14u;
                while ((m & 0x400u) == 0u) { m <<= 1; --e; }
                m &= 0x3ffu;
                f = s | (e << 23) | (m << 13);
            }
        } else if (e == 31u) {
            f = s | 0x7f800000u | (m << 13);
        } else {
            f = s | ((e + (127u - 15u)) << 23) | (m << 13);
        }
        float out;
        std::memcpy(&out, &f, 4);
        return out;
    }
    static inline uint16_t lmhead_f32_to_f16(float v) {
        uint32_t f;
        std::memcpy(&f, &v, 4);
        const uint32_t s = (f >> 16) & 0x8000u;
        const int32_t e = static_cast<int32_t>((f >> 23) & 0xffu) - 127;
        uint32_t m = f & 0x7fffffu;
        if (e > 15) {
            if (e == 128 && m != 0u) return static_cast<uint16_t>(s | 0x7e00u | (m >> 13));
            return static_cast<uint16_t>(s | 0x7c00u);
        }
        if (e < -14) {
            if (e < -24) return static_cast<uint16_t>(s);
            m |= 0x800000u;
            const uint32_t sh = static_cast<uint32_t>(-14 - e) + 13u;
            const uint32_t rnd = 1u << (sh - 1u);
            return static_cast<uint16_t>(s | ((m + rnd) >> sh));
        }
        const uint32_t m_r = m + 0x0fffu + ((m >> 13) & 1u);
        if (m_r & 0x800000u) {
            const int32_t e2 = e + 1;
            if (e2 > 15) return static_cast<uint16_t>(s | 0x7c00u);
            return static_cast<uint16_t>(s | (static_cast<uint32_t>(e2 + 15) << 10));
        }
        return static_cast<uint16_t>(s | (static_cast<uint32_t>(e + 15) << 10) | (m_r >> 13));
    }

    std::optional<ZipEntry> find_lmhead_2bit(const ggml_tensor* a) {
        if (!a || !a->data || a->ne[2] != 1 || a->ne[3] != 1) return std::nullopt;
        std::lock_guard<std::mutex> lk(zip_mutex);
        auto it = zip_by_ptr.find(a->data);
        if (it == zip_by_ptr.end()) return std::nullopt;
        const ZipEntry& e = zip_entries[it->second];
        if (e.fmt != 10 || e.ne2 != 1u) return std::nullopt;
        if (e.n != static_cast<uint32_t>(a->ne[1]) ||
            e.k != static_cast<uint32_t>(a->ne[0]) ||
            e.nb1 != a->nb[1] ||
            e.type != static_cast<int>(a->type)) return std::nullopt;
        return e;
    }

    bool ensure_lmhead_2bit(const ggml_tensor* a, bool& created_any) {
        if (!a || !a->data || a->ne[2] != 1 || a->ne[3] != 1) return false;
        if (a->type != GGML_TYPE_Q8_0 && a->type != GGML_TYPE_Q6_K &&
            a->type != GGML_TYPE_Q4_K && a->type != GGML_TYPE_BF16) return false;
        const uint32_t k = static_cast<uint32_t>(a->ne[0]);
        const uint32_t n = static_cast<uint32_t>(a->ne[1]);
        if (n < 65536u || k < 64u || (k & 63u) != 0u) return false;
        if ((a->type == GGML_TYPE_Q6_K || a->type == GGML_TYPE_Q4_K) && (k & 255u) != 0u) return false;
        const size_t rb = ggml_row_size(a->type, k);
        if (a->nb[0] != ggml_type_size(a->type) || a->nb[1] < rb) return false;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(a->data);
        const uintptr_t hi = lo + static_cast<size_t>(n - 1u) * a->nb[1] + rb;
        {
            std::lock_guard<std::mutex> lk(zip_mutex);
            auto it = zip_by_ptr.find(a->data);
            if (it != zip_by_ptr.end()) {
                const auto& e = zip_entries[it->second];
                return e.fmt == 10 && e.n == n && e.k == k && e.nb1 == a->nb[1] && e.type == static_cast<int>(a->type);
            }
        }
        const uint32_t nblocks = (k + 127u) >> 7;
        const uint64_t row_stride = (static_cast<uint64_t>(nblocks) * 34u + 15u) & ~15ULL;
        const size_t total_bytes = static_cast<size_t>(row_stride) * n;
        KfdAllocation alloc = runtime.alloc_vram(total_bytes);
        if (!alloc.va) return false;
        uint8_t* dst_base = static_cast<uint8_t*>(runtime.address(alloc));
        const uint8_t* src_base = static_cast<const uint8_t*>(a->data);
        const size_t src_nb1 = a->nb[1];
        const bool is_soa = find_soa_exact(a, n, k);
        const ggml_type atype = a->type;
        const uint32_t n_threads = std::min<uint32_t>(16u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
        auto encode_rows = [&](uint32_t r_beg, uint32_t r_end) {
            std::vector<uint8_t> aos_panel;
            if (is_soa) aos_panel.resize(16u * rb);
            std::vector<uint8_t> row_out(static_cast<size_t>(row_stride), 0u);
            float w[128];
            uint8_t c[128];
            for (uint32_t r_grp = r_beg; r_grp < r_end; ) {
                const uint32_t grp_end = is_soa ? std::min(r_end, (r_grp & ~15u) + 16u) : r_end;
                if (is_soa) {
                    const uint32_t panel_r0 = r_grp & ~15u;
                    const uint8_t* tile_src = src_base + static_cast<size_t>(panel_r0) * rb;
                    soa_transform_rows(atype, tile_src, aos_panel.data(), 16u, k, 0u, 16u, false);
                }
                for (uint32_t r = r_grp; r < grp_end; ++r) {
                    const uint8_t* srow = is_soa
                        ? (aos_panel.data() + static_cast<size_t>(r & 15u) * rb)
                        : (src_base + static_cast<size_t>(r) * src_nb1);
                    uint8_t* qs_dst = row_out.data();
                    uint16_t* d_dst = reinterpret_cast<uint16_t*>(row_out.data() + static_cast<size_t>(nblocks) * 32u);
                    for (uint32_t bi = 0u; bi < nblocks; ++bi) {
                        const uint32_t k_off = bi * 128u;
                        const uint32_t valid = std::min<uint32_t>(128u, k - k_off);
                        if (valid < 128u) std::memset(w + valid, 0, (128u - valid) * sizeof(float));
                        if (atype == GGML_TYPE_BF16) {
                            const uint8_t* bp = srow + static_cast<size_t>(k_off) * 2u;
                            for (uint32_t i = 0u; i < valid; ++i) {
                                uint16_t bh;
                                std::memcpy(&bh, bp + i * 2u, 2);
                                const uint32_t u = static_cast<uint32_t>(bh) << 16;
                                std::memcpy(&w[i], &u, 4);
                            }
                        } else if (atype == GGML_TYPE_Q8_0) {
                            const uint32_t n_sb = valid >> 5;
                            for (uint32_t sb = 0u; sb < n_sb; ++sb) {
                                const uint8_t* bp = srow + static_cast<size_t>(bi * 4u + sb) * 34u;
                                uint16_t dh;
                                std::memcpy(&dh, bp, 2);
                                const float df = lmhead_f16_to_f32(dh);
                                const int8_t* qp = reinterpret_cast<const int8_t*>(bp + 2u);
                                for (uint32_t i = 0u; i < 32u; ++i) w[sb * 32u + i] = df * static_cast<float>(qp[i]);
                            }
                        } else if (atype == GGML_TYPE_Q4_K) {
                            const uint8_t* bp = srow + static_cast<size_t>(bi >> 1) * 144u;
                            const uint32_t h = bi & 1u;
                            uint16_t dh, dmh;
                            std::memcpy(&dh, bp, 2);
                            std::memcpy(&dmh, bp + 2u, 2);
                            const float df = lmhead_f16_to_f32(dh);
                            const float dmf = lmhead_f16_to_f32(dmh);
                            const uint8_t* sc_p = bp + 4u;
                            uint32_t sc[8], mn[8];
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                sc[j] = sc_p[j] & 63u;
                                mn[j] = sc_p[j + 4u] & 63u;
                            }
                            for (uint32_t j = 4u; j < 8u; ++j) {
                                sc[j] = (sc_p[j + 4u] & 0x0fu) | ((sc_p[j - 4u] >> 6) << 4);
                                mn[j] = (sc_p[j + 4u] >> 4)    | ((sc_p[j] >> 6) << 4);
                            }
                            for (uint32_t g = 0u; g < 2u; ++g) {
                                const uint32_t sb_i = h * 4u + g * 2u;
                                const float d1 = df * static_cast<float>(sc[sb_i]);
                                const float m1 = dmf * static_cast<float>(mn[sb_i]);
                                const float d2 = df * static_cast<float>(sc[sb_i + 1u]);
                                const float m2 = dmf * static_cast<float>(mn[sb_i + 1u]);
                                const uint8_t* qp = bp + 16u + h * 64u + g * 32u;
                                for (uint32_t l = 0u; l < 32u; ++l) {
                                    w[g * 64u + l]       = d1 * static_cast<float>(qp[l] & 0x0fu) - m1;
                                    w[g * 64u + 32u + l] = d2 * static_cast<float>(qp[l] >> 4)    - m2;
                                }
                            }
                        } else {
                            // GGML_TYPE_Q6_K: 210B per 256 elems, bi & 1 selects half 0 or 1
                            const uint8_t* bp = srow + static_cast<size_t>(bi >> 1) * 210u;
                            const uint32_t h = bi & 1u;
                            uint16_t dh;
                            std::memcpy(&dh, bp + 208u, 2);
                            const float df = lmhead_f16_to_f32(dh);
                            const uint8_t* ql = bp + h * 64u;
                            const uint8_t* qh = bp + 128u + h * 32u;
                            const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192u + h * 8u);
                            for (uint32_t l = 0u; l < 32u; ++l) {
                                const uint32_t is = l >> 4;
                                const int q1 = static_cast<int>((ql[l +  0u] & 0x0fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                                const int q2 = static_cast<int>((ql[l + 32u] & 0x0fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                                const int q3 = static_cast<int>((ql[l +  0u] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                                const int q4 = static_cast<int>((ql[l + 32u] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                                w[l +  0u] = df * static_cast<float>(sc[is + 0u] * q1);
                                w[l + 32u] = df * static_cast<float>(sc[is + 2u] * q2);
                                w[l + 64u] = df * static_cast<float>(sc[is + 4u] * q3);
                                w[l + 96u] = df * static_cast<float>(sc[is + 6u] * q4);
                            }
                        }
                        float sum_sq = 0.0f;
                        for (uint32_t i = 0u; i < valid; ++i) sum_sq += w[i] * w[i];
                        const float rms = std::sqrt(sum_sq / static_cast<float>(valid));
                        if (rms == 0.0f) {
                            std::memset(c, 1, 128u);
                            d_dst[bi] = 0u;
                        } else {
                            float num = 0.0f, den = 0.0f;
                            for (uint32_t i = 0u; i < valid; ++i) {
                                const uint8_t ci = (w[i] < -rms) ? 0u : ((w[i] < 0.0f) ? 1u : ((w[i] < rms) ? 2u : 3u));
                                c[i] = ci;
                                const float q = static_cast<float>(static_cast<int>(ci) * 2 - 3);
                                num += w[i] * q;
                                den += q * q;
                            }
                            for (uint32_t i = valid; i < 128u; ++i) c[i] = 1u;
                            d_dst[bi] = lmhead_f32_to_f16(den > 0.0f ? (num / den) : 0.0f);
                        }
                        uint8_t* qb = qs_dst + static_cast<size_t>(bi) * 32u;
                        for (uint32_t wi = 0u; wi < 8u; ++wi) {
                            const uint32_t e = wi * 16u;
                            for (uint32_t b = 0u; b < 4u; ++b) {
                                qb[wi * 4u + b] = static_cast<uint8_t>(
                                    c[e + b] | (c[e + b + 4u] << 2) | (c[e + b + 8u] << 4) | (c[e + b + 12u] << 6));
                            }
                        }
                    }
                    nt_memcpy_to_gtt(dst_base + static_cast<size_t>(r) * static_cast<size_t>(row_stride),
                                     row_out.data(), static_cast<size_t>(row_stride));
                }
                r_grp = grp_end;
            }
        };
        if (n_threads <= 1u) {
            encode_rows(0u, n);
        } else {
            const uint32_t n_p16 = (n + 15u) >> 4;
            const uint32_t ch = ((n_p16 + n_threads - 1u) / n_threads) << 4;
            std::vector<std::thread> ws;
            for (uint32_t t = 1u; t < n_threads; ++t) {
                const uint32_t a_r = std::min(n, t * ch), b_r = std::min(n, (t + 1u) * ch);
                if (a_r < b_r) ws.emplace_back(encode_rows, a_r, b_r);
            }
            encode_rows(0u, std::min(n, ch));
            for (auto& th : ws) th.join();
        }
        bool release_dup = false;
        {
            std::lock_guard<std::mutex> lk(zip_mutex);
            if (zip_by_ptr.find(a->data) != zip_by_ptr.end()) {
                release_dup = true;
            } else {
                ZipEntry e{};
                e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
                e.n = n; e.k = k; e.ne2 = 1u; e.nb1 = src_nb1; e.type = static_cast<int>(atype);
                e.fmt = 10; e.alloc = alloc; e.ptr = dst_base;
                e.row_stride = row_stride;
                e.orig_bytes = static_cast<size_t>(n) * rb;
                e.zip_bytes = total_bytes;
                zip_total_bytes += total_bytes;
                zip_entries.push_back(e);
                layout_reg.register_entry(KfdSidecarKind::Zip, e.src_ptr, e.src_lo, e.src_hi, e.alloc, e.zip_bytes);
                rebuild_zip_index_locked();
                ++zip_epoch;
            }
        }
        if (release_dup) { runtime.release(alloc); return false; }
        created_any = true;
        return true;
    }

    std::optional<ZipEntry> find_zip(const ggml_tensor* a) {
        if (!a || !a->data || a->ne[2] != 1 || a->ne[3] != 1) return std::nullopt;
        std::lock_guard<std::mutex> lk(zip_mutex);
        auto it = zip_by_ptr.find(a->data);
        if (it == zip_by_ptr.end()) return std::nullopt;
        const ZipEntry& e = zip_entries[it->second];
        if (e.fmt < 1 || e.fmt > 3 || e.ne2 != 1u) return std::nullopt;
        if (e.n != static_cast<uint32_t>(a->ne[1]) ||
            e.k != static_cast<uint32_t>(a->ne[0]) ||
            e.nb1 != a->nb[1] ||
            e.type != static_cast<int>(a->type)) return std::nullopt;
        return e;
    }

    bool ensure_zip_bf16(const ggml_tensor* a, bool& created_any) {
        if (!a || !a->data || a->type != GGML_TYPE_BF16) return false;
        const uint32_t k = static_cast<uint32_t>(a->ne[0]);
        const uint32_t n = static_cast<uint32_t>(a->ne[1]);
        const uint64_t ne = static_cast<uint64_t>(n) * k;
        if (ne < 1048576ULL || (k & 255u) != 0u || a->nb[0] != 2u || (a->nb[1] & 15u) != 0u || a->nb[1] < static_cast<size_t>(k) * 2u) return false;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(a->data);
        if ((lo & 15u) != 0u) return false;
        const size_t orig_bytes = static_cast<size_t>(ne) * 2u;
        const uintptr_t hi = lo + (n > 0 ? (static_cast<size_t>(n - 1u) * a->nb[1] + static_cast<size_t>(k) * 2u) : 0u);

        {
            std::lock_guard<std::mutex> lk(zip_mutex);
            auto it = zip_by_ptr.find(a->data);
            if (it != zip_by_ptr.end()) {
                const auto& e = zip_entries[it->second];
                if (e.n == n && e.k == k && e.nb1 == a->nb[1] && e.type == static_cast<int>(a->type)) {
                    return e.fmt != 0;
                }
                return false; // different view at same address: skip safely
            }
            if (zip_total_bytes + (orig_bytes * 3u) / 4u > zip_max_budget_bytes()) return false;
        }

        const uint8_t* src_base = static_cast<const uint8_t*>(a->data);
        const uint64_t nb1 = a->nb[1];

        // Pass 1: Fast exponent histogram (sample rows if very large)
        uint64_t hist[256] = {};
        const uint32_t row_step = (ne >= 4194304ULL && n >= 64u) ? 8u : 1u;
        uint64_t sampled = 0;
        for (uint32_t r = 0; r < n; r += row_step) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(src_base + static_cast<size_t>(r) * nb1);
            for (uint32_t c = 0; c < k; ++c) {
                ++hist[(row[c] >> 7) & 0xffu];
            }
            sampled += k;
        }
        uint32_t order[256];
        for (uint32_t i = 0; i < 256u; ++i) order[i] = i;
        std::partial_sort(order, order + 15, order + 256,
                          [&](uint32_t x, uint32_t y) { return hist[x] > hist[y]; });
        auto cache_incompressible = [&]() {
            std::lock_guard<std::mutex> lk(zip_mutex);
            if (zip_by_ptr.find(a->data) == zip_by_ptr.end()) {
                ZipEntry e{};
                e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
                e.n = n; e.k = k; e.nb1 = nb1; e.type = static_cast<int>(a->type);
                e.fmt = 0; e.orig_bytes = orig_bytes;
                zip_entries.push_back(e);
                rebuild_zip_index_locked();
            }
        };

        // Zip mode selection: auto (0) picks ZipBF16-3 (352B 32B-aligned tile + 1-byte raw_exp, ~11.15 b/w = 69.7%)
        // for long-K concentrated BF16 matrices (k >= 4096, Top-7 >= 98.0%, final <= 71.5%) where pipelining hides
        // escape-table latency and beats ZipBF16-4 + NT; otherwise falls back cleanly to ZipBF16-4 + NT (75.2%).
        static const int zip_mode_env = []() -> int {
            const char* e = std::getenv("GGML_KFD_ZIP_MODE");
            if (!e || !e[0]) return 0;
            if (e[0] == '3') return 3;
            if (e[0] == '4') return 4;
            return 0;
        }();
        uint64_t top7_cnt = 0;
        for (uint32_t i = 0; i < 7u; ++i) top7_cnt += hist[order[i]];
        const bool w7_try_zip3 = (k >= 512u && k <= 7936u) && (top7_cnt * 1000ULL >= sampled * 850ULL);
        const bool try_zip3 = (k >= 512u && k <= 7936u) &&
            ((zip_mode_env == 3) || (zip_mode_env == 0 && w7_try_zip3));

        if (try_zip3) {
            uint8_t exp2code3[256];
            std::memset(exp2code3, 7, sizeof(exp2code3));
            uint32_t pal_bits3[8] = {};
            for (uint32_t i = 0; i < 7u; ++i) {
                exp2code3[order[i]] = static_cast<uint8_t>(i);
                pal_bits3[i] = order[i] << 23;
            }
            pal_bits3[7] = 0u;

            const uint32_t ntiles = k >> 8;
            const uint64_t row_stride3 = static_cast<uint64_t>(ntiles) * 352u;
            const size_t max_allowed3 = (orig_bytes * 820ULL) / 1000ULL;

            // Contiguous-Row ZipBF16-3 (fmt=3): [tiles][rel_off][esc_bytes] per row in ONE 32B-aligned DRAM burst!
            if (ntiles <= 128u) {
                const uint32_t rel_pad = ((ntiles + 1u) * 2u + 15u) & ~15u;
                const size_t rows_start = (256u + static_cast<size_t>(n) * 4u + 63u) & ~size_t(63u);
                const uint32_t n_threads3c = (ne >= 1048576ULL)
                    ? std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency() / 2u))
                    : 1u;
                std::vector<uint32_t> row_len32(n, 0u);
                std::vector<std::vector<uint8_t>> thr_bufs(n_threads3c);
                std::vector<uint64_t> thr_escs_cnt(n_threads3c, 0ULL);

                auto encode_range3c = [&](uint32_t tid, uint32_t r_beg, uint32_t r_end) {
                    auto& out_b = thr_bufs[tid];
                    const size_t est_row = static_cast<size_t>(row_stride3) + rel_pad + static_cast<size_t>(k >> 4) + 32u;
                    out_b.reserve(static_cast<size_t>(r_end - r_beg) * est_row);
                    std::vector<uint8_t> r_escs;
                    r_escs.reserve(static_cast<size_t>(k >> 3));
                    std::vector<uint16_t> rel_r(ntiles + 1u);
                    uint64_t my_esc_tot = 0;
                    for (uint32_t r = r_beg; r < r_end; ++r) {
                        const uint16_t* srow = reinterpret_cast<const uint16_t*>(src_base + static_cast<size_t>(r) * nb1);
                        const size_t base_pos = out_b.size();
                        out_b.resize(base_pos + static_cast<size_t>(row_stride3) + rel_pad, 0u);
                        r_escs.clear();
                        uint32_t rcnt = 0;
                        for (uint32_t t = 0; t < ntiles; ++t) {
                            const uint16_t* st = srow + (t << 8);
                            uint8_t* sm_out = out_b.data() + base_pos + static_cast<size_t>(t) * 352u;
                            uint8_t* ex_out = sm_out + 256u;
                            rel_r[t] = static_cast<uint16_t>(rcnt);
                            uint8_t codes[256];
                            bool any_esc = false;
                            for (uint32_t l = 0; l < 32u; ++l) {
                                uint32_t ex24 = 0u;
                                const uint32_t base = l << 3;
                                for (uint32_t j = 0; j < 8u; ++j) {
                                    const uint16_t w = st[base + j];
                                    const uint8_t c = exp2code3[(w >> 7) & 0xffu];
                                    codes[base + j] = c;
                                    ex24 |= static_cast<uint32_t>(c) << (j * 3u);
                                    sm_out[base + j] = static_cast<uint8_t>((w & 0x7fu) | ((w >> 8) & 0x80u));
                                    if (__builtin_expect(c == 7u, 0)) any_esc = true;
                                }
                                ex_out[l * 3u + 0u] = static_cast<uint8_t>(ex24 & 0xffu);
                                ex_out[l * 3u + 1u] = static_cast<uint8_t>((ex24 >> 8) & 0xffu);
                                ex_out[l * 3u + 2u] = static_cast<uint8_t>((ex24 >> 16) & 0xffu);
                            }
                            if (any_esc) {
                                for (uint32_t j = 0; j < 8u; ++j) {
                                    for (uint32_t l = 0; l < 32u; ++l) {
                                        const uint32_t idx = (l << 3) + j;
                                        if (__builtin_expect(codes[idx] == 7u, 0)) {
                                            r_escs.push_back(static_cast<uint8_t>((st[idx] >> 7) & 0xffu));
                                            ++rcnt;
                                        }
                                    }
                                }
                            }
                        }
                        rel_r[ntiles] = static_cast<uint16_t>(rcnt);
                        std::memcpy(out_b.data() + base_pos + static_cast<size_t>(row_stride3),
                                    rel_r.data(), static_cast<size_t>(ntiles + 1u) * sizeof(uint16_t));
                        const size_t row_bytes_pad = (static_cast<size_t>(row_stride3) + rel_pad + rcnt + 31u) & ~size_t(31u);
                        out_b.resize(base_pos + row_bytes_pad, 0u);
                        if (rcnt > 0) {
                            std::memcpy(out_b.data() + base_pos + static_cast<size_t>(row_stride3) + rel_pad,
                                        r_escs.data(), rcnt);
                        }
                        row_len32[r] = static_cast<uint32_t>(row_bytes_pad >> 5);
                        my_esc_tot += rcnt;
                    }
                    thr_escs_cnt[tid] = my_esc_tot;
                };

                if (n_threads3c <= 1u) {
                    encode_range3c(0, 0, n);
                } else {
                    std::vector<std::thread> workers;
                    workers.reserve(n_threads3c - 1u);
                    const uint32_t chunk = (n + n_threads3c - 1u) / n_threads3c;
                    for (uint32_t t = 1u; t < n_threads3c; ++t) {
                        const uint32_t rb = std::min(n, t * chunk);
                        const uint32_t re = std::min(n, rb + chunk);
                        workers.emplace_back(encode_range3c, t, rb, re);
                    }
                    encode_range3c(0, 0, std::min(n, chunk));
                    for (auto& w : workers) w.join();
                }

                size_t total_row_bytes = 0;
                uint64_t total_esc3c = 0;
                for (uint32_t t = 0; t < n_threads3c; ++t) {
                    total_row_bytes += thr_bufs[t].size();
                    total_esc3c += thr_escs_cnt[t];
                }
                const size_t final_bytes3c = rows_start + total_row_bytes + 64u;
                if (final_bytes3c <= max_allowed3 && (final_bytes3c >> 5) <= 0xffffffffULL) {
                    const size_t exact_sz = (final_bytes3c + 4095u) & ~size_t(4095u);
                    KfdAllocation alloc3c = runtime.alloc(exact_sz, false);
                    if (alloc3c.va) {
                        uint8_t* dst3c = static_cast<uint8_t*>(runtime.address(alloc3c));
                        uint8_t hdr3c[256] = {};
                        std::memcpy(hdr3c, pal_bits3, sizeof(pal_bits3));
                        nt_memcpy_to_gtt(dst3c, hdr3c, 256);
                        uint32_t* roff = reinterpret_cast<uint32_t*>(dst3c + 256u);
                        uint32_t cur32 = static_cast<uint32_t>(rows_start >> 5);
                        for (uint32_t r = 0; r < n; ++r) {
                            roff[r] = cur32;
                            cur32 += row_len32[r];
                        }
                        size_t dst_pos = rows_start;
                        for (uint32_t t = 0; t < n_threads3c; ++t) {
                            if (!thr_bufs[t].empty()) {
                                uint8_t* dp = dst3c + dst_pos;
                                const size_t nb = thr_bufs[t].size();
                                nt_memcpy_to_gtt(dp, thr_bufs[t].data(), nb);
#if defined(__x86_64__) && defined(__AVX2__)
                                _mm_clflush(dp);
                                for (size_t off_c = nb & ~size_t(127u); off_c < nb; off_c += 64u) _mm_clflush(dp + off_c);
                                _mm_clflush(dp + nb - 1u);
#endif
                                dst_pos += nb;
                            }
                        }
#if defined(__x86_64__) && defined(__AVX2__)
                        for (size_t off_c = 0; off_c < rows_start; off_c += 64u) _mm_clflush(dst3c + off_c);
                        _mm_sfence();
#endif
                        const bool zip_log3c = kfd_config().zip_log;
                        if (zip_log3c) {
                            std::fprintf(stderr, "[kfd-zip3c] BF16 %ux%u: %.2f MB -> %.2f MB (%.2f%%, esc=%llu = %.3f%%)\n",
                                         k, n, orig_bytes / 1e6, final_bytes3c / 1e6,
                                         100.0 * double(final_bytes3c) / double(orig_bytes),
                                         static_cast<unsigned long long>(total_esc3c),
                                         100.0 * double(total_esc3c) / double(ne));
                        }
                        bool release_dup = false;
                        {
                            std::lock_guard<std::mutex> lk(zip_mutex);
                            if (zip_by_ptr.find(a->data) != zip_by_ptr.end()) {
                                release_dup = true;
                            } else {
                                ZipEntry e{};
                                e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
                                e.n = n; e.k = k; e.nb1 = nb1; e.type = static_cast<int>(a->type);
                                e.fmt = 3;
                                e.alloc = alloc3c;
                                e.ptr = dst3c;
                                e.row_stride = row_stride3;
                                e.esc_off_byte = 256u;
                                e.esc_dat_byte = rel_pad;
                                e.orig_bytes = orig_bytes;
                                e.zip_bytes = final_bytes3c;
                                zip_total_bytes += final_bytes3c;
                                zip_entries.push_back(e);
                                layout_reg.register_entry(KfdSidecarKind::Zip, e.src_ptr, e.src_lo, e.src_hi, e.alloc, e.zip_bytes);
                                rebuild_zip_index_locked();
                                ++zip_epoch;
                            }
                        }
                        if (release_dup) { runtime.release(alloc3c); return false; }
                        created_any = true;
                        return true;
                    }
                }
            }
        }
        cache_incompressible();
        return false;
    }

    // Wave-6B Jackpot #1: Lossless 100% Bit-Exact BF16-in-F32 Router Compressor (ZipBF16-3 fmt=2 or plain BF16 fmt=3)
    // Verifies (w & 0xFFFF) == 0 on EVERY element of F32 router weight tensor; falls back cleanly to F32 if ANY bit is non-zero!
    std::optional<ZipEntry> find_f32_router_zip(const ggml_tensor* a) {
        if (!a || !a->data || a->type != GGML_TYPE_F32 || a->ne[2] != 1 || a->ne[3] != 1) return std::nullopt;
        if (a->nb[0] != 4u) return std::nullopt;
        const uint32_t k = static_cast<uint32_t>(a->ne[0]);
        const uint32_t n = static_cast<uint32_t>(a->ne[1]);
        std::lock_guard<std::mutex> lk(zip_mutex);
        auto it = zip_by_ptr.find(a->data);
        if (it == zip_by_ptr.end()) return std::nullopt;
        const ZipEntry& e = zip_entries[it->second];
        if (e.n == n && e.k == k && e.nb1 == a->nb[1] && e.type == static_cast<int>(GGML_TYPE_F32) &&
            (e.fmt == 2 || e.fmt == 3)) {
            return e;
        }
        return std::nullopt;
    }

    bool ensure_f32_router_zip(const ggml_tensor* a, bool& created_any) {
        if (!a || !a->data || a->type != GGML_TYPE_F32 || a->ne[2] != 1 || a->ne[3] != 1) return false;
        if (a->nb[0] != 4u) return false;
        const uint32_t k = static_cast<uint32_t>(a->ne[0]);
        const uint32_t n = static_cast<uint32_t>(a->ne[1]);
        if (n < 8u || n > 256u || k < 256u || (k & 255u) != 0u || a->nb[1] != static_cast<uint64_t>(k) * 4u) return false;
        constexpr int rzip_mode = 2;

        {
            std::lock_guard<std::mutex> lk(zip_mutex);
            auto it = zip_by_ptr.find(a->data);
            if (it != zip_by_ptr.end()) {
                const ZipEntry& e = zip_entries[it->second];
                return (e.n == n && e.k == k && e.nb1 == a->nb[1] && e.type == static_cast<int>(GGML_TYPE_F32) &&
                        (e.fmt == 2 || e.fmt == 3));
            }
        }

        const uintptr_t lo = reinterpret_cast<uintptr_t>(a->data);
        const size_t orig_bytes = static_cast<size_t>(n) * static_cast<size_t>(a->nb[1]);
        const uintptr_t hi = lo + orig_bytes;
        const uint32_t* w32 = static_cast<const uint32_t*>(a->data);
        const size_t ne = static_cast<size_t>(n) * static_cast<size_t>(k);

        // Step 1: 100% lossless bit-exact verification: every F32 element must have low16 == 0!
        std::vector<uint16_t> bf16(ne);
        uint32_t hist[256] = {};
        for (size_t idx = 0; idx < ne; ++idx) {
            const uint32_t w = w32[idx];
            if (__builtin_expect((w & 0xffffu) != 0u, 0)) {
                std::lock_guard<std::mutex> lk(zip_mutex);
                if (zip_by_ptr.find(a->data) == zip_by_ptr.end()) {
                    ZipEntry e{};
                    e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
                    e.n = n; e.k = k; e.nb1 = a->nb[1]; e.type = static_cast<int>(GGML_TYPE_F32);
                    e.fmt = 0;
                    zip_entries.push_back(e);
                    rebuild_zip_index_locked();
                }
                return false;
            }
            const uint16_t b = static_cast<uint16_t>(w >> 16);
            bf16[idx] = b;
            ++hist[(b >> 7) & 0xffu];
        }

        // Step 2: Try exact ZipBF16-3 (fmt=2, ~11.1 b/w -> ~2.87x smaller than F32!) if rzip_mode == 2
        if (rzip_mode == 2) {
            uint32_t order[256];
            for (uint32_t i = 0; i < 256u; ++i) order[i] = i;
            std::partial_sort(order, order + 7, order + 256, [&](uint32_t x, uint32_t y) { return hist[x] > hist[y]; });
            uint64_t top7_cnt = 0;
            for (uint32_t i = 0; i < 7u; ++i) top7_cnt += hist[order[i]];
            if (top7_cnt * 1000ULL >= static_cast<uint64_t>(ne) * 900ULL) {
                uint8_t exp2code3[256];
                std::memset(exp2code3, 7, sizeof(exp2code3));
                uint32_t pal_bits3[8] = {};
                for (uint32_t i = 0; i < 7u; ++i) {
                    exp2code3[order[i]] = static_cast<uint8_t>(i);
                    pal_bits3[i] = order[i] << 23;
                }
                pal_bits3[7] = 0u;
                const uint32_t ntiles = k >> 8;
                const uint64_t row_stride3 = static_cast<uint64_t>(ntiles) * 352u;
                const size_t data_bytes3 = static_cast<size_t>(n) * static_cast<size_t>(row_stride3);
                const size_t esc_off_byte3 = (256u + data_bytes3 + 63u) & ~size_t(63u);
                const size_t meta_bytes3 = static_cast<size_t>(n) * 4u + static_cast<size_t>(n) * static_cast<size_t>(ntiles + 1u) * 2u;
                const size_t esc_dat_byte3 = (esc_off_byte3 + meta_bytes3 + 63u) & ~size_t(63u);
                const uint64_t exact_esc = static_cast<uint64_t>(ne) - top7_cnt;
                const size_t total_bytes3 = (esc_dat_byte3 + static_cast<size_t>(exact_esc) + 4095u) & ~size_t(4095u);
                // Only use Zip3 if strictly smaller than plain BF16!
                if (total_bytes3 < ne * 2u) {
                    KfdAllocation alloc3 = runtime.alloc(total_bytes3, false);
                    if (alloc3.va) {
                        uint8_t* dst3 = static_cast<uint8_t*>(runtime.address(alloc3));
                        std::memset(dst3, 0, 256);
                        std::memcpy(dst3, pal_bits3, sizeof(pal_bits3));
                        uint32_t* row_ebase = reinterpret_cast<uint32_t*>(dst3 + esc_off_byte3);
                        uint16_t* rel_all = reinterpret_cast<uint16_t*>(dst3 + esc_off_byte3 + static_cast<size_t>(n) * 4u);
                        uint8_t* esc_out = dst3 + esc_dat_byte3;
                        uint32_t esc_pos = 0u;
                        for (uint32_t r = 0; r < n; ++r) {
                            const uint16_t* srow = bf16.data() + static_cast<size_t>(r) * k;
                            uint8_t* drow = dst3 + 256u + static_cast<size_t>(r) * static_cast<size_t>(row_stride3);
                            uint16_t* rel_r = rel_all + static_cast<size_t>(r) * static_cast<size_t>(ntiles + 1u);
                            row_ebase[r] = esc_pos;
                            uint32_t rcnt = 0u;
                            for (uint32_t t = 0; t < ntiles; ++t) {
                                const uint16_t* st = srow + (t << 8);
                                uint8_t* sm_out = drow + static_cast<size_t>(t) * 352u;
                                uint8_t* ex_out = sm_out + 256u;
                                rel_r[t] = static_cast<uint16_t>(rcnt);
                                uint8_t codes[256];
                                bool any_esc = false;
                                for (uint32_t l = 0; l < 32u; ++l) {
                                    uint32_t ex24 = 0u;
                                    const uint32_t base = l << 3;
                                    for (uint32_t j = 0; j < 8u; ++j) {
                                        const uint16_t w = st[base + j];
                                        const uint8_t c = exp2code3[(w >> 7) & 0xffu];
                                        codes[base + j] = c;
                                        ex24 |= static_cast<uint32_t>(c) << (j * 3u);
                                        sm_out[base + j] = static_cast<uint8_t>((w & 0x7fu) | ((w >> 8) & 0x80u));
                                        if (__builtin_expect(c == 7u, 0)) any_esc = true;
                                    }
                                    ex_out[l * 3u + 0u] = static_cast<uint8_t>(ex24 & 0xffu);
                                    ex_out[l * 3u + 1u] = static_cast<uint8_t>((ex24 >> 8) & 0xffu);
                                    ex_out[l * 3u + 2u] = static_cast<uint8_t>((ex24 >> 16) & 0xffu);
                                }
                                if (any_esc) {
                                    for (uint32_t j = 0; j < 8u; ++j) {
                                        for (uint32_t l = 0; l < 32u; ++l) {
                                            const uint32_t idx = (l << 3) + j;
                                            if (__builtin_expect(codes[idx] == 7u, 0)) {
                                                esc_out[esc_pos++] = static_cast<uint8_t>((st[idx] >> 7) & 0xffu);
                                                ++rcnt;
                                            }
                                        }
                                    }
                                }
                            }
                            rel_r[ntiles] = static_cast<uint16_t>(rcnt);
                        }
#if defined(__x86_64__)
                        for (size_t off_c = 0; off_c < total_bytes3; off_c += 64u) _mm_clflush(dst3 + off_c);
                        _mm_sfence();
#endif
                        bool release_dup = false, already_has = false;
                        {
                            std::lock_guard<std::mutex> lk(zip_mutex);
                            already_has = (zip_by_ptr.find(a->data) != zip_by_ptr.end());
                            if (already_has || zip_total_bytes + alloc3.size > zip_max_budget_bytes()) {
                                release_dup = true;
                            } else {
                                ZipEntry e{};
                                e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
                                e.n = n; e.k = k; e.nb1 = a->nb[1]; e.type = static_cast<int>(GGML_TYPE_F32);
                                e.fmt = 2;
                                e.alloc = alloc3;
                                e.ptr = dst3;
                                e.row_stride = row_stride3;
                                e.esc_off_byte = esc_off_byte3;
                                e.esc_dat_byte = esc_dat_byte3;
                                e.orig_bytes = orig_bytes;
                                e.zip_bytes = alloc3.size;
                                zip_total_bytes += alloc3.size;
                                zip_entries.push_back(e);
                                layout_reg.register_entry(KfdSidecarKind::Zip, e.src_ptr, e.src_lo, e.src_hi, e.alloc, e.zip_bytes);
                                rebuild_zip_index_locked();
                                ++zip_epoch;
                            }
                        }
                        if (release_dup) { runtime.release(alloc3); return already_has; }
                        created_any = true;
                        return true;
                    }
                }
            }
        }

        // Step 3: Fallback to exact plain BF16 (fmt=3, 2.00x smaller than F32!)
        const size_t bf_bytes = (ne * 2u + 4095u) & ~size_t(4095u);
        {
            std::lock_guard<std::mutex> lk(zip_mutex);
            if (zip_total_bytes + bf_bytes > zip_max_budget_bytes()) return false;
        }
        KfdAllocation alloc_bf = runtime.alloc(bf_bytes, false);
        if (!alloc_bf.va) return false;
        uint8_t* dst_bf = static_cast<uint8_t*>(runtime.address(alloc_bf));
        nt_memcpy_to_gtt(dst_bf, bf16.data(), ne * 2u);
#if defined(__x86_64__)
        nt_flush_edges(dst_bf, ne * 2u);
        _mm_sfence();
#endif
        bool release_dup = false, already_has = false;
        {
            std::lock_guard<std::mutex> lk(zip_mutex);
            already_has = (zip_by_ptr.find(a->data) != zip_by_ptr.end());
            if (already_has || zip_total_bytes + alloc_bf.size > zip_max_budget_bytes()) {
                release_dup = true;
            } else {
                ZipEntry e{};
                e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
                e.n = n; e.k = k; e.nb1 = a->nb[1]; e.type = static_cast<int>(GGML_TYPE_F32);
                e.fmt = 3;
                e.alloc = alloc_bf;
                e.ptr = dst_bf;
                e.row_stride = static_cast<uint64_t>(k) * 2u;
                e.orig_bytes = orig_bytes;
                e.zip_bytes = alloc_bf.size;
                zip_total_bytes += alloc_bf.size;
                zip_entries.push_back(e);
                layout_reg.register_entry(KfdSidecarKind::Zip, e.src_ptr, e.src_lo, e.src_hi, e.alloc, e.zip_bytes);
                rebuild_zip_index_locked();
                ++zip_epoch;
            }
        }
        if (release_dup) { runtime.release(alloc_bf); return already_has; }
        created_any = true;
        return true;
    }

    static size_t zip_max_budget_bytes() {
        static const size_t cap = []() -> size_t {
            const char* e = std::getenv("GGML_KFD_ZIP_MAX_MB");
            if (e && e[0]) return static_cast<size_t>(std::strtoull(e, nullptr, 10)) << 20;
            return size_t(8192) << 20;
        }();
        return cap;
    }

    void cache_zip_incompressible(const ggml_tensor* a, uintptr_t lo, uintptr_t hi,
                                  uint32_t n, uint32_t k, uint32_t ne2, uint64_t nb1, uint64_t nb2,
                                  size_t orig_bytes) {
        std::lock_guard<std::mutex> lk(zip_mutex);
        if (zip_by_ptr.find(a->data) == zip_by_ptr.end()) {
            ZipEntry e{};
            e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
            e.n = n; e.k = k; e.ne2 = ne2; e.nb1 = nb1; e.nb2 = nb2;
            e.type = static_cast<int>(a->type); e.fmt = 0; e.orig_bytes = orig_bytes;
            zip_entries.push_back(e);
            rebuild_zip_index_locked();
        }
    }

    bool commit_zip_contig_rows(const ggml_tensor* a, uintptr_t lo, uintptr_t hi,
                                uint32_t n, uint32_t k, uint32_t ne2, uint64_t nb1, uint64_t nb2,
                                int fmt, const uint32_t pal_hdr[8],
                                uint64_t row_stride, uint32_t rel_pad,
                                const std::vector<uint32_t>& row_len32,
                                const std::vector<std::vector<uint8_t>>& thr_bufs,
                                size_t orig_bytes, size_t max_allowed,
                                uint64_t total_esc, const char* log_tag, bool& created_any) {
        const size_t total_rows = row_len32.size();
        const size_t rows_start = (256u + total_rows * 4u + 63u) & ~size_t(63u);
        size_t total_row_bytes = 0;
        for (const auto& tb : thr_bufs) total_row_bytes += tb.size();
        const size_t final_bytes = rows_start + total_row_bytes + 64u;
        if (final_bytes > max_allowed) return false;
        if ((final_bytes >> 5) > 0xffffffffULL) return false;
        {
            std::lock_guard<std::mutex> lk(zip_mutex);
            if (zip_by_ptr.find(a->data) != zip_by_ptr.end()) return false;
            if (zip_total_bytes + final_bytes > zip_max_budget_bytes()) return false;
        }
        const size_t exact_sz = (final_bytes + 4095u) & ~size_t(4095u);
        KfdAllocation alloc = runtime.alloc(exact_sz, false);
        if (!alloc.va) return false;
        uint8_t* dst = static_cast<uint8_t*>(runtime.address(alloc));
        uint8_t hdr[256] = {};
        std::memcpy(hdr, pal_hdr, 32u);
        nt_memcpy_to_gtt(dst, hdr, 256u);
        uint32_t* roff = reinterpret_cast<uint32_t*>(dst + 256u);
        uint32_t cur32 = static_cast<uint32_t>(rows_start >> 5);
        for (size_t r = 0; r < total_rows; ++r) {
            roff[r] = cur32;
            cur32 += row_len32[r];
        }
        size_t dst_pos = rows_start;
        for (const auto& tb : thr_bufs) {
            if (!tb.empty()) {
                uint8_t* dp = dst + dst_pos;
                const size_t nb = tb.size();
                nt_memcpy_to_gtt(dp, tb.data(), nb);
#if defined(__x86_64__) && defined(__AVX2__)
                _mm_clflush(dp);
                for (size_t off_c = nb & ~size_t(127u); off_c < nb; off_c += 64u) _mm_clflush(dp + off_c);
                _mm_clflush(dp + nb - 1u);
#endif
                dst_pos += nb;
            }
        }
#if defined(__x86_64__) && defined(__AVX2__)
        for (size_t off_c = 0; off_c < rows_start; off_c += 64u) _mm_clflush(dst + off_c);
        _mm_sfence();
#endif
        const bool zip_log = kfd_config().zip_log;
        if (zip_log) {
            const double ne_tot = double(n) * double(k) * double(ne2);
            std::fprintf(stderr, "[%s] %ux%ux%u: %.2f MB -> %.2f MB (%.2f%%, esc=%llu = %.3f%%)\n",
                         log_tag, k, n, ne2, orig_bytes / 1e6, final_bytes / 1e6,
                         100.0 * double(final_bytes) / double(orig_bytes),
                         static_cast<unsigned long long>(total_esc),
                         100.0 * double(total_esc) / std::max(1.0, ne_tot));
        }
        bool release_dup = false;
        {
            std::lock_guard<std::mutex> lk(zip_mutex);
            if (zip_by_ptr.find(a->data) != zip_by_ptr.end() ||
                zip_total_bytes + final_bytes > zip_max_budget_bytes()) {
                release_dup = true;
            } else {
                ZipEntry e{};
                e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
                e.n = n; e.k = k; e.ne2 = ne2; e.nb1 = nb1; e.nb2 = nb2;
                e.type = static_cast<int>(a->type); e.fmt = fmt;
                e.alloc = alloc; e.ptr = dst;
                e.row_stride = row_stride;
                e.esc_off_byte = 256u;
                e.esc_dat_byte = rel_pad;
                e.orig_bytes = orig_bytes;
                e.zip_bytes = final_bytes;
                zip_total_bytes += final_bytes;
                zip_entries.push_back(e);
                layout_reg.register_entry(KfdSidecarKind::Zip, e.src_ptr, e.src_lo, e.src_hi, e.alloc, e.zip_bytes);
                rebuild_zip_index_locked();
                ++zip_epoch;
            }
        }
        if (release_dup) { runtime.release(alloc); return false; }
        created_any = true;
        return true;
    }

    std::optional<ZipEntry> find_zip_f16(const ggml_tensor* a) {
        if (!a || !a->data || a->type != GGML_TYPE_F16 || a->ne[2] != 1 || a->ne[3] != 1) return std::nullopt;
        std::lock_guard<std::mutex> lk(zip_mutex);
        auto it = zip_by_ptr.find(a->data);
        if (it == zip_by_ptr.end()) return std::nullopt;
        const ZipEntry& e = zip_entries[it->second];
        if ((e.fmt != 4 && e.fmt != 5) || e.ne2 != 1u) return std::nullopt;
        if (e.n != static_cast<uint32_t>(a->ne[1]) || e.k != static_cast<uint32_t>(a->ne[0]) ||
            e.nb1 != a->nb[1] || e.type != static_cast<int>(GGML_TYPE_F16)) return std::nullopt;
        return e;
    }

    std::optional<ZipEntry> find_zip_f32(const ggml_tensor* a) {
        if (!a || !a->data || a->type != GGML_TYPE_F32 || a->ne[2] != 1 || a->ne[3] != 1) return std::nullopt;
        std::lock_guard<std::mutex> lk(zip_mutex);
        auto it = zip_by_ptr.find(a->data);
        if (it == zip_by_ptr.end()) return std::nullopt;
        const ZipEntry& e = zip_entries[it->second];
        if ((e.fmt != 6 && e.fmt != 7 && e.fmt != 8) || e.ne2 != 1u) return std::nullopt;
        if (e.n != static_cast<uint32_t>(a->ne[1]) || e.k != static_cast<uint32_t>(a->ne[0]) ||
            e.nb1 != a->nb[1] || e.type != static_cast<int>(GGML_TYPE_F32)) return std::nullopt;
        return e;
    }

    std::optional<ZipEntry> find_zip_fp8(const ggml_tensor* a) {
        if (!a || !a->data || a->type != GGML_TYPE_F8_E4M3 || a->ne[2] != 1 || a->ne[3] != 1) return std::nullopt;
        std::lock_guard<std::mutex> lk(zip_mutex);
        auto it = zip_by_ptr.find(a->data);
        if (it == zip_by_ptr.end()) return std::nullopt;
        const ZipEntry& e = zip_entries[it->second];
        if ((e.fmt != 9 && e.fmt != 10) || e.ne2 != 1u) return std::nullopt;
        if (e.n != static_cast<uint32_t>(a->ne[1]) || e.k != static_cast<uint32_t>(a->ne[0]) ||
            e.nb1 != a->nb[1] || e.type != static_cast<int>(GGML_TYPE_F8_E4M3)) return std::nullopt;
        return e;
    }

    bool ensure_zip_f16(const ggml_tensor* a, bool& created_any) {
        if (!a || !a->data || a->type != GGML_TYPE_F16 || a->ne[2] != 1 || a->ne[3] != 1) return false;
        const uint32_t k = static_cast<uint32_t>(a->ne[0]);
        const uint32_t n = static_cast<uint32_t>(a->ne[1]);
        const uint64_t ne = static_cast<uint64_t>(n) * k;
        if (ne < 1048576ULL || k < 256u || k > 32768u || (k & 255u) != 0u ||
            a->nb[0] != 2u || a->nb[1] < static_cast<uint64_t>(k) * 2u || (a->nb[1] & 15u) != 0u) return false;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(a->data);
        if ((lo & 15u) != 0u) return false;
        const size_t orig_bytes = static_cast<size_t>(ne) * 2u;
        const uintptr_t hi = lo + static_cast<size_t>(n - 1u) * a->nb[1] + static_cast<size_t>(k) * 2u;
        {
            std::lock_guard<std::mutex> lk(zip_mutex);
            auto it = zip_by_ptr.find(a->data);
            if (it != zip_by_ptr.end()) {
                const auto& e = zip_entries[it->second];
                return (e.n == n && e.k == k && e.ne2 == 1u && e.nb1 == a->nb[1] &&
                        e.type == static_cast<int>(GGML_TYPE_F16) && (e.fmt == 4 || e.fmt == 5));
            }
            if (zip_total_bytes + (orig_bytes * 85ULL) / 100ULL > zip_max_budget_bytes()) return false;
        }
        const uint8_t* src_base = static_cast<const uint8_t*>(a->data);
        const uint64_t nb1 = a->nb[1];
        uint64_t hist[32] = {};
        const uint32_t row_step = (ne >= 4194304ULL && n >= 64u) ? 8u : 1u;
        uint64_t sampled = 0;
        for (uint32_t r = 0; r < n; r += row_step) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(src_base + static_cast<size_t>(r) * nb1);
            for (uint32_t c = 0; c < k; ++c) ++hist[(row[c] >> 10) & 0x1fu];
            sampled += k;
        }
        uint32_t order[32];
        for (uint32_t i = 0; i < 32u; ++i) order[i] = i;
        std::partial_sort(order, order + 7, order + 32, [&](uint32_t x, uint32_t y) { return hist[x] > hist[y]; });
        const uint64_t top3_cnt = hist[order[0]] + hist[order[1]] + hist[order[2]];
        uint64_t top7_cnt = top3_cnt;
        for (uint32_t i = 3u; i < 7u; ++i) top7_cnt += hist[order[i]];
        const bool try_z2 = (top3_cnt * 1000ULL >= sampled * 940ULL);
        (void)try_z2;
        const bool try_z2_eff = false;
        const bool try_z3 = (top7_cnt * 1000ULL >= sampled * 950ULL);
        if (!try_z2_eff && !try_z3) {
            cache_zip_incompressible(a, lo, hi, n, k, 1u, nb1, 0u, orig_bytes);
            return false;
        }
        const uint32_t ntiles = k >> 8;
        const uint32_t rel_pad = ((ntiles + 1u) * 2u + 15u) & ~15u;
        const uint32_t tile_b = try_z2_eff ? 416u : 448u;
        const uint64_t row_stride = static_cast<uint64_t>(ntiles) * tile_b;
        const uint32_t n_thr = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency() / 2u));
        std::vector<uint32_t> row_len32(n, 0u);
        std::vector<std::vector<uint8_t>> thr_bufs(n_thr);
        std::vector<uint64_t> thr_esc(n_thr, 0ULL);

        uint8_t exp2code[32];
        std::memset(exp2code, try_z2_eff ? 3 : 7, sizeof(exp2code));
        uint32_t pal_hdr[8] = {};
        const uint32_t pal_n = try_z2_eff ? 3u : 7u;
        for (uint32_t i = 0; i < pal_n; ++i) {
            exp2code[order[i]] = static_cast<uint8_t>(i);
            pal_hdr[i] = order[i] << 2;
        }

        auto enc_range = [&](uint32_t tid, uint32_t rb, uint32_t re) {
            auto& ob = thr_bufs[tid];
            ob.reserve(static_cast<size_t>(re - rb) * (static_cast<size_t>(row_stride) + rel_pad + 64u));
            std::vector<uint8_t> r_escs;
            std::vector<uint16_t> rel_r(ntiles + 1u);
            uint64_t my_esc = 0;
            const uint8_t esc_code = try_z2_eff ? 3u : 7u;
            for (uint32_t r = rb; r < re; ++r) {
                const uint16_t* srow = reinterpret_cast<const uint16_t*>(src_base + static_cast<size_t>(r) * nb1);
                const size_t bp = ob.size();
                ob.resize(bp + static_cast<size_t>(row_stride) + rel_pad, 0u);
                r_escs.clear();
                uint32_t rcnt = 0u;
                for (uint32_t t = 0; t < ntiles; ++t) {
                    const uint16_t* st = srow + (t << 8);
                    uint8_t* tp = ob.data() + bp + static_cast<size_t>(t) * tile_b;
                    uint8_t* mlo_out = tp;
                    uint32_t* w4_out = reinterpret_cast<uint32_t*>(tp + 256u);
                    rel_r[t] = static_cast<uint16_t>(rcnt);
                    uint8_t codes[256];
                    bool any_esc = false;
                    if (try_z2_eff) {
                        uint8_t* sg_out = tp + 384u;
                        for (uint32_t l = 0; l < 32u; ++l) {
                            uint32_t em4 = 0u; uint8_t sg8 = 0u;
                            const uint32_t base = l << 3;
                            for (uint32_t j = 0; j < 8u; ++j) {
                                const uint16_t w = st[base + j];
                                const uint8_t c = exp2code[(w >> 10) & 0x1fu];
                                codes[base + j] = c;
                                mlo_out[base + j] = static_cast<uint8_t>(w & 0xffu);
                                const uint32_t nib = (((w >> 8) & 3u) << 2) | c;
                                em4 |= (j < 4u) ? (nib << (j * 8u)) : (nib << ((j - 4u) * 8u + 4u));
                                sg8 |= static_cast<uint8_t>(((w >> 15) & 1u) << j);
                                if (__builtin_expect(c == 3u, 0)) any_esc = true;
                            }
                            w4_out[l] = em4; sg_out[l] = sg8;
                        }
                    } else {
                        uint16_t* mhi_out = reinterpret_cast<uint16_t*>(tp + 384u);
                        for (uint32_t l = 0; l < 32u; ++l) {
                            uint32_t hi4 = 0u; uint16_t mhi2 = 0u;
                            const uint32_t base = l << 3;
                            for (uint32_t j = 0; j < 8u; ++j) {
                                const uint16_t w = st[base + j];
                                const uint8_t c = exp2code[(w >> 10) & 0x1fu];
                                codes[base + j] = c;
                                mlo_out[base + j] = static_cast<uint8_t>(w & 0xffu);
                                const uint32_t nib = (((w >> 15) & 1u) << 3) | c;
                                hi4 |= (j < 4u) ? (nib << (j * 8u)) : (nib << ((j - 4u) * 8u + 4u));
                                const uint32_t bpos = ((j >> 1) * 2u) + ((j & 1u) ? 8u : 0u);
                                mhi2 |= static_cast<uint16_t>(((w >> 8) & 3u) << bpos);
                                if (__builtin_expect(c == 7u, 0)) any_esc = true;
                            }
                            w4_out[l] = hi4; mhi_out[l] = mhi2;
                        }
                    }
                    if (any_esc) {
                        for (uint32_t j = 0; j < 8u; ++j) {
                            for (uint32_t l = 0; l < 32u; ++l) {
                                const uint32_t idx = (l << 3) + j;
                                if (__builtin_expect(codes[idx] == esc_code, 0)) {
                                    r_escs.push_back(static_cast<uint8_t>(((st[idx] >> 10) & 0x1fu) << 2));
                                    ++rcnt;
                                }
                            }
                        }
                    }
                }
                rel_r[ntiles] = static_cast<uint16_t>(rcnt);
                std::memcpy(ob.data() + bp + static_cast<size_t>(row_stride), rel_r.data(), (ntiles + 1u) * 2u);
                const size_t rpad = (static_cast<size_t>(row_stride) + rel_pad + rcnt + 31u) & ~size_t(31u);
                ob.resize(bp + rpad, 0u);
                if (rcnt > 0) std::memcpy(ob.data() + bp + static_cast<size_t>(row_stride) + rel_pad, r_escs.data(), rcnt);
                row_len32[r] = static_cast<uint32_t>(rpad >> 5);
                my_esc += rcnt;
            }
            thr_esc[tid] = my_esc;
        };
        if (n_thr <= 1u) {
            enc_range(0, 0, n);
        } else {
            std::vector<std::thread> ws;
            const uint32_t ch = (n + n_thr - 1u) / n_thr;
            for (uint32_t t = 1u; t < n_thr; ++t) ws.emplace_back(enc_range, t, std::min(n, t * ch), std::min(n, (t + 1u) * ch));
            enc_range(0, 0, std::min(n, ch));
            for (auto& w : ws) w.join();
        }
        uint64_t tot_esc = 0; for (uint64_t x : thr_esc) tot_esc += x;
        const size_t max_allowed = (orig_bytes * (try_z2_eff ? 865ULL : 905ULL)) / 1000ULL;
        if (!commit_zip_contig_rows(a, lo, hi, n, k, 1u, nb1, 0u, try_z2_eff ? 5 : 4, pal_hdr,
                                    row_stride, rel_pad, row_len32, thr_bufs, orig_bytes, max_allowed,
                                    tot_esc, try_z2_eff ? "kfd-zipf16-2" : "kfd-zipf16-3", created_any)) {
            cache_zip_incompressible(a, lo, hi, n, k, 1u, nb1, 0u, orig_bytes);
            return false;
        }
        return true;
    }

    bool ensure_zip_f32(const ggml_tensor* a, bool& created_any) {
        if (!a || !a->data || a->type != GGML_TYPE_F32 || a->ne[2] != 1 || a->ne[3] != 1) return false;
        const uint32_t k = static_cast<uint32_t>(a->ne[0]);
        const uint32_t n = static_cast<uint32_t>(a->ne[1]);
        const uint64_t ne = static_cast<uint64_t>(n) * k;
        if (ne < 524288ULL || n <= 256u || k < 256u || k > 32768u || (k & 255u) != 0u ||
            a->nb[0] != 4u || a->nb[1] < static_cast<uint64_t>(k) * 4u || (a->nb[1] & 15u) != 0u) return false;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(a->data);
        if ((lo & 15u) != 0u) return false;
        const size_t orig_bytes = static_cast<size_t>(ne) * 4u;
        const uintptr_t hi = lo + static_cast<size_t>(n - 1u) * a->nb[1] + static_cast<size_t>(k) * 4u;
        {
            std::lock_guard<std::mutex> lk(zip_mutex);
            auto it = zip_by_ptr.find(a->data);
            if (it != zip_by_ptr.end()) {
                const auto& e = zip_entries[it->second];
                return (e.n == n && e.k == k && e.ne2 == 1u && e.nb1 == a->nb[1] &&
                        e.type == static_cast<int>(GGML_TYPE_F32) && (e.fmt == 6 || e.fmt == 7 || e.fmt == 8));
            }
            if (zip_total_bytes + (orig_bytes * 36ULL) / 100ULL > zip_max_budget_bytes()) return false;
        }
        const uint8_t* src_base = static_cast<const uint8_t*>(a->data);
        const uint64_t nb1 = a->nb[1];
        uint64_t hist[256] = {};
        const uint32_t row_step = (ne >= 4194304ULL && n >= 64u) ? 8u : 1u;
        uint64_t sampled = 0;
        bool low16_zero = true;
        for (uint32_t r = 0; r < n; r += row_step) {
            const uint32_t* row = reinterpret_cast<const uint32_t*>(src_base + static_cast<size_t>(r) * nb1);
            for (uint32_t c = 0; c < k; ++c) {
                const uint32_t w = row[c];
                if (w & 0xffffu) low16_zero = false;
                ++hist[(w >> 23) & 0xffu];
            }
            sampled += k;
        }
        if (low16_zero && row_step > 1u) {
            for (uint32_t r = 0; r < n && low16_zero; ++r) {
                const uint32_t* row = reinterpret_cast<const uint32_t*>(src_base + static_cast<size_t>(r) * nb1);
                for (uint32_t c = 0; c < k; ++c) {
                    if (__builtin_expect((row[c] & 0xffffu) != 0u, 0)) { low16_zero = false; break; }
                }
            }
        }
        uint32_t order[256];
        for (uint32_t i = 0; i < 256u; ++i) order[i] = i;
        std::partial_sort(order, order + 7, order + 256, [&](uint32_t x, uint32_t y) { return hist[x] > hist[y]; });
        uint64_t top7_cnt = 0;
        for (uint32_t i = 0; i < 7u; ++i) top7_cnt += hist[order[i]];
        const uint32_t ntiles = k >> 8;
        const uint32_t rel_pad = ((ntiles + 1u) * 2u + 15u) & ~15u;
        const uint32_t n_thr = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency() / 2u));

        if (low16_zero) {
            if (top7_cnt * 1000ULL >= sampled * 920ULL) {
                uint8_t exp2code[256]; std::memset(exp2code, 7, sizeof(exp2code));
                uint32_t pal_hdr[8] = {};
                for (uint32_t i = 0; i < 7u; ++i) { exp2code[order[i]] = static_cast<uint8_t>(i); pal_hdr[i] = order[i] << 23; }
                const uint64_t row_stride = static_cast<uint64_t>(ntiles) * 352u;
                std::vector<uint32_t> row_len32(n, 0u);
                std::vector<std::vector<uint8_t>> thr_bufs(n_thr);
                std::vector<uint64_t> thr_esc(n_thr, 0ULL);
                auto enc3a = [&](uint32_t tid, uint32_t rb, uint32_t re) {
                    auto& ob = thr_bufs[tid];
                    ob.reserve(static_cast<size_t>(re - rb) * (static_cast<size_t>(row_stride) + rel_pad + 48u));
                    std::vector<uint8_t> r_escs; std::vector<uint16_t> rel_r(ntiles + 1u);
                    uint64_t my_esc = 0;
                    for (uint32_t r = rb; r < re; ++r) {
                        const uint32_t* srow = reinterpret_cast<const uint32_t*>(src_base + static_cast<size_t>(r) * nb1);
                        const size_t bp = ob.size();
                        ob.resize(bp + static_cast<size_t>(row_stride) + rel_pad, 0u);
                        r_escs.clear(); uint32_t rcnt = 0u;
                        for (uint32_t t = 0; t < ntiles; ++t) {
                            const uint32_t* st = srow + (t << 8);
                            uint8_t* sm_out = ob.data() + bp + static_cast<size_t>(t) * 352u;
                            uint8_t* ex_out = sm_out + 256u;
                            rel_r[t] = static_cast<uint16_t>(rcnt);
                            uint8_t codes[256]; bool any_esc = false;
                            for (uint32_t l = 0; l < 32u; ++l) {
                                uint32_t ex24 = 0u; const uint32_t base = l << 3;
                                for (uint32_t j = 0; j < 8u; ++j) {
                                    const uint16_t w = static_cast<uint16_t>(st[base + j] >> 16);
                                    const uint8_t c = exp2code[(w >> 7) & 0xffu];
                                    codes[base + j] = c;
                                    ex24 |= static_cast<uint32_t>(c) << (j * 3u);
                                    sm_out[base + j] = static_cast<uint8_t>((w & 0x7fu) | ((w >> 8) & 0x80u));
                                    if (__builtin_expect(c == 7u, 0)) any_esc = true;
                                }
                                ex_out[l * 3u + 0u] = static_cast<uint8_t>(ex24 & 0xffu);
                                ex_out[l * 3u + 1u] = static_cast<uint8_t>((ex24 >> 8) & 0xffu);
                                ex_out[l * 3u + 2u] = static_cast<uint8_t>((ex24 >> 16) & 0xffu);
                            }
                            if (any_esc) {
                                for (uint32_t j = 0; j < 8u; ++j)
                                    for (uint32_t l = 0; l < 32u; ++l)
                                        if (codes[(l << 3) + j] == 7u) { r_escs.push_back(static_cast<uint8_t>((st[(l << 3) + j] >> 23) & 0xffu)); ++rcnt; }
                            }
                        }
                        rel_r[ntiles] = static_cast<uint16_t>(rcnt);
                        std::memcpy(ob.data() + bp + static_cast<size_t>(row_stride), rel_r.data(), (ntiles + 1u) * 2u);
                        const size_t rpad = (static_cast<size_t>(row_stride) + rel_pad + rcnt + 31u) & ~size_t(31u);
                        ob.resize(bp + rpad, 0u);
                        if (rcnt > 0) std::memcpy(ob.data() + bp + static_cast<size_t>(row_stride) + rel_pad, r_escs.data(), rcnt);
                        row_len32[r] = static_cast<uint32_t>(rpad >> 5);
                        my_esc += rcnt;
                    }
                    thr_esc[tid] = my_esc;
                };
                if (n_thr <= 1u) enc3a(0, 0, n);
                else {
                    std::vector<std::thread> ws; const uint32_t ch = (n + n_thr - 1u) / n_thr;
                    for (uint32_t t = 1u; t < n_thr; ++t) ws.emplace_back(enc3a, t, std::min(n, t * ch), std::min(n, (t + 1u) * ch));
                    enc3a(0, 0, std::min(n, ch)); for (auto& w : ws) w.join();
                }
                uint64_t tot_esc = 0; for (uint64_t x : thr_esc) tot_esc += x;
                if (commit_zip_contig_rows(a, lo, hi, n, k, 1u, nb1, 0u, 6, pal_hdr,
                                           row_stride, rel_pad, row_len32, thr_bufs, orig_bytes,
                                           (orig_bytes * 370ULL) / 1000ULL, tot_esc, "kfd-zipf32-bf16-3c", created_any)) {
                    return true;
                }
            }
        }

        if (top7_cnt * 1000ULL < sampled * 940ULL) {
            cache_zip_incompressible(a, lo, hi, n, k, 1u, nb1, 0u, orig_bytes);
            return false;
        }
        uint8_t exp2code[256]; std::memset(exp2code, 7, sizeof(exp2code));
        uint32_t pal_hdr[8] = {};
        for (uint32_t i = 0; i < 7u; ++i) { exp2code[order[i]] = static_cast<uint8_t>(i); pal_hdr[i] = order[i] << 23; }
        const uint64_t row_stride = static_cast<uint64_t>(ntiles) * 864u;
        std::vector<uint32_t> row_len32(n, 0u);
        std::vector<std::vector<uint8_t>> thr_bufs(n_thr);
        std::vector<uint64_t> thr_esc(n_thr, 0ULL);
        auto enc3b = [&](uint32_t tid, uint32_t rb, uint32_t re) {
            auto& ob = thr_bufs[tid];
            ob.reserve(static_cast<size_t>(re - rb) * (static_cast<size_t>(row_stride) + rel_pad + 64u));
            std::vector<uint8_t> r_escs; std::vector<uint16_t> rel_r(ntiles + 1u);
            uint64_t my_esc = 0;
            for (uint32_t r = rb; r < re; ++r) {
                const uint32_t* srow = reinterpret_cast<const uint32_t*>(src_base + static_cast<size_t>(r) * nb1);
                const size_t bp = ob.size();
                ob.resize(bp + static_cast<size_t>(row_stride) + rel_pad, 0u);
                r_escs.clear(); uint32_t rcnt = 0u;
                for (uint32_t t = 0; t < ntiles; ++t) {
                    const uint32_t* st = srow + (t << 8);
                    uint8_t* tp = ob.data() + bp + static_cast<size_t>(t) * 864u;
                    uint16_t* lo_out = reinterpret_cast<uint16_t*>(tp);
                    uint8_t*  hi_out = tp + 512u;
                    uint8_t*  ex_out = tp + 768u;
                    rel_r[t] = static_cast<uint16_t>(rcnt);
                    uint8_t codes[256]; bool any_esc = false;
                    for (uint32_t l = 0; l < 32u; ++l) {
                        uint32_t ex24 = 0u; const uint32_t base = l << 3;
                        for (uint32_t j = 0; j < 8u; ++j) {
                            const uint32_t w = st[base + j];
                            const uint8_t c = exp2code[(w >> 23) & 0xffu];
                            codes[base + j] = c;
                            ex24 |= static_cast<uint32_t>(c) << (j * 3u);
                            lo_out[base + j] = static_cast<uint16_t>(w & 0xffffu);
                            hi_out[base + j] = static_cast<uint8_t>(((w >> 16) & 0x7fu) | ((w >> 24) & 0x80u));
                            if (__builtin_expect(c == 7u, 0)) any_esc = true;
                        }
                        ex_out[l * 3u + 0u] = static_cast<uint8_t>(ex24 & 0xffu);
                        ex_out[l * 3u + 1u] = static_cast<uint8_t>((ex24 >> 8) & 0xffu);
                        ex_out[l * 3u + 2u] = static_cast<uint8_t>((ex24 >> 16) & 0xffu);
                    }
                    if (any_esc) {
                        for (uint32_t j = 0; j < 8u; ++j)
                            for (uint32_t l = 0; l < 32u; ++l)
                                if (codes[(l << 3) + j] == 7u) { r_escs.push_back(static_cast<uint8_t>((st[(l << 3) + j] >> 23) & 0xffu)); ++rcnt; }
                    }
                }
                rel_r[ntiles] = static_cast<uint16_t>(rcnt);
                std::memcpy(ob.data() + bp + static_cast<size_t>(row_stride), rel_r.data(), (ntiles + 1u) * 2u);
                const size_t rpad = (static_cast<size_t>(row_stride) + rel_pad + rcnt + 31u) & ~size_t(31u);
                ob.resize(bp + rpad, 0u);
                if (rcnt > 0) std::memcpy(ob.data() + bp + static_cast<size_t>(row_stride) + rel_pad, r_escs.data(), rcnt);
                row_len32[r] = static_cast<uint32_t>(rpad >> 5);
                my_esc += rcnt;
            }
            thr_esc[tid] = my_esc;
        };
        if (n_thr <= 1u) enc3b(0, 0, n);
        else {
            std::vector<std::thread> ws; const uint32_t ch = (n + n_thr - 1u) / n_thr;
            for (uint32_t t = 1u; t < n_thr; ++t) ws.emplace_back(enc3b, t, std::min(n, t * ch), std::min(n, (t + 1u) * ch));
            enc3b(0, 0, std::min(n, ch)); for (auto& w : ws) w.join();
        }
        uint64_t tot_esc = 0; for (uint64_t x : thr_esc) tot_esc += x;
        if (!commit_zip_contig_rows(a, lo, hi, n, k, 1u, nb1, 0u, 8, pal_hdr,
                                    row_stride, rel_pad, row_len32, thr_bufs, orig_bytes,
                                    (orig_bytes * 880ULL) / 1000ULL, tot_esc, "kfd-zipf32-3", created_any)) {
            cache_zip_incompressible(a, lo, hi, n, k, 1u, nb1, 0u, orig_bytes);
            return false;
        }
        return true;
    }

    bool ensure_zip_fp8(const ggml_tensor* a, bool& created_any) {
        if (!a || !a->data || a->type != GGML_TYPE_F8_E4M3 || a->ne[2] != 1 || a->ne[3] != 1) return false;
        const uint32_t k = static_cast<uint32_t>(a->ne[0]);
        const uint32_t n = static_cast<uint32_t>(a->ne[1]);
        const uint64_t ne = static_cast<uint64_t>(n) * k;
        if (ne < 1048576ULL || k < 256u || k > 32768u || (k & 255u) != 0u ||
            a->nb[0] != 1u || a->nb[1] < static_cast<uint64_t>(k) || (a->nb[1] & 7u) != 0u) return false;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(a->data);
        if ((lo & 7u) != 0u) return false;
        const size_t orig_bytes = static_cast<size_t>(ne);
        const uintptr_t hi = lo + static_cast<size_t>(n - 1u) * a->nb[1] + static_cast<size_t>(k);
        {
            std::lock_guard<std::mutex> lk(zip_mutex);
            auto it = zip_by_ptr.find(a->data);
            if (it != zip_by_ptr.end()) {
                const auto& e = zip_entries[it->second];
                return (e.n == n && e.k == k && e.ne2 == 1u && e.nb1 == a->nb[1] &&
                        e.type == static_cast<int>(GGML_TYPE_F8_E4M3) && (e.fmt == 9 || e.fmt == 10));
            }
            if (zip_total_bytes + (orig_bytes * 85ULL) / 100ULL > zip_max_budget_bytes()) return false;
        }
        const uint8_t* src_base = static_cast<const uint8_t*>(a->data);
        const uint64_t nb1 = a->nb[1];
        uint64_t hist[16] = {};
        const uint32_t row_step = (ne >= 4194304ULL && n >= 64u) ? 8u : 1u;
        uint64_t sampled = 0;
        for (uint32_t r = 0; r < n; r += row_step) {
            const uint8_t* row = src_base + static_cast<size_t>(r) * nb1;
            for (uint32_t c = 0; c < k; ++c) ++hist[(row[c] >> 3) & 0xfu];
            sampled += k;
        }
        uint32_t order[16];
        for (uint32_t i = 0; i < 16u; ++i) order[i] = i;
        std::partial_sort(order, order + 7, order + 16, [&](uint32_t x, uint32_t y) { return hist[x] > hist[y]; });
        const uint64_t top3 = hist[order[0]] + hist[order[1]] + hist[order[2]];
        uint64_t top7 = top3;
        for (uint32_t i = 3u; i < 7u; ++i) top7 += hist[order[i]];
        const uint64_t z2_pm = 750ULL + ((sampled - top3) * 500ULL) / std::max<uint64_t>(sampled, 1ULL);
        const uint64_t z3_pm = 875ULL + ((sampled - top7) * 500ULL) / std::max<uint64_t>(sampled, 1ULL);
        (void)z2_pm;
        const bool pick_z2 = false;
        const bool pick_z3 = (z3_pm <= 900ULL);
        if (!pick_z2 && !pick_z3) {
            cache_zip_incompressible(a, lo, hi, n, k, 1u, nb1, 0u, orig_bytes);
            return false;
        }
        const uint32_t ntiles = k >> 8;
        const uint32_t rel_pad = ((ntiles + 1u) * 2u + 15u) & ~15u;
        const uint32_t tile_b = pick_z2 ? 192u : 224u;
        const uint64_t row_stride = static_cast<uint64_t>(ntiles) * tile_b;
        const uint32_t n_thr = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency() / 2u));
        std::vector<uint32_t> row_len32(n, 0u);
        std::vector<std::vector<uint8_t>> thr_bufs(n_thr);
        std::vector<uint64_t> thr_esc(n_thr, 0ULL);

        uint8_t exp2code[16];
        std::memset(exp2code, pick_z2 ? 3 : 7, sizeof(exp2code));
        uint32_t pal_hdr[8] = {};
        const uint32_t pal_n = pick_z2 ? 3u : 7u;
        for (uint32_t i = 0; i < pal_n; ++i) {
            exp2code[order[i]] = static_cast<uint8_t>(i);
            pal_hdr[i] = order[i] << 3;
        }
        auto enc_fp8 = [&](uint32_t tid, uint32_t rb, uint32_t re) {
            auto& ob = thr_bufs[tid];
            ob.reserve(static_cast<size_t>(re - rb) * (static_cast<size_t>(row_stride) + rel_pad + 64u));
            std::vector<uint8_t> r_escs; std::vector<uint16_t> rel_r(ntiles + 1u);
            uint64_t my_esc = 0;
            const uint8_t esc_c = pick_z2 ? 3u : 7u;
            for (uint32_t r = rb; r < re; ++r) {
                const uint8_t* srow = src_base + static_cast<size_t>(r) * nb1;
                const size_t bp = ob.size();
                ob.resize(bp + static_cast<size_t>(row_stride) + rel_pad, 0u);
                r_escs.clear(); uint32_t rcnt = 0u;
                for (uint32_t t = 0; t < ntiles; ++t) {
                    const uint8_t* st = srow + (t << 8);
                    uint8_t* tp = ob.data() + bp + static_cast<size_t>(t) * tile_b;
                    uint32_t* sm_out = reinterpret_cast<uint32_t*>(tp);
                    rel_r[t] = static_cast<uint16_t>(rcnt);
                    uint8_t codes[256]; bool any_esc = false;
                    if (pick_z2) {
                        uint16_t* ex2_out = reinterpret_cast<uint16_t*>(tp + 128u);
                        for (uint32_t l = 0; l < 32u; ++l) {
                            uint32_t sm4 = 0u; uint16_t ex2 = 0u;
                            const uint32_t base = l << 3;
                            for (uint32_t j = 0; j < 8u; ++j) {
                                const uint8_t w = st[base + j];
                                const uint8_t c = exp2code[(w >> 3) & 0xfu];
                                codes[base + j] = c;
                                const uint32_t nib = (((w >> 7) & 1u) << 3) | (w & 7u);
                                sm4 |= (j < 4u) ? (nib << (j * 8u)) : (nib << ((j - 4u) * 8u + 4u));
                                const uint32_t bpos = ((j >> 1) * 2u) + ((j & 1u) ? 8u : 0u);
                                ex2 |= static_cast<uint16_t>(static_cast<uint32_t>(c) << bpos);
                                if (__builtin_expect(c == 3u, 0)) any_esc = true;
                            }
                            sm_out[l] = sm4; ex2_out[l] = ex2;
                        }
                    } else {
                        uint8_t* ex3_out = tp + 128u;
                        for (uint32_t l = 0; l < 32u; ++l) {
                            uint32_t sm4 = 0u, ex24 = 0u;
                            const uint32_t base = l << 3;
                            for (uint32_t j = 0; j < 8u; ++j) {
                                const uint8_t w = st[base + j];
                                const uint8_t c = exp2code[(w >> 3) & 0xfu];
                                codes[base + j] = c;
                                const uint32_t nib = (((w >> 7) & 1u) << 3) | (w & 7u);
                                sm4 |= (j < 4u) ? (nib << (j * 8u)) : (nib << ((j - 4u) * 8u + 4u));
                                ex24 |= static_cast<uint32_t>(c) << (j * 3u);
                                if (__builtin_expect(c == 7u, 0)) any_esc = true;
                            }
                            sm_out[l] = sm4;
                            ex3_out[l * 3u + 0u] = static_cast<uint8_t>(ex24 & 0xffu);
                            ex3_out[l * 3u + 1u] = static_cast<uint8_t>((ex24 >> 8) & 0xffu);
                            ex3_out[l * 3u + 2u] = static_cast<uint8_t>((ex24 >> 16) & 0xffu);
                        }
                    }
                    if (any_esc) {
                        for (uint32_t j = 0; j < 8u; ++j) {
                            for (uint32_t l = 0; l < 32u; ++l) {
                                const uint32_t idx = (l << 3) + j;
                                if (__builtin_expect(codes[idx] == esc_c, 0)) {
                                    const uint8_t e4 = (st[idx] >> 3) & 0xfu;
                                    if ((rcnt & 1u) == 0u) r_escs.push_back(e4);
                                    else r_escs.back() |= static_cast<uint8_t>(e4 << 4);
                                    ++rcnt;
                                }
                            }
                        }
                    }
                }
                rel_r[ntiles] = static_cast<uint16_t>(rcnt);
                std::memcpy(ob.data() + bp + static_cast<size_t>(row_stride), rel_r.data(), (ntiles + 1u) * 2u);
                const size_t esc_by = r_escs.size();
                const size_t rpad = (static_cast<size_t>(row_stride) + rel_pad + esc_by + 31u) & ~size_t(31u);
                ob.resize(bp + rpad, 0u);
                if (esc_by > 0) std::memcpy(ob.data() + bp + static_cast<size_t>(row_stride) + rel_pad, r_escs.data(), esc_by);
                row_len32[r] = static_cast<uint32_t>(rpad >> 5);
                my_esc += rcnt;
            }
            thr_esc[tid] = my_esc;
        };
        if (n_thr <= 1u) enc_fp8(0, 0, n);
        else {
            std::vector<std::thread> ws; const uint32_t ch = (n + n_thr - 1u) / n_thr;
            for (uint32_t t = 1u; t < n_thr; ++t) ws.emplace_back(enc_fp8, t, std::min(n, t * ch), std::min(n, (t + 1u) * ch));
            enc_fp8(0, 0, std::min(n, ch)); for (auto& w : ws) w.join();
        }
        uint64_t tot_esc = 0; for (uint64_t x : thr_esc) tot_esc += x;
        const size_t max_allowed = (orig_bytes * (pick_z2 ? 895ULL : 905ULL)) / 1000ULL;
        if (!commit_zip_contig_rows(a, lo, hi, n, k, 1u, nb1, 0u, pick_z2 ? 9 : 10, pal_hdr,
                                    row_stride, rel_pad, row_len32, thr_bufs, orig_bytes, max_allowed,
                                    tot_esc, pick_z2 ? "kfd-zipfp8-2" : "kfd-zipfp8-3", created_any)) {
            cache_zip_incompressible(a, lo, hi, n, k, 1u, nb1, 0u, orig_bytes);
            return false;
        }
        return true;
    }

    // =========================================================================
    // In-Place Iso-Size SoA Super-Block Engine (0 disk edits, 0 extra persistent RAM!)
    // Formats: Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, MXFP4 (per-2D-slice [K, N], 100% bijective)
    // =========================================================================
    struct SoaEntry {
        uintptr_t lo = 0;
        uintptr_t hi = 0;
        ggml_type type = GGML_TYPE_COUNT;
        uint32_t ne0 = 0;
        uint32_t ne1 = 0;
        uint32_t ne2 = 0;
        size_t nb1 = 0;
        size_t nb2 = 0;
        bool is_cm64 = false;
        bool is_k2 = false;
        uint8_t cm_em = 0u; // 0 = raw u16 plane, 2 = E2 (2b delta, 12 blk/u32), 3 = E3 (3b delta, 8 blk/u32), 4 = E3S (E3 + 0xFF sentinel escape slot), 5 = ER4 (raw grouped [stages/4][n][8], (k&255)==0)
    };
    static inline bool mxfp4_k2_enabled() {
        static const bool en = []() {
            const char* e = std::getenv("GGML_KFD_NO_MX4_K2");
            return e == nullptr || e[0] == '\0' || std::strcmp(e, "0") == 0;
        }();
        return en;
    }
    static inline bool mxfp4_cm64_enabled() {
        static const bool en = []() {
            const char* e = std::getenv("GGML_KFD_NO_CM64");
            return e == nullptr || e[0] == '\0' || std::strcmp(e, "0") == 0;
        }();
        return en;
    }
    static inline bool mxfp4_e2_enabled() {
        static const bool en = []() {
            const char* e = std::getenv("GGML_KFD_NO_E2");
            return e == nullptr || e[0] == '\0' || std::strcmp(e, "0") == 0;
        }();
        return en;
    }
    static inline uint32_t mxfp4_e2_words(uint32_t k) {
        const uint32_t kb = k >> 5;
        return (kb + 11u) / 12u;
    }
    static inline uint32_t mxfp4_e3_words(uint32_t k) {
        const uint32_t kb = k >> 5;
        return (kb + 7u) >> 3;
    }
    static uint32_t cm64_check_em_slice(const uint8_t* src, uint32_t n, uint32_t k) {
        const size_t kb = static_cast<size_t>(k >> 5);
        const size_t rb = kb * 17u;
        bool ok2 = (k >= 128u), ok3 = ((k & 255u) == 0u), ok4 = ok3 && !kfd_config().no_e3s;
        for (uint32_t r = 0u; r < n && (ok2 || ok3); ++r) {
            const uint8_t* sr = src + static_cast<size_t>(r) * rb;
            if (ok2) {
                for (size_t g0 = 0; g0 < kb; g0 += 12u) {
                    const size_t ge = std::min(kb, g0 + 12u);
                    uint8_t mn = 255u, mx = 0u;
                    for (size_t j = g0; j < ge; ++j) {
                        const uint8_t e = sr[j * 17u];
                        if (e < mn) mn = e;
                        if (e > mx) mx = e;
                    }
                    if (static_cast<uint32_t>(mx) - static_cast<uint32_t>(mn) > 3u) { ok2 = false; break; }
                }
            }
            if (ok3) {
                for (size_t g0 = 0; g0 < kb; g0 += 8u) {
                    const size_t ge = std::min(kb, g0 + 8u);
                    uint8_t mn = 255u, mx = 0u;
                    for (size_t j = g0; j < ge; ++j) {
                        const uint8_t e = sr[j * 17u];
                        if (e < mn) mn = e;
                        if (e > mx) mx = e;
                    }
                    if (static_cast<uint32_t>(mx) - static_cast<uint32_t>(mn) > 7u) { ok3 = false; break; }
                }
            }
        }
        if (ok2) return 2u;
        if (ok3) return 3u;
        if (ok4) {
            const size_t e3_pl_sz = static_cast<size_t>(mxfp4_e3_words(k)) * static_cast<size_t>(n) * 4u;
            const size_t max_bad4 = std::min<size_t>(e3_pl_sz / 8u, 0x1000000ULL);
            size_t bad4 = 0u;
            for (uint32_t r = 0u; r < n && ok4; ++r) {
                const uint8_t* sr = src + static_cast<size_t>(r) * rb;
                for (size_t g0 = 0; g0 < kb; g0 += 8u) {
                    const size_t ge = std::min(kb, g0 + 8u);
                    uint8_t mn = 255u, mx = 0u;
                    for (size_t j = g0; j < ge; ++j) {
                        const uint8_t e = sr[j * 17u];
                        if (e < mn) mn = e;
                        if (e > mx) mx = e;
                    }
                    if (mn == 0xffu) { ok4 = false; break; }
                    if (static_cast<uint32_t>(mx) - static_cast<uint32_t>(mn) > 7u) {
                        if (++bad4 > max_bad4) { ok4 = false; break; }
                    }
                }
            }
        }
        return ok4 ? 4u : (((k & 255u) == 0u) ? 5u : 0u);
    }
    static void cm64_transform_mxfp4(const uint8_t* src, uint8_t* dst, uint32_t n, uint32_t k, bool to_cm, uint8_t cm_em = 0u, bool k2_q = false) {
        const size_t stages = static_cast<size_t>(k >> 6);
        const size_t kb = stages * 2u;
        const size_t rb = stages * 34u;
        const size_t q_st_stride = static_cast<size_t>(n) * 32u;
        const size_t q1_off = static_cast<size_t>(n) * 16u;
        const size_t e_plane_off = stages * q_st_stride;
        const size_t e_st_stride = static_cast<size_t>(n) * 2u;
        const size_t er4_st_stride = static_cast<size_t>(n) * 8u;
        const size_t e2_w = mxfp4_e2_words(k);
        const size_t e3_w = mxfp4_e3_words(k);
        const size_t e2_stride = static_cast<size_t>(n) * 4u;
        const size_t e3_pl_sz = e3_w * e2_stride;
        const size_t esc_off  = e_plane_off + e3_pl_sz;
        const size_t max_esc  = std::min<size_t>(e3_pl_sz / 8u, 0x1000000ULL);
        uint32_t esc_slot = 0u;
        if (to_cm) {
            for (uint32_t r = 0u; r < n; ++r) {
                const uint8_t* sr = src + static_cast<size_t>(r) * rb;
                const size_t r16 = static_cast<size_t>(r) * 16u;
                const size_t r2  = static_cast<size_t>(r) * 2u;
                const size_t r4  = static_cast<size_t>(r) * 4u;
                const size_t r8  = static_cast<size_t>(r) * 8u;
                for (size_t st = 0; st < stages; ++st) {
                    const uint8_t* sb0 = sr + st * 34u;
                    const uint8_t* sb1 = sb0 + 17u;
                    if (k2_q) {
                        uint8_t* q0p = dst + st * q_st_stride + r;
                        uint8_t* q1p = q0p + q1_off;
                        for (size_t o = 0; o < 16u; ++o) {
                            q0p[o * n] = sb0[1u + o];
                            q1p[o * n] = sb1[1u + o];
                        }
                    } else {
                        std::memcpy(dst + st * q_st_stride + r16,          sb0 + 1u, 16u);
                        std::memcpy(dst + st * q_st_stride + q1_off + r16, sb1 + 1u, 16u);
                    }
                    if (cm_em == 0u) {
                        uint8_t* ep = dst + e_plane_off + st * e_st_stride + r2;
                        ep[0] = sb0[0];
                        ep[1] = sb1[0];
                    } else if (cm_em == 5u) {
                        uint8_t* ep = dst + e_plane_off + (st >> 2) * er4_st_stride + r8 + (st & 3u) * 2u;
                        ep[0] = sb0[0];
                        ep[1] = sb1[0];
                    }
                }
                if (cm_em == 2u) {
                    for (size_t gi = 0; gi < e2_w; ++gi) {
                        const size_t g0 = gi * 12u;
                        const size_t ge = std::min(kb, g0 + 12u);
                        uint8_t mn = 255u;
                        for (size_t j = g0; j < ge; ++j) {
                            const uint8_t e = sr[j * 17u];
                            if (e < mn) mn = e;
                        }
                        uint32_t pk = static_cast<uint32_t>(mn);
                        for (size_t j = g0; j < ge; ++j) {
                            const uint32_t d = static_cast<uint32_t>(sr[j * 17u]) - static_cast<uint32_t>(mn);
                            pk |= (d & 3u) << (8u + 2u * static_cast<uint32_t>(j - g0));
                        }
                        std::memcpy(dst + e_plane_off + gi * e2_stride + r4, &pk, 4u);
                    }
                } else if (cm_em == 3u) {
                    for (size_t gi = 0; gi < e3_w; ++gi) {
                        const size_t g0 = gi * 8u;
                        const size_t ge = std::min(kb, g0 + 8u);
                        uint8_t mn = 255u;
                        for (size_t j = g0; j < ge; ++j) {
                            const uint8_t e = sr[j * 17u];
                            if (e < mn) mn = e;
                        }
                        uint32_t pk = static_cast<uint32_t>(mn);
                        for (size_t j = g0; j < ge; ++j) {
                            const uint32_t d = static_cast<uint32_t>(sr[j * 17u]) - static_cast<uint32_t>(mn);
                            pk |= (d & 7u) << (8u + 3u * static_cast<uint32_t>(j - g0));
                        }
                        std::memcpy(dst + e_plane_off + gi * e2_stride + r4, &pk, 4u);
                    }
                } else if (cm_em == 4u) {
                    for (size_t gi = 0; gi < e3_w; ++gi) {
                        const size_t g0 = gi * 8u;
                        const size_t ge = std::min(kb, g0 + 8u);
                        uint8_t mn = 255u, mx = 0u;
                        for (size_t j = g0; j < ge; ++j) {
                            const uint8_t e = sr[j * 17u];
                            if (e < mn) mn = e;
                            if (e > mx) mx = e;
                        }
                        uint32_t pk = 0u;
                        if (static_cast<uint32_t>(mx) - static_cast<uint32_t>(mn) <= 7u && mn != 0xffu) {
                            pk = static_cast<uint32_t>(mn);
                            for (size_t j = g0; j < ge; ++j) {
                                const uint32_t d = static_cast<uint32_t>(sr[j * 17u]) - static_cast<uint32_t>(mn);
                                pk |= (d & 7u) << (8u + 3u * static_cast<uint32_t>(j - g0));
                            }
                        } else if (esc_slot < max_esc) {
                            const uint32_t slot = esc_slot++;
                            pk = 0xffu | (slot << 8u);
                            uint8_t* ep = dst + esc_off + static_cast<size_t>(slot) * 8u;
                            for (size_t j = g0; j < ge; ++j) {
                                ep[j - g0] = sr[j * 17u];
                            }
                        }
                        std::memcpy(dst + e_plane_off + gi * e2_stride + r4, &pk, 4u);
                    }
                }
            }
        } else {
            for (uint32_t r = 0u; r < n; ++r) {
                uint8_t* dr = dst + static_cast<size_t>(r) * rb;
                const size_t r16 = static_cast<size_t>(r) * 16u;
                const size_t r2  = static_cast<size_t>(r) * 2u;
                const size_t r4  = static_cast<size_t>(r) * 4u;
                const size_t r8  = static_cast<size_t>(r) * 8u;
                for (size_t st = 0; st < stages; ++st) {
                    uint8_t* db0 = dr + st * 34u;
                    uint8_t* db1 = db0 + 17u;
                    if (cm_em == 0u) {
                        const uint8_t* ep = src + e_plane_off + st * e_st_stride + r2;
                        db0[0] = ep[0];
                        db1[0] = ep[1];
                    } else if (cm_em == 5u) {
                        const uint8_t* ep = src + e_plane_off + (st >> 2) * er4_st_stride + r8 + (st & 3u) * 2u;
                        db0[0] = ep[0];
                        db1[0] = ep[1];
                    } else if (cm_em == 2u) {
                        const size_t b0 = st * 2u, b1 = b0 + 1u;
                        uint32_t pk0 = 0u, pk1 = 0u;
                        std::memcpy(&pk0, src + e_plane_off + (b0 / 12u) * e2_stride + r4, 4u);
                        std::memcpy(&pk1, src + e_plane_off + (b1 / 12u) * e2_stride + r4, 4u);
                        db0[0] = static_cast<uint8_t>((pk0 & 0xffu) + ((pk0 >> (8u + 2u * (b0 % 12u))) & 3u));
                        db1[0] = static_cast<uint8_t>((pk1 & 0xffu) + ((pk1 >> (8u + 2u * (b1 % 12u))) & 3u));
                    } else if (cm_em == 4u) {
                        const size_t b0 = st * 2u, b1 = b0 + 1u;
                        const size_t gi = b0 >> 3;
                        const size_t sub_g = st & 3u;
                        uint32_t pk = 0u;
                        std::memcpy(&pk, src + e_plane_off + gi * e2_stride + r4, 4u);
                        if ((pk & 0xffu) == 0xffu) {
                            const size_t slot = static_cast<size_t>(pk >> 8u);
                            if (slot < max_esc) {
                                const uint8_t* ep = src + esc_off + slot * 8u + sub_g * 2u;
                                db0[0] = ep[0];
                                db1[0] = ep[1];
                            } else {
                                db0[0] = 0u;
                                db1[0] = 0u;
                            }
                        } else {
                            db0[0] = static_cast<uint8_t>((pk & 0xffu) + ((pk >> (8u + 3u * (b0 & 7u))) & 7u));
                            db1[0] = static_cast<uint8_t>((pk & 0xffu) + ((pk >> (8u + 3u * (b1 & 7u))) & 7u));
                        }
                    } else {
                        const size_t b0 = st * 2u, b1 = b0 + 1u;
                        uint32_t pk0 = 0u, pk1 = 0u;
                        std::memcpy(&pk0, src + e_plane_off + (b0 >> 3) * e2_stride + r4, 4u);
                        std::memcpy(&pk1, src + e_plane_off + (b1 >> 3) * e2_stride + r4, 4u);
                        db0[0] = static_cast<uint8_t>((pk0 & 0xffu) + ((pk0 >> (8u + 3u * (b0 & 7u))) & 7u));
                        db1[0] = static_cast<uint8_t>((pk1 & 0xffu) + ((pk1 >> (8u + 3u * (b1 & 7u))) & 7u));
                    }
                    if (k2_q) {
                        const uint8_t* q0p = src + st * q_st_stride + r;
                        const uint8_t* q1p = q0p + q1_off;
                        for (size_t o = 0; o < 16u; ++o) {
                            db0[1u + o] = q0p[o * n];
                            db1[1u + o] = q1p[o * n];
                        }
                    } else {
                        std::memcpy(db0 + 1u, src + st * q_st_stride + r16,          16u);
                        std::memcpy(db1 + 1u, src + st * q_st_stride + q1_off + r16, 16u);
                    }
                }
            }
        }
    }
    static uint8_t cm64_repack_mxfp4_inplace(uint8_t* base, uint32_t n, uint32_t k,
                                             uint32_t n_slices, size_t slice_bytes, bool to_cm, uint8_t want_em, bool k2_q = false) {
        if (slice_bytes == 0 || n == 0 || n_slices == 0) return 0u;
        const uint32_t hw_t = std::max<uint32_t>(1u, std::min<uint32_t>(16u, std::thread::hardware_concurrency()));
        const uint32_t max_t_mem = static_cast<uint32_t>(std::max<size_t>(1u, (64ULL << 20) / std::max<size_t>(1u, slice_bytes)));
        const uint32_t nt = std::min<uint32_t>(hw_t, std::min<uint32_t>(n_slices, max_t_mem));
        uint8_t cm_em = want_em;
        if (to_cm && want_em != 0u) {
            std::atomic<uint32_t> best_a{2u};
            auto em_rank = [](uint32_t em) -> uint32_t {
                return (em == 2u) ? 0u : ((em == 3u) ? 1u : ((em == 4u) ? 2u : ((em == 5u) ? 3u : 4u)));
            };
            auto chk = [&](uint32_t s0, uint32_t s1) {
                for (uint32_t s = s0; s < s1; ++s) {
                    uint32_t cur = best_a.load(std::memory_order_relaxed);
                    if (cur == 0u) return;
                    const uint32_t em = cm64_check_em_slice(base + static_cast<size_t>(s) * slice_bytes, n, k);
                    if (em == 0u) { best_a.store(0u, std::memory_order_relaxed); return; }
                    const uint32_t er = em_rank(em);
                    while (er > em_rank(cur)) {
                        if (best_a.compare_exchange_weak(cur, em, std::memory_order_relaxed)) break;
                        if (cur == 0u) return;
                    }
                }
            };
            if (nt <= 1u) chk(0u, n_slices);
            else {
                std::vector<std::thread> ws;
                const uint32_t ch = (n_slices + nt - 1u) / nt;
                for (uint32_t t = 1u; t < nt; ++t) {
                    const uint32_t a = std::min(n_slices, t * ch), b = std::min(n_slices, (t + 1u) * ch);
                    if (a < b) ws.emplace_back(chk, a, b);
                }
                chk(0u, std::min(n_slices, ch));
                for (auto& w : ws) w.join();
            }
            cm_em = static_cast<uint8_t>(best_a.load(std::memory_order_relaxed));
        }
        auto work = [&](uint32_t s0, uint32_t s1) {
            std::vector<uint8_t> tmp(slice_bytes);
            for (uint32_t s = s0; s < s1; ++s) {
                uint8_t* sp = base + static_cast<size_t>(s) * slice_bytes;
                cm64_transform_mxfp4(sp, tmp.data(), n, k, to_cm, cm_em, k2_q);
                nt_memcpy_to_gtt(sp, tmp.data(), slice_bytes);
            }
        };
        if (nt <= 1u) {
            work(0u, n_slices);
        } else {
            std::vector<std::thread> ws;
            const uint32_t ch = (n_slices + nt - 1u) / nt;
            for (uint32_t t = 1u; t < nt; ++t) {
                const uint32_t a = std::min(n_slices, t * ch), b = std::min(n_slices, (t + 1u) * ch);
                if (a < b) ws.emplace_back(work, a, b);
            }
            work(0u, std::min(n_slices, ch));
            for (auto& w : ws) w.join();
        }
        return cm_em;
    }
    mutable std::mutex soa_mutex;
    std::vector<SoaEntry> soa_entries; // sorted by lo, non-overlapping
    std::atomic<uintptr_t> soa_min_lo_a{UINTPTR_MAX};
    std::atomic<uintptr_t> soa_max_hi_a{0};
    std::unordered_set<uintptr_t> non_soa_ptrs;
    std::unordered_map<uintptr_t, uint32_t> soa_restore_cnt;

    void update_soa_bounds_locked() {
        if (soa_entries.empty()) {
            soa_min_lo_a.store(UINTPTR_MAX, std::memory_order_release);
            soa_max_hi_a.store(0, std::memory_order_release);
        } else {
            soa_min_lo_a.store(soa_entries.front().lo, std::memory_order_release);
            soa_max_hi_a.store(soa_entries.back().hi, std::memory_order_release);
        }
    }

    static inline bool soa_enabled() {
        static const bool en = []() {
            const char* e = std::getenv("GGML_KFD_NO_SOA");
            return e == nullptr || e[0] == '\0' || std::strcmp(e, "0") == 0;
        }();
        return en;
    }
    static inline bool soa_type_ok(ggml_type t) {
        return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K ||
               t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q5_1 ||
               t == GGML_TYPE_MXFP4;
    }
    static inline void soa_pack_q45k_hdr(const uint8_t* aos_hdr, uint8_t* dst_hdr) {
        const uint8_t* s = aos_hdr + 4u;
        uint8_t sc[8], m[8];
        for (int j = 0; j < 4; ++j) {
            sc[j] = s[j] & 63u;
            m[j]  = s[j + 4] & 63u;
        }
        for (int j = 4; j < 8; ++j) {
            sc[j] = static_cast<uint8_t>((s[j + 4] & 0x0fu) | ((s[j - 4] >> 6) << 4));
            m[j]  = static_cast<uint8_t>((s[j + 4] >> 4)    | ((s[j]     >> 6) << 4));
        }
        const uint32_t p0 = static_cast<uint32_t>(sc[0]) | (static_cast<uint32_t>(m[0]) << 6) |
                            (static_cast<uint32_t>(sc[1]) << 12) | (static_cast<uint32_t>(m[1]) << 18);
        const uint32_t p1 = static_cast<uint32_t>(sc[2]) | (static_cast<uint32_t>(m[2]) << 6) |
                            (static_cast<uint32_t>(sc[3]) << 12) | (static_cast<uint32_t>(m[3]) << 18);
        const uint32_t p2 = static_cast<uint32_t>(sc[4]) | (static_cast<uint32_t>(m[4]) << 6) |
                            (static_cast<uint32_t>(sc[5]) << 12) | (static_cast<uint32_t>(m[5]) << 18);
        const uint32_t p3 = static_cast<uint32_t>(sc[6]) | (static_cast<uint32_t>(m[6]) << 6) |
                            (static_cast<uint32_t>(sc[7]) << 12) | (static_cast<uint32_t>(m[7]) << 18);
        uint32_t w[4];
        std::memcpy(&w[0], aos_hdr, 4u);
        w[1] = p0 | ((p1 & 0xffu) << 24);
        w[2] = (p1 >> 8) | ((p2 & 0xffffu) << 16);
        w[3] = (p2 >> 16) | (p3 << 8);
        std::memcpy(dst_hdr, w, 16u);
    }
    static inline void soa_unpack_q45k_hdr(const uint8_t* src_hdr, uint8_t* aos_hdr) {
        uint32_t w[4];
        std::memcpy(w, src_hdr, 16u);
        std::memcpy(aos_hdr, &w[0], 4u);
        const uint32_t p[4] = {
            w[1] & 0xffffffu,
            (w[1] >> 24) | ((w[2] & 0xffffu) << 8),
            (w[2] >> 16) | ((w[3] & 0xffu) << 16),
            w[3] >> 8
        };
        uint8_t sc[8], m[8];
        for (int c = 0; c < 4; ++c) {
            sc[2 * c]     = static_cast<uint8_t>(p[c] & 63u);
            m[2 * c]      = static_cast<uint8_t>((p[c] >> 6) & 63u);
            sc[2 * c + 1] = static_cast<uint8_t>((p[c] >> 12) & 63u);
            m[2 * c + 1]  = static_cast<uint8_t>((p[c] >> 18) & 63u);
        }
        uint8_t* s = aos_hdr + 4u;
        for (int j = 0; j < 4; ++j) {
            s[j]     = static_cast<uint8_t>((sc[j] & 63u) | ((sc[j + 4] >> 4) << 6));
            s[j + 4] = static_cast<uint8_t>((m[j]  & 63u) | ((m[j + 4]  >> 4) << 6));
            s[j + 8] = static_cast<uint8_t>((sc[j + 4] & 15u) | ((m[j + 4] & 15u) << 4));
        }
    }
    static void soa_transform_rows(ggml_type type, const uint8_t* src, uint8_t* dst,
                                   uint32_t n, uint32_t k, uint32_t r0, uint32_t r1, bool to_soa) {
        (void)n;
        // Canonical In-Place Iso-Size R=16 (Panel16) AoSoA (zero L2/MALL power-of-2 aliasing, zero TLB/DRAM split!)
        // Every 16-row group rt = r >> 4 is contiguous along K: tile_ptr = base + (rt * n_ktiles + kt) * TILE_BYTES.
        // r0, r1 are guaranteed multiples of 16.
        if (type == GGML_TYPE_Q8_0) {
            const size_t nb2 = k >> 6;
            const size_t rb  = nb2 * 68u; // 2 blocks * 34B
            const size_t rt_bytes = nb2 * 1088u;
            for (uint32_t r = r0; r < r1; r += 16u) {
                const uint32_t rt = r >> 4;
                if (to_soa) {
                    uint8_t* t_row = dst + static_cast<size_t>(rt) * rt_bytes;
                    for (uint32_t rl = 0u; rl < 16u; ++rl) {
                        const uint8_t* sr = src + static_cast<size_t>(r + rl) * rb;
                        for (size_t kt = 0; kt < nb2; ++kt) {
                            uint8_t* tb = t_row + kt * 1088u;
                            const uint8_t* sb0 = sr + kt * 68u;
                            const uint8_t* sb1 = sb0 + 34u;
                            std::memcpy(tb + rl * 64u,        sb0 + 2u, 32u);
                            std::memcpy(tb + rl * 64u + 32u,  sb1 + 2u, 32u);
                            std::memcpy(tb + 1024u + rl * 4u,      sb0, 2u);
                            std::memcpy(tb + 1024u + rl * 4u + 2u, sb1, 2u);
                        }
                    }
                } else {
                    const uint8_t* t_row = src + static_cast<size_t>(rt) * rt_bytes;
                    for (uint32_t rl = 0u; rl < 16u; ++rl) {
                        uint8_t* dr = dst + static_cast<size_t>(r + rl) * rb;
                        for (size_t kt = 0; kt < nb2; ++kt) {
                            const uint8_t* tb = t_row + kt * 1088u;
                            uint8_t* db0 = dr + kt * 68u;
                            uint8_t* db1 = db0 + 34u;
                            std::memcpy(db0,      tb + 1024u + rl * 4u,      2u);
                            std::memcpy(db0 + 2u, tb + rl * 64u,            32u);
                            std::memcpy(db1,      tb + 1024u + rl * 4u + 2u, 2u);
                            std::memcpy(db1 + 2u, tb + rl * 64u + 32u,      32u);
                        }
                    }
                }
            }
        } else if (type == GGML_TYPE_Q4_0) {
            const size_t nb2 = k >> 6;
            const size_t rb  = nb2 * 36u; // 2 blocks * 18B
            const size_t rt_bytes = nb2 * 576u;
            for (uint32_t r = r0; r < r1; r += 16u) {
                const uint32_t rt = r >> 4;
                if (to_soa) {
                    uint8_t* t_row = dst + static_cast<size_t>(rt) * rt_bytes;
                    for (uint32_t rl = 0u; rl < 16u; ++rl) {
                        const uint8_t* sr = src + static_cast<size_t>(r + rl) * rb;
                        for (size_t kt = 0; kt < nb2; ++kt) {
                            uint8_t* tb = t_row + kt * 576u;
                            const uint8_t* sb0 = sr + kt * 36u;
                            const uint8_t* sb1 = sb0 + 18u;
                            std::memcpy(tb + rl * 32u,       sb0 + 2u, 16u);
                            std::memcpy(tb + rl * 32u + 16u, sb1 + 2u, 16u);
                            std::memcpy(tb + 512u + rl * 4u,      sb0, 2u);
                            std::memcpy(tb + 512u + rl * 4u + 2u, sb1, 2u);
                        }
                    }
                } else {
                    const uint8_t* t_row = src + static_cast<size_t>(rt) * rt_bytes;
                    for (uint32_t rl = 0u; rl < 16u; ++rl) {
                        uint8_t* dr = dst + static_cast<size_t>(r + rl) * rb;
                        for (size_t kt = 0; kt < nb2; ++kt) {
                            const uint8_t* tb = t_row + kt * 576u;
                            uint8_t* db0 = dr + kt * 36u;
                            uint8_t* db1 = db0 + 18u;
                            std::memcpy(db0,      tb + 512u + rl * 4u,      2u);
                            std::memcpy(db0 + 2u, tb + rl * 32u,           16u);
                            std::memcpy(db1,      tb + 512u + rl * 4u + 2u, 2u);
                            std::memcpy(db1 + 2u, tb + rl * 32u + 16u,     16u);
                        }
                    }
                }
            }
        } else if (type == GGML_TYPE_Q5_1) {
            const size_t nb2 = k >> 6;
            const size_t rb  = nb2 * 48u; // 2 blocks * 24B
            const size_t rt_bytes = nb2 * 768u;
            for (uint32_t r = r0; r < r1; r += 16u) {
                const uint32_t rt = r >> 4;
                if (to_soa) {
                    uint8_t* t_row = dst + static_cast<size_t>(rt) * rt_bytes;
                    for (uint32_t rl = 0u; rl < 16u; ++rl) {
                        const uint8_t* sr = src + static_cast<size_t>(r + rl) * rb;
                        for (size_t kt = 0; kt < nb2; ++kt) {
                            uint8_t* tb = t_row + kt * 768u;
                            const uint8_t* sb0 = sr + kt * 48u;
                            const uint8_t* sb1 = sb0 + 24u;
                            std::memcpy(tb + rl * 32u,        sb0 + 8u, 16u);
                            std::memcpy(tb + rl * 32u + 16u,  sb1 + 8u, 16u);
                            std::memcpy(tb + 512u + rl * 16u,      sb0, 8u);
                            std::memcpy(tb + 512u + rl * 16u + 8u, sb1, 8u);
                        }
                    }
                } else {
                    const uint8_t* t_row = src + static_cast<size_t>(rt) * rt_bytes;
                    for (uint32_t rl = 0u; rl < 16u; ++rl) {
                        uint8_t* dr = dst + static_cast<size_t>(r + rl) * rb;
                        for (size_t kt = 0; kt < nb2; ++kt) {
                            const uint8_t* tb = t_row + kt * 768u;
                            uint8_t* db0 = dr + kt * 48u;
                            uint8_t* db1 = db0 + 24u;
                            std::memcpy(db0,      tb + 512u + rl * 16u,      8u);
                            std::memcpy(db0 + 8u, tb + rl * 32u,            16u);
                            std::memcpy(db1,      tb + 512u + rl * 16u + 8u, 8u);
                            std::memcpy(db1 + 8u, tb + rl * 32u + 16u,      16u);
                        }
                    }
                }
            }
        } else if (type == GGML_TYPE_MXFP4) {
            const size_t nb2 = k >> 6;
            const size_t rb  = nb2 * 34u; // 2 blocks * 17B
            const size_t rt_bytes = nb2 * 136u;
            for (uint32_t r = r0; r < r1; r += 4u) {
                const uint32_t rt = r >> 2;
                if (to_soa) {
                    uint8_t* t_row = dst + static_cast<size_t>(rt) * rt_bytes;
                    for (uint32_t rl = 0u; rl < 4u; ++rl) {
                        const uint8_t* sr = src + static_cast<size_t>(r + rl) * rb;
                        for (size_t kt = 0; kt < nb2; ++kt) {
                            uint8_t* tb = t_row + kt * 136u;
                            const uint8_t* sb0 = sr + kt * 34u;
                            const uint8_t* sb1 = sb0 + 17u;
                            std::memcpy(tb + rl * 32u,       sb0 + 1u, 16u);
                            std::memcpy(tb + rl * 32u + 16u, sb1 + 1u, 16u);
                            tb[128u + rl * 2u]      = sb0[0];
                            tb[128u + rl * 2u + 1u] = sb1[0];
                        }
                    }
                } else {
                    const uint8_t* t_row = src + static_cast<size_t>(rt) * rt_bytes;
                    for (uint32_t rl = 0u; rl < 4u; ++rl) {
                        uint8_t* dr = dst + static_cast<size_t>(r + rl) * rb;
                        for (size_t kt = 0; kt < nb2; ++kt) {
                            const uint8_t* tb = t_row + kt * 136u;
                            uint8_t* db0 = dr + kt * 34u;
                            uint8_t* db1 = db0 + 17u;
                            db0[0] = tb[128u + rl * 2u];
                            std::memcpy(db0 + 1u, tb + rl * 32u,       16u);
                            db1[0] = tb[128u + rl * 2u + 1u];
                            std::memcpy(db1 + 1u, tb + rl * 32u + 16u, 16u);
                        }
                    }
                }
            }
        } else if (type == GGML_TYPE_Q4_K) {
            const size_t nb = k >> 8;
            const size_t rb = nb * 144u;
            const size_t rt_bytes = nb * 2304u;
            for (uint32_t r = r0; r < r1; r += 16u) {
                const uint32_t rt = r >> 4;
                if (to_soa) {
                    uint8_t* t_row = dst + static_cast<size_t>(rt) * rt_bytes;
                    for (uint32_t rl = 0u; rl < 16u; ++rl) {
                        const uint8_t* sr = src + static_cast<size_t>(r + rl) * rb;
                        for (size_t b = 0; b < nb; ++b) {
                            uint8_t* tb = t_row + b * 2304u;
                            const uint8_t* sb = sr + b * 144u;
                            std::memcpy(tb + rl * 128u, sb + 16u, 128u);
                            soa_pack_q45k_hdr(sb, tb + 2048u + rl * 16u);
                        }
                    }
                } else {
                    const uint8_t* t_row = src + static_cast<size_t>(rt) * rt_bytes;
                    for (uint32_t rl = 0u; rl < 16u; ++rl) {
                        uint8_t* dr = dst + static_cast<size_t>(r + rl) * rb;
                        for (size_t b = 0; b < nb; ++b) {
                            const uint8_t* tb = t_row + b * 2304u;
                            uint8_t* db = dr + b * 144u;
                            soa_unpack_q45k_hdr(tb + 2048u + rl * 16u, db);
                            std::memcpy(db + 16u, tb + rl * 128u, 128u);
                        }
                    }
                }
            }
        } else if (type == GGML_TYPE_Q5_K) {
            const size_t nb = k >> 8;
            const size_t rb = nb * 176u;
            const size_t rt_bytes = nb * 2816u;
            for (uint32_t r = r0; r < r1; r += 16u) {
                const uint32_t rt = r >> 4;
                if (to_soa) {
                    uint8_t* t_row = dst + static_cast<size_t>(rt) * rt_bytes;
                    for (uint32_t rl = 0u; rl < 16u; ++rl) {
                        const uint8_t* sr = src + static_cast<size_t>(r + rl) * rb;
                        for (size_t b = 0; b < nb; ++b) {
                            uint8_t* tb = t_row + b * 2816u;
                            const uint8_t* sb = sr + b * 176u;
                            std::memcpy(tb + rl * 128u,         sb + 48u, 128u);
                            std::memcpy(tb + 2048u + rl * 32u,  sb + 16u, 32u);
                            soa_pack_q45k_hdr(sb, tb + 2560u + rl * 16u);
                        }
                    }
                } else {
                    const uint8_t* t_row = src + static_cast<size_t>(rt) * rt_bytes;
                    for (uint32_t rl = 0u; rl < 16u; ++rl) {
                        uint8_t* dr = dst + static_cast<size_t>(r + rl) * rb;
                        for (size_t b = 0; b < nb; ++b) {
                            const uint8_t* tb = t_row + b * 2816u;
                            uint8_t* db = dr + b * 176u;
                            soa_unpack_q45k_hdr(tb + 2560u + rl * 16u, db);
                            std::memcpy(db + 16u, tb + 2048u + rl * 32u, 32u);
                            std::memcpy(db + 48u, tb + rl * 128u,        128u);
                        }
                    }
                }
            }
        } else if (type == GGML_TYPE_Q6_K) {
            const size_t nb = k >> 8;
            const size_t rb = nb * 210u;
            const size_t rt_bytes = nb * 3360u;
            for (uint32_t r = r0; r < r1; r += 16u) {
                const uint32_t rt = r >> 4;
                if (to_soa) {
                    uint8_t* t_row = dst + static_cast<size_t>(rt) * rt_bytes;
                    for (uint32_t rl = 0u; rl < 16u; ++rl) {
                        const uint8_t* sr = src + static_cast<size_t>(r + rl) * rb;
                        for (size_t b = 0; b < nb; ++b) {
                            uint8_t* tb = t_row + b * 3360u;
                            const uint8_t* sb = sr + b * 210u;
                            std::memcpy(tb + rl * 128u,         sb,        128u);
                            std::memcpy(tb + 2048u + rl * 64u,  sb + 128u, 64u);
                            std::memcpy(tb + 3072u + rl * 16u,  sb + 192u, 16u);
                            std::memcpy(tb + 3328u + rl * 2u,   sb + 208u, 2u);
                        }
                    }
                } else {
                    const uint8_t* t_row = src + static_cast<size_t>(rt) * rt_bytes;
                    for (uint32_t rl = 0u; rl < 16u; ++rl) {
                        uint8_t* dr = dst + static_cast<size_t>(r + rl) * rb;
                        for (size_t b = 0; b < nb; ++b) {
                            const uint8_t* tb = t_row + b * 3360u;
                            uint8_t* db = dr + b * 210u;
                            std::memcpy(db,        tb + rl * 128u,        128u);
                            std::memcpy(db + 128u, tb + 2048u + rl * 64u, 64u);
                            std::memcpy(db + 192u, tb + 3072u + rl * 16u, 16u);
                            std::memcpy(db + 208u, tb + 3328u + rl * 2u,  2u);
                        }
                    }
                }
            }
        }
    }
    static inline uint32_t soa_panel_rows(ggml_type type) {
        return (type == GGML_TYPE_MXFP4) ? 4u : 16u;
    }
    static void soa_repack_inplace(ggml_type type, uint8_t* base, uint32_t n, uint32_t k,
                                   uint32_t n_slices, size_t slice_bytes, bool to_soa) {
        if (slice_bytes == 0 || n == 0 || n_slices == 0) return;
        const uint32_t hw_t = std::max<uint32_t>(1u, std::min<uint32_t>(16u, std::thread::hardware_concurrency()));
        if (n_slices == 1u) {
            std::vector<uint8_t> tmp(slice_bytes);
            const uint32_t r_sh = (type == GGML_TYPE_MXFP4) ? 2u : 4u;
            const uint32_t n_rt = n >> r_sh;
            const uint32_t nt = (slice_bytes >= (2ULL << 20)) ? std::min<uint32_t>(hw_t, std::max<uint32_t>(1u, n_rt / 4u)) : 1u;
            if (nt <= 1u) {
                soa_transform_rows(type, base, tmp.data(), n, k, 0u, n, to_soa);
            } else {
                std::vector<std::thread> ws;
                const uint32_t ch = ((n_rt + nt - 1u) / nt) << r_sh;
                for (uint32_t t = 1u; t < nt; ++t) {
                    const uint32_t a = std::min(n, t * ch), b = std::min(n, (t + 1u) * ch);
                    if (a < b) ws.emplace_back(soa_transform_rows, type, base, tmp.data(), n, k, a, b, to_soa);
                }
                soa_transform_rows(type, base, tmp.data(), n, k, 0u, std::min(n, ch), to_soa);
                for (auto& w : ws) w.join();
            }
            nt_memcpy_to_gtt(base, tmp.data(), slice_bytes);
        } else {
            const uint32_t max_t_mem = static_cast<uint32_t>(std::max<size_t>(1u, (64ULL << 20) / std::max<size_t>(1u, slice_bytes)));
            const uint32_t nt = std::min<uint32_t>(hw_t, std::min<uint32_t>(n_slices, max_t_mem));
            auto work = [&](uint32_t s0, uint32_t s1) {
                std::vector<uint8_t> tmp(slice_bytes);
                for (uint32_t s = s0; s < s1; ++s) {
                    uint8_t* sp = base + static_cast<size_t>(s) * slice_bytes;
                    soa_transform_rows(type, sp, tmp.data(), n, k, 0u, n, to_soa);
                    nt_memcpy_to_gtt(sp, tmp.data(), slice_bytes);
                }
            };
            if (nt <= 1u) {
                work(0u, n_slices);
            } else {
                std::vector<std::thread> ws;
                const uint32_t ch = (n_slices + nt - 1u) / nt;
                for (uint32_t t = 1u; t < nt; ++t) {
                    const uint32_t a = std::min(n_slices, t * ch), b = std::min(n_slices, (t + 1u) * ch);
                    if (a < b) ws.emplace_back(work, a, b);
                }
                work(0u, std::min(n_slices, ch));
                for (auto& w : ws) w.join();
            }
        }
    }

    bool find_soa_exact(const ggml_tensor* t, uint32_t n_req, uint32_t k_req) const {
        if (!t || !t->data) return false;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(t->data);
        if (lo < soa_min_lo_a.load(std::memory_order_acquire) ||
            lo >= soa_max_hi_a.load(std::memory_order_acquire)) return false;
        std::lock_guard<std::mutex> lk(soa_mutex);
        if (soa_entries.empty()) return false;
        auto it = std::lower_bound(soa_entries.begin(), soa_entries.end(), lo,
                                   [](const SoaEntry& e, uintptr_t x) { return e.lo < x; });
        return it != soa_entries.end() && it->lo == lo && !it->is_cm64 &&
               it->type == t->type && it->ne0 == k_req && it->ne1 == n_req &&
               it->ne2 == static_cast<uint32_t>(t->ne[2]) &&
               it->nb1 == t->nb[1] && it->nb2 == t->nb[2];
    }
    bool find_cm64_exact(const ggml_tensor* t, uint32_t n_req, uint32_t k_req, uint8_t* out_em = nullptr) const {
        if (!t || !t->data || t->type != GGML_TYPE_MXFP4) return false;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(t->data);
        if (lo < soa_min_lo_a.load(std::memory_order_acquire) ||
            lo >= soa_max_hi_a.load(std::memory_order_acquire)) return false;
        std::lock_guard<std::mutex> lk(soa_mutex);
        if (soa_entries.empty()) return false;
        auto it = std::lower_bound(soa_entries.begin(), soa_entries.end(), lo,
                                   [](const SoaEntry& e, uintptr_t x) { return e.lo < x; });
        if (it != soa_entries.end() && it->lo == lo && it->is_cm64 && !it->is_k2 &&
            it->type == t->type && it->ne0 == k_req && it->ne1 == n_req &&
            it->ne2 == static_cast<uint32_t>(t->ne[2]) &&
            it->nb1 == t->nb[1] && it->nb2 == t->nb[2]) {
            if (out_em) *out_em = it->cm_em;
            return true;
        }
        return false;
    }
    bool find_k2_exact(const ggml_tensor* t, uint32_t n_req, uint32_t k_req, uint8_t* out_em = nullptr) const {
        if (!t || !t->data || t->type != GGML_TYPE_MXFP4) return false;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(t->data);
        if (lo < soa_min_lo_a.load(std::memory_order_acquire) ||
            lo >= soa_max_hi_a.load(std::memory_order_acquire)) return false;
        std::lock_guard<std::mutex> lk(soa_mutex);
        if (soa_entries.empty()) return false;
        auto it = std::lower_bound(soa_entries.begin(), soa_entries.end(), lo,
                                   [](const SoaEntry& e, uintptr_t x) { return e.lo < x; });
        if (it != soa_entries.end() && it->lo == lo && it->is_cm64 && it->is_k2 &&
            it->type == t->type && it->ne0 == k_req && it->ne1 == n_req &&
            it->ne2 == static_cast<uint32_t>(t->ne[2]) &&
            it->nb1 == t->nb[1] && it->nb2 == t->nb[2]) {
            if (out_em) *out_em = it->cm_em;
            return true;
        }
        return false;
    }
    bool has_soa_overlap(uintptr_t lo, uintptr_t hi) const {
        if (lo >= hi) return false;
        if (hi <= soa_min_lo_a.load(std::memory_order_acquire) ||
            lo >= soa_max_hi_a.load(std::memory_order_acquire)) return false;
        std::lock_guard<std::mutex> lk(soa_mutex);
        if (soa_entries.empty()) return false;
        auto it = std::upper_bound(soa_entries.begin(), soa_entries.end(), lo,
                                   [](uintptr_t x, const SoaEntry& e) { return x < e.hi; });
        return it != soa_entries.end() && it->lo < hi;
    }
    bool has_soa_overlap(const ggml_tensor* t) const {
        if (!t || !t->data) return false;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(t->data);
        return has_soa_overlap(lo, lo + ggml_nbytes(t));
    }
    mutable std::recursive_mutex soa_op_mutex;
    bool pack_init_done = false;
    std::vector<kfd_v4::KfdPackReader> pack_readers;
    size_t pack_hits = 0u;
    size_t pack_hit_bytes = 0u;
    double pack_hit_ms = 0.0;
    static inline bool pack_log_enabled() {
        static const bool en = []() {
            const char* e = std::getenv("GGML_KFD_PACK_LOG");
            return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
        }();
        return en;
    }
    void ensure_pack_readers_locked() {
        if (pack_init_done) return;
        pack_init_done = true;
        const char* env = std::getenv("GGML_KFD_PACK_PATH");
        if (!env || env[0] == '\0') return;
        const std::string_view spec(env);
        size_t pos = 0u;
        while (pos <= spec.size()) {
            const size_t sep = spec.find_first_of(":;", pos);
            const size_t end = (sep == std::string_view::npos) ? spec.size() : sep;
            const std::string_view tok = spec.substr(pos, end - pos);
            if (!tok.empty()) {
                std::string path(tok);
                kfd_v4::KfdPackReader reader;
                std::string err;
                if (reader.open(path, &err)) {
                    std::fprintf(stderr, "[kfd-pack] opened %s (%zu tensors)\n",
                                 path.c_str(), reader.tensor_count());
                    pack_readers.push_back(std::move(reader));
                } else {
                    std::fprintf(stderr, "[kfd-pack] warning: failed to open %s: %s\n",
                                 path.c_str(), err.c_str());
                }
            }
            if (sep == std::string_view::npos) break;
            pos = sep + 1u;
        }
    }
    bool try_load_cm64_from_pack_locked(const ggml_tensor* t,
                                        uint32_t k,
                                        uint32_t n,
                                        uint32_t n_sl,
                                        size_t slice_bytes,
                                        uint8_t* out_cm_em) {
        if (pack_readers.empty() || !t || t->name[0] == '\0') return false;
        const void* nul = std::memchr(t->name, '\0', sizeof(t->name));
        if (!nul) return false;
        const size_t name_len = static_cast<size_t>(static_cast<const char*>(nul) - t->name);
        if (name_len == 0u) return false;
        const std::string_view name(t->name, name_len);
        const size_t expected_bytes = static_cast<size_t>(n_sl) * slice_bytes;
        const bool e2_ok = mxfp4_e2_enabled();
        for (const auto& reader : pack_readers) {
            const auto view = reader.find(name);
            if (!view.has_value()) continue;
            if ((view->flags & kfd_v4::kFlagCm64) == 0u) return false;
            if (view->ne[0] != static_cast<uint64_t>(k) ||
                view->ne[1] != static_cast<uint64_t>(n) ||
                view->ne[2] != static_cast<uint64_t>(n_sl) ||
                view->ne[3] != 1u) {
                return false;
            }
            if (view->bytes != expected_bytes || view->ptr == nullptr) return false;
            uint8_t em = 0u;
            switch (view->dtype) {
                case kfd_v4::PackDType::MXFP4_CM64_RAW: em = 0u; break;
                case kfd_v4::PackDType::MXFP4_CM64_E2:  em = 2u; break;
                case kfd_v4::PackDType::MXFP4_CM64_E3:  em = 3u; break;
                default: return false;
            }
            if (!e2_ok && em != 0u) return false;
            const auto t0 = std::chrono::steady_clock::now();
            nt_memcpy_to_gtt(t->data, view->ptr, view->bytes);
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            pack_hits += 1u;
            pack_hit_bytes += view->bytes;
            pack_hit_ms += ms;
            if (pack_hits == 1u || pack_log_enabled()) {
                std::fprintf(stderr,
                             "[kfd-pack] hit #%zu %.*s (%s, %zu B, %.2f ms; total %.1f MiB in %.1f ms)\n",
                             pack_hits,
                             static_cast<int>(name.size()), name.data(),
                             kfd_v4::pack_dtype_name(view->dtype),
                             view->bytes, ms,
                             static_cast<double>(pack_hit_bytes) / (1024.0 * 1024.0),
                             pack_hit_ms);
            }
            if (out_cm_em) *out_cm_em = em;
            return true;
        }
        return false;
    }
    bool ensure_soa_tensor(const ggml_tensor* t, bool finish_gpu = true, bool allow_cm64 = true, bool allow_k2 = false) {
        if (!soa_enabled() || !t || !t->data || t->op != GGML_OP_NONE) return false;
        if (!soa_type_ok(t->type)) return false;
        const uint32_t p_rows = soa_panel_rows(t->type);
        if (t->ne[3] != 1 || t->ne[2] < 1 || t->ne[1] < 16 || (static_cast<uint32_t>(t->ne[1]) & (p_rows - 1u)) != 0u) return false;
        const uint32_t blk = static_cast<uint32_t>(ggml_blck_size(t->type));
        const uint32_t k_gran = (blk == 32u) ? 64u : blk;
        const uint32_t k = static_cast<uint32_t>(t->ne[0]);
        const uint32_t n = static_cast<uint32_t>(t->ne[1]);
        const uint32_t n_sl = static_cast<uint32_t>(t->ne[2]);
        if (k < k_gran || (k % k_gran) != 0u) return false;
        const size_t rb = ggml_row_size(t->type, k);
        if (t->nb[0] != ggml_type_size(t->type) || t->nb[1] != rb) return false;
        const size_t slice_bytes = static_cast<size_t>(n) * rb;
        if (n_sl > 1u && t->nb[2] != slice_bytes) return false;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(t->data);
        const uintptr_t hi = lo + static_cast<size_t>(n_sl) * slice_bytes;
        if ((lo & 15u) != 0u || (slice_bytes & 15u) != 0u) return false;
        if (t->type == GGML_TYPE_Q8_0 && find_hc_pack(t).has_value()) return false;
        const bool use_cm64 = (allow_cm64 && t->type == GGML_TYPE_MXFP4 && n_sl > 1u && n >= 256u && (n & 31u) == 0u &&
                               (k & 63u) == 0u && mxfp4_cm64_enabled());
        const bool use_k2 = use_cm64 && allow_k2 && (n & 255u) == 0u && mxfp4_k2_enabled();
        std::lock_guard<std::recursive_mutex> op_lk(soa_op_mutex);
        ensure_pack_readers_locked();
        {
            std::lock_guard<std::mutex> lk(soa_mutex);
            if (non_soa_ptrs.count(lo)) return false;
            auto it = std::upper_bound(soa_entries.begin(), soa_entries.end(), lo,
                                       [](uintptr_t x, const SoaEntry& e) { return x < e.hi; });
            if (it != soa_entries.end() && it->lo < hi) {
                return it->lo == lo && it->hi == hi && it->type == t->type &&
                       it->ne0 == k && it->ne1 == n && it->ne2 == n_sl &&
                       it->nb1 == t->nb[1] && it->nb2 == t->nb[2] &&
                       it->is_cm64 == use_cm64 && it->is_k2 == use_k2;
            }
        }
        if (finish_gpu) runtime.finish();
        uint8_t cm_em = 0u;
        if (use_cm64) {
            if (use_k2 || !try_load_cm64_from_pack_locked(t, k, n, n_sl, slice_bytes, &cm_em)) {
                cm_em = cm64_repack_mxfp4_inplace(static_cast<uint8_t*>(t->data), n, k, n_sl, slice_bytes, true, mxfp4_e2_enabled() ? 1u : 0u, use_k2);
            }
        } else {
            soa_repack_inplace(t->type, static_cast<uint8_t*>(t->data), n, k, n_sl, slice_bytes, true);
        }
        runtime.mark_host_written();
        {
            std::lock_guard<std::mutex> lk(soa_mutex);
            SoaEntry e{lo, hi, t->type, k, n, n_sl, t->nb[1], t->nb[2], use_cm64, use_k2, cm_em};
            auto it = std::lower_bound(soa_entries.begin(), soa_entries.end(), lo,
                                       [](const SoaEntry& x, uintptr_t y) { return x.lo < y; });
            soa_entries.insert(it, e);
            update_soa_bounds_locked();
        }
        zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
        return true;
    }
    void restore_aos_range(uintptr_t lo, uintptr_t hi, bool mark_non_soa = false, bool finish_gpu = true) {
        if (lo >= hi) return;
        std::lock_guard<std::recursive_mutex> op_lk(soa_op_mutex);
        std::vector<SoaEntry> hit;
        {
            std::lock_guard<std::mutex> lk(soa_mutex);
            if (soa_entries.empty()) {
                if (mark_non_soa) non_soa_ptrs.insert(lo);
                return;
            }
            auto it = std::upper_bound(soa_entries.begin(), soa_entries.end(), lo,
                                       [](uintptr_t x, const SoaEntry& e) { return x < e.hi; });
            while (it != soa_entries.end() && it->lo < hi) {
                hit.push_back(*it);
                if (mark_non_soa || ++soa_restore_cnt[it->lo] >= 2u) non_soa_ptrs.insert(it->lo);
                it = soa_entries.erase(it);
            }
            if (!hit.empty()) update_soa_bounds_locked();
            if (mark_non_soa) non_soa_ptrs.insert(lo);
        }
        if (hit.empty()) return;
        zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
        if (finish_gpu) runtime.finish();
        for (const auto& e : hit) {
            const size_t sb = static_cast<size_t>(e.ne1) * e.nb1;
            if (e.is_cm64) cm64_repack_mxfp4_inplace(reinterpret_cast<uint8_t*>(e.lo), e.ne1, e.ne0, e.ne2, sb, false, e.cm_em, e.is_k2);
            else soa_repack_inplace(e.type, reinterpret_cast<uint8_t*>(e.lo), e.ne1, e.ne0, e.ne2, sb, false);
        }
        runtime.mark_host_written();
    }
    void restore_aos_batch(const std::vector<std::pair<uintptr_t, uintptr_t>>& ranges,
                           bool mark_non_soa = false, bool finish_gpu = true) {
        if (ranges.empty()) return;
        std::lock_guard<std::recursive_mutex> op_lk(soa_op_mutex);
        std::vector<SoaEntry> hit;
        {
            std::lock_guard<std::mutex> lk(soa_mutex);
            if (soa_entries.empty()) {
                if (mark_non_soa) {
                    for (const auto& [lo, hi] : ranges) {
                        if (lo < hi) non_soa_ptrs.insert(lo);
                    }
                }
                return;
            }
            for (const auto& [lo, hi] : ranges) {
                if (lo >= hi) continue;
                auto it = std::upper_bound(soa_entries.begin(), soa_entries.end(), lo,
                                           [](uintptr_t x, const SoaEntry& e) { return x < e.hi; });
                while (it != soa_entries.end() && it->lo < hi) {
                    hit.push_back(*it);
                    if (mark_non_soa || ++soa_restore_cnt[it->lo] >= 2u) non_soa_ptrs.insert(it->lo);
                    it = soa_entries.erase(it);
                }
                if (mark_non_soa) non_soa_ptrs.insert(lo);
            }
            if (!hit.empty()) update_soa_bounds_locked();
        }
        if (hit.empty()) return;
        zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
        if (finish_gpu) runtime.finish();
        for (const auto& e : hit) {
            const size_t sb = static_cast<size_t>(e.ne1) * e.nb1;
            if (e.is_cm64) cm64_repack_mxfp4_inplace(reinterpret_cast<uint8_t*>(e.lo), e.ne1, e.ne0, e.ne2, sb, false, e.cm_em, e.is_k2);
            else soa_repack_inplace(e.type, reinterpret_cast<uint8_t*>(e.lo), e.ne1, e.ne0, e.ne2, sb, false);
        }
        runtime.mark_host_written();
    }
    void drop_soa_range(uintptr_t lo, uintptr_t hi) {
        if (lo >= hi) return;
        std::lock_guard<std::recursive_mutex> op_lk(soa_op_mutex);
        std::vector<SoaEntry> partial_restore;
        bool dropped_any = false;
        {
            std::lock_guard<std::mutex> lk(soa_mutex);
            if (!soa_entries.empty()) {
                auto it = std::upper_bound(soa_entries.begin(), soa_entries.end(), lo,
                                           [](uintptr_t x, const SoaEntry& e) { return x < e.hi; });
                while (it != soa_entries.end() && it->lo < hi) {
                    if (lo <= it->lo && it->hi <= hi) {
                        non_soa_ptrs.erase(it->lo);
                        soa_restore_cnt.erase(it->lo);
                    } else {
                        partial_restore.push_back(*it);
                        if (++soa_restore_cnt[it->lo] >= 2u) non_soa_ptrs.insert(it->lo);
                    }
                    it = soa_entries.erase(it);
                    dropped_any = true;
                }
                if (dropped_any) update_soa_bounds_locked();
            }
            if (!non_soa_ptrs.empty()) {
                for (auto it = non_soa_ptrs.begin(); it != non_soa_ptrs.end(); ) {
                    if (*it >= lo && *it < hi) it = non_soa_ptrs.erase(it);
                    else ++it;
                }
            }
            if (!soa_restore_cnt.empty()) {
                for (auto it = soa_restore_cnt.begin(); it != soa_restore_cnt.end(); ) {
                    if (it->first >= lo && it->first < hi) it = soa_restore_cnt.erase(it);
                    else ++it;
                }
            }
        }
        if (dropped_any) zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
        if (!partial_restore.empty()) {
            runtime.finish();
            for (const auto& e : partial_restore) {
                const size_t sb = static_cast<size_t>(e.ne1) * e.nb1;
                if (e.is_cm64) cm64_repack_mxfp4_inplace(reinterpret_cast<uint8_t*>(e.lo), e.ne1, e.ne0, e.ne2, sb, false, e.cm_em, e.is_k2);
                else soa_repack_inplace(e.type, reinterpret_cast<uint8_t*>(e.lo), e.ne1, e.ne0, e.ne2, sb, false);
            }
            runtime.mark_host_written();
        }
    }
    bool try_get_soa_tensor(const ggml_tensor* tensor, void* dst, size_t offset, size_t size) {
        if (!tensor || !tensor->data || size == 0) return false;
        std::lock_guard<std::recursive_mutex> op_lk(soa_op_mutex);
        const uintptr_t lo = reinterpret_cast<uintptr_t>(tensor->data) + offset;
        const uintptr_t hi = lo + size;
        SoaEntry exact{};
        bool is_exact = false;
        bool any_ovl = false;
        {
            std::lock_guard<std::mutex> lk(soa_mutex);
            if (soa_entries.empty()) return false;
            auto it = std::upper_bound(soa_entries.begin(), soa_entries.end(), lo,
                                       [](uintptr_t x, const SoaEntry& e) { return x < e.hi; });
            if (it != soa_entries.end() && it->lo < hi) {
                any_ovl = true;
                if (it->lo == lo && it->hi == hi) { exact = *it; is_exact = true; }
            }
        }
        if (!any_ovl) return false;
        if (is_exact) {
            const size_t sb = static_cast<size_t>(exact.ne1) * exact.nb1;
            const uint8_t* src_b = reinterpret_cast<const uint8_t*>(exact.lo);
            uint8_t* dst_b = static_cast<uint8_t*>(dst);
            for (uint32_t s = 0u; s < exact.ne2; ++s) {
                if (exact.is_cm64) {
                    cm64_transform_mxfp4(src_b + static_cast<size_t>(s) * sb,
                                         dst_b + static_cast<size_t>(s) * sb,
                                         exact.ne1, exact.ne0, false, exact.cm_em, exact.is_k2);
                } else {
                    soa_transform_rows(exact.type, src_b + static_cast<size_t>(s) * sb,
                                       dst_b + static_cast<size_t>(s) * sb, exact.ne1, exact.ne0, 0u, exact.ne1, false);
                }
            }
            return true;
        }
        restore_aos_range(lo, hi, false, false);
        return false;
    }
};

static inline void kfd_ensure_aos(KfdRegistry* reg, const ggml_tensor* t, bool mark_non_soa = false) {
    if (reg && t && t->data && reg->has_soa_overlap(t)) {
        const uintptr_t lo = reinterpret_cast<uintptr_t>(t->data);
        reg->restore_aos_range(lo, lo + ggml_nbytes(t), mark_non_soa);
    }
}

static inline bool kfd_zip_disabled() {
    static const bool disabled = []() {
        const char* e = std::getenv("GGML_KFD_NO_ZIP");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    return disabled;
}

inline std::string dirname_of(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    if (slash == 0) return "/";
    return path.substr(0, slash);
}


inline KfdBackend* backend_from(ggml_backend_t backend) {
    return backend ? static_cast<KfdBackend*>(backend->context) : nullptr;
}
inline int32_t op_i32(const ggml_tensor* t, size_t i) {
    int32_t v = 0;
    std::memcpy(&v, reinterpret_cast<const uint8_t*>(t->op_params) + i * sizeof(int32_t), sizeof(int32_t));
    return v;
}
inline float op_f32(const ggml_tensor* t, size_t i) {
    float v = 0.0f;
    std::memcpy(&v, reinterpret_cast<const uint8_t*>(t->op_params) + i * sizeof(float), sizeof(float));
    return v;
}
inline int type_code(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32: return 0;
        case GGML_TYPE_F16: return 1;
        case GGML_TYPE_BF16: return 2;
        case GGML_TYPE_I32: return 3;
        case GGML_TYPE_F8_E4M3: return 4;
        case GGML_TYPE_I16: return 5;
        case GGML_TYPE_I64: return 6;
        case GGML_TYPE_I8: return 7;
        default: return -1;
    }
}
inline int kv_type_id(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32: return 0;
        case GGML_TYPE_F16: return 1;
        case GGML_TYPE_BF16: return 2;
        case GGML_TYPE_Q4_0: return 3;
        case GGML_TYPE_Q4_1: return 4;
        case GGML_TYPE_Q5_0: return 5;
        case GGML_TYPE_Q5_1: return 6;
        case GGML_TYPE_Q8_0: return 7;
        case GGML_TYPE_Q2_K: return 8;
        case GGML_TYPE_Q3_K: return 9;
        case GGML_TYPE_Q4_K: return 10;
        case GGML_TYPE_Q5_K: return 11;
        case GGML_TYPE_Q6_K: return 12;
        case GGML_TYPE_IQ4_NL: return 13;
        case GGML_TYPE_IQ4_XS: return 14;
        case GGML_TYPE_MXFP4: return 15;
        case GGML_TYPE_NVFP4: return 16;
        case GGML_TYPE_F8_E4M3: return 17;
        case GGML_TYPE_Q1_0: return 18;
        case GGML_TYPE_Q2_0: return 19;
        case GGML_TYPE_TQ1_0: return 20;
        case GGML_TYPE_TQ2_0: return 21;
        case GGML_TYPE_PTQ1_0: return 22;
        case GGML_TYPE_IQ2_XXS: return 23;
        case GGML_TYPE_IQ2_XS: return 24;
        case GGML_TYPE_IQ2_S: return 25;
        case GGML_TYPE_IQ3_XXS: return 26;
        case GGML_TYPE_IQ3_S: return 27;
        case GGML_TYPE_IQ1_S: return 28;
        case GGML_TYPE_IQ1_M: return 29;
        default: return -1;
    }
}
inline bool is_float_io(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
}
inline bool is_binary_float(ggml_type t) {
    return is_float_io(t) || t == GGML_TYPE_F8_E4M3;
}
inline bool is_known_raw_type(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_I8:
        case GGML_TYPE_I16:
        case GGML_TYPE_I32:
        case GGML_TYPE_I64:
            return true;
        default:
            return false;
    }
}
inline bool quant_from_float_ok(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
            return true;
        default:
            return false;
    }
}
inline bool quant_dequant_ok(ggml_type t) {
    if (quant_from_float_ok(t)) return true;
    switch (t) {
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            return true;
        default:
            return false;
    }
}
inline bool copy_convert_ok(ggml_type s, ggml_type d) {
    if (s == d) return is_known_raw_type(s);
    if (s == GGML_TYPE_I32) return d == GGML_TYPE_F32;
    if (d == GGML_TYPE_I32) return s == GGML_TYPE_F32;
    auto fl = [](ggml_type t) {
        return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 ||
               t == GGML_TYPE_BF16 || t == GGML_TYPE_F8_E4M3;
    };
    return fl(s) && fl(d);
}
inline uint32_t unary_generic_code(int32_t uop) {
    switch (uop) {
        case GGML_UNARY_OP_ABS: return 0;
        case GGML_UNARY_OP_SGN: return 1;
        case GGML_UNARY_OP_NEG: return 2;
        case GGML_UNARY_OP_STEP: return 3;
        case GGML_UNARY_OP_TANH: return 4;
        case GGML_UNARY_OP_ELU: return 5;
        case GGML_UNARY_OP_RELU: return 6;
        case GGML_UNARY_OP_SIGMOID: return 7;
        case GGML_UNARY_OP_GELU: return 8;
        case GGML_UNARY_OP_GELU_QUICK: return 9;
        case GGML_UNARY_OP_SILU: return 10;
        case GGML_UNARY_OP_HARDSWISH: return 11;
        case GGML_UNARY_OP_HARDSIGMOID: return 12;
        case GGML_UNARY_OP_EXP: return 13;
        case GGML_UNARY_OP_EXPM1: return 14;
        case GGML_UNARY_OP_SOFTPLUS: return 15;
        case GGML_UNARY_OP_GELU_ERF: return 16;
        case GGML_UNARY_OP_FLOOR: return 17;
        case GGML_UNARY_OP_CEIL: return 18;
        case GGML_UNARY_OP_ROUND: return 19;
        case GGML_UNARY_OP_TRUNC: return 20;
        case GGML_UNARY_OP_XIELU: return 21;
        default: return 0xffffffffu;
    }
}
inline const char* type_suffix(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32: return "f32";
        case GGML_TYPE_F16: return "f16";
        case GGML_TYPE_BF16: return "bf16";
        case GGML_TYPE_Q4_0: return "q4_0";
        case GGML_TYPE_Q4_1: return "q4_1";
        case GGML_TYPE_Q5_0: return "q5_0";
        case GGML_TYPE_Q5_1: return "q5_1";
        case GGML_TYPE_Q8_0: return "q8_0";
        case GGML_TYPE_Q2_K: return "q2_k";
        case GGML_TYPE_Q3_K: return "q3_k";
        case GGML_TYPE_Q4_K: return "q4_k";
        case GGML_TYPE_Q5_K: return "q5_k";
        case GGML_TYPE_Q6_K: return "q6_k";
        case GGML_TYPE_IQ4_NL: return "iq4_nl";
        case GGML_TYPE_IQ4_XS: return "iq4_xs";
        case GGML_TYPE_MXFP4: return "mxfp4";
        case GGML_TYPE_NVFP4: return "nvfp4";
        case GGML_TYPE_F8_E4M3: return "f8_e4m3";
        case GGML_TYPE_Q1_0: return "q1_0";
        case GGML_TYPE_Q2_0: return "q2_0";
        case GGML_TYPE_TQ1_0: return "tq1_0";
        case GGML_TYPE_TQ2_0: return "tq2_0";
        case GGML_TYPE_PTQ1_0: return "ptq1_0";
        case GGML_TYPE_IQ2_XXS: return "iq2_xxs";
        case GGML_TYPE_IQ2_XS: return "iq2_xs";
        case GGML_TYPE_IQ2_S: return "iq2_s";
        case GGML_TYPE_IQ3_XXS: return "iq3_xxs";
        case GGML_TYPE_IQ3_S: return "iq3_s";
        case GGML_TYPE_IQ1_S: return "iq1_s";
        case GGML_TYPE_IQ1_M: return "iq1_m";
        default: return nullptr;
    }
}
inline bool type_needs_scale(ggml_type t) {
    return t == GGML_TYPE_NVFP4 || t == GGML_TYPE_F8_E4M3;
}
inline bool dims_fit_u32(const ggml_tensor* t) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (t->ne[i] < 0 || t->ne[i] > 0x7fffffffLL) return false;
    }
    return true;
}
inline bool same_type_float(const ggml_tensor* a, const ggml_tensor* b) {
    return a && b && a->type == b->type && is_float_io(a->type);
}
inline uint32_t n_head_log2_of(uint32_t n_head) {
    if (n_head == 0) return 1;
    uint32_t v = 1;
    while ((v << 1) <= n_head) v <<= 1;
    return v;
}
inline bool can_mul_mat(const ggml_tensor* a, const ggml_tensor* b) {
    return a->ne[0] == b->ne[0] &&
           a->ne[2] > 0 && a->ne[3] > 0 &&
           b->ne[2] % a->ne[2] == 0 && b->ne[3] % a->ne[3] == 0;
}

struct ArgBuf {
    alignas(8) uint8_t data[512];
    size_t size = 0;
    void align(size_t a) {
        while (size % a) data[size++] = 0;
    }
    void append(const void* p, size_t n) {
        if (__builtin_expect(size + n > sizeof(data), 0)) {
            std::fprintf(stderr, "ggml-kfd: ArgBuf overflow (%zu + %zu > %zu)\n", size, n, sizeof(data));
            std::abort();
        }
        std::memcpy(data + size, p, n);
        size += n;
    }
    void ptr(const void* p) {
        uint64_t v = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
        align(8); append(&v, 8);
    }
    void u64(uint64_t v) { align(8); append(&v, 8); }
    void u32(uint32_t v) { align(4); append(&v, 4); }
    void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
    void f32(float v) { uint32_t b; std::memcpy(&b, &v, 4); u32(b); }
};

struct KfdProfileData {
    std::mutex mu;
    std::map<std::string, double> total_ms;
    std::map<std::string, uint64_t> counts;
    ~KfdProfileData() {
        if (total_ms.empty()) return;
        std::vector<std::pair<double, std::string>> rows;
        for (const auto& kv : total_ms) rows.push_back({kv.second, kv.first});
        std::sort(rows.begin(), rows.end());
        double sum = 0.0;
        for (const auto& r : rows) sum += r.first;
        std::fprintf(stderr, "[kfd-prof] total=%.3f ms\n", sum);
        for (const auto& r : rows) {
            std::fprintf(stderr, "[kfd-prof] %10.3f ms %6.1f%% %8llu calls %9.3f us/call  %s\n",
                         r.first, 100.0 * r.first / sum,
                         (unsigned long long) counts[r.second],
                         1000.0 * r.first / (double) counts[r.second], r.second.c_str());
        }
    }
};
struct TsRec { std::string name; uint32_t gx; uint32_t bx; };

extern thread_local std::vector<TsRec>* g_ts_recs;
extern thread_local uint64_t g_ts_va;
extern thread_local uint32_t g_ts_idx;
KfdProfileData& kfd_profile_data();
bool kfd_profile_enabled();

extern thread_local bool g_nt_graph_large;
extern thread_local bool g_nt_m8_graph_large;
extern thread_local bool g_nt_gdn_large;
extern thread_local bool g_nt_ssm_large;
extern thread_local size_t g_kv_active_bytes;
extern thread_local bool g_kv_all_fit;
extern thread_local std::vector<const void*> g_mall_pinned_ptrs;

uint32_t w8b_wmma_sk64_factor(const ggml_tensor* a, uint32_t n, uint32_t m, uint32_t k, uint32_t bz);
static inline bool kfd_nt_enabled() {
    static const bool enabled = (std::getenv("GGML_KFD_NO_NT") == nullptr);
    return enabled;
}
static inline bool kfd_lmhead_q4_exact_enabled() {
    static const bool en = []() {
        const char* e = std::getenv("GGML_KFD_LMHEAD_Q4_EXACT");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    return en;
}
// Returns: 0 = forced off (GGML_KFD_NO_LMHEAD_RABITQ=1 or GGML_KFD_LMHEAD_RABITQ=0/off/false),
//          1 = forced on  (GGML_KFD_LMHEAD_RABITQ=1/on/true),
//         -1 = auto (default ON; consults TUNE_LMHEAD_RABITQ in autotune.json).
static inline int kfd_lmhead_rabitq_env() {
    static const int v = []() {
        if (const char* n = std::getenv("GGML_KFD_NO_LMHEAD_RABITQ"); n && n[0] && std::strcmp(n, "0") != 0) return 0;
        const char* e = std::getenv("GGML_KFD_LMHEAD_RABITQ");
        if (!e || !e[0]) return -1;
        if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 || std::strcmp(e, "false") == 0) return 0;
        return 1;
    }();
    return v;
}
static inline uint32_t kfd_lmhead_rabitq_prefix_env(uint32_t k) {
    const uint32_t total = ((k + 511u) & ~511u) / 128u;
    const char* e = std::getenv("GGML_KFD_LMHEAD_RABITQ_PREFIX");
    if (e && e[0]) {
        const int v = std::atoi(e);
        if (v == 8 || v == 12 || v == 16 || v == 24) {
            if (static_cast<uint32_t>(v) <= total) return static_cast<uint32_t>(v);
        }
    }
    return 0u;
}
static inline uint32_t kfd_lmhead_rabitq_prefix(uint32_t k) {
    const uint32_t p = kfd_lmhead_rabitq_prefix_env(k);
    return p ? p : (((k + 511u) & ~511u) / 128u);
}
static inline float kfd_lmhead_q4_margin() {
    static const float m = []() {
        const char* e = std::getenv("GGML_KFD_LMHEAD_Q4_MARGIN");
        return (e && e[0]) ? static_cast<float>(std::atof(e)) : 0.0f;
    }();
    return m;
}
// Off by default: tokens outside the 512 best keep a 2-bit score. GGML_KFD_LM_HEAD_2STAGE=1 turns it on.
static inline bool kfd_lmhead_2stage_enabled() {
    static const bool enabled = []() {
        const char* e = std::getenv("GGML_KFD_LM_HEAD_2STAGE");
        if (!e || e[0] == '\0') return false;
        if (std::strcmp(e, "0") == 0 ||
            std::strcmp(e, "off") == 0 || std::strcmp(e, "OFF") == 0 ||
            std::strcmp(e, "false") == 0 || std::strcmp(e, "FALSE") == 0) {
            return false;
        }
        return true;
    }();
    return enabled;
}
// Kernel switches: GGML_KFD_<NAME>=0 goes back to the previous kernel.
static inline bool kfd_env_not_zero(const char* name) {
    const char* e = std::getenv(name);
    return !e || e[0] == '\0' || std::strcmp(e, "0") != 0;
}
// Q5_K and Q6_K experts, 2..16 tokens
static inline bool kfd_moe_dedup_burst() {
    static const bool on = kfd_env_not_zero("GGML_KFD_MOE_DEDUP_BURST");
    return on;
}
// IQ4_XS experts, gate and up, 2..16 tokens
static inline bool kfd_iq4_glu_dedup() {
    static const bool on = kfd_env_not_zero("GGML_KFD_IQ4_GLU_DEDUP");
    return on;
}
// IQ4_XS experts, gate and up, 1 token
static inline bool kfd_iq4_glu_m1() {
    static const bool on = kfd_env_not_zero("GGML_KFD_IQ4_GLU_M1");
    return on;
}
// IQ4_XS experts, gate and up, large batches
static inline bool kfd_iq4_glu_wmma() {
    static const bool on = kfd_env_not_zero("GGML_KFD_IQ4_GLU_WMMA");
    return on;
}
// Q4_K experts, down, 2..16 tokens
static inline bool kfd_q4k_down_dedup() {
    static const bool on = kfd_env_not_zero("GGML_KFD_Q4K_DOWN_DEDUP");
    return on;
}
// Dense Q8_0: GGML_KFD_Q8_M8 is the smallest batch that uses k_sp_mm_r8_q8_0_m8_slc (0: never)
static inline uint32_t kfd_q8_m8_from() {
    static const uint32_t from = []() -> uint32_t {
        const char* e = std::getenv("GGML_KFD_Q8_M8");
        const int v = (e && e[0]) ? std::atoi(e) : 5;
        return v > 0 ? static_cast<uint32_t>(v) : UINT32_MAX;
    }();
    return from;
}
// Dense Q5_K and Q6_K: GGML_KFD_QK_M8 is the smallest batch that uses k_mm_lds_q5_k_m8 and k_mm_sb1_q6_k_m8 (0: never)
static inline uint32_t kfd_qk_m8_from() {
    static const uint32_t from = []() -> uint32_t {
        const char* e = std::getenv("GGML_KFD_QK_M8");
        const int v = (e && e[0]) ? std::atoi(e) : 2;
        return v <= 0 ? UINT32_MAX : static_cast<uint32_t>(std::max(v, 2));
    }();
    return from;
}
// Q6_K output matrix, 2..16 tokens
static inline bool kfd_out_m8() {
    static const bool on = kfd_env_not_zero("GGML_KFD_OUT_M8");
    return on;
}
static inline uint32_t kfd_lmhead_topk() {
    static const uint32_t k = []() -> uint32_t {
        const char* e = std::getenv("GGML_KFD_LM_HEAD_TOPK");
        if (!e || !e[0]) return 512u;
        const int v = std::atoi(e);
        if (v < 64) return 64u;
        if (v > 1536) return 1536u;
        return static_cast<uint32_t>(v);
    }();
    return k;
}
static inline bool w12_mvq_type_ok(ggml_type t, uint32_t k, uint32_t n, bool for_swiglu = false) {
    switch (t) {
        case GGML_TYPE_Q4_K:
            return (k & 255u) == 0u && (static_cast<uint64_t>(k >> 8) * 144ULL) <= 0x7fffffffULL;
        case GGML_TYPE_Q5_K:
            return !for_swiglu && (k & 255u) == 0u && (static_cast<uint64_t>(k >> 8) * 176ULL) <= 0x7fffffffULL;
        case GGML_TYPE_Q6_K:
            return !for_swiglu && (k & 255u) == 0u && (static_cast<uint64_t>(k >> 8) * 210ULL) <= 0x7fffffffULL;
        case GGML_TYPE_Q8_0:
            return for_swiglu && (n > 4096u || k < 1024u) && (k & 31u) == 0u && (static_cast<uint64_t>(k >> 5) * 34ULL) <= 0x7fffffffULL;
        default:
            return false;
    }
}
static inline bool w12_mvq_use_sk(ggml_type t, uint32_t n, uint32_t k) {
    if (t == GGML_TYPE_Q8_0) return false;
    return (k >= 4096u && n < 2048u) || (k >= 2048u && n <= 512u);
}
static inline const char* w12_mvq_kernel_name(ggml_type t, bool use_sk) {
    if (use_sk) {
        switch (t) {
            case GGML_TYPE_Q4_K: return "k_mvq_sk_q4_k";
            case GGML_TYPE_Q5_K: return "k_mvq_sk_q5_k";
            case GGML_TYPE_Q6_K: return "k_mvq_sk_q6_k";
            default: return nullptr;
        }
    }
    switch (t) {
        case GGML_TYPE_Q4_K: return "k_mvq_mv1_q4_k";
        case GGML_TYPE_Q5_K: return "k_mvq_mv1_q5_k";
        case GGML_TYPE_Q6_K: return "k_mvq_mv1_q6_k";
        default: return nullptr;
    }
}
static inline const char* w12_mvq_swiglu_kernel_name(ggml_type t, bool use_sk) {
    if (use_sk) {
        switch (t) {
            case GGML_TYPE_Q4_K: return "k_mvq_sk_swiglu_q4_k";
            default: return nullptr;
        }
    }
    switch (t) {
        case GGML_TYPE_Q4_K: return "k_mvq_sk_swiglu_q4_k";
        case GGML_TYPE_Q8_0: return "k_mv_sk_swiglu_q8_0";
        default: return nullptr;
    }
}
static inline bool kfd_mall_pin_enabled() {
    static const bool enabled = (std::getenv("GGML_KFD_NO_MALL_PIN") == nullptr);
    return enabled;
}
static inline bool kfd_kv_mall_pin_enabled() {
    static const bool enabled = (std::getenv("GGML_KFD_NO_KV_MALL_PIN") == nullptr);
    return enabled;
}
static inline size_t kfd_mall_budget_cap() {
    static const size_t cap = []() -> size_t {
        if (const char* e = std::getenv("GGML_KFD_MALL_BUDGET_MB")) {
            long mb = std::strtol(e, nullptr, 10);
            if (mb >= 0 && mb <= 32) return static_cast<size_t>(mb) << 20;
        }
        return 20ULL << 20; // Calibrated for true aux=4 (dlc) MALL no-allocate on 32 MiB Strix Halo MALL
    }();
    return cap;
}
static inline size_t kfd_gdn_ceiling_cap(size_t mall_cap) {
    static const long env_mb = []() -> long {
        if (const char* e = std::getenv("GGML_KFD_GDN_CEILING_MB")) {
            long mb = std::strtol(e, nullptr, 10);
            if (mb >= 0 && mb <= 32) return mb;
        }
        return -1;
    }();
    if (env_mb >= 0) return static_cast<size_t>(env_mb) << 20;
    return mall_cap; // Keep gdn_ceiling <= mall_cap (20 MiB default) so GDN never starves Tier-2/3 or thrashes 32 MiB MALL
}
static inline const void* kfd_root_data(const ggml_tensor* t) {
    for (int d_ = 0; d_ < 8 && t && t->view_src; ++d_) t = t->view_src;
    return t ? t->data : nullptr;
}
static inline bool kfd_is_mall_pinned(const void* wptr) {
    return wptr && !g_mall_pinned_ptrs.empty() &&
           std::binary_search(g_mall_pinned_ptrs.begin(), g_mall_pinned_ptrs.end(), wptr);
}
static inline bool kfd_kv_use_slc(const ggml_tensor* k, uint64_t layer_kv_b, uint32_t row_tiles) {
    if (!kfd_nt_enabled()) return false;
    if (kfd_kv_mall_pin_enabled()) {
        if (g_kv_all_fit || kfd_is_mall_pinned(kfd_root_data(k))) return false;
        return (row_tiles == 1u) || (layer_kv_b > (24ULL << 20));
    }
    return (g_kv_active_bytes > (24ULL << 20)) && (row_tiles == 1u || layer_kv_b > (24ULL << 20));
}
static inline bool kfd_gdn_use_nt(const void* state_ptr) {
    return kfd_nt_enabled() && g_nt_gdn_large && !kfd_is_mall_pinned(state_ptr);
}
static inline bool kfd_use_nt_for(size_t wbytes, const void* wptr = nullptr) {
    if (!kfd_nt_enabled() || !g_nt_graph_large || wbytes < (32ULL << 10)) return false;
    if (kfd_is_mall_pinned(wptr)) return false;
    return true;
}
static inline bool kfd_use_slc_m4(size_t wbytes, const void* wptr = nullptr) {
    if (!kfd_nt_enabled()) return false;
    if (wbytes > (32ULL << 20)) return true;
    if ((g_nt_graph_large || g_nt_m8_graph_large) && wbytes >= (32ULL << 10) && !kfd_is_mall_pinned(wptr)) {
        return true;
    }
    return false;
}

static inline bool mv_kernel_has_rt_slc(ggml_type t, bool use_sk) {
    (void)t; (void)use_sk;
    return true;
}
static inline const char* mv_kernel_name(ggml_type t, bool use_sk) {
    if (t == GGML_TYPE_F32) return "k_mv_sk_f32";
    if (t == GGML_TYPE_F16 || t == GGML_TYPE_BF16) return "k_mv_sk_fp16";
    if (t == GGML_TYPE_Q4_0) return "k_mv_sk_q4_0";
    if (t == GGML_TYPE_Q5_1) return "k_mv_sk_q5_1";
    if (use_sk) {
        switch (t) {
            case GGML_TYPE_MXFP4:  return "k_mv_sk_mxfp4";
            default: return nullptr;
        }
    }
    switch (t) {
        case GGML_TYPE_Q8_0:    return "k_mv1_q8_0";
        case GGML_TYPE_MXFP4:   return "k_mv1_mxfp4";
        default: return nullptr;
    }
}


bool launch_args_impl(KfdRuntime& runtime, const char* name, bool is_static,
                      uint32_t gx, uint32_t gy, uint32_t gz,
                      uint32_t bx, uint32_t by, uint32_t bz,
                      const ArgBuf& args);
inline bool launch_args_static(KfdRuntime& runtime, const char* static_name,
                               uint32_t gx, uint32_t gy, uint32_t gz,
                               uint32_t bx, uint32_t by, uint32_t bz,
                               const ArgBuf& args) {
    return launch_args_impl(runtime, static_name, true, gx, gy, gz, bx, by, bz, args);
}
// Forbid mutable char* / stack char[] buffers (find_kernel_static caches by pointer address).
inline bool launch_args_static(KfdRuntime&, char*,
                               uint32_t, uint32_t, uint32_t,
                               uint32_t, uint32_t, uint32_t,
                               const ArgBuf&) = delete;

inline bool launch_args(KfdRuntime& runtime, const char* name,
                        uint32_t gx, uint32_t gy, uint32_t gz,
                        uint32_t bx, uint32_t by, uint32_t bz,
                        const ArgBuf& args) {
    return launch_args_impl(runtime, name, false, gx, gy, gz, bx, by, bz, args);
}

static inline bool launch_w13e_q8_mv1(KfdRuntime& runtime, uint32_t n, uint32_t k,
                                      bool use_nt, const ArgBuf& fargs, bool use_soa = false) {
    ArgBuf sargs = fargs;
    sargs.u32((use_nt ? 1u : 0u) | (use_soa ? 2u : 0u));
    if ((k <= 1024u && n >= 1024u) || (k <= 3072u && n >= 512u && n <= 1536u)) {
        return launch_args_static(runtime, "k_mv1_q8_0",
            (n + 3u) / 4u, 1, 1, 128, 1, 1, sargs);
    }
    if (k <= 1024u) {
        return launch_args_static(runtime, "k_mv_sk2_2l_q8_0",
            (n + 1u) / 2u, 1, 1, 128, 1, 1, sargs);
    }
    if (k <= 1792u || n < 512u || (k > 3584u && n < 10240u)) {
        return launch_args_static(runtime, "k_mv_sk_2l_q8_0",
            n, 1, 1, 128, 1, 1, sargs);
    }
    if (k <= 3072u) {
        return launch_args_static(runtime, "k_mv_sk6_2l_q8_0",
            n, 1, 1, 192, 1, 1, sargs);
    }
    return launch_args_static(runtime, "k_mv_sk8_2l_q8_0",
        n, 1, 1, 256, 1, 1, sargs);
}

static inline bool launch_w14d_mv1(KfdRuntime& runtime, ggml_type atype, uint32_t n, uint32_t k,
                                   bool use_nt, const ArgBuf& fargs) {
    ArgBuf sargs = fargs;
    sargs.u32(use_nt ? 1u : 0u);
    const W14dTypeInfo ti = w14d_type_info(atype);
    if (ti.sfx && ti.has_m1) {
        const uint32_t nblocks = k >> ti.k_shift;
        const uint32_t nsteps4 = nblocks >> (ti.step_shift + 2u);
        const uint32_t r_wg    = ti.m1_rows * 4u;
        const uint32_t gx_r    = (n + r_wg - 1u) / r_wg;
        char kname[64];
        if (gx_r < 160u && (nsteps4 >= 1u || (n < 512u && nblocks >= 4u))) {
            std::snprintf(kname, sizeof(kname), "k_mv_sk_%s", ti.sfx);
            return launch_args(runtime, kname, n, 1, 1, 128, 1, 1, sargs);
        }
        std::snprintf(kname, sizeof(kname), "k_mv1_r%u_%s", ti.m1_rows, ti.sfx);
        return launch_args(runtime, kname, gx_r, 1, 1, 128, 1, 1, sargs);
    }
    sargs.u32(static_cast<uint32_t>(kv_type_id(atype)));
    return launch_args_static(runtime, "k_mv1_allquant", (n + 3u) / 4u, 1, 1, 128, 1, 1, sargs);
}

static inline bool launch_w14d_mm(KfdRuntime& runtime, const ggml_tensor* a, const ggml_tensor* b,
                                  const ggml_tensor* dst, const void* add_ptr, uint32_t add_sm,
                                  uint32_t n, uint32_t m, uint32_t k,
                                  uint32_t batch2, uint32_t r2, uint32_t r3, uint32_t bz,
                                  bool use_soa = false) {
    const W14dTypeInfo ti = w14d_type_info(a->type);
    ArgBuf args;
    args.ptr(a->data); args.ptr(b->data); args.ptr(dst->data); args.ptr(add_ptr);
    args.u32(n); args.u32(m); args.u32(k);
    args.u32(batch2); args.u32(r2); args.u32(r3);
    args.u64(a->nb[1]); args.u64(a->nb[2]); args.u64(a->nb[3]);
    args.u64(b->nb[1]); args.u64(b->nb[2]); args.u64(b->nb[3]);
    args.u64(dst->nb[0]); args.u64(dst->nb[1]); args.u64(dst->nb[2]); args.u64(dst->nb[3]);
    args.u32(add_sm);
    char kname[64];
    const uint32_t gy_m = (m + 3u) / 4u;
    const uint32_t r_wg = ti.m4_rows * 4u;
    const uint32_t gx_r = (n + r_wg - 1u) / r_wg;
    const size_t wb_m4 = static_cast<size_t>(n) * a->nb[1];
    // one read of the weights for 8 tokens, cached only if another group of 8 reads them again
    if (m >= kfd_qk_m8_from() && ((a->type == GGML_TYPE_Q5_K && k % 1024u == 0u) ||
                                  (a->type == GGML_TYPE_Q6_K && k == 256u && a->nb[1] <= 65536u && (!use_soa || n % 16u == 0u)))) {
        const uint32_t gy8 = (m + 7u) / 8u;
        const bool slc8 = !(gy8 > 1u && wb_m4 <= (24ULL << 20)) && kfd_use_slc_m4(wb_m4, a->data);
        args.u32((slc8 ? 1u : 0u) | (use_soa ? 2u : 0u));
        return a->type == GGML_TYPE_Q5_K ? launch_args(runtime, "k_mm_lds_q5_k_m8", (n + 7u) / 8u, gy8, bz, 128, 1, 1, args)
                                         : launch_args(runtime, "k_mm_sb1_q6_k_m8", (n + 63u) / 64u, gy8, bz, 128, 1, 1, args);
    }
    const bool slc = !(gy_m > 1u && wb_m4 <= (24ULL << 20)) && kfd_use_slc_m4(wb_m4, a->data);
    args.u32((slc ? 1u : 0u) | (use_soa ? 2u : 0u));
    // output matrix, too large for the cache: one read for 8 tokens
    if (a->type == GGML_TYPE_Q6_K && k % 1024u == 0u && wb_m4 > (24ULL << 20) && kfd_out_m8()) {
        return launch_args(runtime, "k_mm_lds_q6_k_m8", (n + 7u) / 8u, (m + 7u) / 8u, bz, 128, 1, 1, args);
    }
    std::snprintf(kname, sizeof(kname), "k_mm_r%u_%s_m4", ti.m4_rows, ti.sfx);
    return launch_args(runtime, kname, gx_r, gy_m, bz, 128, 1, 1, args);
}


inline uint32_t grid_for(uint64_t total, uint32_t block) {
    if (total == 0) return 0;
    return static_cast<uint32_t>((total + block - 1) / block);
}
bool launch_copy(KfdRuntime& runtime, const void* src, void* dst, uint32_t n, const char* unused = nullptr);
bool launch_fill_f32(KfdRuntime& runtime, void* dst, float value, uint32_t n);
inline bool aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}
struct ConvTransposeOpArgs {
    const void* p0 = nullptr; const void* p1 = nullptr; void* dst = nullptr;
    uint32_t mode = 0, ktype = 0;
    uint32_t d[10] = {};
    int32_t s0 = 0, pad0 = 0;
    uint64_t a_nb[4] = {}, b_nb[4] = {}, d_nb[4] = {};
};
struct Im2colOpArgs {
    const void* src = nullptr; void* dst = nullptr;
    uint32_t mode = 0, stype = 0, dtype = 0, flags = 0;
    uint32_t KW = 0, KH = 0, KD = 0, IC = 0, IW = 0, IH = 0, ID = 0, OW = 0, OH = 0, OD = 0;
    int32_t s0 = 0, s1 = 0, s2 = 0, p0 = 0, p1 = 0, p2 = 0, d0 = 0, d1 = 0, d2 = 0;
    uint32_t p_a = 0, p_b = 0, p_c = 0, p_d = 0;
    uint64_t s_nb[4] = {}, d_nb[4] = {};
};
struct ConvNdOpArgs {
    const void* kernel = nullptr; const void* src = nullptr; void* dst = nullptr;
    uint32_t mode = 0, ktype = 0, kw = 0, kh = 0, kd = 0, cin = 0, cout = 0, iw = 0, ih = 0, id = 0;
    int32_t s0 = 0, s1 = 0, s2 = 0, p0 = 0, p1 = 0, p2 = 0, d0 = 0, d1 = 0, d2 = 0;
    uint32_t ne[4] = {};
    uint64_t k_nb[4] = {}, s_nb[4] = {}, d_nb[4] = {};
};
struct PoolOpArgs {
    const void* src = nullptr; const void* fwd = nullptr; void* dst = nullptr;
    uint32_t mode = 0, stype = 0, pool_op = 0, IW = 0, IH = 0, OW = 0, OH = 0, n2 = 0, n3 = 0, rows = 0;
    int32_t k0 = 0, k1 = 0, s0 = 0, s1 = 0, p0 = 0, p1 = 0;
    uint64_t s_nb[4] = {}, d_nb[3] = {};
};
struct PackBLayout {
    uint32_t k_pad;
    uint64_t d_nb1, d_nb2, d_nb3, pbytes;
};

static inline PackBLayout kfd_compute_pack_b_layout(uint32_t m, uint32_t k, uint32_t batch2, uint32_t batch3) {
    const uint32_t k_pad = ((k + 63u) & ~63u);
    uint32_t k_stride = (k_pad + 127u) & ~127u;
    if ((k_stride & 128u) == 0u) {
        k_stride += 128u;
    }
    const uint64_t d_nb1 = static_cast<uint64_t>(k_stride) * 2u;
    const uint64_t d_nb2 = d_nb1 * m;
    const uint64_t d_nb3 = d_nb2 * batch2;
    return {k_pad, d_nb1, d_nb2, d_nb3, d_nb3 * batch3};
}

struct FaGateOpt {
    const ggml_tensor* gate;
    const ggml_tensor* out;
    uint32_t umode; // 0=sigmoid, 1=silu
    bool applied;
    uint64_t g_nb1, g_nb2, g_nb3;
    uint64_t d_nb1, d_nb2, d_nb3;
};

struct FaSparseOpt {
    const ggml_tensor* top_k = nullptr;
    const ggml_tensor* base_mask = nullptr;
};

struct MmDstOpt {
    void* data = nullptr;
    uint64_t nb1 = 0u;
    uint32_t act_op = 0u; // 0=none, 1=relu2, 5=softcap-16 relu2
    const void* conv_coef = nullptr;
    void* conv_raw = nullptr;
    uint64_t conv_coef_nb1 = 0u;
    uint64_t conv_raw_nb1 = 0u;
    uint32_t conv_c_off = 0u;
    uint32_t conv_nr = 0u;
    void* conv_orig_dst = nullptr;
    uint64_t conv_orig_nb1 = 0u;
};

struct Dsv4HcOpArgs {
    const void* p0 = nullptr; const void* p1 = nullptr; const void* p2 = nullptr; const void* p3 = nullptr;
    void* dst = nullptr;
    uint32_t type = 0, n_embd = 0, hc = 0, n_tokens = 0, bx = 0, flag = 0;
    float f0 = 0.0f, f1 = 0.0f;
    uint64_t nb[13] = {};
    uint32_t op = 0;
};
struct TopkOpArgs {
    const void* p[5] = {};
    void* dst = nullptr;
    uint32_t a[18] = {};
    uint64_t nb[20] = {};
    uint32_t op = 0;
};
struct HcPostOpArgs {
    const void* x = nullptr;
    const void* gx = nullptr;
    const void* shexp = nullptr;
    const void* moe = nullptr;
    const void* residual = nullptr;
    const void* post_in = nullptr;
    const void* rms_w = nullptr;
    const void* w_down = nullptr;
    void* h_dst = nullptr;
    void* norm_dst = nullptr;
    void* aux_dst = nullptr;
    void* silu_dst = nullptr;
    uint32_t mode = 0, n_embd = 0, nt = 0, n_out = 0, silu_n = 0, kfd_slc = 0;
    float p_sc = 0.0f, p_bias = 0.0f, eps = 0.0f, d_sc = 0.0f, d_bias = 0.0f;
    uint64_t x_nb1 = 0, sh_nb1 = 0, mo_nb1 = 0;
    uint64_t r_nb1 = 0, r_nb2 = 0, p_nb0 = 0, p_nb1 = 0;
    uint64_t d_nb1 = 0, d_nb2 = 0, w_nb1 = 0, n_nb1 = 0, n_nb2 = 0;
    uint64_t wd_nb1 = 0, aux_nb1 = 0, silu_nb1 = 0;
};

struct DecodeFusedOpArgs {
    const void* p[8] = {};
    void* d[3] = {};
    uint32_t op = 0;
    uint32_t u[9] = {};
    float f[3] = {};
    uint64_t s[13] = {};
};

struct TboLayoutOpArgs {
    const void* p0 = nullptr;
    const void* p1 = nullptr;
    const void* p2 = nullptr;
    void* dst = nullptr;
    uint32_t a[12] = {};
    uint64_t s[12] = {};
    float f0 = 0.0f, f1 = 0.0f;
    uint32_t opcode = 0;
};

struct TboMathOpArgs {
    void* p0 = nullptr;
    const void* p1 = nullptr;
    void* p2 = nullptr;
    void* p3 = nullptr;
    const void* p4 = nullptr;
    uint32_t u[8] = {};
    uint64_t s[12] = {};
    float f0 = 0.0f;
    uint32_t opcode = 0;
};

struct RmsNormMulArgs {
    const void* src = nullptr;
    const void* w = nullptr;
    const void* aux = nullptr;
    void* aux_dst = nullptr;
    void* dst = nullptr;
    uint32_t ne0 = 0, ne1 = 0, ne2 = 0, ne3 = 0;
    uint64_t nb1 = 0, nb2 = 0, nb3 = 0;
    uint64_t w_nb1 = 0, w_nb2 = 0, w_nb3 = 0;
    uint64_t a_nb1 = 0, a_nb2 = 0, a_nb3 = 0;
    uint64_t h_nb1 = 0, h_nb2 = 0, h_nb3 = 0;
    uint64_t d_nb1 = 0, d_nb2 = 0, d_nb3 = 0;
    float eps = 0.0f, inv_ne0 = 0.0f, scale_mult = 1.0f, bias = 0.0f;
    uint32_t m_ne1 = 0, sh_ne1 = 0, m_ne2 = 0, sh_ne2 = 0;
    uint32_t flags = 0, mode = 0, kfd_slc = 0;
};


// Cross-TU declarations
bool supports_op(const ggml_tensor* op);
bool launch_unary_generic(KfdRuntime& runtime, const ggml_tensor* node, uint32_t opcode, float p0, float p1, float p2, float p3);
bool launch_unary_contig(KfdRuntime& runtime, const ggml_tensor* node, uint32_t opcode, float p0, float p1, float p2, float p3);
bool dispatch_conv2d_wmma_direct(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* ker, const ggml_tensor* inp, const ggml_tensor* dst, int32_t p0, int32_t p1);
bool dispatch_conv3d_wmma_direct(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* ker, const ggml_tensor* inp, const ggml_tensor* dst, uint32_t IC, uint32_t OC, uint32_t ow, uint32_t oh, uint32_t od, uint32_t nbatch, int32_t p0, int32_t p1, int32_t p2);
bool launch_conv_transpose_op(KfdRuntime& rt, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, const ConvTransposeOpArgs& o);
bool launch_im2col_op(KfdRuntime& rt, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, const Im2colOpArgs& o);
bool launch_conv_nd_op(KfdRuntime& rt, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, const ConvNdOpArgs& o);
bool launch_pool_op(KfdRuntime& rt, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, const PoolOpArgs& o);
bool launch_w12_pack_b_pad(KfdRuntime& runtime, const void* src_ptr, ggml_type src_type, void* dst_ptr, bool dst_bf16, uint32_t m, uint32_t k, uint32_t k_pad, uint32_t batch2, uint32_t batch3, uint64_t s_nb1, uint64_t s_nb2, uint64_t s_nb3, uint64_t d_nb1, uint64_t d_nb2, uint64_t d_nb3, uint64_t pbytes, uint32_t extra_flags = 0u);
int kfd_pick_pack_victim(KfdRegistry* registry, int exclude_slot, int exclude_slot2 = -1);
bool kfd_will_use_wmma_pack_b(const ggml_tensor* mm, bool* out_need_bf16);
int kfd_alloc_prepack_slot(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* b_cons, bool is_bf16, int exclude_slot, uint32_t pin_uses, PackBLayout* out_lay, void** out_ptr, int exclude_slot2 = -1);
void kfd_invalidate_prepack_slot(KfdRegistry* registry, int slot);
void* w9a_ensure_moe_tasks(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* ids);
bool w12_launch_moe_group(KfdRuntime& runtime, const ggml_tensor* ids, uint8_t* p_meta, uint8_t* p_pairs, uint8_t* p_tokpos, uint8_t* p_desc, uint32_t n_experts, uint32_t n_slots, uint32_t n_tokens, uint32_t tile_bn);
bool w12_launch_moe_pack_b(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* b, uint8_t* p_pairs, uint8_t* p_tokpos, uint8_t* p_meta, uint8_t* p_bpad, uint32_t n_tokens, uint32_t n_slots, uint32_t k, uint32_t k_pad, uint64_t d_nb1, uint64_t bpad_sz, bool moe_bf16);
bool moe_dispatch_mul_mat_id(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* as, const ggml_tensor* b, const ggml_tensor* ids, const ggml_tensor* sa, const ggml_tensor* out, uint32_t sa_mode, bool moe_allow_wmma, bool* handled, uint32_t act_op = 0u, bool out_sorted_f16 = false);
bool dispatch_fast_mv_mm(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* mm, const ggml_tensor* dst, const ggml_tensor* add_other, bool src0_readonly, bool* handled, bool allow_m4_16 = false);
bool kfd_vocab_trim_enabled() noexcept;
uint64_t kfd_vocab_trim_gen() noexcept;
bool kfd_vocab_trim_sync_gpu(KfdRuntime& rt, KfdRegistry* reg, const void* w_ptr,
                             const uint32_t** out_ids, uint32_t* out_n);
bool kfd_vocab_trim_resync_if_dirty(KfdRuntime& rt, KfdRegistry* reg);
kfd_tree_ctx::KfdTreeState& kfd_tree_state() noexcept;
uint64_t kfd_tree_gen() noexcept;
void kfd_tree_set_registry(KfdRegistry* reg) noexcept;
const void* kfd_tree_rope_pos_ptr(KfdRegistry* reg, const ggml_tensor* pos, uint32_t B);
bool kfd_tree_apply_mask_patch(KfdRuntime& rt, KfdRegistry* reg, const ggml_tensor* mask,
                               uint32_t n_q, uint32_t n_cols, const void** out_ptr);
bool kfd_tree_dispatch_gdn_verify(KfdRuntime& rt, KfdRegistry* reg,
                                  const ggml_tensor* q, const ggml_tensor* k, const ggml_tensor* v,
                                  const ggml_tensor* g, const ggml_tensor* beta, const ggml_tensor* state,
                                  void* dst, void* state_out,
                                  uint32_t H, uint32_t B, uint32_t ns,
                                  uint32_t neq1, uint32_t nek1, uint32_t rq3, uint32_t rk3,
                                  float q_eps, float q_sc, float k_eps, float k_sc,
                                  const void* tail_lo = nullptr, const void* tail_hi = nullptr);
bool kfd_tree_try_capture_gdn_cpy(KfdRegistry* reg, const ggml_tensor* src0, const ggml_tensor* dst);
void kfd_tree_record_kv(KfdRegistry* reg, const ggml_tensor* sr, uint32_t B);
bool kfd_tree_dispatch_conv_verify(KfdRuntime& rt, KfdRegistry* reg,
                                   const ggml_tensor* si, const ggml_tensor* qv, const ggml_tensor* cf,
                                   const ggml_tensor* fuse_out2, const ggml_tensor* fuse_out,
                                   uint32_t nr, uint32_t B, uint32_t ns, uint64_t sd_nb2,
                                   bool apply_silu = true, bool cat_mode = false);

bool dispatch_mul_mat_op(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* node, bool src0_readonly, bool dual_pack_b, const MmDstOpt* dst_opt = nullptr);
bool dispatch_mul_mat_id_op(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* node, bool skip_moe_zero_neg);
bool launch_fa_reduce(KfdRuntime& runtime, void* scratch, const ggml_tensor* sinks, const ggml_tensor* node, FaGateOpt* fa_gate, uint32_t dv_fa, uint32_t n_q, uint32_t n_h, uint32_t n_batch, uint32_t split, uint64_t rows_total, bool vbatch_d = false);
bool launch_fa_pack_q_f16_d256(KfdRuntime& runtime, const void* q_data, void* q_f16_ptr, uint32_t dk_fa, uint32_t q_dpad, uint32_t n_q, uint32_t n_h, uint32_t k_h, uint32_t n_batch, uint64_t q_nb1, uint64_t q_nb2, uint64_t q_nb3, uint64_t total_g8);
bool launch_dsv4_hc_op(KfdRuntime& rt, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, const Dsv4HcOpArgs& o);
bool launch_topk_op(KfdRuntime& rt, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, const TopkOpArgs& c);
bool launch_ssm_conv_op(KfdRuntime& rt, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, const void* src, const void* coef, void* dst, uint32_t type, uint32_t nc, uint32_t nr, uint32_t nt, uint32_t ns, uint64_t s_nb0, uint64_t s_nb1, uint64_t s_nb2, uint64_t c_nb0, uint64_t c_nb1, uint64_t d_nb0, uint64_t d_nb1, uint64_t d_nb2, uint32_t mode);
bool launch_recurrent_op(KfdRuntime& rt, uint32_t gx, uint32_t bx, const void* p0, const void* p1, const void* p2, const void* p3, const void* p4, const void* p5, const void* state_in, void* dst, uint32_t S, uint32_t H, uint32_t T, uint32_t ns, uint32_t tseq, float scale, uint32_t op, uint32_t mode);
bool launch_gdn_unified(KfdRuntime& rt, uint32_t gx, uint32_t bx, const ggml_tensor* q, const ggml_tensor* k, const ggml_tensor* v, const ggml_tensor* g, const ggml_tensor* beta, const ggml_tensor* state, const ggml_tensor* pk, const ggml_tensor* pv, const ggml_tensor* pgb, const ggml_tensor* nrep, void* dst, void* state_dst, uint32_t qkv_type, uint32_t S, uint32_t H, uint32_t nt, uint32_t ns, uint32_t K, uint32_t kda, uint32_t neq1, uint32_t nek1, uint32_t rq3, uint32_t rk3, int32_t n_pend, uint32_t keep, uint32_t has_replay, float q_eps, float q_sc, float k_eps, float k_sc, uint32_t kfd_slc, uint32_t fast_mode, int qid = 0);
bool launch_gdn_wmma_c64(KfdRuntime& rt, KfdRegistry* registry, const ggml_tensor* q, const ggml_tensor* k, const ggml_tensor* v, const ggml_tensor* g, const ggml_tensor* beta, const ggml_tensor* state, void* dst, void* state_dst, uint32_t H, uint32_t nt, uint32_t ns, uint32_t neq1, uint32_t nek1, uint32_t rq3, uint32_t rk3, float q_eps, float q_sc, float k_eps, float k_sc, uint32_t kfd_slc, uint32_t fast_mode, int qid = 0);
bool kfd_gdn_tree_wy_verify(KfdRuntime& rt,
                            const void* q, const void* k, const void* v,
                            const void* g, const void* beta, const void* state_in,
                            const int32_t* parent, const uint64_t* anc_mask,
                            void* dst, void* u_out, void* k_norm_out, void* g_out,
                            uint64_t state_seq_stride_floats,
                            uint64_t q_nb1, uint64_t q_nb2, uint64_t q_nb3,
                            uint64_t k_nb1, uint64_t k_nb2, uint64_t k_nb3,
                            uint64_t v_nb1, uint64_t v_nb2, uint64_t v_nb3,
                            uint64_t g_nb1, uint64_t g_nb2, uint64_t g_nb3,
                            uint64_t b_nb1, uint64_t b_nb2, uint64_t b_nb3,
                            uint32_t H, uint32_t B, uint32_t ns,
                            uint32_t neq1, uint32_t nek1, uint32_t rq3, uint32_t rk3,
                            float q_eps, float q_sc, float k_eps, float k_sc,
                            uint32_t flags = 0u, int qid = 0);
bool kfd_gdn_tree_commit(KfdRuntime& rt,
                         const void* state_in, void* state_out,
                         const void* u_buf, const void* k_norm_buf, const void* g_buf,
                         const int32_t* path_ids,
                         uint64_t state_seq_stride_floats,
                         uint32_t H, uint32_t B, uint32_t ns, uint32_t nek1,
                         uint32_t path_len, uint32_t flags = 0u, int qid = 0);
bool launch_hc_post_op(KfdRuntime& rt, uint32_t gx, uint32_t gy, uint32_t bx, const HcPostOpArgs& h, bool is_static = false, int kern_override = -1, KfdAllocation* ts_alloc = nullptr);
bool launch_decode_fused_op(KfdRuntime& rt, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, const DecodeFusedOpArgs& o);
bool launch_tbo_layout_op(KfdRuntime& rt, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, const TboLayoutOpArgs& o, bool is_static = false);
bool launch_tbo_math_op(KfdRuntime& rt, uint32_t gx, uint32_t bx, const TboMathOpArgs& o);
bool launch_rms_norm_mul_v4(KfdRuntime& rt, uint32_t gx, const RmsNormMulArgs& r, bool is_static = false);
bool dispatch_fa_back_op(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* node);
bool dispatch_fa_ext_op(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* node, FaGateOpt* fa_gate, const FaSparseOpt* fa_sparse = nullptr);
bool dispatch_top_k_op(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* node);
bool dispatch_ssm_gdn_op(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* node);
bool dispatch_top_k_mask_op(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* node);
bool dispatch_op(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* node, bool src0_readonly = false, FaGateOpt* fa_gate = nullptr, bool dual_pack_b = false, bool skip_moe_zero_neg = false, const FaSparseOpt* fa_sparse = nullptr, const MmDstOpt* mm_dst = nullptr);
ggml_status backend_graph_compute(ggml_backend_t backend, ggml_cgraph* cgraph);

} // namespace kfd_backend
