#pragma once

#include "kfd_hw_profile.h"
#include "kfd_layout.h"
#include "kfd_model_spec.h"
#include "kfd_planner.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

struct ggml_backend;
struct ggml_backend_graph_optimize_params;
struct ggml_cgraph;
struct ggml_tensor;

namespace kfd_v2 {

struct KfdV2BridgeState {
    KfdHwProfile hw = KfdHwProfile::strix_halo_default();
    KfdLayoutRegistry layouts;
    std::atomic<uint64_t> last_model_key{0};
    std::atomic<uint64_t> optimize_calls{0};
    std::atomic<uint64_t> dispatched_ops{0};
    std::string loaded_overlay_hsaco;
    std::string loaded_winners_path;
    GraphPlanSummary last_summary{};
};

KfdV2BridgeState& bridge_state();

// Maps ggml_type numeric id -> kfd-v2 quant_fmt name ("" if unsupported by core decoders).
const char* ggml_type_to_v2_fmt(int ggml_type_id) noexcept;

// Computes upload-time allocation size for KFD_REPACK buffer type (is_host=false).
size_t repack_get_alloc_size(const ggml_tensor* tensor);

// Runs ResidencyPlanner + KfdModelSpec once per unique graph shape inside graph_optimize.
// Zero cost during PM4 replay. Optional env flags:
//   GGML_KFD_V2_LOG=1     -> print residency plan, 4 KB hazards, and model_key
//   GGML_KFD_V2_COMPILE=1 -> compile/load <model_key>.hsaco via kernels/model_compiler.py
void bridge_optimize_graph(ggml_backend* backend,
                           ggml_cgraph* cgraph,
                           ggml_backend_graph_optimize_params* params);

// Invalidates and safely drains/releases repack shadow allocations overlapping [lo, hi)
// (or all shadows for runtime_ptr when using bridge_clear_shadows). No-op fast path when
// no repack shadows exist.
// Returns true when at least one repack shadow entry was removed.
bool bridge_invalidate_shadow_range(void* runtime_ptr, uintptr_t lo, uintptr_t hi,
                                    std::atomic<uint64_t>* zip_epoch = nullptr);
void bridge_clear_shadows(void* runtime_ptr, std::atomic<uint64_t>* zip_epoch = nullptr);

// Fast O(1) live dispatch hook for M=1 GEMV (enabled when GGML_KFD_V2_DISPATCH=1).
// Returns true if the op was dispatched to a loaded ultra-specialized k2_gemv_* overlay kernel.
bool bridge_try_dispatch_gemv(void* runtime_ptr,
                              const ggml_tensor* W,
                              const ggml_tensor* X,
                              const ggml_tensor* Y,
                              const void* add_ptr = nullptr);

// Fast O(1) live dispatch hook for fused gate+up+SiLU (SwiGLU) GEMV (M=1).
bool bridge_try_dispatch_swiglu(void* runtime_ptr,
                                const ggml_tensor* Wg,
                                const ggml_tensor* Wu,
                                const ggml_tensor* X,
                                const ggml_tensor* Y);

// Fast O(1) live dispatch hooks for fused MoE M=1 (MUL_MAT_ID: gate+up+GLU & down+wsum).
bool bridge_try_dispatch_moe_glu_m1(void* runtime_ptr,
                                    const void* ag, const void* au,
                                    const void* x, void* y,
                                    const void* ids, const void* bg, const void* bu,
                                    int ggml_type_id,
                                    uint32_t N, uint32_t K, uint32_t n_slots, uint32_t x_ne1,
                                    uint32_t glu_op, float alpha, float limit,
                                    uint64_t ids_nb0, uint64_t ag_nb1, uint64_t ag_nb2,
                                    uint64_t au_nb2, uint64_t x_nb1,
                                    uint64_t y_nb0, uint64_t y_nb1,
                                    uint64_t bg_nb1, uint64_t bu_nb1);

bool bridge_try_dispatch_moe_down_m1(void* runtime_ptr,
                                     const void* as, const void* x,
                                     const void* probs, void* y,
                                     const void* ids, const void* bd, const void* sa,
                                     int ggml_type_id,
                                     uint32_t N, uint32_t K, uint32_t n_slots,
                                     uint32_t x_ne1, uint32_t sa_m,
                                     uint64_t ids_nb0, uint64_t as_nb1, uint64_t as_nb2,
                                     uint64_t x_nb1, uint64_t y_nb0,
                                     uint64_t bd_nb1, uint64_t sa_nb0, uint64_t sa_nb1);

// Fast O(1) live dispatch hook for kfd-v2 zero-LDS DPP RMSNorm+Mul (GGML_KFD_V2_ELEM=1).
bool bridge_try_dispatch_rms_norm(void* runtime_ptr,
                                  const void* x, const void* w, void* y,
                                  uint32_t cols, uint32_t rows,
                                  float eps, float inv_cols,
                                  uint64_t x_nb1, uint64_t y_nb1);

// Fast O(1) live dispatch hook for kfd-v2 multi-M batched GEMV (M in [2, 8], MTP/DFlash verify).
bool bridge_try_dispatch_mm(void* runtime_ptr,
                            const ggml_tensor* W,
                            const ggml_tensor* X,
                            const ggml_tensor* Y);

// Zero-external-tool in-process whole-graph autotuner (GGML_KFD_V2_AUTOTUNE=1).
// Sweeps {base, mall_pin, stream_cold} x {swiglu=0,1} directly on live M=1 decode
// graphs, caches the winner next to winners.tsv keyed by (hw_fp, model_key, hsaco),
// and permanently unlocks PM4 replay once settled (zero overhead after tuning).
bool bridge_autotune_probing() noexcept;
uint64_t bridge_autotune_gen() noexcept;
void bridge_autotune_begin_graph(void* runtime_ptr, const ggml_cgraph* cgraph);
void bridge_autotune_end_graph(bool graph_ok = true);

// Dynamic kfd-v2 prefill overlay dispatch & GPU-timestamp autotuning.
// Enabled when GGML_KFD_V2_PREFILL_HSACO points to a prefill_v2_overlay_*.hsaco
// built by kernels/prefill_scanner.py. Zero cost when unset; falls back cleanly
// to static kfd_kernels.hsaco whenever a shape is unaligned or not covered.
bool bridge_try_dispatch_wmma_dba64(void* runtime_ptr,
                                    void* ts_alloc_ptr,
                                    int ggml_type_id,
                                    bool is_bf16_eff,
                                    const void* a_ptr, const void* b_ptr, void* c_ptr,
                                    uint32_t n, uint32_t m, uint32_t k,
                                    uint32_t batch2, uint32_t r2, uint32_t r3, uint32_t n_tiles,
                                    uint64_t a_nb1, uint64_t a_nb2, uint64_t a_nb3,
                                    uint64_t b_nb1, uint64_t b_nb2, uint64_t b_nb3,
                                    uint64_t c_nb0, uint64_t c_nb1, uint64_t c_nb2, uint64_t c_nb3,
                                    const void* sa_ptr,
                                    uint32_t gx, uint32_t bz);

bool bridge_try_dispatch_hc_pre_pack(void* runtime_ptr,
                                     void* ts_alloc_ptr,
                                     int ggml_type_id,
                                     const void* w_up, const void* lo, const void* x_hc,
                                     void* dst, void* pad_bf16, void* pad_f16,
                                     uint32_t n_embd, uint32_t nt, float scale,
                                     uint64_t w_nb1, uint64_t lo_nb1, uint64_t x_nb1, uint64_t x_nb2,
                                     uint64_t d_nb1, uint64_t pad_bf16_nb1, uint64_t pad_f16_nb1);

bool bridge_try_dispatch_hc_post_pack(void* runtime_ptr,
                                      void* ts_alloc_ptr,
                                      const void* args_ptr, size_t args_sz,
                                      uint32_t mode, uint32_t n_embd, uint32_t nt,
                                      bool is_inplace);

bool bridge_try_dispatch_moe_glu_db64(void* runtime_ptr,
                                      void* ts_alloc_ptr,
                                      int ggml_type_id,
                                      const void* args_ptr, size_t args_sz,
                                      uint32_t gx, uint32_t n, uint32_t k, uint32_t tile_bn,
                                      const char* static_fallback_sym);

bool bridge_try_dispatch_moe_down_db64(void* runtime_ptr,
                                       int ggml_type_id,
                                       const void* args_ptr, size_t args_sz,
                                       uint32_t gx, uint32_t n, uint32_t k, uint32_t tile_bn);

} // namespace kfd_v2
