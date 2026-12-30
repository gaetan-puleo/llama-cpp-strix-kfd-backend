#include "../src/kfd_ir.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace kfd_v4;

static void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

int main() {
    IrGraph g;

    constexpr int64_t kSeq    = 256;
    constexpr int64_t kDim    = 2048;
    constexpr int64_t kInner  = 4096;
    constexpr int64_t kScores = 4096;

    // External inputs / weights / KV cache.
    const TensorId x_in    = g.add_tensor({kDim, kSeq, 1, 1}, DType::BF16, /*ext=*/true);
    const TensorId w_proj  = g.add_tensor({kDim, kDim, 1, 1}, DType::Q8_0, /*ext=*/true);
    const TensorId w_up    = g.add_tensor({kDim, kInner, 1, 1}, DType::MXFP4_CM64_E2, /*ext=*/true);
    const TensorId w_down  = g.add_tensor({kInner, kDim, 1, 1}, DType::MXFP4_CM64_E3, /*ext=*/true);
    const TensorId kv_ext  = g.add_tensor({128, 16, kSeq, 1}, DType::F16, /*ext=*/true);
    const TensorId idx_ids = g.add_tensor({64, kSeq, 1, 1}, DType::I32, /*ext=*/true);
    (void)idx_ids;

    // ---------------- Layer 0: HC Triple + GDP Conv/Norm + MoE + View Alias ----------------
    const TensorId hc_h1 = g.add_tensor({kDim, kSeq, 1, 1}, DType::F32, false, false, /*mall_pinned=*/true);
    const TensorId hc_h2 = g.add_tensor({kDim, kSeq, 1, 1}, DType::F32);  // single-consumer h_mid bridge
    const TensorId hc_w  = g.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
    g.add_op(OpKind::HcRead,  {x_in},  {hc_h1});
    g.add_op(OpKind::HcRead,  {hc_h1}, {hc_h2});
    g.add_op(OpKind::HcWrite, {hc_h2}, {hc_w});

    // Conv1d -> RecurrenceGdp -> Norm -> ConvGdnNorm
    const TensorId conv_out = g.add_tensor({kDim, kSeq, 1, 1}, DType::BF16);
    const TensorId gdp_out  = g.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
    const TensorId norm_out = g.add_tensor({kDim, kSeq, 1, 1}, DType::BF16);
    g.add_op(OpKind::Conv1d,        {hc_w},     {conv_out});
    g.add_op(OpKind::RecurrenceGdp, {conv_out}, {gdp_out});
    g.add_op(OpKind::Norm,          {gdp_out},  {norm_out});

    // View aliasing: view_alias is consumed later, so norm_out's lifetime must extend.
    const TensorId norm_view = g.add_view(norm_out, {kDim / 2, kSeq, 1, 1}, DType::BF16, /*offset=*/256);
    const TensorId view_use  = g.add_tensor({kDim / 2, kSeq, 1, 1}, DType::BF16);
    const OpId op_view_def   = g.add_op(OpKind::View, {norm_out}, {norm_view});
    (void)op_view_def;

    // MoE: MatMulId(up) -> UnaryAct -> MatMulId(down) -> MoeUpActDownGrp4
    const TensorId moe_up   = g.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
    const TensorId moe_act  = g.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
    const TensorId moe_down = g.add_tensor({kDim, kSeq, 1, 1}, DType::BF16);
    g.add_op(OpKind::MatMulId, {norm_out, w_up},   {moe_up},   kOpFlagMoeGrp4Ok);
    g.add_op(OpKind::UnaryAct, {moe_up},           {moe_act});
    g.add_op(OpKind::MatMulId, {moe_act, w_down},  {moe_down}, kOpFlagMoeGrp4Ok);

    // ---------------- Layer 1: HC Post/Norm/Pack + Indexer/TopK + SparseFA/Gate ----------------
    const TensorId hcp_out  = g.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
    const TensorId rms_out  = g.add_tensor({kDim, kSeq, 1, 1}, DType::BF16);
    const TensorId pack_out = g.add_tensor({kDim, kSeq, 1, 1}, DType::BF16);
    g.add_op(OpKind::HcPost,  {moe_down}, {hcp_out});
    g.add_op(OpKind::RmsNorm, {hcp_out},  {rms_out});
    g.add_op(OpKind::Concat,  {rms_out},  {pack_out});

    // Indexer -> TopK (elides full FP32 score matrix!)
    const TensorId score_mat = g.add_tensor({kScores, kSeq, 1, 1}, DType::F32);
    const TensorId topk_out  = g.add_tensor({64, kSeq, 1, 1}, DType::I32);
    g.add_op(OpKind::Indexer, {pack_out},  {score_mat});
    g.add_op(OpKind::TopK,    {score_mat}, {topk_out});

    // Multi-consumer edge case: this Indexer score tensor feeds TopK AND an external consumer,
    // so it must NOT be elided even though Indexer->TopK fuses into a region!
    const TensorId shared_scores = g.add_tensor({kScores, kSeq, 1, 1}, DType::F32);
    const TensorId shared_topk   = g.add_tensor({64, kSeq, 1, 1}, DType::I32);
    const TensorId shared_probe  = g.add_tensor({kScores, kSeq, 1, 1}, DType::F32);
    g.add_op(OpKind::Indexer,  {pack_out},      {shared_scores});
    g.add_op(OpKind::TopK,     {shared_scores}, {shared_topk});
    g.add_op(OpKind::UnaryAct, {shared_scores}, {shared_probe});

    // SparseFlashAttn -> Mul(gate) -> FlashAttnGate
    const TensorId sfa_out  = g.add_tensor({kDim, kSeq, 1, 1}, DType::BF16);
    const TensorId gate_out = g.add_tensor({kDim, kSeq, 1, 1}, DType::BF16);
    g.add_op(OpKind::SparseFlashAttn, {pack_out, kv_ext, topk_out}, {sfa_out});
    g.add_op(OpKind::Mul,             {sfa_out, shared_probe},      {gate_out});

    // Extra large tensor (> MALL budget) to exercise streaming DRAM/GTT spill cleanly.
    const TensorId large_stream = g.add_tensor({kDim, kSeq * 20, 1, 1}, DType::F32);
    g.add_op(OpKind::MatMul, {gate_out, w_proj}, {large_stream});

    // Late consumer of norm_view (extends norm_out's lifetime far past ConvGdnNorm!)
    const OpId op_view_use = g.add_op(OpKind::Add, {norm_view, gate_out}, {view_use});

    // Non-external output tensor pinned to the end of execution.
    const TensorId final_mid = g.add_tensor({kDim, kSeq, 1, 1}, DType::BF16,
                                            /*ext=*/false, /*is_output=*/true);
    g.add_op(OpKind::RmsNorm, {large_stream}, {final_mid});
    const OpId op_last = g.add_op(OpKind::Add, {view_use, norm_out}, {g.add_tensor({kDim, kSeq, 1, 1}, DType::BF16, /*ext=*/true)});

    // Run fusion + allocation passes.
    const size_t n_regions = g.fuse_regions(kDefaultAlignBytes);
    check(n_regions == 7, "expected 7 fused regions (6 distinct kinds, IndexerTopK x2)");
    check(g.count_regions(RegionKind::HcTripleQuad)     == 1, "missing HcTripleQuad region");
    check(g.count_regions(RegionKind::HcPostNormPack)   == 1, "missing HcPostNormPack region");
    check(g.count_regions(RegionKind::MoeUpActDownGrp4) == 1, "missing MoeUpActDownGrp4 region");
    check(g.count_regions(RegionKind::ConvGdnNorm)      == 1, "missing ConvGdnNorm region");
    check(g.count_regions(RegionKind::IndexerTopK)      == 2, "missing IndexerTopK regions");
    check(g.count_regions(RegionKind::FlashAttnGate)    == 1, "missing FlashAttnGate region");

    // Verify single-consumer bridges were elided while multi-consumer tensor stayed live.
    check(g.tensor(hc_h1).dead,        "hc_h1 single-consumer bridge should be elided");
    check(g.tensor(hc_h2).dead,        "hc_h2 single-consumer bridge should be elided");
    check(g.tensor(conv_out).dead,     "conv_out bridge should be elided");
    check(g.tensor(gdp_out).dead,      "gdp_out bridge should be elided");
    check(g.tensor(moe_up).dead,       "moe_up bridge should be elided");
    check(g.tensor(moe_act).dead,      "moe_act bridge should be elided");
    check(g.tensor(hcp_out).dead,      "hcp_out bridge should be elided");
    check(g.tensor(rms_out).dead,      "rms_out bridge should be elided");
    check(g.tensor(score_mat).dead,    "single-consumer score_mat should be elided");
    check(g.tensor(sfa_out).dead,      "sfa_out bridge should be elided");
    check(!g.tensor(shared_scores).dead, "multi-consumer shared_scores must NOT be elided");
    check(!g.tensor(norm_out).dead,      "view-aliased norm_out must NOT be elided");

    const AllocStats stats = g.allocate_buffers(kDefaultMallBudgetBytes, kDefaultAlignBytes);
    std::string err;
    check(g.verify_allocation(&err), err.c_str());

    // View lifetime extension & alias offset checks.
    check(g.tensor(norm_out).last_op >= op_view_use, "norm_out lifetime must cover norm_view use");
    check(g.tensor(norm_view).buffer_offset == g.tensor(norm_out).buffer_offset + 256,
          "view offset must match parent offset + 256");

    // Output pinning check.
    check(g.tensor(final_mid).last_op == op_last, "non-external output must be pinned to end");

    // External tensor check.
    check(g.tensor(x_in).buffer_offset == kUnassignedOffset, "external tensor must stay unassigned");
    check(g.tensor(kv_ext).buffer_offset == kUnassignedOffset, "external KV must stay unassigned");

    // Buffer savings checks.
    uint64_t sum_reg_elided = 0;
    for (const IrRegion & r : g.regions()) sum_reg_elided += r.elided_bytes;
    check(sum_reg_elided == stats.elided_bytes, "region elided_bytes must match AllocStats");
    check(stats.elided_bytes > 0, "expected elided_bytes > 0");
    check(stats.reused_bytes > 0, "expected reused_bytes > 0");
    check(stats.peak_bytes < stats.naive_bytes, "expected peak_bytes < naive_bytes");
    check(stats.mall_hot_bytes > 0 && stats.mall_hot_bytes <= kDefaultMallBudgetBytes,
          "expected mall_hot_bytes in (0, 30 MiB]");
    check(stats.naive_bytes - stats.elided_bytes - stats.reused_bytes == stats.peak_bytes,
          "allocation accounting invariant mismatch");

    // Re-allocate with a larger alignment and verify region elided_bytes stays consistent.
    const AllocStats stats_4k = g.allocate_buffers(kDefaultMallBudgetBytes, 4096u);
    check(g.verify_allocation(&err), err.c_str());
    uint64_t sum_reg_elided_4k = 0;
    for (const IrRegion & r : g.regions()) sum_reg_elided_4k += r.elided_bytes;
    check(sum_reg_elided_4k == stats_4k.elided_bytes,
          "region elided_bytes must match AllocStats after align change");

    // Also test a pure Q4_K / Q6_K / MXFP4 / Opaque size calculation sanity check.
    check(tensor_nbytes(DType::Q4_K, {256, 1, 1, 1}) == 144, "Q4_K block bytes");
    check(tensor_nbytes(DType::Q6_K, {256, 1, 1, 1}) == 210, "Q6_K block bytes");
    check(tensor_nbytes(DType::MXFP4, {32, 1, 1, 1}) == 17, "MXFP4 block bytes");
    check(tensor_nbytes(DType::MXFP4_CM64_E2, {64, 1, 1, 1}) == 34, "MXFP4_CM64_E2 block bytes");
    check(tensor_nbytes(DType::MXFP4_CM64_E3, {64, 1, 1, 1}) == 35, "MXFP4_CM64_E3 block bytes");
    check(tensor_nbytes(DType::Opaque, {64, 1, 1, 1}) == 0, "Opaque default bytes");

    // Verify ineligible MoeUpActDownGrp4 (no flag or non-MXFP4) and new OpKinds do not falsely fuse.
    {
        IrGraph g2;
        const TensorId a = g2.add_tensor({128, 64, 1, 1}, DType::F32, /*ext=*/true);
        const TensorId wq = g2.add_tensor({128, 128, 1, 1}, DType::Q4_K, /*ext=*/true);
        const TensorId wm = g2.add_tensor({128, 128, 1, 1}, DType::MXFP4, /*ext=*/true);
        const TensorId u1 = g2.add_tensor({128, 64, 1, 1}, DType::F32);
        const TensorId a1 = g2.add_tensor({128, 64, 1, 1}, DType::F32);
        const TensorId d1 = g2.add_tensor({128, 64, 1, 1}, DType::F32);
        g2.add_op(OpKind::MatMulId, {a, wq}, {u1}, kOpFlagMoeGrp4Ok);  // non-MXFP4 weight
        g2.add_op(OpKind::UnaryAct, {u1}, {a1});
        g2.add_op(OpKind::MatMulId, {a1, wq}, {d1}, kOpFlagMoeGrp4Ok);
        const TensorId u2 = g2.add_tensor({128, 64, 1, 1}, DType::F32);
        const TensorId a2 = g2.add_tensor({128, 64, 1, 1}, DType::F32);
        const TensorId d2 = g2.add_tensor({128, 64, 1, 1}, DType::F32);
        g2.add_op(OpKind::MatMulId, {d1, wm}, {u2});  // missing kOpFlagMoeGrp4Ok
        g2.add_op(OpKind::UnaryAct, {u2}, {a2});
        g2.add_op(OpKind::MatMulId, {a2, wm}, {d2}, kOpFlagMoeGrp4Ok);
        // Non-contiguous override + Opaque + unmapped ops (Other, GetRows, SoftMax, etc.).
        const TensorId opq = g2.add_tensor({64, 16, 1, 1}, DType::Opaque);
        g2.tensor(opq).nb = {1, 128, 2048, 2048};
        g2.tensor(opq).bytes = 2048;
        const TensorId opq_v = g2.add_view(opq, {32, 16, 1, 1}, DType::Opaque, 512);
        g2.tensor(opq_v).nb = {1, 128, 2048, 2048};
        g2.tensor(opq_v).bytes = 1984;
        const TensorId out_o = g2.add_tensor({32, 16, 1, 1}, DType::F32, false, true);
        g2.add_op(OpKind::GetRows, {d2}, {opq});
        g2.add_op(OpKind::Other, {opq_v}, {out_o});
        check(g2.fuse_regions(512u) == 0, "expected 0 regions for ineligible MoE / Other ops");
        const AllocStats st2 = g2.allocate_buffers(kDefaultMallBudgetBytes, 512u);
        check(g2.verify_allocation(&err), err.c_str());
        check(g2.tensor(opq_v).buffer_offset == g2.tensor(opq).buffer_offset + 512,
              "non-contiguous Opaque view offset mismatch");
        check(st2.naive_bytes >= align_up(2048u, 512u),
              "overridden Opaque bytes must be respected in naive_bytes");
    }

    // NemoChonk-style fusion patterns: ReLU^2 4-op & folded MoE, Indexer->View->Cont->TopK,
    // SsmConv->RecurrenceGdp->RmsNorm, and FlashAttn->Cont->UnaryAct.
    {
        IrGraph g3;
        const TensorId x = g3.add_tensor({kDim, kSeq, 1, 1}, DType::BF16, /*ext=*/true);
        const TensorId wu = g3.add_tensor({kDim, kInner, 1, 1}, DType::MXFP4_CM64_E2, /*ext=*/true);
        const TensorId wd = g3.add_tensor({kInner, kDim, 1, 1}, DType::MXFP4_CM64_E3, /*ext=*/true);

        // 1) SsmConv -> RecurrenceGdp -> RmsNorm -> ConvGdnNorm
        const TensorId sc_out = g3.add_tensor({kDim, kSeq, 1, 1}, DType::BF16);
        const TensorId rg_out = g3.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
        const TensorId rn_out = g3.add_tensor({kDim, kSeq, 1, 1}, DType::BF16);
        g3.add_op(OpKind::SsmConv,       {x},      {sc_out});
        g3.add_op(OpKind::RecurrenceGdp, {sc_out}, {rg_out});
        g3.add_op(OpKind::RmsNorm,       {rg_out}, {rn_out});

        // 2) MatMulId -> UnaryAct -> Mul(self, self) -> MatMulId (4-op ReLU^2 MoE fusion)
        const TensorId m1_up  = g3.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId m1_act = g3.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId m1_sqr = g3.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId m1_dn  = g3.add_tensor({kDim, kSeq, 1, 1}, DType::BF16);
        g3.add_op(OpKind::MatMulId, {rn_out, wu},     {m1_up},  kOpFlagMoeGrp4Ok);
        g3.add_op(OpKind::UnaryAct, {m1_up},          {m1_act});
        g3.add_op(OpKind::Mul,      {m1_act, m1_act}, {m1_sqr});
        g3.add_op(OpKind::MatMulId, {m1_sqr, wd},     {m1_dn},  kOpFlagMoeGrp4Ok);

        // 3) Folded ReLU^2: MatMulId -> Mul(self, self) -> MatMulId
        const TensorId m2_up  = g3.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId m2_sqr = g3.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId m2_dn  = g3.add_tensor({kDim, kSeq, 1, 1}, DType::BF16);
        g3.add_op(OpKind::MatMulId, {m1_dn, wu},    {m2_up},  kOpFlagMoeGrp4Ok);
        g3.add_op(OpKind::Mul,      {m2_up, m2_up}, {m2_sqr});
        g3.add_op(OpKind::MatMulId, {m2_sqr, wd},   {m2_dn},  kOpFlagMoeGrp4Ok);

        // 4) Indexer -> View -> Cont -> TopK (passthrough unwrap + bridge/view elision)
        const TensorId idx_s = g3.add_tensor({kScores, kSeq, 1, 1}, DType::F32);
        const TensorId idx_v = g3.add_view(idx_s, {kScores, kSeq, 1, 1}, DType::F32, 0);
        const TensorId idx_c = g3.add_tensor({kScores, kSeq, 1, 1}, DType::F32);
        const TensorId idx_k = g3.add_tensor({64, kSeq, 1, 1}, DType::I32);
        g3.add_op(OpKind::Indexer, {m2_dn}, {idx_s});
        g3.add_op(OpKind::View,    {idx_s}, {idx_v});
        g3.add_op(OpKind::Cont,    {idx_v}, {idx_c});
        g3.add_op(OpKind::TopK,    {idx_c}, {idx_k});

        // 5) FlashAttn -> Cont -> UnaryAct -> FlashAttnGate
        const TensorId fa_out = g3.add_tensor({kDim, kSeq, 1, 1}, DType::BF16);
        const TensorId fa_c   = g3.add_tensor({kDim, kSeq, 1, 1}, DType::BF16);
        const TensorId fa_g   = g3.add_tensor({kDim, kSeq, 1, 1}, DType::BF16,
                                              /*ext=*/false, /*is_output=*/true);
        g3.add_op(OpKind::FlashAttn, {m2_dn, idx_k}, {fa_out});
        g3.add_op(OpKind::Cont,      {fa_out},       {fa_c});
        g3.add_op(OpKind::UnaryAct,  {fa_c},         {fa_g});

        // Negative control: SwiGLU-style split views fed into Mul must NOT match ReLU^2!
        const TensorId gu_up = g3.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId gu_g  = g3.add_view(gu_up, {kInner / 2, kSeq, 1, 1}, DType::F32, 0);
        const TensorId gu_u  = g3.add_view(gu_up, {kInner / 2, kSeq, 1, 1}, DType::F32, 256);
        const TensorId gu_m  = g3.add_tensor({kInner / 2, kSeq, 1, 1}, DType::F32);
        const TensorId gu_dn = g3.add_tensor({kDim, kSeq, 1, 1}, DType::BF16,
                                             /*ext=*/false, /*is_output=*/true);
        g3.add_op(OpKind::MatMulId, {m2_dn, wu},   {gu_up}, kOpFlagMoeGrp4Ok);
        g3.add_op(OpKind::View,     {gu_up},       {gu_g});
        g3.add_op(OpKind::View,     {gu_up},       {gu_u});
        g3.add_op(OpKind::Mul,      {gu_g, gu_u},  {gu_m});
        g3.add_op(OpKind::MatMulId, {gu_m, wd},    {gu_dn}, kOpFlagMoeGrp4Ok);

        const size_t n3 = g3.fuse_regions(kDefaultAlignBytes);
        check(n3 == 5, "expected 5 NemoChonk/passthrough regions (SwiGLU split must not match)");
        check(g3.count_regions(RegionKind::ConvGdnNorm)      == 1, "missing SsmConv ConvGdnNorm");
        check(g3.count_regions(RegionKind::MoeUpActDownGrp4) == 2, "expected 2 ReLU^2 MoE regions");
        check(g3.count_regions(RegionKind::IndexerTopK)      == 1, "missing Indexer->View->Cont->TopK");
        check(g3.count_regions(RegionKind::FlashAttnGate)    == 1, "missing FlashAttn->Cont->UnaryAct");

        // All internal bridge tensors and transparent passthrough views/conts must be elided.
        check(g3.tensor(sc_out).dead && g3.tensor(rg_out).dead, "ConvGdnNorm bridges must be elided");
        check(g3.tensor(m1_up).dead && g3.tensor(m1_act).dead && g3.tensor(m1_sqr).dead,
              "4-op ReLU^2 bridges must be elided");
        check(g3.tensor(m2_up).dead && g3.tensor(m2_sqr).dead, "folded ReLU^2 bridges must be elided");
        check(g3.tensor(idx_s).dead && g3.tensor(idx_v).dead && g3.tensor(idx_c).dead,
              "Indexer->View->Cont bridges/view must be elided");
        check(g3.tensor(fa_out).dead && g3.tensor(fa_c).dead, "FlashAttn->Cont bridges must be elided");

        const AllocStats st3 = g3.allocate_buffers(kDefaultMallBudgetBytes, kDefaultAlignBytes);
        check(g3.verify_allocation(&err), err.c_str());
        uint64_t sum3 = 0;
        for (const IrRegion & r : g3.regions()) sum3 += r.elided_bytes;
        check(sum3 == st3.elided_bytes, "NemoChonk region elided_bytes must match AllocStats");
        check(st3.naive_bytes - st3.elided_bytes - st3.reused_bytes == st3.peak_bytes,
              "NemoChonk allocation accounting invariant mismatch");
    }

    // Real production NemoChonk & Qwen4 patterns (including implicit add_view aliases without
    // explicit OpKind::View ops, Scale->ReLU->Sqr MoE, Pad->GDN, HcPost->RmsNorm,
    // RmsNorm->Mul->MatMul, and new OpKind names).
    {
        IrGraph g4;
        const TensorId x   = g4.add_tensor({kDim, kSeq, 1, 1}, DType::BF16, /*ext=*/true);
        const TensorId w_q = g4.add_tensor({kDim, kDim, 1, 1}, DType::Q8_0, /*ext=*/true);
        const TensorId w_n = g4.add_tensor({kDim, 1, 1, 1}, DType::F32, /*ext=*/true);
        const TensorId wu  = g4.add_tensor({kDim, kInner, 1, 1}, DType::MXFP4_CM64_E2, /*ext=*/true);
        const TensorId wd  = g4.add_tensor({kInner, kDim, 1, 1}, DType::MXFP4_CM64_E3, /*ext=*/true);

        // 1) NemoChonk ConvGdnNorm: SsmConv -> UnaryAct -> [implicit View] -> Pad -> [implicit View] -> GDN -> RmsNorm
        const TensorId sc_o   = g4.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
        const TensorId act_o  = g4.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
        const TensorId act_v  = g4.add_view(act_o, {kDim, kSeq, 1, 1}, DType::F32, 0);
        const TensorId pad_o  = g4.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
        const TensorId pad_v  = g4.add_view(pad_o, {kDim, kSeq, 1, 1}, DType::F32, 0);
        const TensorId gdn_o  = g4.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
        const TensorId gnrm_o = g4.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
        g4.add_op(OpKind::SsmConv,       {x},     {sc_o});
        g4.add_op(OpKind::UnaryAct,      {sc_o},  {act_o});
        g4.add_op(OpKind::Pad,           {act_v}, {pad_o});
        g4.add_op(OpKind::RecurrenceGdn, {pad_v}, {gdn_o});
        g4.add_op(OpKind::RmsNorm,       {gdn_o}, {gnrm_o});

        // 2) NemoChonk fallback ConvGdnNorm: SsmConv -> UnaryAct (no GDN reachable)
        const TensorId sc2_o  = g4.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
        const TensorId act2_o = g4.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
        g4.add_op(OpKind::SsmConv,  {gnrm_o}, {sc2_o});
        g4.add_op(OpKind::UnaryAct, {sc2_o},  {act2_o});

        // 3) NemoChonk MoE with Scale: MatMulId -> Scale -> UnaryAct(ReLU) -> Sqr(Mul self,self) -> MatMulId
        const TensorId m_up  = g4.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId m_sc  = g4.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId m_act = g4.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId m_sqr = g4.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId m_dn  = g4.add_tensor({kDim, kSeq, 1, 1}, DType::BF16);
        g4.add_op(OpKind::MatMulId, {act2_o, wu},    {m_up},  kOpFlagMoeGrp4Ok);
        g4.add_op(OpKind::Scale,    {m_up},          {m_sc});
        g4.add_op(OpKind::UnaryAct, {m_sc},          {m_act});
        g4.add_op(OpKind::Mul,      {m_act, m_act},  {m_sqr});
        g4.add_op(OpKind::MatMulId, {m_sqr, wd},     {m_dn},  kOpFlagMoeGrp4Ok);

        // 4) Qwen4 HcPost -> RmsNorm (2-op HcPostNormPack, followed by HcRead, no View/Concat)
        const TensorId hp_o  = g4.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
        const TensorId hpn_o = g4.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
        const TensorId hr_o  = g4.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
        g4.add_op(OpKind::HcPost,  {m_dn},  {hp_o});
        g4.add_op(OpKind::RmsNorm, {hp_o},  {hpn_o});
        g4.add_op(OpKind::HcRead,  {hpn_o}, {hr_o});

        // 5) Qwen4 RmsNorm -> Mul(weight) -> MatMul (3-op RmsNormQkv)
        const TensorId qrn_o = g4.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
        const TensorId qml_o = g4.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
        const TensorId qmm_o = g4.add_tensor({kDim, kSeq, 1, 1}, DType::BF16);
        g4.add_op(OpKind::RmsNorm, {hr_o},       {qrn_o});
        g4.add_op(OpKind::Mul,     {qrn_o, w_n}, {qml_o});
        g4.add_op(OpKind::MatMul,  {qml_o, w_q}, {qmm_o});

        // 6) Direct RmsNorm -> MatMul (2-op RmsNormQkv without Mul)
        const TensorId drn_o = g4.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
        const TensorId dmm_o = g4.add_tensor({kDim, kSeq, 1, 1}, DType::BF16);
        g4.add_op(OpKind::RmsNorm, {qmm_o},      {drn_o});
        g4.add_op(OpKind::MatMul,  {drn_o, w_q}, {dmm_o});

        // Exercise new OpKind name mappings without false fusion.
        const TensorId misc_o = g4.add_tensor({kDim, kSeq, 1, 1}, DType::BF16, false, true);
        g4.add_op(OpKind::Glu,     {dmm_o},  {g4.add_tensor({kDim, kSeq, 1, 1}, DType::F32)});
        g4.add_op(OpKind::Div,     {dmm_o},  {g4.add_tensor({kDim, kSeq, 1, 1}, DType::F32)});
        g4.add_op(OpKind::SumRows, {dmm_o},  {g4.add_tensor({kDim, kSeq, 1, 1}, DType::F32)});
        g4.add_op(OpKind::Clamp,   {dmm_o},  {g4.add_tensor({kDim, kSeq, 1, 1}, DType::F32)});
        g4.add_op(OpKind::Argsort, {dmm_o},  {g4.add_tensor({kDim, kSeq, 1, 1}, DType::I32)});
        g4.add_op(OpKind::Repeat,  {dmm_o},  {misc_o});

        check(std::string(op_kind_name(OpKind::Pad))     == "Pad",     "op_kind_name Pad");
        check(std::string(op_kind_name(OpKind::Glu))     == "Glu",     "op_kind_name Glu");
        check(std::string(op_kind_name(OpKind::Div))     == "Div",     "op_kind_name Div");
        check(std::string(op_kind_name(OpKind::SumRows)) == "SumRows", "op_kind_name SumRows");
        check(std::string(op_kind_name(OpKind::Clamp))   == "Clamp",   "op_kind_name Clamp");
        check(std::string(op_kind_name(OpKind::Argsort)) == "Argsort", "op_kind_name Argsort");
        check(std::string(op_kind_name(OpKind::Repeat))  == "Repeat",  "op_kind_name Repeat");

        const size_t n4 = g4.fuse_regions(kDefaultAlignBytes);
        check(n4 == 6, "expected 6 NemoChonk/Qwen4 production regions");
        check(g4.count_regions(RegionKind::ConvGdnNorm)      == 2, "expected 2 ConvGdnNorm (Pad->GDN + SsmConv->Act)");
        check(g4.count_regions(RegionKind::MoeUpActDownGrp4) == 1, "missing Scale->ReLU->Sqr MoE region");
        check(g4.count_regions(RegionKind::HcPostNormPack)   == 1, "missing 2-op HcPost->RmsNorm region");
        check(g4.count_regions(RegionKind::RmsNormQkv)       == 2, "expected 2 RmsNormQkv (with & without Mul)");

        // Verify bridge elision and implicit view safety.
        check(g4.tensor(sc_o).dead,    "SsmConv->UnaryAct bridge should be elided");
        check(!g4.tensor(act_o).dead,  "act_o aliased by live implicit view must stay live");
        check(!g4.tensor(pad_o).dead,  "pad_o aliased by live implicit view must stay live");
        check(g4.tensor(gdn_o).dead,   "GDN->RmsNorm bridge should be elided");
        check(g4.tensor(sc2_o).dead,   "fallback SsmConv->UnaryAct bridge should be elided");
        check(g4.tensor(m_up).dead && g4.tensor(m_sc).dead && g4.tensor(m_act).dead && g4.tensor(m_sqr).dead,
              "Scale->ReLU->Sqr MoE bridges should all be elided");
        check(g4.tensor(hp_o).dead,    "HcPost->RmsNorm bridge should be elided");
        check(g4.tensor(qrn_o).dead && g4.tensor(qml_o).dead,
              "RmsNorm->Mul->MatMul bridges should be elided");
        check(g4.tensor(drn_o).dead,   "RmsNorm->MatMul bridge should be elided");

        const AllocStats st4 = g4.allocate_buffers(kDefaultMallBudgetBytes, kDefaultAlignBytes);
        check(g4.verify_allocation(&err), err.c_str());
        uint64_t sum4 = 0;
        for (const IrRegion & r : g4.regions()) sum4 += r.elided_bytes;
        check(sum4 == st4.elided_bytes, "production pattern region elided_bytes must match AllocStats");
        check(st4.naive_bytes - st4.elided_bytes - st4.reused_bytes == st4.peak_bytes,
              "production pattern allocation accounting invariant mismatch");
    }

    // Regression tests for:
    // 1) NemoChonk softcapped MoE ReLU^2 chains:
    //    a) MatMulId -> Scale(1/16) -> UnaryAct(tanh) -> Scale(16) -> UnaryAct(relu) -> Sqr -> MatMulId
    //    b) MatMulId -> UnaryAct(relu) -> Scale(1/16) -> UnaryAct(tanh) -> Scale(16) -> Sqr -> MatMulId
    //    c) Negative control: MatMulId -> Scale -> MatMulId must NOT fuse
    // 2) Qwen4 pass-order priority:
    //    HcPost -> RmsNorm -> Mul -> MatMul must match HcPostNormPack (claiming HcPost->RmsNorm),
    //    NOT let RmsNormQkv steal RmsNorm; while standalone RmsNorm -> Mul -> MatMul still matches RmsNormQkv.
    {
        IrGraph g5;
        const TensorId x   = g5.add_tensor({kDim, kSeq, 1, 1}, DType::BF16, /*ext=*/true);
        const TensorId w_q = g5.add_tensor({kDim, kDim, 1, 1}, DType::Q8_0, /*ext=*/true);
        const TensorId w_n = g5.add_tensor({kDim, 1, 1, 1}, DType::F32, /*ext=*/true);
        const TensorId wu  = g5.add_tensor({kDim, kInner, 1, 1}, DType::MXFP4, /*ext=*/true);
        const TensorId wd  = g5.add_tensor({kInner, kDim, 1, 1}, DType::MXFP4, /*ext=*/true);

        // 1a) Scale -> UnaryAct(tanh) -> Scale -> UnaryAct(relu) -> Sqr (Mul self,self) -> MatMulId
        const TensorId a_up   = g5.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId a_s1   = g5.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId a_tanh = g5.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId a_s2   = g5.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId a_relu = g5.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId a_sqr  = g5.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId a_dn   = g5.add_tensor({kDim, kSeq, 1, 1}, DType::BF16);
        g5.add_op(OpKind::MatMulId, {x, wu},          {a_up},   kOpFlagMoeGrp4Ok);
        g5.add_op(OpKind::Scale,    {a_up},           {a_s1});
        g5.add_op(OpKind::UnaryAct, {a_s1},           {a_tanh});
        g5.add_op(OpKind::Scale,    {a_tanh},         {a_s2});
        g5.add_op(OpKind::UnaryAct, {a_s2},           {a_relu});
        g5.add_op(OpKind::Mul,      {a_relu, a_relu}, {a_sqr});
        g5.add_op(OpKind::MatMulId, {a_sqr, wd},      {a_dn},   kOpFlagMoeGrp4Ok);

        // 1b) UnaryAct(relu) -> Scale -> UnaryAct(tanh) -> Scale -> Sqr (Mul self,self) -> MatMulId
        const TensorId b_up   = g5.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId b_relu = g5.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId b_s1   = g5.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId b_tanh = g5.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId b_s2   = g5.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId b_sqr  = g5.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId b_dn   = g5.add_tensor({kDim, kSeq, 1, 1}, DType::BF16);
        g5.add_op(OpKind::MatMulId, {a_dn, wu},       {b_up},   kOpFlagMoeGrp4Ok);
        g5.add_op(OpKind::UnaryAct, {b_up},           {b_relu});
        g5.add_op(OpKind::Scale,    {b_relu},         {b_s1});
        g5.add_op(OpKind::UnaryAct, {b_s1},           {b_tanh});
        g5.add_op(OpKind::Scale,    {b_tanh},         {b_s2});
        g5.add_op(OpKind::Mul,      {b_s2, b_s2},     {b_sqr});
        g5.add_op(OpKind::MatMulId, {b_sqr, wd},      {b_dn},   kOpFlagMoeGrp4Ok);

        // 1c) Negative control: Scale only between two MatMulId ops must NOT fuse.
        const TensorId c_up = g5.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId c_sc = g5.add_tensor({kInner, kSeq, 1, 1}, DType::F32);
        const TensorId c_dn = g5.add_tensor({kDim, kSeq, 1, 1}, DType::BF16);
        g5.add_op(OpKind::MatMulId, {b_dn, wu}, {c_up}, kOpFlagMoeGrp4Ok);
        g5.add_op(OpKind::Scale,    {c_up},     {c_sc});
        g5.add_op(OpKind::MatMulId, {c_sc, wd}, {c_dn}, kOpFlagMoeGrp4Ok);

        // 2a) Qwen4 boundary: HcPost -> RmsNorm -> Mul -> MatMul (HcPostNormPack must win!).
        const TensorId hp_o  = g5.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
        const TensorId hrn_o = g5.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
        const TensorId hml_o = g5.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
        const TensorId hmm_o = g5.add_tensor({kDim, kSeq, 1, 1}, DType::BF16);
        const OpId op_hp  = g5.add_op(OpKind::HcPost,  {c_dn},       {hp_o});
        const OpId op_hrn = g5.add_op(OpKind::RmsNorm, {hp_o},       {hrn_o});
        const OpId op_hml = g5.add_op(OpKind::Mul,     {hrn_o, w_n}, {hml_o});
        const OpId op_hmm = g5.add_op(OpKind::MatMul,  {hml_o, w_q}, {hmm_o});

        // 2b) Standalone RmsNorm -> Mul -> MatMul (RmsNormQkv must still match!).
        const TensorId srn_o = g5.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
        const TensorId sml_o = g5.add_tensor({kDim, kSeq, 1, 1}, DType::F32);
        const TensorId smm_o = g5.add_tensor({kDim, kSeq, 1, 1}, DType::BF16,
                                             /*ext=*/false, /*is_output=*/true);
        const OpId op_srn = g5.add_op(OpKind::RmsNorm, {hmm_o},      {srn_o});
        const OpId op_sml = g5.add_op(OpKind::Mul,     {srn_o, w_n}, {sml_o});
        const OpId op_smm = g5.add_op(OpKind::MatMul,  {sml_o, w_q}, {smm_o});

        const size_t n5 = g5.fuse_regions(kDefaultAlignBytes);
        check(n5 == 4, "expected 4 regression regions (2 softcapped MoE, 1 HcPostNormPack, 1 RmsNormQkv)");
        check(g5.count_regions(RegionKind::MoeUpActDownGrp4) == 2,
              "expected 2 NemoChonk softcapped MoE regions (Scale->Tanh->Scale->Relu->Sqr & Relu->Scale->Tanh->Scale->Sqr)");
        check(g5.count_regions(RegionKind::HcPostNormPack) == 1,
              "HcPostNormPack must win over RmsNormQkv on HcPost->RmsNorm->Mul->MatMul");
        check(g5.count_regions(RegionKind::RmsNormQkv) == 1,
              "standalone RmsNorm->Mul->MatMul must still match RmsNormQkv");

        // Verify exact region ownership for HcPost->RmsNorm vs standalone RmsNormQkv.
        check(g5.op(op_hp).region_id != kInvalidRegionId &&
              g5.op(op_hp).region_id == g5.op(op_hrn).region_id &&
              g5.region(g5.op(op_hp).region_id).kind == RegionKind::HcPostNormPack,
              "HcPost and RmsNorm must be fused into HcPostNormPack");
        check(g5.op(op_hml).region_id == kInvalidRegionId &&
              g5.op(op_hmm).region_id == kInvalidRegionId,
              "trailing Mul/MatMul after HcPost->RmsNorm must remain unfused");
        check(g5.op(op_srn).region_id != kInvalidRegionId &&
              g5.op(op_srn).region_id == g5.op(op_sml).region_id &&
              g5.op(op_srn).region_id == g5.op(op_smm).region_id &&
              g5.region(g5.op(op_srn).region_id).kind == RegionKind::RmsNormQkv,
              "standalone RmsNorm->Mul->MatMul must fuse all 3 ops into RmsNormQkv");

        // All internal bridge tensors in both softcapped MoE chains must be elided.
        check(g5.tensor(a_up).dead && g5.tensor(a_s1).dead && g5.tensor(a_tanh).dead &&
              g5.tensor(a_s2).dead && g5.tensor(a_relu).dead && g5.tensor(a_sqr).dead,
              "softcapped MoE (Scale->Tanh->Scale->Relu->Sqr) bridges must all be elided");
        check(g5.tensor(b_up).dead && g5.tensor(b_relu).dead && g5.tensor(b_s1).dead &&
              g5.tensor(b_tanh).dead && g5.tensor(b_s2).dead && g5.tensor(b_sqr).dead,
              "softcapped MoE (Relu->Scale->Tanh->Scale->Sqr) bridges must all be elided");
        check(!g5.tensor(c_up).dead && !g5.tensor(c_sc).dead,
              "Scale-only MatMulId->Scale->MatMulId must NOT be fused or elided");
        check(g5.tensor(hp_o).dead && !g5.tensor(hrn_o).dead,
              "HcPost->RmsNorm bridge must be elided while hrn_o (fed to unfused Mul) stays live");
        check(g5.tensor(srn_o).dead && g5.tensor(sml_o).dead,
              "standalone RmsNorm->Mul->MatMul bridges must be elided");

        const AllocStats st5 = g5.allocate_buffers(kDefaultMallBudgetBytes, kDefaultAlignBytes);
        check(g5.verify_allocation(&err), err.c_str());
        uint64_t sum5 = 0;
        for (const IrRegion & r : g5.regions()) sum5 += r.elided_bytes;
        check(sum5 == st5.elided_bytes, "regression region elided_bytes must match AllocStats");
        check(st5.naive_bytes - st5.elided_bytes - st5.reused_bytes == st5.peak_bytes,
              "regression allocation accounting invariant mismatch");
    }

    std::printf("PASS test_kfd_ir: regions=%zu %s\n",
                n_regions, format_stats(stats).c_str());
    return 0;
}
