#include "kfd_ir.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <sstream>
#include <utility>

namespace kfd_v4 {
namespace {

struct BlockInfo { uint64_t elems, bytes; };

BlockInfo dtype_block_info(DType dt) {
    switch (dt) {
        case DType::F32:           return {1, 4};
        case DType::F16:           return {1, 2};
        case DType::BF16:          return {1, 2};
        case DType::I32:           return {1, 4};
        case DType::Q8_0:          return {32, 34};
        case DType::Q4_K:          return {256, 144};
        case DType::Q6_K:          return {256, 210};
        case DType::MXFP4:         return {32, 17};
        case DType::MXFP4_CM64_E2: return {64, 34};
        case DType::MXFP4_CM64_E3: return {64, 35};
        case DType::Opaque:        return {1, 0};
    }
    return {1, 4};
}

bool is_mxfp4_dtype(DType dt) {
    return dt == DType::MXFP4 || dt == DType::MXFP4_CM64_E2 || dt == DType::MXFP4_CM64_E3;
}

bool contains_op(const std::vector<OpId> & ops, OpId id) {
    return std::find(ops.begin(), ops.end(), id) != ops.end();
}
bool intervals_overlap(OpId a0, OpId a1, OpId b0, OpId b1) { return a0 <= b1 && b0 <= a1; }
bool is_unfused(const IrOp & op) { return !op.dead && op.region_id == kInvalidRegionId; }

static constexpr size_t kMaxPassthroughDepth = 8;

bool is_passthrough_kind(OpKind k) { return k == OpKind::View || k == OpKind::Cont; }

bool is_hc_post(OpKind k)    { return k == OpKind::HcPost; }
bool is_hc_read(OpKind k)    { return k == OpKind::HcRead; }
bool is_hc_write(OpKind k)   { return k == OpKind::HcWrite; }
bool is_rms_norm(OpKind k)   { return k == OpKind::RmsNorm; }
bool is_any_norm(OpKind k)   { return k == OpKind::Norm || k == OpKind::RmsNorm; }
bool is_view_pack(OpKind k)  { return k == OpKind::View || k == OpKind::Concat; }
bool is_matmul(OpKind k)     { return k == OpKind::MatMul; }
bool is_matmul_id(OpKind k)  { return k == OpKind::MatMulId; }
bool is_mul(OpKind k)        { return k == OpKind::Mul; }
bool is_scale(OpKind k)      { return k == OpKind::Scale; }
bool is_pad(OpKind k)        { return k == OpKind::Pad; }
bool is_unary_act(OpKind k)  { return k == OpKind::UnaryAct; }
bool is_conv1d(OpKind k)     { return k == OpKind::Conv1d || k == OpKind::SsmConv; }
bool is_recurrence(OpKind k) { return k == OpKind::RecurrenceGdp || k == OpKind::RecurrenceGdn; }
bool is_indexer(OpKind k)    { return k == OpKind::Indexer; }
bool is_topk(OpKind k)       { return k == OpKind::TopK; }
bool is_flash_attn(OpKind k) { return k == OpKind::FlashAttn || k == OpKind::SparseFlashAttn; }
bool is_fa_gate(OpKind k)    { return k == OpKind::UnaryAct || k == OpKind::Mul; }

}  // namespace

const char * dtype_name(DType dt) {
    static constexpr const char * kNames[] = {
        "F32", "F16", "BF16", "I32", "Q8_0", "Q4_K", "Q6_K",
        "MXFP4", "MXFP4_CM64_E2", "MXFP4_CM64_E3", "Opaque",
    };
    const size_t i = static_cast<size_t>(dt);
    return i < (sizeof(kNames) / sizeof(kNames[0])) ? kNames[i] : "UNKNOWN";
}

const char * op_kind_name(OpKind kind) {
    static constexpr const char * kNames[] = {
        "Input", "Weight", "MatMul", "MatMulId", "Norm", "RmsNorm", "Rope", "UnaryAct",
        "Conv1d", "RecurrenceGdn", "RecurrenceGdp", "Indexer", "TopK",
        "SparseFlashAttn", "FlashAttn", "HcRead", "HcWrite", "HcPost",
        "Add", "Mul", "Concat", "View", "Output",
        "Other", "GetRows", "SetRows", "Cpy", "Cont", "Fill", "SoftMax", "Scale",
        "SsmConv", "SsmScan", "TopKMask", "Cast",
        "Pad", "Glu", "Div", "SumRows", "Clamp", "Argsort", "Repeat",
    };
    const size_t i = static_cast<size_t>(kind);
    return i < (sizeof(kNames) / sizeof(kNames[0])) ? kNames[i] : "UNKNOWN";
}

const char * region_kind_name(RegionKind kind) {
    static constexpr const char * kNames[] = {
        "None", "RmsNormQkv", "HcPostNormPack", "HcTripleQuad",
        "MoeUpActDownGrp4", "ConvGdnNorm", "IndexerTopK", "FlashAttnGate",
    };
    const size_t i = static_cast<size_t>(kind);
    return i < (sizeof(kNames) / sizeof(kNames[0])) ? kNames[i] : "UNKNOWN";
}

uint64_t align_up(uint64_t value, uint64_t alignment) {
    if (alignment <= 1u) return value;
    const uint64_t rem = value % alignment;
    return rem == 0u ? value : value + (alignment - rem);
}

std::array<uint64_t, 4> default_strides(DType dt, const std::array<int64_t, 4> & ne) {
    const BlockInfo info = dtype_block_info(dt);
    const uint64_t row_blocks =
        ne[0] > 0 ? (static_cast<uint64_t>(ne[0]) + info.elems - 1u) / info.elems : 0u;
    std::array<uint64_t, 4> nb = {0, 0, 0, 0};
    nb[0] = info.bytes;
    nb[1] = row_blocks * info.bytes;
    nb[2] = nb[1] * (ne[1] > 0 ? static_cast<uint64_t>(ne[1]) : 0u);
    nb[3] = nb[2] * (ne[2] > 0 ? static_cast<uint64_t>(ne[2]) : 0u);
    return nb;
}

uint64_t tensor_nbytes(DType dt, const std::array<int64_t, 4> & ne) {
    if (ne[0] <= 0 || ne[1] <= 0 || ne[2] <= 0 || ne[3] <= 0) return 0;
    return default_strides(dt, ne)[3] * static_cast<uint64_t>(ne[3]);
}

TensorId IrGraph::add_tensor(const std::array<int64_t, 4> & ne, DType dtype,
                             bool is_external, bool is_output,
                             bool mall_pinned, uint64_t align) {
    IrTensor t;
    t.id = static_cast<TensorId>(tensors_.size());
    t.ne = ne;
    t.nb = default_strides(dtype, ne);
    t.dtype = dtype;
    t.bytes = tensor_nbytes(dtype, ne);
    t.align = align > 0 ? align : kDefaultAlignBytes;
    t.is_external = is_external;
    t.is_output = is_output;
    t.mall_pinned = mall_pinned;
    tensors_.push_back(t);
    return t.id;
}

TensorId IrGraph::add_view(TensorId parent, const std::array<int64_t, 4> & ne,
                           DType dtype, uint64_t view_offset, bool is_output) {
    assert(parent < tensors_.size());
    IrTensor t;
    t.id = static_cast<TensorId>(tensors_.size());
    t.ne = ne;
    t.nb = default_strides(dtype, ne);
    t.dtype = dtype;
    t.bytes = tensor_nbytes(dtype, ne);
    t.align = tensors_[parent].align;
    t.is_external = tensors_[parent].is_external;
    t.is_output = is_output;
    t.is_view_of = parent;
    t.view_offset = view_offset;
    tensors_.push_back(t);
    return t.id;
}

std::string format_stats(const AllocStats & stats) {
    constexpr double kMiB = 1024.0 * 1024.0;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "naive=%.2fMiB elided=%.2fMiB reused=%.2fMiB mall=%.2fMiB "
                  "peak=%.2fMiB savings=%.1f%%",
                  static_cast<double>(stats.naive_bytes) / kMiB,
                  static_cast<double>(stats.elided_bytes) / kMiB,
                  static_cast<double>(stats.reused_bytes) / kMiB,
                  static_cast<double>(stats.mall_hot_bytes) / kMiB,
                  static_cast<double>(stats.peak_bytes) / kMiB,
                  stats.savings_pct);
    return std::string(buf);
}

OpId IrGraph::add_op(OpKind kind, std::vector<TensorId> inputs, std::vector<TensorId> outputs,
                     uint32_t flags) {
    IrOp op;
    op.id = static_cast<OpId>(ops_.size());
    op.kind = kind;
    op.inputs = std::move(inputs);
    op.outputs = std::move(outputs);
    op.flags = flags;
    ops_.push_back(std::move(op));
    const OpId oid = ops_.back().id;
    for (TensorId out_id : ops_.back().outputs) {
        assert(out_id < tensors_.size());
        tensors_[out_id].producer = oid;
    }
    return oid;
}

TensorId IrGraph::resolve_alias_root(TensorId id) const {
    TensorId cur = id;
    for (size_t steps = 0; cur < tensors_.size() && tensors_[cur].is_view_of != kInvalidTensorId;
         ++steps) {
        if (steps >= tensors_.size()) break;
        cur = tensors_[cur].is_view_of;
    }
    return cur;
}

size_t IrGraph::count_regions(RegionKind kind) const {
    size_t n = 0;
    for (const IrRegion & r : regions_) n += (r.kind == kind) ? 1u : 0u;
    return n;
}

uint64_t IrGraph::aligned_size(const IrTensor & t, uint64_t default_align) const {
    return align_up(t.bytes, std::max<uint64_t>(t.align, default_align));
}

void IrGraph::rebuild_consumers(std::vector<std::vector<OpId>> & consumers) const {
    consumers.assign(tensors_.size(), {});
    for (const IrOp & op : ops_) {
        if (op.dead) continue;
        for (TensorId in_id : op.inputs) {
            if (in_id >= tensors_.size()) continue;
            auto & list = consumers[in_id];
            if (std::find(list.begin(), list.end(), op.id) == list.end()) list.push_back(op.id);
        }
    }
}

void IrGraph::compute_lifetimes() {
    OpId last_live_op = kInvalidOpId;
    for (IrTensor & t : tensors_) {
        t.first_op = kInvalidOpId;
        t.last_op = kInvalidOpId;
        t.producer = kInvalidOpId;
    }
    auto touch = [&](TensorId tid, OpId oid) {
        if (tid >= tensors_.size()) return;
        IrTensor & t = tensors_[tid];
        if (t.is_external || t.dead) return;
        if (t.first_op == kInvalidOpId || oid < t.first_op) t.first_op = oid;
        if (t.last_op == kInvalidOpId || oid > t.last_op) t.last_op = oid;
    };

    for (const IrOp & op : ops_) {
        if (op.dead) continue;
        last_live_op = op.id;
        for (TensorId out_id : op.outputs) {
            if (out_id < tensors_.size()) tensors_[out_id].producer = op.id;
            touch(out_id, op.id);
        }
        for (TensorId in_id : op.inputs) touch(in_id, op.id);
    }

    // Fused regions execute over [reg_first, reg_last]: keep boundary inputs live
    // through reg_last and boundary outputs live starting at reg_first.
    for (const IrRegion & reg : regions_) {
        OpId reg_first = kInvalidOpId, reg_last = kInvalidOpId;
        for (OpId oid : reg.ops) {
            if (oid >= ops_.size() || ops_[oid].dead) continue;
            if (reg_first == kInvalidOpId || oid < reg_first) reg_first = oid;
            if (reg_last == kInvalidOpId || oid > reg_last) reg_last = oid;
        }
        if (reg_first == kInvalidOpId) continue;
        for (OpId oid : reg.ops) {
            if (oid >= ops_.size() || ops_[oid].dead) continue;
            for (TensorId in_id : ops_[oid].inputs) touch(in_id, reg_last);
            for (TensorId out_id : ops_[oid].outputs) touch(out_id, reg_first);
        }
    }

    // Pin non-external outputs to the end of execution.
    if (last_live_op != kInvalidOpId) {
        for (IrTensor & t : tensors_) {
            if (!t.is_external && !t.dead && t.is_output && t.first_op != kInvalidOpId) {
                t.last_op = last_live_op;
            }
        }
    }

    // Extend alias root lifetimes to cover all live views.
    for (const IrTensor & t : tensors_) {
        if (t.is_view_of == kInvalidTensorId || t.dead || t.first_op == kInvalidOpId) continue;
        const TensorId root_id = resolve_alias_root(t.id);
        if (root_id >= tensors_.size() || root_id == t.id) continue;
        IrTensor & root = tensors_[root_id];
        if (root.is_external || root.dead) continue;
        if (root.first_op == kInvalidOpId || t.first_op < root.first_op) root.first_op = t.first_op;
        if (root.last_op == kInvalidOpId || t.last_op > root.last_op) root.last_op = t.last_op;
        if (t.is_output && last_live_op != kInvalidOpId) root.last_op = last_live_op;
    }
}

bool IrGraph::is_single_consumer_passthrough_tensor(
    TensorId tid, const std::vector<std::vector<OpId>> & consumers) const {
    if (tid >= tensors_.size()) return false;
    const IrTensor & t = tensors_[tid];
    return !t.is_external && !t.is_output && !t.dead && consumers[tid].size() == 1u;
}

TensorId IrGraph::unwrap_passthrough_tensor(
    TensorId tid, const std::vector<std::vector<OpId>> & consumers) const {
    TensorId cur = tid;
    for (size_t depth = 0; depth < kMaxPassthroughDepth && cur < tensors_.size(); ++depth) {
        if (!is_single_consumer_passthrough_tensor(cur, consumers)) break;
        const OpId prod_id = tensors_[cur].producer;
        if (prod_id == kInvalidOpId || prod_id >= ops_.size()) break;
        const IrOp & prod = ops_[prod_id];
        if (!is_unfused(prod) || !is_passthrough_kind(prod.kind)) break;
        if (prod.inputs.empty() || prod.outputs.size() != 1u || prod.outputs[0] != cur) break;
        const TensorId prev = prod.inputs[0];
        if (prev >= tensors_.size() || prev == cur) break;
        cur = prev;
    }
    return cur;
}

void IrGraph::collect_next_through_passthrough(
    TensorId start_tid, const std::vector<std::vector<OpId>> & consumers,
    const std::vector<std::vector<TensorId>> & view_children,
    const std::vector<OpId> & exclude_ops,
    std::vector<PassthroughTarget> & out) const {
    if (start_tid >= tensors_.size()) return;
    struct State {
        TensorId          tid;
        std::vector<OpId> hops;
        size_t            depth;
    };
    std::vector<State> stack;
    stack.push_back({start_tid, {}, 0});
    while (!stack.empty()) {
        State cur = std::move(stack.back());
        stack.pop_back();
        if (cur.tid >= tensors_.size()) continue;
        // Follow implicit add_view aliases that have no explicit OpKind::View producer.
        if (cur.depth < kMaxPassthroughDepth && cur.tid < view_children.size()) {
            for (TensorId vid : view_children[cur.tid]) {
                if (vid >= tensors_.size() || vid == cur.tid) continue;
                const IrTensor & vt = tensors_[vid];
                if (vt.producer != kInvalidOpId || vt.is_external || vt.is_output || vt.dead) {
                    continue;
                }
                stack.push_back({vid, cur.hops, cur.depth + 1});
            }
        }
        for (OpId cid : consumers[cur.tid]) {
            if (cid >= ops_.size() || !is_unfused(ops_[cid])) continue;
            if (contains_op(exclude_ops, cid) || contains_op(cur.hops, cid)) continue;
            out.push_back({cid, cur.tid, cur.hops});
            const IrOp & cop = ops_[cid];
            if (cur.depth < kMaxPassthroughDepth && is_passthrough_kind(cop.kind) &&
                !cop.inputs.empty() && cop.inputs[0] == cur.tid && cop.outputs.size() == 1u) {
                const TensorId next_tid = cop.outputs[0];
                if (is_single_consumer_passthrough_tensor(next_tid, consumers)) {
                    std::vector<OpId> next_hops = cur.hops;
                    next_hops.push_back(cid);
                    stack.push_back({next_tid, std::move(next_hops), cur.depth + 1});
                }
            }
        }
    }
}

bool IrGraph::is_elidable_bridge(TensorId tid, const std::vector<OpId> & region_ops,
                                 const std::vector<std::vector<OpId>> & consumers,
                                 const std::vector<bool> & has_live_view) const {
    if (tid >= tensors_.size()) return false;
    const IrTensor & t = tensors_[tid];
    if (t.is_external || t.is_output || t.dead || t.is_view_of != kInvalidTensorId) return false;
    if (has_live_view[tid] || t.producer == kInvalidOpId || !contains_op(region_ops, t.producer)) {
        return false;
    }
    const auto & cons = consumers[tid];
    if (cons.empty()) return false;
    for (OpId cid : cons) {
        if (!contains_op(region_ops, cid)) return false;
    }
    return true;
}

RegionId IrGraph::create_region(RegionKind kind, std::vector<OpId> member_ops) {
    std::sort(member_ops.begin(), member_ops.end());
    member_ops.erase(std::unique(member_ops.begin(), member_ops.end()), member_ops.end());
    IrRegion reg{static_cast<RegionId>(regions_.size()), kind, std::move(member_ops), 0};
    for (OpId oid : reg.ops) ops_[oid].region_id = reg.id;
    regions_.push_back(std::move(reg));
    return regions_.back().id;
}

bool IrGraph::try_fuse_chain2(OpId op_id, const std::vector<std::vector<OpId>> & consumers,
                              const std::vector<std::vector<TensorId>> & view_children,
                              RegionKind kind, KindPred p0, KindPred p1) {
    if (!is_unfused(ops_[op_id]) || !p0(ops_[op_id].kind)) return false;
    for (TensorId t1 : ops_[op_id].outputs) {
        std::vector<PassthroughTarget> targets1;
        collect_next_through_passthrough(t1, consumers, view_children, {op_id}, targets1);
        for (const PassthroughTarget & s1 : targets1) {
            if (p1(ops_[s1.consumer_op].kind)) {
                std::vector<OpId> members = {op_id};
                members.insert(members.end(), s1.hops.begin(), s1.hops.end());
                members.push_back(s1.consumer_op);
                create_region(kind, std::move(members));
                return true;
            }
        }
    }
    return false;
}

bool IrGraph::try_fuse_chain3(OpId op_id, const std::vector<std::vector<OpId>> & consumers,
                              const std::vector<std::vector<TensorId>> & view_children,
                              RegionKind kind, KindPred p0, KindPred p1, KindPred p2) {
    if (!is_unfused(ops_[op_id]) || !p0(ops_[op_id].kind)) return false;
    for (TensorId t1 : ops_[op_id].outputs) {
        std::vector<PassthroughTarget> targets1;
        collect_next_through_passthrough(t1, consumers, view_children, {op_id}, targets1);
        for (const PassthroughTarget & s1 : targets1) {
            const OpId c1 = s1.consumer_op;
            if (!p1(ops_[c1].kind)) continue;
            std::vector<OpId> used1 = {op_id};
            used1.insert(used1.end(), s1.hops.begin(), s1.hops.end());
            used1.push_back(c1);
            for (TensorId t2 : ops_[c1].outputs) {
                std::vector<PassthroughTarget> targets2;
                collect_next_through_passthrough(t2, consumers, view_children, used1, targets2);
                for (const PassthroughTarget & s2 : targets2) {
                    if (p2(ops_[s2.consumer_op].kind)) {
                        std::vector<OpId> members = used1;
                        members.insert(members.end(), s2.hops.begin(), s2.hops.end());
                        members.push_back(s2.consumer_op);
                        create_region(kind, std::move(members));
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

bool IrGraph::is_moe_grp4_eligible(const IrOp & op) const {
    if (!is_matmul_id(op.kind) || (op.flags & kOpFlagMoeGrp4Ok) == 0u) return false;
    for (TensorId tid : op.inputs) {
        if (tid < tensors_.size() && is_mxfp4_dtype(tensors_[tid].dtype)) return true;
    }
    return false;
}

bool IrGraph::is_self_mul(const IrOp & op,
                          const std::vector<std::vector<OpId>> & consumers) const {
    if (op.kind != OpKind::Mul || op.inputs.size() != 2u) return false;
    const TensorId a = op.inputs[0];
    const TensorId b = op.inputs[1];
    if (a >= tensors_.size() || b >= tensors_.size()) return false;
    if (a == b) return true;
    const IrTensor & ta = tensors_[a];
    const IrTensor & tb = tensors_[b];
    if (ta.ne != tb.ne || ta.nb != tb.nb || ta.dtype != tb.dtype) return false;
    auto unwrap_offset = [&](TensorId tid, uint64_t & total_off) -> TensorId {
        total_off = 0;
        TensorId cur = tid;
        for (size_t depth = 0; depth < kMaxPassthroughDepth && cur < tensors_.size(); ++depth) {
            if (!is_single_consumer_passthrough_tensor(cur, consumers)) break;
            const OpId prod_id = tensors_[cur].producer;
            if (prod_id == kInvalidOpId || prod_id >= ops_.size()) break;
            const IrOp & prod = ops_[prod_id];
            if (!is_unfused(prod) || !is_passthrough_kind(prod.kind)) break;
            if (prod.inputs.empty() || prod.outputs.size() != 1u || prod.outputs[0] != cur) break;
            const TensorId prev = prod.inputs[0];
            if (prev >= tensors_.size() || prev == cur) break;
            if (prod.kind == OpKind::View) total_off += tensors_[cur].view_offset;
            cur = prev;
        }
        return cur;
    };
    uint64_t off_a = 0, off_b = 0;
    const TensorId ra = unwrap_offset(a, off_a);
    const TensorId rb = unwrap_offset(b, off_b);
    return ra == rb && off_a == off_b &&
           unwrap_passthrough_tensor(a, consumers) == unwrap_passthrough_tensor(b, consumers);
}

bool IrGraph::try_fuse_moe_grp4(OpId op_id, const std::vector<std::vector<OpId>> & consumers,
                                const std::vector<std::vector<TensorId>> & view_children) {
    if (!is_unfused(ops_[op_id]) || !is_moe_grp4_eligible(ops_[op_id])) return false;

    static constexpr size_t kMaxMoeActOps    = 8u;
    static constexpr size_t kMaxMoeDfsVisits = 64u;
    size_t visits = 0u;

    // Walk bounded [Scale | UnaryAct]* [-> Mul(self, self)] -> MatMulId(down) chains
    // (covers NemoChonk tanh-softcapped ReLU^2 chains:
    //   Scale(1/16) -> UnaryAct(tanh) -> Scale(16) -> UnaryAct(relu) -> Sqr -> MatMulId
    //   UnaryAct(relu) -> Scale(1/16) -> UnaryAct(tanh) -> Scale(16) -> Sqr -> MatMulId
    //  as well as simple 4-op ReLU^2, folded ReLU^2, and 3-op UnaryAct chains).
    auto dfs = [&](auto & self, const std::vector<OpId> & used, OpId tail_op,
                   bool seen_act, bool seen_sqr, size_t depth) -> bool {
        if (++visits > kMaxMoeDfsVisits) return false;
        std::vector<OpId> fallback_members;
        for (TensorId out_tid : ops_[tail_op].outputs) {
            std::vector<PassthroughTarget> targets;
            collect_next_through_passthrough(out_tid, consumers, view_children, used, targets);

            // 1) If Sqr/Mul(self,self) was already matched, close on eligible MatMulId(down).
            if (seen_sqr) {
                for (const PassthroughTarget & t : targets) {
                    if (is_moe_grp4_eligible(ops_[t.consumer_op])) {
                        std::vector<OpId> members = used;
                        members.insert(members.end(), t.hops.begin(), t.hops.end());
                        members.push_back(t.consumer_op);
                        create_region(RegionKind::MoeUpActDownGrp4, std::move(members));
                        return true;
                    }
                }
                continue;
            }

            // 2) Record a direct MatMulId(down) fallback when at least one UnaryAct was seen.
            if (seen_act && fallback_members.empty()) {
                for (const PassthroughTarget & t : targets) {
                    if (is_moe_grp4_eligible(ops_[t.consumer_op])) {
                        fallback_members = used;
                        fallback_members.insert(fallback_members.end(), t.hops.begin(), t.hops.end());
                        fallback_members.push_back(t.consumer_op);
                        break;
                    }
                }
            }

            if (depth >= kMaxMoeActOps) continue;

            // 3) Prefer Sqr / Mul(self, self) before continuing through more Scale/UnaryAct ops.
            for (const PassthroughTarget & t : targets) {
                const OpId cid = t.consumer_op;
                if (!is_self_mul(ops_[cid], consumers)) continue;
                std::vector<OpId> next_used = used;
                next_used.insert(next_used.end(), t.hops.begin(), t.hops.end());
                next_used.push_back(cid);
                if (self(self, next_used, cid, seen_act, /*seen_sqr=*/true, depth + 1u)) {
                    return true;
                }
            }

            // 4) Continue through UnaryAct ops (sets seen_act=true).
            for (const PassthroughTarget & t : targets) {
                const OpId cid = t.consumer_op;
                if (!is_unary_act(ops_[cid].kind)) continue;
                std::vector<OpId> next_used = used;
                next_used.insert(next_used.end(), t.hops.begin(), t.hops.end());
                next_used.push_back(cid);
                if (self(self, next_used, cid, /*seen_act=*/true, /*seen_sqr=*/false, depth + 1u)) {
                    return true;
                }
            }

            // 5) Continue through Scale ops (does NOT satisfy seen_act on its own).
            for (const PassthroughTarget & t : targets) {
                const OpId cid = t.consumer_op;
                if (!is_scale(ops_[cid].kind)) continue;
                std::vector<OpId> next_used = used;
                next_used.insert(next_used.end(), t.hops.begin(), t.hops.end());
                next_used.push_back(cid);
                if (self(self, next_used, cid, seen_act, /*seen_sqr=*/false, depth + 1u)) {
                    return true;
                }
            }
        }

        if (!fallback_members.empty()) {
            create_region(RegionKind::MoeUpActDownGrp4, std::move(fallback_members));
            return true;
        }
        return false;
    };

    return dfs(dfs, {op_id}, op_id, /*seen_act=*/false, /*seen_sqr=*/false, 0u);
}

bool IrGraph::try_fuse_conv_gdn_norm(OpId op_id,
                                     const std::vector<std::vector<OpId>> & consumers,
                                     const std::vector<std::vector<TensorId>> & view_children) {
    if (!is_unfused(ops_[op_id]) || !is_conv1d(ops_[op_id].kind)) return false;

    auto try_from_pre_gdn = [&](const std::vector<OpId> & used_pre,
                                const std::vector<PassthroughTarget> & targets,
                                bool has_act_or_pad) -> bool {
        for (const PassthroughTarget & s_gdn : targets) {
            const OpId gdn_id = s_gdn.consumer_op;
            if (!is_recurrence(ops_[gdn_id].kind)) continue;
            std::vector<OpId> used_gdn = used_pre;
            used_gdn.insert(used_gdn.end(), s_gdn.hops.begin(), s_gdn.hops.end());
            used_gdn.push_back(gdn_id);
            for (TensorId tg : ops_[gdn_id].outputs) {
                std::vector<PassthroughTarget> norm_targets;
                collect_next_through_passthrough(tg, consumers, view_children, used_gdn, norm_targets);
                for (const PassthroughTarget & s_norm : norm_targets) {
                    if (is_any_norm(ops_[s_norm.consumer_op].kind)) {
                        std::vector<OpId> members = used_gdn;
                        members.insert(members.end(), s_norm.hops.begin(), s_norm.hops.end());
                        members.push_back(s_norm.consumer_op);
                        create_region(RegionKind::ConvGdnNorm, std::move(members));
                        return true;
                    }
                }
            }
            if (has_act_or_pad) {
                create_region(RegionKind::ConvGdnNorm, std::move(used_gdn));
                return true;
            }
        }
        return false;
    };

    auto try_after_conv_or_act = [&](const std::vector<OpId> & used_base,
                                     const std::vector<PassthroughTarget> & targets,
                                     bool has_act) -> bool {
        // 1) Allow Pad (with optional View/Cont/implicit views before and after Pad).
        for (const PassthroughTarget & s_pad : targets) {
            if (!is_pad(ops_[s_pad.consumer_op].kind)) continue;
            std::vector<OpId> used_pad = used_base;
            used_pad.insert(used_pad.end(), s_pad.hops.begin(), s_pad.hops.end());
            used_pad.push_back(s_pad.consumer_op);
            for (TensorId tp : ops_[s_pad.consumer_op].outputs) {
                std::vector<PassthroughTarget> gdn_targets;
                collect_next_through_passthrough(tp, consumers, view_children, used_pad, gdn_targets);
                if (try_from_pre_gdn(used_pad, gdn_targets, /*has_act_or_pad=*/true)) return true;
            }
        }
        // 2) Direct Gdn/Gdp (through View/Cont/implicit views).
        return try_from_pre_gdn(used_base, targets, has_act);
    };

    for (TensorId t1 : ops_[op_id].outputs) {
        std::vector<PassthroughTarget> targets1;
        collect_next_through_passthrough(t1, consumers, view_children, {op_id}, targets1);
        for (const PassthroughTarget & s_act : targets1) {
            if (!is_unary_act(ops_[s_act.consumer_op].kind)) continue;
            std::vector<OpId> used_act = {op_id};
            used_act.insert(used_act.end(), s_act.hops.begin(), s_act.hops.end());
            used_act.push_back(s_act.consumer_op);
            for (TensorId ta : ops_[s_act.consumer_op].outputs) {
                std::vector<PassthroughTarget> targets2;
                collect_next_through_passthrough(ta, consumers, view_children, used_act, targets2);
                if (try_after_conv_or_act(used_act, targets2, /*has_act=*/true)) return true;
            }
        }
        if (try_after_conv_or_act({op_id}, targets1, /*has_act=*/false)) return true;
    }
    return false;
}

bool IrGraph::try_fuse_hc_triple_quad(OpId op_id,
                                      const std::vector<std::vector<OpId>> & consumers,
                                      const std::vector<std::vector<TensorId>> & view_children) {
    if (try_fuse_chain3(op_id, consumers, view_children, RegionKind::HcTripleQuad,
                        is_hc_read, is_hc_read, is_hc_write)) {
        return true;
    }
    const IrOp & op0 = ops_[op_id];
    if (!is_unfused(op0)) return false;
    // Sibling forms sharing h_mid: HcRead -> {HcRead, HcWrite} or HcWrite -> {HcRead, HcRead}.
    if (op0.kind == OpKind::HcRead) {
        for (TensorId h_mid : op0.outputs) {
            OpId r2 = kInvalidOpId, w = kInvalidOpId;
            for (OpId cid : consumers[h_mid]) {
                if (cid == op_id || !is_unfused(ops_[cid])) continue;
                if (r2 == kInvalidOpId && ops_[cid].kind == OpKind::HcRead) r2 = cid;
                else if (w == kInvalidOpId && ops_[cid].kind == OpKind::HcWrite) w = cid;
            }
            if (r2 != kInvalidOpId && w != kInvalidOpId) {
                create_region(RegionKind::HcTripleQuad, {op_id, r2, w});
                return true;
            }
        }
    } else if (op0.kind == OpKind::HcWrite) {
        for (TensorId h_mid : op0.outputs) {
            OpId r1 = kInvalidOpId, r2 = kInvalidOpId;
            for (OpId cid : consumers[h_mid]) {
                if (cid == op_id || !is_unfused(ops_[cid]) || ops_[cid].kind != OpKind::HcRead) {
                    continue;
                }
                if (r1 == kInvalidOpId) r1 = cid;
                else if (r2 == kInvalidOpId) { r2 = cid; break; }
            }
            if (r1 != kInvalidOpId && r2 != kInvalidOpId) {
                create_region(RegionKind::HcTripleQuad, {op_id, r1, r2});
                return true;
            }
        }
    }
    return false;
}

size_t IrGraph::fuse_regions(size_t align) {
    const uint64_t eff_align = align > 0 ? static_cast<uint64_t>(align) : kDefaultAlignBytes;
    last_alloc_align_ = eff_align;

    regions_.clear();
    for (IrOp & op : ops_) op.region_id = kInvalidRegionId;
    for (IrTensor & t : tensors_) t.dead = false;

    compute_lifetimes();
    std::vector<std::vector<OpId>> consumers;
    rebuild_consumers(consumers);
    std::vector<std::vector<TensorId>> view_children(tensors_.size());
    for (const IrTensor & t : tensors_) {
        if (t.is_view_of != kInvalidTensorId && t.is_view_of < tensors_.size() &&
            t.producer == kInvalidOpId && !t.is_external && !t.is_output && !t.dead) {
            view_children[t.is_view_of].push_back(t.id);
        }
    }

    // Deterministic priority:
    // 1) 3-op+ non-RmsNormQkv patterns.
    for (OpId oid = 0; oid < ops_.size(); ++oid) {
        if (!is_unfused(ops_[oid])) continue;
        if (try_fuse_hc_triple_quad(oid, consumers, view_children)) continue;
        if (try_fuse_chain3(oid, consumers, view_children, RegionKind::HcPostNormPack,
                            is_hc_post, is_rms_norm, is_view_pack)) continue;
        if (try_fuse_moe_grp4(oid, consumers, view_children)) continue;
        if (try_fuse_conv_gdn_norm(oid, consumers, view_children)) continue;
    }
    // 2) 2-op HcPostNormPack BEFORE RmsNormQkv so HcPost -> RmsNorm -> Mul -> MatMul
    //    claims HcPost -> RmsNorm instead of letting RmsNormQkv steal RmsNorm.
    for (OpId oid = 0; oid < ops_.size(); ++oid) {
        if (!is_unfused(ops_[oid])) continue;
        if (try_fuse_chain2(oid, consumers, view_children, RegionKind::HcPostNormPack,
                            is_hc_post, is_rms_norm)) continue;
    }
    // 3) Standalone 3-op RmsNormQkv (when RmsNorm is not preceded by HcPost).
    for (OpId oid = 0; oid < ops_.size(); ++oid) {
        if (!is_unfused(ops_[oid])) continue;
        if (try_fuse_chain3(oid, consumers, view_children, RegionKind::RmsNormQkv,
                            is_rms_norm, is_mul, is_matmul)) continue;
    }
    // 4) Remaining 2-op patterns.
    for (OpId oid = 0; oid < ops_.size(); ++oid) {
        if (!is_unfused(ops_[oid])) continue;
        if (try_fuse_chain2(oid, consumers, view_children, RegionKind::RmsNormQkv,
                            is_rms_norm, is_matmul)) continue;
        if (try_fuse_chain2(oid, consumers, view_children, RegionKind::ConvGdnNorm,
                            is_conv1d, is_unary_act)) continue;
        if (try_fuse_chain2(oid, consumers, view_children, RegionKind::IndexerTopK,
                            is_indexer, is_topk)) continue;
        if (try_fuse_chain2(oid, consumers, view_children, RegionKind::FlashAttnGate,
                            is_flash_attn, is_fa_gate)) continue;
    }

    // Protect any tensor referenced by a live view alias from elision.
    // Repeat to a fixed point so dead internal view nodes inside a region
    // uncover their single-consumer parent bridge tensors for elision.
    auto rebuild_live_views = [&](std::vector<bool> & has_live_view) {
        has_live_view.assign(tensors_.size(), false);
        for (const IrTensor & t : tensors_) {
            if (t.is_view_of == kInvalidTensorId || t.dead) continue;
            if (t.first_op == kInvalidOpId && !t.is_output) continue;
            TensorId cur = t.is_view_of;
            for (size_t steps = 0; cur < tensors_.size() && steps <= tensors_.size(); ++steps) {
                has_live_view[cur] = true;
                if (tensors_[cur].is_view_of == kInvalidTensorId) break;
                cur = tensors_[cur].is_view_of;
            }
        }
    };

    std::vector<bool> has_live_view;
    bool changed = true;
    while (changed) {
        changed = false;
        rebuild_live_views(has_live_view);
        for (IrRegion & reg : regions_) {
            for (OpId oid : reg.ops) {
                for (TensorId out_id : ops_[oid].outputs) {
                    if (out_id >= tensors_.size()) continue;
                    IrTensor & t = tensors_[out_id];
                    if (t.is_external || t.is_output || t.dead || has_live_view[out_id]) continue;
                    if (t.producer == kInvalidOpId || !contains_op(reg.ops, t.producer)) continue;
                    const auto & cons = consumers[out_id];
                    if (cons.empty()) continue;
                    bool all_in_region = true;
                    for (OpId cid : cons) {
                        if (!contains_op(reg.ops, cid)) { all_in_region = false; break; }
                    }
                    if (!all_in_region) continue;
                    if (t.is_view_of != kInvalidTensorId) {
                        // Internal single-consumer view node: mark dead (no byte accounting).
                        t.dead = true;
                        t.buffer_offset = kUnassignedOffset;
                        changed = true;
                    } else if (is_elidable_bridge(out_id, reg.ops, consumers, has_live_view)) {
                        t.dead = true;
                        t.buffer_offset = kUnassignedOffset;
                        reg.elided_bytes += aligned_size(t, eff_align);
                        changed = true;
                    }
                }
            }
        }
    }

    compute_lifetimes();
    return regions_.size();
}

uint64_t IrGraph::find_best_fit_offset(uint64_t size, uint64_t alignment, OpId first_op,
                                       OpId last_op, const std::vector<TensorId> & placed) const {
    struct Span { uint64_t off, sz; };
    std::vector<Span> busy;
    for (TensorId pid : placed) {
        const IrTensor & p = tensors_[pid];
        if (intervals_overlap(first_op, last_op, p.first_op, p.last_op)) {
            busy.push_back({p.buffer_offset, aligned_size(p, alignment)});
        }
    }
    if (busy.empty()) return 0;

    std::sort(busy.begin(), busy.end(), [](const Span & a, const Span & b) {
        return a.off != b.off ? a.off < b.off : a.sz < b.sz;
    });
    std::vector<Span> merged;
    for (const Span & b : busy) {
        if (merged.empty() || b.off > merged.back().off + merged.back().sz) {
            merged.push_back(b);
        } else {
            const uint64_t end = std::max(merged.back().off + merged.back().sz, b.off + b.sz);
            merged.back().sz = end - merged.back().off;
        }
    }

    uint64_t best_off = kUnassignedOffset, best_waste = std::numeric_limits<uint64_t>::max();
    uint64_t cursor = 0;
    for (const Span & b : merged) {
        const uint64_t cand = align_up(cursor, alignment);
        if (cand + size <= b.off) {
            const uint64_t waste = b.off - (cand + size);
            if (waste < best_waste) { best_waste = waste; best_off = cand; }
        }
        cursor = std::max(cursor, b.off + b.sz);
    }
    return best_off != kUnassignedOffset ? best_off : align_up(cursor, alignment);
}

AllocStats IrGraph::allocate_buffers(size_t mall_budget_bytes, size_t align) {
    const uint64_t eff_align = align > 0 ? static_cast<uint64_t>(align) : kDefaultAlignBytes;
    if (eff_align != last_alloc_align_) {
        // Keep per-region elided_bytes consistent with the alignment used for allocation.
        for (IrRegion & reg : regions_) {
            reg.elided_bytes = 0;
            for (OpId oid : reg.ops) {
                for (TensorId out_id : ops_[oid].outputs) {
                    const IrTensor & t = tensors_[out_id];
                    if (t.dead && !t.is_external && t.is_view_of == kInvalidTensorId) {
                        reg.elided_bytes += aligned_size(t, eff_align);
                    }
                }
            }
        }
    }
    last_alloc_align_       = eff_align;
    last_mall_budget_bytes_ = mall_budget_bytes;

    compute_lifetimes();
    for (IrTensor & t : tensors_) { t.buffer_offset = kUnassignedOffset; t.is_mall_hot = false; }

    std::vector<uint64_t> refs(tensors_.size(), 0);
    for (const IrOp & op : ops_) {
        if (op.dead) continue;
        for (TensorId tid : op.inputs)  if (tid < tensors_.size()) ++refs[resolve_alias_root(tid)];
        for (TensorId tid : op.outputs) if (tid < tensors_.size()) ++refs[resolve_alias_root(tid)];
    }

    AllocStats stats{};
    std::vector<TensorId> live_roots;
    for (const IrTensor & t : tensors_) {
        if (t.is_external || t.is_view_of != kInvalidTensorId || t.bytes == 0) continue;
        const uint64_t sz = aligned_size(t, eff_align);
        if (t.dead) { stats.naive_bytes += sz; stats.elided_bytes += sz; continue; }
        if (t.first_op == kInvalidOpId || t.last_op == kInvalidOpId) continue;
        stats.naive_bytes += sz;
        live_roots.push_back(t.id);
    }

    // MALL-hot tier: pinned first, shortest reuse span, highest traffic, then TensorId.
    std::vector<TensorId> mall_order = live_roots;
    std::sort(mall_order.begin(), mall_order.end(), [&](TensorId a, TensorId b) {
        const IrTensor & ta = tensors_[a], & tb = tensors_[b];
        if (ta.mall_pinned != tb.mall_pinned) return ta.mall_pinned > tb.mall_pinned;
        const uint64_t span_a = static_cast<uint64_t>(ta.last_op - ta.first_op + 1);
        const uint64_t span_b = static_cast<uint64_t>(tb.last_op - tb.first_op + 1);
        if (span_a != span_b) return span_a < span_b;
        const uint64_t tr_a = refs[a] * aligned_size(ta, eff_align);
        const uint64_t tr_b = refs[b] * aligned_size(tb, eff_align);
        if (tr_a != tr_b) return tr_a > tr_b;
        return a < b;
    });

    std::vector<TensorId> mall_placed, dram_cands, dram_placed;
    uint64_t mall_peak = 0, dram_peak = 0;
    for (TensorId tid : mall_order) {
        IrTensor & t = tensors_[tid];
        const uint64_t sz = aligned_size(t, eff_align);
        const uint64_t ta = std::max<uint64_t>(t.align, eff_align);
        const uint64_t off = find_best_fit_offset(sz, ta, t.first_op, t.last_op, mall_placed);
        if (off + sz <= static_cast<uint64_t>(mall_budget_bytes)) {
            t.buffer_offset = off;
            t.is_mall_hot = true;
            mall_placed.push_back(tid);
            mall_peak = std::max(mall_peak, off + sz);
        } else {
            dram_cands.push_back(tid);
        }
    }

    // Streaming DRAM/GTT tier: descending-size best-fit interval reuse after MALL pool.
    std::sort(dram_cands.begin(), dram_cands.end(), [&](TensorId a, TensorId b) {
        const uint64_t sa = aligned_size(tensors_[a], eff_align);
        const uint64_t sb = aligned_size(tensors_[b], eff_align);
        if (sa != sb) return sa > sb;
        if (tensors_[a].first_op != tensors_[b].first_op) {
            return tensors_[a].first_op < tensors_[b].first_op;
        }
        return a < b;
    });
    uint64_t max_dram_align = eff_align;
    for (TensorId tid : dram_cands) {
        max_dram_align = std::max<uint64_t>(max_dram_align, tensors_[tid].align);
    }
    const uint64_t dram_base = align_up(mall_peak, max_dram_align);
    for (TensorId tid : dram_cands) {
        IrTensor & t = tensors_[tid];
        const uint64_t sz = aligned_size(t, eff_align);
        const uint64_t ta = std::max<uint64_t>(t.align, eff_align);
        const uint64_t rel = find_best_fit_offset(sz, ta, t.first_op, t.last_op, dram_placed);
        t.buffer_offset = rel;
        dram_placed.push_back(tid);
        dram_peak = std::max(dram_peak, rel + sz);
    }
    for (TensorId tid : dram_placed) tensors_[tid].buffer_offset += dram_base;

    // Propagate final offsets to live non-external views.
    for (IrTensor & t : tensors_) {
        if (t.is_external || t.dead || t.is_view_of == kInvalidTensorId) continue;
        const TensorId root_id = resolve_alias_root(t.id);
        if (root_id >= tensors_.size() || tensors_[root_id].buffer_offset == kUnassignedOffset) {
            continue;
        }
        uint64_t total_off = 0;
        TensorId cur = t.id;
        for (size_t steps = 0; cur < tensors_.size() && tensors_[cur].is_view_of != kInvalidTensorId &&
             steps <= tensors_.size(); ++steps) {
            total_off += tensors_[cur].view_offset;
            cur = tensors_[cur].is_view_of;
        }
        t.buffer_offset = tensors_[root_id].buffer_offset + total_off;
        t.is_mall_hot = tensors_[root_id].is_mall_hot;
    }

    stats.mall_hot_bytes = mall_peak;
    stats.peak_bytes     = dram_peak > 0 ? dram_base + dram_peak : mall_peak;
    const uint64_t live  = stats.naive_bytes >= stats.elided_bytes
                               ? stats.naive_bytes - stats.elided_bytes : 0;
    stats.reused_bytes   = live >= stats.peak_bytes ? live - stats.peak_bytes : 0;
    stats.savings_pct    = stats.naive_bytes > 0
                               ? (stats.naive_bytes >= stats.peak_bytes
                                      ? 100.0 * static_cast<double>(stats.naive_bytes - stats.peak_bytes) /
                                            static_cast<double>(stats.naive_bytes)
                                      : -100.0 * static_cast<double>(stats.peak_bytes - stats.naive_bytes) /
                                            static_cast<double>(stats.naive_bytes))
                               : 0.0;
    last_stats_ = stats;
    return stats;
}

bool IrGraph::verify_allocation(std::string * error_out) const {
    auto fail = [&](const std::string & msg) {
        if (error_out) *error_out = msg;
        return false;
    };

    std::vector<TensorId> roots;
    for (const IrTensor & t : tensors_) {
        if (t.is_external || t.dead) {
            if (t.buffer_offset != kUnassignedOffset) {
                return fail("external/dead tensor unexpectedly assigned offset");
            }
            continue;
        }
        if (t.is_view_of != kInvalidTensorId) {
            if (t.first_op == kInvalidOpId || t.last_op == kInvalidOpId) continue;
            const IrTensor & root = tensors_[resolve_alias_root(t.id)];
            if (root.dead || root.buffer_offset == kUnassignedOffset) {
                return fail("view aliases unallocated root");
            }
            if (root.first_op > t.first_op || root.last_op < t.last_op) {
                return fail("view lifetime escapes root lifetime");
            }
            continue;
        }
        if (t.bytes == 0 || t.first_op == kInvalidOpId || t.last_op == kInvalidOpId) continue;
        if (t.buffer_offset == kUnassignedOffset) return fail("live tensor unassigned");
        const uint64_t eff_align = std::max<uint64_t>(t.align, last_alloc_align_);
        if (eff_align > 1u && (t.buffer_offset % eff_align) != 0u) return fail("misaligned offset");
        if (t.buffer_offset + aligned_size(t, last_alloc_align_) > last_stats_.peak_bytes) {
            return fail("tensor exceeds peak_bytes");
        }
        roots.push_back(t.id);
    }

    if (last_stats_.mall_hot_bytes > static_cast<uint64_t>(last_mall_budget_bytes_)) {
        return fail("mall_hot_bytes exceeds mall_budget_bytes");
    }

    for (size_t i = 0; i < roots.size(); ++i) {
        const IrTensor & a = tensors_[roots[i]];
        const uint64_t a0 = a.buffer_offset, a1 = a0 + aligned_size(a, last_alloc_align_);
        for (size_t j = i + 1; j < roots.size(); ++j) {
            const IrTensor & b = tensors_[roots[j]];
            if (!intervals_overlap(a.first_op, a.last_op, b.first_op, b.last_op)) continue;
            const uint64_t b0 = b.buffer_offset, b1 = b0 + aligned_size(b, last_alloc_align_);
            if (a0 < b1 && b0 < a1) {
                std::ostringstream os;
                os << "overlap tensor " << a.id << " [" << a0 << "," << a1 << ") vs tensor "
                   << b.id << " [" << b0 << "," << b1 << ")";
                return fail(os.str());
            }
        }
    }
    return true;
}

}  // namespace kfd_v4
