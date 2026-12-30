#ifndef KFD_IR_H
#define KFD_IR_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace kfd_v4 {

using TensorId = uint32_t;
using OpId     = uint32_t;
using RegionId = uint32_t;

inline constexpr TensorId kInvalidTensorId        = std::numeric_limits<TensorId>::max();
inline constexpr OpId     kInvalidOpId            = std::numeric_limits<OpId>::max();
inline constexpr RegionId kInvalidRegionId        = std::numeric_limits<RegionId>::max();
inline constexpr uint64_t kUnassignedOffset       = std::numeric_limits<uint64_t>::max();
inline constexpr uint64_t kDefaultAlignBytes      = 256u;
inline constexpr size_t   kDefaultMallBudgetBytes = size_t{30} << 20;

enum class DType : uint8_t {
    F32, F16, BF16, I32, Q8_0, Q4_K, Q6_K, MXFP4, MXFP4_CM64_E2, MXFP4_CM64_E3,
    Opaque,
};

enum class OpKind : uint8_t {
    Input, Weight, MatMul, MatMulId, Norm, RmsNorm, Rope, UnaryAct,
    Conv1d, RecurrenceGdn, RecurrenceGdp, Indexer, TopK,
    SparseFlashAttn, FlashAttn, HcRead, HcWrite, HcPost,
    Add, Mul, Concat, View, Output,
    Other, GetRows, SetRows, Cpy, Cont, Fill, SoftMax, Scale,
    SsmConv, SsmScan, TopKMask, Cast,
    Pad, Glu, Div, SumRows, Clamp, Argsort, Repeat,
};

enum OpFlags : uint32_t {
    kOpFlagNone      = 0u,
    kOpFlagMoeGrp4Ok = 1u << 0,  // MatMulId satisfies MXFP4, k%64==0, n%64==0, n_experts>=64
};

enum class RegionKind : uint8_t {
    None, RmsNormQkv, HcPostNormPack, HcTripleQuad,
    MoeUpActDownGrp4, ConvGdnNorm, IndexerTopK, FlashAttnGate,
};

struct IrTensor {
    TensorId id = kInvalidTensorId;
    std::array<int64_t, 4>  ne = {1, 1, 1, 1};
    std::array<uint64_t, 4> nb = {0, 0, 0, 0};
    DType    dtype         = DType::F32;
    uint64_t bytes         = 0;
    uint64_t align         = kDefaultAlignBytes;
    bool     is_external   = false;
    bool     is_output     = false;
    TensorId is_view_of    = kInvalidTensorId;
    uint64_t view_offset   = 0;
    OpId     first_op      = kInvalidOpId;
    OpId     last_op       = kInvalidOpId;
    bool     mall_pinned   = false;
    bool     is_mall_hot   = false;
    bool     dead          = false;
    OpId     producer      = kInvalidOpId;
    uint64_t buffer_offset = kUnassignedOffset;
};

struct IrOp {
    OpId     id        = kInvalidOpId;
    OpKind   kind      = OpKind::Input;
    std::vector<TensorId> inputs;
    std::vector<TensorId> outputs;
    RegionId region_id = kInvalidRegionId;
    uint32_t flags     = kOpFlagNone;
    bool     dead      = false;
};

struct IrRegion {
    RegionId   id           = kInvalidRegionId;
    RegionKind kind         = RegionKind::None;
    std::vector<OpId> ops;
    uint64_t   elided_bytes = 0;
};

struct AllocStats {
    uint64_t naive_bytes    = 0;
    uint64_t reused_bytes   = 0;
    uint64_t elided_bytes   = 0;
    uint64_t mall_hot_bytes = 0;
    uint64_t peak_bytes     = 0;
    double   savings_pct    = 0.0;
};

const char * dtype_name(DType dt);
const char * op_kind_name(OpKind kind);
const char * region_kind_name(RegionKind kind);

uint64_t align_up(uint64_t value, uint64_t alignment);
uint64_t tensor_nbytes(DType dt, const std::array<int64_t, 4> & ne);
std::array<uint64_t, 4> default_strides(DType dt, const std::array<int64_t, 4> & ne);

std::string format_stats(const AllocStats & stats);

class IrGraph {
public:
    TensorId add_tensor(const std::array<int64_t, 4> & ne, DType dtype,
                        bool is_external = false, bool is_output = false,
                        bool mall_pinned = false, uint64_t align = kDefaultAlignBytes);
    TensorId add_view(TensorId parent, const std::array<int64_t, 4> & ne, DType dtype,
                      uint64_t view_offset = 0, bool is_output = false);
    OpId     add_op(OpKind kind, std::vector<TensorId> inputs, std::vector<TensorId> outputs,
                    uint32_t flags = kOpFlagNone);

    void       compute_lifetimes();
    size_t     fuse_regions(size_t align = kDefaultAlignBytes);
    AllocStats allocate_buffers(size_t mall_budget_bytes = kDefaultMallBudgetBytes,
                                size_t align             = kDefaultAlignBytes);
    bool       verify_allocation(std::string * error_out = nullptr) const;

    const std::vector<IrTensor> & tensors() const { return tensors_; }
    const std::vector<IrOp> &     ops() const     { return ops_; }
    const std::vector<IrRegion> & regions() const { return regions_; }
    const IrTensor & tensor(TensorId id) const    { return tensors_.at(id); }
    IrTensor &       tensor(TensorId id)          { return tensors_.at(id); }
    const IrOp &     op(OpId id) const            { return ops_.at(id); }
    const IrRegion & region(RegionId id) const    { return regions_.at(id); }
    const AllocStats & last_stats() const         { return last_stats_; }

    TensorId resolve_alias_root(TensorId id) const;
    size_t   count_regions(RegionKind kind) const;

private:
    using KindPred = bool (*)(OpKind);

    struct PassthroughTarget {
        OpId              consumer_op = kInvalidOpId;
        TensorId          input_tid   = kInvalidTensorId;
        std::vector<OpId> hops;
    };

    void     rebuild_consumers(std::vector<std::vector<OpId>> & consumers) const;
    bool     is_single_consumer_passthrough_tensor(
                 TensorId tid, const std::vector<std::vector<OpId>> & consumers) const;
    TensorId unwrap_passthrough_tensor(
                 TensorId tid, const std::vector<std::vector<OpId>> & consumers) const;
    void     collect_next_through_passthrough(
                 TensorId start_tid, const std::vector<std::vector<OpId>> & consumers,
                 const std::vector<std::vector<TensorId>> & view_children,
                 const std::vector<OpId> & exclude_ops,
                 std::vector<PassthroughTarget> & out) const;
    bool     is_elidable_bridge(TensorId tid, const std::vector<OpId> & region_ops,
                                const std::vector<std::vector<OpId>> & consumers,
                                const std::vector<bool> & has_live_view) const;
    RegionId create_region(RegionKind kind, std::vector<OpId> member_ops);
    bool     try_fuse_chain2(OpId op_id, const std::vector<std::vector<OpId>> & consumers,
                             const std::vector<std::vector<TensorId>> & view_children,
                             RegionKind kind, KindPred p0, KindPred p1);
    bool     try_fuse_chain3(OpId op_id, const std::vector<std::vector<OpId>> & consumers,
                             const std::vector<std::vector<TensorId>> & view_children,
                             RegionKind kind, KindPred p0, KindPred p1, KindPred p2);
    bool     is_self_mul(const IrOp & op,
                         const std::vector<std::vector<OpId>> & consumers) const;
    bool     try_fuse_moe_grp4(OpId op_id, const std::vector<std::vector<OpId>> & consumers,
                               const std::vector<std::vector<TensorId>> & view_children);
    bool     try_fuse_conv_gdn_norm(OpId op_id, const std::vector<std::vector<OpId>> & consumers,
                                    const std::vector<std::vector<TensorId>> & view_children);
    bool     is_moe_grp4_eligible(const IrOp & op) const;
    bool     try_fuse_hc_triple_quad(OpId op_id,
                                     const std::vector<std::vector<OpId>> & consumers,
                                     const std::vector<std::vector<TensorId>> & view_children);
    uint64_t find_best_fit_offset(uint64_t size, uint64_t alignment, OpId first_op,
                                  OpId last_op, const std::vector<TensorId> & placed) const;
    uint64_t aligned_size(const IrTensor & t, uint64_t default_align) const;

    std::vector<IrTensor> tensors_;
    std::vector<IrOp>     ops_;
    std::vector<IrRegion> regions_;
    AllocStats            last_stats_{};
    uint64_t              last_alloc_align_       = kDefaultAlignBytes;
    size_t                last_mall_budget_bytes_ = kDefaultMallBudgetBytes;
};

}  // namespace kfd_v4

#endif  // KFD_IR_H
