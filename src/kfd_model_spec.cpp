#include "kfd_model_spec.h"

#include <algorithm>
#include <cstdio>

namespace kfd_v2 {

static inline void fnv1a_mix(uint64_t& h, const void* p, size_t n) noexcept {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
}

std::string KfdKernelSpec::canonical_key() const {
    char buf[256];
    std::snprintf(
        buf, sizeof(buf),
        "%s|%s|%s|K=%u|N=%u|S=%u|E=%u|U=%u|M=%u|T=%u|%s",
        op.c_str(), quant_fmt.c_str(), mem_role.c_str(),
        K, N, row_stride_b, n_experts, n_used, masked, tile, stride_mode.c_str());
    return std::string(buf);
}

KfdModelSpec::KfdModelSpec(std::string model_name, KfdHwProfile hw)
    : model_name_(std::move(model_name)), hw_(std::move(hw)) {}

void KfdModelSpec::add_spec(const KfdKernelSpec& spec) {
    const std::string key = spec.canonical_key();
    for (const auto& existing : specs_) {
        if (existing.canonical_key() == key) return;
    }
    specs_.push_back(spec);
}

void KfdModelSpec::add_dual_residency(const KfdKernelSpec& base_spec) {
    KfdKernelSpec mall = base_spec;
    mall.mem_role = "MALL_PIN";
    add_spec(mall);

    KfdKernelSpec cold = base_spec;
    cold.mem_role = "STREAM_COLD";
    add_spec(cold);
}

uint64_t KfdModelSpec::model_key() const noexcept {
    std::vector<std::string> keys;
    keys.reserve(specs_.size());
    for (const auto& s : specs_) keys.push_back(s.canonical_key());
    std::sort(keys.begin(), keys.end());

    uint64_t h = hw_.fingerprint();
    fnv1a_mix(h, model_name_.data(), model_name_.size());
    for (const auto& k : keys) {
        fnv1a_mix(h, k.data(), k.size());
        const char sep = '\n';
        fnv1a_mix(h, &sep, 1);
    }
    return h;
}

std::string KfdModelSpec::model_key_hex() const {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(model_key()));
    return std::string(buf);
}

std::string KfdModelSpec::to_json() const {
    std::string out;
    out.reserve(512 + specs_.size() * 256);
    out += "{\n";
    out += "  \"model_name\": \"" + model_name_ + "\",\n";
    out += "  \"model_key\": \"" + model_key_hex() + "\",\n";
    out += "  \"hw_fingerprint\": \"" + hw_.fingerprint_hex() + "\",\n";
    out += "  \"specs\": [\n";
    for (size_t i = 0; i < specs_.size(); ++i) {
        const auto& s = specs_[i];
        char buf[512];
        std::snprintf(
            buf, sizeof(buf),
            "    {\"op\": \"%s\", \"quant_fmt\": \"%s\", \"mem_role\": \"%s\", "
            "\"K\": %u, \"N\": %u, \"row_stride_b\": %u, \"n_experts\": %u, "
            "\"n_used\": %u, \"masked\": %u, \"tile\": %u, \"stride_mode\": \"%s\"}%s\n",
            s.op.c_str(), s.quant_fmt.c_str(), s.mem_role.c_str(),
            s.K, s.N, s.row_stride_b, s.n_experts,
            s.n_used, s.masked, s.tile, s.stride_mode.c_str(),
            (i + 1 < specs_.size()) ? "," : "");
        out += buf;
    }
    out += "  ]\n}\n";
    return out;
}

} // namespace kfd_v2
