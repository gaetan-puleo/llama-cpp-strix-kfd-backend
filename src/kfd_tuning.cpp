#include "kfd_tuning.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace {

std::string trim(const std::string& value) {
    size_t first = 0;
    while (first < value.size() &&
           std::isspace(static_cast<unsigned char>(value[first]))) {
        ++first;
    }
    size_t last = value.size();
    while (last > first &&
           std::isspace(static_cast<unsigned char>(value[last - 1]))) {
        --last;
    }
    return value.substr(first, last - first);
}

std::string lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return value;
}

void apply_value(KfdTuning& tuning, const std::string& key, const std::string& raw_value) {
    const std::string value = lower(trim(raw_value));
    if (key == "elem" || key == "elem_mode") {
        if (value == "scalar" || value == "scalar1") {
            tuning.elem_mode = KfdTuning::ElemMode::Scalar;
        } else if (value == "v4" || value == "vec4" || value == "vector4") {
            tuning.elem_mode = KfdTuning::ElemMode::Vec4;
        } else if (value == "auto") {
            tuning.elem_mode = KfdTuning::ElemMode::Auto;
        }
    } else if (key == "matmul" || key == "matmul_mode") {
        if (value == "lane0" || value == "scalar") {
            tuning.matmul_mode = KfdTuning::MatmulMode::Lane0;
        } else if (value == "wave32" || value == "wave" || value == "t32") {
            tuning.matmul_mode = KfdTuning::MatmulMode::Wave32;
        } else if (value == "auto") {
            tuning.matmul_mode = KfdTuning::MatmulMode::Auto;
        }
    } else if (key == "bench_warmup") {
        try {
            tuning.bench_warmup = std::max(0, std::stoi(value));
        } catch (...) {
        }
    } else if (key == "bench_iters") {
        try {
            tuning.bench_iters = std::max(1, std::stoi(value));
        } catch (...) {
        }
    }
}

} // namespace

KfdTuning KfdTuning::load() {
    KfdTuning tuning;

    const char* config_path = std::getenv("GGML_KFD_CONFIG");
    if (config_path && config_path[0]) {
        std::ifstream file(config_path);
        std::string line;
        while (std::getline(file, line)) {
            const size_t comment = line.find('#');
            if (comment != std::string::npos) {
                line.erase(comment);
            }
            const size_t equals = line.find('=');
            if (equals == std::string::npos) {
                continue;
            }
            const std::string key = lower(trim(line.substr(0, equals)));
            const std::string value = trim(line.substr(equals + 1));
            apply_value(tuning, key, value);
        }
    }

    const struct {
        const char* env_name;
        const char* key;
    } env_overrides[] = {
        {"GGML_KFD_ELEM", "elem"},
        {"GGML_KFD_MATMUL", "matmul"},
        {"GGML_KFD_BENCH_WARMUP", "bench_warmup"},
        {"GGML_KFD_BENCH_ITERS", "bench_iters"},
    };
    for (const auto& entry : env_overrides) {
        const char* value = std::getenv(entry.env_name);
        if (value && value[0]) {
            apply_value(tuning, entry.key, value);
        }
    }
    return tuning;
}
