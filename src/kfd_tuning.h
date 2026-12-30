#pragma once

#include <string>

// Runtime dispatch knobs for the ggml-kfd backend.
//
// Loaded from an optional key=value file (GGML_KFD_CONFIG) and environment
// overrides:
//   GGML_KFD_ELEM=auto|scalar|v4
//
// Config file example:
//   elem = auto
struct KfdTuning {
    enum class ElemMode { Auto, Scalar, Vec4 };

    ElemMode elem_mode = ElemMode::Auto;

    static KfdTuning load();
};
