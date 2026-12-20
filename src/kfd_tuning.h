#pragma once

#include <string>

// Runtime dispatch knobs for the ggml-kfd backend.
//
// Loaded from an optional key=value file (GGML_KFD_CONFIG) and environment
// overrides:
//   GGML_KFD_ELEM=auto|scalar|v4
//   GGML_KFD_MATMUL=auto|lane0|wave32
//   GGML_KFD_BENCH_WARMUP=<int>
//   GGML_KFD_BENCH_ITERS=<int>
//
// Config file example:
//   elem = auto
//   matmul = wave32
//   bench_warmup = 5
//   bench_iters = 30
struct KfdTuning {
    enum class ElemMode { Auto, Scalar, Vec4 };
    enum class MatmulMode { Auto, Lane0, Wave32 };

    ElemMode elem_mode = ElemMode::Auto;
    MatmulMode matmul_mode = MatmulMode::Auto;
    int bench_warmup = 5;
    int bench_iters = 20;

    static KfdTuning load();
};
