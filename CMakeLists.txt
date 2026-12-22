cmake_minimum_required(VERSION 3.20)
project(ggml_kfd LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(GGML_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp" CACHE PATH
    "Path to the llama.cpp/GGML source tree")
set(GGML_LIBRARY_DIR "" CACHE PATH
    "Optional directory containing libggml, libggml-base and libggml-cpu")

find_package(Python3 COMPONENTS Interpreter REQUIRED)
find_package(Threads REQUIRED)
if(EXISTS "/opt/rocm/llvm/bin/clang")
    set(GPU_CLANG "/opt/rocm/llvm/bin/clang" CACHE FILEPATH "AMDGPU clang compiler")
else()
    find_program(GPU_CLANG NAMES amdclang clang REQUIRED)
endif()

if(NOT EXISTS "${GGML_SOURCE_DIR}/ggml/include/ggml-backend.h")
    message(FATAL_ERROR
        "GGML_SOURCE_DIR must point to a llama.cpp source tree: ${GGML_SOURCE_DIR}")
endif()

set(KFD_SHARD_DIR "${CMAKE_CURRENT_BINARY_DIR}/kfd_shards")
set(KFD_KERNELS_HSACO "${CMAKE_CURRENT_BINARY_DIR}/kfd_kernels.hsaco")

set(KFD_KERNEL_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/generate.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/build_kernels.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/iq_tables.inc"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/quant_funcs.inc"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gen/__init__.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gen/common.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gen/elem.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gen/norm_rope.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gen/fa.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gen/wmma.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gen/moe.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gen/mv.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gen/ssm_gdn.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gen/conv.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gen/zip_mall.py"
)

add_custom_command(
    OUTPUT "${KFD_KERNELS_HSACO}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/build_kernels.py"
            --clang "${GPU_CLANG}"
            --out-hsaco "${KFD_KERNELS_HSACO}"
            --shard-dir "${KFD_SHARD_DIR}"
            --jobs 0
    DEPENDS ${KFD_KERNEL_SOURCES}
    COMMENT "Generating and compiling gfx1151 KFD kernels (parallel sharded)"
    VERBATIM
)
add_custom_target(kfd-kernels ALL DEPENDS "${KFD_KERNELS_HSACO}")

add_library(ggml-kfd SHARED
    src/ggml_kfd.cpp
    src/kfd_gemm.cpp
    src/kfd_moe.cpp
    src/kfd_fa.cpp
    src/kfd_elem.cpp
    src/kfd_graph.cpp
    src/kfd_runtime.cpp
    src/kfd_tuning.cpp
)
add_dependencies(ggml-kfd kfd-kernels)
target_compile_features(ggml-kfd PRIVATE cxx_std_17)
target_compile_options(ggml-kfd PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-mavx2 -Wall -Wextra -Werror>)
target_compile_definitions(ggml-kfd PRIVATE
    GGML_BACKEND_SHARED
    KFD_HSACO_PATH="${KFD_KERNELS_HSACO}"
)
target_include_directories(ggml-kfd SYSTEM PRIVATE
    "${GGML_SOURCE_DIR}/ggml/include"
    "${GGML_SOURCE_DIR}/ggml/src"
)
target_include_directories(ggml-kfd PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(ggml-kfd PRIVATE ${CMAKE_DL_LIBS} Threads::Threads)

set_target_properties(ggml-kfd PROPERTIES
    OUTPUT_NAME "ggml-kfd"
    PREFIX "lib"
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
)

# Optional: link against an existing GGML build. Without it, the shared
# library is built with unresolved GGML symbols, resolved by the host process.
if(GGML_LIBRARY_DIR)
    target_link_directories(ggml-kfd PRIVATE "${GGML_LIBRARY_DIR}")
    target_link_libraries(ggml-kfd PRIVATE ggml ggml-base)
endif()

add_executable(kfd-runtime-test
    tests/test_kfd.cpp
    src/kfd_runtime.cpp
)
target_compile_features(kfd-runtime-test PRIVATE cxx_std_17)
target_include_directories(kfd-runtime-test PRIVATE src)
target_link_libraries(kfd-runtime-test PRIVATE Threads::Threads)
add_dependencies(kfd-runtime-test kfd-kernels)

add_executable(kfd-custom-test
    tests/test_custom_kernels.cpp
    src/kfd_runtime.cpp
)
target_compile_features(kfd-custom-test PRIVATE cxx_std_17)
target_include_directories(kfd-custom-test PRIVATE src)
target_link_libraries(kfd-custom-test PRIVATE Threads::Threads)
add_dependencies(kfd-custom-test kfd-kernels)

add_executable(kfd-bench
    tools/kfd_bench.cpp
    src/kfd_runtime.cpp
    src/kfd_tuning.cpp
)
target_compile_features(kfd-bench PRIVATE cxx_std_17)
target_compile_definitions(kfd-bench PRIVATE KFD_HSACO_PATH="${KFD_KERNELS_HSACO}")
target_include_directories(kfd-bench PRIVATE src)
target_link_libraries(kfd-bench PRIVATE Threads::Threads)
add_dependencies(kfd-bench kfd-kernels)

if(GGML_LIBRARY_DIR)
    add_executable(test_ggml_kfd
        tests/test_ggml_backend.cpp
    )
    target_compile_features(test_ggml_kfd PRIVATE cxx_std_17)
    target_include_directories(test_ggml_kfd PRIVATE
        "${GGML_SOURCE_DIR}/ggml/include"
        "${GGML_SOURCE_DIR}/ggml/src"
    )
    target_link_directories(test_ggml_kfd PRIVATE "${GGML_LIBRARY_DIR}")
    target_link_libraries(test_ggml_kfd PRIVATE ggml ggml-base ggml-cpu ${CMAKE_DL_LIBS})
    set_target_properties(test_ggml_kfd PROPERTIES
        BUILD_RPATH "${GGML_LIBRARY_DIR}"
    )
    add_dependencies(test_ggml_kfd ggml-kfd)

    add_executable(test_kfd_ops
        tests/test_kfd_ops.cpp
    )
    target_compile_features(test_kfd_ops PRIVATE cxx_std_17)
    target_include_directories(test_kfd_ops PRIVATE
        "${GGML_SOURCE_DIR}/ggml/include"
        "${GGML_SOURCE_DIR}/ggml/src"
    )
    target_link_directories(test_kfd_ops PRIVATE "${GGML_LIBRARY_DIR}")
    target_link_libraries(test_kfd_ops PRIVATE ggml ggml-base ggml-cpu ${CMAKE_DL_LIBS})
    set_target_properties(test_kfd_ops PROPERTIES
        BUILD_RPATH "${GGML_LIBRARY_DIR}"
    )
    add_dependencies(test_kfd_ops ggml-kfd)

    add_executable(kfd-all-ops-bench
        tools/kfd_all_ops_bench.cpp
    )
    target_compile_features(kfd-all-ops-bench PRIVATE cxx_std_17)
    target_include_directories(kfd-all-ops-bench PRIVATE
        "${GGML_SOURCE_DIR}/ggml/include"
        "${GGML_SOURCE_DIR}/ggml/src"
    )
    target_link_directories(kfd-all-ops-bench PRIVATE "${GGML_LIBRARY_DIR}")
    target_link_libraries(kfd-all-ops-bench PRIVATE ggml ggml-base ggml-cpu ${CMAKE_DL_LIBS})
    set_target_properties(kfd-all-ops-bench PROPERTIES
        BUILD_RPATH "${GGML_LIBRARY_DIR}"
    )
    add_dependencies(kfd-all-ops-bench ggml-kfd)
endif()
