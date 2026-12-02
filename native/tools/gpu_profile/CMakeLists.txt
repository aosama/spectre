# GPU kernel profiling of a mixbench method with the MLX performance profiler.
#
# This is a standalone tool, not part of mixbench's main build, because the
# profiler is a separate repo built in its own tree. It links two prebuilt
# static libraries — mixbench_core (the SPECTRE layer and mixer registry) and
# the profiler's mlx_perf — plus MLX and yaml-cpp, and compiles the harness in
# ../../apps/mixbench_gpu_profile.cpp.
#
# Configure + build (all paths default to this machine's standard locations;
# override any with -D...):
#   cmake -S native/tools/gpu_profile -B native/tools/gpu_profile/build
#   cmake --build native/tools/gpu_profile/build
# Run:
#   native/tools/gpu_profile/build/mixbench_gpu_profile --output-dir runs/gpu_profile

cmake_minimum_required(VERSION 3.24)
project(mixbench_gpu_profile CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Hold the harness to the same bar as mixbench_core.
add_compile_options(-Wall -Wextra -Wpedantic)

# --- MLX: the same prefix mixbench was built against ---
# find_package(MLX CONFIG) carries the `mlx` target with its include and link
# setup, so both static libs resolve their MLX symbols from this one import.
set(MIXBENCH_GPU_PROFILE_MLX_DIR "" CACHE PATH "MLX install prefix (contains include/, lib/, share/cmake/MLX)")
if(MIXBENCH_GPU_PROFILE_MLX_DIR)
  find_package(MLX 0.32 CONFIG REQUIRED HINTS "${MIXBENCH_GPU_PROFILE_MLX_DIR}/share/cmake/MLX")
else()
  find_package(MLX 0.32 CONFIG REQUIRED)
endif()

# --- The MLX performance profiler, built separately ---
# The measurement C++ API lives in the profiler's private src/ headers (its
# source tree), while libmlx_perf.a is produced in its build tree; both are
# needed here, so they are two separate roots.
set(MIXBENCH_GPU_PROFILE_MLX_PERF_SRC "" CACHE PATH "MLX performance profiler SOURCE tree (contains src/ headers)")
set(MIXBENCH_GPU_PROFILE_MLX_PERF_BUILD "" CACHE PATH "MLX performance profiler BUILD tree (contains libmlx_perf.a)")
if(NOT EXISTS "${MIXBENCH_GPU_PROFILE_MLX_PERF_SRC}/src/graph_factory.h")
  message(FATAL_ERROR "no profiler src/ at ${MIXBENCH_GPU_PROFILE_MLX_PERF_SRC}/src/graph_factory.h")
endif()
if(NOT EXISTS "${MIXBENCH_GPU_PROFILE_MLX_PERF_BUILD}/libmlx_perf.a")
  message(FATAL_ERROR
    "no libmlx_perf.a at ${MIXBENCH_GPU_PROFILE_MLX_PERF_BUILD}/libmlx_perf.a\n"
    "  build the profiler, or pass -DMIXBENCH_GPU_PROFILE_MLX_PERF_SRC=<src> -DMIXBENCH_GPU_PROFILE_MLX_PERF_BUILD=<build>")
endif()
add_library(mlx_perf STATIC IMPORTED)
set_target_properties(mlx_perf PROPERTIES IMPORTED_LOCATION "${MIXBENCH_GPU_PROFILE_MLX_PERF_BUILD}/libmlx_perf.a")

# --- yaml-cpp: mixbench_core's only non-MLX dependency ---
set(MIXBENCH_GPU_PROFILE_BUILD_DIR "" CACHE PATH "mixbench build tree (ci or dev)")
set(MIXBENCH_GPU_PROFILE_YAML_CPP_LIB "${MIXBENCH_GPU_PROFILE_BUILD_DIR}/_deps/yaml-cpp-build/libyaml-cpp.a"
  CACHE FILEPATH "path to libyaml-cpp.a")
set(MIXBENCH_GPU_PROFILE_YAML_CPP_INCLUDE "${MIXBENCH_GPU_PROFILE_BUILD_DIR}/_deps/yaml-cpp-src/include"
  CACHE PATH "path to yaml-cpp headers")
if(NOT EXISTS "${MIXBENCH_GPU_PROFILE_YAML_CPP_LIB}")
  message(FATAL_ERROR "no libyaml-cpp.a at ${MIXBENCH_GPU_PROFILE_YAML_CPP_LIB}")
endif()
add_library(yaml_cpp STATIC IMPORTED)
set_target_properties(yaml_cpp PROPERTIES IMPORTED_LOCATION "${MIXBENCH_GPU_PROFILE_YAML_CPP_LIB}")

# --- mixbench_core: the SPECTRE layer and mixer registry ---
set(MIXBENCH_GPU_PROFILE_CORE_LIB "${MIXBENCH_GPU_PROFILE_BUILD_DIR}/libmixbench_core.a"
  CACHE FILEPATH "path to libmixbench_core.a")
if(NOT EXISTS "${MIXBENCH_GPU_PROFILE_CORE_LIB}")
  message(FATAL_ERROR "no libmixbench_core.a at ${MIXBENCH_GPU_PROFILE_CORE_LIB}")
endif()
add_library(mixbench_core STATIC IMPORTED)
set_target_properties(mixbench_core PROPERTIES IMPORTED_LOCATION "${MIXBENCH_GPU_PROFILE_CORE_LIB}")

# --- The harness ---
# Imported static libs do not propagate their include or link dependencies, so
# the executable carries every include path and the full link order itself:
# the two static libs first (they reference MLX and yaml-cpp, which follow).
add_executable(mixbench_gpu_profile ../../apps/mixbench_gpu_profile.cpp)
target_include_directories(mixbench_gpu_profile PRIVATE
  "${MIXBENCH_GPU_PROFILE_MLX_PERF_SRC}/src"
  "${MIXBENCH_GPU_PROFILE_MLX_PERF_BUILD}/generated/include"
  "${MIXBENCH_GPU_PROFILE_YAML_CPP_INCLUDE}"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../methods/softmax_attention/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../methods/spectre/include")
target_link_libraries(mixbench_gpu_profile PRIVATE
  mixbench_core
  mlx_perf
  yaml_cpp
  mlx
  # The profiler's GPU device-facts probe reads the IOKit registry. The
  # -framework flag form (not the bare name) is passed verbatim to the linker,
  # which avoids CMake turning it into a -l<name> library lookup.
  "-framework IOKit"
  "-framework CoreFoundation")
