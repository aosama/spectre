# Log-linear Gated DeltaNet (arXiv:2506.04761), converted from the E2 Gated DeltaNet model (Issue #29).
# It reuses E2's units through their seams (gates, chunk-local solve, readout, chunk state terms,
# the carrier and decode interfaces) and adds only the Fenwick levels, the lambda projection, the
# Fenwick carrier and the cascade decode state.
list(APPEND MIXBENCH_METHOD_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/src/levels/fenwick_levels.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/levels/level_masks.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/config/log_linear_gated_delta_settings.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/parameters/level_mix_parameters.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/state/fenwick_cascade.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/state/fenwick_state_carrier.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/kernel/chunkwise_log_linear_gated_delta_rule.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/decode/log_linear_decode_state.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/mixer/log_linear_gated_delta_mixer.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/lift/gated_delta_checkpoint_lift.cpp)
list(APPEND MIXBENCH_METHOD_INCLUDE_DIRECTORIES ${CMAKE_CURRENT_LIST_DIR}/include)

# The oracle is plain C++ with NO MLX dependency (Issue #5, trap 12). It reads E2's HeadSequence, so
# it links E2's oracle library for that header and nothing else.
add_library(log_linear_gated_delta_test_oracles STATIC
  ${CMAKE_CURRENT_LIST_DIR}/tests/oracles/log_linear_gated_delta_reference.cpp)
target_include_directories(log_linear_gated_delta_test_oracles PUBLIC
  ${CMAKE_CURRENT_LIST_DIR}/tests/oracles ${CMAKE_CURRENT_LIST_DIR}/tests/support)
target_link_libraries(log_linear_gated_delta_test_oracles PUBLIC gated_delta_test_oracles PRIVATE mixbench_warnings)
list(APPEND MIXBENCH_TEST_LIBRARIES log_linear_gated_delta_test_oracles)

list(APPEND MIXBENCH_UNIT_TEST_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_fenwick_levels.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_log_linear_gated_delta_settings.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_level_mix_parameters.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_fenwick_state_carrier.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_chunkwise_log_linear_gated_delta_rule.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_log_linear_decode_state.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_log_linear_gated_delta_mixer.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_gated_delta_checkpoint_lift.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_log_linear_gated_delta_recipes.cpp)
list(APPEND MIXBENCH_COMPONENT_TEST_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/tests/component/test_log_linear_gated_delta_gradients.cpp)
list(APPEND MIXBENCH_PERFORMANCE_TEST_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/tests/performance/test_fenwick_state_carrier_scaling.cpp)

# Turns a converted E2 checkpoint into E3's starting point (gated_delta_checkpoint_lift.hpp).
# mixbench_core is defined after the methods are included; CMake resolves the name at generation.
add_executable(mixbench_lift_gated_delta_checkpoint ${CMAKE_CURRENT_LIST_DIR}/apps/mixbench_lift_gated_delta_checkpoint.cpp)
target_link_libraries(mixbench_lift_gated_delta_checkpoint PRIVATE mixbench_core mixbench_warnings)
