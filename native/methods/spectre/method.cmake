# SPECTRE (arXiv:2502.18394) with this repo's causal R10/R11 gate.
list(APPEND MIXBENCH_METHOD_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/src/config/config_types.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/config/yaml_config_loader.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/mixing/chunk_layout.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/mixing/causal_query_pool.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/mixing/causal_convolution.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/gate/modrelu.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/gate/v1_spectral_gate.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/gate/chunk0_initialization.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/layer/spectre_layer.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/decode/causal_decode_state.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/mixer/spectre_mixer.cpp)
list(APPEND MIXBENCH_METHOD_INCLUDE_DIRECTORIES ${CMAKE_CURRENT_LIST_DIR}/include)

# Oracles are plain C++ with NO MLX dependency (Issue #5, trap 12): they must
# not share code paths with what they check.
add_library(spectre_test_oracles STATIC ${CMAKE_CURRENT_LIST_DIR}/tests/oracles/naive_reference.cpp)
target_include_directories(spectre_test_oracles PUBLIC ${CMAKE_CURRENT_LIST_DIR}/tests/oracles)
target_link_libraries(spectre_test_oracles PRIVATE mixbench_warnings)
list(APPEND MIXBENCH_TEST_LIBRARIES spectre_test_oracles)
list(APPEND MIXBENCH_TEST_DEFINITIONS
  SPECTRE_FIXTURE_DIR="${CMAKE_CURRENT_LIST_DIR}/tests/fixtures")

list(APPEND MIXBENCH_UNIT_TEST_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_config_types.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_yaml_config_loader.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_chunk_layout.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_causal_query_pool.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_causal_convolution.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_modrelu.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_v1_spectral_gate.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_chunk0_initialization.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_spectre_layer.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_causal_decode_state.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_spectre_mixer.cpp)
list(APPEND MIXBENCH_COMPONENT_TEST_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/tests/component/test_spectre_layer_parity.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/component/test_spectre_layer_gradients.cpp)
list(APPEND MIXBENCH_PERFORMANCE_MEASUREMENT_TEST_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_causal_decode_timing.cpp)
