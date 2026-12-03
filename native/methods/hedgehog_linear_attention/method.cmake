# Hedgehog linear attention plus a sliding softmax window (LoLCATs Eq. 6, arXiv:2410.10254).
list(APPEND MIXBENCH_METHOD_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/src/config/hedgehog_settings.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/feature_map/feature_map.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/parameters/hedgehog_head_parameters.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/layout/head_layout.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/attention/chunkwise_hybrid_attention.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/decode/hedgehog_decode_state.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/mixer/hedgehog_mixer.cpp)
list(APPEND MIXBENCH_METHOD_INCLUDE_DIRECTORIES ${CMAKE_CURRENT_LIST_DIR}/include)

# The oracle is plain C++ with NO MLX dependency (Issue #5, trap 12): it must not
# share a code path with what it checks. The support header, which does use MLX
# arrays, lives apart from it and is header-only.
add_library(hedgehog_test_oracles STATIC ${CMAKE_CURRENT_LIST_DIR}/tests/oracles/hedgehog_reference.cpp)
target_include_directories(hedgehog_test_oracles PUBLIC
  ${CMAKE_CURRENT_LIST_DIR}/tests/oracles ${CMAKE_CURRENT_LIST_DIR}/tests/support)
target_link_libraries(hedgehog_test_oracles PRIVATE mixbench_warnings)
list(APPEND MIXBENCH_TEST_LIBRARIES hedgehog_test_oracles)

list(APPEND MIXBENCH_UNIT_TEST_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_hedgehog_settings.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_feature_map.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_chunkwise_hybrid_attention.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_hedgehog_decode_state.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_hedgehog_mixer.cpp)
list(APPEND MIXBENCH_COMPONENT_TEST_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/tests/component/test_hedgehog_gradients.cpp)
