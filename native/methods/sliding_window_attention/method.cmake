# Sliding-window softmax attention (#25, E0.3): the fixed-window baseline, built from block-banded tiles,
# with optional attention sinks (#30).
list(APPEND MIXBENCH_METHOD_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/src/sliding_window_settings.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/banded_attention.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/sliding_window_attention.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/sliding_window_decode_state.cpp)
list(APPEND MIXBENCH_METHOD_INCLUDE_DIRECTORIES ${CMAKE_CURRENT_LIST_DIR}/include)

# The oracle is plain C++ with no MLX in it, like every method's (Issue #5, trap 12).
add_library(sliding_window_test_oracles STATIC ${CMAKE_CURRENT_LIST_DIR}/tests/oracles/dense_window_reference.cpp)
target_include_directories(sliding_window_test_oracles PUBLIC ${CMAKE_CURRENT_LIST_DIR}/tests/oracles)
target_link_libraries(sliding_window_test_oracles PRIVATE mixbench_warnings)
list(APPEND MIXBENCH_TEST_LIBRARIES sliding_window_test_oracles)

list(APPEND MIXBENCH_UNIT_TEST_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_sliding_window_settings.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_banded_attention.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_sliding_window_attention.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_sliding_window_decode_state.cpp)
list(APPEND MIXBENCH_COMPONENT_TEST_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/tests/component/test_sliding_window_gradients.cpp)
