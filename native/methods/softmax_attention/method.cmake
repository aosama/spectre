# Causal softmax attention: GPT-2's own mixer and the O(n^2) baseline.
list(APPEND MIXBENCH_METHOD_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/src/softmax_attention.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/softmax_settings.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/softmax_reinitialization.cpp)
list(APPEND MIXBENCH_METHOD_INCLUDE_DIRECTORIES ${CMAKE_CURRENT_LIST_DIR}/include)
list(APPEND MIXBENCH_UNIT_TEST_SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_softmax_attention.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_softmax_settings.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_softmax_reinitialization.cpp)
