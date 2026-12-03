#pragma once

#include <string>

namespace mixbench::sliding_window_attention {

// E0.3 (#25): causal softmax attention in which query i reads only the window_size keys
// j with 0 <= i - j < window_size (itself included). It is the fair fixed-cost baseline every
// sub-quadratic mixer is measured against: the same pretrained projections as softmax, an O(n * w) kernel.
struct SlidingWindowSettings {
  int window_size = 0;
};

// Parses the text of `methods.sliding_window`: one required key, `window_size` (a positive integer).
// Unknown keys, a missing key or a non-positive size throw std::invalid_argument naming the key.
SlidingWindowSettings parse_sliding_window_section(const std::string& section_yaml);

}  // namespace mixbench::sliding_window_attention
