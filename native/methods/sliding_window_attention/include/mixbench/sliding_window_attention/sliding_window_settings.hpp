#pragma once

#include <string>

namespace mixbench::sliding_window_attention {

// E0.3 (#25): causal softmax attention in which query i reads only the window_size keys
// j with 0 <= i - j < window_size (itself included). It is the fair fixed-cost baseline every
// sub-quadratic mixer is measured against: the same pretrained projections as softmax, an O(n * w) kernel.
//
// #30 adds attention sinks (StreamingLLM, arXiv:2309.17453): the first sink_token_count positions stay
// visible to every later query beside its band, because pretrained GPT-2 parks a large share of its
// attention mass on the first tokens and a plain window drops them. The visible set of query i is
// {j : 0 <= i - j < window_size} union {j : j < sink_token_count, j <= i}; cost stays O(n * (w + s)).
// 0 sinks is the plain window, bit for bit.
struct SlidingWindowSettings {
  int window_size = 0;
  int sink_token_count = 0;
};

// Parses the text of `methods.sliding_window`: required `window_size` (a positive integer) and optional
// `sink_tokens` (an integer >= 0, default 0). Unknown keys, a missing window, a non-positive window or a
// negative sink count throw std::invalid_argument naming the key.
SlidingWindowSettings parse_sliding_window_section(const std::string& section_yaml);

}  // namespace mixbench::sliding_window_attention
