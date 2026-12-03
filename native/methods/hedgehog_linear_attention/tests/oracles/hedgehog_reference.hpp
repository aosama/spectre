#pragma once

// Plain-C++ double-precision references for the Hedgehog mixer. NO MLX in here
// (Issue #5, trap 12): the oracle must not share a code path with what it checks.
// Everything is a direct O(N^2) evaluation of the formulas with explicit index
// sets: no prefix sums, no chunks, no masks.
#include <vector>

namespace hedgehog_oracle {

// One head. Row-major: queries and keys are token_count x key_width, values are
// token_count x value_width, the feature maps are key_width x key_width.
struct HeadInputs {
  int token_count = 0;
  int key_width = 0;
  int value_width = 0;
  std::vector<double> queries;
  std::vector<double> keys;
  std::vector<double> values;
  std::vector<double> query_feature_map;
  std::vector<double> key_feature_map;
  double window_gate_logit = 0.0;
  int window_size = 0;
  // Attention sinks (#30): positions < sink_token_count join the softmax set and leave the linear set.
  int sink_token_count = 0;
  // Added to every window logit; Eq. 6 must not depend on it (the maximum c_n moves with it).
  double window_logit_shift = 0.0;
};

// phi(x) = [softmax(x W), softmax(-x W)] floored at 1e-12, for one row x.
std::vector<double> feature_map_row(const std::vector<double>& row, const std::vector<double>& feature_map);

// LoLCATs Eq. 6 at one query position: softmax set {max(0, n-w+1)..n} union {j < s, j <= n},
// linear set {s..n-w}, c_n the maximum over the softmax set.
std::vector<double> hybrid_output_row(const HeadInputs& inputs, int query_position);

// Eq. 6 at every position, token_count x value_width.
std::vector<double> hybrid_output(const HeadInputs& inputs);

// Exact causal softmax attention, separate from the hybrid code: the reference for "window >= N".
std::vector<double> causal_softmax_output(const HeadInputs& inputs);

}  // namespace hedgehog_oracle
