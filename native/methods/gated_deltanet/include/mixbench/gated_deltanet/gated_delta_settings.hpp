#pragma once

#include <string>

namespace mixbench::gated_deltanet {

// The text of `methods.gated_delta`. d_model, the head count and the head width come from the
// GPT-2 weights, so they are not repeated here and cannot disagree with them. Every key is optional.
struct GatedDeltaSettings {
  // Tokens per chunk of the chunkwise (WY / UT) training form. The result does not depend on it
  // beyond float32 rounding; it trades the C x C intra-chunk work against the sequential
  // inter-chunk loop. 64 matches the head width, which keeps every matmul square.
  int chunk_size = 64;
  // With W_a = 0 each head starts with a fixed decay alpha; its half-life (alpha^h = 1/2) is spread
  // log-uniformly over the heads between these two token counts, so some heads start local and
  // others start close to a plain running sum.
  double shortest_half_life_tokens = 16.0;
  double longest_half_life_tokens = 1024.0;
  // beta = sigmoid(W_b x + b_beta) starts here (W_b = 0). It must lie strictly inside (0, 1)
  // because b_beta = log(beta / (1 - beta)).
  double initial_write_strength = 0.5;
  // The per-head factor on the unit-length query. 1 reads a stored value back at its own size.
  double initial_readout_scale = 1.0;
};

// Throws std::invalid_argument for a chunk below 1, a non-positive or inverted half-life range,
// a write strength outside (0, 1) or a non-positive readout scale.
void validate_gated_delta_settings(const GatedDeltaSettings& settings);

// Parses the text of `methods.gated_delta` (`{}` gives the defaults). Unknown keys, wrong types and
// rule violations throw std::invalid_argument.
GatedDeltaSettings parse_gated_delta_method_section(const std::string& section_yaml);

}  // namespace mixbench::gated_deltanet
