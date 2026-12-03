#pragma once

#include <string>

namespace mixbench::caracal {

// Width of the depthwise causal pre-convolution, fixed by the paper's design
// (arXiv:2605.00292): each channel sees itself and the two tokens before it.
constexpr int kPreConvolutionTapCount = 3;

// One Multi-Head Fourier layer. The heads only shape the gate stream (W_G2 is
// block-diagonal per head); the mixing itself is per channel.
struct CaracalLayerConfig {
  int d_model = 0;
  int head_count = 0;
  // Standard deviation of the fresh W_G1 and W_G2 weights. Small, so a new layer
  // starts close to zero output and does not shock the frozen backbone.
  float gate_init_stddev = 0.02f;

  int head_width() const { return d_model / head_count; }
};

// Throws std::invalid_argument describing the first violated rule.
void validate_caracal_layer_config(const CaracalLayerConfig& layer_config);

// Parses the text of `methods.caracal`: required d_model and head_count,
// optional gate_init_stddev. Unknown keys, missing keys, wrong value types and
// rule violations throw std::invalid_argument.
CaracalLayerConfig parse_caracal_method_section(const std::string& section_yaml);

}  // namespace mixbench::caracal
