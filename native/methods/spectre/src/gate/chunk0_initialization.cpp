#include "mixbench/spectre/chunk0_initialization.hpp"

#include <stdexcept>
#include <string>

namespace mx = mlx::core;

namespace mixbench::spectre {

SpectralGateParameters initialize_gate_from_empty_prefix(const SpectralGateParameters& parameters,
                                                         int causal_chunk_count,
                                                         mx::StreamOrDevice stream) {
  if (causal_chunk_count < 2) {
    throw std::invalid_argument("chunk-0 initialization requires causal_chunk_count >= 2, got " +
                                std::to_string(causal_chunk_count));
  }
  if (parameters.layer_norm_weight.ndim() != 2) {
    throw std::invalid_argument("gate parameters must carry a leading head axis");
  }
  const int head_count = parameters.layer_norm_weight.shape(0);
  const int d_head = parameters.layer_norm_weight.shape(1);
  const mx::array empty_prefix_descriptor = mx::zeros({head_count, 1, d_head}, mx::float32, stream);
  // (H, 1, 2F) -> (H, 2F): the logits before modReLU, which stays in the gate and keeps training.
  const mx::array chunk_zero_logits =
      mx::squeeze(compute_gate_logits(parameters, empty_prefix_descriptor, stream), 1, stream);

  SpectralGateParameters initialized = parameters;
  initialized.output_weight = mx::zeros_like(parameters.output_weight, stream);
  initialized.output_bias = chunk_zero_logits;
  return initialized;
}

}  // namespace mixbench::spectre
