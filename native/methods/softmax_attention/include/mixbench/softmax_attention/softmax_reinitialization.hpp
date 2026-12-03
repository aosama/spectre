#pragma once

#include <mlx/mlx.h>

#include "mixbench/gpt2_architecture.hpp"
#include "mixbench/named_parameters.hpp"

namespace mixbench::softmax_attention {

// Standard deviation of the re-initialized projections: GPT-2's own initializer scale.
inline constexpr float kReinitializedProjectionStandardDeviation = 0.02f;

// Replaces block `layer_index`'s qkv_weight and output_weight with N(0, 0.02) draws and both biases
// with zeros, in the shapes the architecture dictates. Deterministic for a (seed, layer) pair.
void reinitialize_attention_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                                  unsigned seed, mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::softmax_attention
