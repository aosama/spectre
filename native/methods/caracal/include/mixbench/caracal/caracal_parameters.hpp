#pragma once

#include <string>

#include <mlx/mlx.h>

#include "mixbench/caracal/caracal_config.hpp"
#include "mixbench/named_parameters.hpp"

namespace mixbench::caracal {

// Trainable tensors of one Multi-Head Fourier layer. Linear weights are stored
// (in, out) and applied as `x @ W`, as everywhere in the bench.
struct CaracalLayerParameters {
  mlx::core::array pre_convolution_weight;  // (d_model, 3): per-channel taps, oldest first, no bias
  mlx::core::array inner_norm_weight;       // (d_model)
  mlx::core::array inner_norm_bias;         // (d_model)
  mlx::core::array value_weight;            // (d_model, d_model): W_V
  mlx::core::array value_bias;              // (d_model)
  mlx::core::array gate_input_weight;       // (d_model, d_model): W_G1
  mlx::core::array gate_output_weight;      // (head_count, head_width, head_width): W_G2, one block per head
  mlx::core::array gate_output_bias;        // (d_model)
  mlx::core::array output_weight;           // (d_model, d_model)
  mlx::core::array output_bias;             // (d_model)
};

// Names relative to a layer, for example `value_weight`; callers add a prefix such as `blocks.3.mixer.`.
NamedParameters to_named_parameters(const CaracalLayerParameters& parameters);

// Builds the layer view from named tensors found under `prefix`, checking each
// shape against the config. Throws std::invalid_argument naming the offending parameter.
CaracalLayerParameters caracal_layer_parameters_from_named(const NamedParameters& named_parameters,
                                                           const std::string& prefix,
                                                           const CaracalLayerConfig& layer_config);

// A fresh layer. The pre-convolution starts as the identity tap [0, 0, 1], the
// inner LayerNorm as (1, 0), and the gate stream as small normals with zero bias.
// The value and output projections are placeholders drawn uniform on
// +-1/sqrt(d_model) with zero bias (PyTorch's nn.Linear default, as
// fan_in_uniform documents); the transplant overwrites them with GPT-2's tensors.
CaracalLayerParameters make_caracal_layer_parameters(const CaracalLayerConfig& layer_config, unsigned seed,
                                                     mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::caracal
