#pragma once

#include <string>

#include <mlx/mlx.h>

#include "mixbench/spectre/config_types.hpp"
#include "mixbench/named_parameters.hpp"
#include "mixbench/spectre/v1_spectral_gate.hpp"

namespace mixbench::spectre {

// Trainable tensors of one multi-head SPECTRE layer (Issue #5, T1.5). H heads of width
// d_head = d_model / H share single concatenated projections, head-major along the
// columns, so q and v are each ONE matmul (trap 4: a per-head einsum against the
// activations materializes a ~77 GB intermediate in PyTorch). Linear weights are
// stored (in, out) and applied as `x @ W`.
struct SpectreLayerParameters {
  mlx::core::array query_weight;   // (d_model, H * d_head)
  mlx::core::array query_bias;     // (H * d_head)
  mlx::core::array value_weight;   // (d_model, H * d_head)
  mlx::core::array value_bias;     // (H * d_head)
  mlx::core::array output_weight;  // (d_model, d_model)
  mlx::core::array output_bias;    // (d_model)
  SpectralGateParameters gate;     // per-head tensors with a leading H axis
};

// Checks the config and that every parameter shape matches it, including the
// gate's 2 * (n_fft / 2 + 1) output width: irfft(n = n_fft) would otherwise
// silently pad or truncate a gate trained for another n_fft.
// Throws std::invalid_argument on any mismatch.
void validate_spectre_layer_parameters(const SpectreLayerConfig& layer_config, const SpectreLayerParameters& parameters);

// Names relative to a layer, for example `query_weight` and `gate.output_bias`;
// callers add a prefix such as `layers.3.mixer.`.
NamedParameters to_named_parameters(const SpectreLayerParameters& parameters);

// Builds the layer view from named tensors found under `prefix`, checking each
// shape against the config. Throws std::invalid_argument naming the offending parameter.
SpectreLayerParameters spectre_layer_parameters_from_named(const NamedParameters& named_parameters,
                                                           const std::string& prefix,
                                                           const SpectreLayerConfig& layer_config);

// Fresh parameters: Xavier-uniform q/v projections, zero biases, an all-pass gate
// (constant, so tests must randomize it; trap 2) and a default-initialized output projection.
SpectreLayerParameters make_spectre_layer_parameters(const SpectreLayerConfig& layer_config, unsigned seed,
                                                     mlx::core::StreamOrDevice stream = {});

// hidden_states (B, n, d_model) -> (B, n, d_model).
//   q, v projections -> per-chunk pooled queries -> gate -> irfft(n = n_fft) kernels
//   -> chunked causal convolution of v -> output projection.
// Causal when layer_config.gate_pooling is CausalPrefixMean. Throws std::invalid_argument
// for inconsistent shapes between the config, the parameters and the input.
mlx::core::array spectre_layer_forward(const SpectreLayerConfig& layer_config,
                                       const SpectreLayerParameters& parameters,
                                       const mlx::core::array& hidden_states,
                                       mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::spectre
