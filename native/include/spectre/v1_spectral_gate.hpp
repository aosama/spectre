#pragma once

#include <mlx/mlx.h>

namespace spectre {

// Parameters of the v1 spectral gate for H heads at once (Issue #5, T1.3).
//
//   LayerNorm -> Linear -> GELU(tanh) -> Linear(2F) -> interleave -> modReLU
//
// Every tensor has a leading head axis. Linear weights are stored (in, out) and
// used as `x @ W`, matching how the layer's q/v projections are used; the
// Python reference stores nn.Linear weights as (out, in), so fixtures are
// exported already transposed (trap 8). F = n_fft / 2 + 1.
struct SpectralGateParameters {
  mlx::core::array layer_norm_weight;  // (H, d)
  mlx::core::array layer_norm_bias;    // (H, d)
  mlx::core::array hidden_weight;      // (H, d, hidden)
  mlx::core::array hidden_bias;        // (H, hidden)
  mlx::core::array output_weight;      // (H, hidden, 2F)
  mlx::core::array output_bias;        // (H, 2F)
  mlx::core::array modrelu_bias;       // (H, F)
};

// GELU, tanh approximation (Hendrycks and Gimpel), as the Python reference uses.
mlx::core::array gelu_tanh(const mlx::core::array& activations, mlx::core::StreamOrDevice stream = {});

// All-pass initialization: output weight 0, output bias 1 at even indices (real
// parts) and 0 at odd (imaginary parts), modReLU bias 0, LayerNorm identity.
// The gate then emits g = 1 + 0j for any input, so a freshly transplanted layer
// starts close to the original model. NOTE: that makes the gate constant, so a
// causality test on it is vacuous; tests must randomize output_weight (trap 2).
// Hidden-layer weights are drawn uniformly from +-1/sqrt(fan_in) with the given seed.
SpectralGateParameters make_all_pass_gate_parameters(int head_count, int d_head, int gate_hidden_width,
                                                     int n_fft, unsigned seed,
                                                     mlx::core::StreamOrDevice stream = {});

// pooled_queries (H, M, d) -> the gate MLP's output before interleaving and
// modReLU, shaped (H, M, 2F). Throws std::invalid_argument on inconsistent shapes.
mlx::core::array compute_gate_logits(const SpectralGateParameters& parameters,
                                     const mlx::core::array& pooled_queries,
                                     mlx::core::StreamOrDevice stream = {});

// pooled_queries (H, M, d) -> spectral gate (H, M, F) complex64.
// The 2F outputs are interleaved: real parts at even indices, imaginary at odd
// (trap 6). Throws std::invalid_argument on inconsistent shapes.
mlx::core::array compute_spectral_gate(const SpectralGateParameters& parameters,
                                       const mlx::core::array& pooled_queries,
                                       mlx::core::StreamOrDevice stream = {});

}  // namespace spectre
