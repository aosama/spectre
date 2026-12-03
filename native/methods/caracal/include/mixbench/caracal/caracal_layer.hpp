#pragma once

#include <mlx/mlx.h>

#include "mixbench/caracal/caracal_config.hpp"
#include "mixbench/caracal/caracal_parameters.hpp"

namespace mixbench::caracal {

// Step 1 on its own: out[b, t, c] = sum_{k = 0}^{2} tap_weights[c, k] * hidden_states[b, t - 2 + k, c],
// with positions before 0 read as zero. hidden_states (B, n, d_model) and
// tap_weights (d_model, 3), oldest tap first, so the last tap multiplies the
// current token. Throws std::invalid_argument for other shapes.
mlx::core::array causal_depthwise_convolution(const mlx::core::array& hidden_states, const mlx::core::array& tap_weights,
                                              mlx::core::StreamOrDevice stream = {});

// The Multi-Head Fourier mixer of Caracal (arXiv:2605.00292), hidden_states
// (B, n, d_model) -> (B, n, d_model):
//
//   1. depthwise causal Conv1d, 3 taps, left-padded by 2, no bias
//   2. LayerNorm
//   3. value stream  v = x W_V + b_V
//   4. gate stream   g = W_G2 (SiLU (x W_G1)) + b_G2, W_G2 block-diagonal per head
//   5. per channel   r_t = sum_{j <= t} v_j * g_{t - j}   (layer_config.convolution)
//   6. output Linear
//
// The gate stream is the convolution kernel: lag k uses the gate at absolute
// position k, so there is no softmax, normalization or positional encoding.
// Causal: output t reads inputs at positions <= t only. (Token 0 sets g_0, so a
// change there reaches every later output; that is the causal direction, not a leak.)
// Throws std::invalid_argument for inconsistent shapes between config,
// parameters and input.
mlx::core::array caracal_layer_forward(const CaracalLayerConfig& layer_config, const CaracalLayerParameters& parameters,
                                       const mlx::core::array& hidden_states, mlx::core::StreamOrDevice stream = {});

// Steps 1-5 only: r (B, n, d_model), the mixed channels before the output Linear.
// caracal_layer_forward is this followed by step 6; the output calibration reads
// it to fit the output projection without running the layer twice.
// Throws std::invalid_argument as caracal_layer_forward does.
mlx::core::array caracal_mixed_channels(const CaracalLayerConfig& layer_config, const CaracalLayerParameters& parameters,
                                        const mlx::core::array& hidden_states, mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::caracal
