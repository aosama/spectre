#pragma once

#include <mlx/mlx.h>

#include "mixbench/gated_deltanet/gated_delta_parameters.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"

namespace mixbench::gated_deltanet {

// Everything the gated delta rule reads, per head and token, for a whole sequence:
//   S_t = alpha_t S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T,   o_t = S_t q_t
// (Gated DeltaNet, arXiv:2412.06464, Eq. 10). The decay is carried as log(alpha) because every
// later use is a sum of logs (a cumulative decay), and a product of alphas underflows in float32.
struct DeltaRuleSequence {
  mlx::core::array queries;          // (B, H, N, d_k): unit length times the per-head readout scale
  mlx::core::array keys;             // (B, H, N, d_k): unit length
  mlx::core::array values;           // (B, H, N, d_v)
  mlx::core::array log_decays;       // (B, H, N): log(alpha) <= 0
  mlx::core::array write_strengths;  // (B, H, N): beta in [0, 1]
};

// The two scalar gates of every head and token, (B, H, N) each.
struct TokenGates {
  mlx::core::array log_decays;       // -exp(A_log) * softplus(x W_a + dt_bias)
  mlx::core::array write_strengths;  // sigmoid(x W_b + b_beta)
};

// Added under the square root of the L2 norm, as flash-linear-attention does: a zero query or key
// then maps to zero instead of NaN, and the gradient stays finite there.
constexpr float kUnitLengthEpsilon = 1e-6f;

// x / sqrt(sum(x^2) + eps) over the last axis.
mlx::core::array unit_length_rows(const mlx::core::array& head_vectors, mlx::core::StreamOrDevice stream = {});

// Gates from the mixer input normalized_hidden (B, N, d_model). Throws std::invalid_argument when the
// input is not rank 3 or its width does not match the gate weights.
TokenGates token_gates(const GatedDeltaParameters& gate_parameters, const mlx::core::array& normalized_hidden,
                       mlx::core::StreamOrDevice stream = {});

// GPT-2's per-head q, k, v plus the gates -> the rule's inputs: q and k at unit length, q times the
// readout scale of its head. Throws std::invalid_argument for mismatched shapes.
DeltaRuleSequence delta_rule_sequence(const softmax_attention::AttentionHeads& attention_heads,
                                      const TokenGates& token_gate_values, const mlx::core::array& readout_scale,
                                      mlx::core::StreamOrDevice stream = {});

// 2 * sigmoid(x W_g), (B, N, d_model): exactly 1 everywhere while W_g = 0, so a fresh layer's output
// is the ungated rule's output, and the gate can still both damp and amplify a channel later.
mlx::core::array output_gate_factors(const mlx::core::array& output_gate_weight,
                                     const mlx::core::array& normalized_hidden,
                                     mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::gated_deltanet
