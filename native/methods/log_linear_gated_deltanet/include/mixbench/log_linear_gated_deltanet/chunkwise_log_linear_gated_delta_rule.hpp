#pragma once

#include <mlx/mlx.h>

#include "mixbench/gated_deltanet/chunkwise_gated_delta_rule.hpp"
#include "mixbench/gated_deltanet/head_transitions.hpp"

namespace mixbench::log_linear_gated_deltanet {

// Log-linear Gated DeltaNet (arXiv:2506.04761, Sec. 3.3-3.4), per head: every Fenwick level keeps its
// own state, every level takes E2's transition alpha_t (I - beta_t k_t k_t^T), the write
// beta_t v_t k_t^T enters level 0, and o_t = sum_l lambda_t^(l) S_t^(l) q_t. Equivalently, with
// D_ts = beta_s k_s^T A_{s+1} ... A_t q_t the Gated DeltaNet attention matrix,
//   o_t = sum_{s <= t} lambda_t^(level(t, s)) D_ts v_s,
// which is the paper's O = ((Q K^T o L)(I + K K^T o (L - I))^-1 o M^S o M^H) V: the level weights
// multiply the whole delta-rule matrix, after the triangular inverse.
//
// Chunkwise form, reusing E2's units: per chunk, D = (Q K^T o Gamma) A diag(beta) from E2's local
// solve, and the intra-chunk output is (D o Lambda) V with Lambda the gathered level weights
// (level_masks.hpp); the carried part is E2's chunk terms through the Fenwick carrier
// (fenwick_state_carrier.hpp). With every lambda = 1 this is E2's rule, with the products only
// associated differently.
//
// level_weights is (B, H, N, L), lambda >= 0, with L >= bit_length(N - 1) + 1 (extra levels are never
// read). chunk_size must be a power of two so chunks align with the buckets; as in E2, N < chunk_size
// runs one chunk of N tokens and a ragged tail is padded with identity transitions.
// Returns the outputs and the final state summed over the levels (equal to E2's final state).
// Throws std::invalid_argument for a chunk size that is not a power of two, mismatched shapes, too
// few levels, or (when checked) gate values outside their domain.
gated_deltanet::DeltaRuleOutputs chunkwise_log_linear_gated_delta_rule(
    const gated_deltanet::DeltaRuleSequence& sequence, const mlx::core::array& level_weights, int chunk_size,
    gated_deltanet::GateValueCheck gate_value_check = gated_deltanet::GateValueCheck::Checked,
    mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::log_linear_gated_deltanet
