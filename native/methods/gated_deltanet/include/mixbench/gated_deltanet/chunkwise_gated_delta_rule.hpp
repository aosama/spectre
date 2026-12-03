#pragma once

#include <mlx/mlx.h>

#include "mixbench/gated_deltanet/head_transitions.hpp"
#include "mixbench/gated_deltanet/inter_chunk_state_carrier.hpp"

namespace mixbench::gated_deltanet {

// Outputs of the rule over a whole sequence, and the state it leaves behind.
struct DeltaRuleOutputs {
  mlx::core::array outputs;      // (B, H, N, d_v): o_t = S_t q_t
  mlx::core::array final_state;  // (B, H, d_k, d_v): S_N transposed, the state a decoder would continue from
};

// Whether the gate values are read back and checked before the rule runs. The check needs a host
// round trip, which in a training forward is one GPU synchronisation per layer; the mixer forms its
// gates as -exp(.) * softplus(.) <= 0 and sigmoid(.) in [0, 1], so it skips it.
enum class GateValueCheck { Checked, Unchecked };

// Throws std::invalid_argument unless every log decay is finite and <= 0 and every write strength
// is finite and in [0, 1]. Evaluates both arrays.
void require_valid_gate_values(const mlx::core::array& log_decays, const mlx::core::array& write_strengths);

// The gated delta rule in its chunkwise (WY / UT) form: O(N * C * d + N * d^2) work and
// O((N / C) * C^2) intermediate memory, sequential only over the N / C chunks. The sequence is
// cut into chunks of chunk_size tokens (or one chunk of N when N < chunk_size, the same result
// without a padded C x C solve); a ragged tail is padded with alpha = 1, beta = 0 and zero
// q, k, v, which leaves the state unchanged and sits after every real token.
// Throws std::invalid_argument for chunk_size < 1, N < 1, mismatched shapes, or (when checked)
// gate values outside their domain.
DeltaRuleOutputs chunkwise_gated_delta_rule(const DeltaRuleSequence& sequence, int chunk_size,
                                            GateValueCheck gate_value_check,
                                            const InterChunkStateCarrier& state_carrier,
                                            mlx::core::StreamOrDevice stream = {});

// The same with the single-state carrier of Gated DeltaNet.
DeltaRuleOutputs chunkwise_gated_delta_rule(const DeltaRuleSequence& sequence, int chunk_size,
                                            GateValueCheck gate_value_check = GateValueCheck::Checked,
                                            mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::gated_deltanet
