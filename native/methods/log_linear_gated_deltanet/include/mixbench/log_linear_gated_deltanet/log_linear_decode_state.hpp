#pragma once

#include <mlx/mlx.h>

#include "mixbench/gated_deltanet/gated_delta_decode_state.hpp"

namespace mixbench::log_linear_gated_deltanet {

// Token-by-token log-linear Gated DeltaNet behind E2's decode interface. Per head it keeps L states,
// h^(l) = S^(l) transposed (d_k x d_v), and for token t with z = lowest_set_bit(t):
//   1. cascade (t > 0): h^(z+1) <- sum_{l <= z+1} h^(l), h^(0..z) <- 0   (fenwick_cascade.hpp);
//   2. E2's transition on every level: h^(l) <- alpha (I - beta k k^T) h^(l);
//   3. the write into level 0: h^(0) <- h^(0) + beta k v^T;
//   o = sum_l lambda^(l) h^(l)^T q, with lambda from DecodeTokenInputs::level_weights, (B, H, L).
// Memory is L states per head: about 24.75 MiB of float32 for GPT-2 small at L = 11 (1024 tokens),
// against E2's 2.25 MiB and softmax's 72 MiB KV cache; the cost per token is O(L d_k d_v).
// L levels hold 2^(L-1) tokens; the next step is rejected. Each step evaluates the new states, so
// the lazy graph does not grow across tokens.
class LogLinearDecodeState final : public gated_deltanet::RecurrentDecodeState {
 public:
  // Throws std::invalid_argument for a non-positive size, or a level count outside [1, 30].
  LogLinearDecodeState(int batch_size, int head_count, int key_width, int value_width, int level_count,
                       mlx::core::StreamOrDevice stream = {});

  // Throws std::invalid_argument, without advancing, for wrong shapes, missing level weights, gate
  // values outside their domain, or a full level set.
  mlx::core::array step(const gated_deltanet::DecodeTokenInputs& token) override;
  int tokens_seen() const override { return tokens_seen_; }
  // (B, H, L, d_k, d_v); their sum over L is E2's state for the same tokens.
  const mlx::core::array& level_states() const { return level_states_; }

 private:
  void require_step_allowed(const gated_deltanet::DecodeTokenInputs& token) const;

  int batch_size_;
  int head_count_;
  int key_width_;
  int value_width_;
  int level_count_;
  mlx::core::StreamOrDevice stream_;
  int tokens_seen_ = 0;
  mlx::core::array level_states_;
};

}  // namespace mixbench::log_linear_gated_deltanet
