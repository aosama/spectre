#pragma once

#include <mlx/mlx.h>

#include "mixbench/hedgehog_linear_attention/hedgehog_head_parameters.hpp"

namespace mixbench::hedgehog_linear_attention {

// Token-by-token decoding of one Hedgehog layer's heads. It reproduces
// hedgehog_attention at every position at a per-token cost of
// O(w * d + d_phi * d), independent of how many tokens came before.
//
// State per head: a ring of the last w keys and values (the softmax window, the
// current token included), S (d_phi x d_value) and z (d_phi), the running sums of
// phi(k) v^T and phi(k) over every key that has left the window, and the count of
// tokens seen. When the window is full, the oldest key and value are evicted into
// S and z through phi_k, exactly the set {j <= n - w} the forward uses.
//
// With s attention sinks (#30) the first s keys and values are also kept for good:
// an evicted sink does not enter S and z, and token n reads the ring plus the
// sinks p <= n - w the ring no longer holds, the forward's sets exactly. The state
// grows by s keys and values, never with n.
//
// MLX arrays are immutable, so each step replaces the members and evaluates them,
// which stops the lazy graph from growing across tokens.
class HedgehogDecodeState {
 public:
  // Throws std::invalid_argument for window_size < 1, sink_token_count < 0, a non-positive batch
  // size or head width, or parameters whose shapes do not match head_width.
  HedgehogDecodeState(const HedgehogHeadParameters& head_parameters, int window_size, int sink_token_count,
                      int batch_size, int head_width, mlx::core::StreamOrDevice stream = {});

  // query, key, value (B, H, head_width) of the next position -> output (B, H, head_width).
  // Throws std::invalid_argument for a wrong shape.
  mlx::core::array step(const mlx::core::array& query, const mlx::core::array& key, const mlx::core::array& value);

  int tokens_seen() const { return tokens_seen_; }

 private:
  struct WindowSums {
    mlx::core::array numerator;    // (B, H, 1, d): sum exp(a - c) v over the filled ring slots
    mlx::core::array denominator;  // (B, H, 1, 1): sum exp(a - c)
  };
  WindowSums window_sums(const mlx::core::array& query_row) const;
  void evict_oldest_into_linear_state(int ring_slot);
  void store_token(const mlx::core::array& key, const mlx::core::array& value);

  HedgehogHeadParameters head_parameters_;
  int window_size_;
  int sink_token_count_;
  int batch_size_;
  int head_count_;
  int head_width_;
  mlx::core::StreamOrDevice stream_;
  int tokens_seen_ = 0;
  mlx::core::array key_ring_;      // (B, H, w, d): slot n mod w holds token n
  mlx::core::array value_ring_;    // (B, H, w, d)
  mlx::core::array linear_state_;  // (B, H, d_phi, d): S
  mlx::core::array linear_norm_;   // (B, H, d_phi): z
  mlx::core::array sink_keys_;     // (B, H, s, d): token p < s in row p
  mlx::core::array sink_values_;   // (B, H, s, d)
};

}  // namespace mixbench::hedgehog_linear_attention
