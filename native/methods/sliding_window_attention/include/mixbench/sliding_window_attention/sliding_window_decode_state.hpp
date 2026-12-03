#pragma once

#include <mlx/mlx.h>

namespace mixbench::sliding_window_attention {

// Token-by-token decoding of one sliding-window layer's heads (#30). It reproduces
// banded_causal_attention at every position with a cache of at most w + s keys and values, whatever
// the number of tokens that came before: this bounded cache is the reason to window a model at all.
//
// State per head: a ring of the last w keys and values (slot n mod w holds token n) and the first s
// keys and values, the attention sinks, kept for good. Token n reads the ring plus the sinks the ring
// no longer holds (p <= n - w), so each key is read exactly once, as in the forward kernel.
//
// MLX arrays are immutable, so each step replaces the members and evaluates them, which stops the
// lazy graph from growing across tokens.
class SlidingWindowDecodeState {
 public:
  // Throws std::invalid_argument for a window below 1, a negative sink count, or a non-positive
  // batch size, head count or head width.
  SlidingWindowDecodeState(int window_size, int sink_token_count, int batch_size, int head_count, int head_width,
                           mlx::core::StreamOrDevice stream = {});

  // query, key, value (B, H, head_width) of the next position -> output (B, H, head_width).
  // Throws std::invalid_argument for a wrong shape, before the state changes.
  mlx::core::array step(const mlx::core::array& query, const mlx::core::array& key, const mlx::core::array& value);

  int tokens_seen() const { return tokens_seen_; }

 private:
  void store_token(const mlx::core::array& key, const mlx::core::array& value);
  mlx::core::array attend(const mlx::core::array& query_row) const;

  int window_size_;
  int sink_token_count_;
  int batch_size_;
  int head_count_;
  int head_width_;
  mlx::core::StreamOrDevice stream_;
  int tokens_seen_ = 0;
  mlx::core::array key_ring_;     // (B, H, w, d)
  mlx::core::array value_ring_;   // (B, H, w, d)
  mlx::core::array sink_keys_;    // (B, H, s, d): token p < s in row p
  mlx::core::array sink_values_;  // (B, H, s, d)
};

}  // namespace mixbench::sliding_window_attention
