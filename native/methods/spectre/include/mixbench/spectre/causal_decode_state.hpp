#pragma once

#include <mlx/mlx.h>

#include "mixbench/spectre/config_types.hpp"
#include "mixbench/spectre/spectre_layer.hpp"

namespace mixbench::spectre {

// Token-by-token decoding of one causal SPECTRE layer (Issue #5, T2.1, decision D9).
//
// Reproduces the training forward exactly at every position, with a per-token
// cost of O(H * N * d) that does not grow with how many tokens came before:
//   * a ring buffer of the last N value rows per head (N = n_fft, the kernel length),
//   * a running sum of the queries seen so far, so the descriptor of a new chunk is
//     sum / t with no pass over the past (D8),
//   * the current chunk's kernel, recomputed once at each chunk boundary (D7)
//     instead of once per token.
//
// The output at a position is the dot product of the (time-reversed) kernel with the
// ring buffer. MLX arrays are immutable, so the state is held as members that each
// step replaces (the ring through slice_update), and every step evaluates them so
// the lazy graph does not grow across tokens (Issue #5, trap 11).
//
// Only the causal layout can decode: the legacy whole-window gate needs the whole
// sequence before it can emit a kernel.
class CausalDecodeState {
 public:
  // Throws std::invalid_argument for a legacy layout, an invalid config, parameters that do
  // not match the config, or a non-positive batch size.
  CausalDecodeState(const SpectreLayerConfig& layer_config, const SpectreLayerParameters& parameters,
                    int batch_size, mlx::core::StreamOrDevice stream = {});

  // token_hidden_state (B, d_model) -> output row (B, d_model) for the next position.
  // Throws std::invalid_argument for a wrong shape or dtype.
  mlx::core::array step(const mlx::core::array& token_hidden_state);

  int tokens_seen() const { return tokens_seen_; }

 private:
  void recompute_chunk_kernel();

  SpectreLayerConfig layer_config_;
  SpectreLayerParameters parameters_;
  int batch_size_;
  mlx::core::StreamOrDevice stream_;
  int chunk_length_;
  int d_head_;
  int tokens_seen_ = 0;
  mlx::core::array value_ring_;         // (B, H, N, d): the last N value rows per head
  mlx::core::array query_sum_;          // (B, H * d): sum of all queries so far
  mlx::core::array current_kernel_;     // (B, H, N): the kernel of the chunk being decoded
};

}  // namespace mixbench::spectre
