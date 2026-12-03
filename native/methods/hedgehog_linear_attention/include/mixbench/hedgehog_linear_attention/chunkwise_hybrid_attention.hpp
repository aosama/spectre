#pragma once

#include <mlx/mlx.h>

#include "mixbench/hedgehog_linear_attention/hedgehog_head_parameters.hpp"

namespace mixbench::hedgehog_linear_attention {

// LoLCATs Eq. 6 for every head of a batch, in O(N * (w + d_phi) * d) time and
// O((N / w) * d_phi * d) extra state: nothing grows with N^2, and there is no
// per-token cumulative sum of phi(k) v^T.
//
//   y_n = [gamma * sum_{i in W_n} exp(a_ni - c_n) v_i + phi(q_n)^T S_n]
//       / [gamma * sum_{i in W_n} exp(a_ni - c_n)     + phi(q_n)^T z_n]
//
// with W_n = {n-w+1..n} (the current token included), a_ni = scale * q_n.k_i,
// c_n = max over W_n of a_ni (part of the model, gradients flow through it),
// S_n = sum_{j <= n-w} phi(k_j) v_j^T and z_n = sum_{j <= n-w} phi(k_j).
//
// Chunk length is w. A query in chunk t sees the softmax window inside chunks
// t-1 and t through a fixed band mask 0 <= n - i < w. The linear branch is the
// exclusive prefix state over chunks <= t-2 plus the part of chunk t-1 that has
// n - i >= w. Sequences are zero-padded to a multiple of w, and padding only
// ever sits after every real token, so it cannot reach a real output.
//
// Attention sinks (#30): with s = sink_token_count, the softmax set becomes
// W_n = {n-w+1..n} union {j < s, j <= n} and the linear set {s <= j <= n-w}, so
// every key is in exactly one branch; c_n is the maximum over the whole softmax
// set. Each chunk scores the s sink keys beside its band (a sink column is read
// only where n - j >= w, so the band never holds it twice), and the sinks'
// phi(k) is zeroed before the linear parts. Cost O(N * (w + s + d_phi) * d).
// s = 0 runs exactly the sink-free code.
//
// Shapes: queries, keys (B, H, N, d_key); values (B, H, N, d_value);
// query_features, key_features (B, H, N, d_phi); window_gate (H) holds gamma
// itself (already through the sigmoid), so the function can be tested with exact gammas.
// Returns (B, H, N, d_value). Throws std::invalid_argument for window_size < 1,
// sink_token_count < 0 or a shape mismatch.
mlx::core::array chunkwise_hybrid_attention(const mlx::core::array& queries, const mlx::core::array& keys,
                                            const mlx::core::array& values, const mlx::core::array& query_features,
                                            const mlx::core::array& key_features, const mlx::core::array& window_gate,
                                            int window_size, int sink_token_count, float window_logit_scale,
                                            mlx::core::StreamOrDevice stream = {});

// The same for per-head q, k, v: applies the two feature maps to the raw q and k
// (only the window branch uses the 1 / sqrt(head_width) scale) and gamma =
// sigmoid(window_gate_logit), then calls chunkwise_hybrid_attention.
mlx::core::array hedgehog_attention(const mlx::core::array& queries, const mlx::core::array& keys,
                                    const mlx::core::array& values, const HedgehogHeadParameters& head_parameters,
                                    int window_size, int sink_token_count, mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::hedgehog_linear_attention
