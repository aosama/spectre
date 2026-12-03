#pragma once

#include <mlx/mlx.h>

#include "mixbench/softmax_attention/softmax_attention.hpp"

namespace mixbench::sliding_window_attention {

// Banded causal attention over heads shaped (batch, heads, tokens, head_width); the scores are
// scaled by 1 / sqrt(head_width) like GPT-2's.
//
// MLX's fused scaled_dot_product_attention accepts a window for the forward pass only; under gradient
// tracing it reports "window support for backward attention is NYI" and falls back to a dense n x n
// matmul, which would make the scaling sweep (forward and backward) quadratic again. This kernel is
// therefore built from matmul, where and softmax only: queries are cut into tiles of `window_size`
// tokens and each tile reads its own keys plus the previous tile's, 2 * window_size wide, under one
// fixed mask. Cost and memory are O(tokens * window_size) in both passes, on CPU and GPU.
//
// Attention sinks (#30): the first `sink_token_count` keys are scored by every tile beside its band, and
// a sink column is unmasked only where the band does not already hold that key (query - key >= window),
// so no key is counted twice and a query before the sinks run out still sees only keys <= itself.
// Cost is O(tokens * (window_size + sink_token_count)). 0 sinks runs exactly the sink-free code.
//
// When the window and the sinks together cover the sequence (w + s >= n, which includes w >= n and
// s >= n), every query sees its whole past, so this takes the softmax mixer's own code: w >= n reproduces
// softmax bit for bit (w = 1024 on pretrained GPT-2 gives the baseline perplexity).
// Throws std::invalid_argument for a window below 1 or a negative sink count.
mlx::core::array banded_causal_attention(const softmax_attention::AttentionHeads& attention_heads, int window_size,
                                         int sink_token_count, float attention_dropout_probability, bool is_training,
                                         mlx::core::StreamOrDevice stream = {});

// The tiled kernel itself, for any window >= 1 and sink count >= 0, including w + s >= n. The function
// above hands it every case the band does not cover; tests call it directly so the tile and sink
// arithmetic is checked at n < w, n = w and s >= n, where the dispatcher would not reach it.
mlx::core::array banded_tile_attention(const softmax_attention::AttentionHeads& attention_heads, int window_size,
                                       int sink_token_count, float attention_dropout_probability, bool is_training,
                                       mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::sliding_window_attention
