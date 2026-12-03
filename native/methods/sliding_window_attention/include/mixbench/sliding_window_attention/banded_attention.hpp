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
// A window that covers the whole sequence is plain causal attention and takes the same code as the
// softmax mixer, so w >= n reproduces softmax bit for bit (w = 1024 on pretrained GPT-2 gives the baseline perplexity).
// Throws std::invalid_argument for a window below 1.
mlx::core::array banded_causal_attention(const softmax_attention::AttentionHeads& attention_heads, int window_size,
                                         float attention_dropout_probability, bool is_training,
                                         mlx::core::StreamOrDevice stream = {});

// The tiled kernel itself, for any window >= 1 including w >= n (one tile, half of it masked). The
// function above hands it every window narrower than the sequence; tests call it directly so the
// tile arithmetic is checked at n < w and n = w, where the dispatcher would not reach it.
mlx::core::array banded_tile_attention(const softmax_attention::AttentionHeads& attention_heads, int window_size,
                                       float attention_dropout_probability, bool is_training,
                                       mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::sliding_window_attention
