#pragma once

#include <memory>
#include <string>

#include <mlx/mlx.h>

#include "mixbench/method_sections.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "mixbench/token_mixer.hpp"

namespace mixbench::sliding_window_attention {

// E0.3 (#25): causal softmax attention in which query i reads only the window_size keys
// j with 0 <= i - j < window_size (itself included). It is the fair fixed-cost baseline every
// sub-quadratic mixer is measured against: the same pretrained projections as softmax, an O(n * w) kernel.
struct SlidingWindowSettings {
  int window_size = 0;
};

// Parses the text of `methods.sliding_window`: one required key, `window_size` (a positive integer).
// Unknown keys, a missing key or a non-positive size throw std::invalid_argument naming the key.
SlidingWindowSettings parse_sliding_window_section(const std::string& section_yaml);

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
mlx::core::array banded_causal_attention(const softmax_attention::AttentionHeads& heads, int window_size,
                                         float attention_dropout_probability, bool is_training,
                                         mlx::core::StreamOrDevice stream = {});

// The tiled kernel itself, for any window >= 1 including w >= n (one tile, half of it masked). The
// function above hands it every window narrower than the sequence; tests call it directly so the
// tile arithmetic is checked at n < w and n = w, where the dispatcher would not reach it.
mlx::core::array banded_tile_attention(const softmax_attention::AttentionHeads& heads, int window_size,
                                       float attention_dropout_probability, bool is_training,
                                       mlx::core::StreamOrDevice stream = {});

// The attention-weight mixer with the window applied: same tensors as the softmax mixer, same
// transplant (a shape check; the pretrained attention is kept), same residual dropout.
class SlidingWindowAttentionMixer : public TokenMixer {
 public:
  explicit SlidingWindowAttentionMixer(SlidingWindowSettings settings);

  std::string name() const override;
  void transplant_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                        mlx::core::StreamOrDevice stream) const override;
  mlx::core::array mix(const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                       const mlx::core::array& normalized_hidden, const Gpt2ForwardOptions& options,
                       mlx::core::StreamOrDevice stream) const override;
  bool supports_attention_dropout() const override;
  bool claims_causality() const override;
  const SlidingWindowSettings& settings() const;

 private:
  SlidingWindowSettings settings_;
};

// Registry factory. Requires a `methods.sliding_window` section: there is no default window, because a
// silently chosen size would make a run measure something other than what its config says.
std::shared_ptr<const TokenMixer> make_sliding_window_mixer(const MethodSections& method_sections);

}  // namespace mixbench::sliding_window_attention
