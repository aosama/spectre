#pragma once

#include <mlx/mlx.h>

#include "mixbench/hedgehog_linear_attention/hedgehog_settings.hpp"

namespace mixbench::hedgehog_linear_attention {

// phi never returns a value below this. A softmax over 64 features can underflow
// to exactly 0 in float32 when the projections are far apart; the floor keeps
// every phi(q).phi(k) strictly positive, so the linear branch's denominator can
// never be 0 and the attention weights stay a valid distribution.
constexpr float kFeatureFloor = 1e-12f;

// The Hedgehog feature map of LoLCATs: phi(x) = [softmax(x W), softmax(-x W)],
// each softmax over the feature axis, floored at kFeatureFloor.
//   inputs:  (batch, heads, tokens, head_width) with one (head_width, head_width)
//            matrix per head, shape (heads, head_width, head_width), no bias.
//   returns: (batch, heads, tokens, 2 * head_width).
// Each half sums to 1, so phi(q).phi(k) lies in (0, 2] and the linear branch
// sum over n keys is at most 2n: it cannot overflow float32.
// Throws std::invalid_argument for a shape mismatch.
mlx::core::array hedgehog_feature_map(const mlx::core::array& head_inputs, const mlx::core::array& feature_map_weight,
                                      mlx::core::StreamOrDevice stream = {});

// (heads, head_width, head_width) weights for one of the two maps of a layer.
// Kaiming: uniform on +-sqrt(6 / (head_width * head_width)). PyTorch computes the
// fan-in of a 3-D tensor as shape[1] * shape[2], so LoLCATs' call bounds the
// entries by sqrt(2) * sqrt(3 / head_width^2), not by 1 / sqrt(head_width).
mlx::core::array initialize_feature_map_weight(FeatureMapInitialization initialization, int head_count, int head_width,
                                               unsigned seed, mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::hedgehog_linear_attention
