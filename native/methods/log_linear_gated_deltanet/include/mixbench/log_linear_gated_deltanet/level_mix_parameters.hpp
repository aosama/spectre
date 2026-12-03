#pragma once

#include <string>

#include <mlx/mlx.h>

#include "mixbench/named_parameters.hpp"

namespace mixbench::log_linear_gated_deltanet {

// The lambda projection, the only tensors log-linear Gated DeltaNet adds to Gated DeltaNet:
//   lambda_t^(l) = softplus(x_t W + b)[head * L + l]   for every head and level l < L.
// The paper (arXiv:2506.04761, Sec. 3.1) uses a linear map of x_t, non-negative, with no
// normalisation across levels. Columns are head-major: column head * L + level.
struct LevelMixParameters {
  mlx::core::array level_mix_weight;  // (d_model, heads * L)  [W]
  mlx::core::array level_mix_bias;    // (heads * L)           [b, our addition]
};

// Leaf names under "blocks.{i}.mixer."; the shared prefix lets a distillation group select both
// with "blocks.*.mixer.level_mix_*".
constexpr const char* kLevelMixWeightName = "level_mix_weight";
constexpr const char* kLevelMixBiasName = "level_mix_bias";

// b = ln(e - 1) = softplus^-1(1), rounded to float32. With W = 0 every lambda is softplus(b), which
// is 1 to float32 rounding, and the layer starts as the Gated DeltaNet layer it was converted from.
float initial_level_mix_bias();

// Fresh tensors: W = 0, b = initial_level_mix_bias(). Throws std::invalid_argument for a
// non-positive width, head count or level count.
LevelMixParameters make_level_mix_parameters(int d_model, int head_count, int level_count,
                                             mlx::core::StreamOrDevice stream = {});

// Reads both tensors under `prefix` (with its trailing dot), checking each shape: a checkpoint
// trained with another level count is rejected by name. Throws std::invalid_argument.
LevelMixParameters read_level_mix_parameters(const NamedParameters& parameters, const std::string& prefix,
                                             int d_model, int head_count, int level_count);

// Adds both tensors to `destination` under `prefix`; throws on a duplicate name.
void add_level_mix_parameters(NamedParameters& destination, const std::string& prefix,
                              const LevelMixParameters& level_mix);

// lambda for every head, token and level: normalized_hidden (B, N, d_model) -> (B, H, N, L).
// Throws std::invalid_argument for a hidden width or level layout that does not fit the tensors.
mlx::core::array level_weights(const LevelMixParameters& level_mix, const mlx::core::array& normalized_hidden,
                               int head_count, int level_count, mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::log_linear_gated_deltanet
