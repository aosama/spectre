#pragma once

#include <string>

#include <mlx/mlx.h>

#include "mixbench/hedgehog_linear_attention/hedgehog_settings.hpp"
#include "mixbench/named_parameters.hpp"

namespace mixbench::hedgehog_linear_attention {

// The tensors Hedgehog adds to GPT-2's own q/k/v/output projections, which the
// mixer keeps under their softmax names (mixer.qkv_weight and friends).
struct HedgehogHeadParameters {
  mlx::core::array query_feature_map_weight;  // (heads, head_width, head_width)
  mlx::core::array key_feature_map_weight;    // (heads, head_width, head_width): separate from the query map
  mlx::core::array window_gate_logit;         // (heads): gamma = sigmoid(logit)
};

// Leaf names under "blocks.{i}.mixer.".
constexpr const char* kQueryFeatureMapName = "query_feature_map_weight";
constexpr const char* kKeyFeatureMapName = "key_feature_map_weight";
constexpr const char* kWindowGateLogitName = "window_gate_logit";

// Fresh tensors: feature maps from `settings` (two independent seeds derived from
// `seed`) and every gate logit at log(g / (1 - g)) for g = window_gate_initial_value.
HedgehogHeadParameters make_hedgehog_head_parameters(const HedgehogSettings& settings, int head_count, int head_width,
                                                     unsigned seed, mlx::core::StreamOrDevice stream = {});

// Reads the three tensors under `prefix` (with its trailing dot, "" for none),
// checking each shape. Throws std::invalid_argument naming a missing or misshapen tensor.
HedgehogHeadParameters read_hedgehog_head_parameters(const NamedParameters& parameters, const std::string& prefix,
                                                     int head_count, int head_width);

// Adds the three tensors to `destination` under `prefix`; throws on a duplicate name.
void add_hedgehog_head_parameters(NamedParameters& destination, const std::string& prefix,
                                  const HedgehogHeadParameters& head_parameters);

}  // namespace mixbench::hedgehog_linear_attention
