#include "mixbench/hedgehog_linear_attention/hedgehog_head_parameters.hpp"

#include <cmath>
#include <stdexcept>

#include "mixbench/hedgehog_linear_attention/feature_map.hpp"

namespace mx = mlx::core;

namespace mixbench::hedgehog_linear_attention {

namespace {

// Two maps from one layer seed; a shared seed would make phi_q == phi_k at init
// and quietly remove the freedom the separate q/k maps exist for.
constexpr unsigned kQuerySeedOffset = 0U;
constexpr unsigned kKeySeedOffset = 1U;

}  // namespace

HedgehogHeadParameters make_hedgehog_head_parameters(const HedgehogSettings& settings, int head_count, int head_width,
                                                     unsigned seed, mx::StreamOrDevice stream) {
  validate_hedgehog_settings(settings);
  // sigmoid(logit) = g  <=>  logit = log(g / (1 - g)); -2.197 for the default 0.1.
  const float initial_logit = static_cast<float>(
      std::log(settings.window_gate_initial_value / (1.0 - settings.window_gate_initial_value)));
  return HedgehogHeadParameters{
      initialize_feature_map_weight(settings.feature_map_initialization, head_count, head_width,
                                    2U * seed + kQuerySeedOffset, stream),
      initialize_feature_map_weight(settings.feature_map_initialization, head_count, head_width,
                                    2U * seed + kKeySeedOffset, stream),
      mx::full({head_count}, initial_logit, mx::float32, stream)};
}

HedgehogHeadParameters read_hedgehog_head_parameters(const NamedParameters& parameters, const std::string& prefix,
                                                     int head_count, int head_width) {
  const mx::Shape feature_map_shape{head_count, head_width, head_width};
  return HedgehogHeadParameters{
      require_parameter(parameters, prefixed_name(prefix, kQueryFeatureMapName), feature_map_shape),
      require_parameter(parameters, prefixed_name(prefix, kKeyFeatureMapName), feature_map_shape),
      require_parameter(parameters, prefixed_name(prefix, kWindowGateLogitName), {head_count})};
}

void add_hedgehog_head_parameters(NamedParameters& destination, const std::string& prefix,
                                  const HedgehogHeadParameters& head_parameters) {
  NamedParameters added;
  added.emplace(kQueryFeatureMapName, head_parameters.query_feature_map_weight);
  added.emplace(kKeyFeatureMapName, head_parameters.key_feature_map_weight);
  added.emplace(kWindowGateLogitName, head_parameters.window_gate_logit);
  add_with_prefix(destination, prefix, added);
}

}  // namespace mixbench::hedgehog_linear_attention
