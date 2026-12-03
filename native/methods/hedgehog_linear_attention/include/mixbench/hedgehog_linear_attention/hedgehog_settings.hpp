#pragma once

#include <string>

namespace mixbench::hedgehog_linear_attention {

// How the per-head feature-map weights start. Kaiming follows the LoLCATs code
// (nn.init.kaiming_uniform_ on the (heads, head_width, head_width) tensor);
// Identity makes phi(x) = [softmax(x), softmax(-x)], the starting point
// LoLCATs offers for a map that is meant to imitate softmax from step 0.
enum class FeatureMapInitialization { Kaiming, Identity };

// The text of `methods.hedgehog`. d_model and the head count come from the GPT-2
// weights, so they are not repeated here and cannot disagree with them.
struct HedgehogSettings {
  // w in LoLCATs Eq. 6: the number of most recent tokens, the current one
  // included, that get exact softmax attention. Must be >= 1.
  int window_size = 64;
  FeatureMapInitialization feature_map_initialization = FeatureMapInitialization::Kaiming;
  // gamma = sigmoid(per-head logit) starts here. 0.1 is the LoLCATs value; it
  // must lie strictly inside (0, 1) because the logit is log(g / (1 - g)).
  double window_gate_initial_value = 0.1;
};

// Throws std::invalid_argument for a window below 1 or a gate value outside (0, 1).
void validate_hedgehog_settings(const HedgehogSettings& settings);

// "kaiming" or "identity"; anything else throws std::invalid_argument.
FeatureMapInitialization parse_feature_map_initialization(const std::string& initialization_name);

// Parses the text of `methods.hedgehog`: required `window_size`, optional
// `feature_map_init` (default kaiming) and `window_gate_initial_value` (default
// 0.1). Unknown keys, wrong types and rule violations throw std::invalid_argument.
HedgehogSettings parse_hedgehog_method_section(const std::string& section_yaml);

}  // namespace mixbench::hedgehog_linear_attention
