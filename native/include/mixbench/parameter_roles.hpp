#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "mixbench/learning_rate_groups.hpp"
#include "mixbench/named_parameters.hpp"

namespace mixbench {

// True for tensors that live under a block's mixer. Frozen-backbone training
// updates only these. Embeddings, layer norms and the MLP are the backbone.
bool is_mixer_parameter(const std::string& parameter_name);

// Decoupled AdamW decay. Rank >= 2, and the tensor is not a bias and not a
// layer norm. Matched by role, not by Python's `"ln." not in name`: the C++
// gate stores modrelu_bias as (heads, bins), which is rank 2, and the layer-norm
// scale is named layer_norm_weight, which does not contain the substring "ln.".
bool parameter_uses_weight_decay(const std::string& parameter_name, const mlx::core::array& parameter);

// One selector of a learning-rate group (learning_rate_groups.hpp): mixer,
// backbone, all, or a glob in which * matches any run of characters.
bool parameter_matches_selector(const std::string& parameter_name, const std::string& selector);

struct GroupedParameterName {
  std::string parameter_name;
  std::size_t group_index = 0;
};

// The trainable parameters and the group each belongs to, in the named-parameter
// map's order: Adam and the clipping norm must see the same sequence on a
// resumed run, and keeping the map order keeps the norm's rounding what it was
// before groups existed. The first group whose selectors match a name owns it.
// Throws std::invalid_argument for a selector that matches no parameter at all
// (a typo would otherwise freeze what it meant to train), a group left with no
// parameter, or no trainable parameter.
std::vector<GroupedParameterName> assign_parameter_groups(const NamedParameters& parameters,
                                                          const std::vector<ParameterGroupSelection>& groups);

}  // namespace mixbench
