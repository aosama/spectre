#pragma once

#include <string>
#include <vector>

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

// Mixer parameters keep the schedule as written. Under co-training the backbone
// uses 1/30 of that schedule, the ratio of the Python backbone peak to the
// mixer peak. A backbone parameter with co-training off has no rate.
float parameter_learning_rate_scale(const std::string& parameter_name, bool cotraining);

// Stable order: the named-parameter map is ordered, and Adam must see the same
// sequence on a resumed run.
std::vector<std::string> trainable_parameter_names(const NamedParameters& parameters, bool cotraining);

}  // namespace mixbench
