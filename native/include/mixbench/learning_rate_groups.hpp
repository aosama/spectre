#pragma once

#include <optional>
#include <string>
#include <vector>

namespace mixbench {

// Learning-rate groups as YAML writes them (Issue #26). A group owns the
// parameters its selectors match that no earlier group owns; parameters no
// group owns stay frozen. So the list both picks the trainable set and gives
// each part its own rate, which is what conversion recipes need: LoLCATs and
// the #27 recipe train small new feature maps at 1e-2 next to transplanted
// projections at 1e-3, and stage B moves the backbone at a tenth of the mixer.
//
// A selector is one of
//   mixer     every tensor under blocks.{i}.mixer.
//   backbone  every other tensor (embeddings, layer norms, MLPs)
//   all       every tensor
//   a glob over full parameter names, where * matches any run of characters,
//   for example "blocks.*.mixer.feature_map_*".
struct ParameterGroupSelection {
  std::string group_name;
  std::vector<std::string> selectors;
};

// The cross-entropy trainer's form: a multiplier on the run's one schedule.
// weight_decay, when set, replaces the run's decay for this group only: new
// small tensors (feature maps, gate logits) are usually trained without decay.
struct ScaledLearningRateGroup {
  ParameterGroupSelection selection;
  double learning_rate_scale = 1.0;
  std::optional<double> weight_decay;
};

// What `training.cotraining` meant before groups existed, and still means when
// a training section has no `learning_rate_groups`: the mixer at the schedule,
// plus, under co-training, the backbone at 1/30 of it.
std::vector<ScaledLearningRateGroup> default_scaled_learning_rate_groups(bool cotraining);

}  // namespace mixbench
