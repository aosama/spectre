#include "mixbench/learning_rate_groups.hpp"

namespace mixbench {

namespace {

// Co-training moves the pretrained backbone 30x slower than the new mixer: the
// Python recipe's backbone peak is 1e-5 against the mixer's 3e-4. A faster
// backbone forgets its pretraining before the transplanted mixer has adapted.
// float(1.0 / 30.0) equals the 1.0f / 30.0f the trainer used before groups, so
// existing co-training configs keep bit-identical updates.
constexpr double kBackboneLearningRateScale = 1.0 / 30.0;

}  // namespace

std::vector<ScaledLearningRateGroup> default_scaled_learning_rate_groups(bool cotraining) {
  std::vector<ScaledLearningRateGroup> groups = {{ParameterGroupSelection{"mixer", {"mixer"}}, 1.0, std::nullopt}};
  if (cotraining) {
    groups.push_back({ParameterGroupSelection{"backbone", {"backbone"}}, kBackboneLearningRateScale, std::nullopt});
  }
  return groups;
}

}  // namespace mixbench
