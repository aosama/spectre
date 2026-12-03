#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "mixbench/distillation_config.hpp"

namespace mixbench {

// The enabled stages laid end to end on one global step counter (Issue #26).
// The global step also picks the training batches, so stage B continues through
// the corpus where stage A stopped instead of replaying it, and a resumed run
// finds its stage and in-stage step from the global step alone.
struct PlannedStage {
  std::size_t config_index = 0;  // into DistillationConfig::stages
  std::string name;
  int first_step = 0;            // global step of the stage's first update
  int step_count = 0;
};

struct DistillationPlan {
  std::int64_t tokens_per_step = 0;  // micro_batch * accumulation_steps * block_length
  int total_steps = 0;
  std::vector<PlannedStage> stages;  // enabled stages only, in config order
};

struct StageLocation {
  std::size_t plan_index = 0;
  int step_in_stage = 0;
};

// Steps a stage runs: its step budget, or ceil(budget_tokens / tokens_per_step),
// so a token budget is never undershot. Throws std::invalid_argument for a
// non-positive tokens_per_step or a step count beyond int.
int stage_step_count(const DistillationStageConfig& stage, std::int64_t tokens_per_step);

// Disabled stages are left out. Throws std::invalid_argument when block_length < 2.
DistillationPlan plan_distillation(const DistillationConfig& distillation, int block_length);

// The stage that global step `global_step` (0-based, the next update to run)
// belongs to. Throws std::out_of_range outside [0, total_steps).
StageLocation locate_step(const DistillationPlan& plan, int global_step);

}  // namespace mixbench
