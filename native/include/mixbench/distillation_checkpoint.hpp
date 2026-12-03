#pragma once

#include <filesystem>
#include <string>

#include "mixbench/checkpoint.hpp"
#include "mixbench/distillation_config.hpp"
#include "mixbench/distillation_stage_plan.hpp"

namespace mixbench {

// Where a distillation run stands, written into its checkpoints so a run can
// stop anywhere, including in the middle of a stage, and resume bit-stable
// (Issue #26). The stage name and its step count are checked against the plan
// on resume, so a config whose stages changed is refused instead of silently
// continuing on a different schedule.
struct DistillationPosition {
  int completed_steps = 0;          // global
  std::string stage_name;           // stage of the last completed step
  int stage_completed_steps = 0;    // steps of that stage completed
  double last_validation_loss = 0;  // student validation NLL, for the record
};

std::filesystem::path distillation_latest_path(const DistillationConfig& distillation);
// The student at the end of a stage: <run_name>.stage-<stage>.safetensors.
std::filesystem::path distillation_stage_path(const DistillationConfig& distillation, const std::string& stage_name);

// Student tensors, the stage's Adam moments and the position.
void save_distillation_checkpoint(const std::filesystem::path& checkpoint_path, const NamedParameters& student,
                                  const OptimizerMoments& moments, const DistillationPosition& position,
                                  const std::string& run_name);

struct RestoredDistillation {
  NamedParameters student;
  OptimizerMoments moments;   // empty when the saved stage had finished
  int completed_steps = 0;
};

// Loads the latest checkpoint for a resume. A stage that had finished hands no
// moments to the next one: each stage starts its optimizer fresh. Throws
// std::runtime_error when there is no checkpoint, and std::invalid_argument
// when its position does not fit the plan.
RestoredDistillation restore_distillation(const DistillationConfig& distillation, const DistillationPlan& plan);

}  // namespace mixbench
