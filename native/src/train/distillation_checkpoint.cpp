#include "mixbench/distillation_checkpoint.hpp"

#include <stdexcept>
#include <utility>

namespace mixbench {

namespace {

constexpr const char* kStageKey = "distillation.stage";
constexpr const char* kStageStepKey = "distillation.stage_step";

const PlannedStage& planned_stage_named(const DistillationPlan& plan, const std::string& stage_name) {
  for (const PlannedStage& stage : plan.stages) {
    if (stage.name == stage_name) {
      return stage;
    }
  }
  throw std::invalid_argument("the checkpoint stopped in stage '" + stage_name +
                              "', which is not an enabled stage of this config");
}

int stage_step_from(const TrainingCheckpoint& checkpoint) {
  try {
    return std::stoi(checkpoint.extra_metadata.at(kStageStepKey));
  } catch (const std::exception&) {
    throw std::invalid_argument("the checkpoint has no usable distillation.stage_step; it is not a distillation run");
  }
}

}  // namespace

std::filesystem::path distillation_latest_path(const DistillationConfig& distillation) {
  return latest_checkpoint_path(distillation.checkpoint_directory, distillation.run_name);
}

std::filesystem::path distillation_stage_path(const DistillationConfig& distillation, const std::string& stage_name) {
  return std::filesystem::path(distillation.checkpoint_directory) /
         (distillation.run_name + ".stage-" + stage_name + ".safetensors");
}

void save_distillation_checkpoint(const std::filesystem::path& checkpoint_path, const NamedParameters& student,
                                  const OptimizerMoments& moments, const DistillationPosition& position,
                                  const std::string& run_name) {
  TrainingCheckpoint checkpoint;
  checkpoint.parameters = student;
  checkpoint.moments = moments;
  checkpoint.completed_steps = position.completed_steps;
  checkpoint.best_validation_loss = position.last_validation_loss;
  checkpoint.run_name = run_name;
  checkpoint.extra_metadata = {{kStageKey, position.stage_name},
                               {kStageStepKey, std::to_string(position.stage_completed_steps)}};
  save_training_checkpoint(checkpoint_path, checkpoint);
}

RestoredDistillation restore_distillation(const DistillationConfig& distillation, const DistillationPlan& plan) {
  const std::filesystem::path latest_path = distillation_latest_path(distillation);
  if (!std::filesystem::is_regular_file(latest_path)) {
    throw std::runtime_error("resume requested but there is no checkpoint " + latest_path.string());
  }
  TrainingCheckpoint checkpoint = load_training_checkpoint(latest_path);
  if (!checkpoint.extra_metadata.contains(kStageKey)) {
    throw std::invalid_argument(latest_path.string() + " is not a distillation checkpoint");
  }
  const PlannedStage& stage = planned_stage_named(plan, checkpoint.extra_metadata.at(kStageKey));
  const int stage_completed_steps = stage_step_from(checkpoint);
  if (stage_completed_steps < 1 || stage_completed_steps > stage.step_count ||
      stage.first_step + stage_completed_steps != checkpoint.completed_steps) {
    throw std::invalid_argument("the checkpoint's position (stage '" + stage.name + "' step " +
                                std::to_string(stage_completed_steps) + ", global step " +
                                std::to_string(checkpoint.completed_steps) +
                                ") does not fit this config's stage budgets");
  }
  RestoredDistillation restored;
  restored.student = std::move(checkpoint.parameters);
  restored.completed_steps = checkpoint.completed_steps;
  if (stage_completed_steps < stage.step_count) {
    restored.moments = std::move(checkpoint.moments);
  }
  return restored;
}

}  // namespace mixbench
