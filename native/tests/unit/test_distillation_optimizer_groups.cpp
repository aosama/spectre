#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "mixbench/distillation_optimizer_groups.hpp"
#include "mixbench/experiment_config.hpp"
#include "mixbench/lr_schedule.hpp"
#include "mixbench/mixer_registry.hpp"
#include "mixbench/transplant.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;

namespace {

mixbench::NamedParameters converted_model_parameters() {
  mixbench::NamedParameters parameters;
  for (const char* parameter_name : {"blocks.0.mixer.qkv_weight", "blocks.0.mixer.query_feature_map_weight",
                                     "blocks.0.mixer.window_gate_logit", "blocks.0.mlp.up_weight"}) {
    parameters.emplace(parameter_name, mx::zeros({2, 2}, mx::float32));
  }
  return parameters;
}

// The #27 stage A shape: small new tensors at a flat 1e-2 without decay, the
// transplanted projections on a cosine with the stage's decay, backbone frozen.
mixbench::DistillationStageConfig stage_a() {
  mixbench::DistillationStageConfig stage;
  stage.name = "A";
  stage.warmup_steps = 2;
  stage.weight_decay = 0.05;
  stage.learning_rate_groups = {
      {{"new", {"*_feature_map_weight", "*.window_gate_logit"}}, 1e-2, 1e-2, 0.0},
      {{"projections", {"mixer"}}, 1e-3, 1e-5, std::nullopt}};
  return stage;
}

float rate_of(const mixbench::StageOptimizerStep& step, const std::string& parameter_name) {
  for (std::size_t parameter_index = 0; parameter_index < step.adamw.trainable_names.size(); ++parameter_index) {
    if (step.adamw.trainable_names[parameter_index] == parameter_name) {
      return step.adamw.learning_rates[parameter_index];
    }
  }
  return -1.0f;
}

float decay_of(const mixbench::StageOptimizerStep& step, const std::string& parameter_name) {
  for (std::size_t parameter_index = 0; parameter_index < step.adamw.trainable_names.size(); ++parameter_index) {
    if (step.adamw.trainable_names[parameter_index] == parameter_name) {
      return step.adamw.weight_decays[parameter_index];
    }
  }
  return -1.0f;
}

}  // namespace

TEST(DistillationOptimizerGroups, should_give_each_group_its_own_schedule_and_decay_and_freeze_the_rest) {
  const mixbench::StageOptimizerStep step = mixbench::stage_optimizer_step(converted_model_parameters(), stage_a(), 5, 10);
  EXPECT_EQ(step.adamw.trainable_names.size(), 3u) << "the MLP is in no group, so it stays frozen";
  EXPECT_EQ(rate_of(step, "blocks.0.mlp.up_weight"), -1.0f);
  EXPECT_FLOAT_EQ(rate_of(step, "blocks.0.mixer.query_feature_map_weight"), 1e-2f);
  EXPECT_FLOAT_EQ(rate_of(step, "blocks.0.mixer.window_gate_logit"), 1e-2f);
  const mixbench::LearningRateSchedule projection_schedule{2, 1e-3, 1e-5};
  EXPECT_FLOAT_EQ(rate_of(step, "blocks.0.mixer.qkv_weight"),
                  static_cast<float>(mixbench::learning_rate_at_step(5, 10, projection_schedule)));
  EXPECT_EQ(decay_of(step, "blocks.0.mixer.query_feature_map_weight"), 0.0f);
  EXPECT_FLOAT_EQ(decay_of(step, "blocks.0.mixer.qkv_weight"), 0.05f);
  EXPECT_EQ(step.adamw.adam_step_index, 6);
  EXPECT_EQ(step.group_names, (std::vector<std::string>{"new", "projections"}));
}

TEST(DistillationOptimizerGroups, should_warm_up_from_the_first_stage_step_and_restart_adam_at_one) {
  const mixbench::StageOptimizerStep first_step =
      mixbench::stage_optimizer_step(converted_model_parameters(), stage_a(), 0, 10);
  EXPECT_FLOAT_EQ(rate_of(first_step, "blocks.0.mixer.qkv_weight"), 0.5e-3f);
  EXPECT_EQ(first_step.adamw.adam_step_index, 1);
}

// The committed E1 recipe's globs must select real Hedgehog tensor names: a
// selector that matches nothing would only fail hours into a GPU run.
TEST(DistillationOptimizerGroups, should_select_the_hedgehog_feature_maps_and_gates_with_the_committed_e1_recipe) {
  const mixbench::ExperimentConfig recipe = mixbench::load_experiment_config(
      std::filesystem::path(MIXBENCH_CONFIG_DIR) / "distill-hedgehog-w64.yaml");
  const std::shared_ptr<const mixbench::TokenMixer> hedgehog =
      mixbench::make_token_mixer("hedgehog", recipe.method_sections);
  const mixbench::testing::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 student = mixbench::transplant_mixers(
      mixbench::testing::make_tiny_hugging_face_weights(shape, 7, mx::Device::cpu), shape.head_count, *hedgehog,
      mx::Device::cpu);
  const mixbench::DistillationConfig& distillation = mixbench::require_distillation(recipe);
  const mixbench::StageOptimizerStep stage_a_step =
      mixbench::stage_optimizer_step(student.parameters, distillation.stages[0], 0, 611);
  EXPECT_EQ(stage_a_step.adamw.trainable_names,
            (std::vector<std::string>{"blocks.0.mixer.key_feature_map_weight", "blocks.0.mixer.query_feature_map_weight",
                                      "blocks.0.mixer.window_gate_logit"}));
  for (std::size_t stage_index = 1; stage_index < distillation.stages.size(); ++stage_index) {
    const mixbench::StageOptimizerStep whole_model_step =
        mixbench::stage_optimizer_step(student.parameters, distillation.stages[stage_index], 0, 10);
    EXPECT_EQ(whole_model_step.adamw.trainable_names.size(), student.parameters.size())
        << distillation.stages[stage_index].name << " trains every tensor";
    EXPECT_EQ(decay_of(whole_model_step, "blocks.0.mixer.query_feature_map_weight"), 0.0f);
  }
}

TEST(DistillationOptimizerGroups, should_reject_a_selector_that_matches_nothing) {
  mixbench::DistillationStageConfig stage = stage_a();
  stage.learning_rate_groups[0].selection.selectors = {"*.mixer.gamma_logit"};
  EXPECT_THROW(mixbench::stage_optimizer_step(converted_model_parameters(), stage, 0, 10), std::invalid_argument);
}
