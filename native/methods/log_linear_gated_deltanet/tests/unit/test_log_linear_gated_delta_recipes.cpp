// The committed E3 recipes (#29) and their confound control: equal token budgets, stage A training
// only the lambda projection, and selectors that match real tensor names. A glob that matches
// nothing would otherwise surface only after the GPU run starts.
#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <string>

#include "mixbench/distillation_config.hpp"
#include "mixbench/distillation_optimizer_groups.hpp"
#include "mixbench/distillation_stage_plan.hpp"
#include "mixbench/experiment_config.hpp"
#include "mixbench/mixer_registry.hpp"
#include "mixbench/transplant.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;

namespace {

mixbench::ExperimentConfig load_recipe(const char* config_name) {
  return mixbench::load_experiment_config(std::filesystem::path(MIXBENCH_CONFIG_DIR) / config_name);
}

// The student's tensor names, on a tiny GPT-2 transplanted with the recipe's own method sections.
mixbench::NamedParameters tiny_student(const mixbench::ExperimentConfig& recipe) {
  const mixbench::DistillationConfig& distillation = mixbench::require_distillation(recipe);
  const std::shared_ptr<const mixbench::TokenMixer> mixer =
      mixbench::make_token_mixer(distillation.student.mixer_name, recipe.method_sections);
  const mixbench::testing::TinyGpt2Shape shape;
  return mixbench::transplant_mixers(mixbench::testing::make_tiny_hugging_face_weights(shape, 7, mx::Device::cpu),
                                     shape.head_count, *mixer, mx::Device::cpu)
      .parameters;
}

float decay_of(const mixbench::StageOptimizerStep& step, const std::string& parameter_name) {
  for (std::size_t parameter_index = 0; parameter_index < step.adamw.trainable_names.size(); ++parameter_index) {
    if (step.adamw.trainable_names[parameter_index] == parameter_name) return step.adamw.weight_decays[parameter_index];
  }
  return -1.0f;  // not trainable in this stage
}

}  // namespace

TEST(LogLinearGatedDeltaRecipes, should_spend_the_same_steps_in_the_e3_run_and_its_continued_e2_control) {
  for (const char* config_name : {"distill-log-linear-gated-delta.yaml", "distill-gated-delta-continued-control.yaml"}) {
    const mixbench::ExperimentConfig recipe = load_recipe(config_name);
    const mixbench::DistillationConfig& distillation = mixbench::require_distillation(recipe);
    const mixbench::DistillationPlan plan = mixbench::plan_distillation(distillation, 1024);
    ASSERT_EQ(plan.stages.size(), 3u) << config_name;
    EXPECT_EQ(plan.stages[0].step_count, 153) << config_name;
    EXPECT_EQ(plan.stages[1].step_count, 1221) << config_name;
    EXPECT_EQ(plan.stages[2].step_count, 611) << config_name;
    EXPECT_EQ(distillation.seed, 42) << config_name;
    EXPECT_FALSE(distillation.student.checkpoint_path.empty()) << config_name << " must start from the converted E2 model";
  }
}

TEST(LogLinearGatedDeltaRecipes, should_train_only_the_lambda_projection_in_stage_a) {
  const mixbench::ExperimentConfig recipe = load_recipe("distill-log-linear-gated-delta.yaml");
  const mixbench::NamedParameters student = tiny_student(recipe);
  const mixbench::StageOptimizerStep stage_a =
      mixbench::stage_optimizer_step(student, mixbench::require_distillation(recipe).stages[0], 10, 153);
  ASSERT_EQ(stage_a.adamw.trainable_names.size(), 2u);
  EXPECT_EQ(decay_of(stage_a, "blocks.0.mixer.level_mix_weight"), 0.0f);
  EXPECT_EQ(decay_of(stage_a, "blocks.0.mixer.level_mix_bias"), 0.0f);
  EXPECT_DOUBLE_EQ(mixbench::require_distillation(recipe).stages[0].learning_rate_groups[0].peak, 1.0e-3);
}

TEST(LogLinearGatedDeltaRecipes, should_keep_the_lambda_projection_decay_free_and_train_everything_in_stages_b_and_c) {
  const mixbench::ExperimentConfig recipe = load_recipe("distill-log-linear-gated-delta.yaml");
  const mixbench::NamedParameters student = tiny_student(recipe);
  const mixbench::DistillationConfig& distillation = mixbench::require_distillation(recipe);
  for (std::size_t stage_index = 1; stage_index < distillation.stages.size(); ++stage_index) {
    const mixbench::StageOptimizerStep whole_model = mixbench::stage_optimizer_step(student, distillation.stages[stage_index], 0, 10);
    EXPECT_EQ(whole_model.adamw.trainable_names.size(), student.size());
    EXPECT_EQ(decay_of(whole_model, "blocks.0.mixer.level_mix_weight"), 0.0f);
    EXPECT_FLOAT_EQ(decay_of(whole_model, "blocks.0.mixer.qkv_weight"), 0.05f);
  }
}

TEST(LogLinearGatedDeltaRecipes, should_give_the_control_a_small_per_head_gate_set_in_stage_a_and_no_lambda_selector) {
  const mixbench::ExperimentConfig control = load_recipe("distill-gated-delta-continued-control.yaml");
  const mixbench::NamedParameters student = tiny_student(control);
  EXPECT_EQ(student.count("blocks.0.mixer.level_mix_weight"), 0u);
  const mixbench::DistillationConfig& distillation = mixbench::require_distillation(control);
  const mixbench::StageOptimizerStep stage_a = mixbench::stage_optimizer_step(student, distillation.stages[0], 10, 153);
  EXPECT_EQ(stage_a.adamw.trainable_names.size(), 6u);  // W_a, dt_bias, A_log, W_b, b_beta, readout scale
  EXPECT_EQ(decay_of(stage_a, "blocks.0.mixer.output_gate_weight"), -1.0f);
  for (const mixbench::DistillationStageConfig& stage : distillation.stages) {
    EXPECT_NO_THROW(mixbench::stage_optimizer_step(student, stage, 0, 10)) << stage.name;
  }
}

TEST(LogLinearGatedDeltaRecipes, should_reject_the_e3_recipe_when_its_method_section_is_missing) {
  mixbench::ExperimentConfig recipe = load_recipe("distill-log-linear-gated-delta.yaml");
  recipe.method_sections.erase("log_linear_gated_delta");
  EXPECT_THROW(tiny_student(recipe), std::invalid_argument);
}
