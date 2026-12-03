// The committed E2 recipes (#28): token budgets, comparison point, and learning-rate selectors that
// match real gated_delta tensor names. A glob that matches nothing, or a gate that silently lands in
// the wrong group, would otherwise surface only hours into a GPU run.
#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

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

// The student every recipe trains, on a tiny GPT-2 with the recipe's own method sections.
mixbench::NamedParameters tiny_student(const mixbench::ExperimentConfig& recipe, int layer_count) {
  const mixbench::DistillationConfig& distillation = mixbench::require_distillation(recipe);
  const std::shared_ptr<const mixbench::TokenMixer> mixer =
      mixbench::make_token_mixer(distillation.student.mixer_name, recipe.method_sections);
  mixbench::testing::TinyGpt2Shape shape;
  shape.layer_count = layer_count;
  return mixbench::transplant_mixers(mixbench::testing::make_tiny_hugging_face_weights(shape, 7, mx::Device::cpu),
                                     shape.head_count, *mixer, mx::Device::cpu)
      .parameters;
}

float field_of(const mixbench::StageOptimizerStep& step, const std::string& parameter_name, bool want_decay) {
  for (std::size_t parameter_index = 0; parameter_index < step.adamw.trainable_names.size(); ++parameter_index) {
    if (step.adamw.trainable_names[parameter_index] == parameter_name) {
      return want_decay ? step.adamw.weight_decays[parameter_index] : step.adamw.learning_rates[parameter_index];
    }
  }
  return -1.0f;  // not trainable in this stage
}

constexpr const char* kNewTensorNames[] = {
    "blocks.0.mixer.decay_gate_weight", "blocks.0.mixer.decay_gate_bias", "blocks.0.mixer.decay_rate_log",
    "blocks.0.mixer.write_gate_weight", "blocks.0.mixer.write_gate_bias", "blocks.0.mixer.readout_scale",
    "blocks.0.mixer.output_gate_weight"};

}  // namespace

TEST(GatedDeltaRecipes, should_plan_the_pure_and_hybrid_recipes_on_the_80m_token_budget_and_the_early_run_on_5m) {
  for (const char* config_name : {"distill-gated-delta.yaml", "distill-gated-delta-window-hybrid.yaml"}) {
    const mixbench::ExperimentConfig recipe = load_recipe(config_name);
    const mixbench::DistillationConfig& distillation = mixbench::require_distillation(recipe);
    const mixbench::DistillationPlan plan = mixbench::plan_distillation(distillation, 1024);
    ASSERT_EQ(plan.stages.size(), 3u) << config_name;
    EXPECT_EQ(plan.stages[0].step_count, 611) << config_name;
    EXPECT_EQ(plan.stages[1].step_count, 1221) << config_name;
    EXPECT_EQ(plan.stages[2].step_count, 611) << config_name;
    EXPECT_EQ(distillation.stages[0].comparison_point, mixbench::MixerComparisonPoint::AfterOutputProjection);
  }
  const mixbench::ExperimentConfig early_recipe = load_recipe("distill-gated-delta-stage-a-early.yaml");
  const mixbench::DistillationPlan early_plan =
      mixbench::plan_distillation(mixbench::require_distillation(early_recipe), 1024);
  ASSERT_EQ(early_plan.stages.size(), 1u);
  EXPECT_EQ(early_plan.stages[0].step_count, 153);
}

TEST(GatedDeltaRecipes, should_put_every_new_tensor_in_the_fast_group_and_the_projections_in_the_slow_one_in_stage_a) {
  const mixbench::ExperimentConfig recipe = load_recipe("distill-gated-delta.yaml");
  const mixbench::NamedParameters student = tiny_student(recipe, 1);
  const mixbench::DistillationConfig& distillation = mixbench::require_distillation(recipe);
  const mixbench::DistillationStageConfig& stage_a_config = distillation.stages[0];
  ASSERT_EQ(stage_a_config.learning_rate_groups.size(), 2u);
  EXPECT_DOUBLE_EQ(stage_a_config.learning_rate_groups[0].peak, 1.0e-3);  // gates
  EXPECT_DOUBLE_EQ(stage_a_config.learning_rate_groups[1].peak, 1.0e-4);  // projections
  const mixbench::StageOptimizerStep stage_a = mixbench::stage_optimizer_step(student, stage_a_config, 100, 611);
  ASSERT_EQ(stage_a.group_names, (std::vector<std::string>{"gates", "projections"}));
  EXPECT_EQ(stage_a.adamw.trainable_names.size(), 11u);  // GPT-2's four projections and the seven new tensors
  for (const char* new_tensor : kNewTensorNames) {
    EXPECT_FLOAT_EQ(field_of(stage_a, new_tensor, false), static_cast<float>(stage_a.group_learning_rates[0])) << new_tensor;
  }
  for (const char* projection : {"blocks.0.mixer.qkv_weight", "blocks.0.mixer.output_bias"}) {
    EXPECT_FLOAT_EQ(field_of(stage_a, projection, false), static_cast<float>(stage_a.group_learning_rates[1])) << projection;
  }
  EXPECT_EQ(field_of(stage_a, "blocks.0.ln_1.weight", false), -1.0f);  // the backbone is frozen in stage A
}

TEST(GatedDeltaRecipes, should_exempt_the_new_tensors_from_decay_and_train_everything_in_stages_b_and_c) {
  const mixbench::ExperimentConfig recipe = load_recipe("distill-gated-delta.yaml");
  const mixbench::NamedParameters student = tiny_student(recipe, 1);
  const mixbench::DistillationConfig& distillation = mixbench::require_distillation(recipe);
  for (std::size_t stage_index = 1; stage_index < distillation.stages.size(); ++stage_index) {
    const mixbench::StageOptimizerStep whole_model =
        mixbench::stage_optimizer_step(student, distillation.stages[stage_index], 0, 10);
    EXPECT_EQ(whole_model.adamw.trainable_names.size(), student.size());
    EXPECT_EQ(field_of(whole_model, "blocks.0.mixer.output_gate_weight", true), 0.0f);
    EXPECT_EQ(field_of(whole_model, "blocks.0.mixer.decay_gate_weight", true), 0.0f);
    EXPECT_FLOAT_EQ(field_of(whole_model, "blocks.0.mixer.qkv_weight", true), 0.05f);
  }
}

TEST(GatedDeltaRecipes, should_match_real_tensors_in_every_stage_of_the_twelve_block_window_hybrid) {
  const mixbench::ExperimentConfig recipe = load_recipe("distill-gated-delta-window-hybrid.yaml");
  const mixbench::NamedParameters student = tiny_student(recipe, 12);
  EXPECT_EQ(student.count("blocks.0.mixer.decay_gate_weight"), 1u);
  EXPECT_EQ(student.count("blocks.1.mixer.decay_gate_weight"), 0u);  // block 1 is the window
  const mixbench::DistillationConfig& distillation = mixbench::require_distillation(recipe);
  for (const mixbench::DistillationStageConfig& stage : distillation.stages) {
    EXPECT_NO_THROW(mixbench::stage_optimizer_step(student, stage, 0, 10)) << stage.name;
  }
  const mixbench::StageOptimizerStep stage_a = mixbench::stage_optimizer_step(student, distillation.stages[0], 0, 10);
  EXPECT_GT(field_of(stage_a, "blocks.1.mixer.qkv_weight", false), 0.0f);  // the window's projections train too
}

TEST(GatedDeltaRecipes, should_reject_a_recipe_whose_student_has_no_gated_delta_section) {
  mixbench::ExperimentConfig recipe = load_recipe("distill-gated-delta.yaml");
  recipe.method_sections.erase("gated_delta");
  EXPECT_THROW(tiny_student(recipe, 1), std::invalid_argument);
}
