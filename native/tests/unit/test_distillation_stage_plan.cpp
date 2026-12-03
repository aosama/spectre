#include <gtest/gtest.h>

#include <stdexcept>

#include "mixbench/distillation_stage_plan.hpp"

namespace {

mixbench::DistillationStageConfig stage_named(const char* stage_name, std::int64_t budget_tokens, int budget_steps,
                                              bool enabled = true) {
  mixbench::DistillationStageConfig stage;
  stage.name = stage_name;
  stage.enabled = enabled;
  stage.budget_tokens = budget_tokens;
  stage.budget_steps = budget_steps;
  return stage;
}

mixbench::DistillationConfig three_stage_config() {
  mixbench::DistillationConfig distillation;
  distillation.micro_batch = 2;
  distillation.accumulation_steps = 4;
  distillation.stages = {stage_named("A", 20000, 0), stage_named("B", 0, 5, false), stage_named("C", 0, 3)};
  return distillation;
}

}  // namespace

TEST(DistillationStagePlan, should_turn_a_token_budget_into_enough_whole_steps) {
  // 2 x 4 x 1024 = 8192 tokens per step.
  EXPECT_EQ(mixbench::stage_step_count(stage_named("A", 8192, 0), 8192), 1);
  EXPECT_EQ(mixbench::stage_step_count(stage_named("A", 8193, 0), 8192), 2);
  EXPECT_EQ(mixbench::stage_step_count(stage_named("A", 1, 0), 8192), 1);
  EXPECT_EQ(mixbench::stage_step_count(stage_named("A", 20000000, 0), 8192), 2442);
  EXPECT_EQ(mixbench::stage_step_count(stage_named("A", 0, 17), 8192), 17);
  EXPECT_THROW(mixbench::stage_step_count(stage_named("A", 8192, 0), 0), std::invalid_argument);
}

TEST(DistillationStagePlan, should_skip_disabled_stages_and_lay_the_rest_end_to_end) {
  const mixbench::DistillationPlan plan = mixbench::plan_distillation(three_stage_config(), 1024);
  EXPECT_EQ(plan.tokens_per_step, 8192);
  ASSERT_EQ(plan.stages.size(), 2u);
  EXPECT_EQ(plan.stages[0].name, "A");
  EXPECT_EQ(plan.stages[0].step_count, 3);
  EXPECT_EQ(plan.stages[1].name, "C");
  EXPECT_EQ(plan.stages[1].config_index, 2u);
  EXPECT_EQ(plan.stages[1].first_step, 3);
  EXPECT_EQ(plan.total_steps, 6);
}

TEST(DistillationStagePlan, should_locate_every_global_step_and_reject_steps_outside_the_plan) {
  const mixbench::DistillationPlan plan = mixbench::plan_distillation(three_stage_config(), 1024);
  EXPECT_EQ(mixbench::locate_step(plan, 0).plan_index, 0u);
  EXPECT_EQ(mixbench::locate_step(plan, 2).step_in_stage, 2);
  EXPECT_EQ(mixbench::locate_step(plan, 3).plan_index, 1u);
  EXPECT_EQ(mixbench::locate_step(plan, 3).step_in_stage, 0);
  EXPECT_EQ(mixbench::locate_step(plan, 5).step_in_stage, 2);
  EXPECT_THROW(mixbench::locate_step(plan, 6), std::out_of_range);
  EXPECT_THROW(mixbench::locate_step(plan, -1), std::out_of_range);
}

TEST(DistillationStagePlan, should_reject_all_disabled_stages_and_blocks_too_short_to_predict) {
  mixbench::DistillationConfig distillation = three_stage_config();
  EXPECT_THROW(mixbench::plan_distillation(distillation, 1), std::invalid_argument);
  for (mixbench::DistillationStageConfig& stage : distillation.stages) {
    stage.enabled = false;
  }
  EXPECT_THROW(mixbench::plan_distillation(distillation, 1024), std::invalid_argument);
}
