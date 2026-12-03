#include <gtest/gtest.h>

#include <filesystem>
#include <stdexcept>
#include <string>

#include "mixbench/distillation_stage_plan.hpp"
#include "mixbench/experiment_config.hpp"

namespace {

const char* kRunSettings =
    "distillation:\n"
    "  student:\n    mixer: softmax\n"
    "  teacher:\n    checkpoint_path: \"\"\n"
    "  micro_batch: 2\n  accumulation_steps: 4\n  seed: 7\n  resume: false\n"
    "  checkpoint_directory: checkpoints\n  run_name: distill\n  save_every_steps: 10\n"
    "  wall_clock_budget_seconds: 3600\n";

const char* kStageA =
    "    - name: A\n      enabled: true\n      objective: layer_output_matching\n"
    "      comparison_point: before_output_projection\n      budget_tokens: 20000000\n"
    "      weight_decay: 0.0\n      gradient_clip_norm: 1.0\n"
    "      learning_rate_groups:\n"
    "        - {name: new, select: [\"blocks.*.mixer.feature_map_*\"], peak: 1.0e-2, floor: 1.0e-2}\n"
    "        - {name: mixer, select: [mixer], peak: 1.0e-3, floor: 1.0e-5, weight_decay: 0.01}\n";

const char* kStageB =
    "    - name: B\n      enabled: false\n      objective: logit_kl\n      budget_steps: 30\n"
    "      warmup_steps: 5\n      weight_decay: 0.05\n      gradient_clip_norm: 1.0\n      loss_scale: 2\n"
    "      log_every_steps: 3\n      validate_every_steps: 10\n      residual_dropout: 0.1\n"
    "      learning_rate_groups:\n        - {name: all, select: [all], peak: 1.0e-4, floor: 1.0e-5}\n";

std::string distillation_yaml(const std::string& stages_yaml, const std::string& extra_run_settings = "") {
  return std::string(kRunSettings) + extra_run_settings + "  stages:\n" + stages_yaml;
}

void expect_rejected(const std::string& yaml_text, const std::string& expected_fragment) {
  try {
    mixbench::parse_experiment_config(yaml_text);
    FAIL() << "expected a rejection mentioning '" << expected_fragment << "'";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find(expected_fragment), std::string::npos) << error.what();
  }
}

}  // namespace

TEST(DistillationConfig, should_read_stages_in_order_with_their_budgets_groups_and_defaults) {
  const mixbench::ExperimentConfig experiment =
      mixbench::parse_experiment_config(distillation_yaml(std::string(kStageA) + kStageB));
  const mixbench::DistillationConfig& distillation = mixbench::require_distillation(experiment);
  EXPECT_EQ(distillation.student.mixer_name, "softmax");
  EXPECT_EQ(distillation.stop_after_steps, 0);
  EXPECT_EQ(distillation.validation_block_count, 0);
  ASSERT_EQ(distillation.stages.size(), 2u);
  const mixbench::DistillationStageConfig& stage_a = distillation.stages[0];
  EXPECT_EQ(stage_a.objective, mixbench::DistillationObjective::LayerOutputMatching);
  EXPECT_EQ(stage_a.comparison_point, mixbench::MixerComparisonPoint::BeforeOutputProjection);
  EXPECT_EQ(stage_a.budget_tokens, 20000000);
  EXPECT_EQ(stage_a.budget_steps, 0);
  EXPECT_EQ(stage_a.log_every_steps, 10);
  EXPECT_DOUBLE_EQ(stage_a.loss_scale, 1.0);
  ASSERT_EQ(stage_a.learning_rate_groups.size(), 2u);
  EXPECT_FALSE(stage_a.learning_rate_groups[0].weight_decay.has_value());
  EXPECT_DOUBLE_EQ(*stage_a.learning_rate_groups[1].weight_decay, 0.01);
  const mixbench::DistillationStageConfig& stage_b = distillation.stages[1];
  EXPECT_FALSE(stage_b.enabled);
  EXPECT_EQ(stage_b.objective, mixbench::DistillationObjective::LogitKl);
  EXPECT_EQ(stage_b.budget_steps, 30);
  EXPECT_FLOAT_EQ(stage_b.residual_dropout, 0.1f);
  EXPECT_EQ(stage_b.validate_every_steps, 10);
}

TEST(DistillationConfig, should_reject_a_stage_with_no_budget_or_both_budgets) {
  const std::string stage_head =
      "    - name: C\n      enabled: true\n      objective: cross_entropy\n      weight_decay: 0\n"
      "      gradient_clip_norm: 1\n      learning_rate_groups:\n        - {name: m, select: [mixer], peak: 1, floor: 0}\n";
  expect_rejected(distillation_yaml(stage_head), "exactly one of budget_tokens and budget_steps");
  expect_rejected(distillation_yaml(stage_head + "      budget_steps: 2\n      budget_tokens: 2\n"),
                  "exactly one of budget_tokens and budget_steps");
  expect_rejected(distillation_yaml(stage_head + "      budget_steps: 0\n"), "budget_steps must be positive");
}

TEST(DistillationConfig, should_tie_the_comparison_point_and_the_dropout_ban_to_layer_matching) {
  std::string kl_with_point = kStageB;
  kl_with_point.insert(kl_with_point.find("      budget_steps"), "      comparison_point: after_output_projection\n");
  expect_rejected(distillation_yaml(std::string(kStageA) + kl_with_point), "comparison_point exactly when");
  std::string matching_without_point = kStageA;
  matching_without_point.erase(matching_without_point.find("      comparison_point"),
                               std::string("      comparison_point: before_output_projection\n").size());
  expect_rejected(distillation_yaml(matching_without_point), "comparison_point exactly when");
  std::string matching_with_dropout = kStageA;
  matching_with_dropout.insert(matching_with_dropout.find("      weight_decay"), "      embedding_dropout: 0.1\n");
  expect_rejected(distillation_yaml(matching_with_dropout), "dropout off");
}

TEST(DistillationConfig, should_reject_repeated_or_all_disabled_stages_and_unknown_values) {
  expect_rejected(distillation_yaml(std::string(kStageA) + kStageA), "repeats stage name 'A'");
  std::string disabled_a = kStageA;
  disabled_a.replace(disabled_a.find("enabled: true"), std::string("enabled: true").size(), "enabled: false");
  expect_rejected(distillation_yaml(disabled_a + kStageB), "at least one enabled stage");
  std::string unknown_objective = kStageB;
  unknown_objective.replace(unknown_objective.find("logit_kl"), 8, "hidden_mse");
  expect_rejected(distillation_yaml(std::string(kStageA) + unknown_objective), "objective must be");
  expect_rejected(distillation_yaml(kStageA, "  epochs: 3\n"), "unknown key 'epochs'");
  std::string inverted_rates = kStageB;
  inverted_rates.replace(inverted_rates.find("floor: 1.0e-5"), 13, "floor: 1.0e-3");
  expect_rejected(distillation_yaml(std::string(kStageA) + inverted_rates), "0 <= floor <= peak");
  expect_rejected(distillation_yaml(std::string(kStageA) + "    - {}\n"), "missing required key 'name'");
}

TEST(DistillationConfig, should_load_the_committed_configs_and_plan_e02_stage_a_as_20m_tokens) {
  const std::filesystem::path config_directory(MIXBENCH_CONFIG_DIR);
  for (const char* config_name : {"distill-softmax-wiring.yaml", "distill-throughput.yaml"}) {
    EXPECT_NO_THROW(mixbench::require_distillation(mixbench::load_experiment_config(config_directory / config_name)))
        << config_name;
  }
  const mixbench::ExperimentConfig e02 =
      mixbench::load_experiment_config(config_directory / "distill-e0.2-relearned-softmax-stage-a.yaml");
  const mixbench::DistillationPlan plan = mixbench::plan_distillation(mixbench::require_distillation(e02), 1024);
  EXPECT_EQ(plan.tokens_per_step, 32768);
  EXPECT_EQ(plan.total_steps, 611);
  EXPECT_DOUBLE_EQ(mixbench::require_distillation(e02).student.reinitialize_mixer_std, 0.02);
}

TEST(DistillationConfig, should_reject_a_reinitialized_student_loaded_from_a_checkpoint) {
  std::string run_settings = kRunSettings;
  run_settings.replace(run_settings.find("    mixer: softmax\n"), 19,
                       "    mixer: softmax\n    checkpoint_path: some.safetensors\n    reinitialize_mixer_std: 0.02\n");
  expect_rejected(run_settings + "  stages:\n" + kStageA, "applies to a transplant");
}
