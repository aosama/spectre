#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include "mixbench/experiment_config.hpp"

namespace {

std::string training_yaml(bool cotraining, const std::string& groups_yaml) {
  return std::string("training:\n  mixer: softmax\n  cotraining: ") + (cotraining ? "true" : "false") +
         "\n  resume: false\n  micro_batch: 2\n  accumulation_steps: 1\n  max_epochs: 1\n  warmup_steps: 0\n"
         "  learning_rate_peak: 0.001\n  learning_rate_floor: 0.0001\n  weight_decay: 0.0\n"
         "  gradient_clip_norm: 1.0\n  early_stop_patience: 1\n  wall_clock_budget_seconds: 60\n"
         "  save_every_steps: 1\n  log_every_steps: 1\n  seed: 1\n  checkpoint_directory: checkpoints\n"
         "  run_name: groups\n  embedding_dropout: 0.0\n  residual_dropout: 0.0\n  attention_dropout: 0.0\n" +
         groups_yaml;
}

const mixbench::TrainingRunConfig& parsed_training(const mixbench::ExperimentConfig& experiment) {
  return mixbench::require_training_run(experiment);
}

}  // namespace

TEST(LearningRateGroupsConfig, should_default_to_the_groups_cotraining_implies) {
  const mixbench::ExperimentConfig frozen = mixbench::parse_experiment_config(training_yaml(false, ""));
  ASSERT_EQ(parsed_training(frozen).learning_rate_groups.size(), 1u);
  EXPECT_EQ(parsed_training(frozen).learning_rate_groups[0].selection.group_name, "mixer");
  const mixbench::ExperimentConfig cotrained = mixbench::parse_experiment_config(training_yaml(true, ""));
  ASSERT_EQ(parsed_training(cotrained).learning_rate_groups.size(), 2u);
  EXPECT_EQ(parsed_training(cotrained).learning_rate_groups[1].selection.group_name, "backbone");
}

// Before the rule, cotraining: true was silently dropped once groups were
// present, so a config that meant to train the backbone quietly froze it.
TEST(LearningRateGroupsConfig, should_reject_cotraining_together_with_explicit_groups) {
  const std::string mixer_only = "  learning_rate_groups:\n    - {name: m, select: [mixer], learning_rate_scale: 1}\n";
  try {
    mixbench::parse_experiment_config(training_yaml(true, mixer_only));
    FAIL() << "cotraining with explicit groups must be refused";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("both cotraining: true and learning_rate_groups"), std::string::npos)
        << error.what();
  }
  const std::string with_backbone = mixer_only + "    - {name: b, select: [backbone], learning_rate_scale: 0.1}\n";
  EXPECT_THROW(mixbench::parse_experiment_config(training_yaml(true, with_backbone)), std::invalid_argument)
      << "even groups that agree with cotraining are two answers to one question";
  EXPECT_EQ(parsed_training(mixbench::parse_experiment_config(training_yaml(false, with_backbone)))
                .learning_rate_groups.size(),
            2u)
      << "cotraining: false with groups is the supported form";
}

TEST(LearningRateGroupsConfig, should_read_explicit_groups_in_order) {
  const std::string groups_yaml =
      "  learning_rate_groups:\n"
      "    - name: maps\n      select: [\"blocks.*.mixer.feature_map_*\"]\n      learning_rate_scale: 10\n"
      "    - name: rest\n      select: [mixer, backbone]\n      learning_rate_scale: 0.5\n";
  const mixbench::ExperimentConfig experiment = mixbench::parse_experiment_config(training_yaml(false, groups_yaml));
  const auto& groups = parsed_training(experiment).learning_rate_groups;
  ASSERT_EQ(groups.size(), 2u);
  EXPECT_EQ(groups[0].selection.selectors, (std::vector<std::string>{"blocks.*.mixer.feature_map_*"}));
  EXPECT_DOUBLE_EQ(groups[0].learning_rate_scale, 10.0);
  EXPECT_EQ(groups[1].selection.selectors, (std::vector<std::string>{"mixer", "backbone"}));
  EXPECT_FALSE(groups[0].weight_decay.has_value()) << "no override means the run's weight_decay";
}

TEST(LearningRateGroupsConfig, should_read_a_per_group_weight_decay_override_and_reject_a_negative_one) {
  const std::string override_yaml =
      "  learning_rate_groups:\n"
      "    - {name: maps, select: [\"*_feature_map_weight\"], learning_rate_scale: 10, weight_decay: 0}\n"
      "    - {name: rest, select: [mixer], learning_rate_scale: 1}\n";
  const mixbench::ExperimentConfig experiment = mixbench::parse_experiment_config(training_yaml(false, override_yaml));
  ASSERT_TRUE(parsed_training(experiment).learning_rate_groups[0].weight_decay.has_value());
  EXPECT_EQ(*parsed_training(experiment).learning_rate_groups[0].weight_decay, 0.0);
  const std::string negative =
      "  learning_rate_groups:\n    - {name: a, select: [mixer], learning_rate_scale: 1, weight_decay: -0.1}\n";
  EXPECT_THROW(mixbench::parse_experiment_config(training_yaml(false, negative)), std::invalid_argument);
}

TEST(LearningRateGroupsConfig, should_reject_empty_duplicate_unscaled_or_misspelled_groups) {
  EXPECT_THROW(mixbench::parse_experiment_config(training_yaml(false, "  learning_rate_groups: []\n")),
               std::invalid_argument);
  const std::string duplicate =
      "  learning_rate_groups:\n    - {name: a, select: [mixer], learning_rate_scale: 1}\n"
      "    - {name: a, select: [backbone], learning_rate_scale: 1}\n";
  EXPECT_THROW(mixbench::parse_experiment_config(training_yaml(false, duplicate)), std::invalid_argument);
  const std::string zero_scale = "  learning_rate_groups:\n    - {name: a, select: [mixer], learning_rate_scale: 0}\n";
  EXPECT_THROW(mixbench::parse_experiment_config(training_yaml(false, zero_scale)), std::invalid_argument);
  const std::string no_selectors = "  learning_rate_groups:\n    - {name: a, select: [], learning_rate_scale: 1}\n";
  EXPECT_THROW(mixbench::parse_experiment_config(training_yaml(false, no_selectors)), std::invalid_argument);
  const std::string unknown_key = "  learning_rate_groups:\n    - {name: a, select: [mixer], scale: 1}\n";
  EXPECT_THROW(mixbench::parse_experiment_config(training_yaml(false, unknown_key)), std::invalid_argument);
}
