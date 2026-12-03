#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "mlx_test_support.hpp"
#include "scoped_temp_path.hpp"
#include "mixbench/adamw.hpp"
#include "mixbench/checkpoint.hpp"
#include "mixbench/parameter_io.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class CheckpointTest : public support::DeviceTest {};

mixbench::TrainingCheckpoint sample_checkpoint(const mx::Device& device) {
  const mx::array weight = support::to_device_array(support::random_float_values(4, 3), {2, 2}, device);
  const mixbench::AdamMoment moment{
      support::to_device_array({0.1f, -0.2f, 0.3f, -0.4f}, {2, 2}, device),
      support::to_device_array({0.01f, 0.02f, 0.03f, 0.04f}, {2, 2}, device)};
  mixbench::TrainingCheckpoint checkpoint;
  checkpoint.parameters.emplace("blocks.0.mixer.query_weight", weight);
  checkpoint.moments.by_name.emplace("blocks.0.mixer.query_weight", moment);
  checkpoint.completed_steps = 4;
  checkpoint.epoch = 1;
  checkpoint.bad_epochs = 2;
  checkpoint.best_validation_loss = std::numeric_limits<double>::infinity();
  checkpoint.run_name = "round-trip";
  return checkpoint;
}

}  // namespace

TEST_P(CheckpointTest, should_round_trip_a_parameter_both_moments_and_an_infinite_best_loss) {
  const support::ScopedTempPath file("mixbench_checkpoint_round_trip.safetensors");
  const mixbench::TrainingCheckpoint original = sample_checkpoint(GetParam());
  mixbench::save_training_checkpoint(file.path(), original);
  const mixbench::TrainingCheckpoint loaded = mixbench::load_training_checkpoint(file.path());

  EXPECT_EQ(loaded.completed_steps, 4);
  EXPECT_EQ(loaded.epoch, 1);
  EXPECT_EQ(loaded.bad_epochs, 2);
  EXPECT_TRUE(std::isinf(loaded.best_validation_loss));
  EXPECT_EQ(loaded.run_name, "round-trip");
  ASSERT_EQ(loaded.parameters.size(), 1u);
  ASSERT_EQ(loaded.moments.by_name.size(), 1u);
  EXPECT_EQ(support::to_host_floats(loaded.parameters.at("blocks.0.mixer.query_weight")),
            support::to_host_floats(original.parameters.at("blocks.0.mixer.query_weight")));
  const mixbench::AdamMoment& loaded_moment = loaded.moments.by_name.at("blocks.0.mixer.query_weight");
  const mixbench::AdamMoment& original_moment = original.moments.by_name.at("blocks.0.mixer.query_weight");
  EXPECT_EQ(support::to_host_floats(loaded_moment.first_moment), support::to_host_floats(original_moment.first_moment));
  EXPECT_EQ(support::to_host_floats(loaded_moment.second_moment), support::to_host_floats(original_moment.second_moment));
}

TEST_P(CheckpointTest, should_round_trip_a_checkpoint_with_no_tensors) {
  const support::ScopedTempPath file("mixbench_checkpoint_empty.safetensors");
  mixbench::TrainingCheckpoint original;
  original.run_name = "empty";
  original.best_validation_loss = 0.0;
  mixbench::save_training_checkpoint(file.path(), original);
  const mixbench::TrainingCheckpoint loaded = mixbench::load_training_checkpoint(file.path());
  EXPECT_TRUE(loaded.parameters.empty());
  EXPECT_TRUE(loaded.moments.by_name.empty());
  EXPECT_EQ(loaded.completed_steps, 0);
  EXPECT_EQ(loaded.run_name, "empty");
}

TEST_P(CheckpointTest, should_reject_a_file_without_training_metadata_a_lone_second_moment_and_a_negative_step) {
  const support::ScopedTempPath bare("mixbench_checkpoint_bare.safetensors");
  mixbench::save_named_parameters(bare.path(), {{"weight", mx::zeros({2}, mx::float32)}});
  try {
    mixbench::load_training_checkpoint(bare.path());
    FAIL() << "a parameter file is not a training checkpoint";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("metadata"), std::string::npos);
  }

  const support::ScopedTempPath lone_second("mixbench_checkpoint_second_only.safetensors");
  std::unordered_map<std::string, mx::array> tensors = {
      {"weight", mx::zeros({2}, mx::float32)},
      {"optim.second.weight", mx::zeros({2}, mx::float32)},
  };
  const std::unordered_map<std::string, std::string> metadata = {
      {"step", "1"}, {"epoch", "0"}, {"bad_epochs", "0"}, {"best_validation_loss", "1"}, {"run_name", "partial"},
  };
  mx::save_safetensors(lone_second.path().string(), tensors, metadata);
  EXPECT_THROW(mixbench::load_training_checkpoint(lone_second.path()), std::invalid_argument);

  const support::ScopedTempPath negative_step("mixbench_checkpoint_negative.safetensors");
  mixbench::TrainingCheckpoint checkpoint = sample_checkpoint(GetParam());
  checkpoint.completed_steps = -1;
  mixbench::save_training_checkpoint(negative_step.path(), checkpoint);
  EXPECT_THROW(mixbench::load_training_checkpoint(negative_step.path()), std::invalid_argument);
}

TEST_P(CheckpointTest, should_round_trip_extra_metadata_and_reject_a_key_that_shadows_a_counter) {
  const support::ScopedTempPath file("mixbench_checkpoint_extra_metadata.safetensors");
  mixbench::TrainingCheckpoint checkpoint = sample_checkpoint(GetParam());
  checkpoint.extra_metadata = {{"distillation.stage", "A"}, {"distillation.stage_step", "7"}};
  mixbench::save_training_checkpoint(file.path(), checkpoint);
  const mixbench::TrainingCheckpoint loaded = mixbench::load_training_checkpoint(file.path());
  EXPECT_EQ(loaded.extra_metadata.at("distillation.stage"), "A");
  EXPECT_EQ(loaded.extra_metadata.at("distillation.stage_step"), "7");
  EXPECT_FALSE(loaded.extra_metadata.contains("step")) << "counters are not extra metadata";
  checkpoint.extra_metadata = {{"step", "9"}};
  EXPECT_THROW(mixbench::save_training_checkpoint(file.path(), checkpoint), std::invalid_argument);
}

TEST_P(CheckpointTest, should_throw_a_runtime_error_when_the_file_is_missing) {
  const support::ScopedTempPath file("mixbench_checkpoint_absent.safetensors");
  try {
    mixbench::load_training_checkpoint(file.path());
    FAIL() << "the path was never written";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("cannot read"), std::string::npos);
  }
}

MIXBENCH_INSTANTIATE_DEVICE_TESTS(CheckpointTest);
