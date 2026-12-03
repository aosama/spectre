#include "mixbench/generation_models.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "mlx_test_support.hpp"
#include "scoped_temp_path.hpp"
#include "tiny_generation_files.hpp"

namespace {

using mixbench::testing::DeviceTest;
namespace mx = mlx::core;

mixbench::ExperimentConfig tiny_experiment(const std::filesystem::path& weights_path, int head_count) {
  mixbench::ExperimentConfig experiment;
  experiment.gpt2 = mixbench::Gpt2SourceConfig{head_count, weights_path.string()};
  return experiment;
}

mixbench::GenerationModelConfig model_entry(const std::string& mixer_name, const std::string& checkpoint_path) {
  mixbench::GenerationModelConfig model_config;
  model_config.display_name = mixer_name;
  model_config.mixer_name = mixer_name;
  model_config.checkpoint_path = checkpoint_path;
  return model_config;
}

std::vector<float> logits_of(const mixbench::GenerationModel& model, const mx::Device& device) {
  const std::vector<std::int32_t> token_ids = {1, 5, 9, 2};
  return mixbench::testing::to_host_floats(mixbench::gpt2_logits(
      model.spec, model.parameters, mx::array(token_ids.begin(), {1, 4}, mx::int32), mixbench::Gpt2ForwardOptions{},
      device));
}

class GenerationModels : public DeviceTest {};

}  // namespace

TEST(GenerationMethodSections, should_replace_only_the_sections_a_model_names) {
  const mixbench::MethodSections top_level = {{"sliding_window", "window_size: 64\n"}, {"hedgehog", "window_size: 64\n"}};
  const mixbench::MethodSections merged =
      mixbench::generation_method_sections(top_level, {{"sliding_window", "window_size: 128\n"}});
  EXPECT_EQ(merged.at("sliding_window"), "window_size: 128\n");
  EXPECT_EQ(merged.at("hedgehog"), "window_size: 64\n");
}

TEST(GenerationMethodSections, should_keep_the_top_level_sections_when_a_model_has_none) {
  const mixbench::MethodSections top_level = {{"gated_delta", "chunk_size: 64\n"}};
  EXPECT_EQ(mixbench::generation_method_sections(top_level, {}), top_level);
  EXPECT_TRUE(mixbench::generation_method_sections({}, {}).empty());
}

TEST_P(GenerationModels, should_build_the_same_model_from_a_checkpoint_as_from_the_transplant) {
  const mixbench::testing::ScopedTempDirectory folder("generation-models");
  const mixbench::testing::TinyGpt2Shape shape;
  mixbench::testing::write_tiny_generation_files(shape, 21, GetParam(), folder.path() / "weights.safetensors",
                                                 folder.path() / "softmax.safetensors");
  const mixbench::ExperimentConfig experiment = tiny_experiment(folder.path() / "weights.safetensors", shape.head_count);
  const mixbench::GenerationModel transplanted =
      mixbench::load_generation_model(experiment, model_entry("softmax", ""), GetParam());
  const mixbench::GenerationModel from_checkpoint = mixbench::load_generation_model(
      experiment, model_entry("softmax", (folder.path() / "softmax.safetensors").string()), GetParam());
  EXPECT_EQ(from_checkpoint.spec.architecture.vocabulary_size, shape.vocabulary_size);
  EXPECT_EQ(from_checkpoint.parameters.size(), transplanted.parameters.size());
  EXPECT_EQ(logits_of(from_checkpoint, GetParam()), logits_of(transplanted, GetParam()));
}

TEST_P(GenerationModels, should_build_a_mixer_from_the_model_s_own_methods_block) {
  const mixbench::testing::ScopedTempDirectory folder("generation-models-methods");
  const mixbench::testing::TinyGpt2Shape shape;
  mixbench::testing::write_tiny_generation_files(shape, 22, GetParam(), folder.path() / "weights.safetensors",
                                                 folder.path() / "softmax.safetensors");
  const mixbench::ExperimentConfig experiment = tiny_experiment(folder.path() / "weights.safetensors", shape.head_count);
  mixbench::GenerationModelConfig window_entry = model_entry("sliding_window", "");
  EXPECT_THROW(mixbench::load_generation_model(experiment, window_entry, GetParam()), std::invalid_argument)
      << "sliding_window has no default window, so without settings it cannot be built";
  window_entry.method_sections = {{"sliding_window", "window_size: 2\n"}};
  const mixbench::GenerationModel window_model = mixbench::load_generation_model(experiment, window_entry, GetParam());
  EXPECT_EQ(window_model.spec.mixer->name(), "sliding_window");
}

TEST_P(GenerationModels, should_reject_an_unknown_mixer_or_a_missing_checkpoint) {
  const mixbench::testing::ScopedTempDirectory folder("generation-models-negative");
  const mixbench::testing::TinyGpt2Shape shape;
  mixbench::testing::write_tiny_generation_files(shape, 23, GetParam(), folder.path() / "weights.safetensors",
                                                 folder.path() / "softmax.safetensors");
  const mixbench::ExperimentConfig experiment = tiny_experiment(folder.path() / "weights.safetensors", shape.head_count);
  EXPECT_THROW(mixbench::load_generation_model(experiment, model_entry("no_such_mixer", ""), GetParam()),
               std::invalid_argument);
  EXPECT_ANY_THROW(mixbench::load_generation_model(
      experiment, model_entry("softmax", (folder.path() / "missing.safetensors").string()), GetParam()));
}

MIXBENCH_INSTANTIATE_DEVICE_TESTS(GenerationModels);
