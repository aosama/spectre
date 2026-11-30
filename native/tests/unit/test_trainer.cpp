#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "mlx_test_support.hpp"
#include "scoped_temp_path.hpp"
#include "mixbench/checkpoint.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "mixbench/trainer.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class TrainerStepTest : public support::DeviceTest {};

mixbench::OptimizerStepRequest step_request(const mixbench::ImportedGpt2& imported, float learning_rate,
                                           int adam_step_index) {
  mixbench::OptimizerStepRequest request;
  request.spec.architecture = imported.architecture;
  request.spec.mixer = std::make_shared<mixbench::softmax_attention::SoftmaxAttentionMixer>();
  request.learning_rate = learning_rate;
  request.weight_decay = 0.05f;
  request.gradient_clip_norm = 1.0f;
  request.adam_step_index = adam_step_index;
  return request;
}

void run_steps(mixbench::NamedParameters& parameters, mixbench::OptimizerMoments& moments,
               const std::vector<mx::array>& token_batches, const mixbench::ImportedGpt2& imported,
               const std::vector<float>& learning_rates, int first_adam_step_index, const mx::Device& device) {
  for (std::size_t step_offset = 0; step_offset < learning_rates.size(); ++step_offset) {
    const mixbench::OptimizerStepRequest request =
        step_request(imported, learning_rates[step_offset], first_adam_step_index + static_cast<int>(step_offset));
    mixbench::one_optimizer_step(parameters, moments, token_batches, request, {}, device);
  }
}

void expect_same_floats(const std::vector<float>& actual, const std::vector<float>& expected, const std::string& name) {
  ASSERT_EQ(actual.size(), expected.size()) << name;
  for (std::size_t entry_index = 0; entry_index < actual.size(); ++entry_index) {
    EXPECT_EQ(actual[entry_index], expected[entry_index]) << name << " entry " << entry_index;
  }
}

}  // namespace

TEST_P(TrainerStepTest, should_reject_an_optimizer_step_with_no_micro_batches) {
  const support::TinyGpt2Shape shape;
  mixbench::ImportedGpt2 imported =
      mixbench::import_hugging_face_gpt2(support::make_tiny_hugging_face_weights(shape, 2, GetParam()), shape.head_count,
                                        GetParam());
  mixbench::OptimizerMoments moments;
  try {
    mixbench::one_optimizer_step(imported.parameters, moments, {}, step_request(imported, 1e-3f, 1), {}, GetParam());
    FAIL() << "a step with nothing to average has no gradient";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("micro-batch"), std::string::npos);
  }
}

TEST_P(TrainerStepTest, should_resume_from_a_checkpoint_and_match_an_uninterrupted_run) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported =
      mixbench::import_hugging_face_gpt2(support::make_tiny_hugging_face_weights(shape, 6, GetParam()), shape.head_count,
                                        GetParam());
  const std::vector<mx::array> token_batches = {
      support::tiny_token_batch(2, 4, shape.vocabulary_size, 8, GetParam())};
  const std::vector<float> learning_rates = {1.0e-3f, 2.0e-3f, 5.0e-4f};

  mixbench::NamedParameters uninterrupted = imported.parameters;
  mixbench::OptimizerMoments uninterrupted_moments;
  run_steps(uninterrupted, uninterrupted_moments, token_batches, imported, learning_rates, 1, GetParam());

  mixbench::NamedParameters resumed = imported.parameters;
  mixbench::OptimizerMoments resumed_moments;
  run_steps(resumed, resumed_moments, token_batches, imported, {learning_rates[0]}, 1, GetParam());
  const support::ScopedTempPath checkpoint_file("mixbench_trainer_resume.safetensors");
  mixbench::TrainingCheckpoint checkpoint;
  checkpoint.parameters = resumed;
  checkpoint.moments = resumed_moments;
  checkpoint.completed_steps = 1;
  checkpoint.run_name = "resume";
  mixbench::save_training_checkpoint(checkpoint_file.path(), checkpoint);
  const mixbench::TrainingCheckpoint loaded = mixbench::load_training_checkpoint(checkpoint_file.path());
  resumed = loaded.parameters;
  resumed_moments = loaded.moments;
  run_steps(resumed, resumed_moments, token_batches, imported, {learning_rates[1], learning_rates[2]}, 2, GetParam());

  ASSERT_EQ(resumed.size(), uninterrupted.size());
  ASSERT_EQ(resumed_moments.by_name.size(), uninterrupted_moments.by_name.size());
  for (const auto& [parameter_name, parameter] : uninterrupted) {
    expect_same_floats(support::to_host_floats(resumed.at(parameter_name)), support::to_host_floats(parameter),
                       parameter_name);
    const auto resumed_moment = resumed_moments.by_name.find(parameter_name);
    const auto uninterrupted_moment = uninterrupted_moments.by_name.find(parameter_name);
    ASSERT_EQ(resumed_moment == resumed_moments.by_name.end(),
              uninterrupted_moment == uninterrupted_moments.by_name.end())
        << parameter_name;
    if (uninterrupted_moment == uninterrupted_moments.by_name.end()) {
      continue;
    }
    expect_same_floats(support::to_host_floats(resumed_moment->second.first_moment),
                       support::to_host_floats(uninterrupted_moment->second.first_moment),
                       parameter_name + " first moment");
    expect_same_floats(support::to_host_floats(resumed_moment->second.second_moment),
                       support::to_host_floats(uninterrupted_moment->second.second_moment),
                       parameter_name + " second moment");
  }
  EXPECT_EQ(uninterrupted_moments.by_name.count("token_embedding.weight"), 0u);
  EXPECT_EQ(support::to_host_floats(resumed.at("token_embedding.weight")),
            support::to_host_floats(imported.parameters.at("token_embedding.weight")));
}

MIXBENCH_INSTANTIATE_DEVICE_TESTS(TrainerStepTest);
