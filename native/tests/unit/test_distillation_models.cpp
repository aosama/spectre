#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"
#include "mixbench/distillation_models.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

mixbench::NamedParameters model_with_one_large_mixer_matrix() {
  mixbench::NamedParameters parameters;
  parameters.emplace("blocks.0.mixer.qkv_weight", mx::ones({64, 96}, mx::float32));
  parameters.emplace("blocks.0.mixer.qkv_bias", mx::ones({96}, mx::float32));
  parameters.emplace("blocks.0.mlp.up_weight", mx::ones({4, 4}, mx::float32));
  return parameters;
}

double sample_standard_deviation(const std::vector<float>& values) {
  double sum_of_squares = 0.0;
  for (const float value : values) {
    sum_of_squares += static_cast<double>(value) * value;
  }
  return std::sqrt(sum_of_squares / static_cast<double>(values.size()));
}

}  // namespace

TEST(DistillationModels, should_redraw_mixer_matrices_zero_mixer_vectors_and_leave_the_backbone) {
  mixbench::NamedParameters parameters = model_with_one_large_mixer_matrix();
  mixbench::reinitialize_mixer_parameters(parameters, 0.02, 42, mx::Device::cpu);
  const std::vector<float> redrawn = support::to_host_floats(parameters.at("blocks.0.mixer.qkv_weight"));
  EXPECT_NEAR(sample_standard_deviation(redrawn), 0.02, 0.002);
  EXPECT_EQ(support::to_host_floats(parameters.at("blocks.0.mixer.qkv_bias")), std::vector<float>(96, 0.0f));
  EXPECT_EQ(support::to_host_floats(parameters.at("blocks.0.mlp.up_weight")), std::vector<float>(16, 1.0f));
}

TEST(DistillationModels, should_redraw_the_same_values_for_the_same_seed_only) {
  mixbench::NamedParameters first = model_with_one_large_mixer_matrix();
  mixbench::NamedParameters second = model_with_one_large_mixer_matrix();
  mixbench::NamedParameters other_seed = model_with_one_large_mixer_matrix();
  mixbench::reinitialize_mixer_parameters(first, 0.02, 42, mx::Device::cpu);
  mixbench::reinitialize_mixer_parameters(second, 0.02, 42, mx::Device::cpu);
  mixbench::reinitialize_mixer_parameters(other_seed, 0.02, 43, mx::Device::cpu);
  EXPECT_EQ(support::to_host_floats(first.at("blocks.0.mixer.qkv_weight")),
            support::to_host_floats(second.at("blocks.0.mixer.qkv_weight")));
  EXPECT_NE(support::to_host_floats(first.at("blocks.0.mixer.qkv_weight")),
            support::to_host_floats(other_seed.at("blocks.0.mixer.qkv_weight")));
}

TEST(DistillationModels, should_reject_a_non_positive_deviation_and_a_model_without_mixer_tensors) {
  mixbench::NamedParameters parameters = model_with_one_large_mixer_matrix();
  EXPECT_THROW(mixbench::reinitialize_mixer_parameters(parameters, 0.0, 1, mx::Device::cpu), std::invalid_argument);
  mixbench::NamedParameters backbone_only = {{"blocks.0.mlp.up_weight", mx::ones({2, 2}, mx::float32)}};
  EXPECT_THROW(mixbench::reinitialize_mixer_parameters(backbone_only, 0.02, 1, mx::Device::cpu), std::invalid_argument);
}
