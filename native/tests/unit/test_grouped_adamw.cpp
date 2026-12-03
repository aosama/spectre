#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"
#include "mixbench/grouped_adamw.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class GroupedAdamWTest : public support::DeviceTest {};

}  // namespace

TEST_P(GroupedAdamWTest, should_update_each_parameter_at_its_own_rate_and_decay_and_leave_the_others_alone) {
  const mx::array mixer_weight = support::to_device_array({1.0f, -2.0f, 3.0f, 0.5f}, {2, 2}, GetParam());
  const mx::array backbone_weight = support::to_device_array({0.25f, 1.0f, -1.0f, 2.0f}, {2, 2}, GetParam());
  const mx::array frozen_weight = support::to_device_array({9.0f, 9.0f, 9.0f, 9.0f}, {2, 2}, GetParam());
  const mx::array gradient = support::to_device_array({0.1f, -0.3f, 0.2f, 0.4f}, {2, 2}, GetParam());
  mixbench::NamedParameters parameters = {{"blocks.0.mixer.w", mixer_weight},
                                          {"blocks.0.mlp.up_weight", backbone_weight},
                                          {"token_embedding.weight", frozen_weight}};
  mixbench::OptimizerMoments moments;
  mixbench::GroupedAdamWStep step;
  step.trainable_names = {"blocks.0.mixer.w", "blocks.0.mlp.up_weight"};
  step.learning_rates = {1e-2f, 1e-4f};
  step.weight_decays = {0.1f, 0.0f};
  mixbench::apply_grouped_adamw(parameters, moments, {gradient, gradient}, step, GetParam());

  mixbench::AdamMoment mixer_moment = mixbench::zero_adam_moment(mixer_weight, GetParam());
  mixbench::AdamMoment backbone_moment = mixbench::zero_adam_moment(backbone_weight, GetParam());
  const mx::array expected_mixer =
      mixbench::adamw_update(mixer_weight, gradient, mixer_moment, 1, 1e-2f, 0.1f, {}, GetParam());
  const mx::array expected_backbone =
      mixbench::adamw_update(backbone_weight, gradient, backbone_moment, 1, 1e-4f, 0.0f, {}, GetParam());
  EXPECT_EQ(support::to_host_floats(parameters.at("blocks.0.mixer.w")), support::to_host_floats(expected_mixer));
  EXPECT_EQ(support::to_host_floats(parameters.at("blocks.0.mlp.up_weight")),
            support::to_host_floats(expected_backbone));
  EXPECT_EQ(support::to_host_floats(parameters.at("token_embedding.weight")), support::to_host_floats(frozen_weight));
  EXPECT_EQ(moments.by_name.size(), 2u);
}

TEST_P(GroupedAdamWTest, should_reject_mismatched_name_rate_and_gradient_counts) {
  mixbench::NamedParameters parameters = {{"blocks.0.mixer.w", mx::zeros({2}, mx::float32)}};
  mixbench::OptimizerMoments moments;
  mixbench::GroupedAdamWStep step;
  step.trainable_names = {"blocks.0.mixer.w"};
  step.learning_rates = {};
  step.weight_decays = {0.0f};
  EXPECT_THROW(mixbench::apply_grouped_adamw(parameters, moments, {mx::zeros({2}, mx::float32)}, step, GetParam()),
               std::invalid_argument);
}

MIXBENCH_INSTANTIATE_DEVICE_TESTS(GroupedAdamWTest);
