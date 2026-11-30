#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include "mlx_test_support.hpp"
#include "mixbench/adamw.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class AdamWTest : public support::DeviceTest {};

float updated_scalar(float parameter, float gradient, int step_index, float learning_rate, float weight_decay,
                     const mx::Device& device) {
  const mx::array parameter_tensor = mx::array(parameter);
  const mx::array gradient_tensor = mx::array(gradient);
  mixbench::AdamMoment moment = mixbench::zero_adam_moment(parameter_tensor, device);
  const mx::array updated = mixbench::adamw_update(parameter_tensor, gradient_tensor, moment, step_index, learning_rate,
                                                  weight_decay, {}, device);
  return support::to_host_floats(updated).front();
}

}  // namespace

TEST_P(AdamWTest, should_match_the_bias_corrected_closed_form) {
  // p=1, g=0.2, lr=0.001, wd=0.05, step 1.
  // m=0.02, v=4e-5, corrected direction=1, p <- 0.99995 - 0.001.
  EXPECT_NEAR(updated_scalar(1.0f, 0.2f, 1, 0.001f, 0.05f, GetParam()), 0.99895f, 1e-6f);
}

TEST_P(AdamWTest, should_leave_the_decay_term_at_one_when_weight_decay_is_zero) {
  EXPECT_NEAR(updated_scalar(1.0f, 0.2f, 1, 0.001f, 0.0f, GetParam()), 0.999f, 1e-6f);
}

TEST_P(AdamWTest, should_reject_a_step_index_before_one_and_a_negative_rate) {
  const mx::array parameter = mx::array(1.0f);
  const mx::array gradient = mx::array(0.2f);
  mixbench::AdamMoment moment = mixbench::zero_adam_moment(parameter, GetParam());
  try {
    mixbench::adamw_update(parameter, gradient, moment, 0, 0.001f, 0.0f, {}, GetParam());
    FAIL() << "step 0 is not a PyTorch Adam step";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("step_index"), std::string::npos);
  }
  EXPECT_THROW(mixbench::adamw_update(parameter, gradient, moment, 1, -0.1f, 0.0f, {}, GetParam()),
               std::invalid_argument);
}

MIXBENCH_INSTANTIATE_DEVICE_TESTS(AdamWTest);
