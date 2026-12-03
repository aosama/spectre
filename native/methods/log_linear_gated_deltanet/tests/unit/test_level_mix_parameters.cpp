#include "mixbench/log_linear_gated_deltanet/level_mix_parameters.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace log_linear = mixbench::log_linear_gated_deltanet;

namespace {

class LevelMixParametersTest : public support::DeviceTest {};

mx::array random_hidden(int batch_size, int token_count, int d_model, unsigned seed, const mx::Device& device) {
  return support::to_device_array(support::random_float_values(batch_size * token_count * d_model, seed),
                                  {batch_size, token_count, d_model}, device);
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(LevelMixParametersTest);

TEST_P(LevelMixParametersTest, should_start_at_lambda_one_for_every_head_token_and_level) {
  const log_linear::LevelMixParameters fresh = log_linear::make_level_mix_parameters(8, 2, 5, GetParam());
  EXPECT_EQ(fresh.level_mix_weight.shape(), (mx::Shape{8, 10}));
  EXPECT_NEAR(log_linear::initial_level_mix_bias(), std::log(std::exp(1.0) - 1.0), 1e-7);
  const mx::array lambda = log_linear::level_weights(fresh, random_hidden(2, 7, 8, 3, GetParam()), 2, 5, GetParam());
  ASSERT_EQ(lambda.shape(), (mx::Shape{2, 2, 7, 5}));
  // softplus(float32(ln(e - 1))) is 1 to within one float32 ulp on either device.
  for (const float weight : support::to_host_floats(lambda)) EXPECT_NEAR(weight, 1.0f, 1.2e-7f);
}

TEST_P(LevelMixParametersTest, should_lay_out_columns_head_major_and_stay_non_negative) {
  // W = 0 and a bias that names its column: lambda[b, h, t, l] = softplus(bias[h * L + l]).
  std::vector<float> biases(6);
  for (int column = 0; column < 6; ++column) biases[static_cast<std::size_t>(column)] = -3.0f + 1.5f * column;
  const log_linear::LevelMixParameters level_mix{mx::zeros({4, 6}, mx::float32, GetParam()),
                                                 support::to_device_array(biases, {6}, GetParam())};
  const std::vector<float> lambda = support::to_host_floats(
      log_linear::level_weights(level_mix, random_hidden(1, 2, 4, 5, GetParam()), 2, 3, GetParam()));
  for (int head = 0; head < 2; ++head) {
    for (int token = 0; token < 2; ++token) {
      for (int level = 0; level < 3; ++level) {
        const double expected = std::log1p(std::exp(biases[static_cast<std::size_t>(head * 3 + level)]));
        EXPECT_NEAR(lambda[static_cast<std::size_t>((head * 2 + token) * 3 + level)], expected, 1e-6);
      }
    }
  }
  for (const float weight : lambda) EXPECT_GE(weight, 0.0f);
}

TEST_P(LevelMixParametersTest, should_reject_a_wrong_level_count_and_misshapen_input) {
  mixbench::NamedParameters parameters;
  log_linear::add_level_mix_parameters(parameters, "blocks.0.mixer.", log_linear::make_level_mix_parameters(8, 2, 11, GetParam()));
  EXPECT_NO_THROW(log_linear::read_level_mix_parameters(parameters, "blocks.0.mixer.", 8, 2, 11));
  EXPECT_THROW(log_linear::read_level_mix_parameters(parameters, "blocks.0.mixer.", 8, 2, 12), std::invalid_argument);
  EXPECT_THROW(log_linear::read_level_mix_parameters(parameters, "blocks.1.mixer.", 8, 2, 11), std::invalid_argument);
  EXPECT_THROW(log_linear::add_level_mix_parameters(parameters, "blocks.0.mixer.",
                                                    log_linear::make_level_mix_parameters(8, 2, 11, GetParam())),
               std::invalid_argument);
  const log_linear::LevelMixParameters fresh = log_linear::make_level_mix_parameters(8, 2, 3, GetParam());
  EXPECT_THROW(log_linear::level_weights(fresh, random_hidden(1, 2, 8, 1, GetParam()), 2, 4, GetParam()), std::invalid_argument);
  EXPECT_THROW(log_linear::level_weights(fresh, random_hidden(1, 2, 6, 1, GetParam()), 2, 3, GetParam()), std::invalid_argument);
  EXPECT_THROW(log_linear::make_level_mix_parameters(8, 2, 0, GetParam()), std::invalid_argument);
}
