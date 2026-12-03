#include "mixbench/hedgehog_linear_attention/feature_map.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "hedgehog_reference.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace hedgehog = mixbench::hedgehog_linear_attention;

namespace {

class FeatureMap : public support::DeviceTest {};

constexpr int kHeads = 2;
constexpr int kTokens = 5;
constexpr int kWidth = 8;

mx::array random_inputs(float input_magnitude, const mx::Device& device) {
  std::vector<float> scaled_entries = support::random_float_values(kHeads * kTokens * kWidth, 3);
  for (float& entry : scaled_entries) entry *= input_magnitude;
  return support::to_device_array(scaled_entries, {1, kHeads, kTokens, kWidth}, device);
}

mx::array random_weights(const mx::Device& device) {
  std::vector<float> scaled_entries = support::random_float_values(kHeads * kWidth * kWidth, 4);
  for (float& entry : scaled_entries) entry *= 0.4f;
  return support::to_device_array(scaled_entries, {kHeads, kWidth, kWidth}, device);
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(FeatureMap);

TEST_P(FeatureMap, should_return_two_probability_halves_of_twice_the_head_width) {
  const mx::array features = hedgehog::hedgehog_feature_map(random_inputs(1.0f, GetParam()), random_weights(GetParam()), GetParam());
  ASSERT_EQ(features.shape(), (mx::Shape{1, kHeads, kTokens, 2 * kWidth}));
  const std::vector<float> host = support::to_host_floats(features);
  for (int row = 0; row < kHeads * kTokens; ++row) {
    double positive_sum = 0.0;
    double negative_sum = 0.0;
    for (int column = 0; column < kWidth; ++column) {
      positive_sum += host[row * 2 * kWidth + column];
      negative_sum += host[row * 2 * kWidth + kWidth + column];
    }
    EXPECT_NEAR(positive_sum, 1.0, 1e-5);
    EXPECT_NEAR(negative_sum, 1.0, 1e-5);
  }
}

TEST_P(FeatureMap, should_match_the_double_oracle_for_every_head) {
  const std::vector<float> inputs = support::to_host_floats(random_inputs(1.0f, GetParam()));
  const std::vector<float> weights = support::to_host_floats(random_weights(GetParam()));
  const std::vector<float> features = support::to_host_floats(
      hedgehog::hedgehog_feature_map(random_inputs(1.0f, GetParam()), random_weights(GetParam()), GetParam()));
  for (int head = 0; head < kHeads; ++head) {
    const std::vector<double> head_weights(weights.begin() + head * kWidth * kWidth,
                                           weights.begin() + (head + 1) * kWidth * kWidth);
    for (int token = 0; token < kTokens; ++token) {
      const std::size_t row_start = (static_cast<std::size_t>(head) * kTokens + token) * kWidth;
      const std::vector<double> row(inputs.begin() + row_start, inputs.begin() + row_start + kWidth);
      const std::vector<double> expected = hedgehog_oracle::feature_map_row(row, head_weights);
      const std::vector<float> actual(features.begin() + (row_start / kWidth) * 2 * kWidth,
                                      features.begin() + (row_start / kWidth) * 2 * kWidth + 2 * kWidth);
      EXPECT_TRUE(support::is_close(actual, expected, 1e-6, 1e-5)) << "head " << head << " token " << token;
    }
  }
}

TEST_P(FeatureMap, should_floor_saturated_features_instead_of_returning_zero) {
  // Projections of +-80 make one softmax entry ~1 and the rest underflow float32.
  const mx::array features = hedgehog::hedgehog_feature_map(random_inputs(80.0f, GetParam()), random_weights(GetParam()), GetParam());
  const std::vector<float> host = support::to_host_floats(features);
  for (const float entry : host) {
    ASSERT_TRUE(std::isfinite(entry));
    EXPECT_GE(entry, hedgehog::kFeatureFloor);
  }
  EXPECT_GT(*std::min_element(host.begin(), host.end()) , 0.0f);
}

TEST_P(FeatureMap, should_reject_a_weight_whose_shape_does_not_match_the_inputs) {
  const mx::array inputs = random_inputs(1.0f, GetParam());
  EXPECT_THROW(hedgehog::hedgehog_feature_map(inputs, mx::ones({kHeads, kWidth, kWidth + 1}, mx::float32, GetParam()), GetParam()),
               std::invalid_argument);
  EXPECT_THROW(hedgehog::hedgehog_feature_map(inputs, mx::ones({kHeads + 1, kWidth, kWidth}, mx::float32, GetParam()), GetParam()),
               std::invalid_argument);
  EXPECT_THROW(hedgehog::hedgehog_feature_map(inputs, mx::ones({kWidth, kWidth}, mx::float32, GetParam()), GetParam()),
               std::invalid_argument);
  EXPECT_THROW(hedgehog::hedgehog_feature_map(mx::ones({kTokens, kWidth}, mx::float32, GetParam()), random_weights(GetParam()), GetParam()),
               std::invalid_argument);
}

TEST_P(FeatureMap, should_initialize_identity_maps_as_identity_matrices_per_head) {
  const std::vector<float> weights = support::to_host_floats(
      hedgehog::initialize_feature_map_weight(hedgehog::FeatureMapInitialization::Identity, kHeads, kWidth, 1, GetParam()));
  ASSERT_EQ(weights.size(), static_cast<std::size_t>(kHeads * kWidth * kWidth));
  for (int head = 0; head < kHeads; ++head) {
    for (int row = 0; row < kWidth; ++row) {
      for (int column = 0; column < kWidth; ++column) {
        EXPECT_EQ(weights[(head * kWidth + row) * kWidth + column], row == column ? 1.0f : 0.0f);
      }
    }
  }
}

TEST_P(FeatureMap, should_initialize_kaiming_maps_within_the_pytorch_bound_and_differ_by_seed) {
  const std::vector<float> first = support::to_host_floats(
      hedgehog::initialize_feature_map_weight(hedgehog::FeatureMapInitialization::Kaiming, kHeads, 64, 1, GetParam()));
  const std::vector<float> second = support::to_host_floats(
      hedgehog::initialize_feature_map_weight(hedgehog::FeatureMapInitialization::Kaiming, kHeads, 64, 2, GetParam()));
  const float bound = std::sqrt(6.0f / (64.0f * 64.0f));
  float largest = 0.0f;
  double sum_of_squares = 0.0;
  for (const float entry : first) {
    largest = std::max(largest, std::abs(entry));
    sum_of_squares += static_cast<double>(entry) * entry;
  }
  EXPECT_LE(largest, bound);
  EXPECT_GT(largest, 0.9f * bound);  // the whole interval is used, not a smaller one
  // U(-b, b) has standard deviation b / sqrt(3). The bound checks above would still pass for a draw that
  // hugs the interval's edges; the spread pins the distribution, and 8192 draws put the sample
  // deviation within about 1% of this, so 5% catches an init that is 10x too small or too narrow.
  const double expected_standard_deviation = bound / std::sqrt(3.0);
  EXPECT_NEAR(std::sqrt(sum_of_squares / static_cast<double>(first.size())), expected_standard_deviation,
              0.05 * expected_standard_deviation);
  EXPECT_NE(first, second);
}

TEST_P(FeatureMap, should_reject_a_non_positive_head_count_or_width_at_initialization) {
  EXPECT_THROW(hedgehog::initialize_feature_map_weight(hedgehog::FeatureMapInitialization::Kaiming, 0, 4, 1, GetParam()),
               std::invalid_argument);
  EXPECT_THROW(hedgehog::initialize_feature_map_weight(hedgehog::FeatureMapInitialization::Identity, 2, 0, 1, GetParam()),
               std::invalid_argument);
}
