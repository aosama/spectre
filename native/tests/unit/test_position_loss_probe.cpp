#include "mixbench/position_loss_probe.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "mixbench/logit_divergence.hpp"
#include "mlx_test_support.hpp"
#include "tiny_probe_model.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class PositionLossProbeTest : public support::DeviceTest {};

std::vector<double> counting_series(int length) {
  std::vector<double> series(static_cast<std::size_t>(length));
  std::iota(series.begin(), series.end(), 0.0);
  return series;
}

mx::array tiny_blocks(int block_count, const mx::Device& device) {
  return support::tiny_token_batch(block_count, 8, 16, 21, device);
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(PositionLossProbeTest);

TEST_P(PositionLossProbeTest, should_report_zero_kl_between_identical_distributions) {
  const mx::array logits = support::to_device_array(support::random_float_values(2 * 3 * 5, 4), {2, 3, 5}, GetParam());
  for (const float kl : support::to_host_floats(mixbench::probe_logit_kl_per_position(logits, logits, GetParam()))) {
    EXPECT_NEAR(kl, 0.0f, 1e-6f);
  }
}

// Bit-for-bit, not within a tolerance: on float32 logits both functions run the
// same MLX ops in the same order (logits - logsumexp, subtract, exp, multiply,
// sum), and the shared one adds its gradient carrier as c - stop_gradient(c),
// which is exactly 0 for every finite c. So swapping the probe onto the shared
// module cannot move any probe number by even one ulp.
TEST_P(PositionLossProbeTest, should_agree_bit_for_bit_with_the_shared_teacher_student_kl_on_random_logits) {
  const mx::Shape logit_shape{2, 7, 50257};
  const std::size_t logit_count = 2 * 7 * 50257;
  for (const unsigned seed : {11u, 12u, 13u}) {
    const mx::array reference = mx::multiply(
        support::to_device_array(support::random_float_values(logit_count, seed), logit_shape, GetParam()),
        mx::array(4.0f));
    const mx::array subject = mx::multiply(
        support::to_device_array(support::random_float_values(logit_count, seed + 100), logit_shape, GetParam()),
        mx::array(4.0f));
    EXPECT_EQ(support::to_host_floats(mixbench::probe_logit_kl_per_position(reference, subject, GetParam())),
              support::to_host_floats(mixbench::teacher_student_kl_per_position(reference, subject, GetParam())))
        << "seed " << seed;
  }
}

TEST_P(PositionLossProbeTest, should_match_the_hand_computed_kl_of_two_binary_distributions) {
  // Reference p = (0.5, 0.5); subject q = (0.25, 0.75): KL(p || q) = 0.5 ln 2 + 0.5 ln(2/3).
  const mx::array reference = support::to_device_array({0.0f, 0.0f}, {1, 1, 2}, GetParam());
  const mx::array subject = support::to_device_array({0.0f, std::log(3.0f)}, {1, 1, 2}, GetParam());
  const double expected = 0.5 * std::log(2.0) + 0.5 * std::log(2.0 / 3.0);
  EXPECT_NEAR(support::to_host_floats(mixbench::probe_logit_kl_per_position(reference, subject, GetParam()))[0],
              expected, 1e-6);
}

TEST_P(PositionLossProbeTest, should_be_asymmetric_and_never_negative) {
  const mx::array first = support::to_device_array(support::random_float_values(5, 1), {1, 1, 5}, GetParam());
  const mx::array second = support::to_device_array(support::random_float_values(5, 2), {1, 1, 5}, GetParam());
  const float forward = support::to_host_floats(mixbench::probe_logit_kl_per_position(first, second, GetParam()))[0];
  const float backward = support::to_host_floats(mixbench::probe_logit_kl_per_position(second, first, GetParam()))[0];
  EXPECT_GT(forward, 0.0f);
  EXPECT_GT(backward, 0.0f);
  EXPECT_NE(forward, backward);
}

TEST_P(PositionLossProbeTest, should_reject_logits_of_different_shapes) {
  EXPECT_THROW(mixbench::probe_logit_kl_per_position(mx::zeros({1, 2, 5}, mx::float32, GetParam()),
                                                     mx::zeros({1, 2, 4}, mx::float32, GetParam()), GetParam()),
               std::invalid_argument);
}

TEST_P(PositionLossProbeTest, should_measure_a_loss_for_every_position_without_references) {
  const support::TinyProbeModel model = support::make_tiny_probe_model(3, GetParam());
  std::ostringstream progress;
  const mixbench::PositionLossReport report = mixbench::measure_position_loss(
      model.spec, model.parameters, {}, tiny_blocks(5, GetParam()), 5, 2, progress, GetParam());
  EXPECT_EQ(report.block_count, 5);
  ASSERT_EQ(report.mean_nll_by_position.size(), 7U);  // 8 tokens predict 7 next tokens
  for (const double mean_nll : report.mean_nll_by_position) {
    EXPECT_TRUE(std::isfinite(mean_nll));
    EXPECT_GT(mean_nll, 0.0);
  }
  EXPECT_TRUE(report.reference_divergences.empty());
}

TEST_P(PositionLossProbeTest, should_find_no_divergence_from_itself_and_some_from_a_different_model) {
  const support::TinyProbeModel subject = support::make_tiny_probe_model(3, GetParam());
  const support::TinyProbeModel other = support::make_tiny_probe_model(8, GetParam());
  const std::vector<mixbench::ProbeReferenceModel> references = {{"itself", subject.spec, subject.parameters},
                                                                 {"other", other.spec, other.parameters}};
  std::ostringstream progress;
  const mixbench::PositionLossReport report = mixbench::measure_position_loss(
      subject.spec, subject.parameters, references, tiny_blocks(3, GetParam()), 3, 3, progress, GetParam());
  ASSERT_EQ(report.reference_divergences.size(), 2U);
  EXPECT_EQ(report.reference_divergences[0].label, "itself");
  for (const double mean_kl : report.reference_divergences[0].mean_kl_by_position) {
    EXPECT_NEAR(mean_kl, 0.0, 1e-5);
  }
  for (const double mean_kl : report.reference_divergences[1].mean_kl_by_position) {
    EXPECT_GT(mean_kl, 1e-4);
  }
}

TEST_P(PositionLossProbeTest, should_use_only_the_first_blocks_requested) {
  const support::TinyProbeModel model = support::make_tiny_probe_model(3, GetParam());
  std::ostringstream progress;
  const mx::array blocks = tiny_blocks(4, GetParam());
  const auto first_two = mixbench::measure_position_loss(model.spec, model.parameters, {}, blocks, 2, 1, progress, GetParam());
  const auto first_two_again = mixbench::measure_position_loss(model.spec, model.parameters, {}, blocks, 2, 2, progress, GetParam());
  for (std::size_t position = 0; position < 7; ++position) {
    EXPECT_NEAR(first_two.mean_nll_by_position[position], first_two_again.mean_nll_by_position[position], 1e-5);
  }
}

TEST_P(PositionLossProbeTest, should_reject_more_blocks_than_the_split_holds_and_degenerate_inputs) {
  const support::TinyProbeModel model = support::make_tiny_probe_model(3, GetParam());
  std::ostringstream progress;
  EXPECT_THROW(mixbench::measure_position_loss(model.spec, model.parameters, {}, tiny_blocks(2, GetParam()), 3, 1,
                                               progress, GetParam()),
               std::invalid_argument);
  EXPECT_THROW(mixbench::measure_position_loss(model.spec, model.parameters, {}, tiny_blocks(2, GetParam()), 0, 1,
                                               progress, GetParam()),
               std::invalid_argument);
  EXPECT_THROW(mixbench::measure_position_loss(model.spec, model.parameters, {}, tiny_blocks(2, GetParam()), 1, 0,
                                               progress, GetParam()),
               std::invalid_argument);
}

TEST(PositionBuckets, should_split_the_issue_buckets_of_a_full_block) {
  const std::vector<mixbench::PositionBucket> buckets =
      mixbench::bucket_position_means(counting_series(1023), {64, 256, 1024});
  ASSERT_EQ(buckets.size(), 3U);
  EXPECT_EQ(buckets[0].label, "0-63");
  EXPECT_EQ(buckets[1].label, "64-255");
  EXPECT_EQ(buckets[2].label, "256-1022");
  EXPECT_DOUBLE_EQ(buckets[0].mean_value, 31.5);
  EXPECT_DOUBLE_EQ(buckets[1].mean_value, 159.5);
  EXPECT_DOUBLE_EQ(buckets[2].mean_value, 639.0);
}

TEST(PositionBuckets, should_clip_the_last_edge_and_drop_a_bucket_that_starts_past_the_end) {
  const std::vector<mixbench::PositionBucket> buckets = mixbench::bucket_position_means(counting_series(100), {64, 256, 1024});
  ASSERT_EQ(buckets.size(), 2U);
  EXPECT_EQ(buckets[1].label, "64-99");
  EXPECT_EQ(buckets[1].stop_position, 100);
}

TEST(PositionBuckets, should_accept_a_single_position_series_and_a_single_edge) {
  const std::vector<mixbench::PositionBucket> buckets = mixbench::bucket_position_means({2.5}, {1});
  ASSERT_EQ(buckets.size(), 1U);
  EXPECT_EQ(buckets[0].label, "0-0");
  EXPECT_DOUBLE_EQ(buckets[0].mean_value, 2.5);
}

TEST(PositionBuckets, should_reject_empty_input_and_edges_that_do_not_increase) {
  EXPECT_THROW(mixbench::bucket_position_means({}, {64}), std::invalid_argument);
  EXPECT_THROW(mixbench::bucket_position_means(counting_series(10), {}), std::invalid_argument);
  EXPECT_THROW(mixbench::bucket_position_means(counting_series(10), {5, 5}), std::invalid_argument);
  EXPECT_THROW(mixbench::bucket_position_means(counting_series(10), {8, 4}), std::invalid_argument);
  EXPECT_THROW(mixbench::bucket_position_means(counting_series(10), {0}), std::invalid_argument);
}

TEST(PositionLossCsv, should_write_one_row_per_position_with_a_column_per_reference) {
  mixbench::PositionLossReport report;
  report.block_count = 2;
  report.mean_nll_by_position = {1.5, 2.5};
  report.reference_divergences.push_back({"pretrained", {0.25, 0.5}});
  EXPECT_EQ(mixbench::position_loss_csv(report), "position,mean_nll,kl_to_pretrained\n0,1.5,0.25\n1,2.5,0.5\n");
  report.reference_divergences.clear();
  EXPECT_EQ(mixbench::position_loss_csv(report), "position,mean_nll\n0,1.5\n1,2.5\n");
}
