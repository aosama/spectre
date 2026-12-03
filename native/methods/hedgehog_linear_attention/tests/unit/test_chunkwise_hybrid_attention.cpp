#include "mixbench/hedgehog_linear_attention/chunkwise_hybrid_attention.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "hedgehog_test_heads.hpp"
#include "mixbench/hedgehog_linear_attention/feature_map.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace hedgehog = mixbench::hedgehog_linear_attention;
using hedgehog_testing::HeadsFixture;
using hedgehog_testing::make_heads_fixture;

namespace {

constexpr int kWindow = 64;
constexpr double kAtol = 1e-4;
constexpr double kRtol = 1e-4;

class ChunkwiseHybridAttention : public support::DeviceTest {};

void expect_matches_oracle(const HeadsFixture& fixture, int window_size, const mx::Device& device,
                           double atol = kAtol, double rtol = kRtol) {
  const mx::array output = hedgehog_testing::run_hedgehog_attention(fixture, window_size, device);
  ASSERT_EQ(output.shape(), (mx::Shape{fixture.batch_size, fixture.head_count, fixture.token_count, fixture.head_width}));
  EXPECT_TRUE(support::is_close(support::to_host_floats(output),
                                hedgehog_testing::oracle_output(fixture, window_size), atol, rtol))
      << "N=" << fixture.token_count << " w=" << window_size;
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(ChunkwiseHybridAttention);

TEST_P(ChunkwiseHybridAttention, should_match_the_direct_double_oracle_around_every_chunk_boundary) {
  // 1, w-1, w, w+1, 2w, a ragged length, and a long one with a small head width to keep the O(N^2) oracle cheap.
  for (const int token_count : {1, 63, 64, 65, 128, 200}) {
    expect_matches_oracle(make_heads_fixture(2, 2, token_count, 8, 10 + token_count), kWindow, GetParam());
  }
  expect_matches_oracle(make_heads_fixture(1, 2, 1024, 4, 99), kWindow, GetParam());
}

TEST_P(ChunkwiseHybridAttention, should_match_the_oracle_when_the_length_is_not_a_multiple_of_the_window) {
  for (const int window_size : {2, 5, 7, 16}) {
    expect_matches_oracle(make_heads_fixture(1, 2, 50, 6, 300 + window_size), window_size, GetParam());
  }
}

TEST_P(ChunkwiseHybridAttention, should_match_the_oracle_for_a_window_of_one_token) {
  // w = 1: the softmax branch is the token itself (weight exactly 1) and every earlier key is linear.
  expect_matches_oracle(make_heads_fixture(1, 2, 20, 4, 5), 1, GetParam());
}

TEST_P(ChunkwiseHybridAttention, should_equal_exact_softmax_when_the_window_covers_the_sequence) {
  const HeadsFixture fixture = make_heads_fixture(2, 2, 30, 8, 21);
  for (const int window_size : {30, 31, 64, 1000}) {
    const mx::array output = hedgehog_testing::run_hedgehog_attention(fixture, window_size, GetParam());
    EXPECT_TRUE(support::is_close(support::to_host_floats(output),
                                  hedgehog_testing::oracle_output(fixture, window_size, /*use_exact_softmax=*/true),
                                  kAtol, kRtol))
        << "w=" << window_size;
  }
}

TEST_P(ChunkwiseHybridAttention, should_equal_exact_softmax_at_the_first_w_positions_of_a_longer_sequence) {
  const HeadsFixture fixture = make_heads_fixture(1, 2, 100, 8, 22);
  constexpr int kShortWindow = 40;
  const std::vector<float> output =
      support::to_host_floats(hedgehog_testing::run_hedgehog_attention(fixture, kShortWindow, GetParam()));
  const std::vector<double> exact = hedgehog_testing::oracle_output(fixture, kShortWindow, true);
  // Positions 0..w-1 have an empty linear set, so Eq. 6 reduces to softmax over the whole past.
  for (int head_index = 0; head_index < 2; ++head_index) {
    const std::size_t head_offset = static_cast<std::size_t>(head_index) * 100 * 8;
    const std::size_t prefix_size = static_cast<std::size_t>(kShortWindow) * 8;
    const std::vector<float> actual_prefix(output.begin() + head_offset, output.begin() + head_offset + prefix_size);
    const std::vector<double> expected_prefix(exact.begin() + head_offset, exact.begin() + head_offset + prefix_size);
    EXPECT_TRUE(support::is_close(actual_prefix, expected_prefix, kAtol, kRtol)) << "head " << head_index;
  }
}

TEST_P(ChunkwiseHybridAttention, should_not_change_when_a_constant_is_added_to_every_window_logit) {
  // [q, 1] . [k, s * sqrt(d)] / sqrt(d) = q.k / sqrt(d) + s, with phi fed the original q and k.
  const HeadsFixture fixture = make_heads_fixture(1, 2, 150, 8, 31);
  const mx::Device& device = GetParam();
  const hedgehog::HedgehogHeadParameters parameters = hedgehog_testing::head_parameters(fixture, device);
  const mx::array queries = hedgehog_testing::token_tensor(fixture.queries, fixture, device);
  const mx::array keys = hedgehog_testing::token_tensor(fixture.keys, fixture, device);
  const mx::array values = hedgehog_testing::token_tensor(fixture.values, fixture, device);
  const mx::array query_features = hedgehog::hedgehog_feature_map(queries, parameters.query_feature_map_weight, device);
  const mx::array key_features = hedgehog::hedgehog_feature_map(keys, parameters.key_feature_map_weight, device);
  const mx::array gate = mx::sigmoid(parameters.window_gate_logit, device);
  const float window_logit_scale = 1.0f / std::sqrt(8.0f);
  // With sinks, c_n ranges over the sinks too, so the shift still cancels (#30).
  for (const int sink_token_count : {0, 3}) {
    const mx::array baseline =
        hedgehog::chunkwise_hybrid_attention(queries, keys, values, query_features, key_features, gate, 32,
                                             sink_token_count, window_logit_scale, device);
    for (const float shift : {5.0f, -7.0f, 40.0f}) {
      const mx::array ones = mx::ones({1, 2, 150, 1}, mx::float32, device);
      const mx::array shifted_queries = mx::concatenate({queries, ones}, 3, device);
      const mx::array shifted_keys = mx::concatenate({keys, mx::multiply(ones, mx::array(shift * std::sqrt(8.0f)), device)}, 3, device);
      const mx::array shifted = hedgehog::chunkwise_hybrid_attention(shifted_queries, shifted_keys, values, query_features,
                                                                     key_features, gate, 32, sink_token_count,
                                                                     window_logit_scale, device);
      EXPECT_TRUE(support::is_close(support::to_host_floats(shifted), support::widen_to_double(support::to_host_floats(baseline)),
                                    1e-4, 1e-4))
          << "shift=" << shift << " sinks=" << sink_token_count;
    }
  }
}

TEST_P(ChunkwiseHybridAttention, should_stay_finite_and_match_the_oracle_for_window_logits_of_about_80) {
  // head width 4 => scale 1/2; q, k entries ~ 12 give logits of tens to ~100 in magnitude.
  const HeadsFixture fixture = make_heads_fixture(1, 2, 150, 4, 41, /*input_scale=*/12.0f);
  const std::vector<float> output = support::to_host_floats(hedgehog_testing::run_hedgehog_attention(fixture, 16, GetParam()));
  for (const float entry : output) ASSERT_TRUE(std::isfinite(entry));
  expect_matches_oracle(fixture, 16, GetParam(), 2e-3, 1e-3);
}

TEST_P(ChunkwiseHybridAttention, should_stay_finite_and_match_the_oracle_for_extreme_window_gate_logits) {
  for (const float logit : {-30.0f, 30.0f}) {
    HeadsFixture fixture = make_heads_fixture(1, 2, 100, 4, 51);
    std::fill(fixture.window_gate_logits.begin(), fixture.window_gate_logits.end(), logit);
    expect_matches_oracle(fixture, 16, GetParam());
  }
}

TEST_P(ChunkwiseHybridAttention, should_match_the_oracle_when_every_window_logit_is_tied) {
  // Identical keys make all logits of a row equal, so the window maximum is attained everywhere.
  HeadsFixture fixture = make_heads_fixture(1, 1, 90, 4, 61);
  for (int token = 1; token < 90; ++token) {
    std::copy(fixture.keys.begin(), fixture.keys.begin() + 4, fixture.keys.begin() + token * 4);
  }
  expect_matches_oracle(fixture, 16, GetParam());
}

TEST_P(ChunkwiseHybridAttention, should_leave_earlier_outputs_bit_identical_when_a_token_is_perturbed) {
  const HeadsFixture baseline_fixture = make_heads_fixture(1, 2, 200, 8, 71);
  const std::vector<float> baseline =
      support::to_host_floats(hedgehog_testing::run_hedgehog_attention(baseline_fixture, kWindow, GetParam()));
  // Token 0 has no earlier output to compare, so the first perturbed position is 1: every iteration must
  // check at least one element, or it would pass without testing anything.
  for (const int perturbed_token : {1, 63, 64, 65, 130, 199}) {
    HeadsFixture perturbed_fixture = baseline_fixture;
    for (int head_index = 0; head_index < 2; ++head_index) {
      const std::size_t row_start = (static_cast<std::size_t>(head_index) * 200 + perturbed_token) * 8;
      for (int column = 0; column < 8; ++column) {
        perturbed_fixture.queries[row_start + column] += 3.0f;
        perturbed_fixture.keys[row_start + column] -= 2.0f;
        perturbed_fixture.values[row_start + column] += 5.0f;
      }
    }
    const std::vector<float> perturbed =
        support::to_host_floats(hedgehog_testing::run_hedgehog_attention(perturbed_fixture, kWindow, GetParam()));
    for (int head_index = 0; head_index < 2; ++head_index) {
      const std::size_t head_offset = static_cast<std::size_t>(head_index) * 200 * 8;
      const std::size_t untouched_size = static_cast<std::size_t>(perturbed_token) * 8;
      ASSERT_GT(untouched_size, 0U) << "a causality check that compares nothing proves nothing";
      EXPECT_TRUE(std::equal(baseline.begin() + head_offset, baseline.begin() + head_offset + untouched_size,
                             perturbed.begin() + head_offset))
          << "a change at token " << perturbed_token << " reached an earlier output of head " << head_index;
    }
  }
}

TEST_P(ChunkwiseHybridAttention, should_reject_a_non_positive_window_a_negative_sink_count_and_mismatched_shapes) {
  const HeadsFixture fixture = make_heads_fixture(1, 2, 10, 4, 81);
  EXPECT_THROW(hedgehog_testing::run_hedgehog_attention(fixture, 0, GetParam()), std::invalid_argument);
  EXPECT_THROW(hedgehog_testing::run_hedgehog_attention(fixture, -3, GetParam()), std::invalid_argument);
  const mx::Device& device = GetParam();
  const mx::array queries = hedgehog_testing::token_tensor(fixture.queries, fixture, device);
  const hedgehog::HedgehogHeadParameters parameters = hedgehog_testing::head_parameters(fixture, device);
  const mx::array features = hedgehog::hedgehog_feature_map(queries, parameters.query_feature_map_weight, device);
  const mx::array one_gate_per_head = mx::ones({2}, mx::float32, device);
  const mx::array short_features = mx::slice(features, {0, 0, 0, 0}, {1, 2, 9, 8}, device);
  EXPECT_THROW(hedgehog::chunkwise_hybrid_attention(queries, queries, queries, features, short_features,
                                                    one_gate_per_head, 4, 0, 0.5f, device),
               std::invalid_argument);
  EXPECT_THROW(hedgehog::chunkwise_hybrid_attention(queries, queries, queries, features, features,
                                                    mx::ones({3}, mx::float32, device), 4, 0, 0.5f, device),
               std::invalid_argument);
  EXPECT_THROW(hedgehog::chunkwise_hybrid_attention(queries, queries, queries, features, features, one_gate_per_head,
                                                    4, -1, 0.5f, device),
               std::invalid_argument);
  EXPECT_THROW(hedgehog_testing::run_hedgehog_attention(fixture, 4, GetParam(), -2), std::invalid_argument);
}

TEST_P(ChunkwiseHybridAttention, should_stay_close_to_the_oracle_at_sixteen_thousand_tokens) {
  // Drift check: the chunk states are float32 sums over up to N keys. The oracle is evaluated at a
  // handful of query positions, because the full O(N^2) double evaluation is too slow for a Debug build.
  constexpr int kTokenCount = 16384;
  const HeadsFixture fixture = make_heads_fixture(1, 1, kTokenCount, 4, 91);
  const std::vector<float> output =
      support::to_host_floats(hedgehog_testing::run_hedgehog_attention(fixture, kWindow, GetParam()));
  const hedgehog_oracle::HeadInputs inputs = hedgehog_testing::oracle_inputs(fixture, 0, 0, kWindow);
  for (const int query_position : {0, 63, 64, 65, 8191, 12345, kTokenCount - 1}) {
    const std::vector<double> expected = hedgehog_oracle::hybrid_output_row(inputs, query_position);
    const std::vector<float> actual(output.begin() + query_position * 4, output.begin() + query_position * 4 + 4);
    EXPECT_TRUE(support::is_close(actual, expected, 1e-4, 1e-4)) << "position " << query_position;
  }
}

// Attention sinks (#30): the first s keys join the softmax branch of every later query and leave the
// linear branch. The oracle builds both sets explicitly, so a sink counted in both branches, or in the
// band and its sink column at once, shows up as a mismatch.

TEST_P(ChunkwiseHybridAttention, should_match_the_oracle_with_sinks_around_every_chunk_and_sink_boundary) {
  struct SinkCase {
    int token_count;
    int window_size;
    int sink_token_count;
  };
  // One sink, sinks inside the first chunk, sinks longer than the window, w = 1, a ragged length,
  // N < w, and N <= w + s (the linear set is empty everywhere).
  for (const SinkCase& sink_case : std::vector<SinkCase>{{40, 8, 1}, {50, 7, 4}, {45, 3, 5}, {20, 1, 2},
                                                         {67, 16, 4}, {5, 8, 2}, {12, 8, 4}, {200, 64, 4}}) {
    const HeadsFixture fixture = make_heads_fixture(1, 2, sink_case.token_count, 6, 500 + sink_case.token_count);
    const mx::array output =
        hedgehog_testing::run_hedgehog_attention(fixture, sink_case.window_size, GetParam(), sink_case.sink_token_count);
    EXPECT_TRUE(support::is_close(support::to_host_floats(output),
                                  hedgehog_testing::oracle_output(fixture, sink_case.window_size, false,
                                                                  sink_case.sink_token_count),
                                  kAtol, kRtol))
        << "N=" << sink_case.token_count << " w=" << sink_case.window_size << " s=" << sink_case.sink_token_count;
  }
}

TEST_P(ChunkwiseHybridAttention, should_equal_exact_softmax_when_the_window_and_sinks_cover_the_sequence) {
  const HeadsFixture fixture = make_heads_fixture(2, 2, 30, 8, 23);
  // w + s = N, s = N, s >> N.
  for (const auto& [window_size, sink_token_count] : std::vector<std::pair<int, int>>{{10, 20}, {4, 30}, {1, 500}}) {
    const mx::array output = hedgehog_testing::run_hedgehog_attention(fixture, window_size, GetParam(), sink_token_count);
    EXPECT_TRUE(support::is_close(support::to_host_floats(output),
                                  hedgehog_testing::oracle_output(fixture, window_size, /*use_exact_softmax=*/true),
                                  kAtol, kRtol))
        << "w=" << window_size << " s=" << sink_token_count;
  }
}

TEST_P(ChunkwiseHybridAttention, should_differ_from_the_sink_free_model_only_after_the_band_lets_go_of_a_sink) {
  // Queries n < w read every sink through the band already, so sinks change nothing there; the
  // first query that can differ is n = w, where sink 0 would have left for the linear branch.
  constexpr int kTokens = 40;
  constexpr int kShortWindow = 8;
  constexpr int kWidth = 6;
  const HeadsFixture fixture = make_heads_fixture(1, 1, kTokens, kWidth, 29);
  const std::vector<float> without_sinks =
      support::to_host_floats(hedgehog_testing::run_hedgehog_attention(fixture, kShortWindow, GetParam()));
  const std::vector<float> with_sinks =
      support::to_host_floats(hedgehog_testing::run_hedgehog_attention(fixture, kShortWindow, GetParam(), 2));
  const std::vector<double> band_only_expected = support::widen_to_double(
      std::vector<float>(without_sinks.begin(), without_sinks.begin() + kShortWindow * kWidth));
  const std::vector<float> band_only_actual(with_sinks.begin(), with_sinks.begin() + kShortWindow * kWidth);
  EXPECT_TRUE(support::is_close(band_only_actual, band_only_expected, 1e-6, 1e-6));
  EXPECT_FALSE(std::equal(without_sinks.begin() + kShortWindow * kWidth, without_sinks.end(),
                          with_sinks.begin() + kShortWindow * kWidth));
}

TEST_P(ChunkwiseHybridAttention, should_leave_earlier_outputs_bit_identical_when_a_token_is_perturbed_with_sinks) {
  constexpr int kTokens = 120;
  constexpr int kShortWindow = 16;
  constexpr int kSinks = 4;
  const HeadsFixture baseline_fixture = make_heads_fixture(1, 2, kTokens, 8, 73);
  const std::vector<float> baseline = support::to_host_floats(
      hedgehog_testing::run_hedgehog_attention(baseline_fixture, kShortWindow, GetParam(), kSinks));
  // Inside the sinks, at the sink/linear seam, at chunk seams, and late.
  for (const int perturbed_token : {1, 3, 4, 16, 20, 33, 119}) {
    HeadsFixture perturbed_fixture = baseline_fixture;
    for (int head_index = 0; head_index < 2; ++head_index) {
      const std::size_t row_start = (static_cast<std::size_t>(head_index) * kTokens + perturbed_token) * 8;
      for (int column = 0; column < 8; ++column) {
        perturbed_fixture.queries[row_start + column] += 3.0f;
        perturbed_fixture.keys[row_start + column] -= 2.0f;
        perturbed_fixture.values[row_start + column] += 5.0f;
      }
    }
    const std::vector<float> perturbed = support::to_host_floats(
        hedgehog_testing::run_hedgehog_attention(perturbed_fixture, kShortWindow, GetParam(), kSinks));
    for (int head_index = 0; head_index < 2; ++head_index) {
      const std::size_t head_offset = static_cast<std::size_t>(head_index) * kTokens * 8;
      const std::size_t untouched_size = static_cast<std::size_t>(perturbed_token) * 8;
      EXPECT_TRUE(std::equal(baseline.begin() + head_offset, baseline.begin() + head_offset + untouched_size,
                             perturbed.begin() + head_offset))
          << "a change at token " << perturbed_token << " reached an earlier output of head " << head_index;
    }
  }
}
