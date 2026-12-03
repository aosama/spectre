#include "mixbench/hedgehog_linear_attention/hedgehog_decode_state.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "hedgehog_test_heads.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace hedgehog = mixbench::hedgehog_linear_attention;
using hedgehog_testing::HeadsFixture;
using hedgehog_testing::make_heads_fixture;

namespace {

constexpr int kBatch = 2;
constexpr int kHeads = 2;
constexpr int kWidth = 6;

class HedgehogDecode : public support::DeviceTest {};

mx::array token_row(const mx::array& sequence, int position, const mx::Device& device) {
  return mx::squeeze(mx::slice(sequence, {0, 0, position, 0}, {kBatch, kHeads, position + 1, kWidth}, device), 2, device);
}

// Decodes every position and stacks the rows as (B, H, N, d).
mx::array decode_sequence(const HeadsFixture& fixture, int window_size, const mx::Device& device, int sink_token_count = 0) {
  hedgehog::HedgehogDecodeState state(hedgehog_testing::head_parameters(fixture, device), window_size, sink_token_count,
                                      kBatch, kWidth, device);
  const mx::array queries = hedgehog_testing::token_tensor(fixture.queries, fixture, device);
  const mx::array keys = hedgehog_testing::token_tensor(fixture.keys, fixture, device);
  const mx::array values = hedgehog_testing::token_tensor(fixture.values, fixture, device);
  std::vector<mx::array> rows;
  for (int position = 0; position < fixture.token_count; ++position) {
    rows.push_back(mx::expand_dims(
        state.step(token_row(queries, position, device), token_row(keys, position, device), token_row(values, position, device)),
        2, device));
  }
  EXPECT_EQ(state.tokens_seen(), fixture.token_count);
  return mx::concatenate(rows, 2, device);
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(HedgehogDecode);

TEST_P(HedgehogDecode, should_equal_the_forward_at_every_position_across_the_window_boundary) {
  constexpr int kWindow = 5;
  // n = w - 1, w, w + 1 (first eviction), 2w, 2w + 1 and a ragged length.
  for (const int token_count : {1, kWindow - 1, kWindow, kWindow + 1, 2 * kWindow, 2 * kWindow + 1, 23}) {
    const HeadsFixture fixture = make_heads_fixture(kBatch, kHeads, token_count, kWidth, 40 + token_count);
    const mx::array decoded = decode_sequence(fixture, kWindow, GetParam());
    const mx::array forward = hedgehog_testing::run_hedgehog_attention(fixture, kWindow, GetParam());
    ASSERT_EQ(decoded.shape(), forward.shape());
    EXPECT_TRUE(support::is_close(support::to_host_floats(decoded),
                                  support::widen_to_double(support::to_host_floats(forward)), 1e-5, 1e-4))
        << "N=" << token_count;
  }
}

TEST_P(HedgehogDecode, should_equal_the_forward_with_sinks_across_the_window_and_sink_boundaries) {
  constexpr int kWindow = 5;
  constexpr int kSinks = 3;
  // n = w (sink 0 leaves the ring but not the softmax set), w + s - 1, w + s (first linear key),
  // w + s + 1, and a ragged length.
  for (const int token_count : {1, kWindow, kWindow + 1, kWindow + kSinks - 1, kWindow + kSinks,
                                kWindow + kSinks + 1, 23}) {
    const HeadsFixture fixture = make_heads_fixture(kBatch, kHeads, token_count, kWidth, 140 + token_count);
    const mx::array decoded = decode_sequence(fixture, kWindow, GetParam(), kSinks);
    const mx::array forward = hedgehog_testing::run_hedgehog_attention(fixture, kWindow, GetParam(), kSinks);
    ASSERT_EQ(decoded.shape(), forward.shape());
    EXPECT_TRUE(support::is_close(support::to_host_floats(decoded),
                                  support::widen_to_double(support::to_host_floats(forward)), 1e-5, 1e-4))
        << "N=" << token_count;
  }
}

TEST_P(HedgehogDecode, should_match_the_double_oracle_with_more_sinks_than_the_window) {
  const HeadsFixture fixture = make_heads_fixture(kBatch, kHeads, 15, kWidth, 177);
  EXPECT_TRUE(support::is_close(support::to_host_floats(decode_sequence(fixture, 2, GetParam(), 4)),
                                hedgehog_testing::oracle_output(fixture, 2, false, 4), 1e-4, 1e-4));
}

TEST_P(HedgehogDecode, should_match_the_double_oracle_for_a_window_of_one_token) {
  const HeadsFixture fixture = make_heads_fixture(kBatch, kHeads, 12, kWidth, 77);
  EXPECT_TRUE(support::is_close(support::to_host_floats(decode_sequence(fixture, 1, GetParam())),
                                hedgehog_testing::oracle_output(fixture, 1), 1e-4, 1e-4));
}

TEST_P(HedgehogDecode, should_equal_exact_softmax_while_the_window_has_not_filled) {
  const HeadsFixture fixture = make_heads_fixture(kBatch, kHeads, 8, kWidth, 78);
  EXPECT_TRUE(support::is_close(support::to_host_floats(decode_sequence(fixture, 8, GetParam())),
                                hedgehog_testing::oracle_output(fixture, 8, true), 1e-4, 1e-4));
}

TEST_P(HedgehogDecode, should_reject_bad_construction_arguments_and_step_shapes) {
  const HeadsFixture fixture = make_heads_fixture(kBatch, kHeads, 2, kWidth, 79);
  const hedgehog::HedgehogHeadParameters parameters = hedgehog_testing::head_parameters(fixture, GetParam());
  EXPECT_THROW(hedgehog::HedgehogDecodeState(parameters, 0, 0, kBatch, kWidth, GetParam()), std::invalid_argument);
  EXPECT_THROW(hedgehog::HedgehogDecodeState(parameters, 4, 0, 0, kWidth, GetParam()), std::invalid_argument);
  EXPECT_THROW(hedgehog::HedgehogDecodeState(parameters, 4, 0, kBatch, kWidth + 1, GetParam()), std::invalid_argument);
  EXPECT_THROW(hedgehog::HedgehogDecodeState(parameters, 4, -1, kBatch, kWidth, GetParam()), std::invalid_argument);
  hedgehog::HedgehogDecodeState state(parameters, 4, 2, kBatch, kWidth, GetParam());
  const mx::array good = mx::ones({kBatch, kHeads, kWidth}, mx::float32, GetParam());
  const mx::array wrong = mx::ones({kBatch, kHeads, kWidth + 1}, mx::float32, GetParam());
  EXPECT_THROW(state.step(wrong, good, good), std::invalid_argument);
  EXPECT_EQ(state.tokens_seen(), 0);  // a rejected step must not advance the state
  EXPECT_NO_THROW(state.step(good, good, good));
  EXPECT_EQ(state.tokens_seen(), 1);
}
