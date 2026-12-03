// Token-by-token decoding against the tiled forward kernel (#30): the w-token ring plus the s sink
// entries must give the forward's output at every position, across the window boundary, the point
// where the first sink leaves the ring, and ragged lengths.
#include "mixbench/sliding_window_attention/sliding_window_decode_state.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "mixbench/sliding_window_attention/banded_attention.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace sliding_window = mixbench::sliding_window_attention;

namespace {

constexpr int kBatchSize = 2;
constexpr int kHeadCount = 2;
constexpr int kHeadWidth = 4;

class SlidingWindowDecode : public support::DeviceTest {};

mixbench::softmax_attention::AttentionHeads random_heads(int token_count, unsigned seed, const mx::Device& device) {
  const mx::Shape shape{kBatchSize, kHeadCount, token_count, kHeadWidth};
  const std::size_t value_count = static_cast<std::size_t>(kBatchSize) * kHeadCount * token_count * kHeadWidth;
  return {support::to_device_array(support::random_float_values(value_count, seed), shape, device),
          support::to_device_array(support::random_float_values(value_count, seed + 1), shape, device),
          support::to_device_array(support::random_float_values(value_count, seed + 2), shape, device)};
}

mx::array token_row(const mx::array& sequence, int position, const mx::Device& device) {
  return mx::squeeze(mx::slice(sequence, {0, 0, position, 0}, {kBatchSize, kHeadCount, position + 1, kHeadWidth}, device),
                     2, device);
}

// Decodes every position and stacks the rows as (B, H, N, d).
mx::array decode_sequence(const mixbench::softmax_attention::AttentionHeads& attention_heads, int window_size,
                          int sink_token_count, const mx::Device& device) {
  sliding_window::SlidingWindowDecodeState state(window_size, sink_token_count, kBatchSize, kHeadCount, kHeadWidth,
                                                 device);
  const int token_count = attention_heads.queries.shape(2);
  std::vector<mx::array> output_rows;
  for (int position = 0; position < token_count; ++position) {
    output_rows.push_back(mx::expand_dims(state.step(token_row(attention_heads.queries, position, device),
                                                     token_row(attention_heads.keys, position, device),
                                                     token_row(attention_heads.values, position, device)),
                                          2, device));
  }
  EXPECT_EQ(state.tokens_seen(), token_count);
  return mx::concatenate(output_rows, 2, device);
}

void expect_decode_equals_forward(int token_count, int window_size, int sink_token_count, const mx::Device& device) {
  const mixbench::softmax_attention::AttentionHeads attention_heads = random_heads(token_count, 40 + token_count, device);
  const mx::array decoded = decode_sequence(attention_heads, window_size, sink_token_count, device);
  const mx::array forward =
      sliding_window::banded_causal_attention(attention_heads, window_size, sink_token_count, 0.0f, false, device);
  ASSERT_EQ(decoded.shape(), forward.shape());
  EXPECT_TRUE(support::is_close(support::to_host_floats(decoded),
                                support::widen_to_double(support::to_host_floats(forward)), 1e-5, 1e-4))
      << "tokens " << token_count << " window " << window_size << " sinks " << sink_token_count;
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(SlidingWindowDecode);

TEST_P(SlidingWindowDecode, should_equal_the_forward_at_every_position_across_the_window_boundary_with_sinks) {
  constexpr int kWindow = 4;
  constexpr int kSinks = 2;
  // n = 1, w - 1, w, w + 1 (first sink leaves the ring), w + s, w + s + 1, and a ragged 2w + s + 3.
  for (const int token_count : {1, kWindow - 1, kWindow, kWindow + 1, kWindow + kSinks, kWindow + kSinks + 1,
                                2 * kWindow + kSinks + 3}) {
    expect_decode_equals_forward(token_count, kWindow, kSinks, GetParam());
  }
}

TEST_P(SlidingWindowDecode, should_equal_the_forward_without_sinks_and_with_more_sinks_than_tokens) {
  for (const int token_count : {1, 5, 6, 13}) {
    expect_decode_equals_forward(token_count, 5, 0, GetParam());
    expect_decode_equals_forward(token_count, 3, 20, GetParam());
  }
}

TEST_P(SlidingWindowDecode, should_equal_the_forward_for_a_one_token_window_with_sinks_longer_than_the_window) {
  expect_decode_equals_forward(11, 1, 3, GetParam());
}

TEST_P(SlidingWindowDecode, should_reject_bad_construction_arguments_and_step_shapes) {
  EXPECT_THROW(sliding_window::SlidingWindowDecodeState(0, 0, kBatchSize, kHeadCount, kHeadWidth, GetParam()),
               std::invalid_argument);
  EXPECT_THROW(sliding_window::SlidingWindowDecodeState(4, -1, kBatchSize, kHeadCount, kHeadWidth, GetParam()),
               std::invalid_argument);
  EXPECT_THROW(sliding_window::SlidingWindowDecodeState(4, 2, 0, kHeadCount, kHeadWidth, GetParam()),
               std::invalid_argument);
  EXPECT_THROW(sliding_window::SlidingWindowDecodeState(4, 2, kBatchSize, kHeadCount, 0, GetParam()),
               std::invalid_argument);
  sliding_window::SlidingWindowDecodeState state(4, 2, kBatchSize, kHeadCount, kHeadWidth, GetParam());
  const mx::array good = mx::ones({kBatchSize, kHeadCount, kHeadWidth}, mx::float32, GetParam());
  const mx::array wrong = mx::ones({kBatchSize, kHeadCount, kHeadWidth + 1}, mx::float32, GetParam());
  EXPECT_THROW(state.step(good, wrong, good), std::invalid_argument);
  EXPECT_EQ(state.tokens_seen(), 0);  // a rejected step must not advance the state
  EXPECT_NO_THROW(state.step(good, good, good));
  EXPECT_EQ(state.tokens_seen(), 1);
}
