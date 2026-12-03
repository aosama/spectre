// The tiled kernel against the plain-C++ double oracle at every tile-boundary case that can hide an
// off-by-one: fewer tokens than the window, exactly one window, a whole number of windows, a ragged
// last tile, and the one-token window; then the same with attention sinks (#30).
#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "dense_window_reference.hpp"
#include "mixbench/sliding_window_attention/banded_attention.hpp"
#include "mixbench/tiled_sequence.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace sliding_window = mixbench::sliding_window_attention;
namespace oracle = sliding_window_oracle;

namespace {

constexpr int kBatchSize = 2;
constexpr int kHeadCount = 2;
constexpr int kHeadWidth = 4;
constexpr double kAbsoluteTolerance = 1e-5;
constexpr double kRelativeTolerance = 1e-4;
constexpr int kNoSinks = 0;

class BandedAttention : public support::DeviceTest {};

struct HostHeads {
  oracle::HeadShape shape;
  std::vector<float> queries;
  std::vector<float> keys;
  std::vector<float> values;
};

HostHeads random_host_heads(int token_count, unsigned seed) {
  HostHeads host_heads;
  host_heads.shape = {kBatchSize, kHeadCount, token_count, kHeadWidth};
  const std::size_t value_count = static_cast<std::size_t>(kBatchSize) * kHeadCount * token_count * kHeadWidth;
  host_heads.queries = support::random_float_values(value_count, seed);
  host_heads.keys = support::random_float_values(value_count, seed + 1);
  host_heads.values = support::random_float_values(value_count, seed + 2);
  return host_heads;
}

mixbench::softmax_attention::AttentionHeads device_heads(const HostHeads& host_heads, const mx::Device& device) {
  const mx::Shape shape{host_heads.shape.batch_size, host_heads.shape.head_count, host_heads.shape.token_count,
                        host_heads.shape.head_width};
  return {support::to_device_array(host_heads.queries, shape, device),
          support::to_device_array(host_heads.keys, shape, device),
          support::to_device_array(host_heads.values, shape, device)};
}

std::vector<double> oracle_attention(const HostHeads& host_heads, int window_size, int sink_token_count = kNoSinks) {
  return oracle::windowed_attention(host_heads.shape, support::widen_to_double(host_heads.queries),
                                    support::widen_to_double(host_heads.keys),
                                    support::widen_to_double(host_heads.values), window_size, sink_token_count);
}

std::size_t head_entry(int token_count, int head_slot, int token_index, int component) {
  return (static_cast<std::size_t>(head_slot) * token_count + token_index) * kHeadWidth + component;
}

// Adds an offset to the key, value and query of one token in every batch and head.
void perturb_token(HostHeads& host_heads, int token_index, float offset) {
  for (int head_slot = 0; head_slot < kBatchSize * kHeadCount; ++head_slot) {
    for (int component = 0; component < kHeadWidth; ++component) {
      const std::size_t entry = head_entry(host_heads.shape.token_count, head_slot, token_index, component);
      host_heads.keys[entry] += offset;
      host_heads.values[entry] -= offset;
      host_heads.queries[entry] += 0.5f * offset;
    }
  }
}

// The kernel as it stood before sinks existed (#25), rebuilt from the same MLX ops with the band mask
// written out on the host from its plain rule, so "0 sinks changes nothing" is checked bit for bit.
mx::array pre_sink_tile_kernel(const mixbench::softmax_attention::AttentionHeads& attention_heads, int window_size,
                               const mx::Device& device) {
  const int token_count = attention_heads.queries.shape(2);
  const int tile_count = mixbench::tile_count_for(token_count, window_size);
  std::vector<int> may_read_flags;
  for (int tile_index = 0; tile_index < tile_count; ++tile_index) {
    for (int query_row = 0; query_row < window_size; ++query_row) {
      for (int key_column = 0; key_column < 2 * window_size; ++key_column) {
        const bool is_in_band = key_column > query_row && key_column <= query_row + window_size;
        may_read_flags.push_back(is_in_band && (tile_index > 0 || key_column >= window_size) ? 1 : 0);
      }
    }
  }
  const mx::array may_read = mx::not_equal(
      mx::array(may_read_flags.begin(), {tile_count, window_size, 2 * window_size}, mx::int32), mx::array(0), device);
  const mx::array query_tiles = mixbench::cut_into_tiles(attention_heads.queries, window_size, device);
  const mx::array key_band = mixbench::with_previous_tile(mixbench::cut_into_tiles(attention_heads.keys, window_size, device), device);
  const mx::array value_band = mixbench::with_previous_tile(mixbench::cut_into_tiles(attention_heads.values, window_size, device), device);
  mx::array scores = mx::matmul(query_tiles, mx::swapaxes(key_band, -1, -2, device), device);
  scores = mx::multiply(scores, mx::array(1.0f / std::sqrt(static_cast<float>(kHeadWidth))), device);
  scores = mx::where(may_read, scores, mx::array(static_cast<float>(mx::finfo(scores.dtype()).min)), device);
  const mx::array mixed_tiles = mx::matmul(mx::softmax(scores, -1, true, device), value_band, device);
  const mx::array tile_aligned = mx::reshape(mixed_tiles, {kBatchSize, kHeadCount, tile_count * window_size, kHeadWidth}, device);
  return mx::slice(tile_aligned, {0, 0, 0, 0}, {kBatchSize, kHeadCount, token_count, kHeadWidth}, device);
}

struct TileCase {
  int token_count;
  int window_size;
};

// Tokens against window: n < w, n = w, n = 2w, n = 3w, ragged tails, w = 1 and w = n - 1.
const std::vector<TileCase> kTileCases = {{5, 8}, {8, 8}, {12, 4}, {11, 4}, {9, 2}, {7, 1}, {1, 1}, {7, 6}, {13, 5}};

struct SinkCase {
  int token_count;
  int window_size;
  int sink_token_count;
};

// Sinks against band and tiles: one sink, sinks longer than the window, sinks that the first tile
// already holds, w = 1, ragged tails, n < w, and s >= n.
const std::vector<SinkCase> kSinkCases = {{12, 4, 1}, {11, 4, 2}, {9, 2, 4}, {7, 1, 1}, {13, 5, 3}, {20, 3, 4},
                                          {8, 8, 2},  {5, 8, 3},  {6, 2, 6}, {4, 1, 9}, {16, 4, 4}};

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(BandedAttention);

TEST_P(BandedAttention, should_match_the_dense_oracle_for_the_tiled_kernel_at_every_tile_boundary) {
  for (const TileCase& tile_case : kTileCases) {
    const HostHeads host_heads = random_host_heads(tile_case.token_count, 11);
    const mx::array tiled = sliding_window::banded_tile_attention(device_heads(host_heads, GetParam()),
                                                                  tile_case.window_size, kNoSinks, 0.0f, false, GetParam());
    EXPECT_TRUE(support::is_close(support::to_host_floats(tiled), oracle_attention(host_heads, tile_case.window_size),
                                  kAbsoluteTolerance, kRelativeTolerance))
        << "tokens " << tile_case.token_count << " window " << tile_case.window_size;
  }
}

TEST_P(BandedAttention, should_match_the_dense_oracle_through_the_dispatching_entry_point) {
  for (const TileCase& tile_case : kTileCases) {
    const HostHeads host_heads = random_host_heads(tile_case.token_count, 23);
    const mx::array banded = sliding_window::banded_causal_attention(device_heads(host_heads, GetParam()),
                                                                     tile_case.window_size, kNoSinks, 0.0f, false, GetParam());
    EXPECT_TRUE(support::is_close(support::to_host_floats(banded), oracle_attention(host_heads, tile_case.window_size),
                                  kAbsoluteTolerance, kRelativeTolerance))
        << "tokens " << tile_case.token_count << " window " << tile_case.window_size;
  }
}

TEST_P(BandedAttention, should_return_the_value_itself_when_the_window_is_one_token) {
  const HostHeads host_heads = random_host_heads(6, 5);
  const mx::array banded = sliding_window::banded_causal_attention(device_heads(host_heads, GetParam()), 1, kNoSinks,
                                                                   0.0f, false, GetParam());
  EXPECT_TRUE(support::is_close(support::to_host_floats(banded), support::widen_to_double(host_heads.values), 1e-6,
                                1e-6));
}

TEST_P(BandedAttention, should_equal_full_causal_attention_exactly_when_the_window_covers_the_sequence) {
  const HostHeads host_heads = random_host_heads(8, 31);
  const mixbench::softmax_attention::AttentionHeads attention_heads = device_heads(host_heads, GetParam());
  const std::vector<float> full_causal = support::to_host_floats(
      mixbench::softmax_attention::causal_attention_over_heads(attention_heads, 0.0f, false, GetParam()));
  EXPECT_EQ(support::to_host_floats(sliding_window::banded_causal_attention(attention_heads, 8, kNoSinks, 0.0f, false, GetParam())),
            full_causal);
  EXPECT_EQ(support::to_host_floats(sliding_window::banded_causal_attention(attention_heads, 1024, kNoSinks, 0.0f, false, GetParam())),
            full_causal);
}

TEST_P(BandedAttention, should_not_let_a_key_outside_the_window_change_the_output) {
  constexpr int kTokens = 10;
  constexpr int kWindow = 3;
  const HostHeads original = random_host_heads(kTokens, 41);
  HostHeads changed = original;
  // Overwrite token 0 of every head: only queries 0 .. kWindow - 1 may notice.
  for (int head_slot = 0; head_slot < kBatchSize * kHeadCount; ++head_slot) {
    for (int component = 0; component < kHeadWidth; ++component) {
      const std::size_t entry = head_entry(kTokens, head_slot, 0, component);
      changed.keys[entry] += 5.0f;
      changed.values[entry] -= 5.0f;
    }
  }
  const std::vector<float> before = support::to_host_floats(sliding_window::banded_causal_attention(
      device_heads(original, GetParam()), kWindow, kNoSinks, 0.0f, false, GetParam()));
  const std::vector<float> after = support::to_host_floats(sliding_window::banded_causal_attention(
      device_heads(changed, GetParam()), kWindow, kNoSinks, 0.0f, false, GetParam()));
  for (int head_slot = 0; head_slot < kBatchSize * kHeadCount; ++head_slot) {
    for (int token_index = kWindow; token_index < kTokens; ++token_index) {
      for (int component = 0; component < kHeadWidth; ++component) {
        const std::size_t entry = head_entry(kTokens, head_slot, token_index, component);
        EXPECT_EQ(before[entry], after[entry]) << "token " << token_index << " read a key outside its window";
      }
    }
  }
}

TEST_P(BandedAttention, should_agree_with_the_mlx_fused_window_in_the_forward_pass) {
  // The fused kernel cannot be differentiated with a window, which is why this tiled kernel exists, but
  // its forward pass is the independent implementation of the same window convention.
  const HostHeads host_heads = random_host_heads(13, 53);
  const mixbench::softmax_attention::AttentionHeads attention_heads = device_heads(host_heads, GetParam());
  const float score_scaling_factor = 1.0f / std::sqrt(static_cast<float>(kHeadWidth));
  for (const int window_size : {1, 4, 5, 13}) {
    const mx::array fused = mx::fast::scaled_dot_product_attention(
        attention_heads.queries, attention_heads.keys, attention_heads.values, score_scaling_factor, window_size,
        "causal", std::nullopt, std::nullopt, false, GetParam());
    const mx::array tiled =
        sliding_window::banded_causal_attention(attention_heads, window_size, kNoSinks, 0.0f, false, GetParam());
    EXPECT_TRUE(support::is_close(support::to_host_floats(tiled), support::widen_to_double(support::to_host_floats(fused)),
                                  1e-5, 1e-4))
        << "window " << window_size;
  }
}

TEST_P(BandedAttention, should_apply_dropout_only_while_training) {
  const HostHeads host_heads = random_host_heads(9, 61);
  const mixbench::softmax_attention::AttentionHeads attention_heads = device_heads(host_heads, GetParam());
  for (const int sink_token_count : {kNoSinks, 2}) {
    const std::vector<float> without_dropout = support::to_host_floats(
        sliding_window::banded_causal_attention(attention_heads, 3, sink_token_count, 0.0f, true, GetParam()));
    EXPECT_EQ(support::to_host_floats(
                  sliding_window::banded_causal_attention(attention_heads, 3, sink_token_count, 0.5f, false, GetParam())),
              without_dropout);
    EXPECT_NE(support::to_host_floats(
                  sliding_window::banded_causal_attention(attention_heads, 3, sink_token_count, 0.5f, true, GetParam())),
              without_dropout);
  }
}

TEST_P(BandedAttention, should_reject_a_window_below_one_and_a_negative_sink_count) {
  const mixbench::softmax_attention::AttentionHeads attention_heads = device_heads(random_host_heads(4, 71), GetParam());
  EXPECT_THROW(sliding_window::banded_causal_attention(attention_heads, 0, kNoSinks, 0.0f, false, GetParam()), std::invalid_argument);
  EXPECT_THROW(sliding_window::banded_tile_attention(attention_heads, -2, kNoSinks, 0.0f, false, GetParam()), std::invalid_argument);
  EXPECT_THROW(sliding_window::banded_causal_attention(attention_heads, 2, -1, 0.0f, false, GetParam()), std::invalid_argument);
  EXPECT_THROW(sliding_window::banded_tile_attention(attention_heads, 2, -4, 0.0f, false, GetParam()), std::invalid_argument);
}

TEST_P(BandedAttention, should_leave_the_kernel_bit_identical_to_the_pre_sink_kernel_when_sink_tokens_is_zero) {
  for (const TileCase& tile_case : kTileCases) {
    const mixbench::softmax_attention::AttentionHeads attention_heads =
        device_heads(random_host_heads(tile_case.token_count, 13), GetParam());
    EXPECT_EQ(support::to_host_floats(sliding_window::banded_tile_attention(attention_heads, tile_case.window_size,
                                                                            kNoSinks, 0.0f, false, GetParam())),
              support::to_host_floats(pre_sink_tile_kernel(attention_heads, tile_case.window_size, GetParam())))
        << "tokens " << tile_case.token_count << " window " << tile_case.window_size;
  }
}

TEST_P(BandedAttention, should_match_the_dense_oracle_with_sinks_for_the_kernel_and_the_entry_point) {
  for (const SinkCase& sink_case : kSinkCases) {
    const HostHeads host_heads = random_host_heads(sink_case.token_count, 83);
    const mixbench::softmax_attention::AttentionHeads attention_heads = device_heads(host_heads, GetParam());
    const std::vector<double> expected =
        oracle_attention(host_heads, sink_case.window_size, sink_case.sink_token_count);
    EXPECT_TRUE(support::is_close(support::to_host_floats(sliding_window::banded_tile_attention(
                                      attention_heads, sink_case.window_size, sink_case.sink_token_count, 0.0f, false,
                                      GetParam())),
                                  expected, kAbsoluteTolerance, kRelativeTolerance))
        << "kernel: tokens " << sink_case.token_count << " window " << sink_case.window_size << " sinks "
        << sink_case.sink_token_count;
    EXPECT_TRUE(support::is_close(support::to_host_floats(sliding_window::banded_causal_attention(
                                      attention_heads, sink_case.window_size, sink_case.sink_token_count, 0.0f, false,
                                      GetParam())),
                                  expected, kAbsoluteTolerance, kRelativeTolerance))
        << "entry point: tokens " << sink_case.token_count << " window " << sink_case.window_size << " sinks "
        << sink_case.sink_token_count;
  }
}

TEST_P(BandedAttention, should_equal_softmax_exactly_when_the_window_and_sinks_cover_the_sequence) {
  constexpr int kTokens = 8;
  const mixbench::softmax_attention::AttentionHeads attention_heads = device_heads(random_host_heads(kTokens, 91), GetParam());
  const std::vector<float> full_causal = support::to_host_floats(
      mixbench::softmax_attention::causal_attention_over_heads(attention_heads, 0.0f, false, GetParam()));
  // w + s = n, s = n, s >> n, and w >= n with sinks.
  for (const auto& [window_size, sink_token_count] : std::vector<std::pair<int, int>>{{3, 5}, {1, 8}, {2, 100}, {8, 4}}) {
    EXPECT_EQ(support::to_host_floats(sliding_window::banded_causal_attention(attention_heads, window_size,
                                                                              sink_token_count, 0.0f, false, GetParam())),
              full_causal)
        << "window " << window_size << " sinks " << sink_token_count;
  }
}

TEST_P(BandedAttention, should_equal_softmax_through_the_tiled_kernel_when_the_sinks_cover_the_sequence) {
  // The dispatcher never sends s >= n to the tiles; the kernel must still be right there.
  constexpr int kTokens = 7;
  const mixbench::softmax_attention::AttentionHeads attention_heads = device_heads(random_host_heads(kTokens, 97), GetParam());
  const std::vector<double> full_causal = support::widen_to_double(support::to_host_floats(
      mixbench::softmax_attention::causal_attention_over_heads(attention_heads, 0.0f, false, GetParam())));
  for (const auto& [window_size, sink_token_count] : std::vector<std::pair<int, int>>{{2, 7}, {3, 10}, {1, 6}}) {
    EXPECT_TRUE(support::is_close(support::to_host_floats(sliding_window::banded_tile_attention(
                                      attention_heads, window_size, sink_token_count, 0.0f, false, GetParam())),
                                  full_causal, kAbsoluteTolerance, kRelativeTolerance))
        << "window " << window_size << " sinks " << sink_token_count;
  }
}

TEST_P(BandedAttention, should_count_no_key_twice_where_the_band_overlaps_the_sinks) {
  // Identical keys give every visible key the same weight, so each output is the plain mean of the
  // visible values; a key read through both its band column and its sink column would weigh double.
  constexpr int kTokens = 12;
  constexpr int kWindow = 3;
  constexpr int kSinks = 4;
  HostHeads host_heads = random_host_heads(kTokens, 101);
  for (std::size_t entry = 0; entry < host_heads.keys.size(); ++entry) {
    host_heads.keys[entry] = host_heads.keys[entry % kHeadWidth];
  }
  const std::vector<float> mixed = support::to_host_floats(
      sliding_window::banded_tile_attention(device_heads(host_heads, GetParam()), kWindow, kSinks, 0.0f, false, GetParam()));
  for (int head_slot = 0; head_slot < kBatchSize * kHeadCount; ++head_slot) {
    for (int query_index = 0; query_index < kWindow + kSinks + 1; ++query_index) {
      for (int component = 0; component < kHeadWidth; ++component) {
        double value_total = 0.0;
        int visible_count = 0;
        for (int key_index = 0; key_index <= query_index; ++key_index) {
          if (key_index < kSinks || query_index - key_index < kWindow) {
            value_total += host_heads.values[head_entry(kTokens, head_slot, key_index, component)];
            ++visible_count;
          }
        }
        EXPECT_NEAR(mixed[head_entry(kTokens, head_slot, query_index, component)], value_total / visible_count, 1e-5)
            << "query " << query_index;
      }
    }
  }
}

TEST_P(BandedAttention, should_leave_earlier_outputs_bit_identical_when_a_later_token_changes_with_sinks) {
  constexpr int kTokens = 14;
  constexpr int kWindow = 3;
  constexpr int kSinks = 2;
  const HostHeads original = random_host_heads(kTokens, 107);
  const std::vector<float> before = support::to_host_floats(sliding_window::banded_causal_attention(
      device_heads(original, GetParam()), kWindow, kSinks, 0.0f, false, GetParam()));
  // Inside the sinks, at the sink/band seam, at a tile seam, and in the ragged last tile.
  for (const int changed_token : {1, 2, 3, 6, 7, 13}) {
    HostHeads changed = original;
    perturb_token(changed, changed_token, 4.0f);
    const std::vector<float> after = support::to_host_floats(sliding_window::banded_causal_attention(
        device_heads(changed, GetParam()), kWindow, kSinks, 0.0f, false, GetParam()));
    for (int head_slot = 0; head_slot < kBatchSize * kHeadCount; ++head_slot) {
      for (int token_index = 0; token_index < changed_token; ++token_index) {
        for (int component = 0; component < kHeadWidth; ++component) {
          const std::size_t entry = head_entry(kTokens, head_slot, token_index, component);
          ASSERT_EQ(before[entry], after[entry]) << "a change at token " << changed_token << " reached token " << token_index;
        }
      }
    }
  }
}

TEST_P(BandedAttention, should_let_a_sink_but_not_another_evicted_token_reach_a_distant_query) {
  constexpr int kTokens = 14;
  constexpr int kWindow = 3;
  constexpr int kSinks = 2;
  constexpr int kLastQuery = kTokens - 1;
  const HostHeads original = random_host_heads(kTokens, 109);
  const std::vector<float> before = support::to_host_floats(sliding_window::banded_causal_attention(
      device_heads(original, GetParam()), kWindow, kSinks, 0.0f, false, GetParam()));
  HostHeads sink_changed = original;
  perturb_token(sink_changed, 1, 4.0f);
  HostHeads evicted_changed = original;
  perturb_token(evicted_changed, kSinks, 4.0f);  // the first token that is not a sink
  const std::vector<float> after_sink_change = support::to_host_floats(sliding_window::banded_causal_attention(
      device_heads(sink_changed, GetParam()), kWindow, kSinks, 0.0f, false, GetParam()));
  const std::vector<float> after_evicted_change = support::to_host_floats(sliding_window::banded_causal_attention(
      device_heads(evicted_changed, GetParam()), kWindow, kSinks, 0.0f, false, GetParam()));
  for (int head_slot = 0; head_slot < kBatchSize * kHeadCount; ++head_slot) {
    const std::size_t entry = head_entry(kTokens, head_slot, kLastQuery, 0);
    EXPECT_NE(before[entry], after_sink_change[entry]) << "a sink was not visible to the last query";
    EXPECT_EQ(before[entry], after_evicted_change[entry]) << "a non-sink token outside the window was visible";
  }
}
