// The tiled kernel against the plain-C++ double oracle at every tile-boundary case that can hide an
// off-by-one: fewer tokens than the window, exactly one window, a whole number of windows, a ragged
// last tile, and the one-token window.
#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "dense_window_reference.hpp"
#include "mixbench/sliding_window_attention/banded_attention.hpp"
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

std::vector<double> oracle_attention(const HostHeads& host_heads, int window_size) {
  return oracle::windowed_attention(host_heads.shape, support::widen_to_double(host_heads.queries),
                                    support::widen_to_double(host_heads.keys),
                                    support::widen_to_double(host_heads.values), window_size);
}

struct TileCase {
  int token_count;
  int window_size;
};

// Tokens against window: n < w, n = w, n = 2w, n = 3w, ragged tails, w = 1 and w = n - 1.
const std::vector<TileCase> kTileCases = {{5, 8}, {8, 8}, {12, 4}, {11, 4}, {9, 2}, {7, 1}, {1, 1}, {7, 6}, {13, 5}};

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(BandedAttention);

TEST_P(BandedAttention, should_match_the_dense_oracle_for_the_tiled_kernel_at_every_tile_boundary) {
  for (const TileCase& tile_case : kTileCases) {
    const HostHeads host_heads = random_host_heads(tile_case.token_count, 11);
    const mx::array tiled = sliding_window::banded_tile_attention(device_heads(host_heads, GetParam()),
                                                                  tile_case.window_size, 0.0f, false, GetParam());
    EXPECT_TRUE(support::is_close(support::to_host_floats(tiled), oracle_attention(host_heads, tile_case.window_size),
                                  kAbsoluteTolerance, kRelativeTolerance))
        << "tokens " << tile_case.token_count << " window " << tile_case.window_size;
  }
}

TEST_P(BandedAttention, should_match_the_dense_oracle_through_the_dispatching_entry_point) {
  for (const TileCase& tile_case : kTileCases) {
    const HostHeads host_heads = random_host_heads(tile_case.token_count, 23);
    const mx::array banded = sliding_window::banded_causal_attention(device_heads(host_heads, GetParam()),
                                                                     tile_case.window_size, 0.0f, false, GetParam());
    EXPECT_TRUE(support::is_close(support::to_host_floats(banded), oracle_attention(host_heads, tile_case.window_size),
                                  kAbsoluteTolerance, kRelativeTolerance))
        << "tokens " << tile_case.token_count << " window " << tile_case.window_size;
  }
}

TEST_P(BandedAttention, should_return_the_value_itself_when_the_window_is_one_token) {
  const HostHeads host_heads = random_host_heads(6, 5);
  const mx::array banded = sliding_window::banded_causal_attention(device_heads(host_heads, GetParam()), 1, 0.0f,
                                                                   false, GetParam());
  EXPECT_TRUE(support::is_close(support::to_host_floats(banded), support::widen_to_double(host_heads.values), 1e-6,
                                1e-6));
}

TEST_P(BandedAttention, should_equal_full_causal_attention_exactly_when_the_window_covers_the_sequence) {
  const HostHeads host_heads = random_host_heads(8, 31);
  const mixbench::softmax_attention::AttentionHeads attention_heads = device_heads(host_heads, GetParam());
  const std::vector<float> full_causal = support::to_host_floats(
      mixbench::softmax_attention::causal_attention_over_heads(attention_heads, 0.0f, false, GetParam()));
  EXPECT_EQ(support::to_host_floats(sliding_window::banded_causal_attention(attention_heads, 8, 0.0f, false, GetParam())),
            full_causal);
  EXPECT_EQ(support::to_host_floats(sliding_window::banded_causal_attention(attention_heads, 1024, 0.0f, false, GetParam())),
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
      const std::size_t entry = (static_cast<std::size_t>(head_slot) * kTokens) * kHeadWidth + component;
      changed.keys[entry] += 5.0f;
      changed.values[entry] -= 5.0f;
    }
  }
  const std::vector<float> before = support::to_host_floats(
      sliding_window::banded_causal_attention(device_heads(original, GetParam()), kWindow, 0.0f, false, GetParam()));
  const std::vector<float> after = support::to_host_floats(
      sliding_window::banded_causal_attention(device_heads(changed, GetParam()), kWindow, 0.0f, false, GetParam()));
  for (int head_slot = 0; head_slot < kBatchSize * kHeadCount; ++head_slot) {
    for (int token_index = 0; token_index < kTokens; ++token_index) {
      for (int component = 0; component < kHeadWidth; ++component) {
        const std::size_t entry = (static_cast<std::size_t>(head_slot) * kTokens + token_index) * kHeadWidth + component;
        if (token_index >= kWindow) {
          EXPECT_EQ(before[entry], after[entry]) << "token " << token_index << " read a key outside its window";
        }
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
        sliding_window::banded_causal_attention(attention_heads, window_size, 0.0f, false, GetParam());
    EXPECT_TRUE(support::is_close(support::to_host_floats(tiled), support::widen_to_double(support::to_host_floats(fused)),
                                  1e-5, 1e-4))
        << "window " << window_size;
  }
}

TEST_P(BandedAttention, should_apply_dropout_only_while_training) {
  const HostHeads host_heads = random_host_heads(9, 61);
  const mixbench::softmax_attention::AttentionHeads attention_heads = device_heads(host_heads, GetParam());
  const std::vector<float> without_dropout =
      support::to_host_floats(sliding_window::banded_causal_attention(attention_heads, 3, 0.0f, true, GetParam()));
  EXPECT_EQ(support::to_host_floats(sliding_window::banded_causal_attention(attention_heads, 3, 0.5f, false, GetParam())),
            without_dropout);
  EXPECT_NE(support::to_host_floats(sliding_window::banded_causal_attention(attention_heads, 3, 0.5f, true, GetParam())),
            without_dropout);
}

TEST_P(BandedAttention, should_reject_a_window_below_one) {
  const mixbench::softmax_attention::AttentionHeads attention_heads = device_heads(random_host_heads(4, 71), GetParam());
  EXPECT_THROW(sliding_window::banded_causal_attention(attention_heads, 0, 0.0f, false, GetParam()), std::invalid_argument);
  EXPECT_THROW(sliding_window::banded_tile_attention(attention_heads, -2, 0.0f, false, GetParam()), std::invalid_argument);
}
