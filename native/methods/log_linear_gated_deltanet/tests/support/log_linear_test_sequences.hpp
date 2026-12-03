#pragma once

// Level weights for the log-linear tests, next to E2's random rule inputs: one host copy feeds the
// MLX code (float32) and the double oracles (the same values, widened).
#include <mlx/mlx.h>

#include <cmath>
#include <cstddef>
#include <vector>

#include "gated_delta_test_sequences.hpp"
#include "log_linear_gated_delta_reference.hpp"
#include "mlx_test_support.hpp"

namespace log_linear_testing {

namespace mx = mlx::core;
using gated_delta_testing::RuleFixture;

// (B, H, N, L) lambda values, row-major.
struct LevelWeights {
  int level_count = 1;
  std::vector<float> values;
};

// lambda in about [0.2, 1.8]: positive like softplus, and far enough from 1 that a level read with
// the wrong weight shows.
inline LevelWeights random_level_weights(const RuleFixture& fixture, int level_count, unsigned seed) {
  const std::size_t entry_count =
      static_cast<std::size_t>(fixture.batch_size) * fixture.head_count * fixture.token_count * level_count;
  std::vector<float> noise = mixbench::testing::random_float_values(entry_count, seed);
  for (float& weight : noise) weight = 1.0f + 0.8f * std::tanh(weight);
  return LevelWeights{level_count, noise};
}

inline LevelWeights constant_level_weights(const RuleFixture& fixture, int level_count, float weight) {
  return LevelWeights{level_count, std::vector<float>(static_cast<std::size_t>(fixture.batch_size) * fixture.head_count *
                                                          fixture.token_count * level_count,
                                                      weight)};
}

// 1 at one level, 0 elsewhere: the output reads that one bucket alone.
inline LevelWeights one_hot_level_weights(const RuleFixture& fixture, int level_count, int chosen_level) {
  LevelWeights one_hot = constant_level_weights(fixture, level_count, 0.0f);
  for (std::size_t entry = static_cast<std::size_t>(chosen_level); entry < one_hot.values.size();
       entry += static_cast<std::size_t>(level_count)) {
    one_hot.values[entry] = 1.0f;
  }
  return one_hot;
}

inline mx::array to_level_array(const LevelWeights& weights, const RuleFixture& fixture, const mx::Device& device) {
  return mixbench::testing::to_device_array(
      weights.values, {fixture.batch_size, fixture.head_count, fixture.token_count, weights.level_count}, device);
}

enum class Oracle { PerToken, Cascade };

// Oracle outputs for every batch and head, flattened like the (B, H, N, d_v) tensor.
inline std::vector<double> oracle_outputs(const RuleFixture& fixture, const LevelWeights& weights, Oracle oracle) {
  std::vector<double> outputs;
  const std::size_t head_entries = static_cast<std::size_t>(fixture.token_count) * weights.level_count;
  for (int batch_index = 0; batch_index < fixture.batch_size; ++batch_index) {
    for (int head_index = 0; head_index < fixture.head_count; ++head_index) {
      const std::size_t head_row = static_cast<std::size_t>(batch_index) * fixture.head_count + head_index;
      const std::vector<double> head_weights = gated_delta_testing::widened(weights.values, head_row * head_entries, head_entries);
      const gated_delta_oracle::HeadSequence head = gated_delta_testing::oracle_head(fixture, batch_index, head_index);
      const std::vector<double> head_outputs =
          oracle == Oracle::PerToken
              ? log_linear_gated_delta_oracle::per_token_outputs(head, head_weights, weights.level_count)
              : log_linear_gated_delta_oracle::cascade_outputs(head, head_weights, weights.level_count);
      outputs.insert(outputs.end(), head_outputs.begin(), head_outputs.end());
    }
  }
  return outputs;
}

}  // namespace log_linear_testing
