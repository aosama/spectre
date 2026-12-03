#pragma once

// Random per-head rule inputs shared by the Gated DeltaNet tests: one host copy that feeds both the
// MLX code (as float32) and the double oracle (the same values, widened), so a disagreement is a
// real one and not a rounding of the inputs.
#include <mlx/mlx.h>

#include <cmath>
#include <cstddef>
#include <vector>

#include "gated_delta_reference.hpp"
#include "mixbench/gated_deltanet/chunkwise_gated_delta_rule.hpp"
#include "mlx_test_support.hpp"

namespace gated_delta_testing {

namespace mx = mlx::core;

struct RuleFixture {
  int batch_size = 1;
  int head_count = 1;
  int token_count = 1;
  int key_width = 1;
  int value_width = 1;
  std::vector<float> queries;  // (B, H, N, d_k)
  std::vector<float> keys;     // (B, H, N, d_k), unit length
  std::vector<float> values;   // (B, H, N, d_v)
  std::vector<float> log_decays;       // (B, H, N)
  std::vector<float> write_strengths;  // (B, H, N)
};

// Rows of width row_width scaled to unit length, in float, so both sides see the same unit vectors.
inline void normalize_rows(std::vector<float>& rows, int row_width) {
  for (std::size_t row_start = 0; row_start < rows.size(); row_start += static_cast<std::size_t>(row_width)) {
    double squared_length = 0.0;
    for (int component = 0; component < row_width; ++component) {
      squared_length += static_cast<double>(rows[row_start + component]) * rows[row_start + component];
    }
    const float inverse_length = static_cast<float>(1.0 / std::sqrt(squared_length));
    for (int component = 0; component < row_width; ++component) rows[row_start + component] *= inverse_length;
  }
}

// Unit keys and queries (queries then scaled by 0.5..1.5), decays alpha in about [0.55, 0.97],
// write strengths sigmoid(normal): a regime where the state keeps several chunks of memory.
inline RuleFixture make_rule_fixture(int batch_size, int head_count, int token_count, int key_width, int value_width,
                                     unsigned seed) {
  RuleFixture fixture{batch_size, head_count, token_count, key_width, value_width, {}, {}, {}, {}, {}};
  const std::size_t token_rows = static_cast<std::size_t>(batch_size) * head_count * token_count;
  fixture.queries = mixbench::testing::random_float_values(token_rows * key_width, seed);
  fixture.keys = mixbench::testing::random_float_values(token_rows * key_width, seed + 1);
  fixture.values = mixbench::testing::random_float_values(token_rows * value_width, seed + 2);
  normalize_rows(fixture.queries, key_width);
  normalize_rows(fixture.keys, key_width);
  const std::vector<float> query_scales = mixbench::testing::random_float_values(token_rows, seed + 3);
  for (std::size_t row = 0; row < token_rows; ++row) {
    const float query_scale = 1.0f + 0.5f * std::tanh(query_scales[row]);
    for (int component = 0; component < key_width; ++component) fixture.queries[row * key_width + component] *= query_scale;
  }
  const std::vector<float> decay_noise = mixbench::testing::random_float_values(token_rows, seed + 4);
  const std::vector<float> write_noise = mixbench::testing::random_float_values(token_rows, seed + 5);
  for (std::size_t row = 0; row < token_rows; ++row) {
    fixture.log_decays.push_back(-0.03f - 0.3f * std::abs(std::tanh(decay_noise[row])) * 2.0f);
    fixture.write_strengths.push_back(1.0f / (1.0f + std::exp(-write_noise[row])));
  }
  return fixture;
}

inline mx::array token_tensor(const std::vector<float>& host_values, const RuleFixture& fixture, int width,
                              const mx::Device& device) {
  return mixbench::testing::to_device_array(
      host_values, {fixture.batch_size, fixture.head_count, fixture.token_count, width}, device);
}

inline mixbench::gated_deltanet::DeltaRuleSequence to_sequence(const RuleFixture& fixture, const mx::Device& device) {
  const mx::Shape gate_shape{fixture.batch_size, fixture.head_count, fixture.token_count};
  return {token_tensor(fixture.queries, fixture, fixture.key_width, device),
          token_tensor(fixture.keys, fixture, fixture.key_width, device),
          token_tensor(fixture.values, fixture, fixture.value_width, device),
          mixbench::testing::to_device_array(fixture.log_decays, gate_shape, device),
          mixbench::testing::to_device_array(fixture.write_strengths, gate_shape, device)};
}

// length float entries from offset, widened to double.
inline std::vector<double> widened(const std::vector<float>& source, std::size_t offset, std::size_t length) {
  return std::vector<double>(source.begin() + static_cast<long>(offset),
                             source.begin() + static_cast<long>(offset + length));
}

// The double oracle's view of batch b, head h.
inline gated_delta_oracle::HeadSequence oracle_head(const RuleFixture& fixture, int batch_index, int head_index) {
  const std::size_t head_row = static_cast<std::size_t>(batch_index) * fixture.head_count + head_index;
  const std::size_t first_token = head_row * fixture.token_count;
  const std::size_t token_count = static_cast<std::size_t>(fixture.token_count);
  return {fixture.token_count,
          fixture.key_width,
          fixture.value_width,
          widened(fixture.queries, first_token * fixture.key_width, token_count * fixture.key_width),
          widened(fixture.keys, first_token * fixture.key_width, token_count * fixture.key_width),
          widened(fixture.values, first_token * fixture.value_width, token_count * fixture.value_width),
          widened(fixture.log_decays, first_token, token_count),
          widened(fixture.write_strengths, first_token, token_count)};
}

// Oracle outputs for every batch and head, flattened like the (B, H, N, d_v) tensor.
inline std::vector<double> oracle_outputs(const RuleFixture& fixture) {
  std::vector<double> outputs;
  for (int batch_index = 0; batch_index < fixture.batch_size; ++batch_index) {
    for (int head_index = 0; head_index < fixture.head_count; ++head_index) {
      const std::vector<double> head_outputs =
          gated_delta_oracle::sequential_delta_rule(oracle_head(fixture, batch_index, head_index)).outputs;
      outputs.insert(outputs.end(), head_outputs.begin(), head_outputs.end());
    }
  }
  return outputs;
}

// The oracle's S (d_v x d_k) of one head, transposed into the kernel's (d_k x d_v) layout.
inline std::vector<double> transposed_state(const std::vector<double>& paper_state, int key_width, int value_width) {
  std::vector<double> kernel_state(paper_state.size());
  for (int value_row = 0; value_row < value_width; ++value_row) {
    for (int key_column = 0; key_column < key_width; ++key_column) {
      kernel_state[static_cast<std::size_t>(key_column) * value_width + value_row] =
          paper_state[static_cast<std::size_t>(value_row) * key_width + key_column];
    }
  }
  return kernel_state;
}

}  // namespace gated_delta_testing
