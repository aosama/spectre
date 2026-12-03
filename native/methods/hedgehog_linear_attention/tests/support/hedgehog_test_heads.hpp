#pragma once

// Random per-head inputs shared by the Hedgehog tests: one host copy that feeds both
// the MLX code (as float32) and the double oracle (the same values, widened), so a
// disagreement is a real one and not a rounding of the inputs.
#include <mlx/mlx.h>

#include <cmath>
#include <vector>

#include "hedgehog_reference.hpp"
#include "mixbench/hedgehog_linear_attention/chunkwise_hybrid_attention.hpp"
#include "mixbench/hedgehog_linear_attention/hedgehog_head_parameters.hpp"
#include "mlx_test_support.hpp"

namespace hedgehog_testing {

namespace mx = mlx::core;

struct HeadsFixture {
  int batch_size = 1;
  int head_count = 1;
  int token_count = 1;
  int head_width = 1;
  std::vector<float> queries;  // (B, H, N, d)
  std::vector<float> keys;
  std::vector<float> values;
  std::vector<float> query_feature_maps;  // (H, d, d)
  std::vector<float> key_feature_maps;
  std::vector<float> window_gate_logits;  // (H)
};

// input_scale multiplies q and k, which sets the size of the window logits;
// feature_map_scale does the same for the projections inside phi.
inline HeadsFixture make_heads_fixture(int batch_size, int head_count, int token_count, int head_width, unsigned seed,
                                       float input_scale = 1.0f, float feature_map_scale = 0.4f) {
  HeadsFixture fixture;
  fixture.batch_size = batch_size;
  fixture.head_count = head_count;
  fixture.token_count = token_count;
  fixture.head_width = head_width;
  const std::size_t token_values = static_cast<std::size_t>(batch_size) * head_count * token_count * head_width;
  const std::size_t map_values = static_cast<std::size_t>(head_count) * head_width * head_width;
  fixture.queries = mixbench::testing::random_float_values(token_values, seed);
  fixture.keys = mixbench::testing::random_float_values(token_values, seed + 1);
  fixture.values = mixbench::testing::random_float_values(token_values, seed + 2);
  fixture.query_feature_maps = mixbench::testing::random_float_values(map_values, seed + 3);
  fixture.key_feature_maps = mixbench::testing::random_float_values(map_values, seed + 4);
  fixture.window_gate_logits = mixbench::testing::random_float_values(head_count, seed + 5);
  for (float& entry : fixture.queries) entry *= input_scale;
  for (float& entry : fixture.keys) entry *= input_scale;
  for (float& entry : fixture.query_feature_maps) entry *= feature_map_scale;
  for (float& entry : fixture.key_feature_maps) entry *= feature_map_scale;
  for (float& entry : fixture.window_gate_logits) entry = 0.5f * entry - 1.0f;
  return fixture;
}

inline mx::array token_tensor(const std::vector<float>& values, const HeadsFixture& fixture, const mx::Device& device) {
  return mixbench::testing::to_device_array(
      values, {fixture.batch_size, fixture.head_count, fixture.token_count, fixture.head_width}, device);
}

inline mixbench::hedgehog_linear_attention::HedgehogHeadParameters head_parameters(const HeadsFixture& fixture,
                                                                                  const mx::Device& device) {
  const mx::Shape map_shape{fixture.head_count, fixture.head_width, fixture.head_width};
  return {mixbench::testing::to_device_array(fixture.query_feature_maps, map_shape, device),
          mixbench::testing::to_device_array(fixture.key_feature_maps, map_shape, device),
          mixbench::testing::to_device_array(fixture.window_gate_logits, {fixture.head_count}, device)};
}

// The double oracle's view of batch b, head h.
inline hedgehog_oracle::HeadInputs oracle_inputs(const HeadsFixture& fixture, int batch_index, int head_index,
                                                 int window_size, int sink_token_count = 0) {
  const std::size_t head_tokens = static_cast<std::size_t>(fixture.token_count) * fixture.head_width;
  const std::size_t token_offset = (static_cast<std::size_t>(batch_index) * fixture.head_count + head_index) * head_tokens;
  const std::size_t map_size = static_cast<std::size_t>(fixture.head_width) * fixture.head_width;
  const auto widened_slice = [](const std::vector<float>& source, std::size_t offset, std::size_t length) {
    return std::vector<double>(source.begin() + static_cast<long>(offset),
                               source.begin() + static_cast<long>(offset + length));
  };
  hedgehog_oracle::HeadInputs inputs;
  inputs.token_count = fixture.token_count;
  inputs.key_width = fixture.head_width;
  inputs.value_width = fixture.head_width;
  inputs.queries = widened_slice(fixture.queries, token_offset, head_tokens);
  inputs.keys = widened_slice(fixture.keys, token_offset, head_tokens);
  inputs.values = widened_slice(fixture.values, token_offset, head_tokens);
  inputs.query_feature_map = widened_slice(fixture.query_feature_maps, head_index * map_size, map_size);
  inputs.key_feature_map = widened_slice(fixture.key_feature_maps, head_index * map_size, map_size);
  inputs.window_gate_logit = fixture.window_gate_logits[head_index];
  inputs.window_size = window_size;
  inputs.sink_token_count = sink_token_count;
  return inputs;
}

// Eq. 6 (or exact softmax) for every batch and head, flattened like the (B, H, N, d) tensor.
inline std::vector<double> oracle_output(const HeadsFixture& fixture, int window_size, bool use_exact_softmax = false,
                                         int sink_token_count = 0) {
  std::vector<double> output;
  for (int batch_index = 0; batch_index < fixture.batch_size; ++batch_index) {
    for (int head_index = 0; head_index < fixture.head_count; ++head_index) {
      const hedgehog_oracle::HeadInputs inputs =
          oracle_inputs(fixture, batch_index, head_index, window_size, sink_token_count);
      const std::vector<double> head_output =
          use_exact_softmax ? hedgehog_oracle::causal_softmax_output(inputs) : hedgehog_oracle::hybrid_output(inputs);
      output.insert(output.end(), head_output.begin(), head_output.end());
    }
  }
  return output;
}

inline mx::array run_hedgehog_attention(const HeadsFixture& fixture, int window_size, const mx::Device& device,
                                        int sink_token_count = 0) {
  return mixbench::hedgehog_linear_attention::hedgehog_attention(
      token_tensor(fixture.queries, fixture, device), token_tensor(fixture.keys, fixture, device),
      token_tensor(fixture.values, fixture, device), head_parameters(fixture, device), window_size, sink_token_count,
      device);
}

}  // namespace hedgehog_testing
