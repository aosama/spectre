#include "mixbench/spectre/causal_decode_state.hpp"

#include <gtest/gtest.h>

#include <numeric>
#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"
#include "mixbench/spectre/chunk0_initialization.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

constexpr int kBatchSize = 2;
constexpr double kAtol = 1e-4;
constexpr double kRtol = 1e-4;

class CausalDecode : public support::DeviceTest {};

mixbench::spectre::SpectreLayerConfig config_with(int d_model, int head_count, int n_fft, int chunk_count) {
  return {d_model, head_count, n_fft, 16, chunk_count, mixbench::spectre::GatePooling::CausalPrefixMean};
}

// 32-wide model, 4 heads, n_fft 64, 4 chunks of 16 tokens.
mixbench::spectre::SpectreLayerConfig standard_config() { return config_with(32, 4, 64, 4); }

mx::array random_array(const mx::Shape& shape, unsigned seed, float scale, const mx::Device& device) {
  const std::size_t element_count = std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>());
  std::vector<float> values = support::random_float_values(element_count, seed);
  for (float& value : values) value *= scale;
  return support::to_device_array(values, shape, device);
}

// Non-constant gate: the all-pass one would make every kernel a delta and hide boundary bugs (trap 2).
mixbench::spectre::SpectreLayerParameters randomized_layer(const mixbench::spectre::SpectreLayerConfig& config, unsigned seed,
                                                 const mx::Device& device) {
  mixbench::spectre::SpectreLayerParameters parameters = mixbench::spectre::make_spectre_layer_parameters(config, seed, device);
  const int bins = config.n_fft / 2 + 1;
  parameters.gate.output_weight = random_array({config.head_count, config.gate_hidden_width, 2 * bins}, seed + 10, 0.5f, device);
  parameters.gate.output_bias = random_array({config.head_count, 2 * bins}, seed + 11, 0.5f, device);
  parameters.gate.modrelu_bias = random_array({config.head_count, bins}, seed + 12, 0.05f, device);
  return parameters;
}

// Decodes every position of `input` (B, n, d_model) and returns the outputs stacked as (B, n, d_model).
mx::array decode_sequence(const mixbench::spectre::SpectreLayerConfig& config, const mixbench::spectre::SpectreLayerParameters& parameters,
                          const mx::array& input, const mx::Device& device) {
  mixbench::spectre::CausalDecodeState state(config, parameters, input.shape(0), device);
  std::vector<mx::array> rows;
  for (int position = 0; position < input.shape(1); ++position) {
    const mx::array token = mx::reshape(mx::slice(input, {0, position, 0}, {input.shape(0), position + 1, input.shape(2)}, device),
                                        {input.shape(0), input.shape(2)}, device);
    rows.push_back(mx::expand_dims(state.step(token), 1, device));
  }
  return mx::concatenate(rows, 1, device);
}

void expect_decode_matches_forward(const mixbench::spectre::SpectreLayerConfig& config, const mixbench::spectre::SpectreLayerParameters& parameters,
                                   int sequence_length, unsigned seed, const mx::Device& device) {
  const mx::array input = random_array({kBatchSize, sequence_length, config.d_model}, seed, 1.0f, device);
  const mx::array forward = mixbench::spectre::spectre_layer_forward(config, parameters, input, device);
  const mx::array decoded = decode_sequence(config, parameters, input, device);
  ASSERT_EQ(decoded.shape(), forward.shape());
  EXPECT_TRUE(support::is_close(support::to_host_floats(decoded), support::widen_to_double(support::to_host_floats(forward)),
                                kAtol, kRtol))
      << "sequence_length=" << sequence_length << " n_fft=" << config.n_fft;
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(CausalDecode);

TEST_P(CausalDecode, should_match_the_training_forward_at_every_position_around_each_boundary) {
  const mixbench::spectre::SpectreLayerParameters parameters = randomized_layer(standard_config(), 1, GetParam());
  for (const int sequence_length : {1, 15, 16, 17, 64}) {  // 1, chunk - 1, chunk, chunk + 1, n_fft
    expect_decode_matches_forward(standard_config(), parameters, sequence_length, 100 + sequence_length, GetParam());
  }
}

TEST_P(CausalDecode, should_continue_correctly_past_n_fft_through_ring_wrap_around) {
  const mixbench::spectre::SpectreLayerParameters parameters = randomized_layer(standard_config(), 2, GetParam());
  expect_decode_matches_forward(standard_config(), parameters, 150, 200, GetParam());  // wraps the 64-slot ring twice
}

TEST_P(CausalDecode, should_survive_many_wraps_of_a_tiny_ring) {
  const mixbench::spectre::SpectreLayerConfig tiny = config_with(4, 1, 2, 2);  // ring of 2 slots, a chunk boundary at every token
  const mixbench::spectre::SpectreLayerParameters parameters = randomized_layer(tiny, 3, GetParam());
  expect_decode_matches_forward(tiny, parameters, 9, 300, GetParam());
}

TEST_P(CausalDecode, should_match_when_the_gate_was_initialized_from_the_empty_prefix) {
  mixbench::spectre::SpectreLayerParameters parameters = randomized_layer(standard_config(), 4, GetParam());
  parameters.gate = mixbench::spectre::initialize_gate_from_empty_prefix(parameters.gate, 4, GetParam());
  expect_decode_matches_forward(standard_config(), parameters, 70, 400, GetParam());
}

TEST_P(CausalDecode, should_match_for_a_single_head) {
  const mixbench::spectre::SpectreLayerConfig single_head = config_with(8, 1, 16, 4);
  expect_decode_matches_forward(single_head, randomized_layer(single_head, 5, GetParam()), 40, 500, GetParam());
}

TEST_P(CausalDecode, should_decode_each_batch_row_independently) {
  const mixbench::spectre::SpectreLayerParameters parameters = randomized_layer(standard_config(), 6, GetParam());
  const mx::array batched_input = random_array({kBatchSize, 40, 32}, 600, 1.0f, GetParam());
  const std::vector<float> batched = support::to_host_floats(decode_sequence(standard_config(), parameters, batched_input, GetParam()));
  for (int batch_index = 0; batch_index < kBatchSize; ++batch_index) {
    const mx::array single_input = mx::slice(batched_input, {batch_index, 0, 0}, {batch_index + 1, 40, 32}, GetParam());
    const std::vector<float> single = support::to_host_floats(decode_sequence(standard_config(), parameters, single_input, GetParam()));
    const std::vector<float> batched_row(batched.begin() + static_cast<std::ptrdiff_t>(batch_index) * 40 * 32,
                                         batched.begin() + static_cast<std::ptrdiff_t>(batch_index + 1) * 40 * 32);
    EXPECT_TRUE(support::is_close(single, support::widen_to_double(batched_row), 1e-5, 1e-5)) << "batch row " << batch_index;
  }
}

TEST_P(CausalDecode, should_count_the_tokens_it_has_seen) {
  const mixbench::spectre::SpectreLayerParameters parameters = randomized_layer(standard_config(), 7, GetParam());
  mixbench::spectre::CausalDecodeState state(standard_config(), parameters, 1, GetParam());
  EXPECT_EQ(state.tokens_seen(), 0);
  state.step(random_array({1, 32}, 700, 1.0f, GetParam()));
  state.step(random_array({1, 32}, 701, 1.0f, GetParam()));
  EXPECT_EQ(state.tokens_seen(), 2);
}

TEST_P(CausalDecode, should_not_let_a_later_token_change_an_earlier_output) {
  // Decoding is causal by construction; this guards the ring bookkeeping (a stale slot would leak backwards in time).
  const mixbench::spectre::SpectreLayerParameters parameters = randomized_layer(standard_config(), 8, GetParam());
  const mx::array input = random_array({1, 50, 32}, 800, 1.0f, GetParam());
  const std::vector<float> full = support::to_host_floats(decode_sequence(standard_config(), parameters, input, GetParam()));
  const mx::array prefix = mx::slice(input, {0, 0, 0}, {1, 30, 32}, GetParam());
  const std::vector<float> from_prefix = support::to_host_floats(decode_sequence(standard_config(), parameters, prefix, GetParam()));
  for (std::size_t index = 0; index < from_prefix.size(); ++index) EXPECT_EQ(from_prefix[index], full[index]) << index;
}

TEST_P(CausalDecode, should_reject_the_legacy_layout) {
  const mixbench::spectre::SpectreLayerConfig legacy{32, 4, 64, 16, 0, mixbench::spectre::GatePooling::WholeWindowLegacy};
  const mixbench::spectre::SpectreLayerParameters parameters = mixbench::spectre::make_spectre_layer_parameters(legacy, 9, GetParam());
  EXPECT_THROW(mixbench::spectre::CausalDecodeState(legacy, parameters, 1, GetParam()), std::invalid_argument);
}

TEST_P(CausalDecode, should_reject_parameters_that_do_not_match_the_config) {
  const mixbench::spectre::SpectreLayerParameters parameters = mixbench::spectre::make_spectre_layer_parameters(standard_config(), 10, GetParam());
  EXPECT_THROW(mixbench::spectre::CausalDecodeState(config_with(32, 2, 64, 4), parameters, 1, GetParam()), std::invalid_argument);
}

TEST_P(CausalDecode, should_reject_a_gate_built_for_another_n_fft) {
  // Same widths, but the gate emits the bins of n_fft 32 into a layer configured for 64.
  const mixbench::spectre::SpectreLayerParameters other_n_fft =
      mixbench::spectre::make_spectre_layer_parameters(config_with(32, 4, 32, 4), 13, GetParam());
  EXPECT_THROW(mixbench::spectre::CausalDecodeState(standard_config(), other_n_fft, 1, GetParam()), std::invalid_argument);
}

TEST_P(CausalDecode, should_reject_a_non_positive_batch_size) {
  const mixbench::spectre::SpectreLayerParameters parameters = mixbench::spectre::make_spectre_layer_parameters(standard_config(), 11, GetParam());
  EXPECT_THROW(mixbench::spectre::CausalDecodeState(standard_config(), parameters, 0, GetParam()), std::invalid_argument);
  EXPECT_THROW(mixbench::spectre::CausalDecodeState(standard_config(), parameters, -1, GetParam()), std::invalid_argument);
}

TEST_P(CausalDecode, should_reject_tokens_of_the_wrong_shape_or_dtype) {
  const mixbench::spectre::SpectreLayerParameters parameters = mixbench::spectre::make_spectre_layer_parameters(standard_config(), 12, GetParam());
  mixbench::spectre::CausalDecodeState state(standard_config(), parameters, 2, GetParam());
  EXPECT_THROW(state.step(mx::zeros({2, 33}, mx::float32, GetParam())), std::invalid_argument);   // wrong width
  EXPECT_THROW(state.step(mx::zeros({1, 32}, mx::float32, GetParam())), std::invalid_argument);   // wrong batch
  EXPECT_THROW(state.step(mx::zeros({2, 1, 32}, mx::float32, GetParam())), std::invalid_argument);  // wrong rank
  EXPECT_THROW(state.step(mx::zeros({2, 32}, mx::float16, GetParam())), std::invalid_argument);   // wrong dtype
  EXPECT_EQ(state.tokens_seen(), 0);  // a rejected token must not advance the state
}
