#include <gtest/gtest.h>

#include <string>

#include "mlx_test_support.hpp"
#include "spectre/chunk0_initialization.hpp"
#include "spectre/transplant.hpp"
#include "spectre/v1_spectral_gate.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = spectre::testing;

namespace {

class TransplantTest : public support::DeviceTest {};

spectre::SpectreLayerConfig causal_layer_config(const support::TinyGpt2Shape& shape) {
  spectre::SpectreLayerConfig layer_config;
  layer_config.d_model = shape.d_model;
  layer_config.head_count = shape.head_count;
  layer_config.n_fft = 8;
  layer_config.gate_hidden_width = 4;
  layer_config.causal_chunk_count = 2;
  layer_config.gate_pooling = spectre::GatePooling::CausalPrefixMean;
  return layer_config;
}

}  // namespace

TEST_P(TransplantTest, should_copy_query_value_and_output_columns_and_an_all_pass_gate) {
  const support::TinyGpt2Shape shape;
  const spectre::NamedParameters hugging_face = support::make_tiny_hugging_face_weights(shape, 3, GetParam());
  const spectre::ImportedGpt2 transplanted =
      spectre::transplant_spectre_mixers(hugging_face, shape.head_count, causal_layer_config(shape), false, GetParam());
  const int d_model = shape.d_model;
  const mx::array& query_key_value = hugging_face.at("h.0.attn.c_attn.weight");
  const mx::array& query_key_value_bias = hugging_face.at("h.0.attn.c_attn.bias");
  const mx::array query_weight = mx::slice(query_key_value, {0, 0}, {d_model, d_model}, GetParam());
  const mx::array value_weight =
      mx::slice(query_key_value, {0, 2 * d_model}, {d_model, 3 * d_model}, GetParam());
  EXPECT_EQ(support::to_host_floats(transplanted.parameters.at("blocks.0.mixer.query_weight")),
            support::to_host_floats(query_weight));
  EXPECT_EQ(support::to_host_floats(transplanted.parameters.at("blocks.0.mixer.value_weight")),
            support::to_host_floats(value_weight));
  EXPECT_EQ(support::to_host_floats(transplanted.parameters.at("blocks.0.mixer.query_bias")),
            support::to_host_floats(mx::slice(query_key_value_bias, {0}, {d_model}, GetParam())));
  EXPECT_EQ(support::to_host_floats(transplanted.parameters.at("blocks.0.mixer.value_bias")),
            support::to_host_floats(mx::slice(query_key_value_bias, {2 * d_model}, {3 * d_model}, GetParam())));
  EXPECT_EQ(support::to_host_floats(transplanted.parameters.at("blocks.0.mixer.output_weight")),
            support::to_host_floats(hugging_face.at("h.0.attn.c_proj.weight")));
  EXPECT_EQ(support::to_host_floats(transplanted.parameters.at("blocks.0.mixer.output_bias")),
            support::to_host_floats(hugging_face.at("h.0.attn.c_proj.bias")));
  EXPECT_EQ(transplanted.parameters.find("blocks.0.mixer.qkv_weight"), transplanted.parameters.end());

  const std::vector<float> gate_weight =
      support::to_host_floats(transplanted.parameters.at("blocks.0.mixer.gate.output_weight"));
  for (const float weight : gate_weight) {
    EXPECT_EQ(weight, 0.0f);
  }
  const std::vector<float> gate_bias =
      support::to_host_floats(transplanted.parameters.at("blocks.0.mixer.gate.output_bias"));
  ASSERT_FALSE(gate_bias.empty());
  for (std::size_t slot = 0; slot < gate_bias.size(); ++slot) {
    EXPECT_EQ(gate_bias[slot], slot % 2 == 0 ? 1.0f : 0.0f) << "slot " << slot;
  }
}

TEST_P(TransplantTest, should_keep_the_all_pass_bias_when_chunk0_runs_on_a_zero_output_weight) {
  const support::TinyGpt2Shape shape;
  const spectre::NamedParameters hugging_face = support::make_tiny_hugging_face_weights(shape, 5, GetParam());
  const spectre::ImportedGpt2 transplanted =
      spectre::transplant_spectre_mixers(hugging_face, shape.head_count, causal_layer_config(shape), true, GetParam());
  const std::vector<float> gate_bias =
      support::to_host_floats(transplanted.parameters.at("blocks.0.mixer.gate.output_bias"));
  for (std::size_t slot = 0; slot < gate_bias.size(); ++slot) {
    EXPECT_EQ(gate_bias[slot], slot % 2 == 0 ? 1.0f : 0.0f) << "slot " << slot;
  }
}

TEST_P(TransplantTest, should_move_the_bias_and_zero_the_weight_when_chunk0_sees_a_nonzero_weight) {
  spectre::SpectralGateParameters gate = spectre::make_all_pass_gate_parameters(2, 4, 4, 8, 9, GetParam());
  gate.output_weight = mx::full(gate.output_weight.shape(), 0.5f, mx::float32, GetParam());
  const std::vector<float> bias_before = support::to_host_floats(gate.output_bias);
  const spectre::SpectralGateParameters initialized =
      spectre::initialize_gate_from_empty_prefix(gate, 2, GetParam());
  for (const float weight : support::to_host_floats(initialized.output_weight)) {
    EXPECT_EQ(weight, 0.0f);
  }
  const std::vector<float> bias_after = support::to_host_floats(initialized.output_bias);
  ASSERT_EQ(bias_after.size(), bias_before.size());
  bool bias_moved = false;
  for (std::size_t slot = 0; slot < bias_after.size(); ++slot) {
    bias_moved = bias_moved || bias_after[slot] != bias_before[slot];
  }
  EXPECT_TRUE(bias_moved);
}

TEST_P(TransplantTest, should_reject_chunk0_on_a_legacy_gate_and_a_head_count_that_does_not_match) {
  const support::TinyGpt2Shape shape;
  const spectre::NamedParameters hugging_face = support::make_tiny_hugging_face_weights(shape, 4, GetParam());
  spectre::SpectreLayerConfig legacy = causal_layer_config(shape);
  legacy.gate_pooling = spectre::GatePooling::WholeWindowLegacy;
  legacy.causal_chunk_count = 0;
  try {
    spectre::transplant_spectre_mixers(hugging_face, shape.head_count, legacy, true, GetParam());
    FAIL() << "a legacy gate has no second chunk to initialize";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("causal_chunk_count"), std::string::npos);
  }
  spectre::SpectreLayerConfig mismatched = causal_layer_config(shape);
  mismatched.head_count = shape.head_count * 2;
  EXPECT_THROW(spectre::transplant_spectre_mixers(hugging_face, shape.head_count, mismatched, false, GetParam()),
               std::invalid_argument);
}

SPECTRE_INSTANTIATE_DEVICE_TESTS(TransplantTest);
