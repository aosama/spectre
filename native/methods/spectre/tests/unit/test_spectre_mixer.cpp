#include <gtest/gtest.h>

#include <string>

#include "mixbench/gpt2_model.hpp"
#include "mixbench/spectre/chunk0_initialization.hpp"
#include "mixbench/spectre/spectre_mixer.hpp"
#include "mixbench/spectre/v1_spectral_gate.hpp"
#include "mixbench/transplant.hpp"
#include "mlx_test_support.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class SpectreMixerTest : public support::DeviceTest {};

mixbench::spectre::SpectreLayerConfig causal_layer_config(const support::TinyGpt2Shape& shape) {
  mixbench::spectre::SpectreLayerConfig layer_config;
  layer_config.d_model = shape.d_model;
  layer_config.head_count = shape.head_count;
  layer_config.n_fft = 8;
  layer_config.gate_hidden_width = 4;
  layer_config.causal_chunk_count = 2;
  layer_config.gate_pooling = mixbench::spectre::GatePooling::CausalPrefixMean;
  return layer_config;
}

mixbench::ImportedGpt2 transplant_with_spectre(const mixbench::NamedParameters& hugging_face, int head_count,
                                               const mixbench::spectre::SpectreLayerConfig& layer_config,
                                               bool chunk0_initialization, const mx::Device& device) {
  const mixbench::spectre::SpectreMixer mixer(mixbench::spectre::SpectreMethodSettings{layer_config, chunk0_initialization});
  return mixbench::transplant_mixers(hugging_face, head_count, mixer, device);
}

const char* const kSpectreSection = R"(d_model: 8
head_count: 2
n_fft: 8
gate_hidden_width: 4
causal_chunk_count: 2
)";

}  // namespace

TEST_P(SpectreMixerTest, should_copy_query_value_and_output_columns_and_an_all_pass_gate) {
  const support::TinyGpt2Shape shape;
  const mixbench::NamedParameters hugging_face = support::make_tiny_hugging_face_weights(shape, 3, GetParam());
  const mixbench::ImportedGpt2 transplanted =
      transplant_with_spectre(hugging_face, shape.head_count, causal_layer_config(shape), false, GetParam());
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

TEST_P(SpectreMixerTest, should_keep_the_all_pass_bias_when_chunk0_runs_on_a_zero_output_weight) {
  const support::TinyGpt2Shape shape;
  const mixbench::NamedParameters hugging_face = support::make_tiny_hugging_face_weights(shape, 5, GetParam());
  const mixbench::ImportedGpt2 transplanted =
      transplant_with_spectre(hugging_face, shape.head_count, causal_layer_config(shape), true, GetParam());
  const std::vector<float> gate_bias =
      support::to_host_floats(transplanted.parameters.at("blocks.0.mixer.gate.output_bias"));
  for (std::size_t slot = 0; slot < gate_bias.size(); ++slot) {
    EXPECT_EQ(gate_bias[slot], slot % 2 == 0 ? 1.0f : 0.0f) << "slot " << slot;
  }
}

TEST_P(SpectreMixerTest, should_move_the_bias_and_zero_the_weight_when_chunk0_sees_a_nonzero_weight) {
  mixbench::spectre::SpectralGateParameters gate = mixbench::spectre::make_all_pass_gate_parameters(2, 4, 4, 8, 9, GetParam());
  gate.output_weight = mx::full(gate.output_weight.shape(), 0.5f, mx::float32, GetParam());
  const std::vector<float> bias_before = support::to_host_floats(gate.output_bias);
  const mixbench::spectre::SpectralGateParameters initialized =
      mixbench::spectre::initialize_gate_from_empty_prefix(gate, 2, GetParam());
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

TEST_P(SpectreMixerTest, should_reject_chunk0_on_a_legacy_gate_and_a_head_count_that_does_not_match) {
  const support::TinyGpt2Shape shape;
  const mixbench::NamedParameters hugging_face = support::make_tiny_hugging_face_weights(shape, 4, GetParam());
  mixbench::spectre::SpectreLayerConfig legacy = causal_layer_config(shape);
  legacy.gate_pooling = mixbench::spectre::GatePooling::WholeWindowLegacy;
  legacy.causal_chunk_count = 0;
  try {
    transplant_with_spectre(hugging_face, shape.head_count, legacy, true, GetParam());
    FAIL() << "a legacy gate has no second chunk to initialize";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("causal_chunk_count"), std::string::npos);
  }
  mixbench::spectre::SpectreLayerConfig mismatched = causal_layer_config(shape);
  mismatched.head_count = shape.head_count * 2;
  EXPECT_THROW(transplant_with_spectre(hugging_face, shape.head_count, mismatched, false, GetParam()),
               std::invalid_argument);
}

MIXBENCH_INSTANTIATE_DEVICE_TESTS(SpectreMixerTest);

TEST_P(SpectreMixerTest, should_claim_causality_only_for_the_causal_gate) {
  const support::TinyGpt2Shape shape;
  const mixbench::spectre::SpectreMixer causal(mixbench::spectre::SpectreMethodSettings{causal_layer_config(shape), false});
  mixbench::spectre::SpectreLayerConfig legacy = causal_layer_config(shape);
  legacy.gate_pooling = mixbench::spectre::GatePooling::WholeWindowLegacy;
  legacy.causal_chunk_count = 0;
  const mixbench::spectre::SpectreMixer whole_window(mixbench::spectre::SpectreMethodSettings{legacy, false});
  EXPECT_TRUE(causal.claims_causality());
  EXPECT_FALSE(whole_window.claims_causality());
  EXPECT_EQ(causal.name(), "spectre");
  EXPECT_FALSE(causal.supports_attention_dropout());
}

TEST_P(SpectreMixerTest, should_reject_attention_dropout_in_the_gpt2_forward) {
  const support::TinyGpt2Shape shape;
  const auto mixer = std::make_shared<mixbench::spectre::SpectreMixer>(
      mixbench::spectre::SpectreMethodSettings{causal_layer_config(shape), false});
  const mixbench::ImportedGpt2 transplanted = mixbench::transplant_mixers(
      support::make_tiny_hugging_face_weights(shape, 6, GetParam()), shape.head_count, *mixer, GetParam());
  mixbench::Gpt2ForwardOptions options;
  options.attention_dropout_probability = 0.1f;
  options.is_training = true;
  const mixbench::Gpt2ModelSpec spec{transplanted.architecture, mixer};
  EXPECT_THROW(mixbench::gpt2_logits(spec, transplanted.parameters,
                                     support::tiny_token_batch(1, 4, shape.vocabulary_size, 2, GetParam()), options,
                                     GetParam()),
               std::invalid_argument);
}

TEST_P(SpectreMixerTest, should_build_from_its_methods_section_and_read_chunk0) {
  const auto plain = mixbench::spectre::make_spectre_mixer({{"spectre", kSpectreSection}});
  EXPECT_EQ(plain->name(), "spectre");
  const auto r11 = mixbench::spectre::make_spectre_mixer(
      {{"spectre", std::string(kSpectreSection) + "chunk0_initialization: true\n"}});
  EXPECT_TRUE(dynamic_cast<const mixbench::spectre::SpectreMixer&>(*r11).settings().chunk0_initialization);
}

TEST_P(SpectreMixerTest, should_reject_a_missing_section_an_unknown_key_and_a_bad_chunk0_value) {
  EXPECT_THROW(mixbench::spectre::make_spectre_mixer({}), std::invalid_argument);
  EXPECT_THROW(mixbench::spectre::make_spectre_mixer({{"spectre", std::string(kSpectreSection) + "extra: 1\n"}}),
               std::invalid_argument);
  EXPECT_THROW(mixbench::spectre::make_spectre_mixer(
                   {{"spectre", std::string(kSpectreSection) + "chunk0_initialization: sometimes\n"}}),
               std::invalid_argument);
}
