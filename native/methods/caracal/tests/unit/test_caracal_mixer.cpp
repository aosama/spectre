#include "mixbench/caracal/caracal_mixer.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "mixbench/caracal/caracal_layer.hpp"
#include "mixbench/gpt2_model.hpp"
#include "mixbench/transplant.hpp"
#include "mlx_test_support.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace caracal = mixbench::caracal;
namespace support = mixbench::testing;

namespace {

class CaracalMixerTest : public support::DeviceTest {};

caracal::CaracalMixer tiny_mixer(const support::TinyGpt2Shape& shape) {
  caracal::CaracalLayerConfig layer_config;
  layer_config.d_model = shape.d_model;
  layer_config.head_count = shape.head_count;
  return caracal::CaracalMixer(layer_config);
}

std::vector<float> slice_floats(const mx::array& source, const mx::Shape& start, const mx::Shape& stop) {
  return support::to_host_floats(mx::slice(source, start, stop));
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(CaracalMixerTest);

TEST_P(CaracalMixerTest, should_copy_the_value_and_output_tensors_exactly_and_drop_query_and_key) {
  const support::TinyGpt2Shape shape;
  const mixbench::NamedParameters hugging_face = support::make_tiny_hugging_face_weights(shape, 3, GetParam());
  const mixbench::ImportedGpt2 transplanted =
      mixbench::transplant_mixers(hugging_face, shape.head_count, tiny_mixer(shape), GetParam());
  const int d_model = shape.d_model;
  const mx::array& query_key_value = hugging_face.at("h.0.attn.c_attn.weight");
  const mx::array& query_key_value_bias = hugging_face.at("h.0.attn.c_attn.bias");
  EXPECT_EQ(support::to_host_floats(transplanted.parameters.at("blocks.0.mixer.value_weight")),
            slice_floats(query_key_value, {0, 2 * d_model}, {d_model, 3 * d_model}));
  EXPECT_EQ(support::to_host_floats(transplanted.parameters.at("blocks.0.mixer.value_bias")),
            slice_floats(query_key_value_bias, {2 * d_model}, {3 * d_model}));
  EXPECT_EQ(support::to_host_floats(transplanted.parameters.at("blocks.0.mixer.output_weight")),
            support::to_host_floats(hugging_face.at("h.0.attn.c_proj.weight")));
  EXPECT_EQ(support::to_host_floats(transplanted.parameters.at("blocks.0.mixer.output_bias")),
            support::to_host_floats(hugging_face.at("h.0.attn.c_proj.bias")));
  EXPECT_EQ(transplanted.parameters.find("blocks.0.mixer.qkv_weight"), transplanted.parameters.end());
  EXPECT_EQ(transplanted.parameters.find("blocks.0.mixer.qkv_bias"), transplanted.parameters.end());
}

TEST_P(CaracalMixerTest, should_start_the_new_tensors_as_identity_tap_unit_norm_and_a_small_nonzero_gate) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 transplanted = mixbench::transplant_mixers(
      support::make_tiny_hugging_face_weights(shape, 4, GetParam()), shape.head_count, tiny_mixer(shape), GetParam());
  const std::vector<float> taps = support::to_host_floats(transplanted.parameters.at("blocks.0.mixer.pre_convolution_weight"));
  ASSERT_EQ(taps.size(), static_cast<std::size_t>(shape.d_model) * 3);
  for (int channel = 0; channel < shape.d_model; ++channel) {
    EXPECT_EQ(taps[channel * 3 + 0], 0.0f);
    EXPECT_EQ(taps[channel * 3 + 1], 0.0f);
    EXPECT_EQ(taps[channel * 3 + 2], 1.0f);
  }
  for (const float weight : support::to_host_floats(transplanted.parameters.at("blocks.0.mixer.inner_norm_weight"))) {
    EXPECT_EQ(weight, 1.0f);
  }
  const std::vector<float> gate_blocks = support::to_host_floats(transplanted.parameters.at("blocks.0.mixer.gate_output_weight"));
  const float largest_gate_weight = *std::max_element(gate_blocks.begin(), gate_blocks.end());
  EXPECT_GT(largest_gate_weight, 0.0f);
  EXPECT_LT(largest_gate_weight, 0.2f);
}

TEST_P(CaracalMixerTest, should_give_every_layer_its_own_fresh_gate_so_layers_do_not_start_identical) {
  support::TinyGpt2Shape shape;
  shape.layer_count = 2;
  const mixbench::ImportedGpt2 transplanted = mixbench::transplant_mixers(
      support::make_tiny_hugging_face_weights(shape, 5, GetParam()), shape.head_count, tiny_mixer(shape), GetParam());
  EXPECT_NE(support::to_host_floats(transplanted.parameters.at("blocks.0.mixer.gate_input_weight")),
            support::to_host_floats(transplanted.parameters.at("blocks.1.mixer.gate_input_weight")));
}

TEST_P(CaracalMixerTest, should_run_a_whole_tiny_gpt2_and_stay_causal_end_to_end) {
  const support::TinyGpt2Shape shape;
  const std::shared_ptr<const mixbench::TokenMixer> mixer = std::make_shared<caracal::CaracalMixer>(tiny_mixer(shape));
  const mixbench::ImportedGpt2 transplanted = mixbench::transplant_mixers(
      support::make_tiny_hugging_face_weights(shape, 6, GetParam()), shape.head_count, *mixer, GetParam());
  const mixbench::Gpt2ModelSpec spec{transplanted.architecture, mixer};
  const mx::array token_ids = support::tiny_token_batch(1, 8, shape.vocabulary_size, 9, GetParam());
  const std::vector<float> baseline_logits =
      support::to_host_floats(mixbench::gpt2_logits(spec, transplanted.parameters, token_ids, {}, GetParam()));
  for (const float logit : baseline_logits) ASSERT_TRUE(std::isfinite(logit));

  std::vector<int> changed_ids(8);
  const std::vector<float> original_ids = support::to_host_floats(mx::astype(token_ids, mx::float32));
  for (int position = 0; position < 8; ++position) changed_ids[position] = static_cast<int>(original_ids[position]);
  changed_ids[6] = (changed_ids[6] + 1) % shape.vocabulary_size;
  const mx::array changed_tokens = mx::copy(mx::array(changed_ids.begin(), {1, 8}, mx::int32), GetParam());
  const std::vector<float> changed_logits =
      support::to_host_floats(mixbench::gpt2_logits(spec, transplanted.parameters, changed_tokens, {}, GetParam()));
  // Logits at positions before the changed token must not move; the changed one must.
  for (int position = 0; position < 6; ++position) {
    for (int token = 0; token < shape.vocabulary_size; ++token) {
      const std::size_t entry = static_cast<std::size_t>(position) * shape.vocabulary_size + token;
      EXPECT_NEAR(baseline_logits[entry], changed_logits[entry], 1e-4) << "position " << position;
    }
  }
  double moved = 0.0;
  for (int token = 0; token < shape.vocabulary_size; ++token) {
    const std::size_t entry = static_cast<std::size_t>(6) * shape.vocabulary_size + token;
    moved = std::max(moved, static_cast<double>(std::abs(baseline_logits[entry] - changed_logits[entry])));
  }
  EXPECT_GT(moved, 1e-4);
}

TEST_P(CaracalMixerTest, should_apply_no_dropout_in_eval_and_report_its_properties) {
  const support::TinyGpt2Shape shape;
  const caracal::CaracalMixer mixer = tiny_mixer(shape);
  EXPECT_EQ(mixer.name(), "caracal");
  EXPECT_TRUE(mixer.claims_causality());
  EXPECT_FALSE(mixer.supports_attention_dropout());
  const mixbench::ImportedGpt2 transplanted = mixbench::transplant_mixers(
      support::make_tiny_hugging_face_weights(shape, 7, GetParam()), shape.head_count, mixer, GetParam());
  const mx::array hidden_states = support::to_device_array(support::random_float_values(2 * 5 * shape.d_model, 8), {2, 5, shape.d_model}, GetParam());
  mixbench::Gpt2ForwardOptions eval_options;
  eval_options.residual_dropout_probability = 0.5f;  // set, but is_training is false
  const mx::array mixed = mixer.mix(transplanted.parameters, 0, transplanted.architecture, hidden_states, eval_options, GetParam());
  const caracal::CaracalLayerParameters layer_parameters = caracal::caracal_layer_parameters_from_named(
      transplanted.parameters, "blocks.0.mixer.", mixer.section_settings());
  EXPECT_EQ(support::to_host_floats(mixed), support::to_host_floats(caracal::caracal_layer_forward(
                                                mixer.section_settings(), layer_parameters, hidden_states, GetParam())));
}

TEST_P(CaracalMixerTest, should_reject_a_config_that_does_not_match_the_gpt2_weights) {
  const support::TinyGpt2Shape shape;
  const mixbench::NamedParameters hugging_face = support::make_tiny_hugging_face_weights(shape, 8, GetParam());
  caracal::CaracalLayerConfig wrong_width;
  wrong_width.d_model = 16;
  wrong_width.head_count = 2;
  EXPECT_THROW(mixbench::transplant_mixers(hugging_face, shape.head_count, caracal::CaracalMixer(wrong_width), GetParam()),
               std::invalid_argument);
  caracal::CaracalLayerConfig wrong_heads;
  wrong_heads.d_model = shape.d_model;
  wrong_heads.head_count = 4;
  EXPECT_THROW(mixbench::transplant_mixers(hugging_face, shape.head_count, caracal::CaracalMixer(wrong_heads), GetParam()),
               std::invalid_argument);
  caracal::CaracalLayerConfig invalid;
  invalid.gate_init_stddev = -1.0f;
  EXPECT_THROW(caracal::CaracalMixer{invalid}, std::invalid_argument);
}

TEST_P(CaracalMixerTest, should_build_from_the_methods_section_and_refuse_a_missing_one) {
  EXPECT_EQ(caracal::make_caracal_mixer({{"caracal", "d_model: 8\nhead_count: 2\n"}})->name(), "caracal");
  EXPECT_EQ(caracal::make_caracal_mixer({{"caracal", "{}"}})->name(), "caracal");
  EXPECT_THROW(caracal::make_caracal_mixer({}), std::invalid_argument);
  EXPECT_THROW(caracal::make_caracal_mixer({{"caracal", "d_model: 0\n"}}), std::invalid_argument);
}

TEST_P(CaracalMixerTest, should_take_d_model_and_head_count_from_the_weights_when_the_section_omits_them) {
  const support::TinyGpt2Shape shape;
  const caracal::CaracalMixer derived_mixer(caracal::parse_caracal_method_section("{}"));
  const caracal::CaracalMixer explicit_mixer = tiny_mixer(shape);
  const mixbench::NamedParameters hugging_face = support::make_tiny_hugging_face_weights(shape, 9, GetParam());
  const mixbench::ImportedGpt2 derived = mixbench::transplant_mixers(hugging_face, shape.head_count, derived_mixer, GetParam());
  const mixbench::ImportedGpt2 stated = mixbench::transplant_mixers(hugging_face, shape.head_count, explicit_mixer, GetParam());
  const mx::array hidden_states =
      support::to_device_array(support::random_float_values(4 * shape.d_model, 10), {1, 4, shape.d_model}, GetParam());
  EXPECT_EQ(support::to_host_floats(derived_mixer.mix(derived.parameters, 0, derived.architecture, hidden_states, {}, GetParam())),
            support::to_host_floats(explicit_mixer.mix(stated.parameters, 0, stated.architecture, hidden_states, {}, GetParam())));
}
