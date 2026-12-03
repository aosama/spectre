#include "mixbench/hedgehog_linear_attention/hedgehog_mixer.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <string>

#include "mixbench/gpt2_model.hpp"
#include "mixbench/hedgehog_linear_attention/hedgehog_head_parameters.hpp"
#include "mixbench/mixer_registry.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "mixbench/transplant.hpp"
#include "mlx_test_support.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace hedgehog = mixbench::hedgehog_linear_attention;

namespace {

class HedgehogMixerTest : public support::DeviceTest {};

hedgehog::HedgehogSettings settings_with_window(int window_size) {
  hedgehog::HedgehogSettings settings;
  settings.window_size = window_size;
  return settings;
}

mixbench::ImportedGpt2 transplant_hedgehog(const support::TinyGpt2Shape& shape, int window_size, const mx::Device& device,
                                           hedgehog::FeatureMapInitialization initialization =
                                               hedgehog::FeatureMapInitialization::Kaiming) {
  hedgehog::HedgehogSettings settings = settings_with_window(window_size);
  settings.feature_map_initialization = initialization;
  const hedgehog::HedgehogMixer mixer(settings);
  return mixbench::transplant_mixers(support::make_tiny_hugging_face_weights(shape, 4, device), shape.head_count, mixer,
                                     device);
}

mx::array random_hidden(int token_count, int d_model, unsigned seed, const mx::Device& device) {
  return support::to_device_array(support::random_float_values(2 * token_count * d_model, seed), {2, token_count, d_model},
                                  device);
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(HedgehogMixerTest);

TEST_P(HedgehogMixerTest, should_describe_itself_as_a_causal_mixer_without_attention_weights) {
  const hedgehog::HedgehogMixer mixer(settings_with_window(64));
  EXPECT_EQ(mixer.name(), "hedgehog");
  EXPECT_FALSE(mixer.supports_attention_dropout());
  EXPECT_TRUE(mixer.claims_causality());
}

TEST_P(HedgehogMixerTest, should_keep_the_pretrained_projections_and_add_maps_and_a_gate_at_its_initial_value) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported = transplant_hedgehog(shape, 4, GetParam());
  const mixbench::NamedParameters softmax_import = mixbench::transplant_mixers(
      support::make_tiny_hugging_face_weights(shape, 4, GetParam()), shape.head_count,
      mixbench::softmax_attention::SoftmaxAttentionMixer(), GetParam()).parameters;
  for (const char* pretrained_tensor_leaf : {"qkv_weight", "qkv_bias", "output_weight", "output_bias"}) {
    const std::string name = std::string("blocks.0.mixer.") + pretrained_tensor_leaf;
    EXPECT_EQ(support::to_host_floats(imported.parameters.at(name)), support::to_host_floats(softmax_import.at(name))) << pretrained_tensor_leaf;
  }
  EXPECT_EQ(imported.parameters.at("blocks.0.mixer.query_feature_map_weight").shape(), (mx::Shape{2, 4, 4}));
  EXPECT_EQ(imported.parameters.at("blocks.0.mixer.key_feature_map_weight").shape(), (mx::Shape{2, 4, 4}));
  const std::vector<float> gate_logits = support::to_host_floats(imported.parameters.at("blocks.0.mixer.window_gate_logit"));
  ASSERT_EQ(gate_logits.size(), 2U);
  for (const float logit : gate_logits) {
    EXPECT_NEAR(logit, -2.197f, 1e-3f);
    EXPECT_NEAR(1.0f / (1.0f + std::exp(-logit)), 0.1f, 1e-6f);
  }
  EXPECT_NE(support::to_host_floats(imported.parameters.at("blocks.0.mixer.query_feature_map_weight")),
            support::to_host_floats(imported.parameters.at("blocks.0.mixer.key_feature_map_weight")));
}

TEST_P(HedgehogMixerTest, should_equal_the_softmax_mixer_after_transplant_when_the_window_covers_the_sequence) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 hedgehog_import = transplant_hedgehog(shape, 64, GetParam());
  const mixbench::ImportedGpt2 softmax_import = mixbench::transplant_mixers(
      support::make_tiny_hugging_face_weights(shape, 4, GetParam()), shape.head_count,
      mixbench::softmax_attention::SoftmaxAttentionMixer(), GetParam());
  const mx::array hidden = random_hidden(7, shape.d_model, 9, GetParam());
  const mx::array hedgehog_mixed = hedgehog::HedgehogMixer(settings_with_window(64))
                                       .mix(hedgehog_import.parameters, 0, hedgehog_import.architecture, hidden, {}, GetParam());
  const mx::array softmax_mixed = mixbench::softmax_attention::SoftmaxAttentionMixer().mix(
      softmax_import.parameters, 0, softmax_import.architecture, hidden, {}, GetParam());
  EXPECT_TRUE(support::is_close(support::to_host_floats(hedgehog_mixed),
                                support::widen_to_double(support::to_host_floats(softmax_mixed)), 1e-4, 1e-4));
}

TEST_P(HedgehogMixerTest, should_equal_the_softmax_mixer_when_the_window_and_sinks_cover_the_sequence) {
  // w = 2 alone would put tokens 0..4 in the linear branch at the last query; 5 sinks pull them all back.
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported = transplant_hedgehog(shape, 2, GetParam());
  hedgehog::HedgehogSettings settings = settings_with_window(2);
  settings.sink_token_count = 5;
  const mx::array hidden = random_hidden(7, shape.d_model, 9, GetParam());
  const std::vector<float> with_sinks = support::to_host_floats(
      hedgehog::HedgehogMixer(settings).mix(imported.parameters, 0, imported.architecture, hidden, {}, GetParam()));
  const std::vector<float> exact = support::to_host_floats(mixbench::softmax_attention::SoftmaxAttentionMixer().mix(
      imported.parameters, 0, imported.architecture, hidden, {}, GetParam()));
  EXPECT_TRUE(support::is_close(with_sinks, support::widen_to_double(exact), 1e-4, 1e-4));
}

TEST_P(HedgehogMixerTest, should_reject_a_negative_sink_count) {
  hedgehog::HedgehogSettings settings = settings_with_window(4);
  settings.sink_token_count = -1;
  EXPECT_THROW(hedgehog::HedgehogMixer{settings}, std::invalid_argument);
}

TEST_P(HedgehogMixerTest, should_differ_from_softmax_once_the_sequence_outgrows_the_window) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported = transplant_hedgehog(shape, 2, GetParam());
  const mx::array hidden = random_hidden(8, shape.d_model, 9, GetParam());
  const std::vector<float> hybrid =
      support::to_host_floats(hedgehog::HedgehogMixer(settings_with_window(2)).mix(imported.parameters, 0, imported.architecture, hidden, {}, GetParam()));
  const std::vector<float> exact = support::to_host_floats(mixbench::softmax_attention::SoftmaxAttentionMixer().mix(
      imported.parameters, 0, imported.architecture, hidden, {}, GetParam()));
  EXPECT_FALSE(support::is_close(hybrid, support::widen_to_double(exact), 1e-3, 1e-3));
}

TEST_P(HedgehogMixerTest, should_apply_residual_dropout_only_when_training) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported = transplant_hedgehog(shape, 4, GetParam());
  const hedgehog::HedgehogMixer mixer(settings_with_window(4));
  const mx::array hidden = random_hidden(6, shape.d_model, 9, GetParam());
  mixbench::Gpt2ForwardOptions evaluating;
  evaluating.residual_dropout_probability = 0.5f;
  mixbench::Gpt2ForwardOptions training = evaluating;
  training.is_training = true;
  EXPECT_EQ(support::to_host_floats(mixer.mix(imported.parameters, 0, imported.architecture, hidden, {}, GetParam())),
            support::to_host_floats(mixer.mix(imported.parameters, 0, imported.architecture, hidden, evaluating, GetParam())));
  EXPECT_NE(support::to_host_floats(mixer.mix(imported.parameters, 0, imported.architecture, hidden, evaluating, GetParam())),
            support::to_host_floats(mixer.mix(imported.parameters, 0, imported.architecture, hidden, training, GetParam())));
}

TEST_P(HedgehogMixerTest, should_reject_non_zero_attention_dropout) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported = transplant_hedgehog(shape, 4, GetParam());
  mixbench::Gpt2ForwardOptions options;
  options.attention_dropout_probability = 0.1f;
  EXPECT_THROW(hedgehog::HedgehogMixer(settings_with_window(4))
                   .mix(imported.parameters, 0, imported.architecture, random_hidden(3, shape.d_model, 1, GetParam()), options, GetParam()),
               std::invalid_argument);
}

TEST_P(HedgehogMixerTest, should_reject_missing_or_misshapen_tensors) {
  const support::TinyGpt2Shape shape;
  const hedgehog::HedgehogMixer mixer(settings_with_window(4));
  mixbench::ImportedGpt2 imported = transplant_hedgehog(shape, 4, GetParam());
  const mx::array hidden = random_hidden(3, shape.d_model, 1, GetParam());
  for (const char* leaf : {"query_feature_map_weight", "key_feature_map_weight", "window_gate_logit", "qkv_weight"}) {
    mixbench::NamedParameters broken = imported.parameters;
    broken.erase(std::string("blocks.0.mixer.") + leaf);
    EXPECT_THROW(mixer.mix(broken, 0, imported.architecture, hidden, {}, GetParam()), std::invalid_argument) << leaf;
  }
  mixbench::NamedParameters misshapen = imported.parameters;
  misshapen.erase("blocks.0.mixer.query_feature_map_weight");
  misshapen.emplace("blocks.0.mixer.query_feature_map_weight", mx::ones({2, 4, 5}, mx::float32, GetParam()));
  EXPECT_THROW(mixer.mix(misshapen, 0, imported.architecture, hidden, {}, GetParam()), std::invalid_argument);
  mixbench::NamedParameters without_projections = imported.parameters;
  without_projections.erase("blocks.0.mixer.qkv_weight");
  EXPECT_THROW(mixer.transplant_block(without_projections, 0, imported.architecture, GetParam()), std::invalid_argument);
}

TEST_P(HedgehogMixerTest, should_start_with_identity_feature_maps_when_asked) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported =
      transplant_hedgehog(shape, 4, GetParam(), hedgehog::FeatureMapInitialization::Identity);
  const std::vector<float> weights = support::to_host_floats(imported.parameters.at("blocks.0.mixer.key_feature_map_weight"));
  EXPECT_EQ(weights[0], 1.0f);
  EXPECT_EQ(weights[1], 0.0f);
  EXPECT_EQ(weights[4 * 4], 1.0f);  // head 1 starts with its own identity
}

TEST(HedgehogMixerFactory, should_build_from_a_section_and_reject_a_missing_or_invalid_one) {
  const auto mixer = mixbench::make_token_mixer("hedgehog", {{"hedgehog", "window_size: 64\n"}});
  EXPECT_EQ(mixer->name(), "hedgehog");
  EXPECT_THROW(mixbench::make_token_mixer("hedgehog", {}), std::invalid_argument);
  EXPECT_THROW(mixbench::make_token_mixer("hedgehog", {{"hedgehog", "window_size: 0\n"}}), std::invalid_argument);
  EXPECT_THROW(hedgehog::HedgehogMixer(settings_with_window(-1)), std::invalid_argument);
}
